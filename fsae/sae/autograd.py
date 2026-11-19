"""
Autograd functions that run the sparse SAE products on a kernel backend.

The forward and backward passes both work on the k selected latents of each token. No tensor of size
tokens by d_sae is saved for the backward pass.

If the backend has the fused backward kernels, the backward pass of SparseDecode runs the fused
decoder backward, and that of SparseEncode runs the fused encoder backward for the weight and bias
gradients. Both take `order`, the result of the backend's sort_by_latent on the indices. A training
step computes the order once and passes it to both. If it passes None, the backward pass sorts on its
own when the backend's strategy needs an order.
"""

import torch

from fsae.kernels import KernelBackend


class SparseDecode(torch.autograd.Function):
    """
    Decodes sparse activations into the input space.

    Row t of the output is the sum of the selected weight rows of token t, each multiplied by its
    activation value.
    """

    @staticmethod
    def forward(context, backend: KernelBackend, indices, values, weights, order=None):
        values = values.contiguous()
        context.backend = backend
        context.order = order
        context.save_for_backward(indices, values, weights)
        return backend.sparse_decode(indices, values, weights)

    @staticmethod
    def backward(context, gradient):
        indices, values, weights = context.saved_tensors
        backend = context.backend
        gradient = gradient.contiguous()
        values_gradient = weights_gradient = None
        if backend.decode_backward is not None and any(context.needs_input_grad[2:4]):
            order = latent_order(backend, context.order, indices, weights.shape[0])
            values_gradient, weights_gradient = backend.decode_backward(
                indices, values, gradient, weights, order, backend.strategy
            )
        else:
            if context.needs_input_grad[2]:
                values_gradient = backend.sparse_dot(gradient, weights, indices)
            if context.needs_input_grad[3]:
                weights_gradient = backend.scatter_add(indices, values, gradient, weights.shape[0])
        return (
            None,
            None,
            values_gradient if context.needs_input_grad[2] else None,
            weights_gradient if context.needs_input_grad[3] else None,
            None,
        )


class SparseEncode(torch.autograd.Function):
    """
    Computes the encoder pre-activations of the selected latents only.

    Entry (t, j) of the output is the dot product of input row t with the j-th selected weight row,
    plus that latent's bias. If the fused encoder has already computed these entries, they are passed
    as `values` and the forward pass returns a copy of them instead of computing them again.
    """

    @staticmethod
    def forward(context, backend: KernelBackend, inputs, weights, bias, indices, values=None, order=None):
        inputs = inputs.contiguous()
        context.backend = backend
        context.order = order
        context.save_for_backward(inputs, weights, indices)
        if values is not None:
            return values.clone()
        return backend.sparse_dot(inputs, weights, indices) + bias[indices]

    @staticmethod
    def backward(context, gradient):
        inputs, weights, indices = context.saved_tensors
        backend = context.backend
        rows = weights.shape[0]
        gradient = gradient.contiguous()
        inputs_gradient = weights_gradient = bias_gradient = None
        if context.needs_input_grad[1]:
            inputs_gradient = backend.sparse_decode(indices, gradient, weights)
        if backend.encode_backward is not None and any(context.needs_input_grad[2:4]):
            order = latent_order(backend, context.order, indices, rows)
            weights_gradient, bias_gradient = backend.encode_backward(
                indices, gradient, inputs, rows, order, backend.strategy
            )
        else:
            if context.needs_input_grad[2]:
                weights_gradient = backend.scatter_add(indices, gradient, inputs, rows)
            if context.needs_input_grad[3]:
                bias_gradient = torch.zeros(rows, device=inputs.device)
                bias_gradient.index_add_(0, indices.flatten(), gradient.flatten())
        return (
            None,
            inputs_gradient,
            weights_gradient if context.needs_input_grad[2] else None,
            bias_gradient if context.needs_input_grad[3] else None,
            None,
            None,
            None,
        )


# The strategies that walk the selections in the order of sort_by_latent.
ORDERED_STRATEGIES = ("sort", "chunk")


def latent_order(backend: KernelBackend, order, indices, rows):
    """Returns the order of the selections by latent if the backend's strategy needs one, else None."""
    if backend.strategy not in ORDERED_STRATEGIES:
        return None
    return order if order is not None else backend.sort_by_latent(indices, rows)
