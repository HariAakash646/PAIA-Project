"""
Autograd functions that run the sparse SAE products on a kernel backend.

The forward and backward passes both work on the k selected latents of each token. No tensor of size
tokens by d_sae is saved for the backward pass.
"""

import torch

from source.backends import KernelBackend


class SparseDecode(torch.autograd.Function):
    """
    Decodes sparse activations into the input space.

    Row t of the output is the sum of the selected weight rows of token t, each multiplied by its
    activation value.
    """

    @staticmethod
    def forward(context, backend: KernelBackend, indices, values, weights):
        context.backend = backend
        context.save_for_backward(indices, values, weights)
        return backend.sparse_decode(indices, values.contiguous(), weights)

    @staticmethod
    def backward(context, gradient):
        indices, values, weights = context.saved_tensors
        gradient = gradient.contiguous()
        values_gradient = weights_gradient = None
        if context.needs_input_grad[2]:
            values_gradient = context.backend.sparse_dot(gradient, weights, indices)
        if context.needs_input_grad[3]:
            weights_gradient = context.backend.scatter_add(indices, values, gradient, weights.shape[0])
        return None, None, values_gradient, weights_gradient


class SparseEncode(torch.autograd.Function):
    """
    Computes the encoder pre-activations of the selected latents only.

    Entry (t, j) of the output is the dot product of input row t with the j-th selected weight row,
    plus that latent's bias.
    """

    @staticmethod
    def forward(context, backend: KernelBackend, inputs, weights, bias, indices):
        inputs = inputs.contiguous()
        context.backend = backend
        context.save_for_backward(inputs, weights, indices)
        return backend.sparse_dot(inputs, weights, indices) + bias[indices]

    @staticmethod
    def backward(context, gradient):
        inputs, weights, indices = context.saved_tensors
        gradient = gradient.contiguous()
        inputs_gradient = weights_gradient = bias_gradient = None
        if context.needs_input_grad[1]:
            inputs_gradient = context.backend.sparse_decode(indices, gradient, weights)
        if context.needs_input_grad[2]:
            weights_gradient = context.backend.scatter_add(indices, gradient, inputs, weights.shape[0])
        if context.needs_input_grad[3]:
            bias_gradient = torch.zeros(weights.shape[0], device=inputs.device)
            bias_gradient.index_add_(0, indices.flatten(), gradient.flatten())
        return None, inputs_gradient, weights_gradient, bias_gradient, None
