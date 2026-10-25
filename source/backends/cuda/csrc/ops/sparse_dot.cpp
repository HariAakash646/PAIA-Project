#include "sparse_dot.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace {
void validate_inputs(const at::Tensor &inputs, const at::Tensor &weights,
                     const at::Tensor &indices) {
  TORCH_CHECK(inputs.is_cuda() && weights.is_cuda() && indices.is_cuda(),
              "sparse_dot: all inputs must be CUDA tensors");
  TORCH_CHECK(inputs.device() == weights.device() &&
                  inputs.device() == indices.device(),
              "sparse_dot: inputs are on different devices");
  TORCH_CHECK(inputs.dim() == 2 && weights.dim() == 2 && indices.dim() == 2,
              "sparse_dot: inputs, weights and indices must be 2-D");
  TORCH_CHECK(inputs.scalar_type() == at::kFloat &&
                  weights.scalar_type() == at::kFloat,
              "sparse_dot: inputs and weights must be float32");
  TORCH_CHECK(indices.scalar_type() == at::kInt ||
                  indices.scalar_type() == at::kLong,
              "sparse_dot: indices must be int32 or int64");
  TORCH_CHECK(inputs.is_contiguous() && weights.is_contiguous() &&
                  indices.is_contiguous(),
              "sparse_dot: inputs must be contiguous");
  TORCH_CHECK(inputs.size(0) == indices.size(0),
              "sparse_dot: inputs and indices must have the same token count");
  TORCH_CHECK(inputs.size(1) == weights.size(1),
              "sparse_dot: inputs and weights must have the same width");
  TORCH_CHECK(weights.size(0) > 0 || indices.numel() == 0,
              "sparse_dot: cannot select from an empty weight matrix");
  // Row bounds are a caller precondition: scanning GPU indices here would add
  // work and synchronization to every invocation of this training primitive.
}
} // namespace

at::Tensor sparse_dot(const at::Tensor &inputs, const at::Tensor &weights,
                      const at::Tensor &indices) {
  validate_inputs(inputs, weights, indices);
  const c10::cuda::CUDAGuard guard(inputs.device());
  auto output = at::empty(indices.sizes(), inputs.options());
  if (output.numel() == 0)
    return output;
  if (inputs.size(1) == 0)
    return output.zero_();

  launch_sparse_dot(inputs, weights, indices, output,
                    c10::cuda::getCurrentCUDAStream(inputs.get_device()));
  return output;
}
