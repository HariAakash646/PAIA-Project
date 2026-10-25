#pragma once

#include <ATen/core/Tensor.h>
#include <cuda_runtime_api.h>

at::Tensor sparse_dot(const at::Tensor &inputs, const at::Tensor &weights,
                      const at::Tensor &indices);

void launch_sparse_dot(const at::Tensor &inputs, const at::Tensor &weights,
                       const at::Tensor &indices, at::Tensor &output,
                       cudaStream_t stream);
