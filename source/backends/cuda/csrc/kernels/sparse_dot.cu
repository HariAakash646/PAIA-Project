#include "sparse_dot.h"

#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace {
constexpr int WARP_SIZE = 32;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int THREADS = WARP_SIZE * WARPS_PER_BLOCK;

__device__ float warp_sum(float sum) {
  // Every lane of a valid warp participates, including lanes beyond the width.
  // Keeping them active makes the full shuffle mask valid even for D < 32.
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  return sum;
}

template <typename index_t>
__global__ void sparse_dot_kernel(const float *__restrict__ inputs,
                                  const float *__restrict__ weights,
                                  const index_t *__restrict__ indices,
                                  float *__restrict__ output, int64_t selected,
                                  int64_t width, int64_t groups,
                                  int64_t blocks) {
  const int lane = threadIdx.x % WARP_SIZE;
  const int warp = threadIdx.x / WARP_SIZE;
  // A bounded grid avoids launch limits for large batches; each block still
  // owns complete groups of selected rows from one token at a time.
  for (int64_t block = blockIdx.x; block < blocks; block += gridDim.x) {
    const int64_t token = block / groups;
    const int64_t position = (block % groups) * WARPS_PER_BLOCK + warp;
    if (position >= selected)
      continue;

    const int64_t output_offset = token * selected + position;
    // Promote before multiplying: valid weight offsets can exceed int32 even
    // when each individual row number fits in an int32 index.
    const int64_t row = static_cast<int64_t>(indices[output_offset]);
    const float *input_row = inputs + token * width;
    const float *weight_row = weights + row * width;
    float sum = 0.0f;
    for (int64_t column = lane; column < width; column += WARP_SIZE)
      sum = fmaf(input_row[column], weight_row[column], sum);

    sum = warp_sum(sum);
    if (lane == 0)
      output[output_offset] = sum;
  }
}
} // namespace

void launch_sparse_dot(const at::Tensor &inputs, const at::Tensor &weights,
                       const at::Tensor &indices, at::Tensor &output,
                       cudaStream_t stream) {
  const int64_t selected = indices.size(1);
  const int64_t groups = (selected - 1) / WARPS_PER_BLOCK + 1;
  const int64_t blocks = indices.size(0) * groups;
  const unsigned int grid =
      static_cast<unsigned int>(std::min<int64_t>(blocks, 65535));
  AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "sparse_dot", [&] {
    sparse_dot_kernel<index_t><<<grid, THREADS, 0, stream>>>(
        inputs.data_ptr<float>(), weights.data_ptr<float>(),
        indices.data_ptr<index_t>(), output.data_ptr<float>(), selected,
        inputs.size(1), groups, blocks);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
