// sparse_dot computes, for every token t and selected latent j,
//
//   output[t, j] = sum over c of inputs[t, c] * weights[indices[t, j], c]
//
// inputs   (tokens, width)     float32         one row per token, so width = d_in
// weights  (latents, width)    float32         one row per latent, so latents = d_sae
// indices  (tokens, selected)  int32 or int64  the latents that top-k selected for each token
// output   (tokens, selected)  float32
//
// Each warp computes one output element. Its lanes walk the width together, so neighbouring lanes
// read neighbouring columns of the input row and of the weight row, and every load is coalesced. A
// warp shuffle then adds the 32 partial sums. A block has WARPS warps, which take WARPS consecutive
// selected latents of one token, so they share the token's input row. No two warps write the same
// element, so the kernel needs no atomics and its result is deterministic.
//
// The grid is capped at 65535 blocks, and each block loops over the groups it owns, so any number of
// tokens fits in one launch.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

constexpr int WARP_SIZE = 32;
constexpr int WARPS = 4;                     // Warps per block, which is also latents per block.
constexpr int THREADS = WARP_SIZE * WARPS;   // Threads per block.
constexpr int64_t MAX_BLOCKS = 65535;

__device__ __forceinline__ float warp_sum(float sum) {
  // Every lane takes part, including lanes past the width, so the full mask is valid even when the
  // width is below 32.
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
  for (int64_t block = blockIdx.x; block < blocks; block += gridDim.x) {
    const int64_t token = block / groups;
    const int64_t position = (block % groups) * WARPS + warp;
    if (position >= selected)
      continue;

    const int64_t element = token * selected + position;
    // The row number is 64-bit so that row * width cannot overflow.
    const int64_t row = indices[element];
    const float *input_row = inputs + token * width;
    const float *weight_row = weights + row * width;
    float sum = 0.0f;
    for (int64_t column = lane; column < width; column += WARP_SIZE)
      sum = fmaf(input_row[column], weight_row[column], sum);

    sum = warp_sum(sum);
    if (lane == 0)
      output[element] = sum;
  }
}

torch::Tensor sparse_dot(torch::Tensor inputs, torch::Tensor weights,
                         torch::Tensor indices) {
  TORCH_CHECK(inputs.is_cuda() && weights.is_cuda() && indices.is_cuda(),
              "sparse_dot: all inputs must be CUDA tensors");
  TORCH_CHECK(inputs.device() == weights.device() &&
                  inputs.device() == indices.device(),
              "sparse_dot: inputs are on different devices");
  TORCH_CHECK(inputs.dim() == 2 && weights.dim() == 2 && indices.dim() == 2,
              "sparse_dot: inputs, weights and indices must be 2-D");
  TORCH_CHECK(inputs.size(0) == indices.size(0),
              "sparse_dot: inputs must have one row per token, got ",
              inputs.size(0), " rows for ", indices.size(0), " tokens");
  TORCH_CHECK(inputs.size(1) == weights.size(1),
              "sparse_dot: inputs and weights must have the same width, got ",
              inputs.size(1), " and ", weights.size(1));
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 ||
                  indices.scalar_type() == torch::kInt64,
              "sparse_dot: indices must be int32 or int64, got ",
              indices.scalar_type());
  TORCH_CHECK(inputs.scalar_type() == torch::kFloat32 &&
                  weights.scalar_type() == torch::kFloat32,
              "sparse_dot: inputs and weights must be float32");
  TORCH_CHECK(inputs.is_contiguous() && weights.is_contiguous() &&
                  indices.is_contiguous(),
              "sparse_dot: inputs must be contiguous");
  TORCH_CHECK(weights.size(0) > 0 || indices.numel() == 0,
              "sparse_dot: cannot select from an empty weight matrix");

  const int64_t tokens = indices.size(0);
  const int64_t selected = indices.size(1);
  const int64_t width = inputs.size(1);

  auto output = torch::empty({tokens, selected}, inputs.options());
  if (output.numel() == 0)
    return output;
  // With no columns, every dot product is an empty sum.
  if (width == 0)
    return output.zero_();

  const c10::cuda::CUDAGuard guard(inputs.device());
  const int64_t groups = (selected + WARPS - 1) / WARPS;
  const int64_t blocks = tokens * groups;
  const dim3 grid(static_cast<unsigned int>(std::min(blocks, MAX_BLOCKS)));
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "sparse_dot", [&] {
    sparse_dot_kernel<index_t><<<grid, THREADS, 0, stream>>>(
        inputs.data_ptr<float>(), weights.data_ptr<float>(),
        indices.data_ptr<index_t>(), output.data_ptr<float>(), selected, width,
        groups, blocks);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
