// This file holds the "chunk" strategy of the fused decoder backward, decode_backward. It
// computes, for every latent r,
//
//   output[r] = sum over every (t, j) with indices[t, j] = r of values[t, j] * inputs[t]
//
// and the dot product of inputs[t] with weights[indices[t, j]] for every selection.
//
// The "sort" strategy gives each latent its own block, so a block's work is proportional to the
// number of times its latent was selected. A trained SAE selects a few latents for a large share of
// the tokens, and the blocks of those latents run long after the others have finished. This strategy
// splits the work by selections instead of by latents, as merge-based sparse matrix kernels split
// the nonzeros of a matrix evenly across blocks (Merrill and Garland, SC16).
//
// 1. sort_by_latent orders the selections by latent, as for the "sort" strategy.
// 2. Block b takes the sorted selections from b * CHUNK to (b + 1) * CHUNK, which belong to one run
//    of a latent or to several consecutive runs. It walks them in order and keeps the output row of
//    the current latent in registers. When the latent changes, it writes the row. A run that lies inside
//    the chunk gives the complete row, which goes straight to the output. A run that crosses the
//    start or the end of the chunk gives a partial row, which goes to slot 0 or slot 1 of the block
//    in a workspace. Slot 0 holds the run that started before the chunk, and slot 1 holds the run
//    that continues after it.
// 3. A fix-up kernel gives one warp to each latent. The warp of a latent whose run crosses a chunk
//    boundary adds its partial rows in block order and writes the row. The warp of a latent that no
//    token selected writes a row of zeros. Every other warp returns.
//
// Each output row is written once and each sum adds its terms in a fixed order, so the result needs
// no atomics and is deterministic. A block holds at most CHUNK selections, so no block runs longer
// than the others by more than the cost of its latent changes.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
// A block copies TILE selections into shared memory per pass and handles CHUNK sorted selections.
constexpr int TILE = 32;
constexpr int CHUNK = 256;
constexpr unsigned FULL_MASK = 0xffffffff;

static_assert(CHUNK % TILE == 0, "a chunk must hold a whole number of tiles");

// Returns the sum of `value` over the 32 lanes of a warp, in lane 0.
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
    value += __shfl_down_sync(FULL_MASK, value, offset);
  return value;
}

// Writes the row of `latent` that the block summed over its part of the latent's run.
template <int COLUMNS>
__device__ __forceinline__ void write_run(int latent, const float (&sum)[COLUMNS],
                                          const int *__restrict__ starts, float *__restrict__ output,
                                          float *__restrict__ partial_rows, int first, int last,
                                          int width) {
  const int run_start = starts[latent];
  const int run_end = starts[latent + 1];
  float *row;
  if (run_start >= first && run_end <= last) {
    row = output + static_cast<int64_t>(latent) * width;
  } else {
    const int64_t slot = 2 * static_cast<int64_t>(blockIdx.x) + (run_start < first ? 0 : 1);
    row = partial_rows + slot * width;
  }
#pragma unroll
  for (int i = 0; i < COLUMNS; ++i) {
    const int column = threadIdx.x + i * THREADS;
    if (column < width)
      row[column] = sum[i];
  }
}

// This kernel runs step 2. The block also writes dots[position] = inputs[t] . weights[r] for every
// selection.
template <typename index_t, int COLUMNS>
__global__ void __launch_bounds__(THREADS)
    chunk_kernel(const int *__restrict__ positions, const int *__restrict__ starts,
                 const index_t *__restrict__ indices, const float *__restrict__ values,
                 const float *__restrict__ inputs, const float *__restrict__ weights,
                 float *__restrict__ dots, float *__restrict__ output,
                 float *__restrict__ partial_rows, int selected, int width, int pairs) {
  const int first = blockIdx.x * CHUNK;
  const int last = min(pairs, first + CHUNK);
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;

  __shared__ int tile_positions[TILE];
  __shared__ int tile_tokens[TILE];
  __shared__ int tile_latents[TILE];
  __shared__ float tile_values[TILE];
  __shared__ float partials[TILE][WARPS];

  int latent = -1;
  float weight[COLUMNS];
  float sum[COLUMNS];
#pragma unroll
  for (int i = 0; i < COLUMNS; ++i)
    sum[i] = 0.0f;

  for (int start = first; start < last; start += TILE) {
    if (threadIdx.x < TILE && start + threadIdx.x < last) {
      const int position = positions[start + threadIdx.x];
      tile_positions[threadIdx.x] = position;
      tile_tokens[threadIdx.x] = position / selected;
      tile_latents[threadIdx.x] = static_cast<int>(indices[position]);
      tile_values[threadIdx.x] = values[position];
    }
    __syncthreads();
    const int count = min(TILE, last - start);
    for (int j = 0; j < count; ++j) {
      // Every thread reads the same latent, so all threads take the same branch.
      if (tile_latents[j] != latent) {
        if (latent >= 0) {
          write_run<COLUMNS>(latent, sum, starts, output, partial_rows, first, last, width);
        }
        latent = tile_latents[j];
#pragma unroll
        for (int i = 0; i < COLUMNS; ++i) {
          const int column = threadIdx.x + i * THREADS;
          sum[i] = 0.0f;
          weight[i] = column < width ? weights[static_cast<int64_t>(latent) * width + column] : 0.0f;
        }
      }
      // The token number is 64-bit so that token * width cannot overflow.
      const int64_t token = tile_tokens[j];
      const float value = tile_values[j];
      float dot = 0.0f;
#pragma unroll
      for (int i = 0; i < COLUMNS; ++i) {
        const int column = threadIdx.x + i * THREADS;
        if (column < width) {
          const float entry = inputs[token * width + column];
          sum[i] += value * entry;
          dot += entry * weight[i];
        }
      }
      dot = warp_sum(dot);
      if (lane == 0)
        partials[j][warp] = dot;
    }
    __syncthreads();
    if (threadIdx.x < count) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w)
        total += partials[threadIdx.x][w];
      dots[tile_positions[threadIdx.x]] = total;
    }
    __syncthreads();
  }
  if (latent >= 0)
    write_run<COLUMNS>(latent, sum, starts, output, partial_rows, first, last, width);
}

// This kernel runs step 3. Warp w of block b handles latent b * WARPS + w.
__global__ void __launch_bounds__(THREADS)
    chunk_fixup_kernel(const int *__restrict__ starts, const float *__restrict__ partial_rows,
                       float *__restrict__ output, int rows, int width) {
  const int latent = blockIdx.x * WARPS + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (latent >= rows)
    return;
  const int run_start = starts[latent];
  const int run_end = starts[latent + 1];
  float *row = output + static_cast<int64_t>(latent) * width;
  if (run_start == run_end) {
    for (int column = lane; column < width; column += 32)
      row[column] = 0.0f;
    return;
  }
  const int first_block = run_start / CHUNK;
  const int last_block = (run_end - 1) / CHUNK;
  if (first_block == last_block)
    return;
  // The first block holds the start of the run in slot 1, and every later block holds its part in
  // slot 0.
  for (int column = lane; column < width; column += 32) {
    float total = partial_rows[(2 * static_cast<int64_t>(first_block) + 1) * width + column];
    for (int block = first_block + 1; block <= last_block; ++block)
      total += partial_rows[2 * static_cast<int64_t>(block) * width + column];
    row[column] = total;
  }
}

// Calls launch with COLUMNS as a compile-time constant, the number of columns per thread.
template <typename Launch>
void dispatch_columns(int columns, Launch launch) {
  switch (columns) {
  case 1: launch(std::integral_constant<int, 1>()); break;
  case 2: launch(std::integral_constant<int, 2>()); break;
  case 3: launch(std::integral_constant<int, 3>()); break;
  case 4: launch(std::integral_constant<int, 4>()); break;
  case 5: case 6: launch(std::integral_constant<int, 6>()); break;
  case 7: case 8: launch(std::integral_constant<int, 8>()); break;
  default: launch(std::integral_constant<int, 16>()); break;
  }
}

}  // namespace

// Runs the chunk strategy on the order from sort_by_latent and returns {weights_gradient,
// values_gradient}. decode_backward checks the shapes, types and devices of the inputs and that
// there is at least one selection, row and column.
std::vector<torch::Tensor> chunk_backward(const torch::Tensor &indices, const torch::Tensor &values,
                                          const torch::Tensor &inputs, const torch::Tensor &weights,
                                          const torch::Tensor &positions, const torch::Tensor &starts,
                                          int64_t rows) {
  const int64_t width = inputs.size(1);
  TORCH_CHECK(width <= 16 * THREADS, "chunk strategy: at most ", 16 * THREADS, " columns");
  TORCH_CHECK(positions.numel() == indices.numel() && starts.numel() == rows + 1,
              "chunk strategy: positions and starts must come from sort_by_latent");
  const c10::cuda::CUDAGuard guard(inputs.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int pairs = static_cast<int>(indices.numel());
  const int blocks = (pairs + CHUNK - 1) / CHUNK;
  auto output = torch::empty({rows, width}, inputs.options());
  auto dots = torch::empty_like(values);
  auto partial_rows = torch::empty({2 * static_cast<int64_t>(blocks), width}, inputs.options());
  const int columns = static_cast<int>((width + THREADS - 1) / THREADS);
  AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "chunk_backward", [&] {
    dispatch_columns(columns, [&](auto constant) {
      chunk_kernel<index_t, decltype(constant)::value><<<blocks, THREADS, 0, stream>>>(
          positions.data_ptr<int>(), starts.data_ptr<int>(), indices.data_ptr<index_t>(),
          values.data_ptr<float>(), inputs.data_ptr<float>(), weights.data_ptr<float>(),
          dots.data_ptr<float>(), output.data_ptr<float>(), partial_rows.data_ptr<float>(),
          static_cast<int>(values.size(1)), static_cast<int>(width), pairs);
    });
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  chunk_fixup_kernel<<<(rows + WARPS - 1) / WARPS, THREADS, 0, stream>>>(
      starts.data_ptr<int>(), partial_rows.data_ptr<float>(), output.data_ptr<float>(),
      static_cast<int>(rows), static_cast<int>(width));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {output, dots};
}
