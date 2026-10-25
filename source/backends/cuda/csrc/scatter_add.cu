// scatter_add computes, for every latent r and column c,
//
//   output[r, c] = sum over every (t, j) with indices[t, j] = r of values[t, j] * inputs[t, c]
//
// which is zero for a latent that no token selected. It is the weight gradient of the encoder and of
// the decoder.
//
// indices  (tokens, selected)  int32 or int64  the latents that top-k selected for each token
// values   (tokens, selected)  float32         the scale of each selection
// inputs   (tokens, width)     float32         one row per token, so width = d_in
// output   (rows, width)       float32         one row per latent, so rows = d_sae
//
// Adding each selection into its row would need atomics, because many tokens select the same row.
// Instead the selections are grouped by row first, and every output row is then computed by one
// block row and written once:
//
// 1. Each selection gets a key, its latent, and a value, its position t * selected + j.
// 2. A radix sort orders the selections by latent. It looks only at the bits that a row number can
//    use, and it is stable, so the selections of a row stay in position order.
// 3. A binary search finds where the run of each row starts in the sorted order.
// 4. The grid has one block row per output row and enough blocks across to cover the width, like
//    sparse_decode with the roles of tokens and latents swapped. Each thread computes one output
//    element and loops over the selections of its row. Neighbouring threads read neighbouring
//    columns of the same input row, so every load of inputs is coalesced.
//
// No two threads write the same element and every row adds its terms in position order, so the
// kernel needs no atomics and its result is deterministic. Every output element is written, so the
// output needs no zeroing first.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/device/device_radix_sort.cuh>
#include <torch/extension.h>

constexpr int THREADS = 128; // Threads per block, which is also columns per block.
constexpr int TILE = 128;    // Selections copied into shared memory per pass.

static_assert(TILE <= THREADS,
              "each thread copies at most one selection, so TILE must not exceed THREADS");

// Writes the sort key and the position of every selection. Row numbers are non-negative, so their
// bits read as unsigned are the same number.
template <typename index_t>
__global__ void selection_keys_kernel(const index_t *__restrict__ indices,
                                      uint32_t *__restrict__ keys,
                                      int *__restrict__ positions, int pairs) {
  const int position = blockIdx.x * blockDim.x + threadIdx.x;
  if (position >= pairs)
    return;
  keys[position] = static_cast<uint32_t>(indices[position]);
  positions[position] = position;
}

// Sets starts[r] to the number of selections with a latent below r, for every r from 0 to rows. The
// selections of row r are then the sorted ones from starts[r] up to starts[r + 1].
__global__ void row_starts_kernel(const uint32_t *__restrict__ sorted_keys,
                                  int *__restrict__ starts, int pairs, int rows) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row > rows)
    return;
  int low = 0, high = pairs;
  while (low < high) {
    const int middle = low + (high - low) / 2;
    if (sorted_keys[middle] < static_cast<uint32_t>(row))
      low = middle + 1;
    else
      high = middle;
  }
  starts[row] = low;
}

__global__ void scatter_add_kernel(const int *__restrict__ sorted_positions,
                                   const int *__restrict__ starts,
                                   const float *__restrict__ values,
                                   const float *__restrict__ inputs,
                                   float *__restrict__ output, int selected,
                                   int width) {
  const int64_t row = blockIdx.x;
  // A thread whose column is past the width must not return early. It still copies its share of
  // the tile and takes part in __syncthreads().
  const int column = blockIdx.y * blockDim.x + threadIdx.x;
  const int begin = starts[row];
  const int end = starts[row + 1];

  // Every thread of a block reads the token and the value of every selection of the block's row,
  // so the block copies them into shared memory first, TILE entries at a time.
  __shared__ int tile_tokens[TILE];
  __shared__ float tile_values[TILE];

  float sum = 0.0f;
  for (int start = begin; start < end; start += TILE) {
    if (start + threadIdx.x < end && threadIdx.x < TILE) {
      const int position = sorted_positions[start + threadIdx.x];
      tile_tokens[threadIdx.x] = position / selected;
      tile_values[threadIdx.x] = values[position];
    }
    __syncthreads();
    const int count = min(TILE, end - start);
    if (column < width) {
      // The loads of different selections do not depend on each other, so unrolling keeps several
      // of them in flight.
#pragma unroll 8
      for (int j = 0; j < count; ++j) {
        // The token number is 64-bit so that token * width cannot overflow.
        const int64_t token = tile_tokens[j];
        sum += tile_values[j] * inputs[token * width + column];
      }
    }
    __syncthreads();
  }
  if (column < width)
    output[row * width + column] = sum;
}

torch::Tensor scatter_add(torch::Tensor indices, torch::Tensor values,
                          torch::Tensor inputs, int64_t rows) {
  TORCH_CHECK(indices.is_cuda() && values.is_cuda() && inputs.is_cuda(),
              "scatter_add: all inputs must be CUDA tensors");
  TORCH_CHECK(indices.device() == values.device() &&
                  indices.device() == inputs.device(),
              "scatter_add: inputs are on different devices");
  TORCH_CHECK(indices.dim() == 2 && values.dim() == 2 && inputs.dim() == 2,
              "scatter_add: indices, values and inputs must be 2-D");
  TORCH_CHECK(indices.sizes() == values.sizes(),
              "scatter_add: indices and values must have the same shape, got ",
              indices.sizes(), " and ", values.sizes());
  TORCH_CHECK(inputs.size(0) == indices.size(0),
              "scatter_add: inputs must have one row per token, got ",
              inputs.size(0), " rows for ", indices.size(0), " tokens");
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 ||
                  indices.scalar_type() == torch::kInt64,
              "scatter_add: indices must be int32 or int64, got ",
              indices.scalar_type());
  TORCH_CHECK(values.scalar_type() == torch::kFloat32 &&
                  inputs.scalar_type() == torch::kFloat32,
              "scatter_add: values and inputs must be float32");
  TORCH_CHECK(indices.is_contiguous() && values.is_contiguous() &&
                  inputs.is_contiguous(),
              "scatter_add: inputs must be contiguous");
  TORCH_CHECK(rows >= 0, "scatter_add: rows must not be negative, got ", rows);

  const int64_t tokens = indices.size(0);
  const int64_t selected = indices.size(1);
  const int64_t width = inputs.size(1);
  const int64_t pairs = indices.numel();
  // Positions, row starts and row numbers are 32-bit.
  TORCH_CHECK(pairs < INT_MAX && rows < INT_MAX && width <= 65535 * THREADS,
              "scatter_add: too many selections, rows or columns");

  if (pairs == 0 || rows == 0 || width == 0)
    return torch::zeros({rows, width}, inputs.options());

  const c10::cuda::CUDAGuard guard(inputs.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto int_options = indices.options().dtype(torch::kInt32);
  const int pair_blocks = static_cast<int>((pairs + THREADS - 1) / THREADS);

  // Step 1: keys and positions.
  auto keys = torch::empty({pairs}, int_options);
  auto positions = torch::empty({pairs}, int_options);
  AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "scatter_add", [&] {
    selection_keys_kernel<index_t><<<pair_blocks, THREADS, 0, stream>>>(
        indices.data_ptr<index_t>(),
        reinterpret_cast<uint32_t *>(keys.data_ptr<int>()),
        positions.data_ptr<int>(), static_cast<int>(pairs));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Step 2: the radix sort. Row numbers below `rows` fit in end_bit bits.
  int end_bit = 1;
  while (end_bit < 32 && (int64_t{1} << end_bit) < rows)
    ++end_bit;
  auto sorted_keys = torch::empty_like(keys);
  auto sorted_positions = torch::empty_like(positions);
  const auto *keys_in = reinterpret_cast<const uint32_t *>(keys.data_ptr<int>());
  auto *keys_out = reinterpret_cast<uint32_t *>(sorted_keys.data_ptr<int>());
  // The first call only reports how much scratch memory the sort needs.
  size_t scratch_bytes = 0;
  C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
      nullptr, scratch_bytes, keys_in, keys_out, positions.data_ptr<int>(),
      sorted_positions.data_ptr<int>(), static_cast<int>(pairs), 0, end_bit,
      stream));
  auto scratch = torch::empty({static_cast<int64_t>(scratch_bytes)},
                              indices.options().dtype(torch::kUInt8));
  C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
      scratch.data_ptr(), scratch_bytes, keys_in, keys_out,
      positions.data_ptr<int>(), sorted_positions.data_ptr<int>(),
      static_cast<int>(pairs), 0, end_bit, stream));

  // Step 3: where the run of each row starts.
  auto starts = torch::empty({rows + 1}, int_options);
  row_starts_kernel<<<(rows + 1 + THREADS - 1) / THREADS, THREADS, 0, stream>>>(
      keys_out, starts.data_ptr<int>(), static_cast<int>(pairs),
      static_cast<int>(rows));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Step 4: the sums. Rows go on the x dimension of the grid, which allows up to 2^31 - 1 of them.
  auto output = torch::empty({rows, width}, inputs.options());
  const dim3 grid(rows, (width + THREADS - 1) / THREADS);
  scatter_add_kernel<<<grid, THREADS, 0, stream>>>(
      sorted_positions.data_ptr<int>(), starts.data_ptr<int>(),
      values.data_ptr<float>(), inputs.data_ptr<float>(),
      output.data_ptr<float>(), static_cast<int>(selected),
      static_cast<int>(width));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
