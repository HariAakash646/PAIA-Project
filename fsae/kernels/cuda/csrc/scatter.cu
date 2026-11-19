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
//
// Steps 1 to 3 depend only on the indices, which the decoder and the encoder of a training step
// share. sort_by_latent runs them on their own and returns the sorted positions and the row starts,
// so one sort serves the backward passes of both. The fused encoder backward, encode_backward, is
// scatter_add with the sorted order given, and it also sums the values of each row, which is the
// gradient of the encoder bias. With the "atomic" strategy it skips the sort, and each block adds
// one token's rows into the output with atomic additions.
//
// The "range" strategy replaces the radix sort with a single bucketing pass. bucket_by_range groups
// the selections by ranges of `span` neighbouring latents. It counts the selections of each range
// with atomic additions, takes the prefix sum of the counts, and writes each position into its
// range's bucket. Within a bucket the positions are in no fixed order. Block b then handles range
// b. It keeps the span x width output rows of its range in shared memory, adds each selection of
// the bucket into its row there, and writes the rows once. A thread only touches its own columns,
// so the additions in shared memory need no atomics. range_span picks the largest power of two for
// span whose rows fit in RANGE_FLOATS floats. The order of the additions within a row depends on
// the bucket order, so the result can differ between runs in the last bits.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <torch/extension.h>

// A block has one thread per column, so it covers THREADS columns. It copies TILE selections into
// shared memory per pass. A range of the "range" strategy keeps at most RANGE_FLOATS floats of
// output rows in shared memory.
constexpr int THREADS = 128;
constexpr int TILE = 128;

constexpr int RANGE_FLOATS = 8192;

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

// Computes output rows from the sorted order. If `sums` is not null, the first block of each row
// also writes the sum of the row's values to sums[row].
__global__ void scatter_add_kernel(const int *__restrict__ sorted_positions,
                                   const int *__restrict__ starts,
                                   const float *__restrict__ values,
                                   const float *__restrict__ inputs,
                                   float *__restrict__ output,
                                   float *__restrict__ sums, int selected,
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
  float value_sum = 0.0f;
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
    if (sums != nullptr && blockIdx.y == 0 && threadIdx.x == 0) {
      for (int j = 0; j < count; ++j)
        value_sum += tile_values[j];
    }
    __syncthreads();
  }
  if (column < width)
    output[row * width + column] = sum;
  if (sums != nullptr && blockIdx.y == 0 && threadIdx.x == 0)
    sums[row] = value_sum;
}

// The "atomic" strategy. Block t adds values[t, j] * inputs[t] into output row indices[t, j] for
// every j, with atomic additions, and adds values[t, j] into sums. The output starts at zero.
template <typename index_t>
__global__ void scatter_add_atomic_kernel(const index_t *__restrict__ indices,
                                          const float *__restrict__ values,
                                          const float *__restrict__ inputs,
                                          float *__restrict__ output,
                                          float *__restrict__ sums, int selected,
                                          int width) {
  const int64_t token = blockIdx.x;
  for (int j = 0; j < selected; ++j) {
    const int64_t row = indices[token * selected + j];
    const float value = values[token * selected + j];
    for (int column = threadIdx.x; column < width; column += blockDim.x)
      atomicAdd(&output[row * width + column], value * inputs[token * width + column]);
    if (threadIdx.x == 0)
      atomicAdd(&sums[row], value);
  }
}

// Counts the selections of each range of `span` latents.
template <typename index_t>
__global__ void range_counts_kernel(const index_t *__restrict__ indices, int *__restrict__ counts,
                                    int pairs, int span) {
  const int position = blockIdx.x * blockDim.x + threadIdx.x;
  if (position < pairs)
    atomicAdd(&counts[static_cast<int>(indices[position]) / span], 1);
}

// Writes every position into the bucket of its range. starts holds the prefix sum of the counts, and
// cursors, which start at zero, count the positions written into each bucket so far.
template <typename index_t>
__global__ void range_scatter_kernel(const index_t *__restrict__ indices, const int *__restrict__ starts,
                                     int *__restrict__ cursors, int *__restrict__ positions, int pairs,
                                     int span) {
  const int position = blockIdx.x * blockDim.x + threadIdx.x;
  if (position >= pairs)
    return;
  const int range = static_cast<int>(indices[position]) / span;
  positions[starts[range] + atomicAdd(&cursors[range], 1)] = position;
}

// The "range" strategy of encode_backward. Block b sums the output rows and the value sums of the
// latents from b * span to b * span + span - 1 in shared memory.
template <typename index_t>
__global__ void encode_backward_range_kernel(const int *__restrict__ positions,
                                             const int *__restrict__ starts,
                                             const index_t *__restrict__ indices,
                                             const float *__restrict__ values,
                                             const float *__restrict__ inputs,
                                             float *__restrict__ output, float *__restrict__ sums,
                                             int selected, int width, int span, int rows) {
  // The shared memory holds span x width accumulators followed by span value sums.
  extern __shared__ float shared[];
  float *accumulators = shared;
  float *value_sums = shared + span * width;
  const int first = blockIdx.x * span;
  for (int i = threadIdx.x; i < span * width + span; i += blockDim.x)
    shared[i] = 0.0f;

  __shared__ int tile_tokens[TILE];
  __shared__ int tile_rows[TILE];
  __shared__ float tile_values[TILE];
  const int begin = starts[blockIdx.x];
  const int end = starts[blockIdx.x + 1];
  for (int start = begin; start < end; start += TILE) {
    __syncthreads();
    if (start + threadIdx.x < end && threadIdx.x < TILE) {
      const int position = positions[start + threadIdx.x];
      tile_tokens[threadIdx.x] = position / selected;
      tile_rows[threadIdx.x] = static_cast<int>(indices[position]) - first;
      tile_values[threadIdx.x] = values[position];
    }
    __syncthreads();
    const int count = min(TILE, end - start);
    for (int j = 0; j < count; ++j) {
      const int64_t token = tile_tokens[j];
      const float value = tile_values[j];
      float *row = accumulators + tile_rows[j] * width;
      for (int column = threadIdx.x; column < width; column += blockDim.x)
        row[column] += value * inputs[token * width + column];
      if (threadIdx.x == 0)
        value_sums[tile_rows[j]] += value;
    }
  }
  __syncthreads();
  const int last = min(span, rows - first);
  for (int r = 0; r < last; ++r) {
    for (int column = threadIdx.x; column < width; column += blockDim.x)
      output[static_cast<int64_t>(first + r) * width + column] = accumulators[r * width + column];
  }
  for (int r = threadIdx.x; r < last; r += blockDim.x)
    sums[first + r] = value_sums[r];
}

static void check_selections(const char *name, const torch::Tensor &indices, const torch::Tensor &values,
                       const torch::Tensor &inputs, int64_t rows) {
  TORCH_CHECK(indices.is_cuda() && values.is_cuda() && inputs.is_cuda(),
              name, ": all inputs must be CUDA tensors");
  TORCH_CHECK(indices.device() == values.device() && indices.device() == inputs.device(),
              name, ": inputs are on different devices");
  TORCH_CHECK(indices.dim() == 2 && values.dim() == 2 && inputs.dim() == 2,
              name, ": indices, values and inputs must be 2-D");
  TORCH_CHECK(indices.sizes() == values.sizes(),
              name, ": indices and values must have the same shape, got ", indices.sizes(),
              " and ", values.sizes());
  TORCH_CHECK(inputs.size(0) == indices.size(0),
              name, ": inputs must have one row per token, got ", inputs.size(0), " rows for ",
              indices.size(0), " tokens");
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 || indices.scalar_type() == torch::kInt64,
              name, ": indices must be int32 or int64, got ", indices.scalar_type());
  TORCH_CHECK(values.scalar_type() == torch::kFloat32 && inputs.scalar_type() == torch::kFloat32,
              name, ": values and inputs must be float32");
  TORCH_CHECK(indices.is_contiguous() && values.is_contiguous() && inputs.is_contiguous(),
              name, ": inputs must be contiguous");
  TORCH_CHECK(rows >= 0, name, ": rows must not be negative, got ", rows);
  // Positions, row starts and row numbers are 32-bit.
  TORCH_CHECK(indices.numel() < INT_MAX && rows < INT_MAX && inputs.size(1) <= 65535 * THREADS,
              name, ": too many selections, rows or columns");
}

// Runs steps 1 to 3 and returns the positions of the selections sorted by latent, and the start of
// each latent's run, with rows + 1 entries.
std::vector<torch::Tensor> sort_by_latent(torch::Tensor indices, int64_t rows) {
  TORCH_CHECK(indices.is_cuda() && indices.dim() == 2 && indices.is_contiguous(),
              "sort_by_latent: indices must be a contiguous 2-D CUDA tensor");
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 || indices.scalar_type() == torch::kInt64,
              "sort_by_latent: indices must be int32 or int64, got ", indices.scalar_type());
  TORCH_CHECK(indices.numel() < INT_MAX && rows >= 0 && rows < INT_MAX,
              "sort_by_latent: too many selections or rows");
  const int64_t pairs = indices.numel();
  const auto int_options = indices.options().dtype(torch::kInt32);
  if (pairs == 0)
    return {torch::empty({0}, int_options), torch::zeros({rows + 1}, int_options)};

  const c10::cuda::CUDAGuard guard(indices.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int pair_blocks = static_cast<int>((pairs + THREADS - 1) / THREADS);

  // Step 1 writes the keys and the positions.
  auto keys = torch::empty({pairs}, int_options);
  auto positions = torch::empty({pairs}, int_options);
  AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "sort_by_latent", [&] {
    selection_keys_kernel<index_t><<<pair_blocks, THREADS, 0, stream>>>(
        indices.data_ptr<index_t>(), reinterpret_cast<uint32_t *>(keys.data_ptr<int>()),
        positions.data_ptr<int>(), static_cast<int>(pairs));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Step 2 is the radix sort. Row numbers below `rows` fit in end_bit bits.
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
      sorted_positions.data_ptr<int>(), static_cast<int>(pairs), 0, end_bit, stream));
  auto scratch = torch::empty({static_cast<int64_t>(scratch_bytes)},
                              indices.options().dtype(torch::kUInt8));
  C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
      scratch.data_ptr(), scratch_bytes, keys_in, keys_out, positions.data_ptr<int>(),
      sorted_positions.data_ptr<int>(), static_cast<int>(pairs), 0, end_bit, stream));

  // Step 3 finds where the run of each row starts.
  auto starts = torch::empty({rows + 1}, int_options);
  row_starts_kernel<<<(rows + 1 + THREADS - 1) / THREADS, THREADS, 0, stream>>>(
      keys_out, starts.data_ptr<int>(), static_cast<int>(pairs), static_cast<int>(rows));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {sorted_positions, starts};
}

// Returns the number of neighbouring latents in a range of the "range" strategy, for rows of `width`.
int range_span(int64_t width) {
  int span = 1;
  while (span < 1024 && 2 * span * width <= RANGE_FLOATS)
    span *= 2;
  return span;
}

// Groups the selections by ranges of `span` latents and returns the positions bucketed by range and
// the start of each bucket, with one entry per range and one more.
std::vector<torch::Tensor> bucket_by_range(const torch::Tensor &indices, int64_t rows, int span) {
  const int64_t pairs = indices.numel();
  const int64_t ranges = (rows + span - 1) / span;
  const auto int_options = indices.options().dtype(torch::kInt32);
  auto stream = at::cuda::getCurrentCUDAStream();
  auto counts = torch::zeros({ranges + 1}, int_options);
  auto starts = torch::empty({ranges + 1}, int_options);
  auto cursors = torch::zeros({ranges}, int_options);
  auto positions = torch::empty({pairs}, int_options);
  const int pair_blocks = static_cast<int>((pairs + THREADS - 1) / THREADS);
  AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "bucket_by_range", [&] {
    range_counts_kernel<index_t><<<pair_blocks, THREADS, 0, stream>>>(
        indices.data_ptr<index_t>(), counts.data_ptr<int>(), static_cast<int>(pairs), span);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  // The extra count is zero, so the last start is the number of selections.
  size_t scratch_bytes = 0;
  C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, scratch_bytes, counts.data_ptr<int>(),
                                               starts.data_ptr<int>(), static_cast<int>(ranges + 1),
                                               stream));
  auto scratch = torch::empty({static_cast<int64_t>(scratch_bytes)}, indices.options().dtype(torch::kUInt8));
  C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scratch.data_ptr(), scratch_bytes, counts.data_ptr<int>(),
                                               starts.data_ptr<int>(), static_cast<int>(ranges + 1),
                                               stream));
  AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "bucket_by_range", [&] {
    range_scatter_kernel<index_t><<<pair_blocks, THREADS, 0, stream>>>(
        indices.data_ptr<index_t>(), starts.data_ptr<int>(), cursors.data_ptr<int>(),
        positions.data_ptr<int>(), static_cast<int>(pairs), span);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {positions, starts};
}

// Runs step 4 on a sorted order. If `sums` is defined, it also writes the sum of each row's values.
static void scatter_sorted(const torch::Tensor &positions, const torch::Tensor &starts,
                    const torch::Tensor &values, const torch::Tensor &inputs, torch::Tensor &output,
                    float *sums) {
  const int64_t rows = output.size(0);
  const int64_t width = output.size(1);
  // Rows go on the x dimension of the grid, which allows up to 2^31 - 1 of them.
  const dim3 grid(rows, (width + THREADS - 1) / THREADS);
  scatter_add_kernel<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      positions.data_ptr<int>(), starts.data_ptr<int>(), values.data_ptr<float>(),
      inputs.data_ptr<float>(), output.data_ptr<float>(), sums,
      static_cast<int>(values.size(1)), static_cast<int>(width));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor scatter_add(torch::Tensor indices, torch::Tensor values,
                          torch::Tensor inputs, int64_t rows) {
  check_selections("scatter_add", indices, values, inputs, rows);
  const int64_t width = inputs.size(1);
  if (indices.numel() == 0 || rows == 0 || width == 0)
    return torch::zeros({rows, width}, inputs.options());
  const c10::cuda::CUDAGuard guard(inputs.device());
  const auto order = sort_by_latent(indices, rows);
  auto output = torch::empty({rows, width}, inputs.options());
  scatter_sorted(order[0], order[1], values, inputs, output, nullptr);
  return output;
}

// The fused encoder backward. Returns the encoder weight gradient, which is scatter_add(indices,
// gradient, inputs, rows), and the bias gradient, the sum of the gradient entries of each row.
// `strategy` is "sort" or "chunk", which use the order from sort_by_latent in `positions` and
// `starts`, or "atomic" or "range", which ignore them. The chunk strategy runs the sort kernel,
// because that kernel already splits each latent's row across width / THREADS blocks and its loads
// of the input rows are coalesced.
std::vector<torch::Tensor> encode_backward(torch::Tensor indices, torch::Tensor gradient,
                                           torch::Tensor inputs, int64_t rows,
                                           torch::Tensor positions, torch::Tensor starts,
                                           std::string strategy) {
  check_selections("encode_backward", indices, gradient, inputs, rows);
  TORCH_CHECK(strategy == "sort" || strategy == "chunk" || strategy == "atomic" || strategy == "range",
              "encode_backward: the strategy must be sort, chunk, atomic or range, got ", strategy);
  const int64_t width = inputs.size(1);
  auto bias_gradient = torch::zeros({rows}, inputs.options());
  if (indices.numel() == 0 || rows == 0 || width == 0)
    return {torch::zeros({rows, width}, inputs.options()), bias_gradient};
  const c10::cuda::CUDAGuard guard(inputs.device());
  if (strategy == "atomic") {
    auto output = torch::zeros({rows, width}, inputs.options());
    AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "encode_backward", [&] {
      scatter_add_atomic_kernel<index_t><<<indices.size(0), THREADS, 0,
                                           at::cuda::getCurrentCUDAStream()>>>(
          indices.data_ptr<index_t>(), gradient.data_ptr<float>(), inputs.data_ptr<float>(),
          output.data_ptr<float>(), bias_gradient.data_ptr<float>(),
          static_cast<int>(indices.size(1)), static_cast<int>(width));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {output, bias_gradient};
  }
  if (strategy == "range") {
    const int span = range_span(width);
    const auto buckets = bucket_by_range(indices, rows, span);
    auto output = torch::empty({rows, width}, inputs.options());
    const int ranges = static_cast<int>((rows + span - 1) / span);
    const int bytes = static_cast<int>((span * width + span) * sizeof(float));
    AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "encode_backward", [&] {
      encode_backward_range_kernel<index_t><<<ranges, THREADS, bytes, at::cuda::getCurrentCUDAStream()>>>(
          buckets[0].data_ptr<int>(), buckets[1].data_ptr<int>(), indices.data_ptr<index_t>(),
          gradient.data_ptr<float>(), inputs.data_ptr<float>(), output.data_ptr<float>(),
          bias_gradient.data_ptr<float>(), static_cast<int>(indices.size(1)), static_cast<int>(width),
          span, static_cast<int>(rows));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {output, bias_gradient};
  }
  TORCH_CHECK(positions.numel() == indices.numel() && starts.numel() == rows + 1,
              "encode_backward: positions and starts must come from sort_by_latent");
  auto output = torch::empty({rows, width}, inputs.options());
  scatter_sorted(positions, starts, gradient, inputs, output, bias_gradient.data_ptr<float>());
  return {output, bias_gradient};
}
