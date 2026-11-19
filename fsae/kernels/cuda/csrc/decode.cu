// sparse_decode computes, for every token t and column c,
//
//   output[t, c] = sum over j of values[t, j] * weights[indices[t, j], c]
//
// indices  (tokens, selected)  int32 or int64  the latents that top-k selected for each token
// values   (tokens, selected)  float32         the activations of those latents
// weights  (latents, width)    float32         one row per latent, so latents = d_sae, width = d_in
// output   (tokens, width)     float32
//
// The kernel reads one weight row for every selection, and the tokens select their rows almost at
// random. The weight matrix is larger than the L2 cache, so a row that one token reads is usually
// gone before another token reads it again. The kernel therefore works on a slice of SLICE columns
// at a time. The grid has one block column per slice, and the blocks of one slice cover all tokens
// and run before the blocks of the next slice, so only latents x SLICE weights are in use at once.
// SLICE is the widest of 32, 64 and 128 columns for which that part of the matrix fits in half of
// the L2 cache, and 32 if none does.
//
// Each thread computes VEC neighbouring output elements of one token and loops over the token's
// selected latents. VEC is 4 when the width and the addresses allow float4 loads, and 1 otherwise.
// The SLICE / VEC threads of one token read neighbouring columns of the same weight row, so every
// load of weights is coalesced. No two threads write the same element and every element adds its
// terms in the order of j, so the kernel needs no atomics and its result is deterministic.
//
// The shared-row decoder, decode_tiles, computes the same output with one block per tile of
// TILE_TOKENS tokens and THREADS columns. The block sorts the tile's selections by latent with a
// CUB block radix sort, so the selections of one latent are next to each other. Each distinct
// latent's weight row is then read once for the whole tile, and each thread adds it, times each
// selection's value, into the rows of a TILE_TOKENS x THREADS tile of sums in shared memory. Each
// thread owns one column of that tile, so the sums need no atomics. The terms of an element are
// added in the order of the sorted latents, so the result is deterministic but rounds differently
// from sparse_decode.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

constexpr int THREADS = 128;
constexpr int MIN_SLICE = 32;

template <typename index_t, int VEC, int SLICE>
__global__ void sparse_decode_kernel(const index_t *__restrict__ indices,
                                     const float *__restrict__ values,
                                     const float *__restrict__ weights,
                                     float *__restrict__ output, int64_t tokens,
                                     int selected, int width) {
  // LANES threads compute one token, and a block computes TOKENS tokens.
  constexpr int LANES = SLICE / VEC;
  constexpr int TOKENS = THREADS / LANES;
  const int64_t token = static_cast<int64_t>(blockIdx.x) * TOKENS + threadIdx.x / LANES;
  const int column = blockIdx.y * SLICE + (threadIdx.x % LANES) * VEC;
  // The kernel has no __syncthreads(), so a thread with no elements can return early. The width is
  // a multiple of VEC, so a thread's VEC elements are either all inside the width or all outside.
  if (token >= tokens || column >= width)
    return;

  const index_t *token_indices = indices + token * selected;
  const float *token_values = values + token * selected;
  float sum[VEC] = {};
  // The loads of different selections do not depend on each other, so unrolling keeps several of
  // them in flight.
#pragma unroll 4
  for (int j = 0; j < selected; ++j) {
    // The row number is 64-bit so that row * width cannot overflow.
    const int64_t row = token_indices[j];
    const float value = token_values[j];
    const float *weight = weights + row * width + column;
    if constexpr (VEC == 4) {
      const float4 w = *reinterpret_cast<const float4 *>(weight);
      sum[0] += value * w.x;
      sum[1] += value * w.y;
      sum[2] += value * w.z;
      sum[3] += value * w.w;
    } else {
      sum[0] += value * weight[0];
    }
  }

  float *out = output + token * width + column;
  if constexpr (VEC == 4)
    *reinterpret_cast<float4 *>(out) = make_float4(sum[0], sum[1], sum[2], sum[3]);
  else
    out[0] = sum[0];
}

// Returns the widest slice, of at most 128 columns, whose part of the weight matrix fits in half of
// the L2 cache, or MIN_SLICE if even that does not fit.
static int slice_width(int64_t latents, int device) {
  const int64_t budget = at::cuda::getDeviceProperties(device)->l2CacheSize / 2;
  for (int slice : {128, 64})
    if (latents * slice * static_cast<int64_t>(sizeof(float)) <= budget)
      return slice;
  return MIN_SLICE;
}

static bool aligned(const void *pointer) {
  return reinterpret_cast<uintptr_t>(pointer) % sizeof(float4) == 0;
}

template <typename index_t, int VEC, int SLICE>
static void launch(const torch::Tensor &indices, const torch::Tensor &values,
                   const torch::Tensor &weights, torch::Tensor &output,
                   cudaStream_t stream) {
  constexpr int TOKENS = THREADS / (SLICE / VEC);
  const int64_t tokens = indices.size(0);
  const int64_t width = weights.size(1);
  // Tokens go on the x dimension of the grid, which allows up to 2^31 - 1 blocks. The blocks of one
  // slice have neighbouring numbers, so they run together.
  const dim3 grid((tokens + TOKENS - 1) / TOKENS, (width + SLICE - 1) / SLICE);
  sparse_decode_kernel<index_t, VEC, SLICE><<<grid, THREADS, 0, stream>>>(
      indices.data_ptr<index_t>(), values.data_ptr<float>(),
      weights.data_ptr<float>(), output.data_ptr<float>(), tokens,
      static_cast<int>(indices.size(1)), static_cast<int>(width));
}

template <typename index_t, int VEC>
static void launch(int slice, const torch::Tensor &indices,
                   const torch::Tensor &values, const torch::Tensor &weights,
                   torch::Tensor &output, cudaStream_t stream) {
  if (slice == 128)
    launch<index_t, VEC, 128>(indices, values, weights, output, stream);
  else if (slice == 64)
    launch<index_t, VEC, 64>(indices, values, weights, output, stream);
  else
    launch<index_t, VEC, 32>(indices, values, weights, output, stream);
}

torch::Tensor sparse_decode(torch::Tensor indices, torch::Tensor values,
                            torch::Tensor weights) {
  TORCH_CHECK(indices.is_cuda() && values.is_cuda() && weights.is_cuda(),
              "sparse_decode: all inputs must be CUDA tensors");
  TORCH_CHECK(indices.device() == values.device() &&
                  indices.device() == weights.device(),
              "sparse_decode: inputs are on different devices");
  TORCH_CHECK(indices.dim() == 2 && values.dim() == 2 && weights.dim() == 2,
              "sparse_decode: indices, values and weights must be 2-D");
  TORCH_CHECK(indices.sizes() == values.sizes(),
              "sparse_decode: indices and values must have the same shape, got ",
              indices.sizes(), " and ", values.sizes());
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 ||
                  indices.scalar_type() == torch::kInt64,
              "sparse_decode: indices must be int32 or int64, got ",
              indices.scalar_type());
  TORCH_CHECK(values.scalar_type() == torch::kFloat32 &&
                  weights.scalar_type() == torch::kFloat32,
              "sparse_decode: values and weights must be float32");
  TORCH_CHECK(indices.is_contiguous() && values.is_contiguous() &&
                  weights.is_contiguous(),
              "sparse_decode: inputs must be contiguous");

  const int64_t tokens = indices.size(0);
  const int64_t selected = indices.size(1);
  const int64_t width = weights.size(1);
  TORCH_CHECK(selected <= INT_MAX && width <= int64_t{65535} * MIN_SLICE,
              "sparse_decode: too many selected latents or too wide");

  auto output = torch::empty({tokens, width}, values.options());
  if (tokens == 0 || width == 0)
    return output;

  const c10::cuda::CUDAGuard guard(weights.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int slice = slice_width(weights.size(0), weights.get_device());
  // float4 loads need every row, and so the width, to start at a multiple of 16 bytes.
  const bool vectorized = width % 4 == 0 && aligned(weights.data_ptr()) &&
                          aligned(output.data_ptr());

  AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "sparse_decode", [&] {
    if (vectorized)
      launch<index_t, 4>(slice, indices, values, weights, output, stream);
    else
      launch<index_t, 1>(slice, indices, values, weights, output, stream);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

// A decode_tiles block handles TILE_TOKENS tokens. TOKEN_BITS is log2(TILE_TOKENS), the number of
// low bits of a sort key that hold the token. A thread loads the rows of PREFETCH distinct latents
// at once.
constexpr int TILE_TOKENS = 16;
constexpr int TOKEN_BITS = 4;
constexpr int PREFETCH = 4;

// One block handles tokens [blockIdx.x * TILE_TOKENS, +TILE_TOKENS) and columns
// [blockIdx.y * THREADS, +THREADS). A tile has at most THREADS * ITEMS selections.
template <typename index_t, int ITEMS>
__global__ void __launch_bounds__(THREADS)
    decode_tiles_kernel(const index_t *__restrict__ indices,
                        const float *__restrict__ values,
                        const float *__restrict__ weights,
                        float *__restrict__ output, int64_t tokens,
                        int selected, int width, int key_bits) {
  constexpr int ENTRIES = THREADS * ITEMS;
  using Sort = cub::BlockRadixSort<unsigned, THREADS, ITEMS, float>;
  using Scan = cub::BlockScan<int, THREADS>;
  __shared__ union {
    typename Sort::TempStorage sort;
    typename Scan::TempStorage scan;
  } temporary;
  // A sort key is latent * TILE_TOKENS + token, with the token's position inside the tile.
  __shared__ unsigned keys[ENTRIES];
  __shared__ float entry_values[ENTRIES];
  // The distinct latents of the tile in increasing order, and where each one's selections start.
  __shared__ unsigned latents[ENTRIES];
  __shared__ int starts[ENTRIES + 1];
  __shared__ float sums[TILE_TOKENS][THREADS];

  const int64_t first = static_cast<int64_t>(blockIdx.x) * TILE_TOKENS;
  const int tile_tokens = tokens - first < TILE_TOKENS ? static_cast<int>(tokens - first) : TILE_TOKENS;
  const int count = tile_tokens * selected;

  // Each thread loads ITEMS neighbouring selections. The unused slots get the largest key, so the
  // stable sort leaves them after every selection.
  unsigned thread_keys[ITEMS];
  float thread_values[ITEMS];
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int entry = threadIdx.x * ITEMS + i;
    if (entry < count) {
      const int64_t position = first * selected + entry;
      thread_keys[i] = static_cast<unsigned>(indices[position]) << TOKEN_BITS |
                       static_cast<unsigned>(entry / selected);
      thread_values[i] = values[position];
    } else {
      thread_keys[i] = 0xffffffffu;
      thread_values[i] = 0.0f;
    }
  }
  Sort(temporary.sort).Sort(thread_keys, thread_values, 0, key_bits);
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    keys[threadIdx.x * ITEMS + i] = thread_keys[i];
    entry_values[threadIdx.x * ITEMS + i] = thread_values[i];
  }
  __syncthreads();

  // A selection starts a run if its latent differs from the previous selection's latent. The
  // exclusive sum of these flags numbers the runs.
  int heads[ITEMS];
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int entry = threadIdx.x * ITEMS + i;
    heads[i] = entry < count &&
               (entry == 0 || keys[entry] >> TOKEN_BITS != keys[entry - 1] >> TOKEN_BITS);
  }
  int runs_before[ITEMS];
  int runs;
  Scan(temporary.scan).ExclusiveSum(heads, runs_before, runs);
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    if (heads[i]) {
      const int entry = threadIdx.x * ITEMS + i;
      latents[runs_before[i]] = keys[entry] >> TOKEN_BITS;
      starts[runs_before[i]] = entry;
    }
  }
  if (threadIdx.x == 0)
    starts[runs] = count;
  // Each thread zeroes and later reads only its own column of sums, so the barrier below is needed
  // only for latents and starts.
#pragma unroll
  for (int token = 0; token < TILE_TOKENS; ++token)
    sums[token][threadIdx.x] = 0.0f;
  __syncthreads();

  const int column = blockIdx.y * THREADS + threadIdx.x;
  if (column >= width)
    return;
  // The loads of PREFETCH distinct rows do not depend on each other, so they are issued together.
  for (int run = 0; run < runs; run += PREFETCH) {
    float row[PREFETCH];
#pragma unroll
    for (int q = 0; q < PREFETCH; ++q)
      row[q] = run + q < runs
                   ? weights[static_cast<int64_t>(latents[run + q]) * width + column]
                   : 0.0f;
#pragma unroll
    for (int q = 0; q < PREFETCH; ++q) {
      if (run + q >= runs)
        break;
      for (int entry = starts[run + q]; entry < starts[run + q + 1]; ++entry)
        sums[keys[entry] & (TILE_TOKENS - 1)][threadIdx.x] += entry_values[entry] * row[q];
    }
  }
  for (int token = 0; token < tile_tokens; ++token)
    output[(first + token) * width + column] = sums[token][threadIdx.x];
}

template <typename index_t, int ITEMS>
static void launch_tiles(const torch::Tensor &indices, const torch::Tensor &values,
                         const torch::Tensor &weights, torch::Tensor &output,
                         cudaStream_t stream) {
  const int64_t tokens = indices.size(0);
  const int64_t width = weights.size(1);
  int key_bits = TOKEN_BITS;
  while ((int64_t{1} << key_bits) < weights.size(0) * TILE_TOKENS)
    ++key_bits;
  const dim3 grid((tokens + TILE_TOKENS - 1) / TILE_TOKENS, (width + THREADS - 1) / THREADS);
  decode_tiles_kernel<index_t, ITEMS><<<grid, THREADS, 0, stream>>>(
      indices.data_ptr<index_t>(), values.data_ptr<float>(),
      weights.data_ptr<float>(), output.data_ptr<float>(), tokens,
      static_cast<int>(indices.size(1)), static_cast<int>(width), key_bits);
}

// decode_tiles takes the inputs of sparse_decode and returns the same sum. A tile of 16 tokens holds
// 16 * selected selections, and a block holds at most THREADS * 8 = 1,024 of them, so decode_tiles
// handles up to 64 selected latents per token and calls sparse_decode above that.
torch::Tensor decode_tiles(torch::Tensor indices, torch::Tensor values,
                           torch::Tensor weights) {
  const int64_t selected = indices.dim() == 2 ? indices.size(1) : 0;
  if (selected > 8 * 8 || weights.size(0) > (int64_t{1} << (32 - TOKEN_BITS)) - 1)
    return sparse_decode(indices, values, weights);
  TORCH_CHECK(indices.is_cuda() && values.is_cuda() && weights.is_cuda(),
              "decode_tiles: all inputs must be CUDA tensors");
  TORCH_CHECK(indices.device() == values.device() &&
                  indices.device() == weights.device(),
              "decode_tiles: inputs are on different devices");
  TORCH_CHECK(indices.dim() == 2 && values.dim() == 2 && weights.dim() == 2,
              "decode_tiles: indices, values and weights must be 2-D");
  TORCH_CHECK(indices.sizes() == values.sizes(),
              "decode_tiles: indices and values must have the same shape, got ",
              indices.sizes(), " and ", values.sizes());
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 ||
                  indices.scalar_type() == torch::kInt64,
              "decode_tiles: indices must be int32 or int64, got ",
              indices.scalar_type());
  TORCH_CHECK(values.scalar_type() == torch::kFloat32 &&
                  weights.scalar_type() == torch::kFloat32,
              "decode_tiles: values and weights must be float32");
  TORCH_CHECK(indices.is_contiguous() && values.is_contiguous() &&
                  weights.is_contiguous(),
              "decode_tiles: inputs must be contiguous");
  TORCH_CHECK(weights.size(1) <= int64_t{65535} * THREADS, "decode_tiles: too wide");

  const int64_t tokens = indices.size(0);
  auto output = torch::empty({tokens, weights.size(1)}, values.options());
  if (tokens == 0 || weights.size(1) == 0)
    return output;
  if (selected == 0)
    return output.zero_();

  const c10::cuda::CUDAGuard guard(weights.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  // ITEMS is 4 if THREADS * 4 slots hold the tile's selections, and 8 otherwise.
  AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "decode_tiles", [&] {
    if (selected <= 8 * 4)
      launch_tiles<index_t, 4>(indices, values, weights, output, stream);
    else
      launch_tiles<index_t, 8>(indices, values, weights, output, stream);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
