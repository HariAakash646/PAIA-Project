// sparse_dot computes, for every token t and selected latent j,
//
//   output[t, j] = sum over c of inputs[t, c] * weights[indices[t, j], c]
//
// inputs   (tokens, width)     float32         one row per token, so width = d_in
// weights  (latents, width)    float32         one row per latent, so latents = d_sae
// indices  (tokens, selected)  int32 or int64  the latents that top-k selected for each token
// output   (tokens, selected)  float32
//
// The kernel reads one weight row for every selection, and the tokens select their rows almost at
// random. The weight matrix is larger than the L2 cache, so a row that one token reads is usually
// gone before another token reads it again. The work is therefore split into slices of SLICE
// columns, one launch per slice, so only latents x SLICE weights are in use at once. Each launch
// adds the dot products over its slice into the output: the first launch writes the output, and
// the later ones add to it. SLICE is the widest of 32, 64 and 128 columns for which that part of the
// matrix fits in half of the L2 cache, and 32 if none does. The output has only tokens x selected
// elements, so writing it once per slice costs little.
//
// Within a launch, a group of SLICE / VEC neighbouring threads computes one output element. Each
// thread multiplies VEC neighbouring columns, and a shuffle within the group adds the partial sums.
// VEC is 4 when the width and the addresses allow float4 loads, and 1 otherwise. The groups of a
// block take neighbouring elements, which mostly belong to one token and share its input row. No
// two groups write the same element and the slices are added in order, so the kernel needs no
// atomics and its result is deterministic.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

constexpr int THREADS = 128; // Threads per block.
constexpr int MIN_SLICE = 32; // The narrowest slice, in columns.

template <typename index_t, int VEC, int SLICE>
__global__ void sparse_dot_kernel(const float *__restrict__ inputs,
                                  const float *__restrict__ weights,
                                  const index_t *__restrict__ indices,
                                  float *__restrict__ output, int64_t elements,
                                  int selected, int width, int first_column) {
  constexpr int LANES = SLICE / VEC;       // Threads per output element.
  constexpr int ELEMENTS = THREADS / LANES; // Output elements per block.
  static_assert(LANES <= 32 && 32 % LANES == 0, "a group must lie within one warp");
  const int lane = threadIdx.x % LANES;
  const int column = first_column + lane * VEC;

  // The grid holds about as many blocks as the GPU runs at once, and each block steps through the
  // elements, so few blocks are started. `base` is the same for every thread of a block, so all
  // threads run the same number of iterations and take part in every shuffle.
  for (int64_t base = static_cast<int64_t>(blockIdx.x) * ELEMENTS; base < elements;
       base += static_cast<int64_t>(gridDim.x) * ELEMENTS) {
    const int64_t element = base + threadIdx.x / LANES;
    // A thread with no columns adds zero instead of skipping the shuffle. The width is a multiple of
    // VEC, so a thread's VEC columns are either all inside the width or all outside.
    float sum = 0.0f;
    if (element < elements && column < width) {
      const int64_t token = element / selected;
      // The row number is 64-bit so that row * width cannot overflow.
      const int64_t row = indices[element];
      const float *input = inputs + token * width + column;
      const float *weight = weights + row * width + column;
      if constexpr (VEC == 4) {
        const float4 x = *reinterpret_cast<const float4 *>(input);
        const float4 w = *reinterpret_cast<const float4 *>(weight);
        sum = x.x * w.x + x.y * w.y + x.z * w.z + x.w * w.w;
      } else {
        sum = input[0] * weight[0];
      }
    }
    for (int offset = LANES / 2; offset > 0; offset /= 2)
      sum += __shfl_down_sync(0xffffffffu, sum, offset, LANES);

    if (lane == 0 && element < elements)
      output[element] = first_column == 0 ? sum : output[element] + sum;
  }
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
static void launch(const torch::Tensor &inputs, const torch::Tensor &weights,
                   const torch::Tensor &indices, torch::Tensor &output,
                   cudaStream_t stream) {
  constexpr int ELEMENTS = THREADS / (SLICE / VEC);
  const int64_t elements = indices.numel();
  const int width = static_cast<int>(inputs.size(1));
  // One block per group of ELEMENTS output elements, but no more blocks than the GPU runs at once.
  const auto *properties = at::cuda::getCurrentDeviceProperties();
  const int64_t resident = static_cast<int64_t>(properties->multiProcessorCount) *
                           (properties->maxThreadsPerMultiProcessor / THREADS);
  const unsigned int blocks =
      static_cast<unsigned int>(std::min((elements + ELEMENTS - 1) / ELEMENTS, resident));
  for (int first_column = 0; first_column < width; first_column += SLICE) {
    sparse_dot_kernel<index_t, VEC, SLICE><<<blocks, THREADS, 0, stream>>>(
        inputs.data_ptr<float>(), weights.data_ptr<float>(),
        indices.data_ptr<index_t>(), output.data_ptr<float>(), elements,
        static_cast<int>(indices.size(1)), width, first_column);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

template <typename index_t, int VEC>
static void launch(int slice, const torch::Tensor &inputs,
                   const torch::Tensor &weights, const torch::Tensor &indices,
                   torch::Tensor &output, cudaStream_t stream) {
  // A group must fit in one warp, so without float4 loads a slice has at most 32 columns.
  if constexpr (VEC == 1)
    launch<index_t, VEC, MIN_SLICE>(inputs, weights, indices, output, stream);
  else if (slice == 128)
    launch<index_t, VEC, 128>(inputs, weights, indices, output, stream);
  else if (slice == 64)
    launch<index_t, VEC, 64>(inputs, weights, indices, output, stream);
  else
    launch<index_t, VEC, MIN_SLICE>(inputs, weights, indices, output, stream);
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
  TORCH_CHECK(selected <= INT_MAX && width <= INT_MAX &&
                  indices.numel() / (THREADS / MIN_SLICE) < (int64_t{1} << 31),
              "sparse_dot: too many selected latents, tokens or columns");

  auto output = torch::empty({tokens, selected}, inputs.options());
  if (output.numel() == 0)
    return output;
  // With no columns, every dot product is an empty sum.
  if (width == 0)
    return output.zero_();

  const c10::cuda::CUDAGuard guard(inputs.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int slice = slice_width(weights.size(0), weights.get_device());
  // float4 loads need every row, and so the width, to start at a multiple of 16 bytes.
  const bool vectorized = width % 4 == 0 && aligned(inputs.data_ptr()) &&
                          aligned(weights.data_ptr());

  AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "sparse_dot", [&] {
    if (vectorized)
      launch<index_t, 4>(slice, inputs, weights, indices, output, stream);
    else
      launch<index_t, 1>(slice, inputs, weights, indices, output, stream);
  });
  return output;
}
