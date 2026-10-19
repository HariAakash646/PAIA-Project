// sparse_decode computes, for every token t and column c,
//
//   output[t, c] = sum over j of values[t, j] * weights[indices[t, j], c]
//
// indices  (tokens, selected)  int32 or int64  the latents that top-k selected for each token
// values   (tokens, selected)  float32         the activations of those latents
// weights  (latents, width)    float32         one row per latent, so latents = d_sae, width = d_in
// output   (tokens, width)     float32
//
// The grid has one block row per token and enough blocks across to cover the width. Each thread
// computes one output element and loops over the selected latents of its token. No two threads
// write the same element, so the kernel needs no atomics and its result is deterministic.
// Neighbouring threads read neighbouring columns of the same weight row, so every load of weights
// is coalesced.
//
// Every thread of a block reads all indices and values of the block's token. The block therefore
// copies them into shared memory first, TILE entries at a time.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

constexpr int THREADS = 128; // Threads per block, which is also columns per block.
constexpr int TILE = 128;    // Selected latents copied into shared memory per pass.

static_assert(TILE <= THREADS,
              "each thread copies at most one latent, so TILE must not exceed THREADS");

template <typename index_t>
__global__ void sparse_decode_kernel(const index_t *__restrict__ indices,
                                     const float *__restrict__ values,
                                     const float *__restrict__ weights,
                                     float *__restrict__ output, int selected,
                                     int width) {
  const int64_t token = blockIdx.x;
  // A thread whose column is past the width must not return early. It still copies its share of
  // the tile and takes part in __syncthreads().
  const int column = blockIdx.y * blockDim.x + threadIdx.x;

  const index_t *token_indices = indices + token * selected;
  const float *token_values = values + token * selected;
  __shared__ int64_t tile_indices[TILE];
  __shared__ float tile_values[TILE];

  float sum = 0.0f;
  for (int start = 0; start < selected; start += TILE) {
    if (start + threadIdx.x < selected && threadIdx.x < TILE) {
      tile_indices[threadIdx.x] =
          static_cast<int64_t>(token_indices[start + threadIdx.x]);
      tile_values[threadIdx.x] = token_values[start + threadIdx.x];
    }
    __syncthreads();
    for (int j = 0; j < TILE && start + j < selected; ++j) {
      if (column >= width)
        continue;
      // The row number is 64-bit so that row * width cannot overflow.
      const int64_t row = tile_indices[j];
      sum += tile_values[j] * weights[row * width + column];
    }
    __syncthreads();
  }
  if (column < width)
    output[token * width + column] = sum;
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
  TORCH_CHECK(selected <= INT_MAX && width <= 65535 * THREADS,
              "sparse_decode: too many selected latents or too wide");

  auto output = torch::empty({tokens, width}, values.options());
  if (tokens == 0 || width == 0)
    return output;

  const c10::cuda::CUDAGuard guard(weights.device());
  // Tokens go on the x dimension of the grid, which allows up to 2^31 - 1 of them.
  const dim3 grid(tokens, (width + THREADS - 1) / THREADS);
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "sparse_decode", [&] {
    sparse_decode_kernel<index_t><<<grid, THREADS, 0, stream>>>(
        indices.data_ptr<index_t>(), values.data_ptr<float>(),
        weights.data_ptr<float>(), output.data_ptr<float>(),
        static_cast<int>(selected), static_cast<int>(width));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

// Move this to bindings.cpp once sparse_dot and scatter_add exist.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("sparse_decode", &sparse_decode,
             "Sums the selected weight rows of each token, scaled by their values.",
             py::arg("indices"), py::arg("values"), py::arg("weights"));
}
