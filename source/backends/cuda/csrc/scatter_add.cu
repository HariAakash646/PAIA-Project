// scatter_add computes, for every token t, selected latent j and column c,
//
//   output[indices[t, j], c] += values[t, j] * inputs[t, c]
//
// starting from an output of zeros. It is the weight gradient of the encoder and of the decoder.
//
// indices  (tokens, selected)  int32 or int64  the latents that top-k selected for each token
// values   (tokens, selected)  float32         the scale of each selection
// inputs   (tokens, width)     float32         one row per token, so width = d_in
// output   (rows, width)       float32         one row per latent, so rows = d_sae
//
// The grid has one block row per token and enough blocks across to cover the width, like
// sparse_decode. Each thread reads one element of its token's input row and adds it, scaled, into
// the same column of every row the token selected. Different tokens can select the same row, so the
// additions are atomic. Atomic float additions finish in no fixed order, so the result can differ
// between runs in the last bits. Neighbouring threads add into neighbouring columns of the same row,
// so the atomics are coalesced.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

constexpr int THREADS = 128; // Threads per block, which is also columns per block.

template <typename index_t>
__global__ void scatter_add_kernel(const index_t *__restrict__ indices,
                                   const float *__restrict__ values,
                                   const float *__restrict__ inputs,
                                   float *__restrict__ output, int selected,
                                   int width) {
  const int64_t token = blockIdx.x;
  const int column = blockIdx.y * blockDim.x + threadIdx.x;
  // The kernel has no __syncthreads(), so a thread past the width can return early.
  if (column >= width)
    return;

  const index_t *token_indices = indices + token * selected;
  const float *token_values = values + token * selected;
  const float input = inputs[token * width + column];
  for (int j = 0; j < selected; ++j) {
    // The row number is 64-bit so that row * width cannot overflow.
    const int64_t row = token_indices[j];
    atomicAdd(&output[row * width + column], token_values[j] * input);
  }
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
  TORCH_CHECK(selected <= INT_MAX && width <= 65535 * THREADS,
              "scatter_add: too many selected latents or too wide");

  // The kernel only adds into the output, so it starts from zeros.
  auto output = torch::zeros({rows, width}, inputs.options());
  if (tokens == 0 || selected == 0 || width == 0)
    return output;

  const c10::cuda::CUDAGuard guard(inputs.device());
  // Tokens go on the x dimension of the grid, which allows up to 2^31 - 1 of them.
  const dim3 grid(tokens, (width + THREADS - 1) / THREADS);
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "scatter_add", [&] {
    scatter_add_kernel<index_t><<<grid, THREADS, 0, stream>>>(
        indices.data_ptr<index_t>(), values.data_ptr<float>(),
        inputs.data_ptr<float>(), output.data_ptr<float>(),
        static_cast<int>(selected), static_cast<int>(width));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
