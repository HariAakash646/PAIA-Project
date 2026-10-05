// sparse_decode: out[b, d] = sum_j vals[b, j] * W[idx[b, j], d]
//
// idx  (B, K)  int32 or int64   which latents are active for token b
// vals (B, K)  float32          their activations
// W    (N, D)  float32          one row per latent (N = d_sae, D = d_in)
// out  (B, D)  float32

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

constexpr int THREADS =
    128;

constexpr int TILE_K = 128;

constexpr int BLOCKSIZE = 32;

template <typename index_t>
__global__ void sparse_decode_kernel(const index_t *__restrict__ idx,
                                     const float *__restrict__ vals,
                                     const float *__restrict__ W,
                                     float *__restrict__ out, int K, int D) {
  const uint cRow = blockIdx.x;
  const uint cCol = blockIdx.y;

  __shared__ float As[BLOCKSIZE * BLOCKSIZE];
  __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];

  __shared__ float As[BLOCKSIZE * BLOCKSIZE];
  __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];
}

torch::Tensor sparse_decode(torch::Tensor idx, torch::Tensor vals,
                            torch::Tensor W) {
  TORCH_CHECK(idx.is_cuda() && vals.is_cuda() && W.is_cuda(),
              "sparse_decode: all inputs must be CUDA tensors");
  TORCH_CHECK(idx.device() == vals.device() && idx.device() == W.device(),
              "sparse_decode: inputs are on different devices");
  TORCH_CHECK(idx.dim() == 2 && vals.dim() == 2 && W.dim() == 2,
              "sparse_decode: idx, vals and W must be 2-D");
  TORCH_CHECK(idx.sizes() == vals.sizes(),
              "sparse_decode: idx and vals must have the same shape, got ",
              idx.sizes(), " and ", vals.sizes());
  TORCH_CHECK(
      idx.scalar_type() == torch::kInt32 || idx.scalar_type() == torch::kInt64,
      "sparse_decode: idx must be int32 or int64, got ", idx.scalar_type());
  TORCH_CHECK(vals.scalar_type() == torch::kFloat32 &&
                  W.scalar_type() == torch::kFloat32,
              "sparse_decode: vals and W must be float32");
  TORCH_CHECK(idx.is_contiguous() && vals.is_contiguous() && W.is_contiguous(),
              "sparse_decode: inputs must be contiguous");

  const int64_t B = idx.size(0), K = idx.size(1), D = W.size(1);
  TORCH_CHECK(K <= INT_MAX && D <= 65535 * THREADS,
              "sparse_decode: K or D is too large");

  static_assert(TILE_K <= THREADS,
                "TILE_K must be less than orequal to THREADS");

  auto out = torch::empty({B, D}, vals.options());
  if (B == 0 || D == 0)
    return out;

  const c10::cuda::CUDAGuard guard(W.device());
  const dim3 grid(B,
                  (D + THREADS - 1) / THREADS); // B on x: up to 2^31 - 1 tokens
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_INDEX_TYPES(idx.scalar_type(), "sparse_decode", [&] {
    sparse_decode_kernel<index_t><<<grid, THREADS, 0, stream>>>(
        idx.data_ptr<index_t>(), vals.data_ptr<float>(), W.data_ptr<float>(),
        out.data_ptr<float>(), static_cast<int>(K), static_cast<int>(D));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// Move this to bindings.cpp once sparse_dot and scatter_add exist.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sparse_decode", &sparse_decode,
        "out[b] = sum_j vals[b, j] * W[idx[b, j]]", py::arg("idx"),
        py::arg("vals"), py::arg("W"));
}
