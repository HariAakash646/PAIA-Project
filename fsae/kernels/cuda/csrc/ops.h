// The operators and their schemas.

#pragma once

#include <torch/library.h>
#include <torch/torch.h>

#include <string>
#include <vector>

torch::Tensor sparse_decode(torch::Tensor indices, torch::Tensor values, torch::Tensor weights);
torch::Tensor decode_tiles(torch::Tensor indices, torch::Tensor values, torch::Tensor weights);
torch::Tensor sparse_dot(torch::Tensor inputs, torch::Tensor weights, torch::Tensor indices);
torch::Tensor scatter_add(torch::Tensor indices, torch::Tensor values, torch::Tensor inputs, int64_t rows);
std::vector<torch::Tensor> encode_candidates(torch::Tensor inputs, torch::Tensor weights,
                                             torch::Tensor bias, torch::Tensor scales,
                                             double threshold, int64_t capacity, torch::Tensor dead,
                                             double auxiliary_threshold, int64_t auxiliary_capacity);
std::vector<torch::Tensor> encode_tiles(torch::Tensor inputs, torch::Tensor weights, torch::Tensor bias,
                                        torch::Tensor scales, int64_t keep, torch::Tensor dead,
                                        int64_t auxiliary_keep);
std::vector<torch::Tensor> sort_by_latent(torch::Tensor indices, int64_t rows);
std::vector<torch::Tensor> decode_backward(torch::Tensor indices, torch::Tensor values,
                                           torch::Tensor gradient, torch::Tensor weights,
                                           torch::Tensor positions, torch::Tensor starts,
                                           std::string strategy);
std::vector<torch::Tensor> encode_backward(torch::Tensor indices, torch::Tensor gradient,
                                           torch::Tensor inputs, int64_t rows,
                                           torch::Tensor positions, torch::Tensor starts,
                                           std::string strategy);

#define FUSED_SAE_OPERATORS(ops)                                                                     \
  ops.def("sparse_decode(Tensor indices, Tensor values, Tensor weights) -> Tensor");                \
  ops.impl("sparse_decode", torch::kCUDA, &sparse_decode);                                          \
  ops.def("decode_tiles(Tensor indices, Tensor values, Tensor weights) -> Tensor");                 \
  ops.impl("decode_tiles", torch::kCUDA, &decode_tiles);                                            \
  ops.def("sparse_dot(Tensor inputs, Tensor weights, Tensor indices) -> Tensor");                   \
  ops.impl("sparse_dot", torch::kCUDA, &sparse_dot);                                                \
  ops.def("scatter_add(Tensor indices, Tensor values, Tensor inputs, int rows) -> Tensor");         \
  ops.impl("scatter_add", torch::kCUDA, &scatter_add);                                              \
  ops.def("encode_candidates(Tensor inputs, Tensor weights, Tensor bias, Tensor scales, "           \
          "float threshold, int capacity, Tensor dead, float auxiliary_threshold, "                 \
          "int auxiliary_capacity) -> Tensor[]");                                                   \
  ops.impl("encode_candidates", torch::kCUDA, &encode_candidates);                                  \
  ops.def("encode_tiles(Tensor inputs, Tensor weights, Tensor bias, Tensor scales, int keep, "      \
          "Tensor dead, int auxiliary_keep) -> Tensor[]");                                          \
  ops.impl("encode_tiles", torch::kCUDA, &encode_tiles);                                            \
  ops.def("sort_by_latent(Tensor indices, int rows) -> Tensor[]");                                  \
  ops.impl("sort_by_latent", torch::kCUDA, &sort_by_latent);                                        \
  ops.def("decode_backward(Tensor indices, Tensor values, Tensor gradient, Tensor weights, "        \
          "Tensor positions, Tensor starts, str strategy) -> Tensor[]");                            \
  ops.impl("decode_backward", torch::kCUDA, &decode_backward);                                      \
  ops.def("encode_backward(Tensor indices, Tensor gradient, Tensor inputs, int rows, "              \
          "Tensor positions, Tensor starts, str strategy) -> Tensor[]");                            \
  ops.impl("encode_backward", torch::kCUDA, &encode_backward);
