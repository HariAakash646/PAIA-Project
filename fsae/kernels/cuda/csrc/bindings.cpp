// The Python module of the CUDA kernels. Each kernel is defined in its own .cu file.

#include <torch/extension.h>

torch::Tensor decode_tiles(torch::Tensor indices, torch::Tensor values,
                           torch::Tensor weights);
torch::Tensor sparse_decode(torch::Tensor indices, torch::Tensor values,
                            torch::Tensor weights);
torch::Tensor sparse_dot(torch::Tensor inputs, torch::Tensor weights,
                         torch::Tensor indices);
torch::Tensor scatter_add(torch::Tensor indices, torch::Tensor values,
                          torch::Tensor inputs, int64_t rows);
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("sparse_decode", &sparse_decode,
             "Sums the selected weight rows of each token, scaled by their values.",
             py::arg("indices"), py::arg("values"), py::arg("weights"));
  module.def("decode_tiles", &decode_tiles,
             "Computes sparse_decode with the selections of each tile of 16 tokens sorted by latent.",
             py::arg("indices"), py::arg("values"), py::arg("weights"));
  module.def("sparse_dot", &sparse_dot,
             "Takes the dot product of each token's input row with every weight row it selected.",
             py::arg("inputs"), py::arg("weights"), py::arg("indices"));
  module.def("scatter_add", &scatter_add,
             "Adds each token's input row, scaled by its values, into every row it selected.",
             py::arg("indices"), py::arg("values"), py::arg("inputs"), py::arg("rows"));
  module.def("encode_candidates", &encode_candidates,
             "Keeps the encoder pre-activations of each token that lie above a threshold.",
             py::arg("inputs"), py::arg("weights"), py::arg("bias"), py::arg("scales"),
             py::arg("threshold"), py::arg("capacity"), py::arg("dead"),
             py::arg("auxiliary_threshold"), py::arg("auxiliary_capacity"));
  module.def("encode_tiles", &encode_tiles,
             "Keeps the largest encoder pre-activations of each token in each tile of 128 latents.",
             py::arg("inputs"), py::arg("weights"), py::arg("bias"), py::arg("scales"), py::arg("keep"),
             py::arg("dead"), py::arg("auxiliary_keep"));
  module.def("sort_by_latent", &sort_by_latent,
             "Sorts the positions of the selections by latent and finds where each latent starts.",
             py::arg("indices"), py::arg("rows"));
  module.def("decode_backward", &decode_backward,
             "Computes the value and weight gradients of sparse_decode in one launch.",
             py::arg("indices"), py::arg("values"), py::arg("gradient"), py::arg("weights"),
             py::arg("positions"), py::arg("starts"), py::arg("strategy"));
  module.def("encode_backward", &encode_backward,
             "Computes the encoder weight and bias gradients in one launch.",
             py::arg("indices"), py::arg("gradient"), py::arg("inputs"), py::arg("rows"),
             py::arg("positions"), py::arg("starts"), py::arg("strategy"));
}
