// The Python module of the CUDA kernels. Each kernel is defined in its own .cu file.

#include <torch/extension.h>

torch::Tensor sparse_decode(torch::Tensor indices, torch::Tensor values,
                            torch::Tensor weights);
torch::Tensor sparse_dot(torch::Tensor inputs, torch::Tensor weights,
                         torch::Tensor indices);
torch::Tensor scatter_add(torch::Tensor indices, torch::Tensor values,
                          torch::Tensor inputs, int64_t rows);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("sparse_decode", &sparse_decode,
             "Sums the selected weight rows of each token, scaled by their values.",
             py::arg("indices"), py::arg("values"), py::arg("weights"));
  module.def("sparse_dot", &sparse_dot,
             "Takes the dot product of each token's input row with every weight row it selected.",
             py::arg("inputs"), py::arg("weights"), py::arg("indices"));
  module.def("scatter_add", &scatter_add,
             "Adds each token's input row, scaled by its values, into every row it selected.",
             py::arg("indices"), py::arg("values"), py::arg("inputs"), py::arg("rows"));
}
