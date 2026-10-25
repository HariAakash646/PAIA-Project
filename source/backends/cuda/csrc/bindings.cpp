#include "sparse_dot.h"
#include <torch/extension.h>


// A single module entry point lets operations live in separate translation
// units.
torch::Tensor sparse_decode(torch::Tensor indices, torch::Tensor values,
                            torch::Tensor weights);
torch::Tensor scatter_add(torch::Tensor indices, torch::Tensor values,
                          torch::Tensor inputs, int64_t rows);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("sparse_decode", &sparse_decode,
             "Sums the selected weight rows of each token, scaled by their values.",
             py::arg("indices"), py::arg("values"), py::arg("weights"));
  module.def("scatter_add", &scatter_add,
             "Adds each token's input row, scaled by its values, into every row it selected.",
             py::arg("indices"), py::arg("values"), py::arg("inputs"), py::arg("rows"));
  module.def("sparse_dot", &sparse_dot,
             "Computes input dot products at selected weight rows only.",
             py::arg("inputs"), py::arg("weights"), py::arg("indices"));
}
