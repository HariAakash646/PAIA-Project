#include "sparse_dot.h"
#include <torch/extension.h>

torch::Tensor sparse_decode(torch::Tensor indices, torch::Tensor values,
                            torch::Tensor weights);

// A single module entry point lets operations live in separate translation
// units.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("sparse_decode", &sparse_decode,
             "Sums selected weight rows, scaled by their activation values.",
             py::arg("indices"), py::arg("values"), py::arg("weights"));
  module.def("sparse_dot", &sparse_dot,
             "Computes input dot products at selected weight rows only.",
             py::arg("inputs"), py::arg("weights"), py::arg("indices"));
}
