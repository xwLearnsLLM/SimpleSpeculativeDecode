#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "TreeDrafter.h"

namespace py = pybind11;

// Wrapper to handle numpy array conversion
void wrap_new_request(TreeDrafter& self, py::array_t<int> tok_seq) {
    py::buffer_info buf = tok_seq.request();
    if (buf.ndim != 1) {
        throw std::runtime_error("Token sequence must be 1-dimensional");
    }
    const int* ptr = static_cast<const int*>(buf.ptr);
    int n_tokens = static_cast<int>(buf.shape[0]);
    self.new_request(ptr, n_tokens);
}

PYBIND11_MODULE(TreeDrafterPybind, m) {
    m.doc() = "Pybind11 bindings for TreeDrafter";

    py::class_<TreeDrafter>(m, "TreeDrafter")
        .def(py::init<int, int>(),
             py::arg("max_depth_g"),
             py::arg("max_depth_l"))
        .def("new_request", &wrap_new_request,
             py::arg("tok_seq"),
             "Start a new request with a prefill token sequence")
        .def("add_tok", &TreeDrafter::add_tok,
             py::arg("tok"),
             "Add a token during decoding")
        .def("predict", &TreeDrafter::predict,
             "Predict the next token");
}
