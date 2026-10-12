#include <torch/extension.h>

namespace postproc {
at::Tensor iou_matrix(const at::Tensor& a, const at::Tensor& b);
at::Tensor greedy_match(const at::Tensor& iou, double threshold);
}  // namespace postproc

// All ops enqueue on PyTorch's current CUDA stream and never synchronize the
// device.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("iou_matrix", &postproc::iou_matrix,
        "IoU between a (N,4) and b (M,4) xyxy boxes -> (N,M) float32",
        py::arg("a"), py::arg("b"));
  m.def("greedy_match", &postproc::greedy_match,
        "Greedy row->column assignment on an IoU matrix. Returns (N,) int64, -1 = unmatched",
        py::arg("iou"), py::arg("threshold"));
}
