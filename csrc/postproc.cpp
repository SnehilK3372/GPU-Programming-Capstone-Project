#include <torch/extension.h>

namespace postproc {
at::Tensor iou_matrix(const at::Tensor& a, const at::Tensor& b);
at::Tensor nms(const at::Tensor& boxes, const at::Tensor& scores, double iou_threshold);
at::Tensor greedy_match(const at::Tensor& iou, double threshold);
}  // namespace postproc

// All ops enqueue on PyTorch's current CUDA stream and never synchronize the
// device; nms() is the only one that returns to the host (its output length
// depends on the data).
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("iou_matrix", &postproc::iou_matrix,
        "IoU between a (N,4) and b (M,4) xyxy boxes -> (N,M) float32",
        py::arg("a"), py::arg("b"));
  m.def("nms", &postproc::nms,
        "Bitmask NMS. Returns kept indices sorted by decreasing score",
        py::arg("boxes"), py::arg("scores"), py::arg("iou_threshold"));
  m.def("greedy_match", &postproc::greedy_match,
        "Greedy row->column assignment on an IoU matrix. Returns (N,) int64, -1 = unmatched",
        py::arg("iou"), py::arg("threshold"));
}
