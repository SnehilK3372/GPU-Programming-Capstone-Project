#pragma once

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>

#define CHECK_CUDA_BOXES(x)                                                    \
  TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor");                     \
  TORCH_CHECK((x).dim() == 2 && (x).size(1) == 4, #x " must have shape (N, 4)")

namespace postproc {

inline int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

// Boxes are read as float4 = (x1, y1, x2, y2). That needs a contiguous fp32
// tensor whose data pointer is 16-byte aligned (a row slice of a contiguous
// (N, 4) tensor always is; an arbitrary storage offset may not be).
inline at::Tensor as_float4_boxes(const at::Tensor& boxes) {
  at::Tensor b = boxes.to(at::kFloat).contiguous();
  if (reinterpret_cast<std::uintptr_t>(b.data_ptr<float>()) % 16 != 0) {
    b = b.clone();
  }
  return b;
}

__device__ __forceinline__ float box_area(const float4& b) {
  return fmaxf(b.z - b.x, 0.f) * fmaxf(b.w - b.y, 0.f);
}

__device__ __forceinline__ float intersection(const float4& a, const float4& b) {
  const float w = fmaxf(fminf(a.z, b.z) - fmaxf(a.x, b.x), 0.f);
  const float h = fmaxf(fminf(a.w, b.w) - fmaxf(a.y, b.y), 0.f);
  return w * h;
}

}  // namespace postproc
