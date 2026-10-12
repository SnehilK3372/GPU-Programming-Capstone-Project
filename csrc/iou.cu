// Pairwise IoU between two box sets: a (N, 4) x b (M, 4) -> (N, M).
//
// The original kernel stacked tracks and detections into one (N+M) set and
// computed the full (N+M)^2 matrix, then sliced out the N x M block it needed:
// ~4x the work when N ~ M, plus a zeros() memset of the whole thing and a
// cudaDeviceSynchronize() on the legacy default stream. This version computes
// only the rectangular block, writes into uninitialised memory (every element
// is written exactly once), and is enqueued on PyTorch's current stream so it
// orders correctly with surrounding torch ops and never blocks the host.

#include "common.cuh"

namespace postproc {
namespace {

constexpr int kBlockX = 32;  // detections (columns): one warp spans a row segment
constexpr int kBlockY = 8;   // tracks (rows)

// One thread per (a_i, b_j) pair. A warp shares a row and walks 32 consecutive
// columns, so the b loads and the output stores are fully coalesced and the
// a load is a single broadcast. With ~20 FLOPs per 4-byte output the kernel is
// bound by the store bandwidth, so more per-thread reuse would not pay off.
__global__ void iou_matrix_kernel(const float4* __restrict__ a,
                                  const float4* __restrict__ b,
                                  float* __restrict__ out,
                                  int64_t n, int64_t m) {
  const int64_t col = static_cast<int64_t>(blockIdx.x) * kBlockX + threadIdx.x;
  const int64_t row = static_cast<int64_t>(blockIdx.y) * kBlockY + threadIdx.y;
  if (row >= n || col >= m) return;

  const float4 p = __ldg(&a[row]);
  const float4 q = __ldg(&b[col]);
  const float inter = intersection(p, q);
  out[row * m + col] = inter / (box_area(p) + box_area(q) - inter + 1e-6f);
}

}  // namespace

at::Tensor iou_matrix(const at::Tensor& a_in, const at::Tensor& b_in) {
  CHECK_CUDA_BOXES(a_in);
  CHECK_CUDA_BOXES(b_in);
  TORCH_CHECK(a_in.device() == b_in.device(), "a and b must be on the same device");
  c10::cuda::CUDAGuard guard(a_in.device());

  const at::Tensor a = as_float4_boxes(a_in);
  const at::Tensor b = as_float4_boxes(b_in);
  const int64_t n = a.size(0);
  const int64_t m = b.size(0);
  at::Tensor out = at::empty({n, m}, a.options());
  if (n == 0 || m == 0) return out;
  TORCH_CHECK(ceil_div(n, kBlockY) <= 65535, "too many rows for iou_matrix: ", n);

  const dim3 block(kBlockX, kBlockY);
  const dim3 grid(ceil_div(m, kBlockX), ceil_div(n, kBlockY));
  iou_matrix_kernel<<<grid, block, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const float4*>(a.data_ptr<float>()),
      reinterpret_cast<const float4*>(b.data_ptr<float>()),
      out.data_ptr<float>(), n, m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace postproc
