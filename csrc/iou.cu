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

constexpr int kThreadsX = 32;  // one warp spans a row segment
constexpr int kThreadsY = 8;
constexpr int kColsPerThread = 4;
constexpr int kRowsPerThread = 4;
constexpr int kTileCols = kThreadsX * kColsPerThread;  // 128 detections per block
constexpr int kTileRows = kThreadsY * kRowsPerThread;  // 32 tracks per block

// Each block stages its 128 b-boxes and 32 a-boxes (with their areas, computed
// once per box instead of once per pair) in shared memory. Each thread then
// computes a 4x4 register tile: 4 rows (strided by 8) x 4 columns (strided by
// 32), so every per-pair step is just intersection, union and one divide, and
// for a fixed row the warp writes 32 consecutive floats per store instruction.
// Interleaving the columns (rather than giving each thread 4 adjacent ones)
// keeps every store coalesced for any M, with no float4 alignment condition.
__global__ void iou_matrix_kernel(const float4* __restrict__ a,
                                  const float4* __restrict__ b,
                                  float* __restrict__ out,
                                  int64_t n, int64_t m) {
  __shared__ float4 sb[kTileCols];
  __shared__ float sb_area[kTileCols];
  __shared__ float4 sa[kTileRows];
  __shared__ float sa_area[kTileRows];

  const int64_t col0 = static_cast<int64_t>(blockIdx.x) * kTileCols;
  const int64_t row0 = static_cast<int64_t>(blockIdx.y) * kTileRows;
  const int tid = threadIdx.y * kThreadsX + threadIdx.x;
  if (tid < kTileCols) {
    const int64_t c = col0 + tid;
    const float4 q = c < m ? __ldg(&b[c]) : make_float4(0.f, 0.f, 0.f, 0.f);
    sb[tid] = q;
    sb_area[tid] = box_area(q);
  } else if (tid < kTileCols + kTileRows) {
    const int64_t r = row0 + tid - kTileCols;
    const float4 p = r < n ? __ldg(&a[r]) : make_float4(0.f, 0.f, 0.f, 0.f);
    sa[tid - kTileCols] = p;
    sa_area[tid - kTileCols] = box_area(p);
  }
  __syncthreads();

  float4 q[kColsPerThread];
  float q_area[kColsPerThread];
#pragma unroll
  for (int j = 0; j < kColsPerThread; ++j) {
    q[j] = sb[threadIdx.x + j * kThreadsX];
    q_area[j] = sb_area[threadIdx.x + j * kThreadsX];
  }
  const int64_t col = col0 + threadIdx.x;

#pragma unroll
  for (int k = 0; k < kRowsPerThread; ++k) {
    const int lr = threadIdx.y + k * kThreadsY;
    if (row0 + lr >= n) break;
    const float4 p = sa[lr];
    const float p_area = sa_area[lr];
    float* dst = out + (row0 + lr) * m + col;  // 64-bit math once per row
#pragma unroll
    for (int j = 0; j < kColsPerThread; ++j) {
      if (col + j * kThreadsX < m) {
        const float inter = intersection(p, q[j]);
        dst[j * kThreadsX] = inter / (p_area + q_area[j] - inter + 1e-6f);
      }
    }
  }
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
  TORCH_CHECK(ceil_div(n, kTileRows) <= 65535, "too many rows for iou_matrix: ", n);

  const dim3 block(kThreadsX, kThreadsY);
  const dim3 grid(ceil_div(m, kTileCols), ceil_div(n, kTileRows));
  iou_matrix_kernel<<<grid, block, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const float4*>(a.data_ptr<float>()),
      reinterpret_cast<const float4*>(b.data_ptr<float>()),
      out.data_ptr<float>(), n, m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace postproc
