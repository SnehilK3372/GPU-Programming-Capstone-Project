// Greedy track -> detection assignment on an (N, M) IoU matrix.
//
// Semantics match the tracker's original Python loop exactly: tracks are
// visited in order, each takes the not-yet-taken detection with the highest
// IoU (> 0, lowest index on ties) and keeps it if IoU >= threshold.
//
// The outer loop is inherently sequential (track t may only take what tracks
// 0..t-1 left), so this is a single-block kernel: the block does a parallel
// argmax over the M detections for one track at a time. Running it on the GPU
// is not about FLOPs. It lets the IoU matrix stay in device memory, so the
// tracker never has to copy it to the host and stall the stream mid-frame.

#include "common.cuh"

#include <algorithm>
#include <climits>

namespace postproc {
namespace {

constexpr int kMaxThreads = 256;

struct Best {
  float iou;
  int idx;
};

// Higher IoU wins; on ties the lower detection index wins (matches a
// left-to-right scan with a strict '>' comparison).
__device__ __forceinline__ Best better(Best x, Best y) {
  return (y.iou > x.iou || (y.iou == x.iou && y.idx < x.idx)) ? y : x;
}

__device__ __forceinline__ Best warp_argmax(Best v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    Best o;
    o.iou = __shfl_down_sync(0xffffffffu, v.iou, offset);
    o.idx = __shfl_down_sync(0xffffffffu, v.idx, offset);
    v = better(v, o);
  }
  return v;
}

__global__ void greedy_match_kernel(const float* __restrict__ iou, int n, int m,
                                    float threshold, int64_t* __restrict__ match) {
  extern __shared__ unsigned char taken[];  // m flags
  __shared__ Best warp_best[kMaxThreads / 32];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int num_warps = blockDim.x >> 5;

  for (int j = tid; j < m; j += blockDim.x) taken[j] = 0;
  __syncthreads();

  for (int t = 0; t < n; ++t) {
    const float* row = iou + static_cast<int64_t>(t) * m;
    Best local{0.f, INT_MAX};  // IoU must be strictly > 0 to count
    for (int j = tid; j < m; j += blockDim.x) {
      const float v = row[j];
      if (!taken[j] && v > local.iou) local = Best{v, j};
    }
    local = warp_argmax(local);
    if (lane == 0) warp_best[warp] = local;
    __syncthreads();

    if (warp == 0) {
      Best b = lane < num_warps ? warp_best[lane] : Best{0.f, INT_MAX};
      b = warp_argmax(b);
      if (lane == 0) {
        const bool ok = b.idx != INT_MAX && b.iou >= threshold;
        match[t] = ok ? b.idx : -1;
        if (ok) taken[b.idx] = 1;
      }
    }
    __syncthreads();  // publish taken[] before the next track scans it
  }
}

}  // namespace

at::Tensor greedy_match(const at::Tensor& iou_in, double threshold) {
  TORCH_CHECK(iou_in.is_cuda(), "iou must be a CUDA tensor");
  TORCH_CHECK(iou_in.dim() == 2, "iou must be (N, M)");
  c10::cuda::CUDAGuard guard(iou_in.device());

  const at::Tensor iou = iou_in.to(at::kFloat).contiguous();
  const int64_t n = iou.size(0);
  const int64_t m = iou.size(1);
  const auto long_opts = iou.options().dtype(at::kLong);
  if (n == 0 || m == 0) return at::full({n}, -1, long_opts);
  TORCH_CHECK(m <= 32768, "greedy_match supports up to 32768 detections, got ", m);
  at::Tensor match = at::empty({n}, long_opts);  // kernel writes every entry

  // One warp is enough for typical frame sizes; widen only when M is large.
  const int threads = static_cast<int>(
      std::min<int64_t>(kMaxThreads, std::max<int64_t>(32, ceil_div(m, 32) * 32)));
  greedy_match_kernel<<<1, threads, m, c10::cuda::getCurrentCUDAStream()>>>(
      iou.data_ptr<float>(), static_cast<int>(n), static_cast<int>(m),
      static_cast<float>(threshold), match.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return match;
}

}  // namespace postproc
