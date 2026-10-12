// Non-maximum suppression with a suppression bitmask, the approach used by
// torchvision.ops.nms (and Detectron/mmcv before it).
//
// After sorting by score, box i may only suppress boxes j > i. Phase 1 builds
// that relation as a bit matrix: boxes are cut into 64-box blocks, and CUDA
// block (row_block, col_block) has 64 threads, one per row box, each testing
// its box against the 64 column boxes (staged in shared memory) and packing
// the results into a single 64-bit word. Only the upper block-triangle does
// any work. Phase 1 is embarrassingly parallel: n^2/2 IoU tests, no atomics.
//
// Phase 2 is the inherently sequential greedy scan ("keep i unless an earlier
// kept box suppressed it"). torchvision originally copied the whole mask to
// the host for this; here a single block does it on the device. Removed bits
// live in shared memory; for each surviving box the block ORs that box's mask
// row in with coalesced loads, one 64-bit word per thread. Each thread owns
// distinct words, so there are no atomics and only one barrier per 64 boxes.

#include "common.cuh"

#include <algorithm>

namespace postproc {
namespace {

constexpr int kBoxesPerBlock = 64;  // bits in an unsigned long long

__device__ __forceinline__ int boxes_in_block(int64_t n, int64_t base) {
  return static_cast<int>(n - base < kBoxesPerBlock ? n - base : kBoxesPerBlock);
}

// Same arithmetic as torchvision's devIoU (unclamped areas, true division), so
// the kept set is bit-identical to torchvision.ops.nms. Areas are computed once
// per box by the caller rather than once per pair.
__device__ __forceinline__ float raw_area(const float4& b) { return (b.z - b.x) * (b.w - b.y); }

__device__ __forceinline__ bool iou_above(const float4& a, float area_a, const float4& b,
                                          float area_b, float thr) {
  const float inter = intersection(a, b);
  return inter / (area_a + area_b - inter) > thr;
}

__global__ void nms_mask_kernel(const float4* __restrict__ boxes, int64_t n,
                                int64_t col_blocks, float thr,
                                unsigned long long* __restrict__ mask) {
  const int64_t row_block = blockIdx.y;
  const int64_t col_block = blockIdx.x;
  if (row_block > col_block) return;  // lower triangle: never read by phase 2

  const int64_t row_base = row_block * kBoxesPerBlock;
  const int64_t col_base = col_block * kBoxesPerBlock;
  const int row_size = boxes_in_block(n, row_base);
  const int col_size = boxes_in_block(n, col_base);

  __shared__ float4 col_boxes[kBoxesPerBlock];
  __shared__ float col_area[kBoxesPerBlock];
  if (threadIdx.x < col_size) {
    const float4 b = boxes[col_base + threadIdx.x];
    col_boxes[threadIdx.x] = b;
    col_area[threadIdx.x] = raw_area(b);
  }
  __syncthreads();
  if (threadIdx.x >= row_size) return;

  const int64_t i = row_base + threadIdx.x;
  const float4 cur = boxes[i];
  const float cur_area = raw_area(cur);
  unsigned long long bits = 0;
  // On the diagonal block only boxes after i (lower score) can be suppressed.
  const int start = (row_block == col_block) ? threadIdx.x + 1 : 0;
  for (int k = start; k < col_size; ++k) {
    if (iou_above(cur, cur_area, col_boxes[k], col_area[k], thr)) bits |= 1ULL << k;
  }
  mask[i * col_blocks + col_block] = bits;
}

__global__ void nms_reduce_kernel(const unsigned long long* __restrict__ mask,
                                  int64_t n, int64_t col_blocks,
                                  bool* __restrict__ keep) {
  extern __shared__ unsigned long long removed[];  // col_blocks words
  __shared__ unsigned long long diag[kBoxesPerBlock];
  __shared__ unsigned long long block_kept;
  __shared__ int kept_rows[kBoxesPerBlock];
  __shared__ int num_kept;
  const int tid = threadIdx.x;
  for (int64_t w = tid; w < col_blocks; w += blockDim.x) removed[w] = 0;

  for (int64_t nblock = 0; nblock < col_blocks; ++nblock) {
    const int64_t base = nblock * kBoxesPerBlock;
    const int count = boxes_in_block(n, base);
    // Stage the block's diagonal words (which boxes of this block each box
    // suppresses) so the sequential part below never touches global memory.
    if (tid < count) diag[tid] = mask[(base + tid) * col_blocks + nblock];
    __syncthreads();  // diag staged; ORs into removed[nblock] from earlier blocks landed

    // Level 1: resolve the 64 boxes of this block from shared memory. Jump
    // straight to the next live box with ffs, so the loop runs once per kept
    // box rather than once per box.
    if (tid == 0) {
      const unsigned long long valid = count == 64 ? ~0ULL : (1ULL << count) - 1;
      unsigned long long dead = removed[nblock], kept = 0;
      unsigned long long live = valid & ~dead;
      int nk = 0;
      while (live) {
        const int k = __ffsll(static_cast<long long>(live)) - 1;
        kept |= 1ULL << k;
        kept_rows[nk++] = k;
        dead |= diag[k];
        live = valid & ~dead & ~((2ULL << k) - 1);  // live boxes after k
      }
      block_kept = kept;
      num_kept = nk;
    }
    __syncthreads();
    const unsigned long long kept = block_kept;
    const int nk = num_kept;
    if (tid < count) keep[base + tid] = (kept >> tid) & 1ULL;

    // Level 2: apply all of this block's kept rows to the later words. Each
    // thread owns distinct words, and the loads for different kept rows are
    // independent: issue 8 at a time so their latencies overlap instead of
    // forming one dependent load per kept box.
    for (int64_t w = nblock + 1 + tid; w < col_blocks; w += blockDim.x) {
      unsigned long long acc = 0;
      for (int i = 0; i < nk; i += 8) {
        unsigned long long v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[j] = i + j < nk ? mask[(base + kept_rows[i + j]) * col_blocks + w] : 0ULL;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) acc |= v[j];
      }
      removed[w] |= acc;
    }
  }
}

}  // namespace

// Returns indices of kept boxes, sorted by decreasing score (torchvision order).
at::Tensor nms(const at::Tensor& boxes_in, const at::Tensor& scores, double iou_threshold) {
  CHECK_CUDA_BOXES(boxes_in);
  TORCH_CHECK(scores.is_cuda() && scores.dim() == 1 && scores.size(0) == boxes_in.size(0),
              "scores must be a CUDA tensor of shape (N,)");
  c10::cuda::CUDAGuard guard(boxes_in.device());

  const int64_t n = boxes_in.size(0);
  if (n == 0) return at::empty({0}, boxes_in.options().dtype(at::kLong));

  const at::Tensor order =
      std::get<1>(scores.sort(/*stable=*/true, /*dim=*/0, /*descending=*/true));
  const at::Tensor boxes = as_float4_boxes(boxes_in.index_select(0, order));

  const int64_t col_blocks = ceil_div(n, kBoxesPerBlock);
  TORCH_CHECK(col_blocks <= 65535, "too many boxes for nms: ", n);
  const size_t removed_bytes = col_blocks * sizeof(unsigned long long);
  TORCH_CHECK(removed_bytes <= 48 * 1024, "too many boxes for nms: ", n);

  const auto stream = c10::cuda::getCurrentCUDAStream();
  at::Tensor mask = at::empty({n * col_blocks}, boxes.options().dtype(at::kLong));
  auto* mask_ptr = reinterpret_cast<unsigned long long*>(mask.data_ptr<int64_t>());

  const dim3 grid(col_blocks, col_blocks);
  nms_mask_kernel<<<grid, kBoxesPerBlock, 0, stream>>>(
      reinterpret_cast<const float4*>(boxes.data_ptr<float>()), n, col_blocks,
      static_cast<float>(iou_threshold), mask_ptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  at::Tensor keep = at::empty({n}, boxes.options().dtype(at::kBool));
  // >= 64 threads: one per box of a block when staging diag words / writing keep.
  const int threads = static_cast<int>(
      std::min<int64_t>(1024, std::max<int64_t>(kBoxesPerBlock, ceil_div(col_blocks, 32) * 32)));
  nms_reduce_kernel<<<1, threads, removed_bytes, stream>>>(mask_ptr, n, col_blocks,
                                                           keep.data_ptr<bool>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Variable-length output: this is the one place NMS has to sync with the host.
  return order.masked_select(keep);
}

}  // namespace postproc
