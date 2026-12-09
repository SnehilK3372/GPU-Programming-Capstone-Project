# GPU Detection + Tracking with Custom CUDA Post-processing

[![CI](https://github.com/SnehilK3372/GPU-Programming-Capstone-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/SnehilK3372/GPU-Programming-Capstone-Project/actions/workflows/ci.yml)

Video in, tracked objects out. The heavy part runs as a **TensorRT FP16** engine, and the rest of the pipeline runs on the GPU too: box decoding, **NMS (bitmask CUDA kernel)**, track/detection **IoU (tiled CUDA kernel)** and **greedy assignment (CUDA kernel)**. Boxes never visit the host until the final draw. Every stage is timed with CUDA events and annotated with NVTX for Nsight Systems.

Measured on a **laptop GTX 1650 (4 GB, TU117, sm_75) + Ryzen 5 4600H, WSL2**:

| | [v1 (Oct 2025)](https://github.com/SnehilK3372/GPU-Programming-Capstone-Project/tree/v1) | now |
|---|---|---|
| End-to-end throughput, `vtest.avi` 768x576 | ~4 FPS (Faster R-CNN, CPU round-trips) | **21.3 FPS** (RetinaNet, TensorRT FP16) |
| Detector dense part (backbone + FPN + heads) | 93 ms (eager FP32) | **36 ms** (TensorRT FP16, same detections) |
| Pairwise IoU, 4096 x 4096, GPU kernel time | 5.7 ms ((N+M)² kernel + memset) | **0.50 ms** (N x M only, 133 GB/s, ~95% of achievable) |
| NMS, 16k candidates | n/a (inside torchvision) | **4.8 ms** vs 7.3 ms `torchvision.ops.nms` |

<p align="center"><img src="docs/img/demo.gif" width="480" alt="Tracked pedestrians with persistent IDs"></p>

## Pipeline

```mermaid
flowchart LR
    A[cv2 decode<br/>uint8 frame] -->|pinned buffer<br/>async H2D, 1 B/px| B[normalize + pad<br/>on GPU]
    B --> C[RetinaNet R50-FPN dense part<br/>TensorRT FP16 / TorchScript / eager]
    C --> D[logit-space threshold<br/>decode survivors]
    D --> E[class-aware NMS<br/>csrc/nms.cu]
    E --> F[IoU tracks x dets<br/>csrc/iou.cu]
    F --> G[greedy match<br/>csrc/match.cu]
    G --> H[track state update<br/>on GPU]
    H -->|one packed D2H| I[draw + encode]
```

Everything from upload to track update is enqueued on **one CUDA stream** (torch ops, TensorRT and the custom kernels all use PyTorch's current stream). The host syncs only where an output size depends on the data (candidate count, NMS keep count, track compaction), plus the final readback.

Per-stage times for the whole 795-frame video ([results/proc.log](results/proc.log), CUDA events for GPU stages):

| stage | clock | mean ms | p50 ms | p95 ms |
|---|---|---:|---:|---:|
| decode | cpu | 1.42 | 1.13 | 2.23 |
| preprocess (upload + normalize) | gpu | 1.27 | 1.08 | 1.85 |
| **infer** (TensorRT FP16) | gpu | **34.68** | 34.65 | 35.37 |
| postprocess (decode + NMS) | gpu | 5.80 | 3.43 | 11.13 |
| track (IoU + match + update) | gpu | 2.64 | 1.36 | 5.38 |
| readback | gpu | 0.56 | 0.34 | 1.11 |
| draw + encode | cpu | 2.81 | 2.71 | 3.56 |
| **frame (wall)** | cpu | **46.87** | 43.39 | 56.43 |

## The kernels

### Pairwise IoU: `csrc/iou.cu`

The original kernel stacked tracks and detections into one set of N+M boxes, computed the full **(N+M)² matrix** into a zero-filled buffer, then sliced out the N x M block it needed. That is 4x the work when N ≈ M, plus a memset. It ran on the legacy default stream, ended with `cudaDeviceSynchronize()`, and the boxes made a CPU round-trip every frame (detector → `.cpu().numpy()` → tracker → `.cuda()`).

Now it computes only N x M, writes into uninitialised memory, runs on `getCurrentCUDAStream()` and never blocks the host. A test asserts that under `torch.cuda.stream(s)` the kernel lands on `s`. After benchmarking showed the first version reaching only 61 GB/s while a plain `fill_` writes 138 GB/s on this card, it was rewritten as a tiled kernel:

- each 32x8 block stages 128 detection boxes and 32 track boxes in shared memory, with their **areas computed once per box instead of once per pair**;
- each thread computes a **4x4 register tile**. Columns are interleaved with stride 32, so each store is a coalesced 128-byte warp write for any M;
- 64-bit address math happens once per row instead of once per element.

Result at 4096²: **1042 → 504 µs, 64.5 → 133 GB/s**, about 95% of what `fill_` achieves on this GPU.

### NMS: `csrc/nms.cu`

This follows torchvision's bitmask design. Sort by score, cut the boxes into 64-box blocks, and let CUDA block *(row, col)* test its 64 row boxes against 64 column boxes staged in shared memory, packing the result into one 64-bit word per row box. Only the upper block-triangle does work.

The greedy scan that follows is inherently sequential. torchvision's GPU version does one dependent global load plus a `__syncthreads` per kept box. Here it is **two-level**:

1. Stage each block's 64 *diagonal* words in shared memory and resolve which boxes in the block survive using shared memory only, jumping between live boxes with `__ffsll`.
2. OR all of that block's kept rows into the later words, issuing 8 independent loads at a time so their latencies overlap. Each thread owns distinct words, so there are no atomics.

The kept indices are **bit-identical to `torchvision.ops.nms`** (tested across block-boundary sizes, thresholds and tied scores). The reduction kernel is 3–6x faster than torchvision's: 111 vs 351 µs at 4k boxes, 465 vs 2985 µs at 16k.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/nms-dark.png">
  <img src="docs/img/nms.png" alt="NMS latency vs number of boxes for this repo, torchvision CUDA, torchvision CPU and NumPy">
</picture>

| boxes | this repo (CUDA) | torchvision (CUDA) | torchvision (CPU) | NumPy |
|---:|---:|---:|---:|---:|
| 256 | 0.39 ms | 0.56 ms | **0.06 ms** | 0.96 ms |
| 1,024 | **0.60 ms** | 0.87 ms | 0.86 ms | 5.4 ms |
| 4,096 | **0.69 ms** | 1.01 ms | 10.3 ms | 28.0 ms |
| 16,384 | **4.82 ms** | 7.32 ms | 140 ms | 205 ms |

### Greedy assignment: `csrc/match.cu`

Tracks take, in order, the best still-free detection with IoU ≥ threshold. The original pure-Python loop did exactly this. The outer loop is sequential, so this is a **single-block kernel** doing a warp-shuffle argmax over detections per track. It's here not for FLOPs but so the IoU matrix never leaves the GPU. The track state (boxes, ids, ages, and even the next-id counter) lives in device memory, and one compaction per frame is the tracker's only host sync.

## Finding: when is the GPU actually faster?

At ~15 boxes per frame, **it isn't**. [`bench/bench_iou.py`](bench/bench_iou.py) times the same IoU matrix for N = M = 16…4096:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/iou_crossover-dark.png">
  <img src="docs/img/iou_crossover.png" alt="IoU latency vs N for GPU resident, CPU NumPy, GPU with copies, the original GPU path and the original Python loops">
</picture>

| N = M | CPU NumPy | GPU + H2D/D2H | GPU, boxes resident | original GPU path | original Python loops |
|---:|---:|---:|---:|---:|---:|
| 16 | **0.033 ms** | 0.21 ms | 0.037 ms | 0.31 ms | 0.75 ms |
| 64 | 0.052 ms | 0.22 ms | **0.045 ms** | 0.31 ms | 11 ms |
| 362 | 0.70 ms | **0.48 ms** | 0.064 ms | 0.70 ms | 372 ms |
| 1,024 | 11.1 ms | 1.56 ms | **0.075 ms** | 2.28 ms | 2.7 s |
| 4,096 | 253 ms | 64.7 ms | **0.64 ms** | 70.6 ms | n/a |

- At 16 boxes the kernel runs for about 2 µs. The other ~200 µs are kernel launch, PCIe transfers and synchronisation, so a vectorised CPU version wins by 6x. The GPU path only beats NumPy from **N ≈ 256–362** when boxes have to be copied (run-to-run noise on WSL2), and from **N ≈ 64–91** when they're already on the GPU.
- In this pipeline the boxes already *are* on the GPU, and pulling them to the host would cost a sync at least as large as the kernel. So the right comparison isn't "kernel vs NumPy" but "kernel vs sync + copy". That is the real argument for keeping post-processing on the device.
- The same holds for NMS: below ~1k boxes torchvision's **CPU** NMS beats both GPU versions.
- The Nsight capture ([results/nsys](results/nsys)) shows ~280 launches per frame at a median 12 µs each under WSL2. At these sizes the GPU tracker (2.6 ms/frame) is launch-bound, not compute-bound. Fixed-capacity track buffers plus CUDA Graphs would be the next step.

## TensorRT FP16 vs TorchScript

RetinaNet is used instead of the original Faster R-CNN because Faster R-CNN keeps NMS and ROIAlign over a data-dependent number of proposals *inside* the graph. RetinaNet's dense part is a plain static-shape conv net that exports cleanly to ONNX/TensorRT. All the dynamic work moves into the CUDA post-processing above, which is tested to reproduce torchvision's own RetinaNet outputs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/detector_backends-dark.png">
  <img src="docs/img/detector_backends.png" alt="Dense-part latency per backend">
</picture>

| backend | dense part | detections reproduced vs eager FP32 |
|---|---:|---:|
| eager FP32 | 93.3 ms | reference |
| TorchScript FP32 (trace + freeze) | 88.9 ms | 100% |
| TensorRT 10.7 FP32 | 70.7 ms | 100% |
| **TensorRT 10.7 FP16** | **36.1 ms** | **100%** (max score Δ 0.004) |
| eager / TorchScript FP16 (`.half()`) | ~450 ms | 0% |

Why naive FP16 is **5x slower *and* wrong** on this GPU:

- The GTX 16xx (TU117) is the Turing die **without tensor cores**, but it still reports sm_75, so cuDNN picks HMMA tensor-core kernels (`s1688cudnn`, `xmma_..._f16f16`) that crawl on it.
- torchvision's `FrozenBatchNorm2d` computes `rsqrt(var + 1e-5)` at run time. In FP16, 1e-5 is subnormal, so non-finite values appear at `bn1` and spread through `layer1`.

TensorRT avoids both: it times every candidate kernel ("tactic") on the actual GPU, and it folds the BatchNorm constants in FP32 at build time (the Nsight NVTX ranges show `conv1 + bn1 + relu` fused into one node).

## Run it

Linux or WSL2, NVIDIA driver, CUDA toolkit with `nvcc` (12.x), Python 3.10+:

```bash
./run.sh                       # venv, deps, sample video, builds the extension, runs the demo
python -m pytest -q tests      # 69 GPU tests (kernels vs CPU references and torchvision, stream placement) + 14 CPU tests of the references
```

TensorRT path:

```bash
pip install -r requirements-dev.txt                       # tensorrt-cu12 10.7, onnx, matplotlib, pytest
python tools/export_trt.py --video data/samples/vtest.avi --fp32
python demo.py --backend tensorrt --fp16 --log-file results/proc.log
```

Benchmarks and profiling:

```bash
cd bench && python bench_iou.py && python bench_nms.py && python bench_detector.py && python plots.py
scripts/profile_nsys.sh --backend tensorrt --fp16        # Nsight Systems, frames 101-130
```

`demo.py` options: `--arch retinanet|fasterrcnn|dummy`, `--backend eager|torchscript|tensorrt`, `--fp16`, `--score-thresh`, `--max-frames`, `--profile-frames A:B`, `--cpu`.

## Layout

```
csrc/          CUDA: iou.cu, nms.cu, match.cu, bindings (JIT-built by torch.utils.cpp_extension)
perception/    detector (RetinaNet split + GPU post-process), GPU tracker, TensorRT runner,
               CUDA-event stage timer, NumPy reference implementations
bench/         IoU crossover, NMS, detector-backend benchmarks + chart rendering
tools/         ONNX export + TensorRT engine build
scripts/       Nsight Systems capture
results/       CSVs, real run log, Nsight report
tests/         correctness vs NumPy references and torchvision, stream placement
```

## Notes and limitations

- Numbers come from one laptop GPU under WSL2. Launch and sync overheads are higher there than on native Linux, which moves the crossover points.
- Nsight Systems 2024.5 under WSL2 recorded the CUDA API and NVTX rows but not GPU kernel rows on this machine. Kernel-level timings in the benchmarks come from CUPTI through the PyTorch profiler. On native Linux, `scripts/profile_nsys.sh` captures the GPU rows too.
- Scope: video only. There is no LiDAR fusion, Kalman filter or Jetson deployment.
- CI runs the CPU tests and compiles the CUDA kernels for sm_75 with nvcc. GitHub's runners have no GPU, so the 69 GPU tests run locally.
- The sample video is OpenCV's `vtest.avi`, downloaded by `run.sh`, not committed.

MIT License.
