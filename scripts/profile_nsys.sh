#!/usr/bin/env bash
# Capture an Nsight Systems timeline of frames 101-130 of the demo (steady
# state, after warm-up) and export summary tables next to it.
#   scripts/profile_nsys.sh [extra demo.py args, e.g. --backend tensorrt --fp16]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT="${NSYS_OUT:-results/nsys/demo}"
mkdir -p "$(dirname "$OUT")"

nsys profile --trace=cuda,nvtx,osrt --capture-range=cudaProfilerApi --capture-range-end=stop \
  --cuda-memory-usage=false --force-overwrite=true -o "$OUT" \
  python demo.py --max-frames 130 --profile-frames 101:130 --no-video --log-every 1000 "$@"

nsys stats --force-export=true --format csv -o "$OUT" \
  --report nvtx_sum --report cuda_gpu_kern_sum --report cuda_api_sum --report cuda_gpu_mem_time_sum "$OUT.nsys-rep"
