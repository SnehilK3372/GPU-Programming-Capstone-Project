"""CPU vs GPU pairwise IoU, N = M = 16 ... 4096: where does the GPU start to win?

Variants (all compute the same N x M matrix):
  cpu_loops       the original tracker's nested Python loops (N <= 1024)
  cpu_numpy       vectorised NumPy (the fair CPU baseline)
  gpu_legacy      what the original GPU path did: stack to (N+M), H2D, zeros + full
                  (N+M)^2 kernel, cudaDeviceSynchronize, slice, D2H
  gpu_roundtrip   new N x M kernel, but boxes start and end on the host (H2D + D2H)
  gpu_resident    new N x M kernel with boxes already on the GPU (the pipeline case)
  torchvision     torchvision.ops.box_iou on resident GPU boxes (composed torch ops)
Latencies are wall-clock medians with a sync after every call. Kernel times
come from the profiler (CUPTI) and exclude launch overhead.
"""
import argparse
import json
import os

import numpy as np
import torch

from common import RESULTS, env_info, kernel_us, peak_dram_gbps, random_boxes, wall_ms, write_csv
from perception import ops
from perception.reference import iou_matrix_loops, iou_matrix_numpy


def sizes(lo=16, hi=4096):
    out, k = [], 0
    while True:
        n = int(round(lo * 2 ** (k / 2)))
        if n > hi:
            return out
        out.append(n)
        k += 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--max-loops', type=int, default=1024, help='largest N for the Python-loop baseline')
    args = p.parse_args()

    torch.backends.cudnn.benchmark = False
    rng = np.random.default_rng(0)
    peak = peak_dram_gbps()
    rows = []
    for n in sizes():
        a, b = random_boxes(n, rng), random_boxes(n, rng)
        ga, gb = torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda()

        # correctness first
        ref = iou_matrix_numpy(a, b)
        np.testing.assert_allclose(ops.iou_matrix(ga, gb).cpu().numpy(), ref, rtol=1e-5, atol=1e-6)

        def roundtrip():
            ops.iou_matrix(torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda()).cpu().numpy()

        def legacy():
            boxes = torch.from_numpy(np.vstack([a, b])).cuda()
            torch.zeros((2 * n, 2 * n), device='cuda')  # the old output was zero-filled first
            full = ops.iou_matrix(boxes, boxes)          # the full (N+M)^2 matrix
            torch.cuda.synchronize()                     # the old cudaDeviceSynchronize()
            full[:n, n:].cpu().numpy()

        def legacy_device():
            boxes = torch.cat([ga, gb])
            torch.zeros((2 * n, 2 * n), device='cuda')
            ops.iou_matrix(boxes, boxes)

        from torchvision.ops import box_iou
        row = dict(n=n, pairs=n * n)
        row['cpu_loops_ms'] = wall_ms(lambda: iou_matrix_loops(a, b), min_time=0.05, max_iters=5, sync=False) \
            if n <= args.max_loops else float('nan')
        row['cpu_numpy_ms'] = wall_ms(lambda: iou_matrix_numpy(a, b), sync=False)
        row['gpu_legacy_ms'] = wall_ms(legacy)
        row['gpu_roundtrip_ms'] = wall_ms(roundtrip)
        row['gpu_resident_ms'] = wall_ms(lambda: ops.iou_matrix(ga, gb))
        row['torchvision_ms'] = wall_ms(lambda: box_iou(ga, gb))
        row['kernel_us'] = kernel_us(lambda: ops.iou_matrix(ga, gb), ['iou_matrix_kernel'])
        row['legacy_kernel_us'] = kernel_us(legacy_device, ['iou_matrix_kernel', 'fill', 'Fill'])
        row['kernel_gbps'] = (n * n * 4 + 2 * n * 16) / (row['kernel_us'] * 1e3)
        rows.append(row)
        print(' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items()), flush=True)

    def crossover(col):
        """Smallest N from which the GPU variant stays faster than NumPy."""
        best = None
        for r in reversed(rows):
            if r[col] >= r['cpu_numpy_ms']:
                break
            best = r['n']
        return best

    meta = dict(env_info(), peak_dram_gbps=peak,
                crossover_roundtrip_vs_numpy=crossover('gpu_roundtrip_ms'),
                crossover_resident_vs_numpy=crossover('gpu_resident_ms'),
                crossover_legacy_vs_numpy=crossover('gpu_legacy_ms'))
    write_csv(os.path.join(RESULTS, 'iou_crossover.csv'), rows)
    with open(os.path.join(RESULTS, 'iou_crossover_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
