"""Bitmask NMS (csrc/nms.cu) vs torchvision.ops.nms (GPU and CPU) vs NumPy.

Boxes are clustered like raw detector output (several jittered candidates per
object) so NMS actually suppresses things. Every GPU result is checked to be
identical to torchvision's before it is timed.
"""
import os
from collections import defaultdict

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile
from torchvision.ops import nms as tv_nms

from common import RESULTS, random_boxes, wall_ms, write_csv
from perception import ops
from perception.reference import nms_numpy


def clustered_boxes(n, rng, per_object=8):
    objects = random_boxes(max(1, n // per_object), rng, min_size=16, max_size=160)
    boxes = objects[rng.integers(0, len(objects), n)] + rng.normal(0, 4, (n, 4)).astype(np.float32)
    boxes[:, 2:] = np.maximum(boxes[:, 2:], boxes[:, :2] + 1)
    return boxes, rng.random(n).astype(np.float32)


def kernel_breakdown(fn, iters=20):
    """{kernel name: device us per call} from the profiler."""
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    out = defaultdict(float)
    for e in prof.key_averages():
        t = e.self_device_time_total
        if t > 0:
            out[e.key] += t / iters
    return out


def summarize(breakdown):
    mask = sum(v for k, v in breakdown.items() if 'mask_kernel' in k or 'nms_kernel' in k)
    reduce = sum(v for k, v in breakdown.items() if 'reduce_kernel' in k or 'gather_keep' in k)
    sort = sum(v for k, v in breakdown.items() if 'sort' in k.lower() or 'radix' in k.lower())
    return mask, reduce, sort, sum(breakdown.values())


def main():
    rng = np.random.default_rng(0)
    thr = 0.5
    rows = []
    for n in [256, 512, 1024, 2048, 4096, 8192, 16384]:
        boxes, scores = clustered_boxes(n, rng)
        gb, gs = torch.from_numpy(boxes).cuda(), torch.from_numpy(scores).cuda()
        cb, cs = torch.from_numpy(boxes), torch.from_numpy(scores)

        ours = ops.nms(gb, gs, thr)
        ref = tv_nms(gb, gs, thr)
        assert torch.equal(ours.cpu(), ref.cpu()), f'mismatch vs torchvision at n={n}'
        assert torch.equal(ours.cpu(), tv_nms(cb, cs, thr)), f'mismatch vs torchvision CPU at n={n}'

        o_mask, o_reduce, o_sort, o_total = summarize(kernel_breakdown(lambda: ops.nms(gb, gs, thr)))
        t_mask, t_reduce, t_sort, t_total = summarize(kernel_breakdown(lambda: tv_nms(gb, gs, thr)))
        row = dict(
            n=n, kept=len(ours),
            ours_ms=wall_ms(lambda: ops.nms(gb, gs, thr)),
            torchvision_gpu_ms=wall_ms(lambda: tv_nms(gb, gs, thr)),
            torchvision_cpu_ms=wall_ms(lambda: tv_nms(cb, cs, thr), sync=False),
            numpy_ms=wall_ms(lambda: nms_numpy(boxes, scores, thr), sync=False, max_iters=20),
            ours_mask_us=o_mask, ours_reduce_us=o_reduce, ours_sort_us=o_sort, ours_kernels_us=o_total,
            tv_mask_us=t_mask, tv_reduce_us=t_reduce, tv_kernels_us=t_total,
        )
        rows.append(row)
        print(' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items()), flush=True)
    write_csv(os.path.join(RESULTS, 'nms.csv'), rows)


if __name__ == '__main__':
    main()
