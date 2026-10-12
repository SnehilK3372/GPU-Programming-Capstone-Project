"""RetinaNet dense part: eager vs TorchScript vs TensorRT, FP32 vs FP16.

Latency: median of CUDA-event timings of the dense forward (batch 1) on a real
frame. Agreement: on 40 video frames, the share of eager-FP32 detections
(score >= 0.5) that each backend reproduces with the same label at IoU >= 0.9,
after the same GPU post-processing. Build the engines first:
    python tools/export_trt.py --video data/samples/vtest.avi --fp32
"""
import os

import cv2
import numpy as np
import torch

from common import RESULTS, env_info, write_csv
from perception import ops
from perception.retinanet import RetinaNetDetector, load_retinanet, padded_size
from perception.trt import engine_path

VIDEO = os.path.join(os.path.dirname(RESULTS), 'data', 'samples', 'vtest.avi')
CONFIGS = [('eager', False), ('eager', True), ('torchscript', False), ('torchscript', True),
           ('tensorrt', False), ('tensorrt', True)]


def frames(n=40, step=15):
    cap, out = cv2.VideoCapture(VIDEO), []
    for i in range(n * step):
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            out.append(f)
    return out


@torch.inference_mode()
def dense_ms(det, x, warmup=10, iters=30):
    for _ in range(warmup):
        det.infer(x)
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        det.infer(x)
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    return float(np.median(times))


@torch.inference_mode()
def agreement(det, ref_dets, imgs):
    found = total = 0
    score_err = []
    for img, (rb, rs, rl) in zip(imgs, ref_dets):
        b, s, l = det.predict(img)
        total += len(rb)
        if len(rb) == 0 or len(b) == 0:
            continue
        iou = ops.iou_matrix(rb, b)
        iou[rl[:, None] != l[None, :]] = 0
        best, idx = iou.max(1)
        hit = best >= 0.9
        found += int(hit.sum())
        score_err += (rs[hit] - s[idx[hit]]).abs().tolist()
    return found / max(total, 1), (max(score_err) if score_err else 0.0)


def main():
    imgs = frames()
    hw = imgs[0].shape[:2]
    gpu = env_info()['gpu'].replace('NVIDIA GeForce ', '')
    rows, ref = [], None
    for backend, fp16 in CONFIGS:
        name = f"{'TensorRT' if backend == 'tensorrt' else 'TorchScript' if backend == 'torchscript' else 'eager'} " \
               f"{'FP16' if fp16 else 'FP32'}"
        if backend == 'tensorrt' and not os.path.exists(engine_path(*padded_size(*hw), fp16)):
            print('skipping', name, '(engine not built)')
            continue
        det = RetinaNetDetector(hw, backend=backend, fp16=fp16, score_thresh=0.5, model=load_retinanet('cuda'))
        stream = torch.cuda.Stream()  # TensorRT syncs extra on the legacy default stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            x = det.preprocess(imgs[0])
            ms = dense_ms(det, x)
            if ref is None:  # eager FP32 is the reference
                with torch.inference_mode():
                    ref = [det.predict(im) for im in imgs]
            recall, max_score_err = agreement(det, ref, imgs)
        rows.append(dict(backend=name, dense_ms=round(ms, 2), fps_dense=round(1e3 / ms, 1),
                         detections_reproduced=round(recall, 4), max_score_diff=round(max_score_err, 4), gpu=gpu))
        print(rows[-1], flush=True)
        del det
        torch.cuda.empty_cache()
    write_csv(os.path.join(RESULTS, 'detector_backends.csv'), rows)


if __name__ == '__main__':
    main()
