"""Export RetinaNet's dense part (backbone + FPN + heads) to ONNX and build
TensorRT engines for one input size.

    python tools/export_trt.py --video data/samples/vtest.avi          # FP16 engine
    python tools/export_trt.py --height 576 --width 768 --fp32         # + FP32 engine

Engines are specific to the GPU and TensorRT version they were built with,
so they are built locally (into models/, or $MODELS_DIR) and not committed.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from perception.retinanet import RetinaNetDense, load_retinanet, padded_size  # noqa: E402
from perception.trt import build_engine, engine_path, onnx_path  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video', help='take the input size from this video')
    p.add_argument('--height', type=int)
    p.add_argument('--width', type=int)
    p.add_argument('--fp32', action='store_true', help='also build an FP32 engine (for comparison)')
    p.add_argument('--workspace-gb', type=float, default=1.0)
    args = p.parse_args()
    if args.video:
        import cv2
        cap = cv2.VideoCapture(args.video)
        args.height, args.width = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h, w = padded_size(args.height, args.width)

    onnx_file = onnx_path(h, w)
    os.makedirs(os.path.dirname(onnx_file), exist_ok=True)
    if not os.path.exists(onnx_file):
        dense = RetinaNetDense(load_retinanet('cuda')).eval()
        x = torch.zeros(1, 3, h, w, device='cuda')
        print(f'exporting ONNX ({h}x{w}) -> {onnx_file}')
        torch.onnx.export(dense, (x,), onnx_file, input_names=['images'],
                          output_names=['cls_logits', 'bbox_regression'], opset_version=17, dynamo=False)
    for fp16 in [True] + ([False] if args.fp32 else []):
        out = engine_path(h, w, fp16)
        t0 = time.time()
        print(f"building TensorRT {'FP16' if fp16 else 'FP32'} engine -> {out}")
        build_engine(onnx_file, out, fp16=fp16, workspace_gb=args.workspace_gb)
        print(f'  done in {time.time() - t0:.0f}s ({os.path.getsize(out) / 2**20:.0f} MB)')


if __name__ == '__main__':
    main()
