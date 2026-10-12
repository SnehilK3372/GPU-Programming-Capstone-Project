"""Video -> detector -> tracker -> annotated video + per-frame CSV.

Boxes stay on the GPU from the detector's output through tracking; the
only device->host copy per frame is the final track list for drawing.
"""
import argparse
import os
import time

import cv2
import torch

from perception.detector import make_detector
from perception.utils import draw_tracks, ensure_dir, save_detections_csv


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', default='data/samples/vtest.avi', help='video path or webcam index')
    p.add_argument('--output', default='outputs/annotated_demo.mp4', help='annotated output video')
    p.add_argument('--arch', default='retinanet', choices=['retinanet', 'fasterrcnn', 'dummy'])
    p.add_argument('--backend', default='eager', choices=['eager', 'torchscript'],
                   help="how to run the detector's dense part (retinanet only)")
    p.add_argument('--fp16', action='store_true', help='half-precision dense part (retinanet only)')
    p.add_argument('--score-thresh', type=float, default=0.5)
    p.add_argument('--iou-thresh', type=float, default=0.3, help='tracker association threshold')
    p.add_argument('--max-age', type=int, default=30, help='frames a track survives unmatched')
    p.add_argument('--max-frames', type=int, default=0, help='0 = whole video')
    p.add_argument('--cpu', action='store_true', help='run everything on the CPU')
    return p.parse_args()


def make_tracker(args, device):
    if device.type == 'cuda':
        from perception.tracker import GPUTracker
        return GPUTracker(args.iou_thresh, args.max_age, device)
    from perception.reference import CPUTracker
    return CPUTracker(args.iou_thresh, args.max_age)


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')

    cap = cv2.VideoCapture(int(args.input) if args.input.isdigit() else args.input)
    if not cap.isOpened():
        raise SystemExit(f'failed to open input: {args.input}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f'input {args.input}: {w}x{h} @ {fps:.1f} fps, {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))} frames')

    detector = make_detector(args.arch, device, frame_hw=(h, w), backend=args.backend,
                             fp16=args.fp16, score_thresh=args.score_thresh)
    tracker = make_tracker(args, device)
    print(f'device={device} detector={detector.name} tracker={type(tracker).__name__}')

    out_dir = os.path.dirname(args.output) or '.'
    ensure_dir(out_dir)
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    rows, n = [], 0
    start = time.perf_counter()
    try:
        while not args.max_frames or n < args.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            boxes, scores, labels = detector.predict(frame)  # already score-thresholded

            if device.type == 'cuda':
                tracks = tracker.update(boxes, scores, labels).to_host()
            else:
                tracks = tracker.update(boxes.numpy(), scores.numpy(), labels.numpy())

            for tid, box, label, score in tracks:
                rows.append([n, tid, label, *[int(round(float(v))) for v in box], round(score, 4)])
            writer.write(draw_tracks(frame, tracks))
            if n % 50 == 0:
                print(f'frame {n}: detections {len(boxes)}, live tracks {len(tracks)}')
    finally:
        cap.release()
        writer.release()

    elapsed = time.perf_counter() - start
    print(f'processed {n} frames in {elapsed:.2f}s ({n / elapsed:.2f} FPS)')
    save_detections_csv(os.path.join(out_dir, 'detections.csv'), rows)
    with open(os.path.join(out_dir, 'benchmark.txt'), 'w') as f:
        f.write(f'frames={n}\nseconds={elapsed:.4f}\nfps={n / elapsed:.4f}\n')
    print('wrote', args.output, 'and', os.path.join(out_dir, 'detections.csv'))


if __name__ == '__main__':
    main()
