"""Video -> detector -> tracker -> annotated video, per-frame CSV and stage timings.

Boxes stay on the GPU from the detector's output through tracking; the
only device->host copy per frame is the final track list for drawing.
Each stage is timed with CUDA events (GPU stages) or perf_counter (host
stages) and wrapped in an NVTX range for Nsight Systems.
"""
import argparse
import csv
import logging
import os
import platform
import time

import cv2
import torch

from perception.detector import make_detector
from perception.timing import StageTimer
from perception.utils import draw_tracks, ensure_dir, save_detections_csv

log = logging.getLogger('demo')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', default='data/samples/vtest.avi', help='video path or webcam index')
    p.add_argument('--output', default='outputs/annotated_demo.mp4', help='annotated output video')
    p.add_argument('--arch', default='retinanet', choices=['retinanet', 'fasterrcnn', 'dummy'])
    p.add_argument('--backend', default='eager', choices=['eager', 'torchscript', 'tensorrt'],
                   help="how to run the detector's dense part (retinanet only)")
    p.add_argument('--fp16', action='store_true', help='half-precision dense part (retinanet only)')
    p.add_argument('--score-thresh', type=float, default=0.5)
    p.add_argument('--iou-thresh', type=float, default=0.3, help='tracker association threshold')
    p.add_argument('--max-age', type=int, default=30, help='frames a track survives unmatched')
    p.add_argument('--max-frames', type=int, default=0, help='0 = whole video')
    p.add_argument('--warmup', type=int, default=10, help='frames excluded from the timing summary')
    p.add_argument('--log-every', type=int, default=25, help='print stage timings every N frames')
    p.add_argument('--log-file', default=None, help='also write the log here')
    p.add_argument('--no-video', action='store_true', help="don't draw or write the output video")
    p.add_argument('--profile-frames', default=None, metavar='A:B',
                   help='call cudaProfilerStart/Stop around frames A..B (nsys --capture-range=cudaProfilerApi)')
    p.add_argument('--cpu', action='store_true', help='run everything on the CPU')
    return p.parse_args()


def setup_logging(path):
    handlers = [logging.StreamHandler()]
    if path:
        ensure_dir(os.path.dirname(path) or '.')
        handlers.append(logging.FileHandler(path, mode='w'))
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S', handlers=handlers)


def log_environment(device):
    log.info('host: %s, python %s, torch %s, opencv %s', platform.platform(), platform.python_version(),
             torch.__version__, cv2.__version__)
    if device.type == 'cuda':
        p = torch.cuda.get_device_properties(device)
        log.info('gpu: %s (sm_%d%d, %d SMs, %.1f GB), CUDA runtime %s', p.name, p.major, p.minor,
                 p.multi_processor_count, p.total_memory / 2**30, torch.version.cuda)


def make_tracker(args, device):
    if device.type == 'cuda':
        from perception.tracker import GPUTracker
        return GPUTracker(args.iou_thresh, args.max_age, device)
    from perception.reference import CPUTracker
    return CPUTracker(args.iou_thresh, args.max_age)


def detect(detector, frame, timer):
    if hasattr(detector, 'infer'):  # split detector: time each part separately
        with timer.stage('preprocess'):
            x = detector.preprocess(frame)
        with timer.stage('infer'):
            out = detector.infer(x)
        with timer.stage('postprocess'):
            return detector.postprocess(*out)
    with timer.stage('detect'):
        return detector.predict(frame)


@torch.inference_mode()
def main():
    args = parse_args()
    setup_logging(args.log_file)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    log_environment(device)

    cap = cv2.VideoCapture(int(args.input) if args.input.isdigit() else args.input)
    if not cap.isOpened():
        raise SystemExit(f'failed to open input: {args.input}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    log.info('input: %s (%dx%d @ %.1f fps, %d frames)', args.input, w, h, fps,
             int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    detector = make_detector(args.arch, device, frame_hw=(h, w), backend=args.backend,
                             fp16=args.fp16, score_thresh=args.score_thresh)
    tracker = make_tracker(args, device)
    log.info('detector: %s | score_thresh %.2f', detector.name, args.score_thresh)
    log.info('tracker: %s | iou_thresh %.2f, max_age %d', type(tracker).__name__, args.iou_thresh, args.max_age)

    out_dir = os.path.dirname(args.output) or '.'
    ensure_dir(out_dir)
    writer = None if args.no_video else \
        cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    # Run the whole pipeline on its own stream. Every kernel here (torch ops,
    # TensorRT, the custom post-processing) follows the current stream, and
    # TensorRT adds extra syncs when enqueued on the legacy default stream.
    stream = None
    if device.type == 'cuda':
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())  # model weights, anchors
    profile = tuple(int(v) for v in args.profile_frames.split(':')) if args.profile_frames else None
    with torch.cuda.stream(stream):
        timer = StageTimer()
        rows, frame_ms, counts = [], [], []
        n = 0
        start = time.perf_counter()
        try:
            while not args.max_frames or n < args.max_frames:
                t0 = time.perf_counter()
                with timer.stage('decode', gpu=False):
                    ok, frame = cap.read()
                if not ok:
                    break
                n += 1
                if profile and n == profile[0]:
                    torch.cuda.profiler.start()
                boxes, scores, labels = detect(detector, frame, timer)
                with timer.stage('track'):
                    state = tracker.update(boxes, scores, labels) if device.type == 'cuda' else \
                        tracker.update(boxes.numpy(), scores.numpy(), labels.numpy())
                with timer.stage('readback'):
                    tracks = state.to_host() if device.type == 'cuda' else state
                with timer.stage('draw+encode', gpu=False):
                    if writer is not None:
                        writer.write(draw_tracks(frame, tracks))
                frame_ms.append((time.perf_counter() - t0) * 1e3)
                timer.resolve()  # events are complete: readback synchronised the stream
                counts.append((len(boxes), len(tracks)))
                if profile and n == profile[1]:
                    torch.cuda.profiler.stop()

                for tid, box, label, score in tracks:
                    rows.append([n, tid, label, *[int(round(float(v))) for v in box], round(score, 4)])
                if n % args.log_every == 0 or n == 1:
                    parts = ' | '.join(f'{s}: {timer.last(s):.1f}' for s in timer.stages)
                    log.info('frame %4d | %s | total: %.1f ms | dets: %d | tracks: %d',
                             n, parts, frame_ms[-1], *counts[-1])
        finally:
            cap.release()
            if writer is not None:
                writer.release()

    elapsed = time.perf_counter() - start
    summarize(timer, frame_ms, counts, n, elapsed, args.warmup)
    save_detections_csv(os.path.join(out_dir, 'detections.csv'), rows)
    write_stage_csv(os.path.join(out_dir, 'stage_times.csv'), timer, frame_ms)
    log.info('outputs: %s', ', '.join(os.path.join(out_dir, f) for f in
                                      ([] if args.no_video else [os.path.basename(args.output)]) +
                                      ['detections.csv', 'stage_times.csv']))


def summarize(timer, frame_ms, counts, n, elapsed, warmup):
    import numpy as np
    skip = warmup if n > 2 * warmup else 0
    log.info('-' * 64)
    log.info('stage timings over frames %d-%d (first %d excluded as warm-up)', skip + 1, n, skip)
    log.info('%-13s %5s %9s %9s %9s', 'stage', 'clock', 'mean ms', 'p50 ms', 'p95 ms')
    for r in timer.summary(skip):
        log.info('%-13s %5s %9.2f %9.2f %9.2f', r['stage'], r['clock'], r['mean'], r['p50'], r['p95'])
    total = np.asarray(frame_ms[skip:])
    log.info('%-13s %5s %9.2f %9.2f %9.2f', 'frame (wall)', 'cpu', total.mean(),
             np.percentile(total, 50), np.percentile(total, 95))
    dets, trk = np.asarray(counts[skip:]).T
    log.info('steady-state throughput: %.2f FPS | avg detections %.1f, live tracks %.1f',
             1e3 / total.mean(), dets.mean(), trk.mean())
    log.info('whole run: %d frames in %.2f s (%.2f FPS incl. warm-up)', n, elapsed, n / elapsed)
    if torch.cuda.is_available():
        log.info('peak CUDA memory allocated by torch: %.0f MB', torch.cuda.max_memory_allocated() / 2**20)
    log.info('-' * 64)


def write_stage_csv(path, timer, frame_ms):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['frame'] + [f'{s}_ms' for s in timer.stages] + ['frame_ms'])
        for i, total in enumerate(frame_ms):
            vals = [(timer.gpu_ms.get(s) or timer.cpu_ms[s])[i] for s in timer.stages]
            w.writerow([i + 1] + [f'{v:.3f}' for v in vals] + [f'{total:.3f}'])


if __name__ == '__main__':
    main()
