"""CPU reference implementations.

These define the expected results for the CUDA kernels (tests compare against
them) and serve as the CPU baselines in bench/. The tracker semantics are the
ones the original pure-Python GreedyTracker had.
"""
import numpy as np


def iou_matrix_loops(a, b):
    """The original tracker's IoU: two nested Python loops."""
    n, m = a.shape[0], b.shape[0]
    iou = np.zeros((n, m), dtype=np.float32)
    for i in range(n):
        ax1, ay1, ax2, ay2 = a[i]
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        for j in range(m):
            bx1, by1, bx2, by2 = b[j]
            w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
            h = max(0.0, min(ay2, by2) - max(ay1, by1))
            inter = w * h
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            iou[i, j] = inter / (area_a + area_b - inter + 1e-6)
    return iou


def iou_matrix_numpy(a, b):
    """Vectorised NumPy IoU (the fair CPU baseline)."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = w * h
    return inter / (area_a[:, None] + area_b[None, :] - inter + np.float32(1e-6))


def greedy_match(iou, threshold):
    """Tracks in order; each takes the best free detection (IoU > 0) if >= threshold."""
    n, m = iou.shape
    taken = np.zeros(m, dtype=bool)
    match = np.full(n, -1, dtype=np.int64)
    for t in range(n):
        best_j, best = -1, 0.0
        for j in range(m):
            if not taken[j] and iou[t, j] > best:
                best, best_j = iou[t, j], j
        if best_j != -1 and best >= threshold:
            match[t] = best_j
            taken[best_j] = True
    return match


def nms_numpy(boxes, scores, iou_threshold):
    """Classic greedy NMS (vectorised over the remaining boxes per kept box)."""
    order = np.argsort(-scores, kind='stable')
    boxes = boxes[order]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    alive = np.ones(len(order), dtype=bool)
    keep = []
    for i in range(len(order)):
        if not alive[i]:
            continue
        keep.append(order[i])
        rest = np.nonzero(alive[i + 1:])[0] + i + 1
        if rest.size == 0:
            break
        w = np.clip(np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0]), 0, None)
        h = np.clip(np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1]), 0, None)
        inter = w * h
        alive[rest[inter / (area[i] + area[rest] - inter) > iou_threshold]] = False
    return np.asarray(keep, dtype=np.int64)


class CPUTracker:
    """NumPy twin of perception.tracker.GPUTracker (same outputs, used for tests
    and as the fallback when CUDA is unavailable)."""

    def __init__(self, iou_thresh=0.3, max_age=30):
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.boxes = np.zeros((0, 4), np.float32)
        self.ids = np.zeros(0, np.int64)
        self.labels = np.zeros(0, np.int64)
        self.scores = np.zeros(0, np.float32)
        self.age = np.zeros(0, np.int32)
        self.next_id = 1

    def update(self, boxes, scores, labels):
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        scores = np.asarray(scores, np.float32)
        labels = np.asarray(labels, np.int64)
        t, m = len(self.boxes), len(boxes)
        match = np.full(t, -1, np.int64)
        if t and m:
            match = greedy_match(iou_matrix_numpy(self.boxes, boxes), self.iou_thresh)
        matched = match >= 0
        self.boxes[matched] = boxes[match[matched]]
        self.scores[matched] = scores[match[matched]]
        self.labels[matched] = labels[match[matched]]
        self.age = np.where(matched, 0, self.age + 1).astype(np.int32)

        fresh = np.ones(m, bool)
        fresh[match[matched]] = False
        new_ids = self.next_id + np.cumsum(fresh) - 1
        self.next_id += int(fresh.sum())

        keep = np.concatenate([self.age <= self.max_age, fresh])
        self.boxes = np.concatenate([self.boxes, boxes])[keep]
        self.scores = np.concatenate([self.scores, scores])[keep]
        self.labels = np.concatenate([self.labels, labels])[keep]
        self.ids = np.concatenate([self.ids, new_ids])[keep]
        self.age = np.concatenate([self.age, np.zeros(m, np.int32)])[keep]
        live = self.age == 0
        return [(int(i), b, int(l), float(s)) for i, b, l, s in
                zip(self.ids[live], self.boxes[live], self.labels[live], self.scores[live])]
