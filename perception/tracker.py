"""Greedy IoU tracker whose state lives on the GPU.

Per frame: IoU(tracks, detections) -> greedy assignment -> update matched
tracks -> spawn tracks for unclaimed detections -> drop tracks unseen for
more than `max_age` frames. All of it is device-side tensor work plus two
custom kernels (csrc/iou.cu, csrc/match.cu); boxes never visit the host.
The only host sync is the final compaction, whose output size depends on
the data. Semantics are identical to reference.CPUTracker.
"""
from typing import NamedTuple

import torch

from . import ops


class TrackState(NamedTuple):
    ids: torch.Tensor     # (T,) int64
    boxes: torch.Tensor   # (T, 4) float32 xyxy
    labels: torch.Tensor  # (T,) int64
    scores: torch.Tensor  # (T,) float32
    live: torch.Tensor    # (T,) bool, matched or created this frame

    def to_host(self):
        """One packed device->host copy; returns [(id, box, label, score)] for live tracks."""
        cols = [self.ids[:, None], self.boxes, self.labels[:, None], self.scores[:, None], self.live[:, None]]
        packed = torch.cat([c.double() for c in cols], dim=1).cpu().numpy()
        return [(int(r[0]), r[1:5], int(r[5]), float(r[6])) for r in packed if r[7] > 0]


class GPUTracker:
    def __init__(self, iou_thresh=0.3, max_age=30, device='cuda'):
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        dev = self.device = torch.device(device)
        self.boxes = torch.zeros((0, 4), dtype=torch.float32, device=dev)
        self.ids = torch.zeros(0, dtype=torch.int64, device=dev)
        self.labels = torch.zeros(0, dtype=torch.int64, device=dev)
        self.scores = torch.zeros(0, dtype=torch.float32, device=dev)
        self.age = torch.zeros(0, dtype=torch.int32, device=dev)
        # Track-id counter kept on the device so spawning never needs a sync.
        self.next_id = torch.ones((), dtype=torch.int64, device=dev)

    @torch.inference_mode()
    def update(self, boxes, scores, labels):
        """boxes (M, 4), scores (M,), labels (M,): CUDA tensors. Returns a TrackState."""
        dev = self.device
        boxes = boxes.to(dev, torch.float32)
        scores = scores.to(dev, torch.float32)
        labels = labels.to(dev, torch.int64)
        t, m = self.boxes.shape[0], boxes.shape[0]

        if t and m:
            match = ops.greedy_match(ops.iou_matrix(self.boxes, boxes), self.iou_thresh)
        else:
            match = torch.full((t,), -1, dtype=torch.int64, device=dev)
        matched = match >= 0

        if m:
            src = match.clamp(min=0)
            self.boxes = torch.where(matched[:, None], boxes[src], self.boxes)
            self.scores = torch.where(matched, scores[src], self.scores)
            self.labels = torch.where(matched, labels[src], self.labels)
        self.age = torch.where(matched, 0, self.age + 1).to(torch.int32)

        # Detections no track claimed become new tracks. Unmatched tracks
        # (match == -1) scatter into a dummy slot 0 that is sliced off.
        claimed = torch.zeros(m + 1, dtype=torch.bool, device=dev)
        claimed[match + 1] = True
        fresh = ~claimed[1:]
        new_ids = self.next_id + torch.cumsum(fresh, 0) - 1
        self.next_id = self.next_id + fresh.sum()

        # One compaction for "drop stale tracks" and "append new ones".
        keep = torch.cat([self.age <= self.max_age, fresh]).nonzero().squeeze(1)
        self.boxes = torch.cat([self.boxes, boxes]).index_select(0, keep)
        self.scores = torch.cat([self.scores, scores]).index_select(0, keep)
        self.labels = torch.cat([self.labels, labels]).index_select(0, keep)
        self.ids = torch.cat([self.ids, new_ids]).index_select(0, keep)
        self.age = torch.cat([self.age, self.age.new_zeros(m)]).index_select(0, keep)
        return TrackState(self.ids, self.boxes, self.labels, self.scores, self.age == 0)
