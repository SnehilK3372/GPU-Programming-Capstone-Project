"""Thin Python wrappers over the CUDA extension (see csrc/)."""
import torch

from .ext import load_extension


def iou_matrix(a, b):
    """IoU between a (N, 4) and b (M, 4) xyxy CUDA boxes -> (N, M) float32."""
    return load_extension().iou_matrix(a, b)


def greedy_match(iou, threshold):
    """Row i takes the best still-free column with IoU >= threshold. -> (N,) int64, -1 = none."""
    return load_extension().greedy_match(iou, float(threshold))


def nms(boxes, scores, iou_threshold):
    """Bitmask NMS on the GPU. Returns kept indices sorted by decreasing score."""
    return load_extension().nms(boxes, scores, float(iou_threshold))


def batched_nms(boxes, scores, classes, iou_threshold):
    """Class-aware NMS: offset each class into its own coordinate range so boxes of
    different classes can never overlap, then run one NMS over everything
    (the same trick torchvision.ops.batched_nms uses)."""
    if boxes.numel() == 0:
        return boxes.new_zeros(0, dtype=torch.int64)
    if not boxes.is_cuda:
        from torchvision.ops import batched_nms as tv_batched_nms
        return tv_batched_nms(boxes, scores, classes, iou_threshold)
    offsets = classes.to(boxes) * (boxes.max() + 1)
    return nms(boxes + offsets[:, None], scores, iou_threshold)
