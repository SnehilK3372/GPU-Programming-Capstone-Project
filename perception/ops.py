"""Thin Python wrappers over the CUDA extension (see csrc/)."""
from .ext import load_extension


def iou_matrix(a, b):
    """IoU between a (N, 4) and b (M, 4) xyxy CUDA boxes -> (N, M) float32."""
    return load_extension().iou_matrix(a, b)


def greedy_match(iou, threshold):
    """Row i takes the best still-free column with IoU >= threshold. -> (N,) int64, -1 = none."""
    return load_extension().greedy_match(iou, float(threshold))
