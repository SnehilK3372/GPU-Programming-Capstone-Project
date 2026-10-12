"""Detectors. All of them take a BGR uint8 frame and return
(boxes (M, 4) xyxy, scores (M,), labels (M,)) as tensors that stay on the GPU.
"""
import numpy as np
import torch


class FrameUploader:
    """BGR uint8 HWC frame -> pinned staging buffer -> async H2D -> RGB float CHW.

    Uploading uint8 and converting on the GPU moves 4x fewer bytes over PCIe
    than converting to float32 on the CPU first, and the CPU does no math.
    """

    def __init__(self, device):
        self.device = torch.device(device)
        self.pinned = None
        self.copied = None  # event: previous H2D copy out of `pinned` finished

    def __call__(self, frame):
        if self.device.type != 'cuda':
            x = torch.from_numpy(frame)
        else:
            if self.pinned is None or tuple(self.pinned.shape) != frame.shape:
                self.pinned = torch.empty(frame.shape, dtype=torch.uint8, pin_memory=True)
                self.copied = torch.cuda.Event()
            self.copied.synchronize()  # don't overwrite a buffer the GPU is still reading
            self.pinned.numpy()[...] = frame
            x = self.pinned.to(self.device, non_blocking=True)
            self.copied.record()
        return x.permute(2, 0, 1).flip(0).float().div_(255.0)  # BGR->RGB, [0, 1]


class FasterRCNNDetector:
    """torchvision Faster R-CNN ResNet-50 FPN (COCO), eager mode (NMS inside the model)."""

    def __init__(self, device='cuda', score_thresh=0.05):
        from torchvision.models.detection import fasterrcnn_resnet50_fpn
        self.device = torch.device(device)
        self.model = fasterrcnn_resnet50_fpn(weights='DEFAULT', box_score_thresh=score_thresh)
        self.model = self.model.to(self.device).eval()
        self.upload = FrameUploader(self.device)
        self.name = 'fasterrcnn_resnet50_fpn eager fp32 (torchvision NMS)'

    @torch.inference_mode()
    def predict(self, frame):
        out = self.model([self.upload(frame)])[0]
        return out['boxes'], out['scores'], out['labels']


class DummyDetector:
    """Two fixed boxes; for smoke tests without model weights."""

    def __init__(self, device='cuda'):
        self.device = torch.device(device)
        self.name = 'dummy'

    def predict(self, frame):
        h, w = frame.shape[:2]
        boxes = torch.tensor([[w * 0.1, h * 0.2, w * 0.4, h * 0.6],
                              [w * 0.5, h * 0.2, w * 0.9, h * 0.8]], device=self.device)
        return boxes, torch.tensor([0.9, 0.85], device=self.device), \
            torch.tensor([1, 2], device=self.device)


def make_detector(arch='retinanet', device=None, frame_hw=None, backend='eager', fp16=False,
                  score_thresh=0.05):
    """Detectors apply `score_thresh` themselves, before NMS. Since NMS only lets
    higher scores suppress lower ones, that gives the same boxes as filtering
    afterwards, with fewer candidates for NMS to process."""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if arch == 'retinanet':
        from .retinanet import RetinaNetDetector
        return RetinaNetDetector(frame_hw, backend=backend, fp16=fp16, device=device,
                                 score_thresh=score_thresh)
    if backend != 'eager' or fp16:
        raise ValueError(f'{arch} only supports the eager fp32 backend')
    if arch == 'fasterrcnn':
        return FasterRCNNDetector(device, score_thresh)
    if arch == 'dummy':
        return DummyDetector(device)
    raise ValueError(f'unknown detector arch: {arch}')
