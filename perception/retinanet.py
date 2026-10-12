"""RetinaNet (torchvision COCO weights) split for deployment.

    dense part    backbone + FPN + heads         eager | TorchScript | TensorRT
    post-process  decode + top-k + class NMS     on the GPU, NMS is csrc/nms.cu

Faster R-CNN keeps NMS and ROIAlign over a data-dependent number of
proposals inside the graph, which is what makes it painful to export. The
dense part of a one-stage detector is a plain conv net with static shapes,
so it exports cleanly, and all the dynamic work lands in our own kernels.

The post-processing mirrors torchvision's RetinaNet.postprocess_detections
step for step; tests/test_detector.py checks the outputs match torchvision's.
"""
import math
import os

import torch
import torch.nn.functional as F
from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision.models.detection.image_list import ImageList
from torchvision.ops import boxes as box_ops

from . import ops
from .detector import FrameUploader


class RetinaNetDense(torch.nn.Module):
    """images (1, 3, H, W) -> cls_logits (1, A, C), bbox_regression (1, A, 4)."""

    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone
        self.head = model.head

    def forward(self, images):
        out = self.head(list(self.backbone(images).values()))
        return out['cls_logits'], out['bbox_regression']


def padded_size(h, w, divisor=32):
    return math.ceil(h / divisor) * divisor, math.ceil(w / divisor) * divisor


def load_retinanet(device):
    return retinanet_resnet50_fpn(weights='DEFAULT').eval().to(device)


class RetinaNetDetector:
    def __init__(self, frame_hw, backend='eager', fp16=False, device='cuda',
                 score_thresh=0.05, nms_thresh=0.5, topk_per_level=1000, max_det=300,
                 model=None):
        self.device = torch.device(device)
        self.frame_hw = tuple(frame_hw)
        self.input_hw = padded_size(*self.frame_hw)
        self.score_thresh, self.nms_thresh = score_thresh, nms_thresh
        self.logit_thresh = math.log(score_thresh / (1 - score_thresh)) - 0.01  # see postprocess
        self.topk, self.max_det = topk_per_level, max_det
        self.fp16 = fp16
        self.dtype = torch.float16 if fp16 else torch.float32

        model = model if model is not None else load_retinanet(self.device)
        self.num_classes = model.head.classification_head.num_classes
        self.box_coder = model.box_coder
        self.mean = torch.tensor(model.transform.image_mean, device=self.device)[:, None, None]
        self.std = torch.tensor(model.transform.image_std, device=self.device)[:, None, None]
        self._init_anchors(model)

        dense = RetinaNetDense(model).eval()
        example = torch.zeros(1, 3, *self.input_hw, device=self.device, dtype=self.dtype)
        if backend == 'eager':
            self.dense = dense.to(self.dtype)
        elif backend == 'torchscript':
            with torch.inference_mode():
                self.dense = torch.jit.freeze(torch.jit.trace(dense.to(self.dtype), example))
        elif backend == 'tensorrt':
            from .trt import TRTModule, engine_path
            path = engine_path(*self.input_hw, fp16)
            if not os.path.exists(path):
                raise FileNotFoundError(f'{path} not found; build it with: python tools/export_trt.py '
                                        f'--height {self.frame_hw[0]} --width {self.frame_hw[1]}')
            self.dense = TRTModule(path, self.device)
            self.dtype = torch.float32  # engine I/O is fp32; precision is chosen per layer inside
        else:
            raise ValueError(f'unknown backend: {backend}')
        self.name = f"retinanet_resnet50_fpn {backend} {'fp16' if fp16 else 'fp32'} @ {self.input_hw[0]}x{self.input_hw[1]}"
        self.upload = FrameUploader(self.device)

    @torch.inference_mode()
    def _init_anchors(self, model):
        # Anchors depend only on the input size, so build them once.
        x = torch.zeros(1, 3, *self.input_hw, device=self.device)
        feats = list(model.backbone(x).values())
        anchors = model.anchor_generator(ImageList(x, [self.frame_hw]), feats)[0]
        per_loc = anchors.shape[0] // sum(f.shape[-2] * f.shape[-1] for f in feats)
        self.level_sizes = [f.shape[-2] * f.shape[-1] * per_loc for f in feats]
        self.all_anchors = anchors
        self.level_ends = torch.tensor(self.level_sizes, device=self.device).cumsum(0)[:-1]

    def preprocess(self, frame):
        x = (self.upload(frame) - self.mean) / self.std
        h, w = self.frame_hw
        ph, pw = self.input_hw
        x = F.pad(x, (0, pw - w, 0, ph - h))  # zero pad bottom/right, like torchvision
        return x[None].to(self.dtype)

    def infer(self, images):
        return self.dense(images)

    def postprocess(self, cls_logits, bbox_regression):
        logits, deltas = cls_logits[0], bbox_regression[0]  # (A, C), (A, 4)

        # 1. Candidates. sigmoid is monotonic, so sigmoid(x) > t <=> x > logit(t):
        #    one compare + one nonzero over all A*C scores of all levels, instead of
        #    a sigmoid and a top-k per level over 7.5M scores. The margin keeps
        #    borderline values; the exact test is redone on the survivors below.
        anchor_idx, labels = (logits > self.logit_thresh).nonzero().unbind(1)  # host sync #1
        scores = torch.sigmoid(logits[anchor_idx, labels].float())

        # 2. torchvision semantics: score > thresh, then at most `topk` per level.
        #    Order candidates by (level, score desc) and rank them within their level.
        level = torch.bucketize(anchor_idx, self.level_ends, right=True)
        order = torch.argsort(torch.where(scores > self.score_thresh, scores, -1.0), descending=True, stable=True)
        order = order[torch.argsort(level[order], stable=True)]
        level = level[order]
        rank = torch.arange(len(order), device=level.device) - torch.searchsorted(level, level)
        order = order[((scores[order] > self.score_thresh) & (rank < self.topk)).nonzero().squeeze(1)]  # sync #2
        anchor_idx, labels, scores = anchor_idx[order], labels[order], scores[order]

        # 3. Decode only the survivors, then class-aware NMS (csrc/nms.cu).
        boxes = self.box_coder.decode_single(deltas[anchor_idx].float(), self.all_anchors[anchor_idx])
        boxes = box_ops.clip_boxes_to_image(boxes, self.frame_hw)
        keep = ops.batched_nms(boxes, scores, labels, self.nms_thresh)[: self.max_det]  # sync #3
        return boxes[keep], scores[keep], labels[keep]

    @torch.inference_mode()
    def predict(self, frame):
        return self.postprocess(*self.infer(self.preprocess(frame)))
