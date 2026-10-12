"""The split RetinaNet (dense part + our GPU post-processing) must reproduce
torchvision's own RetinaNet end to end on real frames."""
import os

import numpy as np
import pytest
import torch

from conftest import requires_cuda

pytestmark = requires_cuda
VIDEO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'samples', 'vtest.avi')


def read_frames(n, step=40):
    cv2 = pytest.importorskip('cv2')
    if not os.path.exists(VIDEO):
        pytest.skip('sample video not downloaded (run.sh fetches it)')
    cap = cv2.VideoCapture(VIDEO)
    frames = []
    for i in range(n * step):
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(frame)
    return frames


@pytest.fixture(scope='module')
def retinanet():
    from perception.retinanet import load_retinanet
    return load_retinanet('cuda')


def test_retinanet_postprocess_matches_torchvision(retinanet):
    from perception.retinanet import RetinaNetDetector
    frames = read_frames(4)
    h, w = frames[0].shape[:2]
    det = RetinaNetDetector((h, w), model=retinanet, score_thresh=0.05)
    retinanet.transform.min_size = (h,)  # run torchvision at native size (no resize)
    retinanet.transform.max_size = 4 * max(h, w)
    for frame in frames:
        with torch.inference_mode():
            ref = retinanet([det.upload(frame)])[0]
            boxes, scores, labels = det.predict(frame)
        assert len(boxes) == len(ref['boxes']) > 10
        torch.testing.assert_close(boxes, ref['boxes'], rtol=0, atol=1e-3)
        torch.testing.assert_close(scores, ref['scores'], rtol=0, atol=1e-5)
        assert torch.equal(labels, ref['labels'])


def test_early_score_threshold_keeps_the_same_boxes(retinanet):
    """Thresholding before NMS (what the demo does) == thresholding after it."""
    from perception.retinanet import RetinaNetDetector
    frame = read_frames(1)[0]
    hw = frame.shape[:2]
    late = RetinaNetDetector(hw, model=retinanet, score_thresh=0.05)
    early = RetinaNetDetector(hw, model=retinanet, score_thresh=0.5)
    b0, s0, l0 = late.predict(frame)
    b1, s1, l1 = early.predict(frame)
    keep = s0 > 0.5
    assert torch.equal(b0[keep], b1) and torch.equal(s0[keep], s1) and torch.equal(l0[keep], l1)
