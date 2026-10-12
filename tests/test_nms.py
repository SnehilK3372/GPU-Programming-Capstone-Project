import numpy as np
import pytest
import torch

from conftest import random_boxes, requires_cuda
from perception.reference import nms_numpy

pytestmark = requires_cuda
tv_ops = pytest.importorskip('torchvision.ops')


def clustered(n, rng, per_object=6):
    objects = random_boxes(max(1, n // per_object), rng)
    boxes = objects[rng.integers(0, len(objects), n)] + rng.normal(0, 3, (n, 4)).astype(np.float32)
    boxes[:, 2:] = np.maximum(boxes[:, 2:], boxes[:, :2] + 1)
    return torch.from_numpy(boxes).cuda(), torch.from_numpy(rng.random(n).astype(np.float32)).cuda()


# sizes straddle the 64-box block boundaries of the bitmask
@pytest.mark.parametrize('n', [1, 2, 63, 64, 65, 127, 129, 1000, 5000])
@pytest.mark.parametrize('thr', [0.3, 0.5, 0.7])
def test_nms_identical_to_torchvision(n, thr):
    from perception import ops
    boxes, scores = clustered(n, np.random.default_rng(n))
    assert torch.equal(ops.nms(boxes, scores, thr), tv_ops.nms(boxes, scores, thr))


def test_nms_matches_numpy_reference():
    from perception import ops
    boxes, scores = clustered(700, np.random.default_rng(7))
    want = nms_numpy(boxes.cpu().numpy(), scores.cpu().numpy(), 0.5)
    np.testing.assert_array_equal(ops.nms(boxes, scores, 0.5).cpu().numpy(), want)


def test_nms_tied_scores_keep_input_order():
    from perception import ops
    boxes, _ = clustered(300, np.random.default_rng(3))
    scores = torch.full((300,), 0.5, device='cuda')
    scores[::7] = 0.9
    assert torch.equal(ops.nms(boxes, scores, 0.5), tv_ops.nms(boxes, scores, 0.5))


def test_nms_empty():
    from perception import ops
    keep = ops.nms(torch.zeros((0, 4), device='cuda'), torch.zeros(0, device='cuda'), 0.5)
    assert keep.shape == (0,) and keep.dtype == torch.int64


def test_batched_nms_identical_to_torchvision():
    from perception import ops
    rng = np.random.default_rng(11)
    boxes, scores = clustered(3000, rng)
    classes = torch.from_numpy(rng.integers(0, 10, 3000)).cuda()
    assert torch.equal(ops.batched_nms(boxes, scores, classes, 0.5),
                       tv_ops.batched_nms(boxes, scores, classes, 0.5))
