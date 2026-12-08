"""CPU checks of the NumPy reference implementations.

The CUDA tests use these functions as ground truth, so they get their own tests.
They run without a GPU, which is what CI has.
"""
import numpy as np
import pytest

from conftest import random_boxes
from perception.reference import (CPUTracker, greedy_match, iou_matrix_loops,
                                  iou_matrix_numpy, nms_numpy)


@pytest.mark.parametrize('n,m', [(1, 1), (5, 9), (40, 33)])
def test_vectorised_iou_matches_the_loop_version(n, m):
    rng = np.random.default_rng(n * 100 + m)
    a, b = random_boxes(n, rng), random_boxes(m, rng)
    np.testing.assert_allclose(iou_matrix_numpy(a, b), iou_matrix_loops(a, b), rtol=1e-5, atol=1e-6)


def test_iou_of_known_boxes():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10],     # identical
                  [5, 0, 15, 10],     # half overlap: 50 / 150
                  [20, 20, 30, 30],   # disjoint
                  [0, 0, 5, 5]],      # contained: 25 / 100
                 np.float32)
    np.testing.assert_allclose(iou_matrix_numpy(a, b)[0], [1.0, 1 / 3, 0.0, 0.25], atol=1e-5)


def test_degenerate_boxes_have_zero_iou():
    a = np.array([[5, 5, 5, 5]], np.float32)            # zero area
    b = np.array([[0, 0, 10, 10], [5, 5, 5, 5]], np.float32)
    np.testing.assert_allclose(iou_matrix_numpy(a, b), 0.0, atol=1e-6)


def test_iou_matches_torchvision():
    tv_ops = pytest.importorskip('torchvision.ops')
    import torch
    rng = np.random.default_rng(3)
    a, b = random_boxes(64, rng), random_boxes(48, rng)
    expected = tv_ops.box_iou(torch.from_numpy(a), torch.from_numpy(b)).numpy()
    np.testing.assert_allclose(iou_matrix_numpy(a, b), expected, rtol=1e-4, atol=1e-5)


def test_greedy_match_takes_tracks_in_order():
    iou = np.array([[0.9, 0.8],
                    [0.95, 0.1],   # track 1 prefers det 0, but track 0 took it first
                    [0.2, 0.25]], np.float32)
    np.testing.assert_array_equal(greedy_match(iou, threshold=0.3), [0, -1, -1])


def test_greedy_match_never_reuses_a_detection():
    rng = np.random.default_rng(11)
    match = greedy_match(rng.random((30, 20)).astype(np.float32), threshold=0.0)
    used = match[match >= 0]
    assert len(used) == len(set(used.tolist()))


@pytest.mark.parametrize('thr', [0.3, 0.5, 0.7])
def test_nms_reference_matches_torchvision(thr):
    tv_ops = pytest.importorskip('torchvision.ops')
    import torch
    rng = np.random.default_rng(int(thr * 10))
    objects = random_boxes(80, rng)
    boxes = objects[rng.integers(0, 80, 500)] + rng.normal(0, 3, (500, 4)).astype(np.float32)
    boxes[:, 2:] = np.maximum(boxes[:, 2:], boxes[:, :2] + 1)
    scores = rng.random(500).astype(np.float32)
    expected = tv_ops.nms(torch.from_numpy(boxes), torch.from_numpy(scores), thr).numpy()
    np.testing.assert_array_equal(nms_numpy(boxes, scores, thr), expected)


def test_nms_keeps_the_higher_score_of_two_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    scores = np.array([0.6, 0.9, 0.5], np.float32)
    np.testing.assert_array_equal(nms_numpy(boxes, scores, 0.5), [1, 2])


def test_tracker_keeps_ids_and_issues_new_ones():
    tr = CPUTracker(iou_thresh=0.3, max_age=2)
    first = tr.update([[0, 0, 10, 10], [100, 100, 120, 120]], [0.9, 0.8], [1, 1])
    assert [t[0] for t in first] == [1, 2]
    # Both objects move a little; a third appears.
    second = tr.update([[1, 1, 11, 11], [102, 101, 122, 121], [300, 300, 320, 320]],
                       [0.9, 0.8, 0.7], [1, 1, 1])
    assert sorted(t[0] for t in second) == [1, 2, 3]


def test_tracker_drops_tracks_after_max_age():
    tr = CPUTracker(iou_thresh=0.3, max_age=1)
    tr.update([[0, 0, 10, 10]], [0.9], [1])
    tr.update(np.zeros((0, 4)), [], [])      # missed once: still kept
    assert 1 in tr.ids
    tr.update(np.zeros((0, 4)), [], [])      # missed twice: dropped
    assert 1 not in tr.ids
    out = tr.update([[0, 0, 10, 10]], [0.9], [1])
    assert [t[0] for t in out] == [2]
