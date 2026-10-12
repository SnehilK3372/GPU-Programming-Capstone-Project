import numpy as np
import pytest
import torch

from conftest import random_boxes, requires_cuda
from perception.reference import CPUTracker, greedy_match, iou_matrix_loops, iou_matrix_numpy

pytestmark = requires_cuda


@pytest.mark.parametrize('n,m', [(0, 5), (5, 0), (1, 1), (7, 13), (33, 64), (300, 1000)])
def test_iou_matrix_matches_reference(n, m):
    from perception import ops
    rng = np.random.default_rng(n * 1000 + m)
    a, b = random_boxes(n, rng), random_boxes(m, rng)
    out = ops.iou_matrix(torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda())
    assert out.shape == (n, m) and out.dtype == torch.float32
    np.testing.assert_allclose(out.cpu().numpy(), iou_matrix_numpy(a, b), rtol=1e-5, atol=1e-6)


def test_reference_implementations_agree():
    rng = np.random.default_rng(0)
    a, b = random_boxes(20, rng), random_boxes(30, rng)
    np.testing.assert_allclose(iou_matrix_loops(a, b), iou_matrix_numpy(a, b), rtol=1e-5, atol=1e-6)


def test_iou_matrix_edge_cases():
    from perception import ops
    a = torch.tensor([[0, 0, 10, 10], [0, 0, 10, 10], [5, 5, 5, 5]], dtype=torch.float64, device='cuda')
    b = torch.tensor([[0, 0, 10, 10], [20, 20, 30, 30], [5, 0, 15, 10]], dtype=torch.float64, device='cuda')
    out = ops.iou_matrix(a, b).cpu()  # float64 input is accepted and computed in fp32
    assert out[0, 0] == pytest.approx(1.0, abs=1e-6)      # identical
    assert out[0, 1] == 0.0                                 # disjoint
    assert out[0, 2] == pytest.approx(50 / 150, rel=1e-5)  # half overlap
    assert torch.all(out[2] == 0)                           # zero-area box


def test_iou_matrix_non_contiguous_and_offset_inputs():
    from perception import ops
    rng = np.random.default_rng(1)
    big = torch.from_numpy(random_boxes(64, rng)).cuda()
    a = big[1::2]                      # strided
    b = big.t().contiguous().t()[3:]   # column-major, then offset
    ref = iou_matrix_numpy(a.cpu().numpy(), b.cpu().numpy())
    np.testing.assert_allclose(ops.iou_matrix(a, b).cpu().numpy(), ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('seed', range(25))
def test_greedy_match_matches_reference(seed):
    from perception import ops
    rng = np.random.default_rng(seed)
    n, m = rng.integers(1, 70), rng.integers(1, 600)
    # quantised values force ties, zeros force "no candidate" rows
    iou = (rng.integers(0, 6, size=(n, m)) / 5.0).astype(np.float32)
    iou[rng.random((n, m)) < 0.5] = 0
    thr = float(rng.choice([0.0, 0.3, 0.6]))
    got = ops.greedy_match(torch.from_numpy(iou).cuda(), thr).cpu().numpy()
    np.testing.assert_array_equal(got, greedy_match(iou, thr))


def synthetic_detections(num_frames=80, num_objects=25, seed=0):
    """Objects drifting across the frame; some miss frames, some appear late."""
    rng = np.random.default_rng(seed)
    start = random_boxes(num_objects, rng)
    vel = rng.normal(0, 3, size=(num_objects, 2)).astype(np.float32)
    born = rng.integers(0, num_frames // 2, num_objects)
    for f in range(num_frames):
        boxes = start + np.tile(vel * f, 2)
        visible = (born <= f) & (rng.random(num_objects) > 0.15)
        idx = rng.permutation(np.nonzero(visible)[0])
        jitter = rng.normal(0, 1.5, size=(len(idx), 4)).astype(np.float32)
        yield (boxes[idx] + jitter).astype(np.float32), rng.random(len(idx)).astype(np.float32), \
            (idx % 3).astype(np.int64)


def test_gpu_tracker_matches_cpu_tracker():
    from perception.tracker import GPUTracker
    gpu, cpu = GPUTracker(0.3, max_age=5), CPUTracker(0.3, max_age=5)
    for boxes, scores, labels in synthetic_detections():
        want = cpu.update(boxes, scores, labels)
        got = gpu.update(torch.from_numpy(boxes).cuda(), torch.from_numpy(scores).cuda(),
                         torch.from_numpy(labels).cuda()).to_host()
        assert [t[0] for t in got] == [t[0] for t in want]
        assert [t[2] for t in got] == [t[2] for t in want]
        np.testing.assert_allclose(np.array([t[1] for t in got]).reshape(-1, 4),
                                   np.array([t[1] for t in want]).reshape(-1, 4), rtol=1e-6)
    assert gpu.next_id.item() == cpu.next_id


def test_kernels_run_on_current_stream():
    """Under torch.cuda.stream(s), our kernels must land on s, the same stream as
    the torch op that produced their input (the old kernel always used stream 0)."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile
    from perception import ops
    a = torch.from_numpy(random_boxes(64, np.random.default_rng(0))).cuda()
    side = torch.cuda.Stream()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        ops.iou_matrix(a, a)  # default stream, for contrast
        with torch.cuda.stream(side):
            x = a + 0.0
            ops.greedy_match(ops.iou_matrix(x, x), 0.3)
        torch.cuda.synchronize()
    events = sorted((e for e in prof.profiler.kineto_results.events() if e.device_type() == DeviceType.CUDA),
                    key=lambda e: e.start_ns())
    kernels = [(e.name(), e.device_resource_id()) for e in events]
    producer = {sid for name, sid in kernels if 'elementwise' in name}
    ours = [sid for name, sid in kernels if 'iou_matrix_kernel' in name or 'greedy_match_kernel' in name]
    assert len(producer) == 1 and len(ours) == 3
    assert ours[0] not in producer        # first launch: default stream
    assert set(ours[1:]) == producer      # inside the context: the side stream
