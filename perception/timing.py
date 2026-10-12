"""Per-stage timing.

GPU stages are bracketed with CUDA events on the current stream, so the
measured time is what the GPU actually spent between those two points of the
stream, not how long the host took to enqueue the work. Host stages use
perf_counter. Every stage is also an NVTX range, so the same names show up
on the Nsight Systems timeline.

Events are only resolved in resolve(), so timing never adds a sync per stage.
"""
import time
from collections import defaultdict
from contextlib import contextmanager

import numpy as np
import torch


class StageTimer:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.cuda = torch.cuda.is_available()
        self.gpu_ms = defaultdict(list)
        self.cpu_ms = defaultdict(list)
        self.stages = []  # first-seen order
        self._pending = []
        self._pool = []

    def _event(self):
        return self._pool.pop() if self._pool else torch.cuda.Event(enable_timing=True)

    @contextmanager
    def stage(self, name, gpu=True):
        if not self.enabled:
            yield
            return
        if name not in self.cpu_ms:
            self.stages.append(name)
        gpu = gpu and self.cuda
        if self.cuda:
            torch.cuda.nvtx.range_push(name)
        if gpu:
            start = self._event()
            start.record()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.cpu_ms[name].append((time.perf_counter() - t0) * 1e3)
            if gpu:
                end = self._event()
                end.record()
                self._pending.append((name, start, end))
            if self.cuda:
                torch.cuda.nvtx.range_pop()

    def resolve(self):
        """Read back finished event pairs (blocks until the last one completes)."""
        for name, start, end in self._pending:
            end.synchronize()
            self.gpu_ms[name].append(start.elapsed_time(end))
            self._pool += [start, end]
        self._pending.clear()

    def last(self, name):
        """Most recent GPU time if the stage is a GPU stage, else host time."""
        return (self.gpu_ms.get(name) or self.cpu_ms[name])[-1]

    def summary(self, skip=0):
        """Rows of {stage, clock, mean, p50, p95} in ms, ignoring the first `skip` samples."""
        self.resolve()
        rows = []
        for name in self.stages:
            clock, vals = ('gpu', self.gpu_ms[name]) if self.gpu_ms.get(name) else ('cpu', self.cpu_ms[name])
            v = np.asarray(vals[skip:] or vals)
            rows.append(dict(stage=name, clock=clock, mean=v.mean(), p50=np.percentile(v, 50),
                             p95=np.percentile(v, 95), n=len(v)))
        return rows
