import os
import platform
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RESULTS = os.path.join(ROOT, 'results')
IMG = os.path.join(ROOT, 'docs', 'img')


def wall_ms(fn, min_time=0.5, max_iters=5000, sync=True):
    """Median wall-clock latency of fn() in ms (CUDA-synchronised after every call)."""
    def once():
        t0 = time.perf_counter()
        fn()
        if sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1e3
    for _ in range(3):
        once()  # warm-up (allocator, cuBLAS/cuDNN handles, caches)
    samples, spent = [], 0.0
    while spent < min_time * 1e3 and len(samples) < max_iters:
        samples.append(once())
        spent += samples[-1]
    return float(np.median(samples))


def kernel_us(fn, names, iters=50):
    """Mean device time per call (us) of CUDA kernels whose name contains any of `names`,
    measured with the PyTorch profiler (CUPTI) - i.e. pure kernel execution time."""
    from torch.profiler import ProfilerActivity, profile
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    total = 0.0
    for evt in prof.key_averages():
        if any(n in evt.key for n in names):
            total += evt.self_device_time_total
    return total / iters


def cpu_name():
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def peak_dram_gbps():
    """Theoretical DRAM bandwidth from nvidia-smi's max memory clock (DDR) and bus width."""
    import subprocess
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=clocks.max.memory', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, check=True).stdout
        mem_mhz = float(out.strip().splitlines()[0])
        bus_bits = getattr(torch.cuda.get_device_properties(0), 'memory_bus_width', 128) or 128
        return 2 * mem_mhz * 1e6 * bus_bits / 8 / 1e9
    except Exception:
        return float('nan')


def env_info():
    p = torch.cuda.get_device_properties(0)
    return {
        'gpu': p.name,
        'sm': f'{p.major}.{p.minor}',
        'sms': p.multi_processor_count,
        'vram_gb': round(p.total_memory / 2**30, 1),
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'cpu': cpu_name(),
        'os': platform.platform(),
    }


def write_csv(path, rows):
    import csv
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print('wrote', os.path.relpath(path, ROOT))


def random_boxes(n, rng, w=1280, h=720, min_size=8, max_size=200):
    xy = rng.uniform(0, [w, h], size=(n, 2)).astype(np.float32)
    wh = rng.uniform(min_size, max_size, size=(n, 2)).astype(np.float32)
    return np.concatenate([xy, xy + wh], axis=1)
