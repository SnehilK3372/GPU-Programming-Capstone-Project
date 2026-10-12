import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA GPU')


def random_boxes(n, rng, w=640.0, h=480.0, max_size=120.0):
    xy = rng.uniform(0, [w, h], size=(n, 2))
    wh = rng.uniform(1, max_size, size=(n, 2))
    return np.concatenate([xy, xy + wh], axis=1).astype(np.float32)
