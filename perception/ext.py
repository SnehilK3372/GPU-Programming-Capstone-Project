"""Builds (first call only) and loads the CUDA post-processing extension.

The sources live in csrc/. torch.utils.cpp_extension compiles them with nvcc
into ./build (override with POSTPROC_BUILD_DIR) and re-builds automatically
when a source file changes, so `load_extension()` is all callers need.
"""
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CSRC = os.path.join(_ROOT, 'csrc')
_SOURCES = ['postproc.cpp', 'iou.cu', 'match.cu', 'nms.cu']

_ext = None


def load_extension(verbose=False):
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load
        build_dir = os.environ.get('POSTPROC_BUILD_DIR', os.path.join(_ROOT, 'build'))
        os.makedirs(build_dir, exist_ok=True)
        _ext = load(
            name='postproc_cuda',
            sources=[os.path.join(_CSRC, s) for s in _SOURCES],
            extra_cflags=['-O3'],
            # -lineinfo maps SASS back to source lines in Nsight Compute
            extra_cuda_cflags=['-O3', '-lineinfo'],
            build_directory=build_dir,
            verbose=verbose,
        )
    return _ext


if __name__ == '__main__':
    print('Building CUDA extension (first build takes about a minute)...')
    load_extension(verbose=True)
    print('OK')
