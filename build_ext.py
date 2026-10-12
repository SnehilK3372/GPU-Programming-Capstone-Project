# runtime build helper using PyTorch's cpp_extension
import os
from torch.utils.cpp_extension import load

this_dir = os.path.dirname(os.path.abspath(__file__))
cpp = os.path.join(this_dir, 'post_proc_cuda.cpp')
cu = os.path.join(this_dir, 'post_proc_cuda.cu')
build_dir = os.path.join(this_dir, 'build')

_ext = None


def load_extension(verbose=False):
    """JIT-compile (first call only) and import the CUDA extension.

    The build is cached in ./build, so later runs just import the .so.
    """
    global _ext
    if _ext is None:
        os.makedirs(build_dir, exist_ok=True)
        _ext = load(name='postproc_cuda', sources=[cpp, cu],
                    build_directory=build_dir, verbose=verbose)
    return _ext


if __name__ == '__main__':
    print('Building CUDA extension (this may take a minute)...')
    load_extension(verbose=True)
    print('Built postproc_cuda extension in', build_dir)
