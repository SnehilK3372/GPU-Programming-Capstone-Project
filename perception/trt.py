"""TensorRT: build an engine from ONNX, and run it on PyTorch's current stream.

The runner binds torch-allocated tensors as the engine's I/O, so there is no
extra copy and no separate CUDA stream: TensorRT's kernels are enqueued on
the same stream as the surrounding torch ops and our post-processing kernels.
"""
import os

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.environ.get('MODELS_DIR', os.path.join(_ROOT, 'models'))


def import_tensorrt():
    try:
        import tensorrt
    except ImportError:  # wheel-only install: tensorrt-cu12-bindings + tensorrt-cu12-libs
        import tensorrt_bindings as tensorrt
    return tensorrt


def onnx_path(h, w):
    return os.path.join(MODELS_DIR, f'retinanet_r50_fpn_{h}x{w}.onnx')


def engine_path(h, w, fp16=True):
    return os.path.join(MODELS_DIR, f"retinanet_r50_fpn_{h}x{w}_{'fp16' if fp16 else 'fp32'}.engine")


def build_engine(onnx_file, engine_file, fp16=True, workspace_gb=1.0):
    trt = import_tensorrt()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # explicit batch is the only mode in TRT 10
    parser = trt.OnnxParser(network, logger)
    with open(onnx_file, 'rb') as f:
        if not parser.parse(f.read()):
            errors = '\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f'ONNX parse failed:\n{errors}')
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError('TensorRT engine build failed')
    os.makedirs(os.path.dirname(engine_file), exist_ok=True)
    with open(engine_file, 'wb') as f:
        f.write(serialized)
    return engine_file


class TRTModule:
    """Callable wrapper: inputs are torch CUDA tensors, outputs are torch CUDA tensors.

    Output buffers are allocated once and reused every call, so consume them
    (on the same stream) before the next call.
    """

    def __init__(self, engine_file, device='cuda'):
        trt = import_tensorrt()
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_file, 'rb') as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f'could not deserialize {engine_file} (built for another GPU/TensorRT?)')
        self.context = self.engine.create_execution_context()

        def torch_dtype(dt):
            return {trt.float32: torch.float32, trt.float16: torch.float16,
                    trt.int32: torch.int32, trt.int64: torch.int64, trt.bool: torch.bool}[dt]

        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        is_input = {n: self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT for n in names}
        self.inputs = [(n, torch_dtype(self.engine.get_tensor_dtype(n))) for n in names if is_input[n]]
        self.outputs = []
        for n in names:
            if not is_input[n]:
                t = torch.empty(tuple(self.engine.get_tensor_shape(n)),
                                dtype=torch_dtype(self.engine.get_tensor_dtype(n)), device=device)
                self.context.set_tensor_address(n, t.data_ptr())
                self.outputs.append(t)

    def __call__(self, *args):
        for (name, dtype), x in zip(self.inputs, args):
            x = x.to(dtype).contiguous()
            self.context.set_tensor_address(name, x.data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('TensorRT execution failed')
        return tuple(self.outputs)
