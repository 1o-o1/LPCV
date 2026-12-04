"""TensorRT engine wrapper for static shapes, and a Chain that runs segment engines in order with an optional
early exit.

TensorRT is imported only inside TrtEngine.__init__. The module and the Chain class load without TensorRT.
Any object with the TrtEngine interface works in a Chain:

    engine.inputs   list of (name, shape tuple, torch dtype), in binding order
    engine.outputs  list of (name, shape tuple, torch dtype)
    engine(feeds)   feeds is {input name: tensor}. Returns {output name: tensor}.

Tensor contract of segment engines: the first segment takes "images" (1x3x224x224). Every segment returns
"logits" and "tokens". Each later segment takes the "tokens" of the segment before it as its only input.
Tokens stay on the GPU between engines.
"""
import torch

from jcommon import synchronize  # noqa: F401  (this module does not use the name)

_TORCH_DTYPES = {"FLOAT": torch.float32, "HALF": torch.float16, "INT32": torch.int32, "INT64": torch.int64,
                 "INT8": torch.int8, "BOOL": torch.bool, "UINT8": torch.uint8, "BF16": torch.bfloat16}


def trt_to_torch_dtype(trt_dtype):
    """Map a tensorrt.DataType (for example DataType.FLOAT) to a torch dtype by its name."""
    name = str(trt_dtype).split(".")[-1].upper()
    if name not in _TORCH_DTYPES:
        raise TypeError(f"unsupported TensorRT dtype {trt_dtype}")
    return _TORCH_DTYPES[name]


class TrtEngine:
    """One static-shape engine. Output buffers are allocated once and reused. The next call of the same engine
    overwrites the tensors that a call returned. Clone them if they must be kept."""

    def __init__(self, path, logger_severity="WARNING"):
        import tensorrt as trt   # imported here so that the module loads without TensorRT
        self.path = str(path)
        self._logger = trt.Logger(getattr(trt.Logger, logger_severity))
        trt.init_libnvinfer_plugins(self._logger, "")   # standard plugins, needed to load engines that use them
        self._runtime = trt.Runtime(self._logger)
        with open(self.path, "rb") as f:
            self.engine = self._runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"TensorRT could not deserialize {self.path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"could not create an execution context for {self.path}")
        self.inputs, self.outputs = [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(int(d) for d in self.engine.get_tensor_shape(name))
            if any(d < 0 for d in shape):
                raise ValueError(f"{self.path}: tensor {name} has a dynamic shape {shape}; static shapes only")
            entry = (name, shape, trt_to_torch_dtype(self.engine.get_tensor_dtype(name)))
            mode = self.engine.get_tensor_mode(name)
            (self.inputs if mode == trt.TensorIOMode.INPUT else self.outputs).append(entry)
        self._out = {n: torch.empty(s, dtype=d, device="cuda") for n, s, d in self.outputs}
        for n, t in self._out.items():
            self.context.set_tensor_address(n, int(t.data_ptr()))

    def __call__(self, feeds):
        for name, shape, dtype in self.inputs:
            x = feeds[name]
            if tuple(x.shape) != shape or x.dtype != dtype or x.device.type != "cuda":
                raise ValueError(f"{self.path}: input {name} must be {shape} {dtype} on cuda, "
                                 f"got {tuple(x.shape)} {x.dtype} on {x.device}")
            if not x.is_contiguous():
                raise ValueError(f"{self.path}: input {name} is not contiguous")
            self.context.set_tensor_address(name, int(x.data_ptr()))
        # The engine is queued on the current CUDA stream of PyTorch. The host does not wait here. The work
        # runs in order with every other PyTorch operation on that stream (the next engine, softmax, .cpu()).
        if not self.context.execute_async_v3(stream_handle=torch.cuda.current_stream().cuda_stream):
            raise RuntimeError(f"{self.path}: execute_async_v3 failed")
        return self._out


def max_softmax(logits):
    """Max softmax probability of a 1xC logits tensor, as a host float.

    float() copies one scalar from the GPU to the host. The host waits here until every engine queued for
    this image has finished."""
    return float(logits.float().softmax(-1).amax())


class Chain:
    """Engines 1..n run in order. Engine k > 1 takes the carry output of engine k - 1 as its only input."""

    def __init__(self, engines, carry="tokens", logits="logits"):
        if not engines:
            raise ValueError("a chain needs at least one engine")
        if len({id(e) for e in engines}) != len(engines):
            raise ValueError("the same engine object appears twice; its reused output buffer would be "
                             "overwritten while it is still the next engine's input")
        self.engines, self.carry, self.logits = list(engines), carry, logits
        if len(self.engines[0].inputs) != 1:
            raise ValueError(f"engine 1 must have one input, has {[i[0] for i in self.engines[0].inputs]}")
        for k, eng in enumerate(self.engines, 1):
            outs = {n: (s, d) for n, s, d in eng.outputs}
            if logits not in outs:
                raise ValueError(f"engine {k} has no output {logits!r}: {sorted(outs)}")
            if k < len(self.engines):
                nxt = self.engines[k]
                if carry not in outs:
                    raise ValueError(f"engine {k} has no output {carry!r}: {sorted(outs)}")
                if len(nxt.inputs) != 1 or tuple(nxt.inputs[0][1:]) != outs[carry]:
                    raise ValueError(f"engine {k + 1} input {nxt.inputs} does not match engine {k} "
                                     f"output {carry} {outs[carry]}")
        self.image_input = self.engines[0].inputs[0]

    def __len__(self):
        return len(self.engines)

    def run(self, images, depth):
        """Fixed depth: run engines 1..depth and return the logits of engine depth. No host wait inside."""
        if not 1 <= depth <= len(self.engines):
            raise ValueError(f"depth {depth} outside 1..{len(self.engines)}")
        x = images
        for k in range(depth):
            out = self.engines[k]({self.engines[k].inputs[0][0]: x})
            x = out[self.carry] if k + 1 < depth else None
        return out[self.logits]

    def run_adaptive(self, images, threshold):
        """Early exit: after engine k < n, exit when max softmax >= threshold. Engine n always exits.
        Returns (logits, exit depth k). The host waits for the GPU once per non-final engine, in max_softmax."""
        x = images
        n = len(self.engines)
        for k in range(1, n + 1):
            eng = self.engines[k - 1]
            out = eng({eng.inputs[0][0]: x})
            if k == n:
                return out[self.logits], k
            if max_softmax(out[self.logits]) >= threshold:   # The host waits for the GPU here (see max_softmax).
                return out[self.logits], k
            x = out[self.carry]


def load_chain(paths, carry="tokens", logits="logits"):
    """TrtEngine for each path, in order, wrapped in a Chain."""
    return Chain([TrtEngine(p) for p in paths], carry=carry, logits=logits)
