"""Static CPU graphs for the three SAM 3D Body benchmark backbones."""

from collections import Counter
from copy import copy
from functools import lru_cache

import openvino as ov
import torch


class Adapter(torch.nn.Module):
    def __init__(self, module, args, kwargs, keys):
        super().__init__()
        self.module = module
        self.args = args
        self.kwargs = kwargs
        self.keys = keys

    def forward(self, image):
        output = self.module(image, *self.args, **self.kwargs)
        if self.keys:
            return tuple(output[key] for key in self.keys)
        return output


class Backend:
    def __init__(self, modules, threads):
        self.core = ov.Core()
        self.models = {name: copy(module) for name, module in modules.items()}
        self.threads = threads
        self.details = []
        self.compiled = lru_cache(maxsize=10)(self._compile)

    def _compile(self, name, precision, shape, args, options):
        module = self.models[name]
        with torch.inference_mode(False), torch.no_grad():
            example = torch.zeros(shape, dtype=torch.float32)
            keys = tuple(module(example)) if name == "vitdet" else ()
            wrapped = Adapter(module, args, dict(options), keys).eval()
            traced = torch.jit.trace(wrapped, example, check_trace=False)
            graph = ov.convert_model(traced, example_input=example)
            graph.reshape({0: list(shape)})
            config = {
                "INFERENCE_PRECISION_HINT": precision,
                "INFERENCE_NUM_THREADS": self.threads,
                "NUM_STREAMS": 1,
                "ENABLE_CPU_PINNING": False,
                "PERFORMANCE_HINT": "LATENCY",
            }
            compiled = self.core.compile_model(graph, "CPU", config)
        if compiled.get_property("INFERENCE_PRECISION_HINT") != getattr(ov.Type, precision):
            raise RuntimeError(f"CPU plugin did not accept {precision} for {name}")
        kernels = Counter()
        for node in compiled.get_runtime_model().get_ops():
            info = node.get_rt_info()
            if "primitiveType" in info:
                kernels[info["primitiveType"].value] += 1
        self.details.append(dict(name=name, precision=precision, shape=shape, kernels=kernels, version=ov.__version__))
        return compiled, keys

    def run(self, name, precision, image, *args, **kwargs):
        compiled, keys = self.compiled(name, precision, tuple(image.shape), args, tuple(sorted(kwargs.items())))
        results = compiled([image.detach().contiguous().numpy()])
        outputs = tuple(torch.from_numpy(results[port]).float() for port in compiled.outputs)
        if keys:
            return dict(zip(keys, outputs, strict=True))
        return outputs if len(outputs) > 1 else outputs[0]