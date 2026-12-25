"""CPU forward adapters; preserve MoGe's original FP32 geometric postprocessing."""

import contextlib
import types

import numpy as np
import torch


class MoGeCPU:
    def __init__(self, model, backend, precision, threads, image_shape, batch_sizes, profile=False):
        if backend not in ("torch", "openvino") or precision not in ("f32", "f16", "bf16"):
            raise ValueError("Expected torch/openvino backend and f32/f16/bf16 precision.")
        if profile and backend != "openvino":
            raise ValueError("Kernel profiling requires OpenVINO.")
        self.model = model.cpu().float().eval()
        self.backend = backend
        self.precision = precision
        self.num_tokens = model.num_tokens_range[1]
        self.requests = {}
        self.compiled = {}
        self.last_shape = None
        original_forward = self.model.forward
        self.fp32_projection_hooks = []
        if backend == "torch" and precision in ("f16", "bf16"):
            # MoGe keeps these heads FP32 via a nested autocast; CPU disables that
            # FP32 autocast, so cast the reduced-precision inputs back explicitly.
            for module in self.model.modules():
                if getattr(module, "fp32_output_projection", False):
                    for projection in module.output_blocks:
                        self.fp32_projection_hooks.append(projection.register_forward_pre_hook(
                            lambda layer, inputs: tuple(value.float() for value in inputs)
                        ))
        if backend == "openvino":
            import openvino as ov

            class Forward(torch.nn.Module):
                def __init__(self, network, tokens):
                    super().__init__()
                    self.network = network
                    self.tokens = tokens

                def forward(self, image):
                    output = self.network(image, num_tokens=self.tokens)
                    return tuple(output[key] for key in keys)

            # Keep all existing heads, including optional normal/metric-scale heads.
            with torch.no_grad():
                example = torch.zeros((1, 3, *image_shape))
                keys = tuple(original_forward(example, num_tokens=self.num_tokens))
            self.output_keys = keys
            wrapped = Forward(self.model, self.num_tokens).eval()
            converted = ov.convert_model(wrapped, example_input=example)
            core = ov.Core()
            config = {
                "INFERENCE_PRECISION_HINT": precision,
                "INFERENCE_NUM_THREADS": threads,
                "NUM_STREAMS": 1,
                "PERFORMANCE_HINT": "LATENCY",
                "ENABLE_CPU_PINNING": False,
                "PERF_COUNT": profile,
            }
            # Compile both full and tail batch before timing; spatial size is fixed.
            for batch in sorted(set(batch_sizes)):
                graph = converted.clone()
                shape = (batch, 3, *image_shape)
                graph.reshape({graph.input(0): shape})
                self.compiled[batch] = core.compile_model(graph, "CPU", config)
                self.requests[batch] = self.compiled[batch].create_infer_request()

        def forward(network, image, num_tokens):
            if num_tokens != self.num_tokens:
                raise ValueError("Adapter was prepared for the default maximum token count.")
            if self.backend == "torch":
                if self.precision == "bf16":
                    context = torch.autocast("cpu", dtype=torch.bfloat16)
                else:
                    # f32 runs plain; f16 reuses the FP16 autocast opened by the
                    # original infer(use_fp16=True) default.
                    context = contextlib.nullcontext()
                with context:
                    return original_forward(image, num_tokens=num_tokens)
            batch = image.shape[0]
            if batch not in self.requests:
                raise ValueError(f"Unprepared OpenVINO batch size: {batch}")
            self.last_shape = batch
            output = self.requests[batch].infer({0: image.contiguous().numpy()})
            return {
                key: torch.from_numpy(np.array(output[self.compiled[batch].output(index)], copy=True))
                for index, key in enumerate(self.output_keys)
            }

        self.model.forward = types.MethodType(forward, self.model)

    def infer(self, images):
        # MoGe infer() enables FP16 by default, including on CPU; torch/f16 keeps
        # that original default while every other mode disables it explicitly.
        return self.model.infer(images, use_fp16=self.backend == "torch" and self.precision == "f16")

    def execution_profile(self):
        if self.backend != "openvino" or self.last_shape is None:
            raise RuntimeError("Run OpenVINO inference before requesting its kernel profile.")
        return [
            {"node": item.node_name, "type": item.node_type, "kernel": item.exec_type,
             "status": str(item.status)}
            for item in self.requests[self.last_shape].profiling_info
        ]
