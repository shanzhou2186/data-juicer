from copy import deepcopy

import numpy as np
import torch
from mmdeploy.backend.base import BaseWrapper


class CachedPoseInputs:
    def __init__(self, processor):
        from mmcv.transforms import Compose
        from mmdeploy.codebase.mmpose.deploy.pose_detection import _get_dataset_metainfo
        from mmpose.registry import TRANSFORMS

        cfg = processor.model_cfg
        pipeline = cfg.test_dataloader.dataset.pipeline
        if cfg.model.type != "TopdownPoseEstimator" or [step.type for step in pipeline] != [
            "LoadImage", "GetBBoxCenterScale", "TopdownAffine", "PackPoseInputs"
        ]:
            raise ValueError("cache_preprocessing requires the standard MMPose top-down affine pipeline")
        self.pipeline = Compose([TRANSFORMS.build(step) for step in pipeline])
        self.metadata = _get_dataset_metainfo(cfg)

    def __call__(self, model, images):
        import mmcv

        batch = {"inputs": [], "data_samples": []}
        for image in images:
            pixels = mmcv.imread(image) if isinstance(image, str) else image
            height, width = pixels.shape[:2]
            data = dict(img=pixels, img_path=image if isinstance(image, str) else "",
                        bbox=np.array([[0, 0, width, height]]), bbox_score=np.array([1]))
            data.update(deepcopy(self.metadata))
            item = self.pipeline(data)
            batch["inputs"].append(item["inputs"])
            batch["data_samples"].append(item["data_samples"])
        with torch.no_grad():
            return model.model.test_step(batch)


class OpenVINOPoseWrapper(BaseWrapper):
    def __init__(self, model_path, output_names, precision, threads, batch_size):
        import openvino as ov

        super().__init__(output_names)
        config = {
            "INFERENCE_PRECISION_HINT": precision,
            "NUM_STREAMS": 1,
            "PERFORMANCE_HINT": "LATENCY",
            "ENABLE_CPU_PINNING": False,
        }
        if threads is not None:
            config["INFERENCE_NUM_THREADS"] = threads
        core = ov.Core()
        self.batch_size = batch_size
        graph = str(model_path)
        if batch_size > 1:
            graph = core.read_model(graph)
            shape = graph.input().partial_shape
            shape[0] = batch_size
            try:
                graph.reshape(shape)
            except RuntimeError as error:
                raise ValueError("Cannot reshape pose model; use inference_batch_size=1") from error
        compiled = core.compile_model(graph, "CPU", config)
        self.outputs = {name: compiled.output(name) for name in output_names}
        self.request = compiled.create_infer_request()

    def forward(self, inputs):
        tensors = {name: tensor.detach().cpu().numpy() for name, tensor in inputs.items()}
        if self.batch_size == 1:
            values = self.request.infer(tensors)
            return {name: torch.from_numpy(values[port]) for name, port in self.outputs.items()}
        name, images = next(iter(tensors.items()))
        count = len(images)
        if count < self.batch_size:
            tensors[name] = np.concatenate([images, np.repeat(images[-1:], self.batch_size - count, axis=0)])
        values = self.request.infer(tensors)
        if any(values[port].shape[0] != self.batch_size for port in self.outputs.values()):
            raise ValueError("Expected one output per image; use inference_batch_size=1")
        return {name: torch.from_numpy(values[port][:count]) for name, port in self.outputs.items()}


def prepare_cpu_pose(factory, model_path, precision, threads, batch_size, cache, device):
    if device != "cpu":
        raise ValueError("Optimized pose inference requires CPU")
    model = factory(device=device)
    if precision:
        model.model.wrapper = OpenVINOPoseWrapper(model_path, model.model.output_names, precision, threads, batch_size)
    if cache:
        model.cached_inputs = CachedPoseInputs(model.task_processor)
    return model