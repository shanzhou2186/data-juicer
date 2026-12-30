from functools import partial
from typing import Optional

import numpy as np

from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.mm_utils import load_data_with_context, load_image
from data_juicer.utils.model_utils import get_model, prepare_model

from ..base_op import OPERATORS, TAGGING_OPS, UNFORKABLE, Mapper
from ..op_fusion import LOADED_IMAGES

OP_NAME = "image_detection_yolo_mapper"

torch = LazyLoader("torch")


def _channels_last_predictor(**kwargs):
    from ultralytics.models.yolo.detect import DetectionPredictor

    class ChannelsLastPredictor(DetectionPredictor):
        def setup_model(self, model, verbose=True):
            super().setup_model(model, verbose=verbose)
            self.model.model.to(memory_format=torch.channels_last)

        def preprocess(self, im):
            return super().preprocess(im).contiguous(memory_format=torch.channels_last)

    return ChannelsLastPredictor(**kwargs)


def _openvino_predictor(precision, **kwargs):
    import openvino as ov
    from ultralytics.models.yolo.detect import DetectionPredictor

    class OpenVINOPredictor(DetectionPredictor):
        compiled = None

        def inference(self, im, *args, **kwargs):
            if self.compiled is None:
                network = self.model.model
                head = network.model[-1]
                head.dynamic = True
                head.export = True
                head.format = "openvino"
                graph = ov.convert_model(network, example_input=im[:1], input=[-1, 3, -1, -1])
                hint = {"fp32": "f32", "fp16": "f16", "bf16": "bf16"}[precision]
                config = {
                    "INFERENCE_PRECISION_HINT": hint,
                    "INFERENCE_NUM_THREADS": torch.get_num_threads(),
                    "NUM_STREAMS": 1,
                    "ENABLE_CPU_PINNING": False,
                }
                self.compiled = ov.Core().compile_model(graph, "CPU", config)
                if self.compiled.get_property("INFERENCE_PRECISION_HINT") != getattr(ov.Type, hint):
                    raise RuntimeError(f"OpenVINO CPU did not accept the requested {precision} precision hint")
            return torch.from_numpy(self.compiled(im.numpy(), share_inputs=True)[0])

    return OpenVINOPredictor(**kwargs)


@UNFORKABLE.register_module(OP_NAME)
@TAGGING_OPS.register_module(OP_NAME)
@OPERATORS.register_module(OP_NAME)
@LOADED_IMAGES.register_module(OP_NAME)
class ImageDetectionYoloMapper(Mapper):
    """Perform object detection using YOLO on images and return bounding boxes and class
    labels.

    This operator uses a YOLO model to detect objects in images. It processes each image in
    the sample, returning the bounding boxes and class labels for detected objects. The
    operator sets the `bbox_tag` and `class_label_tag` fields in the sample's metadata. If
    no image is present or no objects are detected, it sets `bbox_tag` to an empty array and
    `class_label_tag` to -1. The operator uses a confidence score threshold and IoU
    (Intersection over Union) score threshold to filter detections."""

    _accelerator = "cuda"

    def __init__(
        self,
        imgsz=640,
        conf=0.05,
        iou=0.5,
        model_path="yolo11n.pt",
        *args,
        cpu_precision: Optional[str] = None,
        cpu_batch_size: int = 1,
        cpu_channels_last: Optional[bool] = None,
        cpu_backend: Optional[str] = None,
        **kwargs,
    ):
        """
        Initialization method.

        :param imgsz: resolution for image resizing
        :param conf: confidence score threshold
        :param iou: IoU (Intersection over Union) score threshold
        :param model_path: the path to the YOLO model.
        :param cpu_precision: 'fp32', 'bf16' or 'fp16'. Defaults to FP32 when a CPU backend
            is selected. Selecting only precision uses PyTorch. 'original' keeps the standard path.
        :param cpu_batch_size: Maximum number of same-size images per CPU call within a sample.
        :param cpu_channels_last: Enabled by default for optimized PyTorch CPU detection only.
        :param cpu_backend: 'pytorch' or 'openvino'. Omit both backend and precision to keep
            the original device selection and inference path.

        """
        if cpu_precision is None:
            cpu_precision = "original" if cpu_backend is None else "fp32"
        if cpu_backend is None:
            cpu_backend = "pytorch"
        if cpu_channels_last is None:
            cpu_channels_last = cpu_backend == "pytorch" and cpu_precision != "original"
        if cpu_backend not in ("pytorch", "openvino"):
            raise ValueError("cpu_backend must be pytorch or openvino")
        if cpu_backend == "openvino" and (cpu_precision == "original" or cpu_channels_last):
            raise ValueError("OpenVINO does not support original precision or cpu_channels_last=True")
        self.cpu_backend = cpu_backend
        if cpu_precision not in ("original", "fp32", "bf16", "fp16"):
            raise ValueError("cpu_precision must be original, fp32, bf16 or fp16")
        if not isinstance(cpu_batch_size, int) or cpu_batch_size < 1 or (
            cpu_precision == "original" and cpu_batch_size != 1
        ):
            raise ValueError("cpu_batch_size must be positive and must be 1 for original")
        if cpu_channels_last and cpu_precision == "original":
            raise ValueError("cpu_channels_last requires an explicit fp32, bf16 or fp16 precision")
        if cpu_precision != "original":
            if kwargs.get("accelerator") not in (None, "cpu"):
                raise ValueError("CPU optimizations require accelerator='cpu'")
            kwargs["accelerator"] = "cpu"
        self.cpu_precision = cpu_precision
        self.cpu_batch_size = cpu_batch_size
        self.cpu_channels_last = cpu_channels_last
        kwargs.setdefault("memory", "800MB")
        super().__init__(*args, **kwargs)

        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou

        self.model_key = prepare_model(model_type="yolo", model_path=model_path)

    def _predict_cpu(self, model, images):
        use_openvino = self.cpu_backend == "openvino"
        if (self.cpu_channels_last or use_openvino) and model.task != "detect":
            raise ValueError("CPU layout and OpenVINO optimizations require a YOLO detection model")
        predictor = _channels_last_predictor if self.cpu_channels_last else None
        if use_openvino:
            predictor = partial(_openvino_predictor, self.cpu_precision)
        groups = {}
        for index, image in enumerate(images):
            groups.setdefault(image.size, []).append(index)
        results = [None] * len(images)
        dtype = torch.bfloat16 if self.cpu_precision == "bf16" else torch.float16
        with torch.autocast("cpu", dtype=dtype, enabled=not use_openvino and self.cpu_precision != "fp32"):
            for indices in groups.values():
                for start in range(0, len(indices), self.cpu_batch_size):
                    batch = indices[start : start + self.cpu_batch_size]
                    predictions = model(
                        [images[index] for index in batch],
                        predictor=predictor,
                        device="cpu",
                        imgsz=self.imgsz,
                        conf=self.conf,
                        iou=self.iou,
                        verbose=False,
                    )
                    for index, prediction in zip(batch, predictions):
                        results[index] = prediction.boxes.to(dtype=torch.float32)
        return results

    def process_single(self, sample, rank=None, context=False):
        # there is no image in this sample
        if self.image_key not in sample or not sample[self.image_key]:
            # N x M x 4 for N images, M boxes, 4 coords
            sample[Fields.meta][MetaKeys.bbox_tag] = np.empty((0, 0, 4), dtype=np.float32)
            sample[Fields.meta][MetaKeys.class_label_tag] = -1
            return sample

        if MetaKeys.bbox_tag in sample[Fields.meta]:
            return sample

        loaded_image_keys = sample[self.image_key]
        sample, images = load_data_with_context(
            sample, context, loaded_image_keys, load_image, mm_bytes_key=self.image_bytes_key
        )

        model = get_model(self.model_key, rank=rank, use_cuda=self.use_cuda())
        sample[Fields.meta][MetaKeys.bbox_tag] = []
        sample[Fields.meta][MetaKeys.class_label_tag] = []

        if self.cpu_precision == "original":
            device = {"device": "cpu"} if self.accelerator == "cpu" else {}
            results = (
                model(image, imgsz=self.imgsz, conf=self.conf, iou=self.iou, verbose=False, **device)[0].boxes
                for image in images
            )
        else:
            results = self._predict_cpu(model, [images[key] for key in loaded_image_keys])
        for boxes in results:
            sample[Fields.meta][MetaKeys.bbox_tag].append(boxes.xywh.cpu().numpy())
            sample[Fields.meta][MetaKeys.class_label_tag].append(boxes.cls.cpu().numpy())

        # match schema
        if len(sample[Fields.meta][MetaKeys.bbox_tag]) == 0:
            sample[Fields.meta][MetaKeys.bbox_tag] = np.empty((0, 0, 4), dtype=np.float32)
            sample[Fields.meta][MetaKeys.class_label_tag] = -1
        return sample
