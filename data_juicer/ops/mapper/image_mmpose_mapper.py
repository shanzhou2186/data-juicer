import importlib
import os
import subprocess
import sys
from functools import partial
from typing import Dict, Optional, Sequence, Union

from loguru import logger

from data_juicer.ops.base_op import OPERATORS, Mapper
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.model_utils import get_model, prepare_model

OP_NAME = "image_mmpose_mapper"


@OPERATORS.register_module(OP_NAME)
class ImageMMPoseMapper(Mapper):
    """Mapper to perform human keypoint detection inference using MMPose models.
    It requires three essential components for model initialization:
    - deploy_cfg (str): Path to the deployment configuration file (defines inference settings)
    - model_cfg (str): Path to the model configuration file (specifies model architecture)
    - model_files (List[str]): Model weight files including pre-trained weights and parameters

    The implementation follows the official MMPose deployment guidelines from MMDeploy.
    For detailed configuration requirements and usage examples, refer to:
    https://github.com/open-mmlab/mmdeploy/blob/main/docs/en/04-supported-codebases/mmpose.md

    """

    _accelerator = "cuda"

    def __init__(
        self,
        deploy_cfg: str = None,
        model_cfg: str = None,
        model_files: Optional[Union[str, Sequence[str]]] = None,
        pose_key: str = MetaKeys.pose_info,
        visualization_dir: str = None,
        *args,
        backend: str = "mmdeploy",
        precision: Optional[str] = None,
        inference_threads: Optional[int] = None,
        cache_preprocessing: bool = False,
        inference_batch_size: int = 1,
        **kwargs,
    ):
        """
        Initialization method.
        :param deploy_cfg: MMPose deployment config file.
        :param model_cfg: MMPose model config file.
        :param model_files: Path to the model weight files.
        :param pose_key: Key to store pose information.
        :param visualization_dir: Directory to save visualization results.
        :param backend: Keep MMDeploy's configured backend or use openvino with an ONNX deployment on CPU.
        :param precision: OpenVINO CPU precision hint, f32 (default), bf16 or f16.
        :param inference_threads: Optional positive OpenVINO thread count.
        :param cache_preprocessing: Reuse the standard top-down CPU pipeline and dataset metadata.
        :param inference_batch_size: Images per OpenVINO call within one sample.
        :param args: extra args
        :param kwargs: extra args
        """
        self._install_required_packages()

        super().__init__(*args, **kwargs)
        if backend not in ("mmdeploy", "openvino"):
            raise ValueError("backend must be mmdeploy or openvino")
        if backend == "mmdeploy" and (precision is not None or inference_threads is not None):
            raise ValueError("precision and inference_threads require backend=openvino")
        if backend == "openvino" and (self.accelerator != "cpu" or precision not in (None, "f32", "bf16", "f16")):
            raise ValueError("OpenVINO requires accelerator=cpu and precision f32, bf16 or f16")
        if inference_threads is not None and (type(inference_threads) is not int or inference_threads < 1):
            raise ValueError("inference_threads must be a positive integer")
        self.pose_key = pose_key

        self.deploy_cfg = deploy_cfg
        self.model_cfg = model_cfg
        if isinstance(model_files, str):
            self.model_files = [model_files]
        else:
            self.model_files = model_files

        self.visualization_dir = visualization_dir

        self.model_key = prepare_model(
            "mmlab",
            model_cfg=self.model_cfg,
            deploy_cfg=self.deploy_cfg,
            model_files=self.model_files,
        )
        if type(inference_batch_size) is not int or inference_batch_size < 1:
            raise ValueError("inference_batch_size must be a positive integer")
        if inference_batch_size > 1 and backend != "openvino":
            raise ValueError("Batch inference requires backend=openvino")
        if cache_preprocessing and self.accelerator != "cpu":
            raise ValueError("cache_preprocessing requires accelerator=cpu")
        self.cache_preprocessing = cache_preprocessing
        self.inference_batch_size = inference_batch_size
        if backend == "openvino" or cache_preprocessing:
            from data_juicer.ops.common.mmpose_openvino import prepare_cpu_pose

            if not self.model_files or len(self.model_files) != 1 or not str(self.model_files[0]).endswith(".onnx"):
                raise ValueError("Optimized CPU inference requires one ONNX model file")
            self.model_key = partial(
                prepare_cpu_pose, self.model_key, self.model_files[0],
                (precision or "f32") if backend == "openvino" else None,
                inference_threads, inference_batch_size, cache_preprocessing,
            )

    def _install_required_packages(self):
        try:
            importlib.import_module("mim")
        except ImportError:
            logger.info("Installing openmim...")
            try:
                subprocess.run([sys.executable, "-m", "pip", "install", "openmim"], check=True)
            except Exception:
                raise ValueError(
                    "Failed to install openmim, please refer to the documentation at "
                    "https://github.com/open-mmlab/mim/blob/main/docs/en/installation.md for installation instructions."
                )

        try:
            importlib.import_module("mmpose")
        except ImportError:
            logger.info("Installing mmpose...")
            try:
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "chumpy", "--no-build-isolation", "--no-deps"], check=True
                )
                subprocess.run([sys.executable, "-m", "mim", "install", "mmpose"], check=True)
            except Exception:
                raise ValueError(
                    "Failed to install mmpose, please refer to the documentation at "
                    "https://mmpose.readthedocs.io/en/latest/installation.html for installation instructions."
                )

        try:
            importlib.import_module("mmdet")
        except ImportError:
            logger.info("Installing mmdet using mim...")
            try:
                subprocess.run([sys.executable, "-m", "mim", "install", "mmdet==3.2.0"], check=True)
            except Exception:
                raise ValueError(
                    "Failed to install mmdet, please refer to the documentation at "
                    "https://mmdetection.readthedocs.io/en/latest/get_started.html#installation for installation instructions."
                )

    def parse_and_filter(self, data_sample) -> Dict:
        """Extract elements necessary to represent a prediction into a
        dictionary.

        It's better to contain only basic data elements such as strings and
        numbers in order to guarantee it's json-serializable.

        Args:
            data_sample (:obj:`PoseDataSample`): Predictions of the model.

        Returns:
            dict: Prediction results.
        """
        from mmpose.structures import PoseDataSample

        assert isinstance(data_sample, PoseDataSample)

        result = {
            "keypoints": [],
            "keypoint_scores": [],
            "bboxes": [],
            "bbox_scores": [],
        }
        if "pred_instances" in data_sample:
            if "keypoints" in data_sample.pred_instances:
                result["keypoints"] = data_sample.pred_instances.keypoints
            if "keypoint_scores" in data_sample.pred_instances:
                result["keypoint_scores"] = data_sample.pred_instances.keypoint_scores
            if "bboxes" in data_sample.pred_instances:
                result["bboxes"] = data_sample.pred_instances.bboxes
            if "bbox_scores" in data_sample.pred_instances:
                result["bbox_scores"] = data_sample.pred_instances.bbox_scores

        return result

    def visualize_results(self, image, model, result, output_file):
        model.task_processor.visualize(
            image=image, model=model, result=result[0], window_name="visualize", output_file=output_file
        )

    def process_single(self, sample, rank=None):
        # check if it's generated already
        if self.pose_key in sample[Fields.meta]:
            return sample

        model = get_model(self.model_key, rank, self.use_cuda())
        images = sample[self.image_key]

        from mmpose.apis.inference import dataset_meta_from_config

        dataset_meta = dataset_meta_from_config(model.task_processor.model_cfg, dataset_mode="test")
        keypoint_names = [dataset_meta["keypoint_id2name"][i] for i in range(dataset_meta["num_keypoints"])]

        results = []
        for start in range(0, len(images), self.inference_batch_size):
            group = images[start:start + self.inference_batch_size]
            if self.cache_preprocessing:
                predictions = model.cached_inputs(model, group)
            elif self.inference_batch_size > 1:
                predictions = model(group)
            else:
                results.append(model(group[0]))
                continue
            if len(predictions) != len(group):
                raise ValueError("Expected one pose result per image")
            results.extend([prediction] for prediction in predictions)
        pose_info = [self.parse_and_filter(res[0]) for res in results]
        for pinfo in pose_info:
            pinfo["keypoint_names"] = keypoint_names

        sample[Fields.meta][self.pose_key] = pose_info

        if self.visualization_dir:
            os.makedirs(self.visualization_dir, exist_ok=True)
            for i, img in enumerate(images):
                img_name = os.path.splitext(os.path.basename(img))[0]
                output_file = f"{self.visualization_dir}/{img_name}.png"
                self.visualize_results(img, model, results[i], output_file)

        return sample
