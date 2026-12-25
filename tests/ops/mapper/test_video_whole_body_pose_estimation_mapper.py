from contextlib import ExitStack
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import MagicMock, call, patch

import numpy as np

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.common import dwpose_func
from data_juicer.ops.mapper.video_whole_body_pose_estimation_mapper import VideoWholeBodyPoseEstimationMapper
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.cache_utils import DATA_JUICER_ASSETS_CACHE
from data_juicer.utils.model_utils import MODEL_ZOO
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class VideoWholeBodyPoseEstimationMapperTest(DataJuicerTestCaseBase):
    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    vid3_path = os.path.join(data_path, 'video3.mp4')
    vid4_path = os.path.join(data_path, 'video4.mp4')

    ds_list = [{
        'videos': [vid3_path]
    },  {
        'videos': [vid4_path]
    }]

    tgt_list = [{
        "body_keypoints_shape": [2, 18, 2],
        "foot_keypoints_shape": [2, 6, 2],
        "faces_keypoints_shape": [2, 68, 2],
        "hands_keypoints_shape": [4, 21, 2],
        "bbox_results_list_length": 49,
        "bbox_shape": [2, 4]
    }, {
        "body_keypoints_shape": [2, 18, 2],
        "foot_keypoints_shape": [2, 6, 2],
        "faces_keypoints_shape": [2, 68, 2],
        "hands_keypoints_shape": [4, 21, 2],
        "bbox_results_list_length": 22,
        "bbox_shape": [2, 4]
    }]

    def test(self):

        op = VideoWholeBodyPoseEstimationMapper(
            onnx_det_model="yolox_l.onnx",
            onnx_pose_model="dw-ll_ucoco_384.onnx",
            frame_num=1,
            duration=1,
            tag_field_name=MetaKeys.pose_estimation_tags,
            frame_dir=DATA_JUICER_ASSETS_CACHE,
            if_save_visualization=True,
            save_visualization_dir=DATA_JUICER_ASSETS_CACHE
        )
        dataset = Dataset.from_list(self.ds_list)
        if Fields.meta not in dataset.features:
            dataset = dataset.add_column(name=Fields.meta,
                                         column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.process, num_proc=1, with_rank=True)
        res_list = dataset.to_list()

        for sample, target in zip(res_list, self.tgt_list):
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["body_keypoints"][2]).shape), target["body_keypoints_shape"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["foot_keypoints"][2]).shape), target["foot_keypoints_shape"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["faces_keypoints"][2]).shape), target["faces_keypoints_shape"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["hands_keypoints"][2]).shape), target["hands_keypoints_shape"])
            self.assertEqual(len(sample[Fields.meta][MetaKeys.pose_estimation_tags]["bbox_results_list"]), target["bbox_results_list_length"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["bbox_results_list"][2]).shape), target["bbox_shape"])


    def test_mul_proc(self):

        op = VideoWholeBodyPoseEstimationMapper(
            onnx_det_model="yolox_l.onnx",
            onnx_pose_model="dw-ll_ucoco_384.onnx",
            frame_num=1,
            duration=1,
            tag_field_name=MetaKeys.pose_estimation_tags,
            frame_dir=DATA_JUICER_ASSETS_CACHE,
            if_save_visualization=True,
            save_visualization_dir=DATA_JUICER_ASSETS_CACHE
        )
        dataset = Dataset.from_list(self.ds_list)
        if Fields.meta not in dataset.features:
            dataset = dataset.add_column(name=Fields.meta,
                                         column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.process, num_proc=2, with_rank=True)
        res_list = dataset.to_list()

        for sample, target in zip(res_list, self.tgt_list):
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["body_keypoints"][2]).shape), target["body_keypoints_shape"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["foot_keypoints"][2]).shape), target["foot_keypoints_shape"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["faces_keypoints"][2]).shape), target["faces_keypoints_shape"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["hands_keypoints"][2]).shape), target["hands_keypoints_shape"])
            self.assertEqual(len(sample[Fields.meta][MetaKeys.pose_estimation_tags]["bbox_results_list"]), target["bbox_results_list_length"])
            self.assertEqual(list(np.array(sample[Fields.meta][MetaKeys.pose_estimation_tags]["bbox_results_list"][2]).shape), target["bbox_shape"])

    @unittest.skipUnless(
        os.getenv("DJ_RUN_DWPOSE_BENCHMARK") == "1",
        "Set DJ_RUN_DWPOSE_BENCHMARK=1 to run the full-operator benchmark.",
    )
    def test_benchmark_full_operator(self):
        start_time = time.perf_counter()

        operator_init_start = time.perf_counter()
        op = VideoWholeBodyPoseEstimationMapper(
            onnx_det_model="yolox_l.onnx",
            onnx_pose_model="dw-ll_ucoco_384.onnx",
            frame_num=1,
            duration=1,
            tag_field_name=MetaKeys.pose_estimation_tags,
            frame_dir=DATA_JUICER_ASSETS_CACHE,
            if_save_visualization=True,
            save_visualization_dir=DATA_JUICER_ASSETS_CACHE,
            num_proc=1,
            auto_op_parallelism=False,
        )
        operator_init_seconds = time.perf_counter() - operator_init_start

        dataset_start = time.perf_counter()
        dataset = Dataset.from_list(self.ds_list)
        if Fields.meta not in dataset.features:
            dataset = dataset.add_column(name=Fields.meta, column=[{}] * dataset.num_rows)
        dataset_prepare_seconds = time.perf_counter() - dataset_start

        mapper_module = __import__(VideoWholeBodyPoseEstimationMapper.__module__, fromlist=["get_model"])
        extractor = op.fused_ops[0]
        timings = {
            "video_extract": 0.0,
            "model_get": 0.0,
            "model_init": 0.0,
            "yolox": 0.0,
            "dwpose": 0.0,
            "frame_inference": 0.0,
            "frame_count": 0,
            "model_get_count": 0,
            "model_init_count": 0,
        }

        original_extract_run = extractor.run

        def timed_extract_run(*args, **kwargs):
            stage_start = time.perf_counter()
            try:
                return original_extract_run(*args, **kwargs)
            finally:
                timings["video_extract"] += time.perf_counter() - stage_start

        original_get_model = mapper_module.get_model

        def timed_get_model(*args, **kwargs):
            model_key = args[0] if args else kwargs.get("model_key")
            model_was_cached = model_key in MODEL_ZOO
            stage_start = time.perf_counter()
            try:
                return original_get_model(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - stage_start
                timings["model_get"] += elapsed
                timings["model_get_count"] += 1
                if not model_was_cached:
                    timings["model_init"] += elapsed
                    timings["model_init_count"] += 1

        original_detector_call = dwpose_func.DWposeDetector.__call__

        def timed_detector_call(detector, image):
            stage_start = time.perf_counter()
            try:
                return original_detector_call(detector, image)
            finally:
                timings["frame_inference"] += time.perf_counter() - stage_start
                timings["frame_count"] += 1

        def timed_yolox(*args, **kwargs):
            stage_start = time.perf_counter()
            try:
                return original_inference_detector(*args, **kwargs)
            finally:
                timings["yolox"] += time.perf_counter() - stage_start

        def timed_dwpose(*args, **kwargs):
            stage_start = time.perf_counter()
            try:
                return original_inference_pose(*args, **kwargs)
            finally:
                timings["dwpose"] += time.perf_counter() - stage_start

        original_inference_detector = dwpose_func.inference_detector
        original_inference_pose = dwpose_func.inference_pose
        run_start = time.perf_counter()
        with ExitStack() as patches:
            patches.enter_context(patch.object(extractor, "run", timed_extract_run))
            patches.enter_context(patch.object(mapper_module, "get_model", timed_get_model))
            patches.enter_context(patch.object(dwpose_func, "inference_detector", timed_yolox))
            patches.enter_context(patch.object(dwpose_func, "inference_pose", timed_dwpose))
            patches.enter_context(
                patch.object(dwpose_func.DWposeDetector, "__call__", timed_detector_call)
            )
            result = op.run(dataset)
        mapper_run_seconds = time.perf_counter() - run_start
        total_seconds = time.perf_counter() - start_time
        result_list = result.to_list()

        self.assertEqual(len(result_list), len(self.ds_list))
        for sample in result_list:
            self.assertIn(MetaKeys.pose_estimation_tags, sample[Fields.meta])

        other_frame_seconds = max(
            timings["frame_inference"] - timings["yolox"] - timings["dwpose"],
            0.0,
        )
        mapper_overhead_seconds = max(
            mapper_run_seconds
            - timings["video_extract"]
            - timings["model_get"]
            - timings["frame_inference"],
            0.0,
        )
        sample_count = len(result_list)
        frame_count = timings["frame_count"]
        mapper_run_without_model_init = max(mapper_run_seconds - timings["model_init"], 0.0)
        total_without_model_init = max(total_seconds - timings["model_init"], 0.0)

        print(
            "BENCHMARK VideoWholeBodyPoseEstimationMapper "
            f"videos={sample_count}, frames={frame_count}, "
            f"total_wall_time={total_seconds:.3f}s, "
            f"total_wall_time_excluding_model_init={total_without_model_init:.3f}s"
        )
        print(
            "BENCHMARK stages (seconds): "
            f"operator_init={operator_init_seconds:.3f}, "
            f"dataset_prepare={dataset_prepare_seconds:.3f}, "
            f"mapper_run={mapper_run_seconds:.3f}, "
            f"mapper_run_excluding_model_init={mapper_run_without_model_init:.3f}, "
            f"mapper_other_overhead={mapper_overhead_seconds:.3f}"
        )
        print(
            "BENCHMARK mapper_run breakdown (seconds): "
            f"video_extract={timings['video_extract']:.3f}, "
            f"model_get_total={timings['model_get']:.3f}, "
            f"model_init_included_in_model_get={timings['model_init']:.3f}, "
            f"frame_inference_total={timings['frame_inference']:.3f}"
        )
        print(
            "BENCHMARK frame_inference breakdown (seconds): "
            f"yolox={timings['yolox']:.3f}, "
            f"dwpose={timings['dwpose']:.3f}, "
            f"other_per_frame_work={other_frame_seconds:.3f}"
        )
        if sample_count:
            print(
                "BENCHMARK averages: "
                f"total_per_video={total_seconds / sample_count:.3f}s, "
                f"video_extract_per_video={timings['video_extract'] / sample_count:.3f}s"
            )
        if frame_count:
            print(
                "BENCHMARK frame averages: "
                f"yolox_per_frame={timings['yolox'] / frame_count:.3f}s, "
                f"dwpose_per_frame={timings['dwpose'] / frame_count:.3f}s, "
                f"other_per_frame={other_frame_seconds / frame_count:.3f}s"
            )
        print(
            "BENCHMARK model access: "
            f"get_model_calls={timings['model_get_count']}, "
            f"model_init_count={timings['model_init_count']} "
            "(init time is included in model_get_total)"
        )

    @unittest.skipUnless(
        os.getenv("DJ_RUN_DWPOSE_SCALE_BENCHMARK") == "1",
        "Set DJ_RUN_DWPOSE_SCALE_BENCHMARK=1 to run the batch-scale benchmark.",
    )
    def test_benchmark_video_directory(self):
        start_time = time.perf_counter()
        video_dir = os.getenv("DJ_DWPOSE_BENCHMARK_VIDEO_DIR")
        if not video_dir or not Path(video_dir).is_dir():
            self.fail("Set DJ_DWPOSE_BENCHMARK_VIDEO_DIR to an existing directory of videos.")

        supported_extensions = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
        video_paths = sorted(
            path
            for path in Path(video_dir).rglob("*")
            if path.is_file() and path.suffix.lower() in supported_extensions
        )
        video_limit = int(os.getenv("DJ_DWPOSE_BENCHMARK_VIDEO_LIMIT", "100"))
        num_proc = int(os.getenv("DJ_DWPOSE_NUM_PROC", "1"))
        frame_num = int(os.getenv("DJ_DWPOSE_FRAME_NUM", "3"))
        duration = float(os.getenv("DJ_DWPOSE_DURATION", "0"))
        if video_limit < 0 or num_proc < 1 or frame_num < 1 or duration < 0:
            self.fail("Video limit, frame count, process count, and duration must be non-negative (counts positive).")
        if video_limit:
            video_paths = video_paths[:video_limit]
        if not video_paths:
            self.fail(f"No supported video files found under {video_dir!r}.")
        stems = [path.stem for path in video_paths]
        if len(stems) != len(set(stems)):
            self.fail(
                "Video basenames must be unique because extracted frames are stored "
                "under a directory named after each video basename."
            )
        input_discovery_seconds = time.perf_counter() - start_time

        operator_start = time.perf_counter()
        frame_dir = (
            Path(DATA_JUICER_ASSETS_CACHE)
            / "dwpose_scale_benchmark"
            / f"frames_{frame_num}_duration_{duration:g}"
        )
        op = VideoWholeBodyPoseEstimationMapper(
            onnx_det_model="yolox_l.onnx",
            onnx_pose_model="dw-ll_ucoco_384.onnx",
            frame_num=frame_num,
            duration=duration,
            tag_field_name=MetaKeys.pose_estimation_tags,
            frame_dir=str(frame_dir),
            if_save_visualization=False,
            num_proc=num_proc,
            auto_op_parallelism=False,
        )
        operator_init_seconds = time.perf_counter() - operator_start

        dataset_start = time.perf_counter()
        dataset = Dataset.from_list(
            [{"videos": [str(path)]} for path in video_paths]
        )
        if Fields.meta not in dataset.features:
            dataset = dataset.add_column(name=Fields.meta, column=[{}] * dataset.num_rows)
        dataset_prepare_seconds = time.perf_counter() - dataset_start

        run_start = time.perf_counter()
        result = op.run(dataset)
        mapper_run_seconds = time.perf_counter() - run_start
        total_seconds = time.perf_counter() - start_time
        self.assertEqual(result.num_rows, len(video_paths))
        result_list = result.to_list()
        for sample in result_list:
            tags = sample[Fields.meta][MetaKeys.pose_estimation_tags]
            self.assertGreater(len(tags["bbox_results_list"]), 0)
            for field in ("body_keypoints", "foot_keypoints", "faces_keypoints", "hands_keypoints"):
                self.assertEqual(len(tags[field]), len(tags["bbox_results_list"]))

        print(
            "BENCHMARK batch VideoWholeBodyPoseEstimationMapper "
            f"videos={len(video_paths)}, frame_num={frame_num}, duration={duration}, "
            f"num_proc={num_proc}, visualization=False"
        )
        print(
            "BENCHMARK batch timing (seconds): "
            f"input_discovery={input_discovery_seconds:.3f}, "
            f"operator_init={operator_init_seconds:.3f}, "
            f"dataset_prepare={dataset_prepare_seconds:.3f}, "
            f"mapper_run={mapper_run_seconds:.3f}, "
            f"total_wall_time={total_seconds:.3f}"
        )
        self.assertGreater(mapper_run_seconds, 0)
        print(
            "BENCHMARK batch throughput: "
            f"videos_per_second={len(video_paths) / mapper_run_seconds:.3f}, "
            f"mapper_seconds_per_video={mapper_run_seconds / len(video_paths):.3f}"
        )
        report_path = os.getenv("DJ_DWPOSE_BENCHMARK_REPORT")
        if report_path:
            report = {
                "backend": os.getenv("DJ_DWPOSE_BACKEND", "onnxruntime"),
                "precision": os.getenv("DJ_DWPOSE_OPENVINO_PRECISION", "bf16")
                if os.getenv("DJ_DWPOSE_BACKEND") == "openvino" else "f32",
                "threads": os.getenv("DJ_DWPOSE_ONNX_INTRA_OP_THREADS"),
                "cpu_affinity": sorted(os.sched_getaffinity(0)),
                "num_proc": num_proc,
                "frame_num": frame_num,
                "duration": duration,
                "mapper_run_seconds": mapper_run_seconds,
                "total_wall_seconds": total_seconds,
                "videos_per_second": len(video_paths) / mapper_run_seconds,
                "results": result_list,
            }
            Path(report_path).parent.mkdir(parents=True, exist_ok=True)
            with open(report_path, "x") as output:
                json.dump(report, output, allow_nan=False)


class DwposeBackendSessionTest(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {
            "DJ_DWPOSE_BACKEND": "onnxruntime",
            "DJ_DWPOSE_ONNX_INTRA_OP_THREADS": "8",
            "DJ_DWPOSE_OPENVINO_PRECISION": "bf16",
        })
        environment.start()
        self.addCleanup(environment.stop)
        self.ort = MagicMock()
        runtime = patch.object(dwpose_func, "onnxruntime", self.ort)
        runtime.start()
        self.addCleanup(runtime.stop)
        self.ep = MagicMock()
        self.ep.get_ep_name.return_value = "OpenVINOExecutionProvider"
        plugin = patch.dict("sys.modules", {"onnxruntime_ep_openvino": self.ep})
        plugin.start()
        self.addCleanup(plugin.stop)
        self.device = MagicMock(ep_name="OpenVINOExecutionProvider", ep_metadata={"ov_device": "CPU"})
        self.ort.get_ep_devices.return_value = [self.device]
        self.ort.InferenceSession.return_value.get_providers.return_value = ["OpenVINOExecutionProvider"]

    def test_default_preserves_cpu_provider(self):
        dwpose_func.Wholebody("det.onnx", "pose.onnx", "cpu")
        self.assertEqual(self.ort.InferenceSession.call_args_list, [
            call(path_or_bytes="det.onnx", providers=["CPUExecutionProvider"],
                 sess_options=self.ort.SessionOptions.return_value),
            call(path_or_bytes="pose.onnx", providers=["CPUExecutionProvider"],
                 sess_options=self.ort.SessionOptions.return_value),
        ])
        self.ort.SessionOptions.return_value.add_provider_for_devices.assert_not_called()

    def test_openvino_bf16_options(self):
        os.environ["DJ_DWPOSE_BACKEND"] = "openvino"
        dwpose_func.Wholebody("det.onnx", "pose.onnx", "cpu")
        devices, options = self.ort.SessionOptions.return_value.add_provider_for_devices.call_args.args
        self.assertEqual(devices, [self.device])
        config = json.loads(options["load_config"])["CPU"]
        self.assertEqual(config["INFERENCE_PRECISION_HINT"], "bf16")
        self.assertEqual(config["INFERENCE_NUM_THREADS"], "8")
        self.assertEqual(config["ENABLE_CPU_PINNING"], "NO")
        for session_call in self.ort.InferenceSession.call_args_list:
            self.assertIsNone(session_call.kwargs["providers"])

    def test_openvino_rejects_provider_fallback(self):
        os.environ["DJ_DWPOSE_BACKEND"] = "openvino"
        self.ort.InferenceSession.return_value.get_providers.return_value = ["CPUExecutionProvider"]
        with self.assertRaisesRegex(RuntimeError, "fell back"):
            dwpose_func.Wholebody("det.onnx", "pose.onnx", "cpu")

    def test_openvino_registers_missing_plugin(self):
        os.environ["DJ_DWPOSE_BACKEND"] = "openvino"
        self.ort.get_ep_devices.side_effect = [[], [self.device]]
        dwpose_func.Wholebody("det.onnx", "pose.onnx", "cpu")
        self.ort.register_execution_provider_library.assert_called_once_with(
            "openvino_ep", self.ep.get_library_path.return_value
        )

    def test_openvino_rejects_missing_cpu(self):
        os.environ["DJ_DWPOSE_BACKEND"] = "openvino"
        self.ort.get_ep_devices.return_value = []
        with self.assertRaisesRegex(RuntimeError, "did not expose a CPU"):
            dwpose_func.Wholebody("det.onnx", "pose.onnx", "cpu")

    def test_openvino_fp32_options(self):
        os.environ["DJ_DWPOSE_BACKEND"] = "openvino"
        os.environ["DJ_DWPOSE_OPENVINO_PRECISION"] = "f32"
        dwpose_func.Wholebody("det.onnx", "pose.onnx", "cpu")
        options = self.ort.SessionOptions.return_value.add_provider_for_devices.call_args.args[1]
        self.assertEqual(json.loads(options["load_config"])["CPU"]["INFERENCE_PRECISION_HINT"], "f32")

    def test_invalid_thread_count(self):
        for value in ("0", "-1", "invalid"):
            with self.subTest(value=value):
                os.environ["DJ_DWPOSE_ONNX_INTRA_OP_THREADS"] = value
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    dwpose_func.Wholebody("det.onnx", "pose.onnx", "cpu")

    def test_openvino_requires_cpu(self):
        os.environ["DJ_DWPOSE_BACKEND"] = "openvino"
        with self.assertRaisesRegex(ValueError, "requires device='cpu'"):
            dwpose_func.Wholebody("det.onnx", "pose.onnx", "cuda:0")


if __name__ == '__main__':
    unittest.main()