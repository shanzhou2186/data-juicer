import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from data_juicer.ops.mapper.video_camera_calibration_deepcalib_mapper import VideoCameraCalibrationDeepcalibMapper
from data_juicer.utils.constant import CameraCalibrationKeys, Fields, MetaKeys
from data_juicer.utils.model_utils import prepare_deepcalib_model
from tools.benchmark.deepcalib_benchmark import measure, select_cpus


class FakeModel:
    def __init__(self):
        self.batches = []

    def predict(self, images):
        self.batches.append(len(images))
        return [np.full((len(images), 1), 0.5), np.full((len(images), 1), 0.25)]


class DeepCalibBenchmarkTest(unittest.TestCase):
    def test_original_process_warmup_and_fresh_rounds(self):
        op = object.__new__(VideoCameraCalibrationDeepcalibMapper)
        op.model_key = "test"
        op.video_key = "videos"
        op.frame_field = MetaKeys.video_frames
        op.tag_field_name = MetaKeys.camera_calibration_deepcalib_tags
        op.frame_batch_size = 2
        op.INPUT_SIZE = 299
        op.focal_start, op.focal_end = 40, 500
        op.accelerator = "cpu"
        op.preprocess_input = lambda images: images
        op._decode_and_preprocess_frame = lambda frame: (np.zeros((299, 299, 3)), 480, 640)
        samples = [{
            "videos": ["example.mp4"], MetaKeys.video_frames: [["a", "b", "c"]],
            Fields.meta: {op.tag_field_name: ["stale-result"]},
        }]
        original = copy.deepcopy(samples)
        model = FakeModel()
        module = "data_juicer.ops.mapper.video_camera_calibration_deepcalib_mapper"
        with patch(f"{module}.get_model", return_value=model):
            rounds, results = measure(op, samples, model, repeats=3, warmup=1)
        self.assertEqual(model.batches, [2, 1] * 4)
        self.assertEqual(len(rounds), 3)
        self.assertEqual(samples, original)
        for row in rounds:
            self.assertGreater(row["seconds"], 0)
            self.assertAlmostEqual(
                row["seconds"],
                sum(row[key] for key in ("decode_preprocess", "batch_preprocess", "inference",
                                        "other_including_postprocess")),
            )
        tags = results[0][Fields.meta][op.tag_field_name][0]
        self.assertEqual(len(tags[CameraCalibrationKeys.intrinsics]), 3)
        self.assertAlmostEqual(tags[CameraCalibrationKeys.xi][0], 0.3)
        expected_focal = (0.5 * 461 + 40) * 640 / 299
        self.assertAlmostEqual(tags[CameraCalibrationKeys.intrinsics][0][0][0], expected_focal)

    def test_default_loader_still_requires_cuda(self):
        with self.assertRaisesRegex(ValueError, "CUDA device"):
            prepare_deepcalib_model("unused.h5", device="cpu")

    def test_tensorflow_bf16_rejected(self):
        with self.assertRaisesRegex(ValueError, "OpenVINO backend"):
            prepare_deepcalib_model("unused.h5", device="cpu", allow_cpu=True, precision="bf16")

    def test_physical_core_selection_skips_smt(self):
        topology = "# CPU,Core,Socket\n0,0,0\n1,0,0\n2,1,0\n3,2,0\n"
        with patch("os.sched_getaffinity", return_value={0, 1, 2, 3}), \
                patch("subprocess.check_output", return_value=topology):
            self.assertEqual(select_cpus(2), [0, 2])
            with self.assertRaisesRegex(ValueError, "distinct physical"):
                select_cpus(4)

    def test_relocated_cache_uses_local_frames(self):
        import hashlib
        import json
        from tools.benchmark.deepcalib_benchmark import prepare_frames

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / "one.mp4"
            video.write_bytes(b"video")
            old_frame = root / "old_cache" / "one" / "frame_0.jpg"
            old_frame.parent.mkdir(parents=True)
            old_frame.write_bytes(b"old frame")
            cache = root / "copied_cache"
            local_frame = cache / "one" / "frame_0.jpg"
            local_frame.parent.mkdir(parents=True)
            local_frame.write_bytes(b"local frame")
            manifest = {
                "inputs": [{"path": str(video), "sha256": hashlib.sha256(b"video").hexdigest()}],
                "frame_num": 1,
                "samples": [{"videos": [str(video)], MetaKeys.video_frames: [[str(old_frame)]]}],
            }
            manifest_path = cache / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))
            original_manifest = manifest_path.read_bytes()
            with patch("data_juicer.ops.mapper.video_extract_frames_mapper.VideoExtractFramesMapper") as extractor:
                for old_exists in (True, False):
                    with self.subTest(old_exists=old_exists):
                        if not old_exists:
                            old_frame.unlink()
                        result = prepare_frames(video, cache, 1)
                        self.assertEqual(result["samples"][0][MetaKeys.video_frames], [[str(local_frame)]])
                        self.assertEqual(manifest_path.read_bytes(), original_manifest)
                local_frame.unlink()
                with self.assertRaises(FileNotFoundError):
                    prepare_frames(video, cache, 1)
                extractor.assert_not_called()

    def test_prepared_cache_does_not_extract_again(self):
        import json
        from tools.benchmark.deepcalib_benchmark import prepare_frames

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            videos = root / "videos"
            videos.mkdir()
            video = videos / "one.mp4"
            video.write_bytes(b"fixture")
            cache = root / "frames"
            cache.mkdir()
            frame = cache / "frame.jpg"
            frame.write_bytes(b"fixture")
            import hashlib
            manifest = {
                "inputs": [{"path": str(video.resolve()), "sha256": hashlib.sha256(b"fixture").hexdigest()}],
                "frame_num": 1,
                "samples": [{"videos": [str(video)], MetaKeys.video_frames: [[str(frame)]]}],
            }
            (cache / "manifest.json").write_text(json.dumps(manifest))
            with patch("data_juicer.ops.mapper.video_extract_frames_mapper.VideoExtractFramesMapper") as extractor:
                self.assertEqual(prepare_frames(videos, cache, 1), manifest)
                (videos / "another.mp4").write_bytes(b"not-selected")
                self.assertEqual(prepare_frames(video, cache, 1), manifest)
                extractor.assert_not_called()
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                prepare_frames(video, cache, 2)


if __name__ == "__main__":
    unittest.main()
