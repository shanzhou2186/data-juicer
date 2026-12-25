import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from data_juicer.ops.mapper.video_camera_calibration_moge_mapper import VideoCameraCalibrationMogeMapper
from data_juicer.utils.constant import Fields, MetaKeys
from tools.benchmark.moge_backend import MoGeCPU
from tools.benchmark.moge_benchmark import load_frames, measure, validate_results
from tools.benchmark.moge_compare import compare_geometry
from data_juicer.utils.constant import CameraCalibrationKeys


class TinyMoGe(torch.nn.Module):
    """Small two-path model to verify adapters without downloading MoGe."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 3, 1)
        self.num_tokens_range = [1, 2]
        self.fp16_requests = []
        self.forward_dtypes = []
        self.batches = []

    def forward(self, image, num_tokens):
        points = self.conv(image).permute(0, 2, 3, 1)
        self.forward_dtypes.append(points.dtype)
        return {"points": points, "mask": image[:, 0] * 0 + 1}

    @torch.inference_mode()
    def infer(self, images, use_fp16=True):
        self.fp16_requests.append(use_fp16)
        self.batches.append(len(images))
        # Mirror the original infer(): FP16 autocast around the forward pass.
        with torch.autocast("cpu", dtype=torch.float16, enabled=use_fp16):
            output = self.forward(images, num_tokens=2)
        points = output["points"].float()
        return {"points": points, "depth": points[..., 2],
                "mask": output["mask"] > 0.5,
                "intrinsics": torch.eye(3).unsqueeze(0).repeat(len(images), 1, 1)}


class MoGeBenchmarkTest(unittest.TestCase):
    def test_geometry_comparison_ignores_invalid_pixels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tags = []
            for name, mask, depth in (
                ("reference", [[True, True], [False, False]], 2.0),
                ("candidate", [[True, False], [True, False]], 3.0),
            ):
                mask = np.array(mask)
                depths = np.where(mask, depth, np.inf)
                points = np.stack([np.zeros((2, 2)), np.zeros((2, 2)), depths], axis=-1)
                tag = {}
                for key, array in (("mask", mask), ("depth", depths), ("points", points)):
                    path = root / f"{name}_{key}.npy"
                    np.save(path, array)
                    tag[key] = [str(path)]
                tags.append(tag)
            summary = compare_geometry([tags[0]], [tags[1]], CameraCalibrationKeys)
            self.assertEqual(summary["mask_agreement_percent"], 50)
            self.assertAlmostEqual(summary["valid_mask_iou_percent"], 100 / 3)
            self.assertEqual(summary["depth_mean_relative_change_percent"], 50)
            self.assertEqual(
                summary["point_mean_displacement_relative_to_reference_camera_distance_percent"], 50
            )

    def test_reduced_precision_preserves_upstream_fp32_output_projection(self):
        class Projection(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fp32_output_projection = True
                self.output_blocks = torch.nn.ModuleList([torch.nn.Conv2d(3, 3, 1)])

            def forward(self, image):
                with torch.autocast("cpu", enabled=False):
                    return self.output_blocks[0](image)

        class WithProjection(TinyMoGe):
            def __init__(self):
                super().__init__()
                self.projection = Projection()

            def forward(self, image, num_tokens):
                features = self.conv(image)
                self.forward_dtypes.append(features.dtype)
                points = self.projection(features).permute(0, 2, 3, 1)
                return {"points": points, "mask": image[:, 0] * 0 + 1}

        for precision, forward_dtype in (("bf16", torch.bfloat16), ("f16", torch.float16)):
            network = WithProjection()
            model = MoGeCPU(network, "torch", precision, 1, (4, 6), [1])
            output = model.infer(torch.zeros(1, 3, 4, 6))
            self.assertEqual(network.forward_dtypes, [forward_dtype])
            self.assertEqual(output["points"].dtype, torch.float32)
            self.assertEqual(len(model.fp32_projection_hooks), 1)

    def test_torch_precision_controls_implicit_fp16(self):
        for precision, expected, fp16_request in (
            ("f32", torch.float32, False),
            ("bf16", torch.bfloat16, False),
            # The original infer() default keeps its own FP16 autocast.
            ("f16", torch.float16, True),
        ):
            network = TinyMoGe()
            model = MoGeCPU(network, "torch", precision, 1, (4, 6), [2, 1])
            output = model.infer(torch.zeros(2, 3, 4, 6))
            self.assertEqual(network.fp16_requests, [fp16_request])
            self.assertEqual(network.forward_dtypes, [expected])
            self.assertEqual(output["points"].dtype, torch.float32)
            self.assertFalse(network.training)

    def test_original_mapper_fresh_metadata_batches_and_output_arrays(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            network = TinyMoGe()
            model = MoGeCPU(network, "torch", "f32", 1, (4, 6), [2, 1])
            op = VideoCameraCalibrationMogeMapper(
                accelerator="cpu", frame_batch_size=2, save_dir=temporary,
                model_path="not-loaded.pt", num_proc=None, auto_op_parallelism=False,
            )
            op._decode_frame = lambda frame, device: (torch.zeros(3, 4, 6), 4, 6)
            samples = [{"videos": ["fixture.mp4"], MetaKeys.video_frames: [["a", "b", "c"]],
                        Fields.meta: {op.tag_field_name: [{"intrinsics": ["stale"]}]}}]
            original = copy.deepcopy(samples)
            rounds, results = measure(op, samples, model, output_dir, repeats=2, warmup=1)
            self.assertEqual(network.batches, [2, 1] * 3)
            self.assertEqual(samples, original)
            self.assertEqual(len(list(output_dir.rglob("*.npy"))), 9)
            validate_results(results, op, samples)
            for row in rounds:
                self.assertAlmostEqual(row["infer_total"],
                                       row["neural_forward"] + row["geometry_and_infer_overhead"])
                self.assertAlmostEqual(row["seconds"], sum(row[key] for key in
                    ("decode_preprocess", "infer_total", "save_arrays", "other_including_postprocess")))
            mask_path = results[0][Fields.meta][op.tag_field_name][0]["mask"][0]
            np.save(mask_path, np.zeros((4, 6), dtype=bool))
            with self.assertRaisesRegex(RuntimeError, "no valid geometry"):
                validate_results(results, op, samples)

    def test_fixed_cache_requires_existing_distinct_100_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frames = []
            for index in range(100):
                path = root / f"{index}.jpg"
                path.write_bytes(str(index).encode())
                frames.append(str(path))
            manifest = {"samples": [{"videos": ["fixture.mp4"], MetaKeys.video_frames: [frames]}]}
            (root / "manifest.json").write_text(json.dumps(manifest))
            samples, hashes = load_frames(root)
            self.assertEqual(len(hashes), 100)
            self.assertEqual(samples, manifest["samples"])
            Path(frames[0]).unlink()
            with self.assertRaises(FileNotFoundError):
                load_frames(root)
            manifest["samples"][0][MetaKeys.video_frames][0] = [frames[1]] * 100
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "100 distinct"):
                load_frames(root)

    def test_relocated_cache_resolves_absolute_and_relative_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "copied_cache"
            directory = cache / "fixture"
            directory.mkdir(parents=True)
            expected = []
            for index in range(100):
                frame = directory / f"frame_{index}.jpg"
                frame.write_bytes(str(index).encode())
                expected.append(str(frame))
            for relative in (False, True):
                with self.subTest(relative=relative):
                    frames = [
                        str(Path("fixture") / Path(frame).name) if relative
                        else str(Path(temporary) / "old_cache" / "fixture" / Path(frame).name)
                        for frame in expected
                    ]
                    manifest = {"samples": [{"videos": ["fixture.mp4"], MetaKeys.video_frames: [frames]}]}
                    (cache / "manifest.json").write_text(json.dumps(manifest))
                    samples, hashes = load_frames(cache)
                    self.assertEqual(samples[0][MetaKeys.video_frames], [expected])
                    self.assertEqual(set(hashes), set(expected))

    @unittest.skipUnless(importlib.util.find_spec("openvino"), "Requires isolated OpenVINO benchmark environment")
    def test_openvino_keeps_heads_order_full_and_tail_batch(self):
        network = TinyMoGe().eval()
        torch.manual_seed(7)
        images = torch.randn(3, 3, 4, 6)
        with torch.inference_mode():
            expected = network.infer(images, use_fp16=False)
        model = MoGeCPU(network, "openvino", "f32", 1, (4, 6), [3, 1], profile=True)
        for batch in (3, 1):
            output = model.infer(images[:batch])
            for key in expected:
                torch.testing.assert_close(output[key], expected[key][:batch], rtol=1e-5, atol=1e-6)
        self.assertTrue(model.execution_profile())


if __name__ == "__main__":
    unittest.main()
