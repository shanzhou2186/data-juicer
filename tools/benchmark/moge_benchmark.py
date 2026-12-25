"""Benchmark original MoGe mapper on the fixed 100-frame cache, without extraction."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import statistics
import tempfile
import time
from unittest.mock import patch

from tools.benchmark.deepcalib_benchmark import check_thread_affinity, resolve_cached_frames, select_cpus


def load_frames(cache):
    from data_juicer.utils.constant import MetaKeys

    manifest_path = cache / "manifest.json"
    manifest = resolve_cached_frames(json.loads(manifest_path.read_text()), cache)
    paths = [Path(frame) for sample in manifest["samples"]
             for group in sample[MetaKeys.video_frames] for frame in group]
    if len(paths) != 100 or len(set(paths)) != 100:
        raise ValueError("This benchmark requires exactly 100 distinct cached frames.")
    hashes = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return manifest["samples"], hashes


def validate_results(results, op, samples):
    import numpy as np
    from data_juicer.utils.constant import CameraCalibrationKeys as Keys, Fields

    for result, sample in zip(results, samples):
        tags = result[Fields.meta][op.tag_field_name]
        if len(tags) != len(sample[op.frame_field]):
            raise RuntimeError("Missing video calibration results.")
        for frames, video_tags in zip(sample[op.frame_field], tags):
            for key, values in video_tags.items():
                if len(values) != len(frames):
                    raise RuntimeError(f"Missing per-frame output: {key}")
            for key in (Keys.intrinsics, Keys.hfov, Keys.vfov):
                if key not in video_tags or not np.isfinite(np.asarray(video_tags[key])).all():
                    raise RuntimeError(f"Missing or nonfinite calibration: {key}")
            if op.output_depth:
                for depth_path, points_path, mask_path in zip(
                    video_tags[Keys.depth], video_tags[Keys.points], video_tags[Keys.mask]
                ):
                    depth, points, mask = (np.load(p, mmap_mode="r") for p in (depth_path, points_path, mask_path))
                    if mask.dtype != np.bool_ or depth.shape != mask.shape or points.shape != (*mask.shape, 3):
                        raise RuntimeError("Incorrect depth/points/mask shapes.")
                    if not mask.any():
                        raise RuntimeError("Model produced no valid geometry pixels.")
                    # Original infer() deliberately fills invalid pixels with infinity.
                    if not np.isfinite(depth[mask]).all() or not np.isfinite(points[mask]).all():
                        raise RuntimeError("Nonfinite geometry in valid pixels.")


def measure(op, samples, model, output_dir, repeats, warmup):
    from data_juicer.utils.constant import Fields

    def process():
        return [op.process_single({**sample, Fields.meta: {}}) for sample in samples]

    rounds = []
    results = None
    module = "data_juicer.ops.mapper.video_camera_calibration_moge_mapper"
    with patch(f"{module}.get_model", return_value=model):
        with tempfile.TemporaryDirectory(prefix="moge-warmup-", dir=output_dir) as temporary:
            op.save_dir = temporary
            for _ in range(warmup):
                # Do not accumulate warmup arrays on disk.
                for path in Path(temporary).glob("*.npy"):
                    path.unlink()
                validate_results(process(), op, samples)
        for index in range(repeats):
            stages = {"decode_preprocess": 0.0, "infer_total": 0.0, "neural_forward": 0.0, "save_arrays": 0.0}

            def timed(name, function):
                def wrapped(*args, **kwargs):
                    start = time.perf_counter()
                    try:
                        return function(*args, **kwargs)
                    finally:
                        stages[name] += time.perf_counter() - start
                return wrapped

            with ExitStack() as stack:
                if index == repeats - 1:
                    array_dir = output_dir / "arrays"
                    array_dir.mkdir(exist_ok=False)
                else:
                    array_dir = Path(stack.enter_context(
                        tempfile.TemporaryDirectory(prefix="moge-round-", dir=output_dir)
                    ))
                op.save_dir = str(array_dir.resolve())
                for owner, attribute, stage in (
                    (op, "_decode_frame", "decode_preprocess"),
                    (model, "infer", "infer_total"),
                    (model.model, "forward", "neural_forward"),
                    (op, "_save_numpy", "save_arrays"),
                ):
                    stack.enter_context(patch.object(owner, attribute, timed(stage, getattr(owner, attribute))))
                start = time.perf_counter()
                results = process()
                seconds = time.perf_counter() - start
                validate_results(results, op, samples)
            stages["geometry_and_infer_overhead"] = stages["infer_total"] - stages["neural_forward"]
            stages["other_including_postprocess"] = (
                seconds - stages["decode_preprocess"] - stages["infer_total"] - stages["save_arrays"]
            )
            rounds.append({"seconds": seconds, **stages})
            print(f"ROUND {index + 1}/{repeats}: {seconds:.6f}s", flush=True)
    return rounds, results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-cache", type=Path, default=Path("outputs/deepcalib_case001_frames_100"))
    parser.add_argument("--weights", type=Path, default=Path("outputs/moge_models/model.pt"))
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for report and final arrays.")
    parser.add_argument("--backend", choices=("torch", "openvino"), required=True)
    parser.add_argument("--precision", choices=("f32", "f16", "bf16"), required=True)
    parser.add_argument("--cores", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile-kernels", action="store_true", help="OpenVINO diagnostic only; changes timing.")
    parser.add_argument("--diagnostic-only", action="store_true", help="Run one frame for AMX evidence, not performance.")
    parser.add_argument("--disable-amx", action="store_true")
    args = parser.parse_args(argv)
    if min(args.cores, args.batch_size, args.warmup, args.repeats) < 1:
        parser.error("cores, batch-size, warmup and repeats must be positive.")
    if args.profile_kernels and args.backend != "openvino":
        parser.error("--profile-kernels requires OpenVINO.")
    if not args.weights.is_file():
        parser.error("--weights must be the existing original MoGe model.pt checkpoint.")
    if args.output_dir.exists():
        parser.error("--output-dir must not exist; reports and arrays are never overwritten.")
    cpus = select_cpus(args.cores)
    os.sched_setaffinity(0, cpus)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = str(args.cores)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if args.disable_amx:
        for name in ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA"):
            os.environ[name] = "AVX512_CORE_BF16"

    import cv2
    import torch
    from moge.model.v2 import MoGeModel
    from data_juicer.ops.mapper.video_camera_calibration_moge_mapper import VideoCameraCalibrationMogeMapper
    from data_juicer.utils.constant import MetaKeys
    from tools.benchmark.moge_backend import MoGeCPU

    torch.set_num_threads(args.cores)
    torch.set_num_interop_threads(1)
    # Avoid silently using reduced precision for the FP32 baseline.
    torch.set_float32_matmul_precision("highest")
    cv2.setNumThreads(1)
    preparation = time.perf_counter()
    samples, hashes = load_frames(args.frame_cache.resolve())
    dimensions = set()
    for path in hashes:
        image = cv2.imread(path)
        if image is None:
            raise ValueError(f"Cannot decode cached image: {path}")
        dimensions.add(image.shape[:2])
    if len(dimensions) != 1:
        raise ValueError("This fixed-shape comparison requires all frames to share one resolution.")
    image_shape = dimensions.pop()
    if args.diagnostic_only:
        sample = samples[0]
        samples = [{**sample, MetaKeys.video_frames: [[sample[MetaKeys.video_frames][0][0]]]}]
        batch_sizes = [1]
    else:
        batch_sizes = []
        for sample in samples:
            for group in sample[MetaKeys.video_frames]:
                batch_sizes.extend(min(args.batch_size, len(group) - i)
                                   for i in range(0, len(group), args.batch_size))
    preparation = time.perf_counter() - preparation
    load_start = time.perf_counter()
    network = MoGeModel.from_pretrained(args.weights.resolve())
    model = MoGeCPU(network, args.backend, args.precision, args.cores, image_shape, batch_sizes,
                    profile=args.profile_kernels)
    load_seconds = time.perf_counter() - load_start
    args.output_dir.mkdir(parents=True, exist_ok=False)
    op = VideoCameraCalibrationMogeMapper(
        model_path=str(args.weights.resolve()), accelerator="cpu", frame_batch_size=args.batch_size,
        save_dir=str(args.output_dir.resolve()), num_proc=None, auto_op_parallelism=False,
    )
    rounds, results = measure(op, samples, model, args.output_dir, args.repeats, args.warmup)
    thread_cpus = check_thread_affinity(set(cpus))
    frames = sum(len(group) for sample in samples for group in sample[op.frame_field])
    seconds = statistics.median(row["seconds"] for row in rounds)
    report = {
        "backend": args.backend, "precision": args.precision, "physical_cores": args.cores,
        "cpu_affinity": cpus, "thread_allowed_cpus_after_run": thread_cpus, "workers": 1,
        "frames": frames, "image_shape": image_shape, "num_tokens": model.num_tokens,
        "batch_size": args.batch_size, "warmup_passes": args.warmup, "rounds": rounds,
        "median_seconds": seconds, "frames_per_second": frames / seconds,
        "amortized_ms_per_frame": seconds * 1000 / frames,
        "preparation_seconds_excluded": preparation, "model_load_seconds_excluded": load_seconds,
        "diagnostic_only": args.diagnostic_only, "profiling_enabled": args.profile_kernels,
        "disable_amx_requested": args.disable_amx, "torch_version": torch.__version__,
        "isa_environment": {key: os.environ.get(key) for key in
                            ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA", "ONEDNN_VERBOSE", "DNNL_VERBOSE")},
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "frames_sha256": hashes, "results": results,
    }
    if args.backend == "openvino":
        import openvino as ov
        report["openvino_version"] = ov.__version__
        if args.profile_kernels:
            report["last_batch_kernel_profile"] = model.execution_profile()
    # Detect accidental cache changes without decoding or extracting the source video.
    _, final_hashes = load_frames(args.frame_cache.resolve())
    if final_hashes != hashes:
        raise RuntimeError("Fixed input frames changed during benchmarking.")
    with (args.output_dir / "report.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("results", "frames_sha256", "last_batch_kernel_profile")}, indent=2))


if __name__ == "__main__":
    main()
