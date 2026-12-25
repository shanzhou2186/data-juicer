"""DeepCalib CPU benchmark; extraction, construction and warmup are not timed."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from unittest.mock import patch


def select_cpus(cores):
    allowed = os.sched_getaffinity(0)
    topology = subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET"], text=True)
    selected, physical = [], set()
    for line in topology.splitlines():
        if line.startswith("#"):
            continue
        cpu, core, socket = map(int, line.split(","))
        if cpu in allowed and (socket, core) not in physical:
            selected.append(cpu)
            physical.add((socket, core))
        if len(selected) == cores:
            return selected
    raise ValueError(f"Only {len(selected)} distinct physical cores are available, requested {cores}.")


def resolve_cached_frames(manifest, cache):
    from data_juicer.utils.constant import MetaKeys

    cache = cache.resolve()
    for sample in manifest["samples"]:
        videos = sample["videos"]
        groups = sample[MetaKeys.video_frames]
        if len(videos) != len(groups):
            raise ValueError("Cached video/frame group counts differ.")
        for video, frames in zip(videos, groups):
            for index, frame in enumerate(frames):
                path = Path(frame)
                if not path.is_absolute():
                    path = cache / path
                elif not path.is_relative_to(cache):
                    path = cache / Path(video).stem / path.name
                path = path.resolve()
                if not path.is_relative_to(cache) or not path.is_file():
                    raise FileNotFoundError(f"Cached frame missing inside --frame-cache: {path}")
                frames[index] = str(path)
    return manifest


def prepare_frames(video_dir, cache, frame_num):
    from data_juicer.core.data import NestedDataset
    from data_juicer.ops.mapper.video_extract_frames_mapper import VideoExtractFramesMapper
    from data_juicer.utils.constant import Fields, MetaKeys

    extensions = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
    if video_dir.is_file():
        videos = [video_dir.resolve()] if video_dir.suffix.lower() in extensions else []
    elif video_dir.is_dir():
        videos = sorted(path.resolve() for path in video_dir.rglob("*")
                        if path.is_file() and path.suffix.lower() in extensions)
    else:
        raise FileNotFoundError(video_dir)
    if not videos:
        raise ValueError(f"No supported videos under {video_dir}")
    if len({path.stem for path in videos}) != len(videos):
        raise ValueError("Video stems must be unique to prevent extracted frame collisions.")
    inputs = [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in videos]
    manifest_path = cache / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["inputs"] != inputs or manifest["frame_num"] != frame_num:
            raise ValueError("Cached manifest differs from input videos/sampling; use a new --frame-cache.")
        return resolve_cached_frames(manifest, cache)
    cache.mkdir(parents=True, exist_ok=False)
    extractor = VideoExtractFramesMapper(
        frame_sampling_method="uniform", frame_num=frame_num, duration=0,
        frame_dir=str(cache), output_format="path", legacy_split_by_text_token=False,
        num_proc=None, auto_op_parallelism=False,
    )
    dataset = NestedDataset.from_list([{"videos": [str(path)], Fields.meta: {}} for path in videos])
    samples = extractor.run(dataset).to_list()
    if any(not sample[MetaKeys.video_frames][0] for sample in samples):
        raise ValueError("At least one video yielded no frames.")
    manifest = {"inputs": inputs, "frame_num": frame_num, "samples": samples}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def measure(op, samples, model, repeats, warmup):
    from data_juicer.utils.constant import CameraCalibrationKeys, Fields

    def fresh(sample):
        return {**sample, Fields.meta: {}}

    # Warm the original process path, including every batch shape in this input.
    for _ in range(warmup):
        for sample in samples:
            op.process_single(fresh(sample))
    rounds = []
    results = None
    for _ in range(repeats):
        stages = {"decode_preprocess": 0.0, "batch_preprocess": 0.0, "inference": 0.0}

        def timed(name, function):
            def wrapped(*args, **kwargs):
                start = time.perf_counter()
                try:
                    return function(*args, **kwargs)
                finally:
                    stages[name] += time.perf_counter() - start
            return wrapped

        with ExitStack() as stack:
            stack.enter_context(patch.object(op, "_decode_and_preprocess_frame",
                                            timed("decode_preprocess", op._decode_and_preprocess_frame)))
            stack.enter_context(patch.object(op, "preprocess_input", timed("batch_preprocess", op.preprocess_input)))
            stack.enter_context(patch.object(model, "predict", timed("inference", model.predict)))
            start = time.perf_counter()
            results = [op.process_single(fresh(sample)) for sample in samples]
            seconds = time.perf_counter() - start
        stages["other_including_postprocess"] = seconds - sum(stages.values())
        for sample, result in zip(samples, results):
            expected = [len(frames) for frames in sample[op.frame_field]]
            tags = result[Fields.meta][op.tag_field_name]
            if len(tags) != len(expected):
                raise RuntimeError("Incorrect number of calibrated videos.")
            for count, video_tags in zip(expected, tags):
                for key in (CameraCalibrationKeys.intrinsics, CameraCalibrationKeys.xi,
                            CameraCalibrationKeys.hfov, CameraCalibrationKeys.vfov):
                    if len(video_tags[key]) != count:
                        raise RuntimeError(f"Missing per-frame calibration results: {key}")
        rounds.append({"seconds": seconds, **stages})
    return rounds, results


def check_thread_affinity(allowed):
    observed = set()
    for task in Path("/proc/self/task").glob("[0-9]*"):
        try:
            mask = os.sched_getaffinity(int(task.name))
        except ProcessLookupError:
            continue
        if not mask.issubset(allowed):
            raise RuntimeError(f"Thread {task.name} affinity escaped: {sorted(mask)}")
        observed.update(mask)
    return sorted(observed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video-dir", type=Path, help="Recursively process a video directory.")
    source.add_argument("--video-file", type=Path, help="Process only this video; reuse --frame-cache on later runs.")
    parser.add_argument("--frame-cache", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--backend", choices=["tensorflow", "openvino"], default="tensorflow")
    parser.add_argument("--precision", choices=["f32", "f16", "bf16"], default="f32")
    parser.add_argument("--cores", type=int, default=8)
    parser.add_argument("--frame-num", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--disable-amx", action="store_true")
    parser.add_argument("--profile-kernels", action="store_true",
                        help="Diagnostic OpenVINO profiling; do not compare this timing with profiling-off runs.")
    args = parser.parse_args(argv)
    if args.video_file is not None and not args.video_file.is_file():
        parser.error("--video-file must be an existing video file.")
    if args.video_dir is not None and not args.video_dir.is_dir():
        parser.error("--video-dir must be an existing directory.")
    if min(args.cores, args.frame_num, args.batch_size, args.warmup, args.repeats) < 1:
        parser.error("cores, frame-num, batch-size, warmup and repeats must be positive.")
    if args.backend == "tensorflow" and args.precision != "f32":
        parser.error("The TensorFlow baseline uses f32; use OpenVINO for f16/bf16.")
    if args.profile_kernels and args.backend != "openvino":
        parser.error("--profile-kernels requires --backend openvino.")
    if not args.prepare_only:
        if args.weights is None or not args.weights.is_file():
            parser.error("--weights must be an existing DeepCalib .h5 weight file.")
        if args.output is None or args.output.exists():
            parser.error("--output must specify a new report file.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    cpus = select_cpus(args.cores)
    os.sched_setaffinity(0, cpus)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for name in ("OMP_NUM_THREADS", "TF_NUM_INTRAOP_THREADS"):
        os.environ[name] = str(args.cores)
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    if args.disable_amx:
        os.environ["ONEDNN_MAX_CPU_ISA"] = "AVX512_CORE_BF16"
        os.environ["DNNL_MAX_CPU_ISA"] = "AVX512_CORE_BF16"
    started = time.perf_counter()
    video_source = args.video_file if args.video_file is not None else args.video_dir
    manifest = prepare_frames(video_source.resolve(), args.frame_cache.resolve(), args.frame_num)
    preparation_seconds = time.perf_counter() - started
    if args.prepare_only:
        from data_juicer.utils.constant import MetaKeys

        frame_count = sum(len(frames) for sample in manifest["samples"]
                          for frames in sample[MetaKeys.video_frames])
        print(f"Prepared {len(manifest['samples'])} videos, {frame_count} frames in "
              f"{args.frame_cache.resolve()}; no timed calibration performed.")
        return

    import cv2
    import numpy as np
    import tensorflow as tf
    from data_juicer.ops.mapper.video_camera_calibration_deepcalib_mapper import VideoCameraCalibrationDeepcalibMapper
    from data_juicer.utils.constant import Fields
    from data_juicer.utils.model_utils import get_model

    cv2.setNumThreads(1)
    tf.config.threading.set_intra_op_parallelism_threads(args.cores)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    op = VideoCameraCalibrationDeepcalibMapper(
        model_path=str(args.weights.resolve()), frame_batch_size=args.batch_size,
        allow_cpu=True, backend=args.backend, precision=args.precision,
        inference_threads=args.cores, num_proc=None, auto_op_parallelism=False,
        profile=args.profile_kernels,
    )
    load_start = time.perf_counter()
    model = get_model(op.model_key, use_cuda=False)
    load_seconds = time.perf_counter() - load_start
    rounds, results = measure(op, manifest["samples"], model, args.repeats, args.warmup)
    thread_cpus = check_thread_affinity(set(cpus))
    frames = sum(len(frames) for sample in manifest["samples"] for frames in sample[op.frame_field])
    seconds = statistics.median(row["seconds"] for row in rounds)
    for sample in results:
        for video in sample[Fields.meta][op.tag_field_name]:
            if not all(np.isfinite(np.asarray(value)).all() for value in video.values()):
                raise RuntimeError("Nonfinite calibration outputs.")
    report = {
        "backend": args.backend, "precision": args.precision, "cpu_affinity": cpus,
        "physical_cores": args.cores, "batch_size": args.batch_size,
        "disable_amx_requested": args.disable_amx, "workers": 1,
        "profiling_enabled": args.profile_kernels,
        "thread_allowed_cpus_after_run": thread_cpus,
        "isa_environment": {key: os.environ.get(key) for key in
                            ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA", "TF_ENABLE_ONEDNN_OPTS")},
        "videos": len(results), "frames": frames, "warmup_passes": args.warmup,
        "preparation_seconds_excluded": preparation_seconds, "model_load_seconds_excluded": load_seconds,
        "median_seconds": seconds, "frames_per_second": frames / seconds,
        "amortized_ms_per_frame": seconds * 1000 / frames, "videos_per_second": len(results) / seconds,
        "rounds": rounds, "tensorflow_version": tf.__version__,
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "inputs": manifest["inputs"], "results": results,
    }
    if args.backend == "openvino":
        import openvino as ov

        report["openvino_version"] = ov.__version__
        if args.profile_kernels:
            report["last_batch_kernel_profile"] = model.execution_profile()
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("results", "inputs", "last_batch_kernel_profile")}, indent=2))


if __name__ == "__main__":
    main()
