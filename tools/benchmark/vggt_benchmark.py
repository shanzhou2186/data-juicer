"""Benchmark the VGGT mapper's default and explicit FP16 CPU paths with Torch."""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from tools.benchmark.deepcalib_benchmark import check_thread_affinity, select_cpus


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_frames(video, frame_dir, frame_num, duration):
    from data_juicer.core.data import NestedDataset
    from data_juicer.ops.mapper.vggt_mapper import VggtMapper
    from data_juicer.utils.constant import MetaKeys
    from data_juicer.utils.mm_utils import SpecialTokens

    manifest_path = frame_dir / "manifest.json"
    source_hash = sha256_file(video)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (manifest["video_sha256"] != source_hash or manifest["frame_num"] != frame_num
                or manifest["duration"] != duration):
            raise ValueError("Existing frame cache belongs to different video or sampling parameters.")
        paths = [Path(path) for path in manifest["frames"]]
        if len(paths) != manifest["frame_count"] or any(not path.is_file() for path in paths):
            raise ValueError("Existing frame cache is incomplete.")
        return paths, source_hash

    frame_dir.mkdir(parents=True, exist_ok=True)
    mapper = VggtMapper(
        frame_num=frame_num,
        duration=duration,
        frame_dir=str(frame_dir.resolve()),
        accelerator="cpu",
    )
    dataset = NestedDataset.from_list([{"text": SpecialTokens.video, "videos": [str(video.resolve())]}])
    extracted = mapper.fused_ops[0].run(dataset).to_list()[0]
    frame_groups = extracted[MetaKeys.video_frames]
    if len(frame_groups) != 1:
        raise RuntimeError(f"Expected frames from one video, got {len(frame_groups)} groups.")
    paths = [Path(path).resolve() for path in frame_groups[0]]
    if len(paths) != frame_num:
        raise RuntimeError(f"Expected {frame_num} sampled frames, got {len(paths)}.")
    manifest = {
        "video": str(video.resolve()),
        "video_sha256": source_hash,
        "frame_num": frame_num,
        "duration": duration,
        "frames": [str(path) for path in paths],
        "frame_count": len(paths),
        "frame_sha256": {str(path): sha256_file(path) for path in paths},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return paths, source_hash


class VGGTGraph:
    """Expose the same default mapper neural heads as one fixed-shape graph."""

    def __new__(cls, model, torch, use_fp16=False):
        class Graph(torch.nn.Module):
            def __init__(self, network, autocast_fp16):
                super().__init__()
                self.network = network
                self.autocast_fp16 = autocast_fp16

            def forward(self, images):
                with torch.autocast("cpu", dtype=torch.float16, enabled=self.autocast_fp16):
                    tokens, patch_start_idx = self.network.aggregator(images)
                    pose_enc = self.network.camera_head(tokens)[-1]
                    depth, depth_conf = self.network.depth_head(tokens, images, patch_start_idx)
                    point_map, point_conf = self.network.point_head(tokens, images, patch_start_idx)
                return pose_enc, depth, depth_conf, point_map, point_conf

        return Graph(model, use_fp16).eval()


def run_postprocess(outputs, image_size, pose_encoding_to_extri_intri, unproject_depth_map_to_point_map):
    pose_enc, depth, depth_conf, point_map, point_conf = outputs
    extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, image_size)
    points_from_unprojection = unproject_depth_map_to_point_map(
        depth.squeeze(0), extrinsic.squeeze(0), intrinsic.squeeze(0)
    )
    return {
        "pose_enc": pose_enc,
        "extrinsic": extrinsic,
        "intrinsic": intrinsic,
        "depth_map": depth,
        "depth_conf": depth_conf,
        "point_map": point_map,
        "point_conf": point_conf,
        "points_from_unprojection": points_from_unprojection,
    }


def to_numpy_outputs(outputs):
    import numpy as np

    arrays = {
        key: value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
        for key, value in outputs.items()
    }
    for key, value in arrays.items():
        if not np.isfinite(value).all():
            raise RuntimeError(f"Model output {key} contains nonfinite values.")
    return arrays


def compare_outputs(arrays, reference_path):
    import numpy as np

    with np.load(reference_path) as reference:
        comparison = {}
        for key, value in arrays.items():
            if key not in reference or value.shape != reference[key].shape:
                raise ValueError(f"Output shape/key mismatch for {key}.")
            delta = np.abs(value.astype(np.float64) - reference[key].astype(np.float64))
            comparison[key] = {
                "max_abs": float(delta.max(initial=0)),
                "mean_abs": float(delta.mean()),
                "reference_max_abs": float(np.abs(reference[key]).max(initial=0)),
            }
    return comparison


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-file", type=Path,
                        default=Path.home() / "video-data/480p_selected_30/case_001.mp4")
    parser.add_argument("--model-path", default="facebook/VGGT-1B")
    parser.add_argument("--frame-dir", type=Path, default=Path("outputs/vggt_benchmark/frames"))
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; existing results are not overwritten.")
    parser.add_argument("--precision", choices=("default", "f16"), default="default")
    parser.add_argument("--cores", type=int, default=32)
    parser.add_argument("--frame-num", type=int, default=3)
    parser.add_argument("--duration", type=float, default=0)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--compare-to", type=Path)
    args = parser.parse_args(argv)
    if min(args.cores, args.frame_num, args.warmup, args.repeats) < 1 or args.duration < 0:
        parser.error("cores, frame-num, warmup and repeats must be positive; duration must be nonnegative.")
    if not args.video_file.is_file():
        parser.error(f"Video does not exist: {args.video_file}")
    if args.output_dir.exists():
        parser.error("--output-dir must be new; reports and arrays are never overwritten.")

    cpus = select_cpus(args.cores)
    os.sched_setaffinity(0, cpus)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = str(args.cores)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    import cv2
    import numpy as np
    import torch
    from data_juicer.utils.cache_utils import DATA_JUICER_ASSETS_CACHE
    from data_juicer.utils.model_utils import get_model

    vggt_repo_path = os.path.join(DATA_JUICER_ASSETS_CACHE, "vggt")
    if vggt_repo_path not in sys.path:
        sys.path.append(vggt_repo_path)
    unproject_depth_map_to_point_map = importlib.import_module(
        "vggt.utils.geometry"
    ).unproject_depth_map_to_point_map
    pose_encoding_to_extri_intri = importlib.import_module(
        "vggt.utils.pose_enc"
    ).pose_encoding_to_extri_intri

    torch.set_num_threads(args.cores)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    cv2.setNumThreads(1)

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    prep_start = time.perf_counter()
    frame_paths, video_hash = prepare_frames(
        args.video_file.resolve(), args.frame_dir.resolve(), args.frame_num, args.duration
    )
    input_hashes = {str(path): sha256_file(path) for path in frame_paths}
    load_and_preprocess_images = importlib.import_module("vggt.utils.load_fn").load_and_preprocess_images

    images = load_and_preprocess_images([str(path) for path in frame_paths]).to("cpu")
    if images.shape[0] != args.frame_num:
        raise RuntimeError(f"Expected {args.frame_num} model frames, got {images.shape[0]}.")
    example = images[None].contiguous()
    prep_seconds = time.perf_counter() - prep_start

    from data_juicer.ops.mapper.vggt_mapper import VggtMapper

    mapper = VggtMapper(vggt_model_path=args.model_path, accelerator="cpu", frame_num=args.frame_num,
                        duration=args.duration, frame_dir=str(args.frame_dir.resolve()))
    load_start = time.perf_counter()
    model = get_model(mapper.model_key, use_cuda=False).cpu().eval()
    model_load_seconds = time.perf_counter() - load_start
    graph = VGGTGraph(model, torch, use_fp16=args.precision == "f16")

    def inference():
        with torch.inference_mode():
            return graph(example)

    def execute():
        start = time.perf_counter()
        outputs = inference()
        forward_seconds = time.perf_counter() - start
        start = time.perf_counter()
        with torch.inference_mode():
            results = run_postprocess(outputs, tuple(example.shape[-2:]),
                                      pose_encoding_to_extri_intri, unproject_depth_map_to_point_map)
        postprocess_seconds = time.perf_counter() - start
        arrays = to_numpy_outputs(results)
        expected = {
            "extrinsic": (1, args.frame_num, 3, 4),
            "intrinsic": (1, args.frame_num, 3, 3),
            "depth_map": (1, args.frame_num, *example.shape[-2:], 1),
            "point_map": (1, args.frame_num, *example.shape[-2:], 3),
        }
        for key, shape in expected.items():
            if arrays[key].shape != shape:
                raise RuntimeError(f"Unexpected {key} shape: {arrays[key].shape}, expected {shape}.")
        return forward_seconds, postprocess_seconds, arrays

    rounds = []
    last_arrays = None
    for index in range(args.warmup + args.repeats):
        for task in Path("/proc/self/task").glob("[0-9]*"):
            try:
                os.sched_setaffinity(int(task.name), cpus)
            except (ProcessLookupError, PermissionError):
                continue
        forward_seconds, postprocess_seconds, arrays = execute()
        wall_seconds = forward_seconds + postprocess_seconds
        if index >= args.warmup:
            rounds.append({"forward_seconds": forward_seconds,
                           "postprocess_seconds": postprocess_seconds,
                           "wall_seconds": wall_seconds})
            print(f"ROUND {index - args.warmup + 1}/{args.repeats}: {wall_seconds:.3f}s", flush=True)
        last_arrays = arrays

    thread_cpus = check_thread_affinity(set(cpus))
    median_seconds = statistics.median(row["wall_seconds"] for row in rounds)
    comparison = compare_outputs(last_arrays, args.compare_to) if args.compare_to else None
    args.output_dir.mkdir(parents=True, exist_ok=False)
    arrays_path = args.output_dir / "outputs.npz"
    np.savez(arrays_path, **last_arrays)
    report = {
        "precision": args.precision,
        "effective_torch_cpu_precision": (
            "float32 (original CPU default)" if args.precision == "default"
            else "CPU FP16 autocast; FP32 model weights/input; geometry postprocessing float32"
            if args.precision == "f16" else None
        ),
        "torch_mapper_dtype_attribute_on_cpu": "float16 (CUDA autocast is disabled on CPU)",
        "physical_cores": args.cores,
        "cpu_affinity": cpus,
        "thread_allowed_cpus_after_run": thread_cpus,
        "video": str(args.video_file.resolve()),
        "video_sha256": video_hash,
        "frame_count": len(frame_paths),
        "frame_shape_chw": list(images.shape[1:]),
        "frame_sha256": input_hashes,
        "model_path": args.model_path,
        "model_repo_commit": subprocess.check_output(
            ["git", "-C", vggt_repo_path, "rev-parse", "HEAD"], text=True
        ).strip(),
        "warmup_passes": args.warmup,
        "rounds": rounds,
        "median_seconds": median_seconds,
        "frames_per_second": args.frame_num / median_seconds,
        "model_load_seconds_excluded": model_load_seconds,
        "frame_prepare_and_preprocess_seconds_excluded": prep_seconds,
        "torch_version": torch.__version__,
        "outputs_npz": str(arrays_path.resolve()),
        "compare_to": str(args.compare_to.resolve()) if args.compare_to else None,
        "comparison": comparison,
    }
    with (args.output_dir / "report.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    if input_hashes != {str(path): sha256_file(path) for path in frame_paths}:
        raise RuntimeError("Frame cache changed during benchmark.")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("frame_sha256", "comparison")}, indent=2))


if __name__ == "__main__":
    main()