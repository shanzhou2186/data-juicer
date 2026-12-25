"""Benchmark the original Video-Depth-Anything inference loop on CPU.

Baseline is the unmodified default path (``infer_video_depth(fp32=False)``,
which on CPU runs BF16 autocast and dispatches AMX-BF16 kernels). The OpenVINO
backend replaces only ``model.forward`` for the fixed 32-frame window; window
assembly, cross-window scale/shift alignment and interpolation stay original.
Video decoding, model loading and OpenVINO conversion are excluded from timing.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

from data_juicer.utils.cache_utils import DATA_JUICER_ASSETS_CACHE
from tools.benchmark.deepcalib_benchmark import check_thread_affinity, select_cpus


def enforce_thread_affinity(cpus):
    # OpenVINO's TBB workers may reset their own mask; re-pin every live thread
    # before timing so the official measurement stays on the selected cores.
    for task in Path("/proc/self/task").glob("[0-9]*"):
        try:
            os.sched_setaffinity(int(task.name), cpus)
        except (ProcessLookupError, PermissionError):
            continue


MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}


class OpenVINOVideoDepth:
    """Replace the fixed-window forward with an OpenVINO CPU compiled model."""

    def __init__(self, model, precision, threads, window_shape, profile=False):
        import openvino as ov
        import torch

        example = torch.zeros((1, *window_shape))
        converted = ov.convert_model(model, example_input=example)
        converted.reshape({converted.input(0): (1, *window_shape)})
        config = {
            "INFERENCE_PRECISION_HINT": precision,
            "INFERENCE_NUM_THREADS": threads,
            "NUM_STREAMS": 1,
            "PERFORMANCE_HINT": "LATENCY",
            "ENABLE_CPU_PINNING": False,
            "PERF_COUNT": profile,
        }
        self.compiled = ov.Core().compile_model(converted, "CPU", config)
        self.request = self.compiled.create_infer_request()
        self.window_shape = tuple(window_shape)

    def __call__(self, x):
        import torch

        if tuple(x.shape) != (1, *self.window_shape):
            raise ValueError(f"Unexpected window shape: {tuple(x.shape)}")
        output = self.request.infer({0: x.contiguous().numpy()})
        return torch.from_numpy(output[self.compiled.output(0)].copy())

    def execution_profile(self):
        return [
            {"node": item.node_name, "type": item.node_type, "kernel": item.exec_type,
             "status": str(item.status)}
            for item in self.request.profiling_info
        ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-file", type=Path,
                        default=Path.home() / "video-data/480p_selected_30/case_001.mp4")
    parser.add_argument("--weights", type=Path,
                        default=Path.home() / ".cache/data_juicer/models/video_depth_anything_vitb.pth")
    parser.add_argument("--output", type=Path, required=True, help="New report file.")
    parser.add_argument("--backend", choices=("torch", "openvino"), required=True)
    parser.add_argument("--precision", choices=("bf16", "f32"), required=True)
    parser.add_argument("--cores", type=int, default=16)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile-kernels", action="store_true",
                        help="OpenVINO diagnostic only; do not mix its timing with official runs.")
    args = parser.parse_args(argv)
    if min(args.cores, args.frames, args.warmup, args.repeats) < 1:
        parser.error("cores, frames, warmup and repeats must be positive.")
    if args.profile_kernels and args.backend != "openvino":
        parser.error("--profile-kernels requires OpenVINO.")
    if not args.video_file.is_file() or not args.weights.is_file():
        parser.error("--video-file and --weights must exist; nothing is downloaded here.")
    if args.output.exists():
        parser.error("--output must be a new file.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cpus = select_cpus(args.cores)
    os.sched_setaffinity(0, cpus)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = str(args.cores)

    import torch

    torch.set_num_threads(args.cores)
    torch.set_num_interop_threads(1)
    import cv2

    cv2.setNumThreads(1)
    repo = os.path.join(DATA_JUICER_ASSETS_CACHE, "Video-Depth-Anything")
    if repo not in sys.path:
        sys.path.append(repo)
    from utils.dc_utils import read_video_frames
    from video_depth_anything.video_depth import VideoDepthAnything

    preparation = time.perf_counter()
    frames, fps = read_video_frames(str(args.video_file), args.frames, -1, 1280)
    if len(frames) != args.frames:
        raise ValueError(f"Expected {args.frames} decoded frames, got {len(frames)}.")
    preparation = time.perf_counter() - preparation

    load_start = time.perf_counter()
    model = VideoDepthAnything(**MODEL_CONFIGS["vitb"])
    model.load_state_dict(torch.load(args.weights, map_location="cpu"), strict=True)
    model = model.to("cpu").eval()
    # The original default is fp32=False: on CPU this is BF16 autocast (AMX-BF16
    # verified via oneDNN verbose); fp32=True disables autocast entirely.
    fp32 = args.precision == "f32"
    window_shape = None
    if args.backend == "openvino":
        import numpy as np

        # Capture the exact transformed window shape with a probing forward.
        captured = {}
        original_forward = model.forward

        def probe(x):
            captured["shape"] = tuple(x.shape[1:])
            return original_forward(x)

        model.forward = probe
        model.infer_video_depth(frames[:1].copy(), fps, input_size=518, device="cpu", fp32=True)
        model.forward = original_forward
        window_shape = captured["shape"]
        adapter = OpenVINOVideoDepth(model, args.precision, args.cores, window_shape,
                                     profile=args.profile_kernels)
        model.forward = adapter
        fp32 = True  # OpenVINO precision comes from the hint, not torch autocast.
    load_seconds = time.perf_counter() - load_start
    enforce_thread_affinity(set(cpus))

    rounds = []
    depths = None
    for index in range(args.warmup + args.repeats):
        start = time.perf_counter()
        depths, out_fps = model.infer_video_depth(frames, fps, input_size=518, device="cpu", fp32=fp32)
        seconds = time.perf_counter() - start
        import numpy as np

        stacked = np.asarray(depths)
        if stacked.shape != (args.frames, frames.shape[1], frames.shape[2]) or not np.isfinite(stacked).all():
            raise RuntimeError(f"Invalid depth output: shape {stacked.shape}")
        if index >= args.warmup:
            rounds.append(seconds)
            print(f"ROUND {index - args.warmup + 1}/{args.repeats}: {seconds:.3f}s", flush=True)

    thread_cpus = check_thread_affinity(set(cpus))
    median = statistics.median(rounds)
    report = {
        "backend": args.backend, "precision": args.precision, "physical_cores": args.cores,
        "cpu_affinity": cpus, "thread_allowed_cpus_after_run": thread_cpus,
        "frames": args.frames, "fps_out": out_fps,
        "original_resolution": [int(frames.shape[1]), int(frames.shape[2])],
        "window_shape": list(window_shape) if window_shape else None,
        "warmup_passes": args.warmup, "round_seconds": rounds,
        "median_seconds": median, "frames_per_second": args.frames / median,
        "amortized_ms_per_frame": median * 1000 / args.frames,
        "preparation_seconds_excluded": preparation, "model_load_seconds_excluded": load_seconds,
        "profiling_enabled": args.profile_kernels, "torch_version": torch.__version__,
        "video_sha256": hashlib.sha256(args.video_file.read_bytes()).hexdigest(),
        "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "isa_environment": {key: os.environ.get(key) for key in
                            ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA", "ONEDNN_VERBOSE")},
        "depth_summary_per_frame": [[float(stacked[i].min()), float(stacked[i].mean()),
                                     float(stacked[i].max())] for i in range(args.frames)],
    }
    if args.backend == "openvino":
        import openvino as ov

        report["openvino_version"] = ov.__version__
        if args.profile_kernels:
            report["last_window_kernel_profile"] = model.forward.execution_profile()
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    depth_path = args.output.with_suffix(".depths.npy")
    import numpy as np

    np.save(depth_path, stacked)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ("depth_summary_per_frame", "last_window_kernel_profile")}, indent=2))


if __name__ == "__main__":
    main()
