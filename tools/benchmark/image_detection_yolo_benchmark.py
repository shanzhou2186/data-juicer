"""Benchmark the CPU YOLO Mapper with fresh samples on every pass."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import ultralytics
from torchvision.ops import box_convert, box_iou

from data_juicer.ops.mapper.image_detection_yolo_mapper import ImageDetectionYoloMapper
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.model_utils import get_model


def compare(reference, output):
    matches = []
    for index, boxes in enumerate(reference[MetaKeys.bbox_tag]):
        predicted = output[MetaKeys.bbox_tag][index]
        labels = reference[MetaKeys.class_label_tag][index]
        classes = output[MetaKeys.class_label_tag][index]
        if not np.isfinite(predicted).all() or not np.isfinite(classes).all():
            raise ValueError(f"Non-finite detection for image {index}")
        if not len(boxes) or not len(predicted):
            continue
        overlaps = box_iou(*(box_convert(torch.from_numpy(array), "cxcywh", "xyxy") for array in (boxes, predicted)))
        overlaps[torch.from_numpy(labels[:, None] != classes)] = 0
        while overlaps.max() >= 0.5:
            row, col = divmod(int(overlaps.argmax()), len(predicted))
            matches.append(float(overlaps[row, col]))
            overlaps[row, :] = 0
            overlaps[:, col] = 0
    return {
        "matched": len(matches),
        "missing": sum(map(len, reference[MetaKeys.bbox_tag])) - len(matches),
        "extra": sum(map(len, output[MetaKeys.bbox_tag])) - len(matches),
        "mean_iou": statistics.mean(matches) if matches else None,
    }


def benchmark(args, precision, batch, channels_last=False, backend="pytorch"):
    mapper = ImageDetectionYoloMapper(
        accelerator="cpu", model_path=args.model, conf=args.conf, cpu_precision=precision,
        cpu_batch_size=batch, cpu_channels_last=channels_last, cpu_backend=backend,
    )

    def run():
        sample = {mapper.image_key: args.images, Fields.meta: {}}
        return mapper.process_single(sample)[Fields.meta]

    start = time.perf_counter()
    run()
    first_pass = time.perf_counter() - start
    model = get_model(mapper.model_key)
    if backend == "openvino":
        actual_threads = model.predictor.compiled.get_property("INFERENCE_NUM_THREADS")
        if actual_threads != args.threads:
            raise RuntimeError(f"OpenVINO initialized with {actual_threads} threads, expected {args.threads}")
    param = next(model.model.parameters())
    if param.device.type != "cpu" or param.dtype != torch.float32:
        raise RuntimeError(f"Unexpected weights: {param.device}, {param.dtype}")
    if channels_last and not param.is_contiguous(memory_format=torch.channels_last):
        raise RuntimeError("Expected channels-last convolution weights")
    torch.set_num_threads(args.threads)
    run()
    seconds = []
    for _ in range(args.rounds):
        start = time.perf_counter()
        output = run()
        seconds.append(time.perf_counter() - start)
    if torch.get_num_threads() != args.threads or len(output[MetaKeys.bbox_tag]) != len(args.images):
        raise RuntimeError("Thread count or output length changed")
    return output, {
        "first_pass_seconds": first_pass,
        "seconds": seconds,
        "median_seconds": statistics.median(seconds),
        "images_per_second": len(args.images) / statistics.median(seconds),
        "boxes": [len(boxes) for boxes in output[MetaKeys.bbox_tag]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--threads", type=int, default=min(8, len(os.sched_getaffinity(0))))
    parser.add_argument("--layouts", nargs="+", choices=["contiguous", "channels_last"], help="PyTorch layouts")
    backends = parser.add_mutually_exclusive_group()
    backends.add_argument("--backend", choices=["pytorch", "openvino", "both"], default="pytorch")
    backends.add_argument("--openvino", dest="backend", action="store_const", const="both", help="Alias for --backend both")
    precisions = parser.add_mutually_exclusive_group()
    choices = ["fp32", "bf16", "fp16"]
    precisions.add_argument("--precision", choices=choices)
    precisions.add_argument("--precisions", nargs="*", choices=choices, default=choices)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.precision:
        args.precisions = [args.precision]
    if args.backend == "openvino" and args.layouts:
        parser.error("--layouts only applies to PyTorch")
    args.layouts = [] if args.backend == "openvino" else args.layouts or ["channels_last"]
    if min(args.threads, args.rounds, args.batch) < 1:
        parser.error("threads, rounds and batch must be positive")
    if len(set(args.images)) != len(args.images):
        parser.error("Use distinct paths: the original Mapper deduplicates identical paths")
    if args.report and args.report.exists():
        parser.error("Report already exists")
    reference, baseline = benchmark(args, "original", 1)
    result = {
        "options": {**vars(args), "report": str(args.report)},
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "cpus": sorted(os.sched_getaffinity(0)), "original_fp32": baseline,
    }
    modes = [("pytorch", layout) for layout in args.layouts]
    if args.backend in ("openvino", "both"):
        import openvino as ov

        result["openvino_version"] = ov.__version__
        modes.append(("openvino", "openvino"))
    for precision in args.precisions:
        for batch in dict.fromkeys([1, args.batch]):
            for backend, layout in modes:
                channels_last = layout == "channels_last"
                output, stats = benchmark(args, precision, batch, channels_last, backend)
                stats["speedup"] = stats["images_per_second"] / baseline["images_per_second"]
                stats.update(compare(reference, output))
                suffix = "" if layout == "contiguous" else f"_{layout}"
                result[f"{precision}_batch{batch}{suffix}"] = stats
    print(json.dumps(result, indent=2))
    if args.report:
        with args.report.open("x") as stream:
            json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()