"""Benchmark RAM++ image tagging against the original CPU FP32 Mapper."""

import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path

import torch

from data_juicer.ops.mapper.image_tagging_mapper import ImageTaggingMapper
from data_juicer.utils.constant import Fields
from data_juicer.utils.model_utils import MODEL_ZOO, get_model


def compare(reference, predictions):
    exact = missing = extra = 0
    similarities = []
    for expected, actual in zip(reference, predictions):
        exact += expected == actual
        expected_set = set(expected) - {""}
        actual_set = set(actual) - {""}
        missing += len(expected_set - actual_set)
        extra += len(actual_set - expected_set)
        union = expected_set | actual_set
        similarities.append(len(expected_set & actual_set) / len(union) if union else 1.0)
    return {"exact_images": exact, "mean_jaccard": statistics.mean(similarities), "missing": missing, "extra": extra}


def benchmark(args, **options):
    mapper = ImageTaggingMapper(accelerator="cpu", **options)

    def run():
        sample = {mapper.image_key: args.images, Fields.meta: {}}
        return mapper.process_single(sample)[Fields.meta][mapper.tag_field_name]

    start = time.perf_counter()
    run()
    first_pass = time.perf_counter() - start
    model = get_model(mapper.model_key)
    param = next(model.parameters())
    if param.device.type != "cpu" or param.dtype != torch.float32 or model.training:
        raise RuntimeError("Expected CPU FP32 weights in eval mode")
    run()
    seconds = []
    for _ in range(args.rounds):
        start = time.perf_counter()
        output = run()
        seconds.append(time.perf_counter() - start)
        if len(output) != len(args.images) or torch.get_num_threads() != args.threads:
            raise RuntimeError("Unexpected image count or thread count")
    if mapper.cpu_backend == "openvino":
        if model._dj_tag_predictor.get_property("INFERENCE_NUM_THREADS") != args.threads:
            raise RuntimeError("Unexpected OpenVINO CPU thread count")
    MODEL_ZOO.pop(mapper.model_key, None)
    return {
        "first_pass_seconds": first_pass,
        "seconds": seconds,
        "images_per_second": len(args.images) / statistics.median(seconds),
        "tags": [tags.tolist() for tags in output],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--threads", type=int, default=min(32, len(os.sched_getaffinity(0))))
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--backend", choices=["pytorch", "openvino", "both"], default="pytorch")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16", "all"], default="all")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if min(args.threads, args.rounds, args.batch) < 1:
        parser.error("threads, rounds and batch must be positive")
    if args.report and args.report.exists():
        parser.error("Report already exists")
    torch.set_num_threads(args.threads)
    backends = ["pytorch", "openvino"] if args.backend == "both" else [args.backend]
    precisions = ["fp32", "bf16", "fp16"] if args.precision == "all" else [args.precision]
    result = {"torch": torch.__version__, "options": vars(args), "cpus": sorted(os.sched_getaffinity(0))}
    if not args.baseline_only and "openvino" in backends:
        import openvino as ov

        result["openvino"] = ov.__version__
    reference = benchmark(args)
    result["original_fp32"] = reference
    print("original_fp32", reference["images_per_second"], "images/s", flush=True)
    for backend in ([] if args.baseline_only else backends):
        for precision in precisions:
            for batch in dict.fromkeys([1, args.batch]):
                gc.collect()
                name = f"{backend}_{precision}_batch{batch}"
                stats = benchmark(args, cpu_backend=backend, cpu_precision=precision, cpu_batch_size=batch)
                stats["speedup"] = stats["images_per_second"] / reference["images_per_second"]
                stats.update(compare(reference["tags"], stats["tags"]))
                result[name] = stats
                print(name, {key: value for key, value in stats.items() if key not in ("seconds", "tags")}, flush=True)
    if args.report:
        with args.report.open("x") as stream:
            json.dump(result, stream, default=str, indent=2)


if __name__ == "__main__":
    main()