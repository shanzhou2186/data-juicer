"""Standalone CPU benchmark for Data-Juicer's SAM 3D Body mapper (Linux)."""

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from functools import partial, wraps
from pathlib import Path
from unittest.mock import patch

REVISION = "b5c765a0d89d789985e186d396315e7590887b94"
MODES = {
    "baseline": {},
    "fp32": {},
    "torch_fp16": {},
    "ov_fp32": {"vitdet": "f32", "moge": "f32", "sam": "f32"},
    "encoder": {"moge": "f16", "sam": "f16"},
    "mixed": {"vitdet": "f32", "moge": "f16", "sam": "f16"},
    "fp16": {"vitdet": "f16", "moge": "f16", "sam": "f16"},
}


def prepare(args, root):
    source = root / "sam-3d-body"
    subprocess.run(["git", "clone", "-qn", "--local", str(args.sam_repo), str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "checkout", "-q", "--detach", REVISION], check=True)
    replacements = {
        "sam_3d_body/sam_3d_body_estimator.py": [
            ('recursive_to(batch, "cuda")', 'recursive_to(batch, self.device)', 1),
        ],
        "sam_3d_body/models/meta_arch/sam3d_body.py": [
            ('.cuda()', '.to(batch["img"].device)', 1),
            ('recursive_to(batch_lhand, "cuda")', 'recursive_to(batch_lhand, batch["img"].device)', 1),
            ('recursive_to(batch_rhand, "cuda")', 'recursive_to(batch_rhand, batch["img"].device)', 1),
        ],
        "sam_3d_body/models/backbones/dinov3.py": [
            ('"facebookresearch/dinov3"', repr(str(args.dinov3)), 1),
            ('source="github"', 'source="local"', 1),
        ],
    }
    for indices in ("[76, 40]", "[77, 41]"):
        replacements["sam_3d_body/models/meta_arch/sam3d_body.py"].insert(
            0, (f"torch.LongTensor({indices}).cuda()", f"torch.tensor({indices}, device=joint_rotations.device)", 2)
        )
    for filename, changes in replacements.items():
        target = source / filename
        text = target.read_text()
        for old, new, count in changes:
            if text.count(old) != count:
                raise ValueError(f"Unexpected upstream code in {target}: {old}")
            text = text.replace(old, new)
        target.write_text(text)


def load_mapper(args):
    import torch
    from data_juicer.ops.mapper.image_sam_3d_body_mapper import ImageSAM3DBodyMapper
    from data_juicer.utils.constant import Fields
    from data_juicer.utils.model_utils import get_model

    with patch.object(ImageSAM3DBodyMapper, "_install_required_packages", return_value=None):
        mapper = ImageSAM3DBodyMapper(
            accelerator="cpu", num_proc=1, checkpoint_path=str(args.weights / "model.ckpt"),
            mhr_path=str(args.weights / "assets/mhr_model.pt"), detector_path=str(args.weights),
            fov_path=str(args.weights / "moge.pt"),
        )
    estimator = get_model(model_key=mapper.model_key, rank=0, use_cuda=False)
    if mapper.use_cuda() or estimator.model.backbone_dtype != torch.bfloat16:
        raise RuntimeError("Use the original SAM DINOv3 config (USE_FP16: true, FP16_TYPE: bfloat16)")
    for module in estimator.fov_estimator.fov_estimator.modules():
        if getattr(module, "fp32_output_projection", False):
            for layer in module.output_blocks:
                if isinstance(layer, torch.nn.Conv2d):
                    layer.register_forward_pre_hook(lambda layer, inputs: (inputs[0].float(),))
    return mapper, estimator, Fields.meta


def load_fp32_backbone(weights):
    import yaml
    from sam_3d_body.build_models import load_sam_3d_body

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = yaml.safe_load((weights / "model_config.yaml").read_text())
        config["TRAIN"]["USE_FP16"] = False
        (root / "model_config.yaml").write_text(yaml.safe_dump(config))
        (root / "model.ckpt").symlink_to(weights / "model.ckpt")
        model, _ = load_sam_3d_body(str(root / "model.ckpt"), device="cpu", mhr_path=str(weights / "assets/mhr_model.pt"))
        return model.backbone


@contextmanager
def timed(costs, name):
    start = time.perf_counter()
    yield
    costs[name] += time.perf_counter() - start


def compare(reference, people):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    if len(reference) != len(people):
        raise ValueError(f"Person count changed: {len(reference)} -> {len(people)}")
    if not people:
        return {}
    _, order = linear_sum_assignment(cdist([person["bbox"] for person in reference], [person["bbox"] for person in people]))
    errors = {}
    for key in ("bbox", "focal_length", "pred_keypoints_2d", "pred_keypoints_3d", "pred_vertices", "pred_cam_t"):
        delta = np.array([people[index][key] - person[key] for person, index in zip(reference, order)], dtype=float)
        distance = np.abs(delta) if key in ("bbox", "focal_length") else np.linalg.norm(delta, axis=-1)
        errors[key] = distance.ravel()
    return errors


def benchmark(args, mapper, estimator, meta):
    import numpy as np
    import torch

    modules = {"vitdet": estimator.detector.detector.backbone,
               "moge": estimator.fov_estimator.fov_estimator.encoder, "sam": estimator.model.backbone}
    modes = list(MODES) if args.mode == "all" else list(dict.fromkeys(["baseline", args.mode]))
    backend = None
    fp32_backbone = load_fp32_backbone(args.weights) if len(modes) > 1 else None
    if any(MODES[name] for name in modes):
        from tools.benchmark.sam3d_body_openvino import Backend

        backend = Backend({**modules, "sam": fp32_backbone}, args.threads)

    moge = estimator.fov_estimator.fov_estimator
    infer = moge.infer

    def instrument(name, original):
        @wraps(original)
        def forward(*inputs, **kwargs):
            with timed(costs, name):
                if mode == "torch_fp16":
                    model = fp32_backbone if name == "sam" else original
                    with torch.autocast("cpu", dtype=torch.float16):
                        output = model(*inputs, **kwargs)
                    if name == "moge":
                        return tuple(value.float() for value in output)
                    if name == "vitdet":
                        return {key: value.float() for key, value in output.items()}
                    return output
                if mode == "fp32" and name == "sam":
                    return fp32_backbone(*inputs, **kwargs)
                if name in MODES[mode]:
                    return backend.run(name, MODES[mode][name], *inputs, **kwargs)
                return original(*inputs, **kwargs)
        return forward

    for name, module in modules.items():
        module.forward = instrument(name, module.forward)
    runs = {name: [] for name in modes}
    references = []
    deviations = {}
    for iteration in range(args.rounds + 1):
        offset = iteration % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            moge.infer = infer if mode == "baseline" else partial(infer, use_fp16=False)
            estimator.model.backbone_dtype = torch.bfloat16 if mode == "baseline" else torch.float32
            costs = Counter()
            differences = {}
            compiled_before = len(backend.details) if backend else 0
            for index, image in enumerate(args.images):
                sample = {"images": [str(image)], meta: {}}
                with timed(costs, "mapper"):
                    people = mapper.process_single(sample)[meta]["sam_3d_body_data"][0]
                if not iteration and mode == "baseline":
                    references.append(people)
                if len(people) != len(references[index]):
                    raise ValueError(f"{mode}: detection count changed for {image}")
                for person in people:
                    if any(not np.isfinite(value).all() for value in person.values() if value is not None):
                        raise ValueError(f"{mode}: non-finite output for {image}")
                if not iteration:
                    for key, values in compare(references[index], people).items():
                        differences.setdefault(key, []).append(values)
            if not any(references):
                raise ValueError("No people detected; cannot benchmark the complete pipeline")
            if iteration:
                if backend and len(backend.details) != compiled_before:
                    raise RuntimeError("Graph cache exceeded during timing; split inputs into smaller shape groups")
                runs[mode].append(costs)
            else:
                deviations[mode] = {}
                for key, arrays in differences.items():
                    values = np.concatenate(arrays)
                    deviations[mode][key] = dict(mean=float(values.mean()), p95=float(np.percentile(values, 95)),
                                                 maximum=float(values.max()))
            print(f"Finished round {iteration}: {mode}", flush=True)
    medians = {name: {key: statistics.median(run[key] for run in records) for key in records[0]}
               for name, records in runs.items()}
    ratios = {name: {key: medians['baseline'][key] / value for key, value in times.items()}
              for name, times in medians.items()}
    return dict(torch=torch.__version__, revision=REVISION, baseline="CPU: ViTDet FP32, MoGe FP16 autocast, DINOv3 BF16",
                cpus=sorted(os.sched_getaffinity(0)),
                threads=args.threads, rounds=args.rounds, images=list(map(str, args.images)),
                counts=list(map(len, references)), relative_throughput=ratios, deviations=deviations,
                mapper_by_round={name: [medians["baseline"]["mapper"] / run["mapper"] for run in records]
                                 for name, records in runs.items()},
                compiled=backend.details if backend else [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--sam-repo", "--dinov3", "--weights", "--report"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--images", nargs="+", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--mode", choices=["all", *MODES], default="baseline")
    args = parser.parse_args()
    if args.report.exists() or args.rounds < 1 or not 0 < args.threads <= len(os.sched_getaffinity(0)):
        parser.error("Use a new report path, positive rounds and threads within CPU affinity")
    args.weights = args.weights.resolve()
    args.dinov3 = args.dinov3.resolve()
    files = ["model_config.yaml", "model.ckpt", "assets/mhr_model.pt", "model_final_f05665.pkl", "moge.pt"]
    for path in [*args.images, args.dinov3 / "hubconf.py", *(args.weights / item for item in files)]:
        if not path.is_file():
            parser.error(f"Missing file: {path}")
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS=str(args.threads))
    with tempfile.TemporaryDirectory(prefix="dj-sam3d-") as directory:
        root = Path(directory)
        os.environ["DATA_JUICER_ASSETS_CACHE"] = directory
        prepare(args, root)
        report = benchmark(args, *load_mapper(args))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
    print(json.dumps(report["relative_throughput"], indent=2))


if __name__ == "__main__":
    main()