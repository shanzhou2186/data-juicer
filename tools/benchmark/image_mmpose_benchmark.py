"""Compare MMDeploy ONNX Runtime CPU and OpenVINO FP32/BF16/FP16 on one HRNet ONNX export."""

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np


def run_mapper(mapper, wrapper, images, repeats):
    from data_juicer.utils.constant import Fields

    def before_forward(module, inputs):
        starts.append(time.perf_counter())

    def after_forward(module, inputs, result):
        finishes.append(time.perf_counter())

    wrapper.register_forward_pre_hook(before_forward)
    wrapper.register_forward_hook(after_forward)
    elapsed = []
    inference = []
    shares = []
    for iteration in range(repeats + 1):
        starts, finishes = [], []
        sample = {mapper.image_key: images, Fields.meta: {}}
        start = time.perf_counter()
        output = mapper.process_single(sample)[Fields.meta][mapper.pose_key]
        duration = time.perf_counter() - start
        expected = math.ceil(len(images) / mapper.inference_batch_size)
        if len(starts) != expected or len(finishes) != expected:
            raise RuntimeError('Expected one backend call per batch')
        if iteration:
            elapsed.append(duration)
            inference.append(sum(end - begin for begin, end in zip(starts, finishes)))
            shares.append(inference[-1] / duration)
        if len(output) != len(images):
            raise ValueError("Expected one pose result per image")
    return statistics.median(elapsed), statistics.median(inference), statistics.median(shares), output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images-dir', type=Path, required=True)
    parser.add_argument('--onnx-model', required=True)
    parser.add_argument('--model-config', required=True)
    parser.add_argument('--deploy-config', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--limit-images', type=int)
    parser.add_argument('--batch-sizes', nargs='+', type=int, default=[1, 4, 8, 16])
    args = parser.parse_args()
    images = sorted(str(path) for path in args.images_dir.iterdir()
                    if path.suffix.lower() in {'.jpg', '.jpeg', '.png'})[:args.limit_images]
    if not images or args.repeats < 1 or min(args.batch_sizes) < 1 or (args.limit_images is not None and args.limit_images < 1):
        parser.error('Provide images and positive repeat/image counts')
    from data_juicer.ops.mapper.image_mmpose_mapper import ImageMMPoseMapper

    import onnxruntime as ort
    import openvino as ov
    from data_juicer.utils.model_utils import get_model, free_models

    cpus = sorted(os.sched_getaffinity(0))
    report = {'images': len(images), 'cpus': cpus, 'repeats': args.repeats,
              'onnxruntime': ort.__version__, 'openvino': ov.__version__, 'results': {}}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cases = [(precision, size, cache) for precision in ('onnxruntime', 'f32', 'bf16', 'f16')
             for size in ([1] if precision == 'onnxruntime' else sorted({1, *args.batch_sizes}))
             for cache in (False, True)]
    for precision, size, cache in cases:
        name = precision + (f'_b{size}' if size > 1 else '') + ('_cache' if cache else '')
        options = {} if precision == 'onnxruntime' else dict(backend='openvino', precision=precision, inference_threads=len(cpus))
        mapper = ImageMMPoseMapper(accelerator='cpu', model_cfg=args.model_config,
                                   cache_preprocessing=cache, inference_batch_size=size,
                                   deploy_cfg=args.deploy_config, model_files=args.onnx_model, **options)
        session = ort.SessionOptions()
        session.intra_op_num_threads = len(cpus)
        with patch.object(ort, 'SessionOptions', return_value=session):
            model = get_model(mapper.model_key, use_cuda=False)
        if precision == 'onnxruntime' and model.model.wrapper.sess.get_providers() != ['CPUExecutionProvider']:
            raise RuntimeError('Expected ONNX Runtime CPU baseline')
        duration, inference, share, output = run_mapper(mapper, model.model.wrapper, images, args.repeats)
        arrays = {key: np.stack([item[key] for item in output])
                  for key in ('keypoints', 'keypoint_scores', 'bboxes', 'bbox_scores')}
        if arrays['keypoints'].shape != (len(images), 1, 17, 2) or not all(
                np.isfinite(value).all() for value in arrays.values()):
            raise ValueError('Expected finite COCO 17-point predictions')
        np.savez(args.output_dir / f'{name}.npz', images=images, names=output[0]['keypoint_names'], **arrays)
        if name == 'onnxruntime':
            reference = arrays
            names = output[0]['keypoint_names']
            baseline = duration
            baseline_inference = inference
        if any(item['keypoint_names'] != names for item in output):
            raise ValueError('Keypoint names differ from the baseline')
        if name == precision:
            single = arrays
            single_duration = duration
        identical = all(np.array_equal(value, single[key]) for key, value in arrays.items())
        delta = np.linalg.norm(arrays['keypoints'] - reference['keypoints'], axis=-1)
        scores = np.abs(arrays['keypoint_scores'] - reference['keypoint_scores'])
        confident = delta[reference['keypoint_scores'] >= 0.5]
        report['results'][name] = dict(relative_throughput=baseline / duration,
                                       relative_to_single=single_duration / duration,
                                       identical_to_single=identical, batch_size=size, cache=cache,
                           relative_inference_throughput=baseline_inference / inference,
                           inference_share=share, changed_points=int(np.count_nonzero(delta)),
                           confident_count=int(confident.size),
                           confident_changed=int(np.count_nonzero(confident)),
                           confident_max=float(confident.max()) if confident.size else None,
                                       pixel_p95=float(np.percentile(delta, 95)), pixel_max=float(delta.max()),
                                       score_p95=float(np.percentile(scores, 95)))
        free_models()
        del model
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output_dir / 'report.json').write_text(text)
    print(text)


if __name__ == '__main__':
    main()