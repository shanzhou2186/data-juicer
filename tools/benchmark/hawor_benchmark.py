"""HaWoR CPU benchmark with pre-extracted frames and a fixed horizontal FoV."""

import argparse
import builtins
import inspect
import json
import os
import statistics
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2
import numpy as np
import torch


def load(args):
    with ExitStack() as compat:
        compat.enter_context(patch.object(inspect, 'getargspec', inspect.getfullargspec, create=True))
        for name in ('bool', 'int', 'float', 'complex', 'object', 'str', 'unicode'):
            if name not in vars(np):
                compat.enter_context(patch.object(np, name, getattr(builtins, name, str), create=True))
        __import__('chumpy')
    from data_juicer.ops.mapper.video_hand_reconstruction_hawor_mapper import VideoHandReconstructionHaworMapper
    from data_juicer.utils.lazy_loader import LazyLoader
    from data_juicer.utils.model_utils import get_model

    with patch.object(LazyLoader, 'check_packages', return_value=None):
        mapper = VideoHandReconstructionHaworMapper(
            accelerator='cpu', hawor_model_path=str(args.root / 'weights/hawor.ckpt'),
            hawor_detector_path=str(args.root / 'weights/detector.pt'),
            hawor_config_path=str(args.root / 'weights/model_config.yaml'),
            mano_right_path=str(args.mano / 'MANO_RIGHT.pkl'), mano_left_path=str(args.mano / 'MANO_LEFT.pkl'),
        )
        model, config, right, left = get_model(mapper.model_key, None, False)
        detector = get_model(mapper.det_model_key, None, False)
    modules = [('detector', detector.model), *model.named_children(), ('right', right), ('left', left)]
    metadata = {name: [sum(param.numel() for param in net.parameters()),
                       sorted({str(param.dtype) for param in net.parameters()}), net.training] for name, net in modules}
    print(metadata)
    return mapper, model, detector, metadata


def validate(result):
    shapes = {'global_orient': (3,), 'hand_pose': (45,), 'betas': (10,), 'transl': (3,), 'joints_cam': (21, 3)}
    for side in ('left', 'right'):
        count = len(result[side]['frame_ids'])
        if count:
            for key, shape in shapes.items():
                values = np.asarray(result[side][key])
                if values.shape != (count, *shape) or not np.isfinite(values).all():
                    raise ValueError((side, key, values.shape))
    if not any(result[side]['frame_ids'] for side in ('left', 'right')):
        raise ValueError('No valid hand tracks')


def profile(stack, mapper, model, costs):
    from data_juicer.ops.common.hawor_func import TrackDatasetEval

    def measure(owner, attr, key):
        original = getattr(owner, attr)

        def timed(*values, **kwargs):
            start = perf_counter()
            output = original(*values, **kwargs)
            costs[key] += perf_counter() - start
            return output

        stack.enter_context(patch.object(owner, attr, timed))

    measure(mapper, '_decode_frames', 'read')
    measure(mapper, 'detect_track', 'track')
    measure(TrackDatasetEval, '__getitem__', 'crop')
    for key in ('backbone', 'st_module', 'mano_head', 'motion_module', 'mano'):
        measure(getattr(model, key), 'forward', key)
    measure(mapper, '_compute_mano_joints', 'joints')


def window_crops(get_item, pool):
    def read_window(dataset, index):
        if index % 16 == 0:
            indices = range(index, min(index + 16, len(dataset)))
            dataset.window = list(pool.map(partial(get_item, dataset), indices))
        return dataset.window[index % 16]

    return read_window


def compile_vit(backbone):
    import openvino as ov

    example = torch.zeros(16, 3, 256, 192)
    with torch.no_grad():
        backbone.eval()
        traced = torch.jit.trace(backbone, example, check_trace=False)
        graph = ov.convert_model(traced, example_input=example, input=list(example.shape))
    core = ov.Core()
    compiled = {}
    for precision in ('f32', 'bf16', 'f16'):
        net = core.compile_model(graph, 'CPU', {
            'INFERENCE_PRECISION_HINT': precision, 'NUM_STREAMS': 1,
            'INFERENCE_NUM_THREADS': torch.get_num_threads(), 'ENABLE_CPU_PINNING': False,
        })
        if net.get_property('INFERENCE_PRECISION_HINT') != getattr(ov.Type, precision):
            raise ValueError(precision)
        compiled['ov_' + precision] = net
    return compiled


def compare_joints(reference, current):
    errors = []
    for side in ('left', 'right'):
        if reference[side]['frame_ids'] != current[side]['frame_ids']:
            raise ValueError('Track changed')
        if current[side]['frame_ids']:
            delta = np.asarray(current[side]['joints_cam']) - reference[side]['joints_cam']
            errors.extend(np.linalg.norm(delta, axis=-1).ravel())
    return [float(np.mean(errors)), float(np.percentile(errors, 95)), float(max(errors))]


def run(args, paths, mapper, model, detector):
    from data_juicer.ops.common import hawor_func
    from data_juicer.utils.constant import CameraCalibrationKeys, Fields

    original_training = model.training
    modes = ['default', 'eval']
    if args.compare:
        compiled = compile_vit(model.backbone)
        modes = ['eval', 'torch_bf16', 'torch_f16', 'ov_f32', 'ov_bf16', 'ov_f16', 'reuse', 'parallel',
             'combined', 'default']
    original = model.backbone.forward
    decode = mapper._decode_frames
    images = {}

    class FrameReader:
        imread = staticmethod(images.__getitem__)

        def __getattr__(self, name):
            return getattr(cv2, name)

    def remember(frames):
        decoded = decode(frames)
        images.update(zip(frames, decoded, strict=True))
        return decoded

    def forward(image):
        start = perf_counter()
        if mode.startswith('torch_'):
            with torch.autocast('cpu', dtype=torch.bfloat16 if mode == 'torch_bf16' else torch.float16):
                output = original(image).float()
        elif mode.startswith('ov_') or mode == 'combined':
            net = compiled['ov_f16' if mode == 'combined' else mode]
            output = torch.from_numpy(net(image.contiguous().numpy())[0])
        else:
            output = original(image)
        costs['backbone'] += perf_counter() - start
        return output
    records = {mode: [] for mode in modes}
    reference = {}
    repeat = {}
    costs = Counter()
    with ExitStack() as stack:
        stack.enter_context(patch.object(model, 'inference', partial(model.inference, device='cpu')))
        if args.compare:
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=8))
            stack.enter_context(patch.object(model.backbone, 'forward', forward))
        else:
            profile(stack, mapper, model, costs)
        for iteration in range(args.rounds + 1):
            offset = iteration % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                model.train(original_training if mode == 'default' else False)
                for tracker in getattr(detector.predictor, 'trackers', []):
                    tracker.reset()
                sample = {mapper.video_key: [args.video], mapper.frame_field: [paths], Fields.meta: {
                    mapper.camera_calibration_field: [{CameraCalibrationKeys.hfov: [np.pi / 2] * len(paths)}]}}
                costs.clear()
                with ExitStack() as local:
                    images.clear()
                    if mode in ('reuse', 'parallel', 'combined'):
                        local.enter_context(patch.object(mapper, '_decode_frames', remember))
                        local.enter_context(patch.object(hawor_func, 'cv2', FrameReader()))
                    if mode in ('parallel', 'combined'):
                        dataset = hawor_func.TrackDatasetEval
                        local.enter_context(patch.object(dataset, '__getitem__', window_crops(dataset.__getitem__, pool)))
                    start = perf_counter()
                    result = mapper.process_single(sample)[Fields.meta][mapper.tag_field_name][0]
                    total = perf_counter() - start
                validate(result)
                if not costs['backbone'] or (not args.compare and not costs['track']):
                    raise RuntimeError('Model hooks missed')
                if not iteration:
                    reference[mode] = result
                    continue
                repeat[mode] = max(repeat.get(mode, 0), compare_joints(reference[mode], result)[-1])
                costs['other'] = total - sum(costs.values())
                records[mode].append((total, {key: value * 100 / total for key, value in costs.items()}))
                print(iteration, mode)
    medians = {mode: statistics.median(row[0] for row in rows) for mode, rows in records.items()}
    shares = {mode: {key: statistics.mean(row[1][key] for row in rows) for key in rows[0][1]}
              for mode, rows in records.items()}
    vit = {mode: statistics.median(total * row['backbone'] for total, row in rows) for mode, rows in records.items()}
    kernels = {}
    if args.compare:
        for name, net in compiled.items():
            kernels[name] = Counter(str(node.get_rt_info()['primitiveType'].value)
                                    for node in net.get_runtime_model().get_ops() if 'primitiveType' in node.get_rt_info())
        for name, baseline in [('reuse', 'eval'), ('parallel', 'eval'), ('combined', 'ov_f16')]:
            if reference[name] != reference[baseline]:
                raise ValueError(f'Preprocessing changed output: {name}')
    return dict(training=original_training, shares=shares, repeat=repeat, reference=reference, kernels=kernels,
                errors={mode: compare_joints(reference['eval'], result) for mode, result in reference.items()},
                vit={mode: vit[modes[0]] / value for mode, value in vit.items()},
                relative={mode: [medians[modes[0]] / row[0] for row in rows] for mode, rows in records.items()},
                vs_default={mode: medians['default'] / value for mode, value in medians.items()},
                ratios={mode: medians[modes[0]] / value for mode, value in medians.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--mano', type=Path, required=True)
    parser.add_argument('--video', default='tests/ops/data/video12.mp4')
    parser.add_argument('--frames', type=int, default=16)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--compare', action='store_true')
    args = parser.parse_args()
    if args.report.exists() or args.rounds < 1:
        parser.error('Use a new report path and positive rounds')
    os.environ['DATA_JUICER_ASSETS_CACHE'] = str(args.root.resolve() / 'assets')
    torch.manual_seed(42)
    mapper, model, detector, metadata = load(args)

    with tempfile.TemporaryDirectory() as folder:
        capture = cv2.VideoCapture(args.video)
        paths = []
        for index in range(args.frames):
            valid, frame = capture.read()
            path = str(Path(folder) / f'{index:06d}.jpg')
            if not valid or not cv2.imwrite(path, frame):
                raise ValueError(args.video)
            paths.append(path)
        capture.release()
        report = run(args, paths, mapper, model, detector)
    report.update(metadata=metadata, cpus=sorted(os.sched_getaffinity(0)), video=args.video, frames=args.frames,
                  rounds=args.rounds)
    print(report['shares'], report['repeat'], report['ratios'])
    with args.report.open('x') as stream:
        json.dump(report, stream, allow_nan=False)


if __name__ == '__main__':
    main()