"""CPU benchmark for the WiLoR video mapper. Use trusted model files only."""
import argparse
import inspect
import json
import os
import statistics
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch


def load(args, root):
    import builtins

    with ExitStack() as compat:
        compat.enter_context(patch.object(inspect, 'getargspec', inspect.getfullargspec, create=True))
        for name in ('bool', 'int', 'float', 'complex', 'object', 'str', 'unicode'):
            if name not in vars(np):
                compat.enter_context(patch.object(np, name, getattr(builtins, name, str), create=True))
        __import__('chumpy')

    from data_juicer.ops.mapper.video_hand_reconstruction_mapper import VideoHandReconstructionMapper
    from data_juicer.utils.lazy_loader import LazyLoader
    from data_juicer.utils.model_utils import get_model

    with patch.object(LazyLoader, 'check_packages', return_value=None):
        mapper = VideoHandReconstructionMapper(
            accelerator='cpu', frame_num=args.frames, frame_dir=str(root / 'frames'),
            if_save_mesh=args.render, if_save_visualization=args.render,
            save_mesh_dir=str(root / 'mesh'), save_visualization_dir=str(root / 'overlay'),
            mano_right_path=str(args.mano), detector_model_path=str(args.weights / 'detector.pt'),
            wilor_model_path=str(args.weights / 'wilor_final.ckpt'),
            wilor_model_config=str(args.assets / 'WiLoR/pretrained_models/model_config.yaml'),
        )
    model, detector, config, renderer = get_model(mapper.model_key, None, False)
    print('parameters', [(type(net).__name__, sum(param.numel() for param in net.parameters()),
                          str(next(net.parameters()).dtype), net.training) for net in (model, detector.model)])
    return mapper, model, detector, config, renderer


def validate(tags):
    shapes = {'vertices': (778, 3), 'camera_translation': (3,), 'if_right_hand': (),
              'joints': (21, 3), 'keypoints': (778, 2)}
    counts = list(map(len, tags['vertices']))
    for key, shape in shapes.items():
        if list(map(len, tags[key])) != counts:
            raise ValueError(key)
        for hands in tags[key]:
            for hand in hands:
                value = np.asarray(hand)
                if value.shape != shape or not np.isfinite(value).all():
                    raise ValueError((key, value.shape))
    return counts


def profile(args, mapper, model, detector, config, renderer):
    import cv2
    import trimesh
    from data_juicer.utils.constant import Fields

    costs = Counter()
    batches = []
    with ExitStack() as stack:
        stack.enter_context(patch('data_juicer.ops.mapper.video_hand_reconstruction_mapper.get_model',
                      return_value=(model, detector, config, renderer)))
        def instrument(obj, method, name):
            original = getattr(obj, method)

            def timed(*inputs, **kwargs):
                nonlocal mano_index
                label = name
                if name == 'vit':
                    batches.append(len(inputs[0]))
                    mano_index = 0
                if name == 'mano':
                    mano_index += 1
                    label += str(mano_index)
                start = perf_counter()
                result = original(*inputs, **kwargs)
                costs[label] += perf_counter() - start
                return result

            stack.enter_context(patch.object(obj, method, timed))

        mano_index = 0
        instrument(mapper.fused_ops[0], 'run', 'extract')
        instrument(cv2, 'imread', 'read')
        instrument(type(detector), '__call__', 'yolo')
        instrument(mapper.ViTDetDataset, '__getitem__', 'crop')
        instrument(model.backbone, 'forward', 'vit')
        instrument(model.mano, 'forward', 'mano')
        instrument(model.refine_net, 'forward', 'refine')
        instrument(mapper, 'project_full_img', 'project')
        if args.render:
            instrument(renderer, 'vertices_to_trimesh', 'mesh')
            instrument(trimesh.Trimesh, 'export', 'export')
            instrument(renderer, 'render_rgba_multiple', 'render')
            instrument(cv2, 'imwrite', 'write')
        runs = []
        for iteration in range(args.rounds + 1):
            costs.clear()
            batches.clear()
            counts = []
            total = 0
            for video in args.videos:
                frame_dir = Path(mapper.frame_dir) / video.stem
                for frame in frame_dir.glob('*'):
                    frame.unlink()
                start = perf_counter()
                sample = mapper.process_single({'videos': [str(video)], Fields.meta: {}})
                total += perf_counter() - start
                counts.append(validate(sample[Fields.meta][mapper.tag_field_name]))
            if not iteration:
                reference = counts
                print('counts', counts, 'batches', batches)
            if counts != reference or not batches or costs['vit'] <= 0:
                raise ValueError(counts)
            costs['other'] = total - sum(costs.values())
            if iteration:
                runs.append({key: value / total * 100 for key, value in costs.items()})
        return dict(counts=counts, batches=batches, shares={key: statistics.mean(run[key] for run in runs)
                                                          for key in costs}, render=args.render)


class Blocks(torch.nn.Module):
    def __init__(self, blocks, modes):
        super().__init__()
        self.layers = torch.nn.Sequential(*blocks).eval()
        self.compiled = {}
        self.kernels = {}
        precisions = {'ov_fp32': 'f32', 'ov_fp16': 'f16', 'ov_bf16': 'bf16'}
        if not set(modes).intersection(precisions):
            return
        import openvino as ov

        core = ov.Core()
        example = torch.zeros(2, 210, 1280)
        with torch.no_grad():
            traced = torch.jit.trace(self.layers, example, check_trace=False)
            graph = ov.convert_model(traced, example_input=example)
        graph.reshape({0: [-1, 210, 1280]})
        for name, precision in precisions.items():
            if name not in modes:
                continue
            compiled = core.compile_model(graph, 'CPU', {
                'INFERENCE_PRECISION_HINT': precision, 'NUM_STREAMS': 1,
                'INFERENCE_NUM_THREADS': torch.get_num_threads(), 'ENABLE_CPU_PINNING': False,
            })
            if compiled.get_property('INFERENCE_PRECISION_HINT') != getattr(ov.Type, precision):
                raise RuntimeError(name)
            self.compiled[name] = compiled
            self.kernels[name] = Counter(str(node.get_rt_info()['primitiveType'].value)
                                         for node in compiled.get_runtime_model().get_ops()
                                         if 'primitiveType' in node.get_rt_info())

    def forward(self, tokens):
        start = perf_counter()
        if self.mode in self.compiled:
            output = torch.from_numpy(self.compiled[self.mode](tokens.contiguous().numpy())[0])
        elif self.mode == 'fp32':
            output = self.layers(tokens)
        else:
            dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}[self.mode]
            with torch.autocast('cpu', dtype=dtype):
                output = self.layers(tokens).float()
        self.elapsed += perf_counter() - start
        return output


def deviations(reference, outputs):
    result = {}
    for key in ('keypoints', 'vertices', 'joints', 'camera_translation', 'if_right_hand'):
        def flatten(samples):
            return np.stack([np.asarray(hand) for tags in samples for hands in tags[key] for hand in hands])
        delta = flatten(outputs) - flatten(reference)
        if key == 'if_right_hand':
            if np.any(delta):
                raise ValueError('Hand order changed')
            continue
        distance = np.linalg.norm(delta, axis=-1)
        result[key] = [float(distance.mean()), float(np.percentile(distance, 95)), float(distance.max())]
    return result


def fast_gaussian(image, *, sigma, channel_axis, preserve_range):
    import cv2

    if channel_axis != 2 or not preserve_range or image.dtype != np.uint8:
        raise ValueError('Expected a uint8 WiLoR image with channels last')
    width = 2 * int(4 * sigma + 0.5) + 1
    return cv2.GaussianBlur(image.astype(np.float64), (width, width), float(sigma), borderType=cv2.BORDER_REPLICATE)


def input_video(mapper, video, model, detector, config, mode, costs):
    import wilor.datasets.vitdet_dataset as crops

    extractor = mapper.fused_ops[0]
    original = extractor.extract_frames

    def threaded(reader):
        stream = reader.container.streams.video[0]
        stream.thread_type = 'AUTO'
        stream.thread_count = torch.get_num_threads()
        return original(reader)

    with ExitStack() as stack:
        if mode in ('decode', 'combined'):
            stack.enter_context(patch.object(extractor, 'extract_frames', threaded))
        if mode in ('filter', 'combined'):
            stack.enter_context(patch.object(crops, 'gaussian', fast_gaussian))
        return batched_video(mapper, video, model, detector, config, 'both', costs)


def batched_video(mapper, video, model, detector, config, mode, costs):
    import cv2
    from data_juicer.core.data import NestedDataset
    from data_juicer.utils.mm_utils import SpecialTokens

    dataset = NestedDataset.from_list([{'text': SpecialTokens.video, 'videos': [str(video)]}])
    mapper.fused_ops[0].run(dataset)
    paths = sorted((Path(mapper.frame_dir) / video.stem).iterdir())
    keys = ('vertices', 'camera_translation', 'if_right_hand', 'joints', 'keypoints')
    tags = {key: [[] for path in paths] for key in keys}
    for offset in range(0, len(paths), mapper.batch_size):
        images = [cv2.imread(str(path)) for path in paths[offset:offset + mapper.batch_size]]
        start = perf_counter()
        if mode in ('yolo', 'both'):
            detections = detector(images, conf=0.3, verbose=False)
        else:
            detections = [detector(image, conf=0.3, verbose=False)[0] for image in images]
        costs['yolo'] += perf_counter() - start
        pending = []
        for index, (image, hands) in enumerate(zip(images, detections)):
            if not len(hands):
                continue
            boxes = np.stack([hand.boxes.xyxy[0].tolist() for hand in hands])
            sides = np.array([hand.boxes.cls.item() for hand in hands])
            crops = mapper.ViTDetDataset(config, image, boxes, sides, rescale_factor=2.0)
            for batch in torch.utils.data.DataLoader(crops, batch_size=mapper.batch_size):
                pending.append((offset + index, batch))
        while pending:
            group = [pending.pop(0)]
            size = len(group[0][1]['img'])
            while (mode in ('hands', 'both') and pending and
                   size + len(pending[0][1]['img']) <= mapper.batch_size):
                size += len(pending[0][1]['img'])
                group.append(pending.pop(0))
            images_in_batch = torch.cat([batch['img'] for _, batch in group])
            with torch.no_grad():
                features = model.backbone(images_in_batch[:, :, :, 32:-32])
            begin = 0
            for frame, batch in group:
                end = begin + len(batch['img'])
                selected = tuple({key: tensor[begin:end] for key, tensor in item.items()}
                                 if isinstance(item, dict) else item[begin:end] for item in features)
                with torch.no_grad(), patch.object(model.backbone, 'forward', lambda image: selected):
                    output = model(batch)
                begin = end
                camera = output['pred_cam']
                camera[:, 1] *= 2 * batch['right'] - 1
                resolution = batch['img_size'].float()
                focal = config.EXTRA.FOCAL_LENGTH / config.MODEL.IMAGE_SIZE * resolution.max()
                translations = mapper.cam_crop_to_full(camera, batch['box_center'].float(),
                                                       batch['box_size'].float(), resolution, focal).numpy()
                for hand, translation in enumerate(translations):
                    vertices = output['pred_vertices'][hand].numpy()
                    joints = output['pred_keypoints_3d'][hand].numpy()
                    side = batch['right'][hand].numpy()
                    vertices[:, 0] *= 2 * side - 1
                    joints[:, 0] *= 2 * side - 1
                    points = mapper.project_full_img(vertices, translation, focal, resolution[hand])
                    for key, value in zip(keys, (vertices, translation, side, joints, points)):
                        tags[key][frame].append(value)
    return tags


class DetectorForward:
    def __init__(self, backend):
        import openvino as ov
        from copy import deepcopy

        self.core = ov.Core()
        self.network = deepcopy(backend.model).eval()
        head = self.network.model[-1]
        head.export = True
        head.format = 'openvino'
        self.graphs = {}
        self.compiled = {}

    def __call__(self, image, **kwargs):
        import openvino as ov

        shape = tuple(image.shape)
        key = (shape, self.precision)
        if key not in self.compiled:
            if shape not in self.graphs:
                self.network(image)
                traced = torch.jit.trace(self.network, image, check_trace=False)
                self.graphs[shape] = ov.convert_model(traced, example_input=image, input=list(shape))
            compiled = self.core.compile_model(self.graphs[shape], 'CPU', {
                'INFERENCE_PRECISION_HINT': self.precision, 'NUM_STREAMS': 1,
                'INFERENCE_NUM_THREADS': torch.get_num_threads(), 'ENABLE_CPU_PINNING': False,
            })
            if compiled.get_property('INFERENCE_PRECISION_HINT') != getattr(ov.Type, self.precision):
                raise RuntimeError(self.precision)
            self.compiled[key] = compiled
        return torch.from_numpy(self.compiled[key](image.numpy())[0])


def compare(args, mapper, model, detector, config, renderer):
    from data_juicer.utils.constant import Fields

    modes = ['fp32', 'bf16', 'fp16', 'ov_fp32', 'ov_bf16', 'ov_fp16']
    if args.batch:
        modes = ['fp32', 'ov_fp16', 'serial', 'yolo', 'hands', 'both']
    if args.inputs:
        modes = ['fp32', 'ov_fp16', 'both', 'decode', 'filter', 'combined']
    precisions = {'det_fp32': 'f32', 'det_bf16': 'bf16', 'det_fp16': 'f16'}
    box_errors = {}
    if args.detector:
        modes = ['fp32', 'ov_fp16', 'combined', *precisions]
    backbone = model.backbone
    if backbone.skip_blocks or len(backbone.blocks) != 32:
        raise ValueError('Expected the default WiLoR ViT')
    blocks = Blocks(backbone.blocks, modes)
    backbone.blocks = torch.nn.ModuleList([blocks])
    original = backbone.forward

    def timed(image):
        sizes.append(len(image))
        start = perf_counter()
        output = original(image)
        costs['vit'] += perf_counter() - start
        return output

    runs = {name: [] for name in modes}
    errors = {}
    batches = {}
    batch_errors = {}
    with patch.object(backbone, 'forward', timed), patch(
        'data_juicer.ops.mapper.video_hand_reconstruction_mapper.get_model',
        return_value=(model, detector, config, renderer),
    ):
        for iteration in range(args.rounds + 1):
            offset = iteration % len(modes)
            for name in modes[offset:] + modes[:offset]:
                cross = (args.batch or args.inputs or args.detector) and name not in ('fp32', 'ov_fp16')
                blocks.mode = 'ov_fp16' if cross else name
                sizes = []
                blocks.elapsed = 0
                costs = Counter()
                outputs = []
                boxes = []
                if args.detector and not iteration and name == 'det_fp32':
                    backend = detector.predictor.model
                    forward = DetectorForward(backend)
                for video in args.videos:
                    for frame in (Path(mapper.frame_dir) / video.stem).glob('*'):
                        frame.unlink()
                    start = perf_counter()
                    if cross and args.detector:
                        with ExitStack() as stack:
                            if name in precisions:
                                forward.precision = precisions[name]
                                stack.enter_context(patch.object(backend, 'forward', forward))
                            tags = input_video(mapper, video, model, detector, config, 'combined', costs)
                    elif cross and args.inputs:
                        tags = input_video(mapper, video, model, detector, config, name, costs)
                    elif cross:
                        tags = batched_video(mapper, video, model, detector, config, name, costs)
                    else:
                        sample = mapper.process_single({'videos': [str(video)], Fields.meta: {}})
                        tags = sample[Fields.meta][mapper.tag_field_name]
                    costs['mapper'] += perf_counter() - start
                    if args.detector and cross and not iteration:
                        boxes.extend(result.boxes.xyxy.numpy() for result in detector.predictor.results)
                    outputs.append(tags)
                costs['blocks'] = blocks.elapsed
                counts = [validate(tags) for tags in outputs]
                if not iteration and name == 'fp32':
                    expected = counts
                    reference = outputs
                if counts != expected or not blocks.elapsed:
                    raise ValueError(counts)
                if not iteration:
                    batches[name] = sizes
                    errors[name] = deviations(reference, outputs)
                    if args.detector and cross:
                        if len(boxes) != sum(map(len, counts)):
                            raise ValueError('Detector comparison requires one frame batch per video')
                        if name == 'combined':
                            reference_boxes = np.concatenate(boxes)
                            serial = outputs
                        delta = np.abs(np.concatenate(boxes) - reference_boxes)
                        box_errors[name] = [float(delta.mean()), float(np.percentile(delta, 95)), float(delta.max())]
                    elif name == ('both' if args.inputs else 'ov_fp16'):
                        serial = outputs
                    if cross:
                        batch_errors[name] = deviations(serial, outputs)
                else:
                    if sizes != batches[name]:
                        raise ValueError(sizes)
                    runs[name].append(costs)
                print('finished', iteration, name, flush=True)
    medians = {name: {key: statistics.median(record[key] for record in records) for key in records[0]}
               for name, records in runs.items()}
    detector_reference = 'combined' if args.detector else 'both' if args.inputs else 'serial'
    ratios = {name: {key: medians[detector_reference if key == 'yolo' else 'fp32'][key] / value
                     for key, value in values.items()}
              for name, values in medians.items()}
    return dict(counts=expected, kernels=blocks.kernels, ratios=ratios, errors=errors, batches=batches,
                batch_errors=batch_errors, box_errors=box_errors,
                rounds_relative={name: [medians['fp32']['mapper'] / record['mapper'] for record in records]
                                 for name, records in runs.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('assets', 'weights', 'mano', 'report'):
        parser.add_argument('--' + option, type=Path, required=True)
    parser.add_argument('--videos', type=Path, nargs='+', required=True)
    parser.add_argument('--frames', type=int, default=3)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--batch', action='store_true')
    parser.add_argument('--inputs', action='store_true')
    parser.add_argument('--detector', action='store_true')
    args = parser.parse_args()
    if args.detector and (args.render or args.compare or args.batch or args.inputs or not 1 <= args.frames <= 16):
        parser.error('--detector runs separately with 1 to 16 frames')
    if args.inputs and (args.render or args.compare or args.batch):
        parser.error('--inputs runs separately from other modes')
    if args.batch and (args.render or args.compare):
        parser.error('--batch runs without rendering and separately from --compare')
    if args.report.exists() or args.rounds < 1 or not args.mano.is_file():
        parser.error('Use a new report path, positive rounds and an existing MANO model')
    os.environ['DATA_JUICER_ASSETS_CACHE'] = str(args.assets.resolve())
    with tempfile.TemporaryDirectory() as directory:
        run = compare if args.compare or args.batch or args.inputs or args.detector else profile
        result = run(args, *load(args, Path(directory)))
    result.update(rounds=args.rounds, cpus=sorted(os.sched_getaffinity(0)), videos=list(map(str, args.videos)))
    print(result.get('ratios', result))
    with args.report.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()