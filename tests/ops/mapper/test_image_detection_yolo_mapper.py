import os
import unittest

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.image_detection_yolo_mapper import ImageDetectionYoloMapper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase
from data_juicer.utils.constant import Fields, MetaKeys


class ImageDetectionYoloMapperTest(DataJuicerTestCaseBase):
    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    img1_path = os.path.join(data_path, 'img1.png')
    img2_path = os.path.join(data_path, 'img2.jpg')
    img3_path = os.path.join(data_path, 'img3.jpg')

    def _run_op(self, op, source_list, num_proc=1):
        dataset = Dataset.from_list(source_list)
        if Fields.meta not in dataset.features:
            dataset = dataset.add_column(name=Fields.meta,
                                         column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.process, num_proc=num_proc, with_rank=True)
        res_list = dataset.to_list()
        
        bbox_nums = [[1], [4, 3]]
        for sample, sample_bbn in zip(res_list, bbox_nums):
            for bb, bbn in zip(sample[Fields.meta][MetaKeys.bbox_tag],
                               sample_bbn):
                self.assertEqual(len(bb), bbn)

    def test_segment_mapper(self):
        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path, self.img3_path]
        }]
        # fix params for reproducibility
        op = ImageDetectionYoloMapper(
            imgsz=640, conf=0.5, iou=0.5, model_path='yolo11n.pt')
        self._run_op(op, ds_list)

    def test_cpu(self):
        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path, self.img3_path]
        }]
        # fix params for reproducibility
        op = ImageDetectionYoloMapper(imgsz=640,
                                conf=0.5,
                                iou=0.5,
                                model_path='yolo11n.pt',
                                accelerator='cpu')
        self._run_op(op, ds_list)

    def test_cpu_batch(self):
        paths = [self.img1_path, self.img2_path, self.img1_path, self.img3_path]
        op = ImageDetectionYoloMapper(conf=0.5, cpu_precision='fp32', cpu_batch_size=2)
        meta = op.process_single({'images': paths, Fields.meta: {}})[Fields.meta]
        self.assertEqual(op.accelerator, 'cpu')
        for key in (MetaKeys.bbox_tag, MetaKeys.class_label_tag):
            self.assertEqual([len(items) for items in meta[key]], [1, 4, 1, 3])
            self.assertEqual(meta[key][0].tolist(), meta[key][2].tolist())

    def test_cpu_channels_last(self):
        import numpy as np
        import torch
        from ultralytics.models.yolo.detect import DetectionPredictor

        from data_juicer.utils.mm_utils import load_image
        from data_juicer.utils.model_utils import get_model

        op = ImageDetectionYoloMapper(conf=0.5, cpu_backend='pytorch')
        meta = op.process_single({'images': [self.img2_path], Fields.meta: {}})[Fields.meta]
        self.assertEqual(len(meta[MetaKeys.bbox_tag][0]), 4)
        predictor = get_model(op.model_key).predictor
        images = [np.asarray(load_image(self.img2_path))[:, :, ::-1]]
        inputs = predictor.preprocess(images)
        self.assertTrue(inputs.is_contiguous(memory_format=torch.channels_last))
        self.assertTrue(torch.equal(inputs, DetectionPredictor.preprocess(predictor, images)))

    def test_openvino_dynamic_batch(self):
        try:
            import openvino  # noqa: F401
        except ImportError:
            self.skipTest('OpenVINO is optional')

        paths = [self.img1_path, self.img2_path, self.img3_path, self.img1_path, self.img1_path]
        op = ImageDetectionYoloMapper(conf=0.5, cpu_backend='openvino', cpu_batch_size=2)
        for images in (paths, paths[:1]):
            meta = op.process_single({'images': images, Fields.meta: {}})[Fields.meta]
            for key in (MetaKeys.bbox_tag, MetaKeys.class_label_tag):
                self.assertEqual([len(items) for items in meta[key]], [1, 4, 3, 1, 1][:len(images)])

    def test_cpu_options(self):
        self.assertEqual(ImageDetectionYoloMapper().cpu_precision, 'original')
        for backend in ('pytorch', 'openvino'):
            for precision in ('fp32', 'bf16', 'fp16'):
                op = ImageDetectionYoloMapper(cpu_backend=backend, cpu_precision=precision)
                self.assertEqual((op.cpu_backend, op.cpu_precision), (backend, precision))
                self.assertEqual(op.cpu_channels_last, backend == 'pytorch')
                self.assertEqual(op.accelerator, 'cpu')
        for options in ({'cpu_precision': 'int8'}, {'cpu_batch_size': 0}, {'cpu_channels_last': True},
                        {'cpu_backend': 'openvino', 'cpu_precision': 'original'}, {'cpu_backend': 'unknown'},
                        {'cpu_backend': 'openvino', 'cpu_precision': 'fp16', 'cpu_channels_last': True},
                        {'cpu_precision': 'fp16', 'accelerator': 'cuda'}):
            with self.assertRaises(ValueError):
                ImageDetectionYoloMapper(**options)

    def test_multi_process(self):
        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path, self.img3_path]
        }]
        # fix params for reproducibility
        op = ImageDetectionYoloMapper(
            imgsz=640, conf=0.5, iou=0.5, model_path='yolo11n.pt')
        self._run_op(op, ds_list, num_proc=2)


if __name__ == '__main__':
    unittest.main()
