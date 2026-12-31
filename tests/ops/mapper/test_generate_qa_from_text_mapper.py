import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from loguru import logger

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.generate_qa_from_text_mapper import \
    GenerateQAFromTextMapper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

# @unittest.skip('unknown vllm connection error')
class GenerateQAFromTextMapperTest(DataJuicerTestCaseBase):
    text_key = 'text'

    def _run_op(self,
                enable_vllm=False,
                model_params=None,
                sampling_params=None,
                num_proc=1,
                max_num=None):

        op = GenerateQAFromTextMapper(enable_vllm=enable_vllm,
                                      model_params=model_params,
                                      sampling_params=sampling_params,
                                      max_num=max_num)

        samples = [{
            self.text_key:
            '蒙古国的首都是乌兰巴托（Ulaanbaatar）\n冰岛的首都是雷克雅未克（Reykjavik）\n'
        }, {
            self.text_key:
            '四大名著是指《水浒传》《三国演义》《西游记》《红楼梦》四部长篇小说，作者分别是施耐庵、罗贯中、吴承恩、曹雪芹。'
        }]

        dataset = Dataset.from_list(samples)
        results = dataset.map(op.process, num_proc=num_proc, with_rank=True)

        if max_num is not None:
            self.assertLessEqual(len(results), len(samples)*max_num)

        for row in results:
            logger.info(row)
            self.assertIn(op.query_key, row)
            self.assertIn(op.response_key, row)

    def test(self):
        sampling_params = {'max_new_tokens': 200}
        self._run_op(sampling_params=sampling_params)

    def test_max_num(self):
        sampling_params = {'max_new_tokens': 200}
        self._run_op(sampling_params=sampling_params, max_num=1)

    # def test_multi_process(self):
    #     sampling_params = {'max_new_tokens': 200}
    #     self._run_op(sampling_params=sampling_params, num_proc=2)

    # def test_vllm(self):
    #     model_params = {'max_model_len': 1024, 'max_num_seqs': 16}
    #     sampling_params = {
    #         'temperature': 0.9,
    #         'top_p': 0.95,
    #         'max_tokens': 200
    #     }
    #     self._run_op(enable_vllm=True,
    #                  model_params=model_params,
    #                  sampling_params=sampling_params)


class VllmBatchTest(unittest.TestCase):
    def run_batch(self, replies, **options):
        module = 'data_juicer.ops.mapper.generate_qa_from_text_mapper'
        model = Mock()
        model.chat.side_effect = [
            [SimpleNamespace(outputs=[SimpleNamespace(text=text)]) for text in group]
            for group in replies
        ]
        with patch(module + '.vllm', Mock()), patch(module + '.get_model', return_value=(model, None)):
            op = GenerateQAFromTextMapper(hf_model='test-model', enable_vllm=True,
                                          sampling_params={'max_tokens': 200}, **options)
            rows = op.process_batched({'text': ['a', 'b', 'c'], 'id': [1, 2, 3]})
        return model.chat.call_args_list, rows, op

    def test_batch_tail_and_mapping(self):
        replies = [['Human: A Assistant: X Human: B Assistant: Y', 'none'], ['Human: C Assistant: Z']]
        calls, rows, op = self.run_batch(replies, vllm_batch_size=2)
        self.assertEqual(calls[0].args[0], [[{'role': 'user', 'content': text}] for text in 'ab'])
        self.assertEqual(calls[1].args[0], [{'role': 'user', 'content': 'c'}])
        self.assertEqual(rows['id'], [1, 1, 3])
        self.assertEqual(rows[op.query_key], ['A', 'B', 'C'])
        self.assertEqual(rows[op.response_key], ['X', 'Y', 'Z'])
        self.assertEqual(self.run_batch(replies, vllm_batch_size=2, max_num=1)[1]['id'], [1, 3])

    def test_default_serial(self):
        calls, rows, op = self.run_batch([['Human: A Assistant: X']] * 3)
        self.assertEqual([call.args[0][0]['content'] for call in calls], list('abc'))
        self.assertEqual(rows['id'], [1, 2, 3])

    def test_invalid_batch(self):
        with self.assertRaisesRegex(ValueError, 'positive'):
            self.run_batch([], vllm_batch_size=0)
        with self.assertRaisesRegex(ValueError, 'response count'):
            self.run_batch([['none']], vllm_batch_size=2)


class ParseOutputTest(DataJuicerTestCaseBase):
    """Test parse_output method without requiring model initialization."""

    def _create_op(self):
        """Create a GenerateQAFromTextMapper with a dummy model name.
        Since prepare_model for huggingface type only stores a partial
        (no download), this is safe for unit testing."""
        return GenerateQAFromTextMapper(hf_model='test-model')

    def test_parse_output_normal(self):
        op = self._create_op()
        raw_output = ('Human: question1 Assistant: answer1 '
                      'Human: question2 Assistant: answer2')
        result = op.parse_output(raw_output)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0][0], 'question1')
        self.assertEqual(result[0][1], 'answer1')
        self.assertEqual(result[1][0], 'question2')
        self.assertEqual(result[1][1], 'answer2')

    def test_parse_output_single_pair(self):
        op = self._create_op()
        raw_output = 'Human: single question Assistant: single answer'
        result = op.parse_output(raw_output)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][0], 'single question')
        self.assertEqual(result[0][1], 'single answer')

    def test_parse_output_empty(self):
        op = self._create_op()
        raw_output = ''
        result = op.parse_output(raw_output)
        self.assertEqual(result, [])

    def test_parse_output_no_match(self):
        op = self._create_op()
        raw_output = 'This text has no QA pattern at all.'
        result = op.parse_output(raw_output)
        self.assertEqual(result, [])


if __name__ == '__main__':
    unittest.main()
