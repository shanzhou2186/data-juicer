import argparse
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch

from data_juicer.ops.mapper.generate_qa_from_text_mapper import GenerateQAFromTextMapper
from data_juicer.utils.model_utils import get_model


def benchmark(args):
    texts = args.input.read_text(encoding="utf-8").splitlines()
    if not texts or not all(text.strip() for text in texts) or args.rounds < 1:
        raise ValueError("Provide nonempty documents and at least one round")
    start = time.perf_counter()
    op = GenerateQAFromTextMapper(
        accelerator="cpu",
        hf_model=args.model,
        enable_vllm=True,
        batch_size=32,
        model_params=dict(dtype="bfloat16", tensor_parallel_size=1, max_model_len=1024,
                          max_num_seqs=32, enable_prefix_caching=False),
        sampling_params=dict(temperature=0, top_p=1, max_tokens=200),
    )
    model, tokenizer = get_model(op.model_key, None, False)
    op.process_batched({"text": texts[:1]})
    print("init+warm", time.perf_counter() - start, flush=True)
    expected = [tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
                for text in texts]
    chat = model.chat
    responses = []
    calls = []

    def capture(*values, **options):
        result = chat(*values, **options)
        calls.append(len(result))
        responses.extend(result)
        return result

    with args.output.open("x", encoding="utf-8") as stream, patch.object(model, "chat", capture):
        for size in args.batches:
            op.vllm_batch_size = size
            durations = []
            for trial in range(args.rounds):
                responses.clear()
                calls.clear()
                start = time.perf_counter()
                rows = []
                for offset in range(0, len(texts), op.batch_size):
                    batch = texts[offset : offset + op.batch_size]
                    samples = {"text": batch, "source_id": list(range(offset, offset + len(batch)))}
                    rows.append(op.process_batched(samples))
                elapsed = time.perf_counter() - start
                durations.append(elapsed)
                if [response.prompt_token_ids for response in responses] != expected:
                    raise ValueError("Input order or chat template mismatch")
                if calls != [min(size, len(texts) - offset) for offset in range(0, len(texts), size)]:
                    raise ValueError("Unexpected chat batch sizes")
                raw = [response.outputs[0].text for response in responses]
                parsed = [op.parse_output(output) for output in raw]
                actual = [(source, text, query, answer) for row in rows for source, text, query, answer in
                          zip(row["source_id"], row[op.text_key], row[op.query_key], row[op.response_key])]
                if actual != [(index, texts[index], query, answer) for index, pairs in enumerate(parsed)
                              for query, answer in pairs]:
                    raise ValueError("Incorrect QA mapping")
                tokens = sum(len(response.outputs[0].token_ids) for response in responses)
                record = dict(batch=size, trial=trial, seconds=elapsed, calls=calls, tokens=tokens,
                              pairs=len(actual), matched=sum(map(bool, parsed)), raw=raw)
                print(json.dumps(record, ensure_ascii=False), file=stream, flush=True)
                print("RESULT", size, trial, elapsed, tokens, len(actual), record["matched"], flush=True)
            print("MEDIAN", size, statistics.median(durations), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--batches", type=int, nargs="+", choices=[1, 8, 16], default=[1, 8, 16])
    benchmark(parser.parse_args())