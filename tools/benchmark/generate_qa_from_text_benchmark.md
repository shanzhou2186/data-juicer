# Run Doc2QA with vLLM on Xeon CPUs

## Prepare the environment

Run from the Data-Juicer repository root in a Python 3.11 environment with
Data-Juicer installed. Follow the [vLLM CPU installation instructions](https://docs.vllm.ai/en/stable/getting_started/installation/cpu/)
for your platform. Use a CPU build, for example vLLM 0.17.1+cpu with PyTorch
2.10.0+cpu. Install `numactl` and select a CPU with BF16 support.

```bash
python -c 'import torch, vllm; from vllm.platforms import current_platform; print(torch.__version__, vllm.__version__); assert current_platform.is_cpu()'
lscpu -e=CPU,CORE,NODE
```

Select one logical CPU per physical core on a single NUMA node. The example
uses CPUs 0-31 on node 0. Adjust the mask, thread count and node together.
Set the KV cache budget in GiB per worker, leaving room for the model and runtime.

```bash
export CPU_LIST=0-31 NUMA_NODE=0 OMP_NUM_THREADS=32
export VLLM_CPU_OMP_THREADS_BIND="$CPU_LIST" VLLM_CPU_KVCACHE_SPACE=8
export CUDA_VISIBLE_DEVICES=''
```

## Run the original mapper or the patched mapper in serial mode

Create `input.jsonl` with one JSON object per line, each containing a `text`
string. Save the following as `doc2qa.yaml`. For offline use, replace `hf_model`
with the local directory containing the model weights, config and tokenizer.
Set `max_model_len` to cover the chat template, document and generated tokens.

```yaml
project_name: doc2qa
dataset_path: ./input.jsonl
export_path: ./outputs/doc2qa-serial.jsonl
np: 1
process:
- generate_qa_from_text_mapper:
    accelerator: cpu
    hf_model: alibaba-pai/pai-qwen1_5-7b-doc2qa
    enable_vllm: true
    batch_size: 32
    model_params: {dtype: bfloat16, tensor_parallel_size: 1, max_model_len: 1024, max_num_seqs: 32, enable_prefix_caching: false}
    sampling_params: {temperature: 0, top_p: 1, max_tokens: 200}
```

```bash
numactl -C "$CPU_LIST" -m "$NUMA_NODE" python -m tools.process_data --config doc2qa.yaml
```

## Run batched inference with patch 12

Copy `doc2qa.yaml` to `doc2qa-batched.yaml`. Change `export_path` to
`./outputs/doc2qa-batched.jsonl`. Insert the following setting directly below
`batch_size`, at the same indentation level:

```yaml
vllm_batch_size: 8
```

`batch_size` controls how many documents the mapper receives. `vllm_batch_size`
limits conversations per `chat` call. Set it to 8 or 16, keeping `batch_size`
and the engine's `max_num_seqs` at least as large. Set it to 1 or omit it to
return to serial calls. Do not pass this option to the original mapper.

```bash
numactl -C "$CPU_LIST" -m "$NUMA_NODE" python -m tools.process_data --config doc2qa-batched.yaml
```

## Run the bundled benchmark with patch 12

Use a local model directory and a new output filename. Unlike the pipeline,
the benchmark reads plain UTF-8 text, one nonempty document per line.

```bash
export MODEL=/path/to/pai-qwen1_5-7b-doc2qa
numactl -C "$CPU_LIST" -m "$NUMA_NODE" python -m tools.benchmark.generate_qa_from_text_benchmark \
  --model "$MODEL" --input tools/benchmark/generate_qa_from_text_samples.txt \
  --output doc2qa-runs.jsonl --batches 1 8 16 --rounds 3
```