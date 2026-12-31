# 12. Doc2QA vLLM 真批量应用指南

## 1. 应用与改动清单

实验分支已应用，直接从第 2 节开始。独立补丁基线为 `09178e1e0ac76cfbfe11232d66244e1ccc5add6f`。在干净基线仓库根目录运行，BUNDLE 指向下载的补丁目录：

```bash
BUNDLE=patches/cpu_operator_optimizations
git apply --check "$BUNDLE/12-generate-qa-from-text.patch"
git apply "$BUNDLE/12-generate-qa-from-text.patch"
```

| 仓库相对路径 | 类型 | 用途及生产影响 |
|---|---|---|
| data_juicer/ops/mapper/generate_qa_from_text_mapper.py | 修改 | 仅该算子新增 vllm_batch_size，启用 vLLM 且大于 1 时合并对话；默认逐条，Transformers 仍逐条。没有改公共加载器。 |
| tests/ops/mapper/test_generate_qa_from_text_mapper.py | 修改 | 模拟引擎验证默认值、尾批、空解析、字段映射、max_num 和错误处理；不影响生产。 |
| tools/benchmark/generate_qa_from_text_benchmark.py | 新增 | 调用 Mapper、检查提示词顺序与输出映射、记录耗时与生成 token；仅测试。 |
| tools/benchmark/generate_qa_from_text_samples.txt | 新增 | 32 篇短文本，每行一篇；仅测试。 |
| tools/benchmark/generate_qa_from_text_benchmark.md | 新增 | [英文运行指南](../../tools/benchmark/generate_qa_from_text_benchmark.md)，含原版逐条、补丁后批量及基准运行命令；不影响生产。 |

本中文指南、中文报告、索引和校验文件独立交付，不在补丁内。

## 2. CPU 环境与配置

使用独立 Python 3.11 环境，安装 Data-Juicer 和 [vLLM CPU](https://docs.vllm.ai/en/stable/getting_started/installation/cpu/) 依赖。实测 vLLM 0.17.1+cpu、Torch 2.10.0+cpu。选择与系统兼容的 CPU 发行包，官方该版本 x86_64 wheel 标注 manylinux_2_35，旧系统建议用兼容容器或源码构建。不要安装默认 CUDA 包。准备 `alibaba-pai/pai-qwen1_5-7b-doc2qa` 权重和 tokenizer，保持 BF16。

```bash
export OMP_NUM_THREADS=32 VLLM_CPU_OMP_THREADS_BIND=0-31 VLLM_CPU_KVCACHE_SPACE=8
export CUDA_VISIBLE_DEVICES='' VLLM_NO_USAGE_STATS=1
```

按 `lscpu -e=CPU,CORE,NODE` 选择同一 NUMA 的物理核，每核一个线程。这里 0-31 属于节点 0，KV 缓存为 8 GiB。把下面的 process 段合入已有配置：

```yaml
process:
- generate_qa_from_text_mapper:
    accelerator: cpu
    hf_model: alibaba-pai/pai-qwen1_5-7b-doc2qa
    enable_vllm: true
    batch_size: 32
    vllm_batch_size: 8
    model_params: {dtype: bfloat16, tensor_parallel_size: 1, max_model_len: 1024, max_num_seqs: 32, enable_prefix_caching: false}
    sampling_params: {temperature: 0, top_p: 1, max_tokens: 200}
```

`batch_size` 是框架每次交给 Mapper 的文档数，`vllm_batch_size` 是一次 chat 提交的最大文档数，`max_num_seqs` 是引擎调度上限。仅提高后者不会自动合批。建议从 8 开始，验证数据质量后试 16；设为 1 恢复逐条。1024 必须覆盖模板、输入和输出，长文请调整上下文及 KV 预算。200 是测试上限，可能截断答案。正式任务可按共享前缀情况评估缓存。

## 3. 验证与复现

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/ops/mapper/test_generate_qa_from_text_mapper.py -k 'VllmBatchTest or ParseOutputTest'
numactl -C 0-31 -m 0 python -m tools.benchmark.generate_qa_from_text_benchmark --model /path/to/doc2qa --input tools/benchmark/generate_qa_from_text_samples.txt --output doc2qa.jsonl --batches 1 8 16 --rounds 3
```

输出文件必须不存在，包含原始生成文本。每行记录一次计时，按 batch 取 seconds 中位数。见 [性能报告](DOC2QA_CPU_REPORT_ZH.md)。

## 4. 撤销

```bash
git apply -R --check "$BUNDLE/12-generate-qa-from-text.patch"
git apply -R "$BUNDLE/12-generate-qa-from-text.patch"
```