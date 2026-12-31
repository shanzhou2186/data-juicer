# RAM++ CPU 补丁应用与测试指南

本指南和[中文性能报告](RAM_CPU_REPORT_ZH.md)不在补丁内。权重、环境、图片及原始结果不随补丁分发。

## 1. 应用与改动清单

从补丁目录开始，使用 Bash。已有优化代码的工作树不要重复应用。

```bash
export PATCH=$(realpath 11-image-tagging.patch)
printf '%s  %s\n' 73360ec6f80afed16ba0c79d50ed49d7191299ea43d8bbba5037a7cca249c9c5 "$PATCH" | sha256sum -c -
git clone https://github.com/datajuicer/data-juicer.git data-juicer-ram
cd data-juicer-ram
git switch --detach 09178e1e0ac76cfbfe11232d66244e1ccc5add6f
git apply --check "$PATCH"
git apply "$PATCH"
git apply --reverse --check "$PATCH"
git status --short
```

| 状态 | 文件（相对仓库根目录） | 用途 |
| --- | --- | --- |
| `M` 修改 | `data_juicer/ops/mapper/image_tagging_mapper.py` | 增加可选后端、精度、批量和向量化标签加权。 |
| `M` 修改 | `tests/ops/mapper/test_image_tagging_mapper.py` | 验证参数、重复路径、顺序、尾批和自定义字段。 |
| `??` 新增 | `tools/benchmark/image_tagging_benchmark.py` | 原始 FP32 参考、吞吐和标签一致性测试。 |
| `??` 新增 | `tools/benchmark/image_tagging_benchmark.md` | 英文配置、运行与指标说明。 |

只有 Mapper 影响生产推理。不指定 CPU 优化选项时沿用原版路径，不修改模型权重、第三方库或公共加载模块。

## 2. 环境和模型

以下为 Linux Python 3.11 参考安装步骤。实测复用了现有 Data-Juicer 环境，未在空环境验证完整安装。需预留充足缓存空间，模型约 3 GB。仅 PyTorch 可跳过 OpenVINO。

```bash
python3.11 -m venv .venv-ram
source .venv-ram/bin/activate
python -m pip install torch==2.8.0+cpu torchvision==0.23.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . pytest
python -m pip install transformers==4.37.2 tokenizers==0.15.2 huggingface-hub==0.36.0 datasets==3.6.0 timm==0.4.12 fairscale==0.4.4 scipy ftfy regex 'git+https://github.com/openai/CLIP.git'
python -m pip install --no-deps 'git+https://github.com/cmgzn/recognize-anything.git@889201b76458513d04afde5d4cfa376aa9e33ebf'
python -m pip install openvino==2026.4.1
export DATA_JUICER_CACHE_HOME="$PWD/outputs/ram_cpu" HF_HOME="$PWD/outputs/ram_cpu/hf"
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=32
mkdir -p "$DATA_JUICER_CACHE_HOME/models"
MODEL="$DATA_JUICER_CACHE_HOME/models/ram_plus_swin_large_14m.pth"
[[ -f "$MODEL" ]] || curl -fL -o "$MODEL" https://dail-wlcb.oss-cn-wulanchabu.aliyuncs.com/data_juicer/models/ram_plus_swin_large_14m.pth
printf '%s  %s\n' 497c178836ba66698ca226c7895317e6e800034be986452dbd2593298d50e87d "$MODEL" | sha256sum -c -
```

校验失败不要继续。首次初始化还需要联网获取 `bert-base-uncased` 分词器。按机器实际拓扑调整 CPU 和 NUMA 绑定。

## 3. 验证和性能测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 numactl -C 0-31 --membind=0 python -m pytest -q tests/ops/mapper/test_image_tagging_mapper.py
numactl -C 0-31 --membind=0 python -m tools.benchmark.image_tagging_benchmark \
  tests/ops/data/img{1.png,2.jpg,3.jpg} --backend both --precision fp32 --batch 2 --rounds 1
IMAGES=/path/to/images
numactl -C 0-31 --membind=0 python -m tools.benchmark.image_tagging_benchmark \
  "$IMAGES"/*.jpg --threads 32 --backend both --precision all --batch 8 --rounds 5 --report ram.json
```

双后端实测 7 项测试通过。三图原始标签数为 24、15、12。请用新报告名，脚本不会覆盖文件。`--baseline-only` 仅运行原始基线。`--backend` 可选 `pytorch`、`openvino`、`both`；`--precision` 可选 `fp32`、`bf16`、`fp16`、`all`。查看 `images_per_second`、`exact_images`、`mean_jaccard`、`missing` 和 `extra`。一致性不是人工标注准确率。

```yaml
process:
  - image_tagging_mapper:
      accelerator: cpu
      cpu_backend: openvino
      cpu_precision: fp16
      cpu_batch_size: 8
```

将 `openvino` 换为 `pytorch` 即可切换。只指定后端默认 FP32，只指定精度默认 PyTorch。仅保留 `accelerator: cpu` 为原版。只在样本内批量处理，单图样本用批量 1；OpenVINO 会补齐不足的尾批。

## 4. 撤销

先保存自己的修改。在应用补丁的源码根目录执行，反向检查失败时不要强制覆盖。

```bash
git apply --reverse --check "$PATCH" && git apply --reverse "$PATCH"
git status --short
```