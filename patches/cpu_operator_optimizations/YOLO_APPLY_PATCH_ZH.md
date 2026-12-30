# YOLO11n CPU 补丁应用与测试指南

适用于 Data-Juicer 的 `image_detection_yolo_mapper`。只需 [10-image-detection-yolo.patch](10-image-detection-yolo.patch)，不依赖前九个补丁。性能和选型见 [中文优化报告](YOLO_CPU_REPORT_ZH.md)。两份中文文档独立于补丁。

以下命令使用 Linux Bash。建议在新目录操作。**已经应用补丁的工作树不要重复应用**：在仓库根目录设置 `PATCH` 的绝对路径，执行 `git apply --reverse --check "$PATCH"`，成功则从第 2 节开始。

## 1. 下载源码并应用补丁

从存放补丁的目录开始，保持同一个终端。校验值对应本次交付版本，校验失败请先核对文件版本。

```bash
export PATCH="$(realpath 10-image-detection-yolo.patch)"
printf '%s  %s\n' 7bdbc2ffdf9dadfeedb5eb03b36dca23cf5652331e3b65b552bfde12a7302717 "$PATCH" | sha256sum -c -
git clone https://github.com/datajuicer/data-juicer.git data-juicer-yolo
cd data-juicer-yolo
git switch --detach 09178e1e0ac76cfbfe11232d66244e1ccc5add6f
git apply --check "$PATCH"
git apply "$PATCH"
git apply --reverse --check "$PATCH"
git status --short
```

每步成功后再继续。`--check` 只检查，不写文件。若提示补丁不适用，先用 `git rev-parse HEAD` 核对提交，再检查是否已应用，不要强行覆盖。

### 补丁改动清单

在干净的基线上应用补丁后，`git status --short` 应列出以下 **4 个文件：修改 2 个，新增 2 个**。新增文件尚未暂存，单看 `git diff` 不会列出它们。

| 状态 | 文件（相对仓库根目录） | 改动内容 |
| --- | --- | --- |
| `M` 修改 | `data_juicer/ops/mapper/image_detection_yolo_mapper.py` | 增加 PyTorch 和 OpenVINO 后端选择、FP32/BF16/FP16 精度选择、Channels Last 和样本内同尺寸图片批量推理。 |
| `M` 修改 | `tests/ops/mapper/test_image_detection_yolo_mapper.py` | 增加参数校验、批量顺序、输入布局和 OpenVINO 动态批量测试。 |
| `??` 新增 | `tools/benchmark/image_detection_yolo_benchmark.py` | 以原始 CPU FP32 为基线，比较吞吐量、加速比、检测框匹配数量和平均 IoU。 |
| `??` 新增 | `tools/benchmark/image_detection_yolo_benchmark.md` | 提供英文配置说明、复现命令、性能数据和 AMX 对照方法。 |

只有 Mapper 改动影响生产推理。补丁不修改框架基类、公共模型加载模块、第三方库或磁盘上的模型权重。

## 2. 准备环境和权重

在源码根目录运行。已有兼容的 Data-Juicer CPU 环境可以跳过建环境步骤。以下为建议安装顺序，实测为 Python 3.11、CPU PyTorch 2.8.0 和 torchvision 0.23.0。系统需提供 `numactl`，OpenCV 可能需要系统的 `libGL`、`libglib`。

```bash
python3.11 -m venv .venv-yolo
source .venv-yolo/bin/activate
python -m pip install -U pip
python -m pip install torch==2.8.0+cpu torchvision==0.23.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . ultralytics==8.3.161 pytest
```

仅使用 PyTorch 不需要 OpenVINO。运行双后端测试或选择 OpenVINO 时再安装：

```bash
python -m pip install openvino==2026.4.1
```

```bash
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=8
python -c 'import torch, torchvision, ultralytics; print(torch.__version__, torchvision.__version__, ultralytics.__version__, torch.cuda.is_available())'
python -m tools.benchmark.image_detection_yolo_benchmark --help
```

最后一个布尔值应为 `False`。首次使用默认 `yolo11n.pt` 时需要联网下载，或提前将[官方权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt)放入 Data-Juicer 模型缓存（默认 `~/.cache/data_juicer/models/`）。Benchmark 也可用 `--model /绝对路径/yolo11n.pt`，Mapper 对应 `model_path`。实测权重 SHA-256 为 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`。

## 3. 用仓库自带图片验证

无需准备额外数据。先运行 PyTorch，再运行单测：

```bash
python -m tools.benchmark.image_detection_yolo_benchmark \
  tests/ops/data/img1.png tests/ops/data/img2.jpg tests/ops/data/img3.jpg \
  --backend pytorch --precision fp16 --conf 0.5 --batch 1 --rounds 1
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/ops/mapper/test_image_detection_yolo_mapper.py
```

实测 `original_fp32.boxes` 为 `[1, 4, 3]`，FP16 的 `matched=8`、`missing=0`、`extra=0`。装好 OpenVINO 后可把 `--backend pytorch` 改成 `--backend both`。两个后端齐备时预期 7 项测试通过；没有 OpenVINO 时对应测试跳过。此处 `conf=0.5` 仅用于三图检查，与性能测试的默认 `0.05` 不同。

## 4. 固定 8 核测试性能

先用 `lscpu -e=CPU,CORE,NODE` 确认 CPU 0–7 是 NUMA 0 上的 8 个不同物理核；其他拓扑请更换绑定。将 `IMAGES` 改成自己的图片目录。建议准备 100 张同尺寸、不同路径的 JPG，至少 8 张才能形成完整批量。原始测试图片不随补丁分发。

```bash
IMAGES=/path/to/images
REPORT_DIR=$(mktemp -d ./yolo-results.XXXXXXXX)
numactl -C 0-7 --membind=0 python -m tools.benchmark.image_detection_yolo_benchmark \
  "$IMAGES"/*.jpg --threads 8 --backend both --precision fp16 \
  --batch 8 --rounds 5 --report "$REPORT_DIR/fp16.json"
```

- `--backend pytorch` 或 `--backend openvino` 只测试一种优化后端；`both` 对比两者。所有模式先测原始 CPU FP32。
- `--precision fp32`、`bf16`、`fp16` 三选一。去掉 `--precision fp16` 即测全部精度；只测原始基线时在命令末尾加空的 `--precisions`。
- `--batch 8` 分别测批量 1 和 8；`--batch 1` 只测单图。`--layouts contiguous channels_last` 可额外对比 PyTorch 内存布局。
- `--report` 不覆盖已有文件，重新运行请更换文件名或创建新目录。OpenVINO 编译时固定线程数；若提示线程不匹配，请核对 CPU 绑定、Ultralytics 版本和线程参数。

查看 JSON 中的 `original_fp32`、`fp16_batch8_channels_last`、`fp16_batch8_openvino`。`first_pass_seconds` 是首次处理整组图片的耗时，包含延迟初始化；`median_seconds` 和 `images_per_second` 是预热后五轮中位耗时和吞吐，`speedup` 相对本次原始基线。`mean_iou` 只统计匹配框，应同时检查 `missing` 和 `extra`。脚本报告差异，不会因漏框自动判失败。

## 5. 在实际任务中启用

把下面的算子配置放进已有 Data-Juicer YAML 的 `process` 列表：

```yaml
process:
  - image_detection_yolo_mapper:
      accelerator: cpu
      cpu_backend: pytorch
      cpu_precision: fp16
      cpu_batch_size: 8
```

只需把 `pytorch` 换成 `openvino`。不必显式设置 `cpu_channels_last`：优化 PyTorch 自动开启，OpenVINO 自行管理。只选后端默认 FP32，只选精度默认 PyTorch。仅保留 `accelerator: cpu` 运行原始 CPU 基线。只在**同一样本内**对同尺寸图片进行批量处理，每个样本只有一张图时应参考单图结果。

## 6. 撤销补丁

仅在要撤销的副本根目录执行。先检查并另存自己的修改，新开终端需重新设置 `PATCH` 的绝对路径。反向检查失败时不要继续。

```bash
git apply --reverse --check "$PATCH"
git apply --reverse "$PATCH"
git status --short
```

撤销会移除补丁新增的脚本和英文说明，不会清除环境、权重和测试报告。