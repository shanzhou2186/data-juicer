# CPU 算子优化 Patch 交付说明

> `experiment/cpu-operator-optimizations` 分支已应用全部 12 个补丁，请直接按 [AMX 使用说明](AMX_USAGE.md) 准备依赖和模型并运行测试。[YOLO11n](YOLO_APPLY_PATCH_ZH.md)、[RAM++](RAM_APPLY_PATCH_ZH.md) 和 [Doc2QA](DOC2QA_APPLY_PATCH_ZH.md) 请从各自测试指南第 2 节开始，无需重复应用补丁。下方应用步骤仅供从干净基线复现时使用。04 和 05 的本机默认路径已改为相对当前用户主目录。

基准 commit：`09178e1e0ac76cfbfe11232d66244e1ccc5add6f`。
生成日期：2026-11-06；更新日期：2026-12-30（新增 YOLO11n、RAM++ 和 Doc2QA）。
这些 patch 是普通 Git diff，请使用 `git apply`。

各 benchmark 的默认 AMX 行为、启用方式和库依赖，见 [AMX 使用说明](AMX_USAGE.md)。

## Patch 功能汇总

| Patch / 算子 | 主要功能 | 是否修改生产源码 | 优化生效方式 |
| --- | --- | --- | --- |
| `01-deepcalib.patch` / DeepCalib | 增加显式 CPU 支持和 OpenVINO FP32/FP16/BF16 后端；复用原预处理与标定公式；新增帧缓存、缓存迁移兼容、分阶段计时及验证测试 | 是，修改 Mapper 和模型加载，新增 OpenVINO 适配器 | 生产算子需显式开启 `allow_cpu=True` 并选择后端、精度；benchmark 通过 `--backend`、`--precision` 选择。默认 CUDA 要求不变 |
| `02-dwpose.patch` / YOLOX + DWPose | 增加 ONNX Runtime 的 OpenVINO provider、精度及推理线程配置；保留原检测与姿态逻辑；扩展完整算子/视频目录测速、JSON 报告及后端测试；报告父目录自动创建 | 是，修改公共模型执行代码，Mapper 本身未改 | 设置 `DJ_DWPOSE_BACKEND=openvino` 和 `DJ_DWPOSE_OPENVINO_PRECISION=bf16`；不设置时仍使用原 ONNX Runtime 路径 |
| `03-moge.patch` / MoGe-2 | 在 benchmark 适配器中修复 CPU FP32 投影头 dtype 问题；支持 Torch FP32/FP16/BF16 和 OpenVINO 前向；保留原几何恢复；提供缓存迁移兼容、分阶段计时、多配置启动、输出比较及验证测试 | 否 | 仅运行交付的 benchmark 时生效；通过 `--backend`、`--precision` 选择，原生产 Mapper 不自动接入 |
| `04-video-depth-anything.patch` / VDA | 新增 CPU benchmark，对比默认 Torch BF16 与 OpenVINO BF16/FP32；运行时替换模型 `forward`，保留原滑动窗口、插值及跨窗口对齐；记录耗时、输出与诊断信息 | 否 | 仅在 benchmark 进程内替换前向；通过 `--backend`、`--precision` 选择，原生产 Mapper 不自动接入 |
| `05-vggt.patch` / VGGT | 新增 Torch CPU FP32 baseline 和显式 FP16 autocast 测试；包装原模型输出头、复用几何函数；提供帧缓存、计时及输出差异比较，不包含 OpenVINO 后端 | 否 | 仅在 benchmark 中通过 `--precision f16` 启用 FP16；原生产 Mapper 不自动接入 |
| `06-mmpose.patch` / MMPose | 增加 OpenVINO CPU FP32/BF16/FP16、数据集元信息与预处理流程缓存、样本内批量推理及尾批处理；提供 26 组性能与输出对照 | 是，修改 `image_mmpose_mapper`，新增 CPU 适配器 | 默认仍优先 CUDA。显式设置 `accelerator: cpu` 后可单独开启 `cache_preprocessing: true`；`backend: openvino` 默认 FP32，`inference_batch_size` 默认 1 |

这 12 份 patch 不只是 AMX 使用说明，也包含可执行的适配和测试代码。
DeepCalib、DWPose、MMPose、YOLO11n、RAM++、Doc2QA 已接入生产源码，但需显式选择优化路径；MoGe、VDA、VGGT、SAM 3D Body、WiLoR、HaWoR
的优化目前仅在 benchmark 中生效。若要在生产任务中使用后六者的优化，
仍需将相应适配器及后端/精度配置接入原算子，并验证完整流程和输出质量。

## 文件清单与依赖关系

| Patch | 包含的文件 | 前置依赖与优化范围 |
| --- | --- | --- |
| `01-deepcalib.patch` | `data_juicer/ops/mapper/video_camera_calibration_deepcalib_mapper.py`, `data_juicer/utils/model_utils.py`, `data_juicer/ops/common/deepcalib_func.py`, `tools/benchmark/deepcalib_benchmark.py`, `tools/benchmark/deepcalib_requirements.txt`, `tests/ops/mapper/test_deepcalib_benchmark.py` | 无前置 patch。生产源码增加显式可选的 CPU/OpenVINO 接入，并提供 benchmark。 |
| `02-dwpose.patch` | `data_juicer/ops/common/dwpose_func.py`, `tests/ops/mapper/test_video_whole_body_pose_estimation_mapper.py` | 无前置 patch。增加显式可选的 OpenVINO provider 接入，在原测试文件中扩展 benchmark。 |
| `03-moge.patch` | `tools/benchmark/moge_backend.py`, `tools/benchmark/moge_benchmark.py`, `tools/benchmark/moge_matrix.py`, `tools/benchmark/moge_compare.py`, `tools/benchmark/moge_requirements.txt`, `tests/ops/mapper/test_moge_benchmark.py` | 依赖 01 中的 CPU 选择与亲和性检查工具。优化仅用于 benchmark，生产 Mapper 未修改。 |
| `04-video-depth-anything.patch` | `tools/benchmark/vda_benchmark.py` | 依赖 01 中的 CPU 选择与亲和性检查工具。优化仅用于 benchmark，生产 Mapper 未修改。 |
| `05-vggt.patch` | `tools/benchmark/vggt_benchmark.py`, `tools/benchmark/vggt_requirements.txt` | 依赖 01 中的 CPU 选择与亲和性检查工具。仅提供 benchmark 中的 FP16 实验，生产 Mapper 未修改。 |
| `06-mmpose.patch` | `data_juicer/ops/mapper/image_mmpose_mapper.py`, `data_juicer/ops/common/mmpose_openvino.py`, `tools/benchmark/image_mmpose_benchmark.py`, `tools/benchmark/image_mmpose.md` | 无前置 patch。缓存适用于标准 Top-down 流程；批量仅适用于支持批量输入的 OpenVINO 模型。不修改 MMPose、MMDeploy 或磁盘上的 ONNX 文件。 |


`07-sam3d-body.patch` 可独立应用，新增 `tools/benchmark/sam3d_body_benchmark.py`、`tools/benchmark/sam3d_body_openvino.py`
和 `tools/benchmark/sam3d_body.md`。在临时上游副本中以默认精度 PyTorch CPU 为基准，对比 PyTorch 和 OpenVINO 的 FP32、FP16 及混合配置，共七组，不改生产 Mapper。
见 [SAM 3D Body 优化说明](SAM3D_BODY_ZH.md)。所有补丁均不内置权重或外部组件仓库。

`08-wilor.patch` 新增 `tools/benchmark/wilor_benchmark.py` 和 `tools/benchmark/wilor.md`，仅用于视频手部重建实验。
需自行取得 MANO 授权和模型。推荐 `--inputs` 的 `combined` 组：ViT OV FP16、YOLO 和 ViT 分别跨帧合批、PyAV 并行解码及 OpenCV 整图滤波。三段视频上端到端吞吐量为原始 CPU FP32 的 **3.11×**（不含渲染和 OBJ），YOLO 保留 PyTorch FP32。详见 [WiLoR 最终结果与补充实验](WILOR_ZH.md)。

`09-hawor.patch` 新增 HaWoR 时序手部重建 benchmark 和英文手册，需左右手授权 MANO 模型。16 帧样本上，ViT OV FP16、帧复用和并行裁剪相对 eval FP32 为 **2.346×**。详见 [HaWoR 基线与对照](HAWOR_ZH.md)。


`10-image-detection-yolo.patch` 可独立应用，修改 `image_detection_yolo_mapper` 和测试，新增 [Benchmark](../../tools/benchmark/image_detection_yolo_benchmark.py) 和[英文说明](../../tools/benchmark/image_detection_yolo_benchmark.md)。通过 `cpu_backend` 选择 PyTorch 或 OpenVINO，通过 `cpu_precision` 选择 FP32、FP16 或 BF16，`cpu_batch_size` 控制样本内同尺寸图片的批量大小。详见[补丁应用与测试指南](YOLO_APPLY_PATCH_ZH.md)和[8 核优化报告](YOLO_CPU_REPORT_ZH.md)。

`11-image-tagging.patch` 可独立应用，修改 `image_tagging_mapper` 和测试，新增 [Benchmark](../../tools/benchmark/image_tagging_benchmark.py) 和[英文说明](../../tools/benchmark/image_tagging_benchmark.md)。用 `cpu_backend` 选择 PyTorch 或 OpenVINO，`cpu_precision` 选择 FP32、FP16 或 BF16，`cpu_batch_size` 设置样本内批量。详见[应用与测试指南](RAM_APPLY_PATCH_ZH.md)和[32 核优化报告](RAM_CPU_REPORT_ZH.md)。

`12-generate-qa-from-text.patch` 可独立应用，为 Doc2QA 增加 vLLM 真批量，默认仍逐条。见[应用与测试指南](DOC2QA_APPLY_PATCH_ZH.md)和[32 核优化报告](DOC2QA_CPU_REPORT_ZH.md)。

## 如何应用 Patch

建议在基准 commit 应用。若目标仓库使用其他版本，应检查并处理差异；
仅凭 patch 应用成功不能确认版本兼容性。
在目标仓库根目录执行以下命令，将 `BUNDLE` 替换为本交付目录的实际绝对路径：

```bash
git rev-parse HEAD
git status --short
BUNDLE=/absolute/path/to/cpu_operator_optimizations
(cd "$BUNDLE" && sha256sum -c SHA256SUMS)
git apply --check "$BUNDLE/01-deepcalib.patch"
git apply "$BUNDLE/01-deepcalib.patch"
git apply --check "$BUNDLE/02-dwpose.patch"
git apply "$BUNDLE/02-dwpose.patch"
git apply --check "$BUNDLE/03-moge.patch"
git apply "$BUNDLE/03-moge.patch"
git apply --check "$BUNDLE/04-video-depth-anything.patch"
git apply "$BUNDLE/04-video-depth-anything.patch"
git apply --check "$BUNDLE/05-vggt.patch"
git apply "$BUNDLE/05-vggt.patch"
git apply --check "$BUNDLE/06-mmpose.patch"
git apply "$BUNDLE/06-mmpose.patch"
git apply --check "$BUNDLE/07-sam3d-body.patch"
git apply "$BUNDLE/07-sam3d-body.patch"
git apply --check "$BUNDLE/08-wilor.patch"
git apply "$BUNDLE/08-wilor.patch"
git apply --check "$BUNDLE/09-hawor.patch"
git apply "$BUNDLE/09-hawor.patch"
git apply --check "$BUNDLE/10-image-detection-yolo.patch"
git apply "$BUNDLE/10-image-detection-yolo.patch"
git apply --check "$BUNDLE/11-image-tagging.patch"
git apply "$BUNDLE/11-image-tagging.patch"
git apply --check "$BUNDLE/12-generate-qa-from-text.patch"
git apply "$BUNDLE/12-generate-qa-from-text.patch"
git diff --stat
git ls-files --others --exclude-standard
```

如果只需要某个算子，仅应用该算子的 patch 及其前置依赖。
DeepCalib、DWPose、MMPose、SAM 3D Body、WiLoR、HaWoR 可独立应用；MoGe、VDA、VGGT 均需先应用 01。
`git apply` 不会暂存新增文件，因此仅查看 `git diff --stat` 无法看到全部交付内容。
如需后续提交，请按上述清单明确暂存相关文件，避免纳入工作区中的无关改动。
不要在已经包含相同改动的源工作区中重复应用这些 patch。

## 环境依赖与运行方式

先准备可用的 Data-Juicer 环境。建议使用隔离环境，避免混用不兼容的运行时；
这些 patch 不会自动创建环境。

| 算子 | 额外准备 | 运行入口 |
| --- | --- | --- |
| DeepCalib | 执行 `python -m pip install -r tools/benchmark/deepcalib_requirements.txt`；准备真实 `.h5` 权重及视频/帧缓存 | `python -m tools.benchmark.deepcalib_benchmark --help` |
| DWPose | 已在隔离环境中使用 ONNX Runtime 1.31.1 和 `onnxruntime-ep-openvino` 1.8.1 测试；准备原始 YOLOX-L 与 DWPose ONNX 权重 | 见 [AMX 使用说明](AMX_USAGE.md) 第 2 节的完整测试命令 |
| MoGe | 安装匹配的 CPU PyTorch/torchvision，再执行 `python -m pip install -r tools/benchmark/moge_requirements.txt`；准备真实 MoGe-2 权重、上游源码及恰好 100 张缓存帧 | `python -m tools.benchmark.moge_benchmark --help` |
| VDA | 已使用 PyTorch 2.8.0+cpu、torchvision 0.23.0+cpu 和 OpenVINO 2026.4.1 测试；在 Data-Juicer assets 缓存中准备上游 Video-Depth-Anything 源码，并准备 ViT-B 权重及视频 | `python -m tools.benchmark.vda_benchmark --help` |
| VGGT | 安装匹配的 CPU PyTorch/torchvision，再执行 `python -m pip install -r tools/benchmark/vggt_requirements.txt`；上游源码与权重可能通过 Data-Juicer/Hugging Face 缓存下载 | `python -m tools.benchmark.vggt_benchmark --help` |
| MMPose | 建议独立环境，使用 PyTorch 2.1.0+cpu、完整版 MMCV 2.1.0、MMPose 1.3.2、MMDeploy 1.3.1、ONNX Runtime 1.31.1 和 OpenVINO 2026.4.1；准备 HRNet-W32 ONNX、模型及部署配置、图片目录 | `python -m tools.benchmark.image_mmpose_benchmark --help`；导出和运行见 [AMX 使用说明](AMX_USAGE.md) 第 6 节 |

SAM 3D Body 的依赖及权重见应用 07 后的 `tools/benchmark/sam3d_body.md`，入口为
`python -m tools.benchmark.sam3d_body_benchmark --help`。

MoGe、VDA、VGGT、SAM 3D Body 实验使用的匹配 CPU 框架版本可通过以下命令安装：

```bash
python -m pip install 'torch==2.8.0+cpu' 'torchvision==0.23.0+cpu' \
  --index-url https://download.pytorch.org/whl/cpu
```


## 验收与 AMX 收益说明

对比测试必须使用相同输入、权重、核数和计时范围。
性能测试应顺序执行并关闭 profiling，输出数值差异应单独评估。
模型和第三方源码仍受各自原始许可证的限制。

MoGe 默认 FP16 路径和 VDA 默认 CPU BF16 路径本身就可能使用 AMX；
VGGT 默认 CPU 基准实际使用 FP32，需显式选择 FP16 优化路径。
MMPose 原版默认优先使用 GPU（CUDA）。CUDA 不可用或显式设置 `accelerator: cpu` 时，
Data-Juicer 选择 CPU，前提是模型和 MMDeploy 部署后端支持 CPU 推理。
`06-mmpose.patch` **优化已有的 CPU 推理路径，不改变默认 GPU 行为**。
以未缓存、单张 ONNX Runtime CPU FP32 的对应阶段为基准，不与 GPU 对比。
保持单张、关闭缓存时，OpenVINO BF16 的**模型推理吞吐量为 2.23×，算子整体吞吐量为 1.48×**。
原生 CPU 路径仅开启缓存时，算子整体为 **1.35×**；OpenVINO BF16、batch=16 配合缓存时为
**5.67×**，不能将组合收益全部归因于 AMX。四组推理与整体吞吐量对照见 [AMX 使用说明第 6 节](AMX_USAGE.md#仅比较-openvino-后端与推理精度)。
缓存实现、适用范围和对照实验见 [MMPose 缓存说明](MMPOSE_CACHE_ZH.md)。
具体参考 [AMX_USAGE.md](AMX_USAGE.md)。

## 撤销 Patch

撤销前请妥善保留应用 patch 后产生的其他修改。
如已应用全部 patch，按逆序撤销，最后撤销 01；若只应用了部分 patch，仅执行对应命令：

```bash
git apply -R --check "$BUNDLE/12-generate-qa-from-text.patch"
git apply -R "$BUNDLE/12-generate-qa-from-text.patch"
git apply -R --check "$BUNDLE/11-image-tagging.patch"
git apply -R --check "$BUNDLE/10-image-detection-yolo.patch"
git apply -R "$BUNDLE/10-image-detection-yolo.patch"
git apply -R --check "$BUNDLE/09-hawor.patch"
git apply -R "$BUNDLE/09-hawor.patch"
git apply -R --check "$BUNDLE/08-wilor.patch"
git apply -R "$BUNDLE/08-wilor.patch"
git apply -R --check "$BUNDLE/07-sam3d-body.patch"
git apply -R "$BUNDLE/07-sam3d-body.patch"
git apply -R --check "$BUNDLE/06-mmpose.patch"
git apply -R "$BUNDLE/06-mmpose.patch"
git apply -R --check "$BUNDLE/05-vggt.patch"
git apply -R "$BUNDLE/05-vggt.patch"
git apply -R "$BUNDLE/04-video-depth-anything.patch"
git apply -R "$BUNDLE/03-moge.patch"
git apply -R "$BUNDLE/02-dwpose.patch"
git apply -R "$BUNDLE/01-deepcalib.patch"
```