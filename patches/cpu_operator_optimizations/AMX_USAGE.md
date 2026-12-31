# 各 Benchmark 的 AMX 使用与依赖

本文说明默认行为、如何选择 AMX 路径、所需库及已测性能。范围是本交付的 7 份 patch，
面向 CPU 测试，不是 GPU 默认路径。
各算子章节提供 baseline 与优化后的完整测试命令；更多参数见对应脚本的 `--help`。
在应用 patch 并安装依赖后，从仓库根目录执行。将 `/absolute/path/to/...` 替换为实际路径，
使用已准备好的真实模型权重和输入，输出文件或目录必须是新路径。
各次测试顺序运行，不要同时启动 baseline 和优化测试。

下面命令中的 `python` 指已安装相应依赖的 CPU 环境解释器；DWPose 单独指定两个环境解释器。
先检查拓扑并清除可能干扰测速的诊断或 ISA 限制变量：

```bash
lscpu -e=CPU,CORE,SOCKET,ONLINE
CPUS=0-31
unset ONEDNN_MAX_CPU_ISA DNNL_MAX_CPU_ISA ONEDNN_VERBOSE DNNL_VERBOSE
```

`CPUS=0-31` 适用于本文测试机器，在其他机器上必须选择来自 32 个不同物理核的
32 个逻辑 CPU。以下 `--cores 32` 同时控制脚本的选核及线程配置，
`taskset` 限制启动时的 CPU 范围；DWPose 通过环境变量设置推理线程数，
MMPose 根据进程亲和性中的逻辑 CPU 数设置推理线程数，不使用 `--cores`。

AMX 没有统一的 Python“开启开关”：先选择 BF16/FP16 计算路径，运行库再根据 CPU、
操作系统支持和内核实现自动派发。CPU 必须支持对应类型的 AMX：
**支持 AMX-BF16 不代表支持 AMX-FP16**。Alicloud g9i（Xeon 6982P-C） 支持这两种类型。

## Baseline 与最佳优化性能

以下为 Xeon 6982P-C 上的已有实测结果，均为单进程。
测试机器开启超线程（HT），系统可见 96 个物理核、192 个逻辑 CPU。
**每项测试绑定 32 个逻辑 CPU（CPU 0–31），跨 32 个不同物理核，每核仅使用 1 个线程。**
这些物理核的另一个超线程对应 CPU 96–127，未纳入测试绑核；baseline 与优化配置一致。
因此本测试既不是“16 个物理核、每核 2 线程”，也不是“32 个物理核、每核 2 线程”。
表中逻辑 CPU 数不是整台实例的 vCPU 总数，也不能据此直接等同于普通 32-vCPU 云实例的性能。
“最佳”指已测配置中处理耗时最低的结果；加速比为同核数、同输入的 baseline
耗时除以优化耗时，不跨核数计算。默认 CPU 实际为 FP32 的算子使用 FP32 baseline；
MoGe 和 VDA 则保留其默认推理精度。

| 算子 / 模型 | CPU 使用配置（HT 开启） | 测试输入 | Baseline | 最佳优化结果 | 加速比 |
| --- | --- | --- | --- | --- | ---: |
| DeepCalib / InceptionV3 + 焦距、畸变回归头 | 32 个逻辑 CPU / 32 个物理核 / 每核 1 线程 | 1 个视频的 100 帧，batch=8 | TensorFlow FP32：1.504439 秒 | OpenVINO BF16：0.409370 秒 | **3.68×** |
| YOLOX-L + DWPose | 32 个逻辑 CPU / 32 个物理核 / 每核 1 线程 | 30 个视频，共 90 个抽取帧 | ONNX Runtime FP32：91.093 秒 | ONNX Runtime + OpenVINO BF16：34.021 秒 | **2.68×** |
| MoGe-2 / ViT-L | 32 个逻辑 CPU / 32 个物理核 / 每核 1 线程 | 1 个视频的 100 帧，batch=8 | Torch FP16（CPU dtype 适配后）：83.460 秒 | OpenVINO FP16：34.374 秒 | **2.43×** |
| Video-Depth-Anything / ViT-B | 32 个逻辑 CPU / 32 个物理核 / 每核 1 线程 | 1 个视频的前 100 帧 | 默认 Torch CPU BF16：34.938 秒 | OpenVINO BF16：12.019 秒 | **2.91×** |
| VGGT / VGGT-1B | 32 个逻辑 CPU / 32 个物理核 / 每核 1 线程 | 1 个视频均匀采样 3 帧 | 默认 Torch CPU FP32：1.951 秒 | Torch CPU FP16 autocast：0.843 秒 | **2.32×** |
| MMPose / HRNet-W32 COCO | 32 个逻辑 CPU / 32 个物理核 / 每核 1 线程 | 1 个样本，100 张预抽取 JPEG | ONNX Runtime CPU FP32，batch=1，关闭缓存 | OpenVINO BF16，batch=16，开启缓存 | **5.67×** |

计时与比较范围：

- DeepCalib：包含帧读取、预处理、推理和标定结果组装，排除抽帧及模型加载。
   8 核对照为 2.110 秒 → 0.511 秒、**4.13×**，是最高加速比；
   上表 32 核配置则是绝对耗时最低的结果。
- DWPose：完整 Mapper 耗时，包含抽帧及模型初始化/编译，关闭可视化；
   各配置仅测一次，不是多轮中位数。
- MoGe：包含帧读取、推理、原几何恢复和几何数组写盘，排除抽帧及模型加载/转换。
   Baseline 使用交付适配器修复 FP32 投影头的 dtype 问题，不是未经修改的原始 CPU 路径。
- VDA：包含窗口预处理、推理、插值和跨窗口对齐，排除视频解码及模型加载/转换。
- VGGT：仅计神经网络推理与共享几何后处理，排除抽帧、图片预处理、模型加载和输出保存，
   不代表完整 Mapper 耗时。
- MMPose：计入图片读取、预处理、推理、关键点解码及 Mapper 元数据写入，排除抽帧、模型加载与编译、结果文件写盘。报告相对吞吐量，包含后端、精度、缓存和批量的综合收益。

除 DWPose 外，上表均为预热 1 轮、正式测量 3 轮的中位数。
不同算子的输入与计时范围不同，不能横向比较表中耗时。
这些是整体执行方案的加速比，**不是 AMX 单独贡献的加速比**：MoGe/VDA baseline
本身已经使用 AMX；DeepCalib/DWPose 同时更换了后端与精度；
VGGT 的 FP16 提速尚需实际内核证据才能确认是否使用 AMX。
最快不代表精度无损，输出质量需另行验收。

## 1. 机内参与视场⻆估计（DeepCalib）

1. **默认可以运行在CPU，但不会使用 AMX。**`deepcalib_benchmark.py` 默认
   `--backend tensorflow --precision f32`，即 TensorFlow CPU FP32 baseline。
2. **AMX测试**：在 benchmark 命令中指定
   `--backend openvino --precision bf16`。
   OpenVINO 根据硬件和算子支持选择 AMX-BF16 内核，并非全部层都使用 AMX。
3. **依赖**：FP32 baseline 需要 TensorFlow 2.20.0；本交付的 BF16/AMX 路径**需要 OpenVINO 2026.4.1**，模型构建与转换仍需要 TensorFlow/Keras。
   依赖清单：`tools/benchmark/deepcalib_requirements.txt`。

### 完整测试命令

准备同一个视频及真实 `.h5` 权重。两次测试共享同一个帧缓存；已有缓存会复用，
若缓存不存在，第一次运行会在计时外抽取 100 帧。

```bash
VIDEO=/absolute/path/to/case_001.mp4
WEIGHTS=/absolute/path/to/weights_10_0.02.h5
# FRAME_CACHE 是 benchmark 保存抽帧图片与 manifest.json 的缓存根目录，不是模型目录。
# 传包含 manifest.json 的根目录，不要传其下的 case_001 图片子目录。
# 首次使用请选择尚不存在的目录：脚本会在计时外均匀抽取 100 帧并生成缓存。
# 已有有效缓存会直接复用，baseline 和优化测试必须使用同一个路径。
# 缓存复制或改名后，旧绝对图片路径会按当前缓存根目录下的 视频名/图片名 解析。
# 无需修改 manifest.json；若当前缓存缺图则报错，不会读取旧仓库图片或重新抽帧。
FRAME_CACHE=/absolute/path/to/deepcalib_frames_100
RUN_DIR=outputs/deepcalib_repro_32
mkdir -p "$RUN_DIR"

# Baseline：TensorFlow FP32
taskset -c "$CPUS" python -m tools.benchmark.deepcalib_benchmark \
   --video-file "$VIDEO" --frame-cache "$FRAME_CACHE" --weights "$WEIGHTS" \
   --backend tensorflow --precision f32 --cores 32 \
   --frame-num 100 --batch-size 8 --warmup 1 --repeats 3 \
   --output "$RUN_DIR/tensorflow_f32.json"

# 优化：OpenVINO BF16
taskset -c "$CPUS" python -m tools.benchmark.deepcalib_benchmark \
   --video-file "$VIDEO" --frame-cache "$FRAME_CACHE" --weights "$WEIGHTS" \
   --backend openvino --precision bf16 --cores 32 \
   --frame-num 100 --batch-size 8 --warmup 1 --repeats 3 \
   --output "$RUN_DIR/openvino_bf16.json"
```

## 2. 全身⼆维姿态估计（YoloX与DWPose）

1. **默认可以运行在CPU，但不会使用 AMX**：使用原
   ONNX Runtime FP32 路径。
2. **AMX基于OpenVINO backend优化**：在 pytest benchmark 命令前设置
   `DJ_DWPOSE_BACKEND=openvino DJ_DWPOSE_OPENVINO_PRECISION=bf16`。
   OpenVINO 自动选择适用的 AMX-BF16 内核。 YOLOX 检测模型与 DWPose 姿态模型执行 AMX-BF16。
3. **依赖：**默认路径需要 ONNX Runtime；优化路径**需要 ONNX Runtime 的
   OpenVINO 插件**，不是只安装原生 `openvino` 包即可。
   已测试组合为 ONNX Runtime 1.31.1 与 `onnxruntime-ep-openvino` 1.8.1。
   此外仍需 Data-Juicer/DWPose 的原有依赖与两个模型的 ONNX 权重。

### 完整测试命令

两个环境都应使用 CPU 路径，并已缓存相同 YOLOX-L 与 DWPose 权重。
准备包含原测试 30 个视频的目录，保持文件名唯一、输入清单和抽帧缓存一致。
两条命令均关闭可视化、单 worker、每视频抽 3 帧，使用相同测试用例。
此用例每条命令测量一次，若需多轮，应换新报告路径重复执行。

```bash
BASELINE_PYTHON=/absolute/path/to/onnxruntime_cpu_env/bin/python
OPT_PYTHON=/absolute/path/to/openvino_plugin_env/bin/python
VIDEO_DIR=/absolute/path/to/videos_30
RUN_DIR=outputs/dwpose_repro_32
mkdir -p "$RUN_DIR"

# Baseline：ONNX Runtime FP32
taskset -c "$CPUS" env CUDA_VISIBLE_DEVICES=-1 \
   DJ_RUN_DWPOSE_SCALE_BENCHMARK=1 \
   DJ_DWPOSE_BENCHMARK_VIDEO_DIR="$VIDEO_DIR" DJ_DWPOSE_BENCHMARK_VIDEO_LIMIT=30 \
   DJ_DWPOSE_NUM_PROC=1 DJ_DWPOSE_FRAME_NUM=3 DJ_DWPOSE_DURATION=0 \
   DJ_DWPOSE_BACKEND=onnxruntime DJ_DWPOSE_ONNX_INTRA_OP_THREADS=32 \
   DJ_DWPOSE_BENCHMARK_REPORT="$PWD/$RUN_DIR/onnxruntime_f32.json" \
   "$BASELINE_PYTHON" -m pytest -s -q \
   tests/ops/mapper/test_video_whole_body_pose_estimation_mapper.py::VideoWholeBodyPoseEstimationMapperTest::test_benchmark_video_directory

# 优化：ONNX Runtime + OpenVINO BF16
taskset -c "$CPUS" env CUDA_VISIBLE_DEVICES=-1 \
   DJ_RUN_DWPOSE_SCALE_BENCHMARK=1 \
   DJ_DWPOSE_BENCHMARK_VIDEO_DIR="$VIDEO_DIR" DJ_DWPOSE_BENCHMARK_VIDEO_LIMIT=30 \
   DJ_DWPOSE_NUM_PROC=1 DJ_DWPOSE_FRAME_NUM=3 DJ_DWPOSE_DURATION=0 \
   DJ_DWPOSE_BACKEND=openvino DJ_DWPOSE_OPENVINO_PRECISION=bf16 \
   DJ_DWPOSE_ONNX_INTRA_OP_THREADS=32 \
   DJ_DWPOSE_BENCHMARK_REPORT="$PWD/$RUN_DIR/openvino_bf16.json" \
   "$OPT_PYTHON" -m pytest -s -q \
   tests/ops/mapper/test_video_whole_body_pose_estimation_mapper.py::VideoWholeBodyPoseEstimationMapperTest::test_benchmark_video_directory
```

## 3. 相机标定与场景⼏何估计（MoGe-2）

1. **默认GPU，但是运行CPU会出错**：原模型 `infer(use_fp16=True)`
   默认使用 FP16；本机 Torch CPU FP16 路径已观察到 AMX-FP16。
   但原始 CPU 路径会遇到 FP32 投影头的 dtype 错误，参考
   `moge_benchmark.py` 本身没有默认后端/精度，必须显式传入。
2. **如何使用：**： 保留原模型默认精度选
   `--backend torch --precision f16`，需支持 AMX-FP16 的 CPU。
   使用 BF16 可选 `--backend torch --precision bf16`；使用 OpenVINO 可选
   `--backend openvino --precision f16` 或 `--backend openvino --precision bf16`。
3. **依赖：**Torch AMX 路径**不需要 OpenVINO**，需要带合适 CPU 内核的
   PyTorch、匹配的 torchvision 与 MoGe 上游库。切换到 OpenVINO 后端才需要
   OpenVINO。已测试 PyTorch 2.8.0+cpu、torchvision 0.23.0+cpu、OpenVINO 2026.4.1。
   `tools/benchmark/moge_requirements.txt` 同时列出了两种后端依赖，
   整份安装会包含 OpenVINO，但不代表 Torch 路径依赖它。

### 完整测试命令

`FRAME_CACHE` 必须指向包含 `manifest.json` 的已有缓存根目录，
缓存需要恰好 100 张不同路径、相同分辨率的帧，使用与 DeepCalib 相同的输入。
MoGe benchmark 不会自动抽帧；与 DeepCalib 共用缓存路径解析，兼容复制或改名后的缓存。
Baseline 与优化均保留 FP32 几何恢复，
输出 points/depth/mask 数组的磁盘写入包含在计时中。

```bash
# FRAME_CACHE 是 benchmark 保存抽帧图片与 manifest.json 的缓存根目录。
# 传包含 manifest.json 的根目录，不要传其下的 case_001 图片子目录。
# 首次使用请选择尚不存在的目录：脚本会在计时外均匀抽取 100 帧并生成缓存。
# 已有有效缓存会直接复用，baseline 和优化测试必须使用同一个路径。
# 缓存复制或改名后，旧绝对图片路径会按当前缓存根目录下的 视频名/图片名 解析。
# 无需修改 manifest.json；若当前缓存缺图则报错，不会读取旧仓库图片或重新抽帧。
FRAME_CACHE=/absolute/path/to/deepcalib_frames_100
WEIGHTS=/absolute/path/to/moge_models/model.pt
RUN_DIR=outputs/moge_repro_32

# Baseline：Torch FP16，使用交付适配器修复 CPU 投影 dtype
taskset -c "$CPUS" python -m tools.benchmark.moge_benchmark \
   --frame-cache "$FRAME_CACHE" --weights "$WEIGHTS" \
   --backend torch --precision f16 --cores 32 \
   --batch-size 8 --warmup 1 --repeats 3 \
   --output-dir "$RUN_DIR/torch_f16"

# 优化：OpenVINO FP16
taskset -c "$CPUS" python -m tools.benchmark.moge_benchmark \
   --frame-cache "$FRAME_CACHE" --weights "$WEIGHTS" \
   --backend openvino --precision f16 --cores 32 \
   --batch-size 8 --warmup 1 --repeats 3 \
   --output-dir "$RUN_DIR/openvino_f16"
```

## 4. 视频深度估计 Video-Depth-Anything（VDA）

1. **默认的CPU路径使用 AMX**：原算子的
   `torch_dtype="fp16"` 选项在 CPU 上实际为 BF16 autocast，已观察到 AMX-BF16。
   `vda_benchmark.py` 本身要求显式指定后端和精度。
2. **如何优化，torch和OpenVINO两条路径都可以**：测试默认 CPU 推理语义时指定
   `--backend torch --precision bf16`，由 PyTorch/oneDNN 自动派发 AMX-BF16。
   测试 OpenVINO 优化时指定 `--backend openvino --precision bf16`。
   OpenVINO性能更好。Torch也能成功使用AMX。
3. **依赖：**Torch 路径**不需要 OpenVINO**，需要 CPU PyTorch、匹配的
   torchvision、Video-Depth-Anything 上游源码及其依赖（包括视频读取相关库）。
   OpenVINO 后端额外需要原生 OpenVINO runtime。
   已测试 PyTorch 2.8.0+cpu、torchvision 0.23.0+cpu、OpenVINO 2026.4.1。

### 完整测试命令

准备 ViT-B 真实权重，以及 Data-Juicer assets 缓存下的上游
`Video-Depth-Anything` 源码和相关依赖。使用同一个视频的前 100 帧，
默认 `input_size=518`，保留 32 帧滑动窗口及原始跨窗口对齐逻辑。

```bash
VIDEO=/absolute/path/to/case_001.mp4
WEIGHTS=/absolute/path/to/video_depth_anything_vitb.pth
RUN_DIR=outputs/vda_repro_32
mkdir -p "$RUN_DIR"

# Baseline：Torch CPU 默认推理语义，实际为 BF16 autocast
taskset -c "$CPUS" python -m tools.benchmark.vda_benchmark \
   --video-file "$VIDEO" --weights "$WEIGHTS" \
   --backend torch --precision bf16 --cores 32 \
   --frames 100 --warmup 1 --repeats 3 \
   --output "$RUN_DIR/torch_bf16.json"

# 优化：OpenVINO BF16
taskset -c "$CPUS" python -m tools.benchmark.vda_benchmark \
   --video-file "$VIDEO" --weights "$WEIGHTS" \
   --backend openvino --precision bf16 --cores 32 \
   --frames 100 --warmup 1 --repeats 3 \
   --output "$RUN_DIR/openvino_bf16.json"
```

## 5. 场景⼏何重建（VGGT）

1. **默认优先 GPU，CPU 基准使用 FP32**：`vggt_benchmark.py` 默认
   `--precision default`，CPU 实际使用 FP32，不是 Mapper dtype 属性所显示的 FP16。
2. **如何使用：**指定 `--precision f16` 启用 Torch CPU FP16 autocast。
   在支持 AMX-FP16 且运行库有对应内核时，可自动使用 AMX-FP16。

### 完整测试命令

当前 benchmark 只使用 Torch，不需要 OpenVINO。首次运行可能下载原始 VGGT 源码及
`facebook/VGGT-1B` 权重，需提前准备网络访问或缓存。两次测试共享同一份 3 帧缓存。
先完成 baseline，再运行优化命令；`--compare-to` 会记录相对 baseline 的输出差异。

```bash
VIDEO=/absolute/path/to/case_001.mp4
FRAME_DIR=/absolute/path/to/vggt_frames_3
RUN_DIR=outputs/vggt_repro_32

# Baseline：Torch CPU FP32
taskset -c "$CPUS" python -m tools.benchmark.vggt_benchmark \
   --video-file "$VIDEO" --model-path facebook/VGGT-1B \
   --frame-dir "$FRAME_DIR" --frame-num 3 --duration 0 \
   --precision default --cores 32 --warmup 1 --repeats 3 \
   --output-dir "$RUN_DIR/torch_default"

# 优化：Torch CPU FP16 autocast , AMX
taskset -c "$CPUS" python -m tools.benchmark.vggt_benchmark \
   --video-file "$VIDEO" --model-path facebook/VGGT-1B \
   --frame-dir "$FRAME_DIR" --frame-num 3 --duration 0 \
   --precision f16 --cores 32 --warmup 1 --repeats 3 \
   --output-dir "$RUN_DIR/torch_f16" \
   --compare-to "$RUN_DIR/torch_default/outputs.npz"
```

## 6. 图像人体关键点估计（MMPose）

1. **原版默认优先 GPU，已支持 CPU**：`image_mmpose_mapper` 的 `_accelerator` 默认为 `"cuda"`。
   CUDA 可用时默认选择 GPU；CUDA 不可用或显式设置 `accelerator: cpu` 时，Data-Juicer 选择 CPU。
   模型和 MMDeploy 部署后端必须支持所选设备。GPU 繁忙不会触发自动切换，需显式指定 CPU。
   `06-mmpose.patch` 优化已有的 CPU 路径，保留原版默认设备选择逻辑。
   本测试显式指定 `accelerator: cpu`，以 ONNX Runtime CPU FP32 单张推理、关闭缓存为基准。
   **5.67× 是相对该 CPU 基准的吞吐量，不是相对 GPU 的加速比。**
   HRNet-W32 将整图作为一个人体框，输出 17 个 COCO 关键点及分数，不含多人检测。
2. **如何使用 AMX**：设置 `backend: openvino`，显式选择 `precision: bf16` 或 `precision: f16`；
   省略精度时使用 `f32`。在本机的编译图中，293 个卷积节点在 BF16、FP16 下分别选择了
   AMX-BF16、AMX-FP16 实现，FP32 使用 AVX-512。其他硬件和版本的实际派发可能不同。
3. **缓存与批量**：`cache_preprocessing: true` 复用标准 Top-down 流程和数据集元信息，
   ONNX Runtime CPU 也可单独启用。`inference_batch_size` 默认 1，大于 1 仅支持 OpenVINO，
   在内存中调整模型输入形状，尾批复制末图补齐并在解码前裁掉补位输出。只合并同一条样本中的图片，
   不跨样本合批。新模型应先与单张结果对比；不支持批量时保持 1。
4. **依赖**：建议单独准备 Data-Juicer CPU 环境。实测 Python 3.11、NumPy 1.26.4、
   PyTorch 2.1.0+cpu、torchvision 0.16.0+cpu、完整版 MMCV 2.1.0（匹配 CPU wheel，非 `mmcv-lite`）、
   MMEngine 0.10.7、MMPose 1.3.2、MMDetection 3.3.0、MMDeploy 1.3.1、OpenMIM 0.3.9、
   setuptools 75.8.0、ONNX 1.16.2、ONNX Runtime 1.31.1 和 OpenVINO 2026.4.1。
   OpenVINO 路径仍需 ONNX Runtime 完成 MMDeploy 初始化。缓存使用 MMDeploy 内部接口，升级后需复验。

### 完整测试命令

应用 `06-mmpose.patch` 后，准备 [HRNet-W32 官方权重](https://download.openmmlab.com/mmpose/v1/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w32_8xb64-210e_coco-256x192-81c58e40_20220909.pth)
和 [MMDeploy v1.3.1 源码](https://github.com/open-mmlab/mmdeploy/tree/v1.3.1) 中的部署配置。
`IMAGES` 指向直接存放 100 张图片的目录，如 `case_001`，不是视频或含 `manifest.json` 的上级目录。
以下命令先导出一次 ONNX；若已有相同模型，直接设置 `ONNX_MODEL` 并跳过导出步骤。

```bash
MMDEPLOY=/absolute/path/to/mmdeploy
IMAGES=/absolute/path/to/case_001
WEIGHTS=/absolute/path/to/hrnet.pth
ONNX_MODEL=/absolute/path/to/end2end.onnx
RUN_DIR=outputs/mmpose_repro_32
MODEL_CFG=$(python -c 'import mmpose, pathlib; print(pathlib.Path(mmpose.__file__).parent / ".mim/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w32_8xb64-210e_coco-256x192.py")')
DEPLOY_CFG="$MMDEPLOY/configs/mmpose/pose-detection_onnxruntime_static.py"

# 导出：使用新的 ONNX 输出路径，所有测试共用这一份模型。
python - "$MODEL_CFG" "$WEIGHTS" "$ONNX_MODEL" <<'PY'
import sys
import torch
from mmpose.apis import init_model

config, weights, destination = sys.argv[1:]
model = init_model(config, weights, device='cpu')
torch.onnx.export(model, torch.zeros(1, 3, 256, 192), destination,
                  input_names=['input'], output_names=['output'], opset_version=11)
PY

# 一次顺序运行 baseline 和优化组合。CPUS 使用本文开头核对过的物理核列表。
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
   taskset -c "$CPUS" python -m tools.benchmark.image_mmpose_benchmark \
   --images-dir "$IMAGES" --onnx-model "$ONNX_MODEL" \
   --model-config "$MODEL_CFG" --deploy-config "$DEPLOY_CFG" \
   --batch-sizes 1 4 8 16 --repeats 3 --output-dir "$RUN_DIR"
```

### 仅比较 OpenVINO 后端与推理精度

以下四组均为 **batch=1、关闭预处理缓存**，使用同一份 HRNet-W32 ONNX 模型。
两列吞吐量分别以 ONNX Runtime CPU FP32 的对应阶段为 1.00×，不与 GPU 比较。

| CPU 推理后端 | 模型推理吞吐量 | 算子整体吞吐量 | 推理占算子耗时比例 |
| --- | ---: | ---: | ---: |
| ONNX Runtime FP32 | 1.00× | 1.00× | 59.6% |
| OpenVINO FP32 | 1.62× | 1.28× | 47.3% |
| OpenVINO BF16 | **2.23×** | **1.48×** | 39.6% |
| OpenVINO FP16 | 2.03× | 1.43× | 41.8% |

模型推理按 MMDeploy 后端 `wrapper.forward()` 计时，包含输入输出张量传递，
不是单独的卷积内核耗时。算子整体还包括图片读取、预处理、关键点解码和元数据写入。
因此，BF16 的模型推理吞吐量达到基准的 2.23×，而算子整体为 1.48×。

若固定 OpenVINO 后端，改以 **OpenVINO FP32** 为基准，BF16 和 FP16 的模型推理吞吐量
分别提高 **37.8%** 和 **25.5%**（按未舍入数据计算）。这反映了精度和内核选择的综合变化，
并非在相同精度下单独开关 AMX 的对照实验。

### 分项性能与输出验证

脚本顺序运行 26 组：ONNX Runtime 单张 2 组，OpenVINO 3 种精度 × 4 种批量 × 2 种缓存状态。
每格按 **关闭缓存 / 开启缓存** 列出相对吞吐量，统一以 ONNX Runtime CPU FP32 单张无缓存为 1.00×。

| 推理后端 | Batch 1 | Batch 4 | Batch 8 | Batch 16 |
| --- | --- | --- | --- | --- |
| ONNX Runtime FP32 | 1.00× / 1.35× | 未测 | 未测 | 未测 |
| OpenVINO FP32 | 1.28× / 1.93× | 2.54× / 3.03× | 2.97× / 3.25× | 3.07× / 3.20× |
| OpenVINO BF16 | 1.48× / 2.43× | 3.47× / 4.36× | 4.58× / 5.28× | 5.29× / 5.67× |
| OpenVINO FP16 | 1.43× / 2.30× | 3.41× / 4.28× | 4.48× / 5.14× | 5.13× / 5.48× |

`$RUN_DIR/report.json` 记录相对吞吐量、推理占比和偏移；每组的 `.npz` 保存图片顺序、
关键点名称、坐标、分数及框。本次缓存和批量均未改变同一后端、同一精度下的单张输出。
与 ONNX Runtime FP32 对比，OpenVINO FP32 的 1,700 个关键点坐标全部一致；BF16 有 186 个点偏移
（P95 11.25 像素，最大 684.40 像素），FP16 有 38 个点偏移（P95 0 像素，最大 177.88 像素）。
这是与 CPU 基准的差异，不是相对真实标注的误差。缓存的独立收益见 [MMPose 缓存说明](MMPOSE_CACHE_ZH.md)。

## 7. 图像三维人体恢复（SAM 3D Body）

独立应用 `07-sam3d-body.patch` 后，按 `tools/benchmark/sam3d_body.md` 准备隔离环境、两个本地源码仓库和权重。
仅影响 benchmark，不改变生产 Mapper。模型流程和阶段占比见 [SAM 3D Body 优化说明](SAM3D_BODY_ZH.md)。

```bash
OMP_NUM_THREADS=32 taskset -c "$CPUS" python -m tools.benchmark.sam3d_body_benchmark \
   --sam-repo "$HOME/sam-3d-body" --dinov3 "$HOME/dinov3" --weights "$HOME/sam-weights" \
   --images tests/ops/data/img7.jpg tests/ops/data/img8.jpg --threads 32 --rounds 7 \
   --mode all --report outputs/sam3d/report.json
```

`baseline` 使用原始模型配置的 CPU 默认精度。`--mode fp32` 对比默认精度与全 FP32 PyTorch CPU。
`torch_fp16` 和 `ov_fp32` 分别对三个主干使用 PyTorch FP16 自动混合精度和 OV FP32。
`encoder`、`mixed`、`fp16` 分别对应下表后三行，均含同一基准；`all` 运行七组。
报告包含相对吞吐量、检测人数、输出偏移和编译内核。监控外部负载需另行执行。

Xeon 6982P-C，单进程绑定 CPU 0–31，每个物理核使用一个逻辑线程。每组预热一轮后交错运行七轮，
以默认精度 PyTorch CPU 的 `process_single` 为 1.00×。综合吞吐量按每轮处理两张图的总耗时取中位数后比较，
不含初始化、图编译或 Arrow 写回。OV 指 OpenVINO。优化组的 MoGe 编码器以外部分、SAM 解码和 MHR 使用 PyTorch FP32。

| ViTDet-H 主干 | MoGe-2 编码器 / DINOv3 | 综合吞吐量 | 2D 关键点最大偏移 |
| --- | --- | ---: | ---: |
| PyTorch FP32 | PyTorch FP16 自动混合精度 / BF16 | 1.000× | 0 px |
| PyTorch FP32 | PyTorch FP32 / FP32 | 0.713× | 18.034 px |
| PyTorch FP16 | PyTorch FP16 | 1.091× | 4.097 px |
| OV FP32 | OV FP32 | 0.783× | 18.034 px |
| PyTorch FP32 | OV FP16 | 1.076× | 21.682 px |
| OV FP32 | OV FP16 | **1.184×** | 21.682 px |
| OV FP16 | OV FP16 | **1.440×** | 7.350 px |

两张图共 5 人，偏移相对于默认精度 CPU 基准，不代表对真实标注的误差。收益包含后端、图优化和精度变化，不能全部归因于 AMX。

## 8. 视频手部重建（WiLoR）

**最终结果：端到端吞吐量为同轮原始 PyTorch CPU FP32 的 3.11×（提升约 211%）。** Xeon 6982P-C，32 个物理核，3 个视频共 9 帧、12 个手部实例，不含渲染和 OBJ 导出。检测手数和左右手顺序一致，二维网格投影相对原始 FP32 的最大偏移为 0.446 px。

最终配置包含五项优化：

1. WiLoR ViT 的 32 层 Transformer 使用 OpenVINO FP16（AMX）。
2. YOLO 跨帧合批，检测器保留 PyTorch FP32。
3. ViT 跨帧合并手部输入，在 MANO 和 RefineNet 前恢复原批次。
4. PyAV 使用 AUTO 模式、32 线程并行解码，保留原均匀采样和 JPEG 读写。
5. OpenCV FP64 整图高斯滤波替换 skimage，保留原裁剪和归一化。

**复现：** 应用 `08-wilor.patch`，按 `tools/benchmark/wilor.md` 准备环境、授权模型并定义 `run_wilor`。运行 `run_wilor inputs --inputs --rounds 6`，读取报告的 `ratios.combined.mapper`。每组预热一次，交错六轮，按耗时中位数比较。3.11× 是五项合计收益，不是 AMX 单项收益。

### 分阶段对照

默认测模块占比，`--render` 包含渲染和 OBJ 导出；`--compare --rounds 6` 对比 ViT 的 32 个 Transformer 层，`--batch --rounds 6` 测跨帧合批。后两项不含渲染和 OBJ。

仅改变 Transformer 后端与精度时，完整流程相对同轮 PyTorch FP32：

| 后端 | FP32 | BF16 | FP16 |
| --- | ---: | ---: | ---: |
| PyTorch | 1.000× | 1.014× | 1.010× |
| OpenVINO | 1.066× | 1.311× | 1.248× |

独立合批实验中，OV FP16 加 YOLO 与 ViT 联合合批为同轮 PyTorch FP32 的 **1.450×**，相对相同调度的 OV FP16 逐帧组提升 **11.3%**。
输入优化实验中，最终配置相对同轮联合合批为 2.111×，三段视频未观察到这两项输入优化带来的额外输出偏移。不同阶段不可直接相乘。

### 补充：未计入最终结果的方案

- **已测试，未采用：** `run_wilor detector --detector --rounds 6` 单独替换 YOLO 前向。OV BF16 检测阶段约 1.50×，但端到端收益波动较大。相对最终配置，BF16、FP16 的最大额外二维投影偏移分别为 7.372、12.930 px。
- **尚未验证：** 局部 ROI 滤波、免 JPEG 落盘和 MANO / RefineNet 低精度推理。边界处理、像素变化或数值舍入可能影响检测和重建。详见 [WiLoR 实验与后续方向](WILOR_ZH.md)。

## 9. 时序手部重建（HaWoR）

应用 `09-hawor.patch`，按 `tools/benchmark/hawor.md` 准备左右手 MANO 和官方权重。基线默认 CUDA，实验在调用 `inference` 时指定 CPU，不改生产 Mapper。先运行 `run_hawor profile --rounds 6`，再运行 `run_hawor matrix --compare --rounds 10`。

Xeon 6982P-C，32 物理核，单个视频前 16 帧，双手各 16 个有效帧，固定水平视场角 90°，不含预抽帧及标定。`combined` 为 **eval FP32 的 2.346×**，为仅适配 CPU 的原始训练态 FP32 的 **2.664×**。原模式含 Dropout，二者不可视为等价基线。

仅 ViT 改为 OpenVINO FP16，时序模块、MANO 和 YOLO 保持 FP32。相同输入处理下 OV FP16 对 OV FP32 主干为 3.445×、完整 Mapper 为 1.518×。组合组另含解码帧复用和 8 线程按序裁剪，不应全部归因于 AMX。相对 eval FP32 最大关节偏移 0.0002351（模型单位）。详见 [HaWoR 模块分布、精度与实验范围](HAWOR_ZH.md)。

## 10. 图像目标检测（YOLO11n，8 核）

YOLO11n 单独使用 CPU 0–7，不纳入前面的 32 核汇总。100 张同尺寸图片的端到端稳态吞吐量：原始 PyTorch FP32 逐张处理为 41.14 张/秒，批量 8 时 PyTorch FP16 Channels Last 为 124.02 张/秒，OpenVINO FP16 为 128.21 张/秒。后者相对原版的 **3.12×** 包含批量和后端等多项收益，不是 AMX 单项加速比。PyTorch FP16 Channels Last 批量 8 的独立 AMX 开关对照为 **1.42×**。

本分支已应用补丁，参见[测试指南](YOLO_APPLY_PATCH_ZH.md)、[优化报告](YOLO_CPU_REPORT_ZH.md)和[AMX 对照命令](../../tools/benchmark/image_detection_yolo_benchmark.md#amx-comparison)。

## 11. 图像标签生成（RAM++，32 核）

100 张图片组成一个样本，原始 PyTorch FP32 为 5.675 张/秒。批量 8 时，PyTorch FP16 为 15.265 张/秒，OpenVINO FP16 为 37.049 张/秒。后者相对原版的 **6.53×** 包含标签加权重构、批量、精度和后端变化。单独对照 OpenVINO FP16 批量 8，允许 AMX 时的吞吐量为限制到 AVX-512 FP16 时的 **4.25 倍**。

本分支已应用补丁，参见[测试指南](RAM_APPLY_PATCH_ZH.md)和[优化报告](RAM_CPU_REPORT_ZH.md)。单图样本请设置 `cpu_batch_size: 1`。

## 12. 文本问答生成（Doc2QA，32 核）

`enable_vllm: true` 时设置 `batch_size: 32` 和 `vllm_batch_size: 8` 或 `16`。vLLM CPU BF16 在 32 篇短文本上逐条、批量 8、批量 16 分别为 11.29、82.42、148.25 生成 token/s。相对逐条，文档吞吐提升至 7.30×、13.40×，属于批量收益。解析成功篇数分别为 31、31、30。参见[应用指南](DOC2QA_APPLY_PATCH_ZH.md)与[性能报告](DOC2QA_CPU_REPORT_ZH.md)。

