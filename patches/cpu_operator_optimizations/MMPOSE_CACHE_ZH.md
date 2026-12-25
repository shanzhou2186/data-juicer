# MMPose CPU 预处理缓存：实现与实测

对应 [06-mmpose.patch](06-mmpose.patch)，基线 `09178e1e0ac76cfbfe11232d66244e1ccc5add6f`。下文源码链接指向本地实验工作树。应用补丁后，可在仓库根目录按相同的 `data_juicer/` 和 `tools/` 路径查找。

**缓存的是如何处理图片的配置，不是处理过的图片。** 同一个模型实例复用变换对象和数据集元信息模板。即使每张图都不相同，也可以受益。只打开缓存，不换推理后端、不改变精度、不合批，本次 ONNX Runtime CPU 吞吐量提高了 **35.2%**。

## 1. 涉及的文件

| 文件与入口 | 作用 | 本次是否修改 |
| --- | --- | --- |
| [image_mmpose_mapper.py：参数](../mmpose-exp/data_juicer/ops/mapper/image_mmpose_mapper.py#L44)、[初始化](../mmpose-exp/data_juicer/ops/mapper/image_mmpose_mapper.py#L85)、[推理分支](../mmpose-exp/data_juicer/ops/mapper/image_mmpose_mapper.py#L192) | 暴露开关，校验设备，选择输入准备路径，写回预测 | 是 |
| [mmpose_openvino.py：CachedPoseInputs](../mmpose-exp/data_juicer/ops/common/mmpose_openvino.py#L8)、[prepare_cpu_pose](../mmpose-exp/data_juicer/ops/common/mmpose_openvino.py#L83) | 构建缓存，逐图准备输入，将缓存绑定到模型 | 是，新增文件 |
| [model_utils.py：MMLabModel](../mmpose-exp/data_juicer/utils/model_utils.py#L1818)、[get_model](../mmpose-exp/data_juicer/utils/model_utils.py#L2311) | 原始输入准备入口和进程内模型缓存 | 否，复用 |
| [image_mmpose_benchmark.py：测量](../mmpose-exp/tools/benchmark/image_mmpose_benchmark.py#L15)、[实验矩阵](../mmpose-exp/tools/benchmark/image_mmpose_benchmark.py#L72) | 控制变量，核对推理调用次数和输出 | 是，实验脚本 |
| [image_mmpose.md](../mmpose-exp/tools/benchmark/image_mmpose.md) | 环境、权重、ONNX 导出、运行命令和完整结果 | 是，英文说明 |

只涉及两个生产文件。没有修改 MMDeploy、MMPose、模型权重或磁盘上的 ONNX 文件。缓存不依赖 AMX，也不要求模型支持多图推理。

## 2. 原始路径为什么慢

在默认单图路径中，Mapper 对每张图调用 `model(img)`。Data-Juicer 的 `MMLabModel.__call__` 先调用 `task_processor.create_input()`，再执行 `self.model.test_step(model_inputs)`。

MMDeploy 1.3.1 的 [PoseDetection.create_input](https://github.com/open-mmlab/mmdeploy/blob/v1.3.1/mmdeploy/codebase/mmpose/deploy/pose_detection.py) 每次调用都会执行两项与当前图片像素无关的工作：

```python
test_pipeline = [TRANSFORMS.build(c) for c in cfg.test_dataloader.dataset.pipeline]
test_pipeline = Compose(test_pipeline)
meta_data = _get_dataset_metainfo(self.model_cfg)
```

第一项根据配置查注册表、创建变换对象并组合成处理流程。第二项根据数据集类型查找类，调用 `_load_metainfo()`。本次 COCO 配置使用 `from_file`，MMPose 的 [parse_pose_metainfo](https://github.com/open-mmlab/mmpose/blob/v1.3.2/mmpose/datasets/datasets/utils.py) 会加载配置并构建关键点编号、名称、左右翻转关系、骨架连线和 `sigmas` 等数据结构。即使文件已在操作系统页缓存中，Python 解析和对象构造仍有开销。

在此前 OpenVINO BF16、batch 1 的分段测量中，`create_input()` 约占整体的 **53.5%**。其中 `_get_dataset_metainfo()` 和 `TRANSFORMS.build()` 分别占整体的 **37.12%** 和 **1.48%**。它们包含在 53.5% 内，不能重复相加。占比也不是实际加速比，缓存后仍要复制模板、处理像素和组装数据。

## 3. 缓存怎么实现

### 3.1 创建时机和生命周期

Mapper 先用 `prepare_model("mmlab", ...)` 得到原始工厂，再用 `partial` 包装 `prepare_cpu_pose`。首次 `get_model()` 未命中进程内 `MODEL_ZOO` 时才调用工厂。关键代码如下：

```python
model = factory(device=device)
if precision:
    model.model.wrapper = OpenVINOPoseWrapper(model_path, model.model.output_names, precision, threads, batch_size)
if cache:
    model.cached_inputs = CachedPoseInputs(model.task_processor)
return model
```

两个 `if` 相互独立。仅开启缓存时，`precision` 为 `None`，不会创建 OpenVINO 推理模块。每个模型实例持有自己的 `cached_inputs`；同一进程再次取到该实例时会复用它。不同 worker 不共享缓存；模型销毁后缓存随之释放。修改配置文件不会自动刷新已有实例，需重新建模。

### 3.2 只构造一次的部分

`CachedPoseInputs.__init__` 先核对模型类型和四个变换的顺序，再保存两个成员：

```python
self.pipeline = Compose([TRANSFORMS.build(step) for step in pipeline])
self.metadata = _get_dataset_metainfo(cfg)
```

`self.pipeline` 保存可重复执行的变换对象，不保存变换结果。`self.metadata` 保存数据集描述模板，不包含当前图片的预测。当前支持 `TopdownPoseEstimator` 和以下标准流程：

| 变换 | 每张图仍然执行的操作 |
| --- | --- |
| `LoadImage` | 接收由 `mmcv.imread` 解码的图像及路径信息 |
| `GetBBoxCenterScale` | 从本图的整图框计算中心和缩放范围 |
| `TopdownAffine` | 按模型要求执行仿射变换，本次为宽 192、高 256 |
| `PackPoseInputs` | 将像素和本图元信息打包为张量与数据样本 |

### 3.3 每张图仍然独立处理

开启缓存时，Mapper 调用 `model.cached_inputs(model, group)`，绕过 MMDeploy 原有的 `create_input()`，并不是给该函数加了全局缓存。下面是 `CachedPoseInputs.__call__` 的核心片段：

```python
batch = {"inputs": [], "data_samples": []}
for image in images:
    pixels = mmcv.imread(image) if isinstance(image, str) else image
    height, width = pixels.shape[:2]
    data = dict(img=pixels, img_path=image if isinstance(image, str) else "",
                bbox=np.array([[0, 0, width, height]]), bbox_score=np.array([1]))
    data.update(deepcopy(self.metadata))
    item = self.pipeline(data)
    batch["inputs"].append(item["inputs"])
    batch["data_samples"].append(item["data_samples"])
with torch.no_grad():
    return model.model.test_step(batch)
```

`deepcopy` 使不同图片不共享模板中可变的列表、字典和 NumPy 数组，避免某张图的变换原地修改下一张图的输入。它有成本，但不需要重新读配置并解析。每次仍会创建本图的框、张量和数据样本，继续通过同一 `test_step()` 完成归一化、推理、热图解码与坐标还原。

**还有两处容易混淆的逻辑：**

- Mapper 的 [dataset_meta_from_config](../mmpose-exp/data_juicer/ops/mapper/image_mmpose_mapper.py#L200) 仍然每个样本调用一次，用于生成输出字段 `keypoint_names`。本次优化的是 MMDeploy 输入侧的重复工作，不是所有元信息读取。
- 如果样本已有 `__dj__meta__.pose_info`，Mapper 原本就会直接返回。这与预处理缓存无关。benchmark 每轮创建空元数据，确保真的运行推理。

## 4. 如何单独启用

下面仅开启缓存。路径替换为本机实际文件；使用与 ONNX 对应的模型配置和 MMDeploy 部署配置。

```yaml
process:
  - image_mmpose_mapper:
      model_cfg: /path/to/td-hm_hrnet-w32_8xb64-210e_coco-256x192.py
      deploy_cfg: /path/to/pose-detection_onnxruntime_static.py
      model_files: /path/to/end2end.onnx
      accelerator: cpu
      backend: mmdeploy
      cache_preprocessing: true
      inference_batch_size: 1
```

把 `cache_preprocessing` 改为 `false` 即可做对照。若同时使用 OpenVINO，改为 `backend: openvino`，可指定 `precision: f32`、`bf16` 或 `f16`。批量只对 OpenVINO 开放，默认 1。缓存默认关闭，原有 GPU 配置不需要改动。

## 5. 缓存带来多少收益

测试使用 Xeon 6982P-C、32 个物理核心、1 个 worker、HRNet-W32 COCO、同一个样本中的 100 张 JPEG。每组完整预热一轮，再测三轮取中位数。不计模型初始化、编译和结果文件写入。下表中两个吞吐量列均相对未缓存的 ORT CPU FP32 单张路径；最后一列只比较同一行的缓存开关，使用未舍入数据计算。

| 后端 | Batch | 关闭缓存 | 开启缓存 | 缓存额外增益 |
| --- | ---: | ---: | ---: | ---: |
| ORT FP32 | 1 | 1.00× | 1.35× | 35.2% |
| OpenVINO FP32 | 1 | 1.28× | 1.93× | 50.4% |
| OpenVINO BF16 | 1 | 1.48× | 2.43× | 63.8% |
| OpenVINO FP16 | 1 | 1.43× | 2.30× | 60.9% |
| OpenVINO BF16 | 4 | 3.47× | 4.36× | 25.6% |
| OpenVINO BF16 | 8 | 4.58× | 5.28× | 15.1% |
| OpenVINO BF16 | 16 | 5.29× | 5.67× | 7.2% |

**为什么 batch 越大，缓存的边际收益越小？** 以一次处理 100 张图为例，未缓存时，batch 1 会调用 100 次 `create_input()`，batch 16 只调用 7 次。打开缓存后，变换和输入元信息模板只在该模型初始化时构造一次。批量本身已经减少了重复构造，因此两项收益不能简单相乘。5.67× 是后端、精度、批量和缓存的组合结果，不是缓存单项收益。

## 6. 验证和限制

- [26 组实测报告](../../outputs/mmpose_matrix_20261222/report.json) 中，`relative_throughput` 以 ORT 单张未缓存为基准；`relative_to_single` 以相同后端、相同精度的未缓存单张为基准。要单独计算缓存增益，用同批量的开启值除以关闭值，再减 1。
- 本次所有配置的 `identical_to_single` 均为 `true`。另核对了 NPZ 中的图片顺序、关键点名称、坐标、分数和框。仅说明在这组输入上缓存和批量没有引入额外差异，不代表 BF16、FP16 与 FP32 相同，也不是标注精度评估。
- 当前仅支持显式 CPU、单个 ONNX 文件、上述标准 top-down 流程。使用 MMDeploy 1.3.1 的私有函数 `_get_dataset_metainfo`，并在本地重建部分输入组装逻辑。升级 MMDeploy 或切换自定义变换时，应先与关闭缓存的输出逐图比对。
- 本次不是 100 条单图样本。若业务是一条样本一张图片，批量不会跨样本合并，而且每样本获取关键点名称的开销会更显著。应按实际样本结构复测，不能直接套用表中的加速比。