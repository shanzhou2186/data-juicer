# SAM 3D Body：CPU 适配与 OpenVINO 实验

2026-12-23。`07-sam3d-body.patch` 在独立 benchmark 中调用 `image_sam_3d_body_mapper`。
以下配置仅适用于测试脚本，不是生产 Mapper 新增的参数。运行命令见 [AMX 使用说明](AMX_USAGE.md) 第 7 节。

## 输入、输出与批处理

入口：[ImageSAM3DBodyMapper](../../data_juicer/ops/mapper/image_sam_3d_body_mapper.py)，
模型工厂：[prepare_sam_3d_body_model](../../data_juicer/utils/model_utils.py)。输入样例：

```json
{"images": ["tests/ops/data/img7.jpg", "tests/ops/data/img8.jpg"], "__dj__meta__": {}}
```

输出写回 `__dj__meta__.sam_3d_body_data`，结构为 `[图片][人体][字段名]`。示例中外层长度为 2，
两张图分别返回 1 和 4 个人体字典。无图片返回空列表；图片中无人时该图对应空列表。
目标字段已存在时会跳过推理，因此每轮测试均新建元数据。

**支持单图多人批处理，不支持跨图片合批。** Mapper 按图片逐张执行。每张图检测和估计相机内参各一次
（未检测到人则提前返回）。N 个人体按身体、左手、右手分别做三次主干前向，实测输入为
`[N, 3, 512, 512]`，N 为 1 或 4。四人图不是四张图的 batch，也不是四个 worker。

| 每人输出字段 | 形状或类型 |
| --- | --- |
| `bbox`、`lhand_bbox`、`rhand_bbox` | 各 `(4,)`，图像中的边界框 |
| `focal_length`、`mask` | 焦距标量；默认无掩码，为 `None` |
| `pred_keypoints_2d`、`pred_keypoints_3d` | `(70, 2)`、`(70, 3)` |
| `pred_vertices`、`pred_joint_coords`、`pred_global_rots` | `(18439, 3)`、`(127, 3)`、`(127, 3, 3)` |
| `global_rot`、`pred_cam_t` | 各 `(3,)` |
| `body_pose_params`、`hand_pose_params`、`pred_pose_raw` | `(133,)`、`(108,)`、`(266,)` |
| `expr_params`、`scale_params`、`shape_params` | `(72,)`、`(28,)`、`(45,)` |
| `mhr_model_params` | 本次 Meta 版本额外返回的 MHR 参数 |

[原测试](../../tests/ops/mapper/test_image_sam_3d_body_mapper.py)列出 18 个字段，本次实际返回 19 个，未删除额外字段。
下述性能对照计量 `process_single`，不含 `Dataset.map` 的 Arrow 写入和回读。

## 原始路径与 CPU 改动

默认 `_accelerator="cuda"`，`detector_name="vitdet"`，`bbox_thresh=0.8`，`fov_name="moge2"`。
默认 `use_mask=False`、`segmentor_path=""`，不加载 SAM2，也不生成可视化。即使框架选择 CPU，
原版上游仍会强制转 CUDA，不能仅靠设备参数在纯 CPU 环境完成推理。

**唯一基准是保留模型默认精度的 PyTorch CPU 路径**：ViTDet-H FP32、MoGe-2 FP16 自动混合精度、DINOv3 BF16。
使用官方原始配置，不手动关闭 `TRAIN.USE_FP16`。对 MoGe 明确要求 FP32 的输出投影，仅在进入卷积前将输入转回 FP32。

`fp32` 是独立对照，不重新归一化。它关闭 MoGe 自动混合精度，直接从原始 checkpoint 加载 FP32 的 DINOv3，
避免把已经舍入的 BF16 权重转回 FP32。下表描述主要计算精度，不表示每个算子和中间张量都使用同一类型。

| 模块 | PyTorch CPU 默认精度（`baseline`） | PyTorch CPU 全 FP32（`fp32`） |
| --- | --- | --- |
| ViTDet-H 主干和检测头 | FP32 | FP32 |
| MoGe-2 编码器 | FP16 自动混合精度 | FP32 |
| MoGe-2 Neck | FP16 自动混合精度 | FP32 |
| MoGe-2 预测头 | FP16 和 FP32 混合，指定的输出投影为 FP32 | FP32 |
| DINOv3（身体、左手、右手共享） | BF16，解码前转回 FP32 | FP32 |
| 身体解码器、手部解码器 | FP32 | FP32 |
| MHR 人体模型 | FP32 | FP32 |

### 模型流程与耗时占比

每个框对应下方占比表的一行，百分比是该阶段占默认精度 CPU Mapper 的耗时比例。

```mermaid
flowchart TD
   readImg["读取图片 · 0.06%<br/>解码原图"]
   detect["ViTDet-H · 49.34%<br/>检测人体，筛选并排序人体框"]
   crop["裁剪与组批 · 0.08%<br/>按人体框裁剪，同图多人组成一批"]
   camera["MoGe-2 ViT-L Normal · 15.56%<br/>从原图估计相机内参"]
   subgraph sam["SAM 3D Body"]
      body["身体分支 · 10.68%<br/>DINOv3 + 解码器 + MHR：估计身体姿态和双手位置"]
      leftHand["左手分支 · 10.82%<br/>DINOv3 + 解码器 + MHR：估计左手姿态"]
      rightHand["右手分支 · 10.84%<br/>DINOv3 + 解码器 + MHR：估计右手姿态"]
      merge["分支外处理与融合 · 2.59%<br/>准备手部输入，融合姿态，用 MHR 恢复最终网格"]
      body --> leftHand --> rightHand --> merge
   end
   writeMeta["其他处理与写回 · 0.01%<br/>将每个人的关键点、网格和姿态写入元数据"]
   readImg --> detect --> crop --> camera --> body
   merge --> writeMeta
```

箭头表示调用顺序。左右手均使用身体分支给出的手框，依次运行，并不把左手预测作为右手输入。
2.59% 汇总了分支之间的准备工作和最后的融合。三个分支共用 DINOv3 ViT-H/16+，其耗时已包含在各自框内。
检测器为 Detectron2 Cascade Mask R-CNN，实测主干输入为 `[1, 3, 1024, 1024]`，没有手工提供框或内参。

Meta `sam-3d-body` 实验版本：`b5c765a0d89d789985e186d396315e7590887b94`。下表是上游临时副本的行替换数，
**不包括** OpenVINO 适配器、依赖准备、性能计时、负载监控和数值比较脚本。

| 文件（相对上游或权重目录） | 替换行数 | 用途 |
| --- | ---: | --- |
| `sam_3d_body/sam_3d_body_estimator.py` | 1 | 输入 batch 跟随估计器设备 |
| `sam_3d_body/models/meta_arch/sam3d_body.py` | 7 | 射线网格、左右手 batch 和两组关节索引跟随实际张量设备 |
| `sam_3d_body/models/backbones/dinov3.py` | 2 | 临时使用本地 DINOv3 源码，非 CPU 算法要求 |

核心 CPU 适配为 8 行 Python 设备修改，无需修改 CUDA 内核。另用 PyTorch 2.8.0+cpu、torchvision 0.23.0+cpu
编译 Detectron2 `a1ce2f9` 的 CPU 扩展。数据集回读使用 `datasets 3.6.0` 和 PyArrow 20。
实验使用预装的隔离依赖，跳过 Mapper 自动装包逻辑；没有跳过实际检测、相机估计或身体和手部推理。

## 默认精度 CPU 基准占比

单独的阶段计时实验：各图预热一次、测三轮，按累计耗时计算占比。下表按调用阶段互斥统计，
分支包含其内部的 DINOv3、解码器和 MHR。四舍五入可能使合计与 100% 略有差异。

| 阶段 | 综合占比 |
| --- | ---: |
| 读取图片 | 0.06% |
| ViTDet-H 检测（含前后处理） | 49.34% |
| 人体裁剪及 batch 构造 | 0.08% |
| MoGe-2 相机内参估计 | 15.56% |
| SAM 身体分支 | 10.68% |
| SAM 左手分支 | 10.82% |
| SAM 右手分支 | 10.84% |
| 分支外的手部准备、融合和最终恢复 | 2.59% |
| 其他处理和结果写回 | 0.01% |

换成按模块统计，SAM 部分约占完整 Mapper 的 34.94%，其中 DINOv3 占 24.95%、解码器（扣除 MHR）占 4.06%、
MHR 占 4.81%、其他计算约占 1.12%。这些值已计入上表，不能再相加。

## 优化与复测

在进程内替换三个主干的 `forward`，用 TorchScript 跟踪、OpenVINO 2026.4.1 转换并在 CPU 上编译。
按模型、精度、输入形状和其他调用参数复用编译图，保留特征字典、双张量或单张量接口。
`torch_fp16` 只对三个主干启用 PyTorch CPU FP16 autocast；`ov_fp32` 则将三个主干全部编译为 OV FP32。
除默认组外，MoGe 编码器之外的部分关闭自动混合精度，DINOv3 从原始权重以 FP32 加载，避免先舍入到 BF16。
检测头、SAM 解码和 MHR 保留 PyTorch FP32。新分辨率或新人数可能触发重新编译。

Xeon 6982P-C，单进程，`taskset -c 0-31`、`OMP_NUM_THREADS=32`，OpenVINO 32 线程、单流、关闭内部绑核。
每组预热一轮，七组轮换顺序测七轮，每组在每个顺序位置各出现一次。按两图总耗时的中位数比较吞吐量。
各组七轮综合吞吐量的变异系数为 0.34% 至 1.22%。独立监控未发现线程越界，正式计时期间每次测量的同核其他负载平均低于 0.1 个等效核。
对照只覆盖 `img7.jpg` 和 `img8.jpg`，不含初始化、转换、编译和 Arrow 序列化。

| 配置 | ViTDet-H 主干 | MoGe-2 编码器 | DINOv3（身体及双手） | 综合吞吐量 |
| --- | ---: | ---: | ---: | ---: |
| PyTorch CPU 默认精度（`baseline`） | 1.000× | 1.000× | 1.000× | 1.000× |
| PyTorch CPU 全 FP32（`fp32`） | 1.001× | 0.472× | 0.421× | 0.713× |
| 三主干均为 PyTorch FP16（`torch_fp16`） | 1.779× | 1.000× | 0.838× | 1.091× |
| 三主干均为 OV FP32（`ov_fp32`） | 1.369× | 0.405× | 0.468× | 0.783× |
| PyTorch FP32 检测主干，其余主干 OV FP16（`encoder`） | 0.999× | 1.180× | 1.235× | 1.076× |
| OV FP32 检测主干，其余主干 OV FP16（`mixed`） | 1.374× | 1.176× | 1.232× | **1.184×** |
| 三主干均为 OV FP16（`fp16`） | 4.425× | 1.178× | 1.230× | **1.440×** |

每列相对于默认精度 CPU 的对应部分归一化。前三列只计主干，不是整个检测、相机估计或人体分支的加速比。

### AMX FP16 与 FP32 的模块对比

以下用同轮未舍入的吞吐量相除。前两行固定后端，后两行固定主干精度；大于 1 表示分子配置更快。

| 吞吐量之比 | ViTDet-H 主干 | MoGe-2 编码器 | DINOv3 | 完整 Mapper |
| --- | ---: | ---: | ---: | ---: |
| PyTorch FP16 / PyTorch FP32 | 1.777× | 2.119× | 1.990× | **1.531×** |
| OV FP16 / OV FP32 | 3.233× | 2.907× | 2.629× | **1.838×** |
| OV FP32 / PyTorch FP32 | 1.367× | 0.859× | 1.111× | 1.098× |
| OV FP16 / PyTorch FP16 | 2.487× | 1.178× | 1.468× | 1.319× |

从 FP32 切到 FP16，PyTorch 和 OV 的完整 Mapper 吞吐量分别提升 **53.1%** 和 **83.8%**。
OV 的最大提升来自 ViTDet-H。相同 FP32 精度下，OV 的 MoGe-2 编码器比 PyTorch 慢 14.1%，但完整 Mapper 快 9.8%。

OV 的五张 FP16 静态图都包含 AMX FP16 内核，五张 FP32 图都未出现 AMX FP16 内核。
PyTorch 使用 autocast，并非每个算子都使用 FP16。未做同精度关闭 AMX 的对照，不能把精度切换的全部收益归因于 AMX。

## 输出差异与选择

使用同次预热输出，按人体框最小距离匹配，比较 5 人共 350 个 2D 关键点与默认精度 CPU 基准的欧氏距离，单位为像素。
每组均检出 1 人和 4 人，数值均有限。以下不是相对真实标注的精度，也不代表 CUDA 一致性。

| 配置 | 框坐标最大绝对偏移 | 关键点平均偏移 | P95 | 最大偏移 |
| --- | ---: | ---: | ---: | ---: |
| PyTorch CPU 全 FP32 | 0 | 2.800 | 11.907 | 18.034 |
| 三主干均为 PyTorch FP16 | 0.704880 | 0.895 | 2.200 | 4.097 |
| 三主干均为 OV FP32 | 0.000122 | 2.799 | 11.906 | 18.034 |
| PyTorch FP32 检测器，其余 OV FP16 | 0 | 3.380 | 14.900 | 21.682 |
| OV FP32 检测器，其余 OV FP16 | 0.000122 | 3.364 | 14.900 | 21.682 |
| 全部 OV FP16 | 0.704468 | 1.289 | 4.294 | 7.350 |

## 补充说明：为什么测试混合组？

**PyTorch 默认基准和 OpenVINO（OV）混合组都使用多种精度，但组合不同。** 增设 OV 混合组，是为了把
更换检测主干的后端和降低检测主干精度分开比较。混合精度不等于混用两个后端。

ViTDet-H 是第一步。它给出的框决定后续从哪里裁剪、如何缩放人体。即使框坐标只变动不到 1 像素，
重采样后的图像也可能发生变化，进而影响身体姿态、手部位置和最终关键点。仅看检测人数相同，无法判断下游结果是否接近。

| 测试组 | ViTDet-H 主干 | MoGe-2 编码器和 DINOv3 |
| --- | --- | --- |
| PyTorch 默认基准（`baseline`） | PyTorch FP32 | MoGe-2 FP16 自动混合精度，DINOv3 BF16 |
| OV 混合精度组（`mixed`） | OV FP32 | OV FP16 |
| 跨后端对照组（`encoder`） | PyTorch FP32 | OV FP16 |

固定 MoGe-2 编码器和 DINOv3 为 OV FP16 后，从 `encoder` 到 `mixed` 只更换检测主干后端，
综合吞吐量提高约 10.0%，最大关键点偏移基本相同。从 `mixed` 到 `fp16` 只改变检测主干精度。
本次两张图中，`fp16` 的检测框偏移更大，最终关键点却更接近默认精度基准。
框偏移与关键点偏移并不一定同向，不能据此推断哪组更接近真实姿态。



