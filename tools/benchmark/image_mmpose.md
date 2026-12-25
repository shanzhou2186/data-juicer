# Image MMPose CPU comparison

Base: `09178e1e0ac76cfbfe11232d66244e1ccc5add6f`. No other optimization patch is required.
The default mapper still prefers CUDA. For CPU, use `accelerator: cpu` and the MMDeploy
ONNX Runtime deployment config. To select OpenVINO, add `backend: openvino` and optionally
`precision: bf16` or `precision: f16` (default `f32`) and `inference_threads: 32`. The OpenVINO path still
requires ONNX Runtime for initial MMDeploy setup; only the inference wrapper is replaced.

Input: `images`, a list of image paths. Output: `__dj__meta__.pose_info`, one entry per
image. With top-down HRNet-W32 this is one full-frame box (score 1), 17 COCO names,
17 pairs of original-image pixel coordinates and 17 keypoint scores. There is no person
detector. Supply individual person crops for multi-person scenes.

## Independent options

- `backend: openvino` selects CPU execution of the same ONNX graph, defaulting to FP32.
- `cache_preprocessing: true` reuses the dataset metadata and transform pipeline per CPU
  model instance, with a fresh copy of metadata per image. It does not cache image pixels or
  predictions. Tested with MMDeploy 1.3.1 and the standard top-down `LoadImage`,
  `GetBBoxCenterScale`, `TopdownAffine`, `PackPoseInputs` pipeline. This path uses
  MMDeploy's private `_get_dataset_metainfo` helper and is version-sensitive.
- `inference_batch_size` defaults to 1. Values above 1 require OpenVINO and a single-input
  model supporting independent batched predictions. The graph is reshaped in memory. The
  final batch repeats its last image to fill the batch and discards padded outputs before
  decoding. Only images **within one sample** are grouped; use 1 for single-image samples
  or unsupported models. Test new models against their own single-image results first.

Example mapper options (supply the three model and deployment paths):

```yaml
image_mmpose_mapper:
  accelerator: cpu
  backend: openvino
  precision: f32
  inference_threads: 32
  cache_preprocessing: true
  inference_batch_size: 8
```

## Reproduction

Run from the patched repository root in a Data-Juicer environment. Tested on Linux with
Python 3.11, NumPy 1.26.4, PyTorch 2.1.0+cpu, torchvision 0.16.0+cpu, full MMCV 2.1.0
(matching CPU wheel), MMEngine 0.10.7, MMPose 1.3.2, MMDetection 3.3.0, MMDeploy 1.3.1,
OpenMIM 0.3.9, setuptools 75.8.0, ONNX 1.16.2, ONNX Runtime 1.31.1 and OpenVINO 2026.4.1.
Use the [official checkpoint](https://download.openmmlab.com/mmpose/v1/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w32_8xb64-210e_coco-256x192-81c58e40_20220909.pth)
as `hrnet.pth` (SHA256 `81c58e403a1ba13a741eb02ba790b5b78bff2a45a9390feebf875f43b8502c8f`).
Set `MMDEPLOY` to the MMDeploy v1.3.1 source directory and `IMAGES` to a JPEG/PNG directory.

```bash
export MODEL_CFG=$(python -c 'import mmpose, pathlib; print(pathlib.Path(mmpose.__file__).parent / ".mim/configs/body_2d_keypoint/topdown_heatmap/coco/td-hm_hrnet-w32_8xb64-210e_coco-256x192.py")')
python - <<'PY'
import os
import torch
from mmpose.apis import init_model
model = init_model(os.environ['MODEL_CFG'], 'hrnet.pth', device='cpu')
torch.onnx.export(model, torch.zeros(1, 3, 256, 192), 'end2end.onnx',
                  input_names=['input'], output_names=['output'], opset_version=11)
PY
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 0-31 \
  python -m tools.benchmark.image_mmpose_benchmark --images-dir "$IMAGES" \
  --model-config "$MODEL_CFG" --onnx-model end2end.onnx \
  --deploy-config "$MMDEPLOY/configs/mmpose/pose-detection_onnxruntime_static.py" \
  --output-dir outputs/mmpose-run
```

Use a new output directory. `report.json` contains relative throughput and differences;
each NPZ contains image paths, keypoint names, coordinates, scores and boxes.
The default matrix runs 26 cases. Use `--batch-sizes 1 8` for a smaller matrix.
The benchmark sets ORT intra-op and OpenVINO inference threads to the process affinity
size. The ORT thread override applies only during benchmark session creation.

## Reference results

Xeon 6982P-C, 32 physical cores, one worker, 100 pre-extracted case_001 JPEGs,
one sample containing all images. Median of three full passes after one warmup per case.
Includes image loading, preprocessing, inference, decoding and mapper metadata assignment;
excludes frame extraction, model initialization, compilation and result file writes.

Relative mapper throughput vs. uncached ORT CPU FP32 batch 1. Each pair is **cache off / on**.

| CPU backend | Batch 1 | Batch 4 | Batch 8 | Batch 16 |
| --- | ---: | ---: | ---: | ---: |
| ONNX Runtime FP32 | 1.00x / 1.35x | - | - | - |
| OpenVINO FP32 | 1.28x / 1.93x | 2.54x / 3.03x | 2.97x / 3.25x | 3.07x / 3.20x |
| OpenVINO BF16 | 1.48x / 2.43x | 3.47x / 4.36x | 4.58x / 5.28x | 5.29x / 5.67x |
| OpenVINO FP16 | 1.43x / 2.30x | 3.41x / 4.28x | 4.48x / 5.14x | 5.13x / 5.48x |

At fixed BF16 precision, batching alone (16 vs. 1, cache off) gave 3.57x. Caching added
63.8% at batch 1 but only 7.2% at batch 16 because batching already amortizes setup.
All variants matched the corresponding uncached batch-1 outputs at the same precision
and backend, including scores, boxes and image order. Differences below are vs. ORT.

| OpenVINO precision | Pixel displacement P95 / max | Absolute score delta P95 |
| --- | ---: | ---: |
| FP32 | 0 / 0 | 7.75e-7 |
| BF16 | 11.25 / 684.40 | 0.01042 |
| FP16 | 0 / 177.88 | 0.00141 |

On this host, all 293 convolution nodes in the compiled graphs selected AVX-512 FP32,
AMX BF16 and AMX FP16 primitives respectively.

All 1,700 FP32 coordinates matched the baseline. BF16 changed 186 points, with a maximum
displacement of 684.4 pixels (reference score 0.063). Among 1,258 points with reference
score >= 0.5, 107 changed, with maximum displacement 67.5 pixels. FP16 changed 38 points
(P99 11.25 pixels; maximum at reference score 0.127), including 17 of the higher-scoring
points (maximum 56.25 pixels). Both box arrays and box
scores matched. These are differences from ORT, not accuracy against ground truth. Precision
settings are OpenVINO inference hints, not a guarantee about every operation's precision.