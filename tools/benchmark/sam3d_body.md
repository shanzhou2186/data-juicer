# SAM 3D Body CPU benchmark

Run from the Data-Juicer repository root on Linux in an isolated, working Data-Juicer environment.
This benchmark does not change the production mapper. Use trusted local repositories and checkpoints only.
Obtain model access and review the upstream licenses before use. No model weights are distributed.

## Setup

Tested with Python 3.11, NumPy 1.26.4, datasets 3.6.0 and PyArrow 20.0.0. Install a C++ compiler and Python headers.
The following are additional dependencies, not a replacement for Data-Juicer's requirements:

```bash
python -m pip install torch==2.8.0+cpu torchvision==0.23.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install openvino==2026.4.1 scipy pyyaml ninja fvcore iopath hydra-core omegaconf \
  yacs einops timm==1.0.20 roma pyrootutils webdataset pytorch-lightning==2.2.5 torchmetrics==1.3.2 \
  cloudpickle pycocotools black tabulate termcolor
python -m pip install --no-build-isolation --no-deps 'git+https://github.com/facebookresearch/detectron2.git@a1ce2f9'
python -m pip install 'git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a'
git clone https://github.com/facebookresearch/sam-3d-body.git "$HOME/sam-3d-body"
git clone https://github.com/facebookresearch/dinov3.git "$HOME/dinov3"
git -C "$HOME/dinov3" checkout --detach 6876159a11b4df116f30f667f8c9888617df0751
```

Provide a local non-shallow SAM Git clone containing `b5c765a0d89d789985e186d396315e7590887b94`.
The script checks out that commit in a temporary local clone, adapts CUDA tensor placement and disables automatic
package installation. Supply the original model config and local DINOv3 hub directory. Only the separate OpenVINO
export model uses a temporary FP32 config to avoid rounding its weights to BF16 before conversion.

Prepare `$HOME/sam-weights` with the following files:

- `model.ckpt`, `model_config.yaml`, `assets/mhr_model.pt` from [SAM 3D Body DINOv3](https://huggingface.co/facebook/sam-3d-body-dinov3).
- [ViTDet-H model_final_f05665.pkl](https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl).
- [MoGe-2 ViT-L Normal](https://huggingface.co/microsoft/moge-2-vitl-normal) `model.pt` renamed to `moge.pt`
  (tested SHA-256 `280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01`).

## Run

Select one logical CPU per physical core using `lscpu -e=CPU,CORE,SOCKET`. Adjust the CPU list and thread count together.
Use an idle host and a new report path. The default mode is `baseline`; `all` includes seven configurations.

```bash
OMP_NUM_THREADS=32 taskset -c 0-31 python -m tools.benchmark.sam3d_body_benchmark \
  --sam-repo "$HOME/sam-3d-body" --dinov3 "$HOME/dinov3" --weights "$HOME/sam-weights" \
  --images tests/ops/data/img7.jpg tests/ops/data/img8.jpg --threads 32 --rounds 7 \
  --mode all --report outputs/sam3d/report.json
```

`baseline` is the sole reference: PyTorch CPU with the original precision settings (ViTDet-H FP32, MoGe-2
FP16 autocast, DINOv3 BF16). Keep `TRAIN.USE_FP16: true` and `TRAIN.FP16_TYPE: bfloat16` in the supplied config.
The CPU adapter casts inputs to FP32 at MoGe's explicitly FP32 output projections only.
`--mode fp32` compares the baseline with all-FP32 PyTorch CPU inference. It disables MoGe autocast and loads
DINOv3 directly from the original checkpoint in FP32 instead of upcasting BF16 weights. Neither mode needs OpenVINO.
`torch_fp16` uses PyTorch CPU FP16 autocast on all three backbones without OpenVINO.
`ov_fp32` runs all three backbones in OpenVINO FP32.
`encoder` replaces MoGe's encoder and SAM's DINOv3 with OpenVINO FP16. In all optimized modes MoGe's remaining
layers run outside autocast; throughput and output differences include this change.
`mixed` also replaces ViTDet-H's backbone with OpenVINO FP32; `fp16` uses OpenVINO FP16 for all three backbones.
Other stages stay in PyTorch. Each optimized mode includes a baseline. One warm-up per mode precedes rotating timed rounds.
The JSON contains relative throughput (ratio of medians for the full image list and each backbone), CPU affinity,
compiled kernels, detection counts and mean/P95/max deviations from baseline on warm-up outputs, not ground-truth errors.
`mapper_by_round` uses the median baseline time divided by each timed round's full image list time.
The two example images should yield `[1, 4]`. Each image is processed separately; people within it form a batch.
No-person-only inputs, count changes, non-finite outputs or recompilation during timing fail the run.
The in-memory cache holds ten static graphs. Group images by resolution and person count to bound memory and avoid eviction.