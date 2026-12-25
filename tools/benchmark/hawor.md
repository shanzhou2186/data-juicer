# HaWoR CPU benchmark

Run from the Data-Juicer repository root in a dedicated environment. This benchmark does not
change the production mapper. Use only trusted checkpoints: the factory loads Lightning objects
with `weights_only=False`. Review the [HaWoR](https://github.com/ThunderVVV/HaWoR) and
[MANO](https://mano.is.tue.mpg.de/license.html) terms. Obtain both MANO files separately.

Tested with Python 3.11, CPU PyTorch 2.8.0, torchvision 0.23.0, OpenVINO 2026.4.1,
NumPy 1.26.4, OpenCV 4.11, datasets 3.6.0, PyArrow 20 and Data-Juicer baseline 09178e1e0.
Preinstall dependencies in the isolated environment; the benchmark skips automatic installation.

```bash
python -m pip install pytorch-lightning==2.6.0 omegaconf==2.3.0 lap==0.5.12 \
  ultralytics==8.3.161 smplx==0.1.28 chumpy==0.70 timm==1.0.20 \
  scikit-image==0.24.0 yacs einops
export ROOT="$PWD/outputs/hawor" MANO="$HOME/mano_v1_2/models"
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=32 YOLO_AUTOINSTALL=false
mkdir -p "$ROOT/assets" "$ROOT/weights"
git clone https://github.com/ThunderVVV/HaWoR.git "$ROOT/assets/HaWoR"
git -C "$ROOT/assets/HaWoR" checkout --detach 66c7d4108d58a716deccd192cb7645170cdc7bd7
url=https://huggingface.co/ThunderVVV/HaWoR/resolve/da6335f47f9806308992d5ae1002a4cc5f7252c2
for file in external/detector.pt hawor/checkpoints/hawor.ckpt hawor/model_config.yaml; do
  curl -fL "$url/$file" -o "$ROOT/weights/${file##*/}"
done
run_hawor() {
  taskset -c 0-31 python -m tools.benchmark.hawor_benchmark --root "$ROOT" --mano "$MANO" \
    --video tests/ops/data/video12.mp4 --report "$ROOT/$1.json" "${@:2}"
}
run_hawor profile --rounds 6
run_hawor matrix --compare --rounds 10
run_hawor tail --compare --frames 17 --rounds 1
```

Use new report names for reruns. The first 16 consecutive frames are written as JPEG before timing.
Horizontal FoV is fixed at 90 degrees for repeatability, not measured calibration. Inputs are paths,
not byte streams. The benchmark resets trackers between samples and passes CPU explicitly to
`HAWOR.inference`. Use one process with no concurrent mapper calls: patches are process-local.

`default` preserves the original training mode and can produce different outputs between runs.
`eval` is the deterministic FP32 reference for precision comparisons. One warm-up per mode precedes
rotating timed runs. `vs_default` compares median throughput to `default`; `ratios` and `vit` use
the first mode (default for profiles, eval for comparisons). `shares` in profile mode separates
stages; comparison mode times only the backbone and aggregates the rest. `errors` gives mean, P95
and maximum Euclidean distance between corresponding camera-space joints and eval FP32 in model
units. `reference` stores warm-up outputs, not ground truth. `repeat` records the maximum joint
distance from the same mode's warm-up. `kernels` lists OpenVINO runtime graph primitives.

Low precision applies only to the ViT, with FP32 features returned to the temporal layers.
`reuse` shares decoded frames within one sample. `parallel` adds eight ordered crop workers within
each 16-frame window. `combined` adds OpenVINO FP16 to `parallel`. The tail test exercises repeated
last-frame padding. No video extraction, calibration, model loading or compilation is timed.