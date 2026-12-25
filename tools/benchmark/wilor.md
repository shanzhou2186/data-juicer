# WiLoR CPU experiments

Run from the Data-Juicer repository root in an isolated Linux Python 3.11 environment with Data-Juicer's
video dependencies installed. Only use trusted repositories, checkpoints and pickle files. Check the
[WiLoR](https://github.com/rolpotamias/WiLoR) and [MANO](https://mano.is.tue.mpg.de/license.html) terms
before running. Obtain MANO_RIGHT.pkl separately from the authorized MANO download. Do not redistribute it.

Tested with torch 2.8.0+cpu, torchvision 0.23.0+cpu, OpenVINO 2026.4.1, NumPy 1.26.4, datasets 3.6.0,
PyArrow 20.0.0, OpenCV 4.11.0.86, av 13.1.0, pytorch-lightning 2.2.5, timm 1.0.20, smplx 0.1.28,
chumpy 0.70, ultralytics 8.3.161, scikit-image 0.24.0, pyrender 0.1.45, pyglet 2.0.21, PyOpenGL 4.0.0,
trimesh 5.2.6, yacs, einops and the required WiLoR imports. Preinstall dependencies; the benchmark
skips the mapper package installer. The renderer is imported even when not saving overlays. Use a working EGL
implementation on headless hosts. Avoid installing a second CUDA-enabled torch through upstream requirements.

```bash
export ASSETS="$HOME/wilor-test/assets" WEIGHTS="$HOME/wilor-test/weights"
export MANO="$HOME/mano_v1_2/models/MANO_RIGHT.pkl"
mkdir -p "$ASSETS" "$WEIGHTS" outputs/wilor
git clone https://github.com/rolpotamias/WiLoR.git "$ASSETS/WiLoR"
git -C "$ASSETS/WiLoR" checkout --detach fcb911312a38fa8badd30d9656a167485d61b8f9
for file in detector.pt wilor_final.ckpt; do
  curl -fL "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/$file" -o "$WEIGHTS/$file"
done
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=32 PYOPENGL_PLATFORM=egl PYGLET_HEADLESS=true
run_wilor() {
  taskset -c 0-31 python -m tools.benchmark.wilor_benchmark \
    --assets "$ASSETS" --weights "$WEIGHTS" --mano "$MANO" \
    --videos tests/ops/data/video{12,13,15}.mp4 --frames 3 \
    --report "outputs/wilor/$1.json" "${@:2}"
}
run_wilor cpu
run_wilor render --render
run_wilor precision --compare --rounds 6
run_wilor batch --batch --rounds 6
run_wilor inputs --inputs --rounds 6
run_wilor detector --detector --rounds 6
```

Use new report names on reruns. Frame images, overlays and meshes are temporary. Use local videos with
distinct stems and at least one hand across the set. Profiles report average per-round shares in percent.
The matrices each warm up once and rotate modes; `ratios` compares median times against that run's
FP32 reference, except `yolo` timings use `serial` for `--batch` and `both` for `--inputs`.
`blocks` covers only the Transformer stack. `errors` compares warm-up outputs with FP32;
`batch_errors` uses unbatched OV FP16 for `--batch` and joint batching (`both`) for `--inputs`. Arrays are
mean, P95 and maximum Euclidean distances in the original units, not annotated accuracy. Correspondence
assumes unchanged detector order. The experimental batch path groups frames within videos and restores
the original per-frame batches before refinement. No production operator is changed.

`--inputs` keeps the FP32 and unbatched OV FP16 references. Starting from `both`, `decode` sets
PyAV threading to AUTO before decoding, using the PyTorch CPU thread count. `filter` replaces
WiLoR's anti-aliasing filter with OpenCV GaussianBlur (float64, replicated borders, same radius).
`combined` enables both. Sampling and JPEG output remain unchanged. Frame threading may increase
buffering; validate results for other codecs and resolutions. Use one benchmark worker.

`--detector` uses 1 to 16 frames per video. `combined` keeps the PyTorch FP32 detector and both
input optimizations. `det_fp32`, `det_bf16` and `det_fp16` replace only the detector forward with
OpenVINO CPU, keeping Ultralytics preprocessing and NMS. Warm-up compiles each observed input
shape per precision; use a small set of shapes to limit memory. For this matrix `yolo` ratios,
`batch_errors` and `box_errors` use `combined` as reference. Box errors are mean, P95 and maximum
absolute differences across xyxy coordinates in pixels. Mapper ratios still use original FP32.