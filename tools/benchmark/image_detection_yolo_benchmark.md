# YOLO11n CPU benchmark

Base: `09178e1e0ac76cfbfe11232d66244e1ccc5add6f`. Use a Data-Juicer Python 3.11 environment
with CPU PyTorch 2.8.0, torchvision 0.23.0 and Ultralytics 8.3.161 (tested versions).
The default `yolo11n.pt` used here has SHA-256
`0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`.

## Mapper

```yaml
process:
  - image_detection_yolo_mapper:
      accelerator: cpu
      cpu_backend: pytorch
      cpu_precision: fp16
      cpu_batch_size: 8
```

    Change only `cpu_backend` to `openvino` to switch engines. Both support `fp32`,
    `fp16` and `bf16`. Setting only the backend selects FP32; setting only the precision
    selects PyTorch. Batch size defaults to 1. Only OpenVINO users need the optional package.

Omit all `cpu_*` settings for the original per-path FP32 CPU baseline. Without any
device or CPU options, the Mapper still prefers CUDA. `fp32`, `bf16` and `fp16` reuse
    decoded RGB images; reduced precision uses PyTorch autocast or an OpenVINO hint. Image decoding
can differ from the original path, especially for files with orientation metadata.
Only images of the same dimensions **within one sample** are grouped. Input order and
repeated image positions are retained in optimized modes. The original path collapses
duplicate paths. A dataset with one image per sample gets no batching benefit.

`cpu_channels_last` defaults to true for optimized PyTorch detection only. Set it to
false to benchmark the contiguous layout, or omit it for automatic backend selection
of the layout. When enabled it converts weights once after predictor setup and makes the standard
preprocessed NCHW tensor channels-last contiguous. Shape, pixel values, resizing,
normalization and NMS are unchanged. The layout conversion itself is timed for inputs.

## Reproduce

From the repository root, run the three-image smoke test, then a throughput test with
distinct paths to same-size images. Use a new report path for each run.

```bash
CUDA_VISIBLE_DEVICES=-1 python -m tools.benchmark.image_detection_yolo_benchmark \
  tests/ops/data/img1.png tests/ops/data/img2.jpg tests/ops/data/img3.jpg --conf 0.5 --rounds 1
CUDA_VISIBLE_DEVICES=-1 numactl -C 0-7 --membind=0 python -m tools.benchmark.image_detection_yolo_benchmark \
  /path/to/images/*.jpg --threads 8 --batch 8 --rounds 5 --precisions fp32 fp16 \
  --layouts contiguous channels_last --report yolo_cpu.json
```

Ultralytics 8.3.161 sets PyTorch CPU threads to at most eight during initialization.
The benchmark defaults to eight or the available CPU count, whichever is smaller.
For a 32-core comparison change both `-C 0-7` to `-C 0-31` and `--threads 8` to
`--threads 32`, and use another report name. Thread count alone does not bind cores.

The benchmark always runs the original CPU FP32 Mapper first. Use `--backend pytorch`
(default, channels-last), `--backend openvino` or `--backend both` with `--precision fp16`
for a single precision. `--openvino` is an alias for `--backend both`. `--layouts` applies
only to PyTorch. Without a precision option all three precisions run. Pass `--precisions` alone
at the end for baseline only, or `--precisions fp16` to compare FP16 batch 1 and batch N.
All paths form one sample. Each mode initializes its predictor, resets PyTorch threads,
warms up once, then measures fresh `process_single` calls including loading, preprocessing,
prediction, NMS and metadata creation. Dataset scheduling and model setup are excluded.
Throughput uses median elapsed time. The last run is compared with FP32 by greedy
one-to-one same-class matches per image at IoU >= 0.5. Mean IoU covers matches only;
missing and extra counts are relative to FP32, not ground-truth accuracy.

## Example results

Xeon 6982P-C, NUMA 0, 100 same-size images from one local sequence, five rounds,
640 input size, confidence 0.05, NMS IoU 0.5. These images are not distributed.

| Mode | Layout | 8 cores (images/s) | 32 cores (images/s) | Matched / 102 | Mean IoU |
| --- | --- | ---: | ---: | ---: | ---: |
| Original FP32 | contiguous | 41.98 | 53.01 | 102 | 1.00000 |
| FP32 batch 1 | contiguous | 41.35 | 51.73 | 102 | 1.00000 |
| FP32 batch 1 | channels_last | 57.96 | 60.37 | 102 | 1.00000 |
| FP32 batch 8 | contiguous | 79.51 | 108.93 | 102 | 1.00000 |
| FP32 batch 8 | channels_last | 96.36 | 141.68 | 102 | 1.00000 |
| FP16 batch 1 | contiguous | 40.98 | 43.33 | 102 | 0.99468 |
| FP16 batch 1 | channels_last | 60.30 | 61.70 | 102 | 0.99468 |
| FP16 batch 8 | contiguous | 92.76 | 117.98 | 102 | 0.99468 |
| FP16 batch 8 | channels_last | 126.28 | 148.16 | 102 | 0.99468 |

## OpenVINO comparison (8 cores)

Install the optional backend with `python -m pip install openvino==2026.4.1`.
For the Mapper, change `cpu_backend: pytorch` to `cpu_backend: openvino`.
Keep `cpu_precision: fp16` and `cpu_batch_size: 8`.
Use a PyTorch YOLO11n detection checkpoint. The first prediction converts the fused
network in memory and compiles it once per predictor with dynamic batch and spatial
dimensions. OpenVINO chooses internal layouts. Both backends use Ultralytics preprocessing,
NMS and coordinate scaling. OpenVINO uses a precision hint, not a guarantee for every op.
Its thread count is fixed at compilation; this comparison requires eight CPU threads.

```bash
OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=-1 numactl -C 0-7 --membind=0 \
  python -m tools.benchmark.image_detection_yolo_benchmark /path/to/images/*.jpg \
  --threads 8 --backend both --batch 8 --rounds 5 --report yolo_openvino.json
```

Same 100-image workload, five-round median. Original FP32: 41.14 images/s.
PyTorch uses channels-last for every row. Matching against the original FP32
output gave the same counts and rounded IoU at batch 1 and 8, with no extra boxes.

| Backend | Precision | Batch 1 (images/s) | Batch 8 (images/s) | Matched / 102 | Mean IoU |
| --- | --- | ---: | ---: | ---: | ---: |
| PyTorch | FP32 | 58.07 | 95.51 | 102 | 1.00000 |
| OpenVINO | FP32 | 68.24 | 98.26 | 102 | 1.00000 |
| PyTorch | BF16 | 60.50 | 125.84 | 100 | 0.96003 |
| OpenVINO | BF16 | 77.00 | 125.09 | 101 | 0.99284 |
| PyTorch | FP16 | 60.57 | 124.02 | 102 | 0.99468 |
| OpenVINO | FP16 | 76.94 | 128.21 | 102 | 0.99541 |

`first_pass_seconds` measures the first full `process_single` call, including lazy
setup and all images, not compilation alone. FP16 batch 8 took 0.90 s on PyTorch
and 3.38 s on OpenVINO on this first pass. Reuse the predictor for steady-state rates.
Separate PyTorch FP16 timing of the explicit channels-last operations measured
1.7-2.0 ms once for weights and 6.54 ms (batch 1) or 4.66 ms (batch 8) per 100
images for inputs. These numbers exclude internal framework reorders.

## AMX comparison

```bash
for isa in DEFAULT AVX512_CORE_FP16; do
  ONEDNN_MAX_CPU_ISA=$isa DNNL_MAX_CPU_ISA=$isa CUDA_VISIBLE_DEVICES=-1 \
    perf stat -e cycles:u,exe.amx_busy:u -- numactl -C 0-7 --membind=0 \
    python -m tools.benchmark.image_detection_yolo_benchmark /path/to/images/*.jpg \
      --threads 8 --batch 8 --rounds 5 --precisions fp16 --layouts channels_last --report "yolo_${isa}.json"
done
```

Separate 8-core runs with AMX allowed vs limited to AVX512 FP16: 57.78 vs 52.34
images/s at batch 1 and 121.81 vs 85.84 at batch 8. The ISA cap changes kernel
selection. Counters cover the entire process including FP32, setup and warmup.