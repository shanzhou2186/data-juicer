# RAM++ CPU image tagging

Use the original RAM++ Swin-L checkpoint and the RAM revision pinned in the Mapper.
Tested on Linux with Python 3.11, torch 2.8.0+cpu, torchvision 0.23.0+cpu,
transformers 4.37.2, datasets 3.6.0, huggingface-hub 0.36.0, timm 0.4.12,
fairscale 0.4.4 and optional openvino 2026.4.1. Cache bert-base-uncased for RAM initialization.

```yaml
process:
  - image_tagging_mapper:
      accelerator: cpu
      cpu_backend: openvino
      cpu_precision: fp16
      cpu_batch_size: 8
```

Omit CPU options to preserve the original path. With accelerator set to CPU only,
the baseline is sequential PyTorch FP32. Optimized backends: pytorch (autocast)
and openvino (CPU precision hint). Select fp32, fp16 or bf16. Backend alone defaults
to fp32; precision alone selects pytorch. Batch size defaults to 1. Only images in
one sample are grouped. Use 1 for single-image samples: Swin tracing captures the
batch dimension, so OpenVINO pads short batches and discards the extra predictions.
The optimized network uses batched matrix multiplication for label reweighting.
Thresholds, excluded labels and output ordering follow RAM++.

```bash
OMP_NUM_THREADS=32 CUDA_VISIBLE_DEVICES=-1 numactl -C 0-31 --membind=0 \
  python -m tools.benchmark.image_tagging_benchmark /path/to/images/*.jpg \
  --backend both --precision all --threads 32 --batch 8 --rounds 5 --report ram.json
```

Use a new report path. The original FP32 path always runs first. Select
`--baseline-only` or `--backend pytorch` / `--backend openvino` and `--precision fp16`
to narrow the comparison. Batch 1 and the specified batch are measured. Each run
creates a fresh sample with all paths. First pass excludes Mapper construction but
includes lazy initialization. After another warmup, throughput uses median wall time
from image loading through metadata creation. JSON includes the last round's ordered
tags, exact image count, mean per-image set Jaccard (both empty = 1), and aggregate
missing/extra tags relative to FP32. These are not ground-truth accuracy metrics.