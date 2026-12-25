"""Run four CPU backends sequentially at 8, 16 and 32 physical cores."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tools.benchmark.deepcalib_benchmark import select_cpus


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-cache", type=Path, default=Path("outputs/deepcalib_case001_frames_100"))
    parser.add_argument("--weights", type=Path, default=Path("outputs/moge_models/model.pt"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.weights.is_file() or not (args.frame_cache / "manifest.json").is_file():
        parser.error("Existing original weights and fixed frame manifest are required.")
    if args.output_dir.exists():
        parser.error("--output-dir must be new.")
    args.output_dir.mkdir(parents=True)
    root = args.output_dir.resolve()
    rows = []
    reference_hashes = None
    for cores in (8, 16, 32):
        cpus = select_cpus(cores)
        allowed = set(cpus)
        baseline = None
        for backend, precision in (("torch", "f32"), ("torch", "bf16"), ("openvino", "f32"), ("openvino", "bf16")):
            name = f"{backend}_{precision}_{cores}"
            directory = root / name
            command = [
                sys.executable, "-m", "tools.benchmark.moge_benchmark",
                "--frame-cache", str(args.frame_cache.resolve()), "--weights", str(args.weights.resolve()),
                "--output-dir", str(directory), "--backend", backend, "--precision", precision,
                "--cores", str(cores), "--batch-size", "8", "--warmup", "1", "--repeats", "3",
            ]
            env = os.environ.copy()
            for key in ("ONEDNN_VERBOSE", "DNNL_VERBOSE", "ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA"):
                env.pop(key, None)
            print(f"START {name} CPUs={cpus}", flush=True)
            violations = []
            samples = 0
            with (root / f"{name}.log").open("x") as stream:
                process = subprocess.Popen(
                    command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                    preexec_fn=lambda: os.sched_setaffinity(0, allowed),
                )
                while process.poll() is None:
                    for task in Path(f"/proc/{process.pid}/task").glob("[0-9]*"):
                        try:
                            mask = os.sched_getaffinity(int(task.name))
                        except ProcessLookupError:
                            continue
                        samples += 1
                        if not mask.issubset(allowed):
                            violations.append({"thread": task.name, "mask": sorted(mask)})
                    time.sleep(0.5)
            audit = {"returncode": process.returncode, "interval_seconds": 0.5,
                     "sampled_thread_masks": samples, "violations": violations, "command": command}
            (root / f"{name}_affinity.json").write_text(json.dumps(audit, indent=2))
            if process.returncode != 0 or violations:
                raise RuntimeError(f"{name} failed: inspect its log and affinity audit.")
            report = json.loads((directory / "report.json").read_text())
            hashes = (report["weights_sha256"], report["frames_sha256"])
            if reference_hashes is None:
                reference_hashes = hashes
            if (hashes != reference_hashes or report["frames"] != 100 or report["cpu_affinity"] != cpus
                    or report["diagnostic_only"] or report["profiling_enabled"]):
                raise RuntimeError("Comparison inputs or benchmark configuration differ.")
            if baseline is None:
                baseline = report["median_seconds"]
            row = {key: report[key] for key in (
                "backend", "precision", "physical_cores", "median_seconds", "frames_per_second",
                "amortized_ms_per_frame",
            )}
            row["speedup_vs_same_core_torch_f32"] = baseline / report["median_seconds"]
            row["report"] = str((directory / "report.json").relative_to(root))
            rows.append(row)
            with (root / "performance.csv").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(rows)
            print(f"PASS {name}: {row['median_seconds']:.6f}s, {row['frames_per_second']:.3f} frames/s", flush=True)
    print("ALL TWELVE COMPARISONS PASSED.", flush=True)


if __name__ == "__main__":
    main()
