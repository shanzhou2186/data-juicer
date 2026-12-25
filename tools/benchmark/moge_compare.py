"""Summarize twelve MoGe runs, including relative calibration and geometry changes."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare_geometry(reference, candidate, keys):
    depth_relative_sum = 0.0
    points_relative_sum = 0.0
    common_count = 0
    union_count = 0
    equal_count = 0
    pixel_count = 0
    frames_without_common = 0
    for left, right in zip(reference, candidate):
        if len(left[keys.mask]) != len(right[keys.mask]):
            raise ValueError("Geometry frame counts differ.")
        for index in range(len(left[keys.mask])):
            a_mask = np.load(left[keys.mask][index]).astype(bool)
            b_mask = np.load(right[keys.mask][index]).astype(bool)
            if a_mask.shape != b_mask.shape:
                raise ValueError("Geometry image shapes differ.")
            common = a_mask & b_mask
            union_count += int((a_mask | b_mask).sum())
            equal_count += int((a_mask == b_mask).sum())
            pixel_count += a_mask.size
            valid = int(common.sum())
            common_count += valid
            if valid == 0:
                frames_without_common += 1
                continue
            a_depth = np.load(left[keys.depth][index], mmap_mode="r")[common].astype(np.float64)
            b_depth = np.load(right[keys.depth][index], mmap_mode="r")[common].astype(np.float64)
            if not (a_depth > 0).all():
                raise ValueError("Reference valid depths must be positive.")
            depth_relative_sum += float((np.abs(a_depth - b_depth) / a_depth).sum())
            a_points = np.load(left[keys.points][index], mmap_mode="r")[common].astype(np.float64)
            b_points = np.load(right[keys.points][index], mmap_mode="r")[common].astype(np.float64)
            lengths = np.linalg.norm(a_points, axis=-1)
            if not (lengths > 0).all():
                raise ValueError("Reference valid points must have nonzero camera distance.")
            points_relative_sum += float((np.linalg.norm(a_points - b_points, axis=-1) / lengths).sum())
    if common_count == 0:
        raise ValueError("No jointly valid geometry pixels; relative geometry comparison is undefined.")
    return {
        "common_valid_pixels": common_count, "frames_without_common_valid_pixels": frames_without_common,
        "mask_agreement_percent": equal_count / pixel_count * 100,
        "valid_mask_iou_percent": common_count / union_count * 100,
        "depth_mean_relative_change_percent": depth_relative_sum / common_count * 100,
        "point_mean_displacement_relative_to_reference_camera_distance_percent":
            points_relative_sum / common_count * 100,
    }


def summarize(root):
    from data_juicer.utils.constant import CameraCalibrationKeys as Keys, Fields, MetaKeys

    reports = {}
    for cores in (8, 16, 32):
        for backend in ("torch", "openvino"):
            for precision in ("f32", "bf16"):
                name = f"{backend}_{precision}_{cores}"
                report = json.loads((root / name / "report.json").read_text())
                if (report["frames"] != 100 or report["diagnostic_only"] or report["profiling_enabled"]
                        or report["backend"] != backend or report["precision"] != precision
                        or report["physical_cores"] != cores):
                    raise ValueError(f"{name} is not a matching official 100-frame run.")
                reports[name] = report
    reference = next(iter(reports.values()))
    for report in reports.values():
        if (report["weights_sha256"] != reference["weights_sha256"]
                or report["frames_sha256"] != reference["frames_sha256"]):
            raise ValueError("Runs use different weights or images.")
    comparisons = []
    for cores in (8, 16, 32):
        baseline = reports[f"torch_f32_{cores}"]

        def tags(report):
            return [video for sample in report["results"]
                    for video in sample[Fields.meta][MetaKeys.camera_calibration_moge_tags]]

        left = tags(baseline)
        a = np.concatenate([np.asarray(video[Keys.intrinsics]) for video in left])
        for backend, precision in (("torch", "bf16"), ("openvino", "f32"), ("openvino", "bf16")):
            report = reports[f"{backend}_{precision}_{cores}"]
            right = tags(report)
            b = np.concatenate([np.asarray(video[Keys.intrinsics]) for video in right])
            if a.shape != b.shape or a.shape != (100, 3, 3):
                raise ValueError("Calibration results do not contain 100 per-frame matrices.")
            relative = np.abs(b[:, (0, 1), (0, 1)] - a[:, (0, 1), (0, 1)]) / np.abs(a[:, (0, 1), (0, 1)]) * 100
            worst = int(relative[:, 0].argmax())
            row = {
                "backend": backend, "precision": precision, "physical_cores": cores,
                "speedup_vs_same_core_torch_f32": baseline["median_seconds"] / report["median_seconds"],
                "fx_mean_relative_change_percent": float(relative[:, 0].mean()),
                "fx_max_relative_change_percent": float(relative[:, 0].max()),
                "fy_mean_relative_change_percent": float(relative[:, 1].mean()),
                "fy_max_relative_change_percent": float(relative[:, 1].max()),
                "worst_fx_frame_index_zero_based": worst,
                **compare_geometry(left, right, Keys),
            }
            for field in (Keys.hfov, Keys.vfov):
                original = np.concatenate([np.asarray(video[field]) for video in left])
                alternative = np.concatenate([np.asarray(video[field]) for video in right])
                delta = np.rad2deg(np.abs(original - alternative))
                row[f"{field}_mean_change_degrees"] = float(delta.mean())
                row[f"{field}_max_change_degrees"] = float(delta.max())
                row[f"{field}_at_worst_fx_frame_reference_degrees"] = float(np.rad2deg(original[worst]))
                row[f"{field}_at_worst_fx_frame_candidate_degrees"] = float(np.rad2deg(alternative[worst]))
            comparisons.append(row)
    return comparisons


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Completed 12-group matrix directory.")
    args = parser.parse_args(argv)
    output = args.directory / "output_differences.json"
    if output.exists():
        parser.error("output_differences.json already exists; refusing to overwrite.")
    comparisons = summarize(args.directory)
    with output.open("x") as stream:
        json.dump(comparisons, stream, indent=2, allow_nan=False)
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
