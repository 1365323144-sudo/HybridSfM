"""Run the 3 front ends x 2 geometry backends controlled experiment."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping

import numpy as np
import torch
import yaml

from hybridsfm.colmap.mapper import ColmapMapperConfig, reconstruct_with_colmap
from hybridsfm.datasets import load_dataset_manifest
from hybridsfm.evaluation.matching import evaluate_matches_with_known_poses
from hybridsfm.evaluation.pose import evaluate_pairwise_poses, summarize_pose_errors
from hybridsfm.evaluation.reconstruction import evaluate_mini_sfm_reconstruction
from hybridsfm.mini_sfm.mapper import IncrementalMapperConfig, reconstruct_incremental
from hybridsfm.pipeline import FrontendConfig, run_frontend
from hybridsfm.visualization import save_pointcloud_plot, save_pointcloud_ply
from scripts.run_incremental import _load_calibration, _read_image, _track_arrays


DEFAULT_ROOT = Path("data/datasets/semper")
DEFAULT_CONFIGS = (
    Path("configs/sift_nn.yaml"),
    Path("configs/sift_lightglue.yaml"),
    Path("configs/superpoint_lightglue.yaml"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare three feature pipelines on Mini-SfM and COLMAP."
    )
    parser.add_argument("--configs", nargs="+", type=Path, default=list(DEFAULT_CONFIGS))
    parser.add_argument(
        "--dataset-manifest",
        type=Path,
        default=None,
        help="YAML/JSON manifest containing ordered images and calibration paths",
    )
    parser.add_argument(
        "--images",
        nargs="+",
        type=Path,
        default=[DEFAULT_ROOT / f"rdimage.{index:03d}.ppm" for index in range(3)],
    )
    parser.add_argument(
        "--cameras",
        nargs="+",
        type=Path,
        default=[
            DEFAULT_ROOT / f"rdimage.{index:03d}.ppm.camera" for index in range(3)
        ],
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("runs/backend_benchmark_semper")
    )
    parser.add_argument("--device", default=None, help="Override every YAML device")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset_manifest is not None:
        dataset = load_dataset_manifest(args.dataset_manifest)
        args.images = list(dataset.images)
        args.cameras = list(dataset.cameras)
        dataset_name = dataset.name
    else:
        dataset_name = DEFAULT_ROOT.name
    if len(args.images) != len(args.cameras) or len(args.images) < 2:
        raise ValueError("--images and --cameras need the same number of entries >= 2")
    report_path = args.output_dir / "results.json"
    if report_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"benchmark already exists: {report_path}; pass --overwrite to rerun"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    images = [_read_image(path) for path in args.images]
    calibrations = [
        _load_calibration(path, image)
        for path, image in zip(args.cameras, images)
    ]
    ground_truth = {
        image_id: calibration.camera
        for image_id, calibration in enumerate(calibrations)
    }
    intrinsics = {image_id: camera.K for image_id, camera in ground_truth.items()}
    image_path_map = {image_id: path for image_id, path in enumerate(args.images)}

    records: list[dict[str, Any]] = []
    frontend_reports: list[dict[str, Any]] = []
    for config_path in args.configs:
        values = _load_yaml(config_path)
        if args.device is not None:
            values["device"] = args.device
        frontend_config = FrontendConfig.from_mapping(values)
        print(f"\n=== Frontend: {frontend_config.name} ===", flush=True)
        frontend = run_frontend(args.images, images, frontend_config)
        pair_metrics = evaluate_matches_with_known_poses(
            frontend.features,
            frontend.pair_matches,
            ground_truth,
            threshold_px=float(values.get("essential_threshold_px", 1.5)),
        )
        feature_counts = [len(frontend.features[index]) for index in sorted(frontend.features)]
        raw_match_count = sum(len(matches) for matches in frontend.pair_matches)
        gt_inliers = sum(item.num_gt_epipolar_inliers for item in pair_metrics)
        weighted_precision = gt_inliers / raw_match_count if raw_match_count else 0.0
        frontend_report = {
            "name": frontend_config.name,
            "feature_type": frontend_config.feature_type,
            "matcher_type": frontend_config.matcher_type,
            "feature_counts": feature_counts,
            "raw_match_count": raw_match_count,
            "gt_epipolar_inlier_count": gt_inliers,
            "gt_epipolar_precision": weighted_precision,
            "extraction_seconds": frontend.extraction_seconds,
            "matching_seconds": frontend.matching_seconds,
            "total_seconds": frontend.total_seconds,
            "pairs": [asdict(item) for item in pair_metrics],
        }
        frontend_reports.append(frontend_report)
        print(
            f"features={feature_counts}, raw matches={raw_match_count}, "
            f"GT epipolar precision={weighted_precision:.3%}, "
            f"frontend={frontend.total_seconds:.3f}s",
            flush=True,
        )

        mini_dir = args.output_dir / frontend_config.name / "mini_sfm"
        mini_start = perf_counter()
        mini = reconstruct_incremental(
            frontend.features,
            frontend.pair_matches,
            intrinsics,
            config=_mini_config(values),
        )
        mini_seconds = perf_counter() - mini_start
        mini_paths = _save_mini_outputs(
            mini, mini_dir, images, frontend.features, args.images
        )
        mini_sparse = evaluate_mini_sfm_reconstruction(
            mini.cameras, frontend.features, mini.tracks
        )
        mini_pose = evaluate_pairwise_poses(mini.cameras, ground_truth)
        mini_record = _make_record(
            frontend_report,
            backend="mini_sfm",
            backend_seconds=mini_seconds,
            num_images=len(args.images),
            sparse=asdict(mini_sparse),
            pose_errors=mini_pose,
            details={
                "initial_pair": mini.initial_pair.pair.cache_key,
                "initial_points": mini.initial_pair.reconstruction.num_points3d,
                "unregistered_image_ids": list(mini.unregistered_image_ids),
                "outputs": {key: str(value) for key, value in mini_paths.items()},
            },
        )
        records.append(mini_record)
        _print_backend_result(mini_record)

        colmap_dir = args.output_dir / frontend_config.name / "colmap"
        colmap_start = perf_counter()
        colmap = reconstruct_with_colmap(
            image_path_map,
            frontend.features,
            frontend.pair_matches,
            intrinsics,
            colmap_dir,
            config=_colmap_config(values),
            overwrite=args.overwrite,
        )
        colmap_seconds = perf_counter() - colmap_start
        _save_colmap_plot(colmap.model, colmap_dir)
        colmap_pose = evaluate_pairwise_poses(colmap.model.cameras, ground_truth)
        colmap_sparse = {
            "num_registered_images": len(colmap.model.cameras),
            "num_points3d": colmap.model.num_points3d,
            "num_observations": colmap.model.num_observations,
            "mean_track_length": colmap.model.mean_track_length,
            "mean_reprojection_error_px": colmap.model.mean_reprojection_error_px,
            "reprojection_rmse_px": colmap.model.reprojection_rmse_px,
        }
        colmap_record = _make_record(
            frontend_report,
            backend="colmap",
            backend_seconds=colmap_seconds,
            num_images=len(args.images),
            sparse=colmap_sparse,
            pose_errors=colmap_pose,
            details={
                "num_models": colmap.num_models,
                "selected_model_index": colmap.model_index,
                "database": colmap.database_stats,
                "outputs": {key: str(value) for key, value in colmap.output_paths.items()},
            },
        )
        records.append(colmap_record)
        _print_backend_result(colmap_record)

    payload = {
        "dataset": {
            "name": dataset_name,
            "images": [str(path) for path in args.images],
            "calibrations": [str(path) for path in args.cameras],
            "num_images": len(args.images),
        },
        "protocol": {
            "same_frontend_data_for_both_backends": True,
            "known_intrinsics_fixed_during_ba": True,
            "all_image_pairs_matched": all(
                FrontendConfig.from_mapping(_load_yaml(path)).pair_window == 0
                for path in args.configs
            ),
            "pair_policy": "all" if all(
                FrontendConfig.from_mapping(_load_yaml(path)).pair_window == 0
                for path in args.configs
            ) else "configurable pair window",
            "pose_metric": "mean error over all registered relative camera pairs",
            "translation_scale_ambiguous": True,
        },
        "frontends": frontend_reports,
        "experiments": records,
    }
    report_path.write_text(
        json.dumps(_json_safe(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    csv_path = _write_csv(args.output_dir / "results.csv", records)
    analysis_path = _write_analysis(args.output_dir / "analysis.md", payload)
    print(f"\nresults: {report_path}")
    print(f"table:   {csv_path}")
    print(f"analysis:{analysis_path}")


def _mini_config(values: Mapping[str, object]) -> IncrementalMapperConfig:
    return IncrementalMapperConfig(
        essential_threshold_px=float(values.get("essential_threshold_px", 1.5)),
        max_reprojection_error_px=float(values.get("max_reprojection_error_px", 3.0)),
        min_parallax_deg=float(values.get("min_parallax_deg", 1.0)),
        min_initial_points=int(values.get("min_initial_points", 30)),
        max_initial_pair_candidates=int(values.get("max_initial_pair_candidates", 10)),
        min_pnp_correspondences=int(values.get("min_pnp_correspondences", 12)),
        min_pnp_inliers=int(values.get("min_pnp_inliers", 10)),
        min_pnp_inlier_ratio=float(values.get("min_pnp_inlier_ratio", 0.25)),
        pnp_threshold_px=float(values.get("pnp_threshold_px", 3.0)),
        bundle_adjustment_interval=int(values.get("ba_interval", 1)),
        ba_max_evaluations=int(values.get("ba_max_evaluations", 200)),
        seed=int(values.get("seed", 0)),
    )


def _colmap_config(values: Mapping[str, object]) -> ColmapMapperConfig:
    return ColmapMapperConfig(
        verification_max_error_px=float(values.get("essential_threshold_px", 1.5)),
        init_min_num_inliers=max(30, int(values.get("min_initial_points", 30))),
        init_min_tri_angle_deg=float(values.get("min_parallax_deg", 1.0)),
        abs_pose_max_error_px=float(values.get("pnp_threshold_px", 3.0)),
        abs_pose_min_num_inliers=max(4, int(values.get("min_pnp_inliers", 10))),
        abs_pose_min_inlier_ratio=float(values.get("min_pnp_inlier_ratio", 0.25)),
        filter_max_reprojection_error_px=float(
            values.get("max_reprojection_error_px", 3.0)
        ),
        filter_min_tri_angle_deg=float(values.get("min_parallax_deg", 1.0)),
        ba_max_num_iterations=max(1, int(values.get("ba_max_evaluations", 200))),
        seed=int(values.get("seed", 0)),
    )


def _save_mini_outputs(reconstruction, output_dir, images, features, image_paths):
    output_dir.mkdir(parents=True, exist_ok=True)
    track_ids, points3d, colors, observations = _track_arrays(
        reconstruction.tracks, images, features
    )
    registered = reconstruction.registered_image_ids
    centers = torch.stack(
        [reconstruction.cameras[index].camera_center_world for index in registered]
    )
    ply_path = save_pointcloud_ply(output_dir / "sparse.ply", points3d, colors)
    plot_path = save_pointcloud_plot(
        output_dir / "pointcloud.png",
        points3d,
        colors,
        camera_centers=centers,
        title=f"Mini-SfM ({len(registered)} registered views)",
    )
    npz_path = output_dir / "reconstruction.npz"
    np.savez_compressed(
        npz_path,
        image_paths=np.asarray([str(path) for path in image_paths]),
        registered_image_ids=np.asarray(registered, dtype=np.int64),
        unregistered_image_ids=np.asarray(
            reconstruction.unregistered_image_ids, dtype=np.int64
        ),
        track_ids=track_ids,
        points3d=points3d.numpy(),
        colors=colors,
        observation_track_ids=observations[0],
        observation_image_ids=observations[1],
        observation_keypoint_ids=observations[2],
        K=np.stack([reconstruction.cameras[index].K.numpy() for index in registered]),
        R_cw=np.stack([reconstruction.cameras[index].R.numpy() for index in registered]),
        t_cw=np.stack([reconstruction.cameras[index].t.numpy() for index in registered]),
        camera_centers=centers.numpy(),
        scale_ambiguous=np.asarray(True, dtype=np.bool_),
    )
    return {"pointcloud": ply_path, "plot": plot_path, "reconstruction": npz_path}


def _save_colmap_plot(model, output_dir: Path) -> Path:
    points = torch.as_tensor(model.points3d, dtype=torch.float64)
    centers = torch.stack(
        [model.cameras[index].camera_center_world for index in model.registered_image_ids]
    )
    return save_pointcloud_plot(
        output_dir / "pointcloud.png",
        points,
        model.colors,
        camera_centers=centers,
        title=f"COLMAP ({len(model.cameras)} registered views)",
    )


def _make_record(
    frontend, *, backend, backend_seconds, num_images, sparse, pose_errors, details
):
    pose_summary = summarize_pose_errors(pose_errors)
    return {
        "experiment": f"{frontend['name']}__{backend}",
        "frontend": frontend["name"],
        "feature_type": frontend["feature_type"],
        "matcher_type": frontend["matcher_type"],
        "num_input_images": num_images,
        "backend": backend,
        "feature_counts": frontend["feature_counts"],
        "raw_match_count": frontend["raw_match_count"],
        "gt_epipolar_inlier_count": frontend["gt_epipolar_inlier_count"],
        "gt_epipolar_precision": frontend["gt_epipolar_precision"],
        "frontend_seconds": frontend["total_seconds"],
        "backend_seconds": backend_seconds,
        "total_seconds": frontend["total_seconds"] + backend_seconds,
        "registered_image_ratio": sparse["num_registered_images"] / num_images,
        **sparse,
        **pose_summary,
        "pairwise_pose_errors": [asdict(item) for item in pose_errors],
        "details": details,
    }


def _print_backend_result(record: Mapping[str, Any]) -> None:
    print(
        f"{record['backend']}: registered={record['num_registered_images']}, "
        f"points={record['num_points3d']}, observations={record['num_observations']}, "
        f"reproj RMSE={record['reprojection_rmse_px']:.3f}px, "
        f"R err={record['mean_rotation_error_deg']:.3f}deg, "
        f"t-dir err={record['mean_translation_direction_error_deg']:.3f}deg, "
        f"backend={record['backend_seconds']:.3f}s",
        flush=True,
    )


def _write_csv(path: Path, records: list[dict[str, Any]]) -> Path:
    columns = [
        "experiment", "frontend", "backend", "feature_type", "matcher_type",
        "feature_counts", "raw_match_count", "gt_epipolar_inlier_count",
        "gt_epipolar_precision", "num_input_images", "num_registered_images",
        "registered_image_ratio", "num_points3d",
        "num_observations", "mean_track_length", "mean_reprojection_error_px",
        "reprojection_rmse_px", "mean_rotation_error_deg",
        "mean_translation_direction_error_deg", "frontend_seconds",
        "backend_seconds", "total_seconds",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["registered_image_ratio"] = (
                record["num_registered_images"] / record["num_input_images"]
            )
            row["feature_counts"] = ";".join(map(str, record["feature_counts"]))
            writer.writerow(row)
    return path


def _write_analysis(path: Path, payload: Mapping[str, Any]) -> Path:
    records = payload["experiments"]
    lines = [
        f"# HybridSfM Controlled Comparison ({len(records)} runs)", "",
        "Each feature front end is computed once and passed to both Mini-SfM and "
        "COLMAP. Known intrinsics are fixed in both backends, so the only change "
        "between paired rows is the geometry backend.",
        "", "| Front end | Backend | GT epipolar precision | Registration | Points | Reprojection RMSE | Rotation error | Translation-direction error | Backend time |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in records:
        lines.append(
            f"| {record['frontend']} | {record['backend']} | "
            f"{100 * record['gt_epipolar_precision']:.2f}% | "
            f"{record['registered_image_ratio']:.1%} | {record['num_points3d']} | "
            f"{record['reprojection_rmse_px']:.3f}px | "
            f"{record['mean_rotation_error_deg']:.3f}deg | "
            f"{record['mean_translation_direction_error_deg']:.3f}deg | "
            f"{record['backend_seconds']:.3f}s |"
        )
    frontends = payload["frontends"]
    best_precision = max(frontends, key=lambda item: item["gt_epipolar_precision"])
    most_matches = max(frontends, key=lambda item: item["raw_match_count"])
    best_pose = min(records, key=lambda item: item["mean_rotation_error_deg"])
    best_reproj = min(records, key=lambda item: item["reprojection_rmse_px"])
    grouped = {
        frontend["name"]: {
            record["backend"]: record
            for record in records
            if record["frontend"] == frontend["name"]
        }
        for frontend in frontends
    }
    colmap_rotation = sum(
        values["colmap"]["mean_rotation_error_deg"] for values in grouped.values()
    ) / len(grouped)
    mini_rotation = sum(
        values["mini_sfm"]["mean_rotation_error_deg"] for values in grouped.values()
    ) / len(grouped)
    colmap_translation = sum(
        values["colmap"]["mean_translation_direction_error_deg"]
        for values in grouped.values()
    ) / len(grouped)
    mini_translation = sum(
        values["mini_sfm"]["mean_translation_direction_error_deg"]
        for values in grouped.values()
    ) / len(grouped)
    lines.extend(
        [
            "", "## Observations", "",
            f"- **{best_precision['name']}** has the highest GT epipolar precision: "
            f"{100 * best_precision['gt_epipolar_precision']:.2f}% at the 1.5 px threshold.",
            f"- **{most_matches['name']}** produces the most tentative matches "
            f"({most_matches['raw_match_count']}), which does not necessarily imply better geometry.",
            f"- The lowest mean relative rotation error is from **{best_pose['experiment']}** "
            f"({best_pose['mean_rotation_error_deg']:.3f} deg); the lowest reprojection RMSE is from "
            f"**{best_reproj['experiment']}** ({best_reproj['reprojection_rmse_px']:.3f} px).",
            f"- Averaged over {len(frontends)} front ends, Mini-SfM/COLMAP rotation errors are "
            f"{mini_rotation:.3f}/{colmap_rotation:.3f} deg and translation-direction errors are "
            f"{mini_translation:.3f}/{colmap_translation:.3f} deg.",
        ]
    )
    if colmap_rotation < mini_rotation and colmap_translation < mini_translation:
        lines.append("- In this run, COLMAP has lower average pose error than Mini-SfM; this conclusion is specific to the current data and settings.")
    elif mini_rotation < colmap_rotation and mini_translation < colmap_translation:
        lines.append("- In this run, Mini-SfM has lower average pose error than COLMAP; this conclusion is specific to the current data and settings.")
    lines.extend(
        [
            "", "## Scope", "",
            f"This is a {payload['dataset']['num_images']}-image scene experiment. It validates the "
            "data interface, incremental SfM path, and controlled comparison, but does not establish "
            "large-scale performance or cross-dataset generalization. Broader evaluation should report "
            "registration, completeness, accuracy, memory, and runtime over more scenes.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _load_yaml(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"experiment config does not exist: {path}")
    with path.open("r", encoding="utf-8") as stream:
        values = yaml.safe_load(stream) or {}
    if not isinstance(values, dict):
        raise ValueError(f"config must contain a YAML mapping: {path}")
    return values


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    main()
