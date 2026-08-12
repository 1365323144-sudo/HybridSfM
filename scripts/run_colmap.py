"""Run one configured HybridSfM front end with the COLMAP backend."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from hybridsfm.colmap.mapper import reconstruct_with_colmap
from hybridsfm.datasets import load_dataset_manifest
from hybridsfm.evaluation.pose import evaluate_pairwise_poses, summarize_pose_errors
from hybridsfm.pipeline import FrontendConfig, run_frontend
from scripts.run_experiment import (
    DEFAULT_ROOT,
    _colmap_config,
    _load_yaml,
    _save_colmap_plot,
)
from scripts.run_incremental import _load_calibration, _read_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Feed external HybridSfM features and matches to COLMAP."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/sift_nn.yaml"))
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
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset_manifest is not None:
        dataset = load_dataset_manifest(args.dataset_manifest)
        args.images = list(dataset.images)
        args.cameras = list(dataset.cameras)
    if len(args.images) != len(args.cameras) or len(args.images) < 2:
        raise ValueError("--images and --cameras need the same number of entries >= 2")
    values = _load_yaml(args.config)
    if args.device is not None:
        values["device"] = args.device
    config = FrontendConfig.from_mapping(values)
    output = args.output_dir or Path("runs/colmap_semper") / config.name

    images = [_read_image(path) for path in args.images]
    calibrations = [
        _load_calibration(path, image)
        for path, image in zip(args.cameras, images)
    ]
    ground_truth = {
        image_id: calibration.camera
        for image_id, calibration in enumerate(calibrations)
    }
    frontend = run_frontend(args.images, images, config)
    start = perf_counter()
    result = reconstruct_with_colmap(
        {index: path for index, path in enumerate(args.images)},
        frontend.features,
        frontend.pair_matches,
        {index: camera.K for index, camera in ground_truth.items()},
        output,
        config=_colmap_config(values),
        overwrite=args.overwrite,
    )
    elapsed = perf_counter() - start
    plot = _save_colmap_plot(result.model, output)
    pose = summarize_pose_errors(
        evaluate_pairwise_poses(result.model.cameras, ground_truth)
    )
    print(f"frontend: {config.name}")
    print(f"features: {[len(frontend.features[i]) for i in sorted(frontend.features)]}")
    print(f"matches: {[len(matches) for matches in frontend.pair_matches]}")
    print(f"verified inliers: {result.database_stats['num_inlier_matches']}")
    print(f"registered images: {list(result.model.registered_image_ids)}")
    print(f"points3D: {result.model.num_points3d}")
    print(f"reprojection RMSE: {result.model.reprojection_rmse_px:.4f}px")
    print(f"mean rotation error: {pose['mean_rotation_error_deg']:.4f}deg")
    print(
        "mean translation direction error: "
        f"{pose['mean_translation_direction_error_deg']:.4f}deg"
    )
    print(f"runtime: frontend={frontend.total_seconds:.3f}s, colmap={elapsed:.3f}s")
    print(f"point-cloud plot: {plot}")


if __name__ == "__main__":
    main()
