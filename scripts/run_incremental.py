"""Run general multi-view incremental SfM on calibrated images."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from hybridsfm.data import ImageRecord
from hybridsfm.datasets import load_dataset_manifest
from hybridsfm.features import SIFTExtractor, SuperPointExtractor
from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.matchers import LightGlueMatcher, NearestNeighborMatcher
from hybridsfm.mini_sfm.mapper import (
    IncrementalMapperConfig,
    reconstruct_incremental,
)
from hybridsfm.visualization import save_pointcloud_plot, save_pointcloud_ply


DEFAULT_ROOT = Path("data/datasets/semper")
DEFAULT_CONFIG = Path("configs/sift_nn.yaml")


@dataclass(frozen=True, slots=True)
class Calibration:
    camera: PinholeCamera


def parse_args() -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    known, _ = bootstrap.parse_known_args()
    defaults = _load_config(known.config)
    parser = argparse.ArgumentParser(
        description="Initialize a calibrated pair and incrementally register all possible views."
    )
    parser.add_argument("--config", type=Path, default=known.config)
    parser.add_argument(
        "--experiment-name", default=defaults.get("experiment_name", "sift_nn")
    )
    parser.add_argument(
        "--feature-type",
        choices=("sift", "superpoint"),
        default=defaults.get("feature_type", "sift"),
    )
    parser.add_argument(
        "--matcher-type",
        choices=("nearest_neighbor", "lightglue"),
        default=defaults.get("matcher_type", "nearest_neighbor"),
    )
    parser.add_argument("--device", default=defaults.get("device", "auto"))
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
        "--output-dir",
        type=Path,
        default=Path(defaults.get("output_dir", "runs/incremental_semper/sift_nn")),
    )
    parser.add_argument(
        "--max-num-keypoints", type=int, default=defaults.get("max_num_keypoints", 5000)
    )
    parser.add_argument(
        "--ratio-threshold", type=float, default=defaults.get("ratio_threshold", 0.8)
    )
    parser.add_argument(
        "--superpoint-resize", type=int, default=defaults.get("superpoint_resize", 1024)
    )
    parser.add_argument(
        "--superpoint-detection-threshold",
        type=float,
        default=defaults.get("superpoint_detection_threshold", 0.0005),
    )
    parser.add_argument(
        "--lightglue-filter-threshold",
        type=float,
        default=defaults.get("lightglue_filter_threshold", 0.1),
    )
    parser.add_argument(
        "--lightglue-depth-confidence",
        type=float,
        default=defaults.get("lightglue_depth_confidence", 0.95),
    )
    parser.add_argument(
        "--lightglue-width-confidence",
        type=float,
        default=defaults.get("lightglue_width_confidence", 0.99),
    )
    parser.add_argument(
        "--essential-threshold-px",
        type=float,
        default=defaults.get("essential_threshold_px", 1.5),
    )
    parser.add_argument(
        "--pnp-threshold-px", type=float, default=defaults.get("pnp_threshold_px", 3.0)
    )
    parser.add_argument(
        "--max-reprojection-error-px",
        type=float,
        default=defaults.get("max_reprojection_error_px", 3.0),
    )
    parser.add_argument(
        "--min-parallax-deg", type=float, default=defaults.get("min_parallax_deg", 1.0)
    )
    parser.add_argument(
        "--min-initial-points", type=int, default=defaults.get("min_initial_points", 30)
    )
    parser.add_argument(
        "--max-initial-pair-candidates",
        type=int,
        default=defaults.get("max_initial_pair_candidates", 10),
    )
    parser.add_argument(
        "--min-pnp-correspondences",
        type=int,
        default=defaults.get("min_pnp_correspondences", 12),
    )
    parser.add_argument(
        "--min-pnp-inliers", type=int, default=defaults.get("min_pnp_inliers", 10)
    )
    parser.add_argument(
        "--min-pnp-inlier-ratio",
        type=float,
        default=defaults.get("min_pnp_inlier_ratio", 0.25),
    )
    parser.add_argument(
        "--pair-window",
        type=int,
        default=defaults.get("pair_window", 0),
        help="Match pairs at most this many indices apart; 0 matches all pairs.",
    )
    parser.add_argument(
        "--ba-interval", type=int, default=defaults.get("ba_interval", 1)
    )
    parser.add_argument(
        "--ba-max-evaluations", type=int, default=defaults.get("ba_max_evaluations", 200)
    )
    parser.add_argument("--seed", type=int, default=defaults.get("seed", 0))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset_manifest is not None:
        dataset = load_dataset_manifest(args.dataset_manifest)
        args.images = list(dataset.images)
        args.cameras = list(dataset.cameras)
    if len(args.images) != len(args.cameras):
        raise ValueError("--images and --cameras must contain the same number of paths")
    if len(args.images) < 2:
        raise ValueError("at least two images are required")
    if args.pair_window < 0:
        raise ValueError("--pair-window must be non-negative")
    images = [_read_image(path) for path in args.images]
    calibrations = [
        _load_calibration(path, image) for path, image in zip(args.cameras, images)
    ]
    extractor, matcher = _build_frontend(args)
    features = {}
    for image_id, (path, image) in enumerate(zip(args.images, images)):
        height, width = image.shape[:2]
        features[image_id] = extractor.extract(
            image,
            ImageRecord(image_id=image_id, path=path, size=(width, height)),
        )

    pair_matches = []
    for image0, image1 in combinations(sorted(features), 2):
        if args.pair_window and image1 - image0 > args.pair_window:
            continue
        pair_matches.append(matcher.match(features[image0], features[image1]))

    config = IncrementalMapperConfig(
        essential_threshold_px=args.essential_threshold_px,
        max_reprojection_error_px=args.max_reprojection_error_px,
        min_parallax_deg=args.min_parallax_deg,
        min_initial_points=args.min_initial_points,
        max_initial_pair_candidates=args.max_initial_pair_candidates,
        min_pnp_correspondences=args.min_pnp_correspondences,
        min_pnp_inliers=args.min_pnp_inliers,
        min_pnp_inlier_ratio=args.min_pnp_inlier_ratio,
        pnp_threshold_px=args.pnp_threshold_px,
        bundle_adjustment_interval=args.ba_interval,
        ba_max_evaluations=args.ba_max_evaluations,
        seed=args.seed,
    )
    reconstruction = reconstruct_incremental(
        features,
        pair_matches,
        {index: calibration.camera.K for index, calibration in enumerate(calibrations)},
        config=config,
    )

    track_ids, points3d, colors, observation_arrays = _track_arrays(
        reconstruction.tracks, images, features
    )
    registered_ids = reconstruction.registered_image_ids
    camera_centers = torch.stack(
        [reconstruction.cameras[image_id].camera_center_world for image_id in registered_ids]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pointcloud_path = save_pointcloud_ply(
        args.output_dir / "incremental_sparse.ply", points3d, colors
    )
    plot_path = save_pointcloud_plot(
        args.output_dir / "incremental_pointcloud.png",
        points3d,
        colors,
        camera_centers=camera_centers,
        title=f"Incremental reconstruction ({len(registered_ids)} registered views)",
    )
    result_path = args.output_dir / "incremental_reconstruction.npz"
    np.savez_compressed(
        result_path,
        image_paths=np.asarray([str(path) for path in args.images]),
        registered_image_ids=np.asarray(registered_ids, dtype=np.int64),
        unregistered_image_ids=np.asarray(
            reconstruction.unregistered_image_ids, dtype=np.int64
        ),
        track_ids=track_ids,
        points3d=points3d.numpy(),
        colors=colors,
        observation_track_ids=observation_arrays[0],
        observation_image_ids=observation_arrays[1],
        observation_keypoint_ids=observation_arrays[2],
        K=np.stack([reconstruction.cameras[index].K.numpy() for index in registered_ids]),
        R_cw=np.stack([reconstruction.cameras[index].R.numpy() for index in registered_ids]),
        t_cw=np.stack([reconstruction.cameras[index].t.numpy() for index in registered_ids]),
        camera_centers=np.stack(
            [
                reconstruction.cameras[index].camera_center_world.numpy()
                for index in registered_ids
            ]
        ),
        scale_ambiguous=np.asarray(True, dtype=np.bool_),
    )

    print(
        f"experiment: {args.experiment_name} "
        f"({args.feature_type} + {args.matcher_type})"
    )
    print(f"features: {[len(features[index]) for index in sorted(features)]}")
    print(
        "pair matches: "
        + ", ".join(
            f"{item.pair.cache_key}={len(item)}" for item in pair_matches
        )
    )
    initial = reconstruction.initial_pair
    print(
        f"initial pair: {initial.pair.cache_key}, "
        f"points={initial.reconstruction.num_points3d}, "
        f"median_parallax={initial.median_parallax_deg:.3f}deg"
    )
    for step in reconstruction.steps:
        registration = step.registration
        inlier_errors = registration.pnp.errors_px[registration.pnp.inlier_mask]
        message = (
            f"registered image {step.image_id}: "
            f"2D-3D={len(registration.correspondences)}, "
            f"PnP inliers={registration.pnp.num_inliers}, "
            f"median={float(inlier_errors.median()):.3f}px, "
            f"new tracks={registration.num_new_tracks}, total={step.num_tracks}"
        )
        if step.bundle_adjustment is not None:
            ba = step.bundle_adjustment
            message += f", BA RMSE={ba.initial_rmse_px:.3f}->{ba.final_rmse_px:.3f}px"
        print(message)
    for attempt in reconstruction.attempts:
        if not attempt.success:
            print(f"deferred image {attempt.image_id}: {attempt.reason}")
    print(f"registered images: {list(registered_ids)}")
    print(f"unregistered images: {list(reconstruction.unregistered_image_ids)}")
    print(f"total tracks: {len(reconstruction.tracks)}")
    anchor0 = initial.pair.image_id0
    anchor1 = initial.pair.image_id1
    for image_id in registered_ids:
        if image_id == anchor0:
            continue
        pose_error = _pose_errors(
            reconstruction.cameras[image_id],
            calibrations[image_id].camera,
            calibrations[anchor0].camera,
            calibrations[anchor1].camera,
        )
        print(
            f"camera {image_id} error: rotation={pose_error[0]:.4f}deg, "
            f"translation_direction={pose_error[1]:.4f}deg"
        )
    print(f"reconstruction: {result_path}")
    print(f"point cloud: {pointcloud_path}")
    print(f"point cloud plot: {plot_path}")


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return image


def _load_config(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"experiment config does not exist: {path}")
    with path.open("r", encoding="utf-8") as stream:
        values = yaml.safe_load(stream) or {}
    if not isinstance(values, dict):
        raise ValueError("experiment config must contain a YAML mapping")
    return values


def _build_frontend(args: argparse.Namespace):
    if args.feature_type == "sift":
        extractor = SIFTExtractor(max_num_keypoints=args.max_num_keypoints)
    else:
        extractor = SuperPointExtractor(
            max_num_keypoints=args.max_num_keypoints,
            detection_threshold=args.superpoint_detection_threshold,
            resize=None if args.superpoint_resize == 0 else args.superpoint_resize,
            device=args.device,
        )

    if args.matcher_type == "nearest_neighbor":
        matcher = NearestNeighborMatcher(
            ratio_threshold=args.ratio_threshold, mutual_check=True
        )
    else:
        matcher = LightGlueMatcher(
            args.feature_type,
            device=args.device,
            filter_threshold=args.lightglue_filter_threshold,
            depth_confidence=args.lightglue_depth_confidence,
            width_confidence=args.lightglue_width_confidence,
        )
    return extractor, matcher


def _load_calibration(path: Path, image: np.ndarray) -> Calibration:
    values = np.fromstring(path.read_text(encoding="ascii"), sep=" ")
    if values.shape != (26,):
        raise ValueError(f"expected 26 calibration values in {path}")
    K = values[:9].reshape(3, 3)
    distortion = values[9:12]
    rotation_wc = values[12:21].reshape(3, 3)
    center_world = values[21:24]
    declared_size = tuple(int(value) for value in values[24:26])
    height, width = image.shape[:2]
    if declared_size != (width, height):
        invalid_metadata = any(
            value <= 1 or value > 100_000 for value in declared_size
        )
        if not invalid_metadata:
            raise ValueError(
                f"camera/image size mismatch: camera={declared_size}, image={(width, height)}"
            )
        print(
            f"warning: ignoring invalid size metadata {declared_size} in {path}; "
            f"using decoded image size {(width, height)}"
        )
    if not np.allclose(distortion, 0.0):
        raise ValueError("incremental demo expects undistorted images")
    rotation_cw = rotation_wc.T
    translation_cw = -(rotation_cw @ center_world)
    return Calibration(
        PinholeCamera(
            K=K,
            R=rotation_cw,
            t=translation_cw,
            image_size=(width, height),
        )
    )


def _matched_colors(image0, image1, features0, features1, indices) -> np.ndarray:
    indices = indices.cpu().numpy()
    points0 = np.rint(features0.keypoints[indices[:, 0]].numpy()).astype(np.int64)
    points1 = np.rint(features1.keypoints[indices[:, 1]].numpy()).astype(np.int64)
    points0[:, 0] = np.clip(points0[:, 0], 0, image0.shape[1] - 1)
    points0[:, 1] = np.clip(points0[:, 1], 0, image0.shape[0] - 1)
    points1[:, 0] = np.clip(points1[:, 0], 0, image1.shape[1] - 1)
    points1[:, 1] = np.clip(points1[:, 1], 0, image1.shape[0] - 1)
    bgr0 = image0[points0[:, 1], points0[:, 0]].astype(np.float64)
    bgr1 = image1[points1[:, 1], points1[:, 0]].astype(np.float64)
    return np.rint(0.5 * (bgr0[:, ::-1] + bgr1[:, ::-1])).astype(np.uint8)


def _track_arrays(tracks, images, features):
    sorted_tracks = tracks.sorted_tracks()
    track_ids = np.asarray([track.track_id for track in sorted_tracks], dtype=np.int64)
    points = torch.stack([track.point3d for track in sorted_tracks])
    colors = []
    observation_track_ids = []
    observation_image_ids = []
    observation_keypoint_ids = []
    for track in sorted_tracks:
        samples = []
        for image_id, keypoint_id in sorted(track.observations.items()):
            point = np.rint(features[image_id].keypoints[keypoint_id].numpy()).astype(int)
            x = int(np.clip(point[0], 0, images[image_id].shape[1] - 1))
            y = int(np.clip(point[1], 0, images[image_id].shape[0] - 1))
            samples.append(images[image_id][y, x, ::-1].astype(np.float64))
            observation_track_ids.append(track.track_id)
            observation_image_ids.append(image_id)
            observation_keypoint_ids.append(keypoint_id)
        colors.append(np.rint(np.mean(samples, axis=0)))
    return (
        track_ids,
        points,
        np.asarray(colors, dtype=np.uint8),
        (
            np.asarray(observation_track_ids, dtype=np.int64),
            np.asarray(observation_image_ids, dtype=np.int64),
            np.asarray(observation_keypoint_ids, dtype=np.int64),
        ),
    )


def _pose_errors(estimated, ground_truth, ground_truth0, ground_truth1):
    relative_R = ground_truth.R @ ground_truth0.R.T
    relative_t = ground_truth.t - relative_R @ ground_truth0.t
    anchor_R = ground_truth1.R @ ground_truth0.R.T
    anchor_t = ground_truth1.t - anchor_R @ ground_truth0.t
    relative_t /= torch.linalg.vector_norm(anchor_t)
    rotation_cosine = ((torch.trace(estimated.R @ relative_R.T) - 1.0) / 2.0).clamp(-1, 1)
    translation_cosine = (
        estimated.t
        @ relative_t
        / (torch.linalg.vector_norm(estimated.t) * torch.linalg.vector_norm(relative_t))
    ).clamp(-1, 1)
    return (
        float(torch.rad2deg(torch.acos(rotation_cosine))),
        float(torch.rad2deg(torch.acos(translation_cosine))),
    )


if __name__ == "__main__":
    main()
