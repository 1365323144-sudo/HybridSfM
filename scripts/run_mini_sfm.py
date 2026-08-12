"""Run calibrated two-view SfM on the EPFL Semper image pair."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from hybridsfm.data import ImageRecord
from hybridsfm.features import SIFTExtractor
from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.matchers import NearestNeighborMatcher
from hybridsfm.mini_sfm.two_view import reconstruct_two_view
from hybridsfm.visualization import (
    draw_matches,
    save_pointcloud_plot,
    save_pointcloud_ply,
)


DEFAULT_ROOT = Path("data/datasets/semper")


@dataclass(frozen=True, slots=True)
class StrechaCalibration:
    camera: PinholeCamera
    radial_distortion: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate relative pose and a sparse point cloud from two images."
    )
    parser.add_argument(
        "image0", nargs="?", type=Path, default=DEFAULT_ROOT / "rdimage.000.ppm"
    )
    parser.add_argument(
        "image1", nargs="?", type=Path, default=DEFAULT_ROOT / "rdimage.001.ppm"
    )
    parser.add_argument("--camera0", type=Path, default=None)
    parser.add_argument("--camera1", type=Path, default=None)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("runs/two_view_semper")
    )
    parser.add_argument("--max-num-keypoints", type=int, default=5000)
    parser.add_argument("--ratio-threshold", type=float, default=0.8)
    parser.add_argument("--essential-threshold-px", type=float, default=1.5)
    parser.add_argument("--essential-max-iterations", type=int, default=10000)
    parser.add_argument("--max-reprojection-error-px", type=float, default=3.0)
    parser.add_argument("--min-parallax-deg", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-draw-matches", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    camera_path0 = args.camera0 or Path(f"{args.image0}.camera")
    camera_path1 = args.camera1 or Path(f"{args.image1}.camera")
    images = [_read_image(args.image0), _read_image(args.image1)]
    calibrations = [
        _load_strecha_calibration(camera_path0, images[0]),
        _load_strecha_calibration(camera_path1, images[1]),
    ]

    extractor = SIFTExtractor(max_num_keypoints=args.max_num_keypoints)
    image_paths = (args.image0, args.image1)
    features = []
    for image_id, (image, image_path) in enumerate(zip(images, image_paths)):
        height, width = image.shape[:2]
        record = ImageRecord(image_id=image_id, path=image_path, size=(width, height))
        features.append(extractor.extract(image, record))

    matcher = NearestNeighborMatcher(
        ratio_threshold=args.ratio_threshold, mutual_check=True
    )
    matches = matcher.match(features[0], features[1])
    reconstruction = reconstruct_two_view(
        features[0],
        features[1],
        matches,
        calibrations[0].camera.K,
        calibrations[1].camera.K,
        essential_threshold_px=args.essential_threshold_px,
        essential_max_iterations=args.essential_max_iterations,
        max_reprojection_error_px=args.max_reprojection_error_px,
        min_parallax_deg=args.min_parallax_deg,
        seed=args.seed,
    )

    colors = _sample_point_colors(
        images[0], images[1], features[0], features[1], reconstruction.valid_matches
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.image0.stem}__{args.image1.stem}"
    pointcloud_path = save_pointcloud_ply(
        args.output_dir / f"{stem}_sparse.ply", reconstruction.points3d, colors
    )
    camera_centers = torch.stack(
        (
            reconstruction.camera0.camera_center_world,
            reconstruction.camera1.camera_center_world,
        )
    )
    pointcloud_plot_path = save_pointcloud_plot(
        args.output_dir / f"{stem}_pointcloud.png",
        reconstruction.points3d,
        colors,
        camera_centers=camera_centers,
        title="Semper two-view sparse reconstruction",
    )
    result_path = args.output_dir / f"{stem}_reconstruction.npz"
    triangulation = reconstruction.triangulation
    valid = triangulation.valid_mask
    np.savez_compressed(
        result_path,
        image_paths=np.asarray([str(path) for path in image_paths]),
        K0=reconstruction.camera0.K.cpu().numpy(),
        K1=reconstruction.camera1.K.cpu().numpy(),
        essential=reconstruction.verification.model.cpu().numpy(),
        R_10=reconstruction.relative_pose.R.cpu().numpy(),
        t_10=reconstruction.relative_pose.t.cpu().numpy(),
        camera1_center=reconstruction.relative_pose.camera1_center_in_camera0.cpu().numpy(),
        points3d=reconstruction.points3d.cpu().numpy(),
        colors=colors,
        valid_match_indices=reconstruction.valid_matches.indices.cpu().numpy(),
        inlier_mask=reconstruction.verification.inlier_mask.cpu().numpy(),
        sampson_distances_px=reconstruction.verification.errors.cpu().numpy(),
        reprojection_errors0_px=triangulation.reprojection_errors0[valid].cpu().numpy(),
        reprojection_errors1_px=triangulation.reprojection_errors1[valid].cpu().numpy(),
        parallax_angles_deg=triangulation.parallax_angles_deg[valid].cpu().numpy(),
        scale_ambiguous=np.asarray(True, dtype=np.bool_),
    )

    inlier_image = draw_matches(
        images[0],
        images[1],
        features[0],
        features[1],
        reconstruction.valid_matches,
        max_matches=args.max_draw_matches,
    )
    inlier_path = args.output_dir / f"{stem}_valid_matches.png"
    if not cv2.imwrite(str(inlier_path), inlier_image):
        raise OSError(f"could not write match visualization: {inlier_path}")

    rotation_error, translation_error = _relative_pose_errors(
        reconstruction.relative_pose.R,
        reconstruction.relative_pose.t,
        calibrations[0].camera,
        calibrations[1].camera,
    )
    _print_report(
        features=features,
        matches=matches,
        reconstruction=reconstruction,
        rotation_error_deg=rotation_error,
        translation_error_deg=translation_error,
        result_path=result_path,
        pointcloud_path=pointcloud_path,
        pointcloud_plot_path=pointcloud_plot_path,
        inlier_path=inlier_path,
    )


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return image


def _load_strecha_calibration(path: Path, image: np.ndarray) -> StrechaCalibration:
    if not path.is_file():
        raise FileNotFoundError(f"camera calibration does not exist: {path}")
    values = np.fromstring(path.read_text(encoding="ascii"), sep=" ")
    if values.shape != (26,):
        raise ValueError(f"expected 26 calibration values in {path}, got {len(values)}")
    K = values[:9].reshape(3, 3)
    distortion = values[9:12]
    rotation_wc = values[12:21].reshape(3, 3)
    center_world = values[21:24]
    declared_size = tuple(int(value) for value in values[24:26])
    height, width = image.shape[:2]
    if declared_size != (width, height):
        raise ValueError(
            f"camera/image size mismatch for {path}: "
            f"camera={declared_size}, image={(width, height)}"
        )
    if not np.allclose(distortion, 0.0):
        raise ValueError("this pipeline expects images corrected for radial distortion")

    rotation_cw = rotation_wc.T
    translation_cw = -(rotation_cw @ center_world)
    camera = PinholeCamera(
        K=K,
        R=rotation_cw,
        t=translation_cw,
        image_size=(width, height),
    )
    return StrechaCalibration(camera=camera, radial_distortion=distortion)


def _sample_point_colors(
    image0: np.ndarray,
    image1: np.ndarray,
    features0,
    features1,
    matches,
) -> np.ndarray:
    indices = matches.indices.cpu().numpy()
    points0 = features0.keypoints[indices[:, 0]].cpu().numpy()
    points1 = features1.keypoints[indices[:, 1]].cpu().numpy()
    coordinates0 = np.rint(points0).astype(np.int64)
    coordinates1 = np.rint(points1).astype(np.int64)
    coordinates0[:, 0] = np.clip(coordinates0[:, 0], 0, image0.shape[1] - 1)
    coordinates0[:, 1] = np.clip(coordinates0[:, 1], 0, image0.shape[0] - 1)
    coordinates1[:, 0] = np.clip(coordinates1[:, 0], 0, image1.shape[1] - 1)
    coordinates1[:, 1] = np.clip(coordinates1[:, 1], 0, image1.shape[0] - 1)
    bgr0 = image0[coordinates0[:, 1], coordinates0[:, 0]].astype(np.float64)
    bgr1 = image1[coordinates1[:, 1], coordinates1[:, 0]].astype(np.float64)
    return np.rint(0.5 * (bgr0[:, ::-1] + bgr1[:, ::-1])).astype(np.uint8)


def _relative_pose_errors(
    estimated_R: torch.Tensor,
    estimated_t: torch.Tensor,
    ground_truth0: PinholeCamera,
    ground_truth1: PinholeCamera,
) -> tuple[float, float]:
    relative_R = ground_truth1.R @ ground_truth0.R.T
    relative_t = ground_truth1.t - relative_R @ ground_truth0.t
    cosine_R = ((torch.trace(estimated_R @ relative_R.T) - 1.0) / 2.0).clamp(
        -1.0, 1.0
    )
    direction = relative_t / torch.linalg.vector_norm(relative_t)
    cosine_t = (estimated_t @ direction).clamp(-1.0, 1.0)
    return (
        float(torch.rad2deg(torch.acos(cosine_R))),
        float(torch.rad2deg(torch.acos(cosine_t))),
    )


def _print_report(
    *,
    features,
    matches,
    reconstruction,
    rotation_error_deg: float,
    translation_error_deg: float,
    result_path: Path,
    pointcloud_path: Path,
    pointcloud_plot_path: Path,
    inlier_path: Path,
) -> None:
    triangulation = reconstruction.triangulation
    valid = triangulation.valid_mask
    print(f"features: {len(features[0])} / {len(features[1])}")
    print(f"tentative matches: {len(matches)}")
    print(f"Essential inliers: {reconstruction.verification.num_inliers}")
    print(
        "pose candidate positive-depth counts: "
        f"{reconstruction.relative_pose.positive_depth_counts.tolist()}"
    )
    print(f"finite triangulations: {int(triangulation.finite_mask.sum())}")
    print(f"positive-depth triangulations: {int(triangulation.cheirality_mask.sum())}")
    print(f"reprojection-filter passes: {int(triangulation.reprojection_mask.sum())}")
    print(f"parallax-filter passes: {int(triangulation.parallax_mask.sum())}")
    print(f"valid sparse points: {reconstruction.num_points3d}")
    if reconstruction.num_points3d:
        print(
            "median max reprojection error: "
            f"{float(triangulation.max_reprojection_errors[valid].median()):.4f}px"
        )
        print(
            "median parallax: "
            f"{float(triangulation.parallax_angles_deg[valid].median()):.4f}deg"
        )
    print(f"rotation error vs calibration: {rotation_error_deg:.4f}deg")
    print(f"translation-direction error vs calibration: {translation_error_deg:.4f}deg")
    print("translation scale: unresolved (two-view monocular geometry)")
    print(f"reconstruction: {result_path}")
    print(f"point cloud: {pointcloud_path}")
    print(f"point cloud plot: {pointcloud_plot_path}")
    print(f"valid match visualization: {inlier_path}")


if __name__ == "__main__":
    main()
