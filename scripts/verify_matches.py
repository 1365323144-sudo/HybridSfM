"""Verify SIFT nearest-neighbor matches with a planar Homography RANSAC."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from hybridsfm.data import FeatureSet, ImagePair, MatchSet
from hybridsfm.geometry import project_homography, verify_homography
from hybridsfm.visualization import draw_homography_verification, draw_matches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate a planar homography from cached tentative matches."
    )
    parser.add_argument(
        "image0",
        nargs="?",
        type=Path,
        default=Path("data/classical_baseline/box.png"),
    )
    parser.add_argument(
        "image1",
        nargs="?",
        type=Path,
        default=Path("data/classical_baseline/box_in_scene.png"),
    )
    parser.add_argument(
        "--feature-dir",
        type=Path,
        default=Path("runs/classical_baseline/sift_features"),
    )
    parser.add_argument(
        "--match-dir",
        type=Path,
        default=Path("runs/classical_baseline/sift_nn"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/classical_baseline/homography"),
    )
    parser.add_argument("--threshold-px", type=float, default=3.0)
    parser.add_argument("--confidence", type=float, default=0.999)
    parser.add_argument("--max-iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-draw-matches", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image0 = _read_image(args.image0)
    image1 = _read_image(args.image1)
    feature_path0 = args.feature_dir / f"{args.image0.stem}_sift.npz"
    feature_path1 = args.feature_dir / f"{args.image1.stem}_sift.npz"
    stem = f"{args.image0.stem}__{args.image1.stem}"
    match_path = args.match_dir / f"{stem}_matches.npz"
    features0 = _load_sift_features(feature_path0)
    features1 = _load_sift_features(feature_path1)
    matches = _load_matches(match_path)

    verification = verify_homography(
        features0,
        features1,
        matches,
        threshold_px=args.threshold_px,
        confidence=args.confidence,
        max_iterations=args.max_iterations,
        seed=args.seed,
    )

    corners0 = torch.tensor(
        [
            [0.0, 0.0],
            [features0.image_size.width - 1.0, 0.0],
            [features0.image_size.width - 1.0, features0.image_size.height - 1.0],
            [0.0, features0.image_size.height - 1.0],
        ],
        dtype=torch.float64,
    )
    corners1, valid_corners = project_homography(corners0, verification.model)
    if not bool(valid_corners.all()):
        raise RuntimeError("estimated homography maps a source corner to infinity")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    verification_path = args.output_dir / f"{stem}_homography.npz"
    np.savez_compressed(
        verification_path,
        image_id0=np.asarray(matches.pair.image_id0, dtype=np.int64),
        image_id1=np.asarray(matches.pair.image_id1, dtype=np.int64),
        model_type=np.asarray("homography"),
        model=verification.model.detach().cpu().numpy(),
        inlier_mask=verification.inlier_mask.detach().cpu().numpy(),
        errors=verification.errors.detach().cpu().numpy(),
        threshold_px=np.asarray(verification.threshold_px, dtype=np.float64),
        source_corners=corners0.numpy(),
        projected_corners=corners1.detach().cpu().numpy(),
        iterations=np.asarray(verification.metadata["iterations"], dtype=np.int64),
        seed=np.asarray(args.seed, dtype=np.int64),
    )

    classification = draw_homography_verification(
        image0,
        image1,
        features0,
        features1,
        verification,
        max_matches=args.max_draw_matches,
    )
    classification_path = args.output_dir / f"{stem}_verification.png"
    if not cv2.imwrite(str(classification_path), classification):
        raise OSError(f"could not write visualization: {classification_path}")

    inlier_visualization = draw_matches(
        image0,
        image1,
        features0,
        features1,
        verification.inlier_matches,
        max_matches=args.max_draw_matches,
    )
    inlier_path = args.output_dir / f"{stem}_inliers.png"
    if not cv2.imwrite(str(inlier_path), inlier_visualization):
        raise OSError(f"could not write visualization: {inlier_path}")

    inlier_errors = verification.errors[verification.inlier_mask]
    print("H_01:")
    print(verification.model.detach().cpu().numpy())
    print(f"tentative matches: {len(matches)}")
    print(f"homography inliers: {verification.num_inliers}")
    print(f"inlier ratio: {verification.inlier_ratio:.2%}")
    print(f"median inlier error: {float(inlier_errors.median()):.4f}px")
    print(f"mean inlier error: {float(inlier_errors.mean()):.4f}px")
    print(f"RANSAC iterations: {verification.metadata['iterations']}")
    print(f"verification: {verification_path}")
    print(f"classification: {classification_path}")
    print(f"inliers: {inlier_path}")


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return image


def _load_sift_features(path: Path) -> FeatureSet:
    if not path.is_file():
        raise FileNotFoundError(f"feature cache does not exist: {path}")
    with np.load(path, allow_pickle=False) as data:
        return FeatureSet(
            image_id=int(data["image_id"]),
            image_size=tuple(int(value) for value in data["image_size"]),
            feature_type="sift",
            keypoints=data["keypoints"],
            descriptors=data["descriptors"],
            scores=data["scores"],
            scales=data["scales"],
            orientations=data["orientations"],
            metadata={"cache_path": str(path)},
        )


def _load_matches(path: Path) -> MatchSet:
    if not path.is_file():
        raise FileNotFoundError(f"match cache does not exist: {path}")
    with np.load(path, allow_pickle=False) as data:
        return MatchSet(
            pair=ImagePair(int(data["image_id0"]), int(data["image_id1"])),
            matcher_type=str(data["matcher_type"]),
            indices=data["indices"],
            scores=data["scores"],
            metadata={
                "ratio_threshold": float(data["ratio_threshold"]),
                "mutual_check": bool(data["mutual_check"]),
                "cache_path": str(path),
            },
        )


if __name__ == "__main__":
    main()

