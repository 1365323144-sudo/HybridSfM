"""Run the SIFT + nearest-neighbor classical matching baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from hybridsfm.data import FeatureSet
from hybridsfm.matchers import NearestNeighborMatcher
from hybridsfm.visualization import draw_matches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract SIFT features and match an ordered image pair."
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
        help="Directory containing <image-stem>_sift.npz files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/classical_baseline/sift_nn"),
    )
    parser.add_argument("--ratio-threshold", type=float, default=0.8)
    parser.add_argument("--chunk-size", type=int, default=2048)
    parser.add_argument("--max-draw-matches", type=int, default=150)
    parser.add_argument("--no-mutual-check", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image0 = _read_image(args.image0)
    image1 = _read_image(args.image1)
    feature_path0 = args.feature_dir / f"{args.image0.stem}_sift.npz"
    feature_path1 = args.feature_dir / f"{args.image1.stem}_sift.npz"
    features0 = _load_sift_features(feature_path0)
    features1 = _load_sift_features(feature_path1)

    matcher = NearestNeighborMatcher(
        ratio_threshold=args.ratio_threshold,
        mutual_check=not args.no_mutual_check,
        chunk_size=args.chunk_size,
    )
    matches = matcher.match(features0, features1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.image0.stem}__{args.image1.stem}"
    match_path = args.output_dir / f"{stem}_matches.npz"
    np.savez_compressed(
        match_path,
        image_id0=np.asarray(matches.pair.image_id0, dtype=np.int64),
        image_id1=np.asarray(matches.pair.image_id1, dtype=np.int64),
        matcher_type=np.asarray(matches.matcher_type),
        indices=matches.indices.detach().cpu().numpy(),
        scores=matches.scores.detach().cpu().numpy(),
        ratio_threshold=np.asarray(args.ratio_threshold, dtype=np.float32),
        mutual_check=np.asarray(not args.no_mutual_check, dtype=np.bool_),
    )

    visualization = draw_matches(
        image0,
        image1,
        features0,
        features1,
        matches,
        max_matches=args.max_draw_matches,
    )
    visualization_path = args.output_dir / f"{stem}_matches.png"
    if not cv2.imwrite(str(visualization_path), visualization):
        raise OSError(f"could not write visualization: {visualization_path}")

    metadata = matches.metadata
    print(f"image0 features: {len(features0)}")
    print(f"image1 features: {len(features1)}")
    print(f"feature cache 0: {feature_path0}")
    print(f"feature cache 1: {feature_path1}")
    print(f"raw nearest-neighbor candidates: {metadata['num_raw_candidates']}")
    print(f"after ratio test: {metadata['num_ratio_matches']}")
    print(f"after mutual check: {metadata['num_final_matches']}")
    print(f"matching time: {metadata['elapsed_seconds']:.4f}s")
    print(f"matches: {match_path}")
    print(f"visualization: {visualization_path}")


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return image


def _load_sift_features(path: Path) -> FeatureSet:
    if not path.is_file():
        raise FileNotFoundError(
            f"feature cache does not exist: {path}; run scripts.extract_features first"
        )
    with np.load(path, allow_pickle=False) as data:
        required = {
            "image_id",
            "image_size",
            "keypoints",
            "descriptors",
            "scores",
            "scales",
            "orientations",
        }
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"feature cache {path} is missing keys: {sorted(missing)}")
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


if __name__ == "__main__":
    main()
