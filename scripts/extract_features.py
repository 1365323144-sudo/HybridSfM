"""Extract and visualize SIFT features for one or more images."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from hybridsfm.data import ImageRecord
from hybridsfm.features import SIFTExtractor
from hybridsfm.visualization import draw_keypoints


DEFAULT_IMAGES = (
    Path("data/classical_baseline/box.png"),
    Path("data/classical_baseline/box_in_scene.png"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract SIFT features and save keypoint visualizations."
    )
    parser.add_argument(
        "images",
        nargs="*",
        type=Path,
        default=list(DEFAULT_IMAGES),
        help="Input images; defaults to the OpenCV classical-baseline pair.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/classical_baseline/sift_features"),
    )
    parser.add_argument("--max-num-keypoints", type=int, default=4096)
    parser.add_argument("--max-draw-keypoints", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    extractor = SIFTExtractor(max_num_keypoints=args.max_num_keypoints)

    for image_id, image_path in enumerate(args.images):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"could not read image: {image_path}")

        height, width = image.shape[:2]
        record = ImageRecord(
            image_id=image_id,
            path=image_path,
            size=(width, height),
        )
        features = extractor.extract(image, record)
        arrays = features.as_numpy()

        feature_path = args.output_dir / f"{image_path.stem}_sift.npz"
        np.savez_compressed(
            feature_path,
            image_id=np.asarray(features.image_id, dtype=np.int64),
            image_size=arrays["image_size"],
            keypoints=arrays["keypoints"],
            descriptors=arrays["descriptors"],
            scores=arrays["scores"],
            scales=arrays["scales"],
            orientations=arrays["orientations"],
        )

        visualization = draw_keypoints(
            image,
            features,
            max_keypoints=args.max_draw_keypoints,
            color_order="bgr",
        )
        visualization_path = args.output_dir / f"{image_path.stem}_keypoints.png"
        if not cv2.imwrite(str(visualization_path), visualization):
            raise OSError(f"could not write visualization: {visualization_path}")

        print(
            f"{image_path}: keypoints={len(features)}, "
            f"descriptors={tuple(features.descriptors.shape)}, "
            f"time={features.metadata['elapsed_seconds']:.4f}s"
        )
        print(f"  features: {feature_path}")
        print(f"  visualization: {visualization_path}")


if __name__ == "__main__":
    main()
