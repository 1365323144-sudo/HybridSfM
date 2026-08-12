"""Tentative local-feature match visualization."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from hybridsfm.data import FeatureSet, GeometricVerification, GeometryModel, MatchSet
from hybridsfm.geometry.homography import project_homography
from hybridsfm.visualization.keypoints import _as_bgr_uint8


def draw_matches(
    image0: np.ndarray,
    image1: np.ndarray,
    features0: FeatureSet,
    features1: FeatureSet,
    matches: MatchSet,
    *,
    max_matches: int | None = 150,
    color_order: Literal["bgr", "rgb"] = "bgr",
) -> np.ndarray:
    """Draw the highest-confidence tentative matches on a side-by-side canvas."""

    matches.validate_against(features0, features1)
    if max_matches is not None and max_matches <= 0:
        raise ValueError("max_matches must be positive or None")

    left = _as_bgr_uint8(image0, color_order=color_order)
    right = _as_bgr_uint8(image1, color_order=color_order)
    _validate_image_size(left, features0, "image0")
    _validate_image_size(right, features1, "image1")

    height = max(left.shape[0], right.shape[0])
    width0, width1 = left.shape[1], right.shape[1]
    canvas = np.zeros((height, width0 + width1, 3), dtype=np.uint8)
    canvas[: left.shape[0], :width0] = left
    canvas[: right.shape[0], width0:] = right

    order = matches.scores.argsort(descending=True, stable=True)
    if max_matches is not None:
        order = order[:max_matches]
    selected = matches.indices[order].detach().cpu().numpy()
    points0 = features0.keypoints.detach().cpu().numpy()
    points1 = features1.keypoints.detach().cpu().numpy()

    generator = np.random.default_rng(7)
    colors = generator.integers(64, 256, size=(len(selected), 3), dtype=np.uint8)
    for (index0, index1), color_array in zip(selected, colors):
        point0 = tuple(np.rint(points0[index0]).astype(int))
        point1_array = np.rint(points1[index1]).astype(int)
        point1 = (int(point1_array[0] + width0), int(point1_array[1]))
        color = tuple(int(channel) for channel in color_array)
        cv2.line(canvas, point0, point1, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, point0, 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, point1, 3, color, -1, cv2.LINE_AA)

    ratio = matches.metadata.get("ratio_threshold", "?")
    if isinstance(ratio, (int, float)):
        ratio = f"{ratio:g}"
    mutual = matches.metadata.get("mutual_check", False)
    label = (
        f"SIFT + NN: {len(matches)} matches / {len(selected)} drawn | "
        f"ratio={ratio} | mutual={mutual}"
    )
    cv2.putText(
        canvas,
        label,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        label,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def draw_homography_verification(
    image0: np.ndarray,
    image1: np.ndarray,
    features0: FeatureSet,
    features1: FeatureSet,
    verification: GeometricVerification,
    *,
    max_matches: int | None = 200,
    color_order: Literal["bgr", "rgb"] = "bgr",
    source_polygon: np.ndarray | None = None,
) -> np.ndarray:
    """Draw Homography inliers/outliers and the projected source polygon."""

    if verification.model_type is not GeometryModel.HOMOGRAPHY:
        raise ValueError("verification model must be a homography")
    matches = verification.matches
    matches.validate_against(features0, features1)
    if max_matches is not None and max_matches <= 0:
        raise ValueError("max_matches must be positive or None")

    left = _as_bgr_uint8(image0, color_order=color_order)
    right = _as_bgr_uint8(image1, color_order=color_order)
    _validate_image_size(left, features0, "image0")
    _validate_image_size(right, features1, "image1")
    height = max(left.shape[0], right.shape[0])
    width0, width1 = left.shape[1], right.shape[1]
    canvas = np.zeros((height, width0 + width1, 3), dtype=np.uint8)
    canvas[: left.shape[0], :width0] = left
    canvas[: right.shape[0], width0:] = right

    order = matches.scores.argsort(descending=True, stable=True)
    if max_matches is not None:
        order = order[:max_matches]
    selected = matches.indices[order].detach().cpu().numpy()
    selected_inliers = verification.inlier_mask[order].detach().cpu().numpy()
    points0 = features0.keypoints.detach().cpu().numpy()
    points1 = features1.keypoints.detach().cpu().numpy()

    for is_inlier in (False, True):
        color = (60, 220, 60) if is_inlier else (40, 40, 240)
        thickness = 1
        for (index0, index1), selected_is_inlier in zip(selected, selected_inliers):
            if bool(selected_is_inlier) is not is_inlier:
                continue
            point0 = tuple(np.rint(points0[index0]).astype(int))
            point1_array = np.rint(points1[index1]).astype(int)
            point1 = (int(point1_array[0] + width0), int(point1_array[1]))
            cv2.line(canvas, point0, point1, color, thickness, cv2.LINE_AA)
            cv2.circle(canvas, point0, 3, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, point1, 3, color, -1, cv2.LINE_AA)

    if source_polygon is None:
        source_polygon = np.asarray(
            [
                [0.0, 0.0],
                [left.shape[1] - 1.0, 0.0],
                [left.shape[1] - 1.0, left.shape[0] - 1.0],
                [0.0, left.shape[0] - 1.0],
            ],
            dtype=np.float64,
        )
    source_tensor = verification.model.new_tensor(source_polygon)
    projected, valid = project_homography(source_tensor, verification.model)
    if bool(valid.all()):
        source_draw = np.rint(source_polygon).astype(np.int32).reshape(-1, 1, 2)
        projected_draw = np.rint(projected.detach().cpu().numpy()).astype(np.int32)
        projected_draw[:, 0] += width0
        projected_draw = projected_draw.reshape(-1, 1, 2)
        cv2.polylines(canvas, [source_draw], True, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.polylines(canvas, [projected_draw], True, (0, 255, 255), 2, cv2.LINE_AA)

    label = (
        f"Homography RANSAC: {verification.num_inliers}/{len(matches)} inliers "
        f"({verification.inlier_ratio:.1%}) | threshold={verification.threshold_px:g}px"
    )
    cv2.putText(
        canvas,
        label,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        label,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _validate_image_size(
    image: np.ndarray, features: FeatureSet, name: str
) -> None:
    height, width = image.shape[:2]
    expected = features.image_size
    if (width, height) != (expected.width, expected.height):
        raise ValueError(
            f"{name} size does not match FeatureSet: "
            f"actual={(width, height)}, expected={(expected.width, expected.height)}"
        )
