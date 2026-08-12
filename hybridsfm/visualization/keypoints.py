"""Local-keypoint visualization utilities."""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from hybridsfm.data import FeatureSet


def draw_keypoints(
    image: np.ndarray,
    features: FeatureSet,
    *,
    max_keypoints: int | None = 300,
    color_order: Literal["bgr", "rgb"] = "bgr",
    color: tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """Draw the strongest keypoints with their SIFT scale and orientation.

    The returned visualization is always a BGR ``uint8`` image suitable for
    ``cv2.imwrite``. The original :class:`FeatureSet` is not modified.
    """

    canvas = _as_bgr_uint8(image, color_order=color_order)
    height, width = canvas.shape[:2]
    expected = features.image_size
    if (width, height) != (expected.width, expected.height):
        raise ValueError(
            "image size does not match FeatureSet: "
            f"actual={(width, height)}, expected={(expected.width, expected.height)}"
        )
    if max_keypoints is not None and max_keypoints <= 0:
        raise ValueError("max_keypoints must be positive or None")

    keypoints = features.keypoints.detach().cpu().numpy()
    scores = features.scores.detach().cpu().numpy()
    scales = (
        None
        if features.scales is None
        else features.scales.detach().cpu().numpy()
    )
    orientations = (
        None
        if features.orientations is None
        else features.orientations.detach().cpu().numpy()
    )

    order = np.argsort(-scores, kind="stable")
    if max_keypoints is not None:
        order = order[:max_keypoints]

    drawable = []
    for index in order:
        x, y = keypoints[index]
        size = 3.0 if scales is None else max(float(scales[index]), 1.0)
        angle = (
            -1.0
            if orientations is None
            else float(np.rad2deg(orientations[index]) % 360.0)
        )
        drawable.append(
            cv2.KeyPoint(
                float(x),
                float(y),
                size,
                angle,
                float(scores[index]),
            )
        )

    canvas = cv2.drawKeypoints(
        canvas,
        drawable,
        None,
        color=color,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    label = f"{features.feature_type.upper()}: {len(features)} total / {len(order)} drawn"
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


def _as_bgr_uint8(
    image: np.ndarray, *, color_order: Literal["bgr", "rgb"]
) -> np.ndarray:
    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("image must not be empty")
    if array.ndim == 2:
        array = cv2.cvtColor(_as_uint8(array), cv2.COLOR_GRAY2BGR)
    elif array.ndim == 3 and array.shape[2] == 1:
        array = cv2.cvtColor(_as_uint8(array[..., 0]), cv2.COLOR_GRAY2BGR)
    elif array.ndim == 3 and array.shape[2] == 3:
        array = _as_uint8(array)
        if color_order == "rgb":
            array = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
        elif color_order != "bgr":
            raise ValueError("color_order must be 'bgr' or 'rgb'")
    else:
        raise ValueError("image must have shape [H, W], [H, W, 1], or [H, W, 3]")
    return np.ascontiguousarray(array)


def _as_uint8(array: np.ndarray) -> np.ndarray:
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError("image must contain numeric pixels")
    if not bool(np.isfinite(array).all()):
        raise ValueError("image must contain only finite pixels")
    if array.dtype == np.uint8:
        return array
    converted = array.astype(np.float32, copy=False)
    if float(converted.min()) >= 0.0 and float(converted.max()) <= 1.0:
        converted = converted * 255.0
    return np.clip(converted, 0.0, 255.0).astype(np.uint8)

