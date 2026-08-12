"""OpenCV SIFT adapter for the shared HybridSfM feature contract."""

from __future__ import annotations

from time import perf_counter
from typing import Literal

import cv2
import numpy as np
import torch

from hybridsfm.data import FeatureSet, ImageRecord
from hybridsfm.features.base import FeatureExtractor, ImageInput


class SIFTExtractor(FeatureExtractor):
    """Extract SIFT keypoints and 128-dimensional descriptors on the CPU.

    Args:
        max_num_keypoints: Maximum number of retained keypoints.
        n_octave_layers: Number of layers in each scale-space octave.
        contrast_threshold: Rejects low-contrast candidate keypoints.
        edge_threshold: Rejects edge-like candidate keypoints.
        sigma: Gaussian sigma applied at octave zero.
        color_order: Channel order for three-channel inputs.

    The returned keypoints always use original-image ``(x, y)`` coordinates.
    Scales are measured in pixels, and orientations are stored in radians.
    """

    descriptor_dim = 128

    def __init__(
        self,
        max_num_keypoints: int = 4096,
        n_octave_layers: int = 3,
        contrast_threshold: float = 0.04,
        edge_threshold: float = 10.0,
        sigma: float = 1.6,
        color_order: Literal["bgr", "rgb"] = "bgr",
    ) -> None:
        if max_num_keypoints <= 0:
            raise ValueError("max_num_keypoints must be positive")
        if n_octave_layers <= 0:
            raise ValueError("n_octave_layers must be positive")
        if contrast_threshold <= 0:
            raise ValueError("contrast_threshold must be positive")
        if edge_threshold <= 0:
            raise ValueError("edge_threshold must be positive")
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        if color_order not in {"bgr", "rgb"}:
            raise ValueError("color_order must be 'bgr' or 'rgb'")

        self.max_num_keypoints = max_num_keypoints
        self.n_octave_layers = n_octave_layers
        self.contrast_threshold = contrast_threshold
        self.edge_threshold = edge_threshold
        self.sigma = sigma
        self.color_order = color_order
        self._sift = cv2.SIFT_create(
            nfeatures=max_num_keypoints,
            nOctaveLayers=n_octave_layers,
            contrastThreshold=contrast_threshold,
            edgeThreshold=edge_threshold,
            sigma=sigma,
        )

    @property
    def feature_type(self) -> str:
        return "sift"

    def extract(self, image: ImageInput, image_record: ImageRecord) -> FeatureSet:
        """Extract one unbatched :class:`FeatureSet` from ``image``."""

        gray = self._to_grayscale_uint8(image)
        height, width = gray.shape
        expected = image_record.size
        if (width, height) != (expected.width, expected.height):
            raise ValueError(
                "image size does not match ImageRecord: "
                f"actual={(width, height)}, expected={(expected.width, expected.height)}"
            )

        start = perf_counter()
        keypoints, descriptors = self._sift.detectAndCompute(gray, None)
        elapsed_seconds = perf_counter() - start

        if descriptors is None or not keypoints:
            coordinates = np.empty((0, 2), dtype=np.float32)
            descriptors = np.empty((0, self.descriptor_dim), dtype=np.float32)
            scores = np.empty((0,), dtype=np.float32)
            scales = np.empty((0,), dtype=np.float32)
            orientations = np.empty((0,), dtype=np.float32)
        else:
            coordinates = np.asarray(
                [keypoint.pt for keypoint in keypoints], dtype=np.float32
            ).reshape(-1, 2)
            descriptors = np.asarray(descriptors, dtype=np.float32).reshape(
                -1, self.descriptor_dim
            )
            scores = np.asarray(
                [keypoint.response for keypoint in keypoints], dtype=np.float32
            )
            scales = np.asarray(
                [keypoint.size for keypoint in keypoints], dtype=np.float32
            )
            orientations = np.deg2rad(
                np.asarray(
                    [keypoint.angle for keypoint in keypoints], dtype=np.float32
                )
            ).astype(np.float32, copy=False)

        return FeatureSet(
            image_id=image_record.image_id,
            image_size=image_record.size,
            feature_type=self.feature_type,
            keypoints=coordinates,
            descriptors=descriptors,
            scores=scores,
            scales=scales,
            orientations=orientations,
            metadata={
                "extractor": "opencv_sift",
                "opencv_version": cv2.__version__,
                "elapsed_seconds": elapsed_seconds,
                "max_num_keypoints": self.max_num_keypoints,
                "n_octave_layers": self.n_octave_layers,
                "contrast_threshold": self.contrast_threshold,
                "edge_threshold": self.edge_threshold,
                "sigma": self.sigma,
                "color_order": self.color_order,
            },
        )

    def _to_grayscale_uint8(self, image: ImageInput) -> np.ndarray:
        array = self._to_numpy_image(image)

        if array.ndim == 3 and array.shape[2] == 1:
            array = array[..., 0]
        elif array.ndim == 3 and array.shape[2] == 3:
            conversion = (
                cv2.COLOR_BGR2GRAY
                if self.color_order == "bgr"
                else cv2.COLOR_RGB2GRAY
            )
            array = cv2.cvtColor(array, conversion)
        elif array.ndim != 2:
            raise ValueError(
                "image must have shape [H, W], [H, W, 1], or [H, W, 3]"
            )

        if array.size == 0:
            raise ValueError("image must not be empty")
        if not np.issubdtype(array.dtype, np.number):
            raise ValueError("image must contain numeric pixels")
        if not bool(np.isfinite(array).all()):
            raise ValueError("image must contain only finite pixels")

        if array.dtype != np.uint8:
            array = array.astype(np.float32, copy=False)
            if float(array.min()) >= 0.0 and float(array.max()) <= 1.0:
                array = array * 255.0
            array = np.clip(array, 0.0, 255.0).astype(np.uint8)

        return np.ascontiguousarray(array)

    @staticmethod
    def _to_numpy_image(image: ImageInput) -> np.ndarray:
        if isinstance(image, torch.Tensor):
            array = image.detach().cpu().numpy()
            if array.ndim == 3 and array.shape[0] in {1, 3}:
                array = np.moveaxis(array, 0, -1)
            return array
        if isinstance(image, np.ndarray):
            return image
        raise TypeError("image must be a NumPy array or torch.Tensor")
