"""Official SuperPoint adapter for the shared HybridSfM feature contract."""

from __future__ import annotations

from time import perf_counter
from typing import Literal

import numpy as np
import torch

from hybridsfm.data import FeatureSet, ImageRecord
from hybridsfm.features.base import FeatureExtractor, ImageInput


class SuperPointExtractor(FeatureExtractor):
    """Run the pretrained official SuperPoint model and return ``FeatureSet``.

    Neural inference runs on ``device`` while results are moved back to CPU.
    Keeping the public feature contract on CPU lets the float64 geometry backend
    use the same code path as the SIFT baseline.
    """

    descriptor_dim = 256

    def __init__(
        self,
        max_num_keypoints: int = 4096,
        detection_threshold: float = 0.0005,
        nms_radius: int = 4,
        remove_borders: int = 4,
        resize: int | None = 1024,
        device: str | torch.device = "auto",
        color_order: Literal["bgr", "rgb"] = "bgr",
        *,
        model=None,
    ) -> None:
        if max_num_keypoints <= 0:
            raise ValueError("max_num_keypoints must be positive")
        if detection_threshold <= 0:
            raise ValueError("detection_threshold must be positive")
        if nms_radius < 0 or remove_borders < 0:
            raise ValueError("nms_radius and remove_borders must be non-negative")
        if resize is not None and resize <= 0:
            raise ValueError("resize must be positive or None")
        if color_order not in {"bgr", "rgb"}:
            raise ValueError("color_order must be 'bgr' or 'rgb'")

        self.max_num_keypoints = max_num_keypoints
        self.detection_threshold = detection_threshold
        self.nms_radius = nms_radius
        self.remove_borders = remove_borders
        self.resize = resize
        self.device = _resolve_device(device)
        self.color_order = color_order
        if model is None:
            try:
                from lightglue import SuperPoint
            except ImportError as exc:
                raise ImportError(
                    "SuperPointExtractor requires the official LightGlue package"
                ) from exc
            model = SuperPoint(
                max_num_keypoints=max_num_keypoints,
                detection_threshold=detection_threshold,
                nms_radius=nms_radius,
                remove_borders=remove_borders,
            )
        self._model = model.eval().to(self.device)

    @property
    def feature_type(self) -> str:
        return "superpoint"

    def extract(self, image: ImageInput, image_record: ImageRecord) -> FeatureSet:
        tensor = self._to_rgb_tensor(image)
        height, width = tensor.shape[-2:]
        expected = image_record.size
        if (width, height) != (expected.width, expected.height):
            raise ValueError(
                "image size does not match ImageRecord: "
                f"actual={(width, height)}, expected={(expected.width, expected.height)}"
            )
        tensor = tensor.to(self.device)
        _synchronize(self.device)
        start = perf_counter()
        with torch.inference_mode():
            prediction = self._model.extract(tensor, resize=self.resize)
        _synchronize(self.device)
        elapsed_seconds = perf_counter() - start

        keypoints = prediction["keypoints"][0].detach().cpu()
        descriptors = prediction["descriptors"][0].detach().cpu()
        scores = prediction["keypoint_scores"][0].detach().cpu()
        return FeatureSet(
            image_id=image_record.image_id,
            image_size=image_record.size,
            feature_type=self.feature_type,
            keypoints=keypoints,
            descriptors=descriptors,
            scores=scores,
            metadata={
                "extractor": "official_superpoint",
                "inference_device": str(self.device),
                "elapsed_seconds": elapsed_seconds,
                "max_num_keypoints": self.max_num_keypoints,
                "detection_threshold": self.detection_threshold,
                "nms_radius": self.nms_radius,
                "remove_borders": self.remove_borders,
                "resize": self.resize,
            },
        )

    def _to_rgb_tensor(self, image: ImageInput) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            tensor = image.detach().cpu()
            if tensor.ndim == 2:
                tensor = tensor.unsqueeze(0)
            elif tensor.ndim == 3 and tensor.shape[-1] in {1, 3}:
                tensor = tensor.permute(2, 0, 1)
            elif tensor.ndim != 3 or tensor.shape[0] not in {1, 3}:
                raise ValueError("image must be grayscale, HWC, or CHW with 1/3 channels")
            tensor = tensor.to(torch.float32)
            if tensor.numel() and float(tensor.max()) > 1.0:
                tensor = tensor / 255.0
        elif isinstance(image, np.ndarray):
            array = np.asarray(image)
            if array.ndim == 2:
                array = array[..., None]
            if array.ndim != 3 or array.shape[2] not in {1, 3}:
                raise ValueError("image must have shape [H, W], [H, W, 1], or [H, W, 3]")
            if not bool(np.isfinite(array).all()):
                raise ValueError("image must contain only finite pixels")
            if array.shape[2] == 3 and self.color_order == "bgr":
                array = array[..., ::-1].copy()
            tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)
            tensor = tensor.to(torch.float32)
            if tensor.numel() and float(tensor.max()) > 1.0:
                tensor = tensor / 255.0
        else:
            raise TypeError("image must be a NumPy array or torch.Tensor")
        if tensor.numel() == 0 or not bool(torch.isfinite(tensor).all()):
            raise ValueError("image must be non-empty and finite")
        if bool((tensor < 0).any()) or bool((tensor > 1).any()):
            raise ValueError("normalized image values must lie in [0, 1]")
        if tensor.shape[0] == 1:
            tensor = tensor.expand(3, -1, -1)
        return tensor.contiguous()


def _resolve_device(device: str | torch.device) -> torch.device:
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    return resolved


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
