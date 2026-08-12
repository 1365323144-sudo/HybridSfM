"""Shared, validated data contracts used across the HybridSfM pipeline.

All array-like fields are normalized to unbatched ``torch.Tensor`` objects.
Coordinates are always expressed in the original image pixel frame as ``(x, y)``.
Batch dimensions required by learned models are added only at adapter boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ArrayLike = torch.Tensor | np.ndarray | Sequence[float] | Sequence[int]


def _as_tensor(
    value: ArrayLike,
    *,
    dtype: torch.dtype,
    name: str,
    device: torch.device | None = None,
) -> torch.Tensor:
    try:
        tensor = torch.as_tensor(value, dtype=dtype, device=device)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{name} cannot be converted to a tensor") from exc
    return tensor.detach().contiguous()


def _require_shape(tensor: torch.Tensor, shape: tuple[int | None, ...], name: str) -> None:
    if tensor.ndim != len(shape):
        raise ValueError(f"{name} must have {len(shape)} dimensions, got {tensor.shape}")
    for actual, expected in zip(tensor.shape, shape):
        if expected is not None and actual != expected:
            raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")


def _require_finite(tensor: torch.Tensor, name: str) -> None:
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must contain only finite values")


@dataclass(frozen=True, slots=True)
class ImageSize:
    """Image dimensions stored in ``(width, height)`` order."""

    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("image width and height must be positive")

    @classmethod
    def from_value(cls, value: ImageSize | Sequence[int]) -> ImageSize:
        if isinstance(value, cls):
            return value
        if len(value) != 2:
            raise ValueError("image_size must contain (width, height)")
        return cls(width=int(value[0]), height=int(value[1]))

    def as_tensor(self, *, device: torch.device | str | None = None) -> torch.Tensor:
        return torch.tensor([self.width, self.height], dtype=torch.float32, device=device)


@dataclass(frozen=True, slots=True)
class ImageRecord:
    """Stable identity and immutable metadata for one input image."""

    image_id: int
    path: Path | str
    size: ImageSize | Sequence[int]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.image_id < 0:
            raise ValueError("image_id must be non-negative")
        object.__setattr__(self, "path", Path(self.path))
        object.__setattr__(self, "size", ImageSize.from_value(self.size))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def name(self) -> str:
        return self.path.name


@dataclass(frozen=True, slots=True)
class ImagePair:
    """An ordered image pair; index column 0 always refers to ``image_id0``."""

    image_id0: int
    image_id1: int

    def __post_init__(self) -> None:
        if self.image_id0 < 0 or self.image_id1 < 0:
            raise ValueError("image IDs must be non-negative")
        if self.image_id0 == self.image_id1:
            raise ValueError("an image cannot be paired with itself")

    @property
    def cache_key(self) -> str:
        return f"{self.image_id0}-{self.image_id1}"

    def reversed(self) -> ImagePair:
        return ImagePair(self.image_id1, self.image_id0)


@dataclass(slots=True)
class FeatureSet:
    """Local features extracted from one image.

    Shapes:
        keypoints: ``[N, 2]`` in original pixel ``(x, y)`` coordinates.
        descriptors: ``[N, D]`` with one row per keypoint.
        scores: ``[N]`` detector confidence.
        scales: optional ``[N]`` scale in pixels.
        orientations: optional ``[N]`` orientation in radians.
    """

    image_id: int
    image_size: ImageSize | Sequence[int]
    feature_type: str
    keypoints: ArrayLike
    descriptors: ArrayLike
    scores: ArrayLike
    scales: ArrayLike | None = None
    orientations: ArrayLike | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.image_id < 0:
            raise ValueError("image_id must be non-negative")
        if not self.feature_type.strip():
            raise ValueError("feature_type must not be empty")

        self.image_size = ImageSize.from_value(self.image_size)
        self.keypoints = _as_tensor(
            self.keypoints, dtype=torch.float32, name="keypoints"
        )
        device = self.keypoints.device
        self.descriptors = _as_tensor(
            self.descriptors,
            dtype=torch.float32,
            name="descriptors",
            device=device,
        )
        self.scores = _as_tensor(
            self.scores, dtype=torch.float32, name="scores", device=device
        )

        _require_shape(self.keypoints, (None, 2), "keypoints")
        _require_shape(self.descriptors, (len(self.keypoints), None), "descriptors")
        _require_shape(self.scores, (len(self.keypoints),), "scores")
        if self.descriptors.shape[1] <= 0:
            raise ValueError("descriptor dimension must be positive")

        self.scales = self._optional_vector(self.scales, "scales", device)
        self.orientations = self._optional_vector(
            self.orientations, "orientations", device
        )
        _require_finite(self.keypoints, "keypoints")
        _require_finite(self.descriptors, "descriptors")
        _require_finite(self.scores, "scores")
        self.metadata = dict(self.metadata)

    def _optional_vector(
        self,
        value: ArrayLike | None,
        name: str,
        device: torch.device,
    ) -> torch.Tensor | None:
        if value is None:
            return None
        tensor = _as_tensor(value, dtype=torch.float32, name=name, device=device)
        _require_shape(tensor, (len(self.keypoints),), name)
        _require_finite(tensor, name)
        return tensor

    def __len__(self) -> int:
        return self.keypoints.shape[0]

    @property
    def descriptor_dim(self) -> int:
        return self.descriptors.shape[1]

    @property
    def device(self) -> torch.device:
        return self.keypoints.device

    def to(self, device: torch.device | str) -> FeatureSet:
        """Return a copy with every tensor moved to ``device``."""

        return replace(
            self,
            keypoints=self.keypoints.to(device),
            descriptors=self.descriptors.to(device),
            scores=self.scores.to(device),
            scales=None if self.scales is None else self.scales.to(device),
            orientations=(
                None if self.orientations is None else self.orientations.to(device)
            ),
        )

    def as_lightglue_input(self) -> dict[str, torch.Tensor]:
        """Adapt the unbatched contract to the official LightGlue input layout."""

        result = {
            "keypoints": self.keypoints.unsqueeze(0),
            "descriptors": self.descriptors.unsqueeze(0),
            "keypoint_scores": self.scores.unsqueeze(0),
            "image_size": self.image_size.as_tensor(device=self.device).unsqueeze(0),
        }
        if self.scales is not None:
            result["scales"] = self.scales.unsqueeze(0)
        if self.orientations is not None:
            result["oris"] = self.orientations.unsqueeze(0)
        return result

    def as_numpy(self) -> dict[str, np.ndarray]:
        """Return CPU NumPy arrays for OpenCV, SciPy, storage, and PyCOLMAP."""

        result = {
            "keypoints": self.keypoints.detach().cpu().numpy(),
            "descriptors": self.descriptors.detach().cpu().numpy(),
            "scores": self.scores.detach().cpu().numpy(),
            "image_size": np.asarray(
                [self.image_size.width, self.image_size.height], dtype=np.int64
            ),
        }
        if self.scales is not None:
            result["scales"] = self.scales.detach().cpu().numpy()
        if self.orientations is not None:
            result["orientations"] = self.orientations.detach().cpu().numpy()
        return result


@dataclass(slots=True)
class MatchSet:
    """Tentative local-feature matches for one ordered image pair."""

    pair: ImagePair
    matcher_type: str
    indices: ArrayLike
    scores: ArrayLike
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.matcher_type.strip():
            raise ValueError("matcher_type must not be empty")
        self.indices = _as_tensor(self.indices, dtype=torch.int64, name="indices")
        self.scores = _as_tensor(
            self.scores,
            dtype=torch.float32,
            name="scores",
            device=self.indices.device,
        )
        _require_shape(self.indices, (None, 2), "indices")
        _require_shape(self.scores, (len(self.indices),), "scores")
        if self.indices.numel() and bool((self.indices < 0).any()):
            raise ValueError("match indices must be non-negative")
        _require_finite(self.scores, "scores")
        self.metadata = dict(self.metadata)

    def __len__(self) -> int:
        return self.indices.shape[0]

    @property
    def device(self) -> torch.device:
        return self.indices.device

    def to(self, device: torch.device | str) -> MatchSet:
        return replace(
            self,
            indices=self.indices.to(device),
            scores=self.scores.to(device),
        )

    def validate_against(self, features0: FeatureSet, features1: FeatureSet) -> None:
        """Validate pair identity and keypoint index bounds."""

        if features0.image_id != self.pair.image_id0:
            raise ValueError("features0 does not match pair.image_id0")
        if features1.image_id != self.pair.image_id1:
            raise ValueError("features1 does not match pair.image_id1")
        if len(self) == 0:
            return
        if int(self.indices[:, 0].max()) >= len(features0):
            raise ValueError("indices[:, 0] contains an out-of-range keypoint index")
        if int(self.indices[:, 1].max()) >= len(features1):
            raise ValueError("indices[:, 1] contains an out-of-range keypoint index")

    def filtered(self, mask: ArrayLike) -> MatchSet:
        bool_mask = _as_tensor(
            mask, dtype=torch.bool, name="mask", device=self.indices.device
        )
        _require_shape(bool_mask, (len(self),), "mask")
        return replace(
            self,
            indices=self.indices[bool_mask],
            scores=self.scores[bool_mask],
        )


class GeometryModel(str, Enum):
    ESSENTIAL = "essential"
    FUNDAMENTAL = "fundamental"
    HOMOGRAPHY = "homography"


@dataclass(slots=True)
class GeometricVerification:
    """A robustly estimated two-view model and its support among matches."""

    matches: MatchSet
    model_type: GeometryModel | str
    model: ArrayLike
    inlier_mask: ArrayLike
    errors: ArrayLike
    threshold_px: float
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.model_type = GeometryModel(self.model_type)
        if self.threshold_px <= 0:
            raise ValueError("threshold_px must be positive")
        device = self.matches.device
        self.model = _as_tensor(
            self.model, dtype=torch.float64, name="model", device=device
        )
        self.inlier_mask = _as_tensor(
            self.inlier_mask, dtype=torch.bool, name="inlier_mask", device=device
        )
        self.errors = _as_tensor(
            self.errors, dtype=torch.float64, name="errors", device=device
        )
        _require_shape(self.model, (3, 3), "model")
        _require_shape(self.inlier_mask, (len(self.matches),), "inlier_mask")
        _require_shape(self.errors, (len(self.matches),), "errors")
        _require_finite(self.model, "model")
        if bool(torch.isnan(self.errors).any()):
            raise ValueError("errors must not contain NaN")
        self.metadata = dict(self.metadata)

    @property
    def num_inliers(self) -> int:
        return int(self.inlier_mask.sum())

    @property
    def inlier_ratio(self) -> float:
        return self.num_inliers / len(self.matches) if len(self.matches) else 0.0

    @property
    def inlier_matches(self) -> MatchSet:
        return self.matches.filtered(self.inlier_mask)
