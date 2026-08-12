"""Official LightGlue adapter for HybridSfM ``FeatureSet`` objects."""

from __future__ import annotations

from time import perf_counter
from typing import Literal

import torch

from hybridsfm.data import FeatureSet, ImagePair, MatchSet
from hybridsfm.matchers.base import FeatureMatcher

SupportedFeature = Literal["sift", "superpoint"]


class LightGlueMatcher(FeatureMatcher):
    """Match SIFT or SuperPoint features with pretrained LightGlue weights."""

    def __init__(
        self,
        feature_type: SupportedFeature,
        *,
        device: str | torch.device = "auto",
        filter_threshold: float = 0.1,
        depth_confidence: float = 0.95,
        width_confidence: float = 0.99,
        flash: bool = True,
        mixed_precision: bool = False,
        model=None,
    ) -> None:
        if feature_type not in {"sift", "superpoint"}:
            raise ValueError("feature_type must be 'sift' or 'superpoint'")
        if not 0.0 <= filter_threshold <= 1.0:
            raise ValueError("filter_threshold must be in [0, 1]")
        self.feature_type = feature_type
        self.device = _resolve_device(device)
        self.filter_threshold = filter_threshold
        if model is None:
            try:
                from lightglue import LightGlue
            except ImportError as exc:
                raise ImportError(
                    "LightGlueMatcher requires the official LightGlue package"
                ) from exc
            model = LightGlue(
                features=feature_type,
                filter_threshold=filter_threshold,
                depth_confidence=depth_confidence,
                width_confidence=width_confidence,
                flash=flash,
                mp=mixed_precision,
            )
        self._model = model.eval().to(self.device)

    @property
    def matcher_type(self) -> str:
        return "lightglue"

    def match(self, features0: FeatureSet, features1: FeatureSet) -> MatchSet:
        pair = ImagePair(features0.image_id, features1.image_id)
        self._validate_features(features0, features1)
        if len(features0) == 0 or len(features1) == 0:
            return MatchSet(
                pair=pair,
                matcher_type=self.matcher_type,
                indices=torch.empty((0, 2), dtype=torch.int64),
                scores=torch.empty(0, dtype=torch.float32),
                metadata={
                    "feature_type": self.feature_type,
                    "inference_device": str(self.device),
                    "filter_threshold": self.filter_threshold,
                    "elapsed_seconds": 0.0,
                    "num_final_matches": 0,
                },
            )

        data0 = self._prepare(features0)
        data1 = self._prepare(features1)
        _synchronize(self.device)
        start = perf_counter()
        with torch.inference_mode():
            prediction = self._model({"image0": data0, "image1": data1})
        _synchronize(self.device)
        elapsed_seconds = perf_counter() - start
        indices = prediction["matches"][0].detach().to(device="cpu", dtype=torch.int64)
        scores = prediction["scores"][0].detach().to(device="cpu", dtype=torch.float32)
        result = MatchSet(
            pair=pair,
            matcher_type=self.matcher_type,
            indices=indices,
            scores=scores,
            metadata={
                "feature_type": self.feature_type,
                "inference_device": str(self.device),
                "filter_threshold": self.filter_threshold,
                "elapsed_seconds": elapsed_seconds,
                "num_features0": len(features0),
                "num_features1": len(features1),
                "num_final_matches": len(indices),
                "transformer_layers": int(prediction["stop"]),
            },
        )
        result.validate_against(features0, features1)
        return result

    def _validate_features(self, features0: FeatureSet, features1: FeatureSet) -> None:
        for name, features in (("features0", features0), ("features1", features1)):
            if features.feature_type != self.feature_type:
                raise ValueError(
                    f"{name}.feature_type={features.feature_type!r} does not match "
                    f"LightGlue weights for {self.feature_type!r}"
                )
            expected_dim = 128 if self.feature_type == "sift" else 256
            if features.descriptor_dim != expected_dim:
                raise ValueError(
                    f"{name} descriptors must have dimension {expected_dim}"
                )
            if self.feature_type == "sift" and (
                features.scales is None or features.orientations is None
            ):
                raise ValueError("SIFT LightGlue requires scales and orientations")

    def _prepare(self, features: FeatureSet) -> dict[str, torch.Tensor]:
        data = {
            key: value.to(self.device)
            for key, value in features.as_lightglue_input().items()
        }
        if self.feature_type == "sift":
            descriptors = data["descriptors"]
            descriptors = torch.nn.functional.normalize(
                descriptors, p=1, dim=-1, eps=1e-6
            )
            descriptors = descriptors.clamp_min(1e-6).sqrt()
            data["descriptors"] = torch.nn.functional.normalize(
                descriptors, p=2, dim=-1, eps=1e-6
            )
        return data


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
