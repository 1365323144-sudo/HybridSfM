"""Backend-independent feature extraction and matching pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from time import perf_counter
from typing import Mapping, Sequence

import numpy as np
import torch

from hybridsfm.data import FeatureSet, ImageRecord, MatchSet
from hybridsfm.features import SIFTExtractor, SuperPointExtractor
from hybridsfm.matchers import LightGlueMatcher, NearestNeighborMatcher


@dataclass(frozen=True, slots=True)
class FrontendConfig:
    name: str
    feature_type: str
    matcher_type: str
    device: str = "auto"
    max_num_keypoints: int = 5000
    ratio_threshold: float = 0.8
    superpoint_resize: int = 1024
    superpoint_detection_threshold: float = 0.0005
    lightglue_filter_threshold: float = 0.1
    lightglue_depth_confidence: float = 0.95
    lightglue_width_confidence: float = 0.99
    pair_window: int = 0

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> FrontendConfig:
        return cls(
            name=str(values.get("experiment_name", "frontend")),
            feature_type=str(values.get("feature_type", "sift")),
            matcher_type=str(values.get("matcher_type", "nearest_neighbor")),
            device=str(values.get("device", "auto")),
            max_num_keypoints=int(values.get("max_num_keypoints", 5000)),
            ratio_threshold=float(values.get("ratio_threshold", 0.8)),
            superpoint_resize=int(values.get("superpoint_resize", 1024)),
            superpoint_detection_threshold=float(
                values.get("superpoint_detection_threshold", 0.0005)
            ),
            lightglue_filter_threshold=float(
                values.get("lightglue_filter_threshold", 0.1)
            ),
            lightglue_depth_confidence=float(
                values.get("lightglue_depth_confidence", 0.95)
            ),
            lightglue_width_confidence=float(
                values.get("lightglue_width_confidence", 0.99)
            ),
            pair_window=int(values.get("pair_window", 0)),
        )

    def __post_init__(self) -> None:
        if self.feature_type not in {"sift", "superpoint"}:
            raise ValueError(f"unsupported feature type: {self.feature_type}")
        if self.matcher_type not in {"nearest_neighbor", "lightglue"}:
            raise ValueError(f"unsupported matcher type: {self.matcher_type}")
        if self.matcher_type == "nearest_neighbor" and self.feature_type != "sift":
            raise ValueError("the classical nearest-neighbor baseline expects SIFT")
        if self.max_num_keypoints < 1 or self.pair_window < 0:
            raise ValueError("invalid frontend keypoint/pair settings")


@dataclass(frozen=True, slots=True)
class FrontendRun:
    config: FrontendConfig
    features: dict[int, FeatureSet]
    pair_matches: tuple[MatchSet, ...]
    extraction_seconds: float
    matching_seconds: float

    @property
    def total_seconds(self) -> float:
        return self.extraction_seconds + self.matching_seconds


def run_frontend(
    image_paths: Sequence[Path | str],
    images: Sequence[np.ndarray],
    config: FrontendConfig,
) -> FrontendRun:
    """Compute the shared front-end data once for both geometry backends."""

    if len(image_paths) != len(images) or len(images) < 2:
        raise ValueError("image_paths and images must have equal length >= 2")
    extractor, matcher = build_frontend(config)
    _synchronize_cuda()
    extraction_start = perf_counter()
    features = {}
    for image_id, (path, image) in enumerate(zip(image_paths, images)):
        height, width = image.shape[:2]
        features[image_id] = extractor.extract(
            image,
            ImageRecord(image_id=image_id, path=path, size=(width, height)),
        )
    _synchronize_cuda()
    extraction_seconds = perf_counter() - extraction_start

    _synchronize_cuda()
    matching_start = perf_counter()
    matches = []
    for image0, image1 in combinations(sorted(features), 2):
        if config.pair_window and image1 - image0 > config.pair_window:
            continue
        matches.append(matcher.match(features[image0], features[image1]))
    _synchronize_cuda()
    matching_seconds = perf_counter() - matching_start
    return FrontendRun(
        config=config,
        features=features,
        pair_matches=tuple(matches),
        extraction_seconds=extraction_seconds,
        matching_seconds=matching_seconds,
    )


def build_frontend(config: FrontendConfig):
    if config.feature_type == "sift":
        extractor = SIFTExtractor(max_num_keypoints=config.max_num_keypoints)
    else:
        extractor = SuperPointExtractor(
            max_num_keypoints=config.max_num_keypoints,
            detection_threshold=config.superpoint_detection_threshold,
            resize=None if config.superpoint_resize == 0 else config.superpoint_resize,
            device=config.device,
        )

    if config.matcher_type == "nearest_neighbor":
        matcher = NearestNeighborMatcher(
            ratio_threshold=config.ratio_threshold, mutual_check=True
        )
    else:
        matcher = LightGlueMatcher(
            config.feature_type,
            device=config.device,
            filter_threshold=config.lightglue_filter_threshold,
            depth_confidence=config.lightglue_depth_confidence,
            width_confidence=config.lightglue_width_confidence,
        )
    return extractor, matcher


def _synchronize_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
