"""Matching-quality metrics that do not depend on an SfM backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

from hybridsfm.data import FeatureSet, MatchSet
from hybridsfm.geometry.camera import PinholeCamera


@dataclass(frozen=True, slots=True)
class PairMatchingMetrics:
    pair: str
    num_matches: int
    num_gt_epipolar_inliers: int
    gt_epipolar_precision: float
    median_sampson_error_px: float


def evaluate_matches_with_known_poses(
    features: Mapping[int, FeatureSet],
    pair_matches: Sequence[MatchSet],
    ground_truth_cameras: Mapping[int, PinholeCamera],
    *,
    threshold_px: float = 1.5,
) -> tuple[PairMatchingMetrics, ...]:
    """Classify tentative matches using the calibrated ground-truth epipolar line."""

    if threshold_px <= 0:
        raise ValueError("threshold_px must be positive")
    results = []
    for matches in pair_matches:
        image0, image1 = matches.pair.image_id0, matches.pair.image_id1
        camera0 = ground_truth_cameras[image0]
        camera1 = ground_truth_cameras[image1]
        relative_R = camera1.R @ camera0.R.T
        relative_t = camera1.t - relative_R @ camera0.t
        essential = _skew(relative_t) @ relative_R
        fundamental = (
            torch.linalg.inv(camera1.K).T
            @ essential
            @ torch.linalg.inv(camera0.K)
        )
        points0 = features[image0].keypoints[matches.indices[:, 0]].to(torch.float64)
        points1 = features[image1].keypoints[matches.indices[:, 1]].to(torch.float64)
        errors = sampson_errors_px(points0, points1, fundamental)
        inliers = errors <= threshold_px
        count = int(inliers.sum())
        results.append(
            PairMatchingMetrics(
                pair=matches.pair.cache_key,
                num_matches=len(matches),
                num_gt_epipolar_inliers=count,
                gt_epipolar_precision=count / len(matches) if len(matches) else 0.0,
                median_sampson_error_px=(
                    float(errors.median()) if len(errors) else float("nan")
                ),
            )
        )
    return tuple(results)


def sampson_errors_px(
    points0: torch.Tensor, points1: torch.Tensor, fundamental: torch.Tensor
) -> torch.Tensor:
    """Return first-order point-to-epipolar-constraint errors in pixels."""

    points0 = torch.as_tensor(points0, dtype=torch.float64)
    points1 = torch.as_tensor(points1, dtype=torch.float64, device=points0.device)
    F = torch.as_tensor(fundamental, dtype=torch.float64, device=points0.device)
    if points0.shape != points1.shape or points0.ndim != 2 or points0.shape[1] != 2:
        raise ValueError("points0 and points1 must both have shape [N, 2]")
    ones = torch.ones((len(points0), 1), dtype=torch.float64, device=points0.device)
    x0 = torch.cat((points0, ones), dim=1)
    x1 = torch.cat((points1, ones), dim=1)
    Fx0 = x0 @ F.T
    Ftx1 = x1 @ F
    residual = (x1 * Fx0).sum(dim=1)
    denominator = (
        Fx0[:, 0].square()
        + Fx0[:, 1].square()
        + Ftx1[:, 0].square()
        + Ftx1[:, 1].square()
    ).clamp_min(torch.finfo(torch.float64).eps)
    return residual.abs() / denominator.sqrt()


def _skew(vector: torch.Tensor) -> torch.Tensor:
    x, y, z = vector
    return torch.stack(
        (
            torch.stack((x * 0, -z, y)),
            torch.stack((z, y * 0, -x)),
            torch.stack((-y, x, z * 0)),
        )
    )
