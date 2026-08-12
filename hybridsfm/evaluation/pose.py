"""Scale- and gauge-invariant camera-pose metrics."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Mapping

import torch

from hybridsfm.geometry.camera import PinholeCamera


@dataclass(frozen=True, slots=True)
class PairPoseError:
    pair: str
    rotation_error_deg: float
    translation_direction_error_deg: float


def evaluate_pairwise_poses(
    estimated: Mapping[int, PinholeCamera],
    ground_truth: Mapping[int, PinholeCamera],
) -> tuple[PairPoseError, ...]:
    """Compare all registered relative poses, avoiding world-frame alignment."""

    common = sorted(set(estimated) & set(ground_truth))
    results = []
    for image0, image1 in combinations(common, 2):
        est_R, est_t = _relative_pose(estimated[image0], estimated[image1])
        gt_R, gt_t = _relative_pose(ground_truth[image0], ground_truth[image1])
        rotation = _rotation_angle_deg(est_R @ gt_R.T)
        translation = _vector_angle_deg(est_t, gt_t)
        results.append(
            PairPoseError(
                pair=f"{image0}-{image1}",
                rotation_error_deg=rotation,
                translation_direction_error_deg=translation,
            )
        )
    return tuple(results)


def summarize_pose_errors(errors: tuple[PairPoseError, ...]) -> dict[str, float]:
    if not errors:
        return {
            "mean_rotation_error_deg": float("nan"),
            "mean_translation_direction_error_deg": float("nan"),
        }
    return {
        "mean_rotation_error_deg": sum(item.rotation_error_deg for item in errors)
        / len(errors),
        "mean_translation_direction_error_deg": sum(
            item.translation_direction_error_deg for item in errors
        )
        / len(errors),
    }


def _relative_pose(camera0: PinholeCamera, camera1: PinholeCamera):
    rotation = camera1.R @ camera0.R.T
    translation = camera1.t - rotation @ camera0.t
    return rotation, translation


def _rotation_angle_deg(rotation: torch.Tensor) -> float:
    cosine = ((torch.trace(rotation) - 1.0) / 2.0).clamp(-1.0, 1.0)
    return float(torch.rad2deg(torch.acos(cosine)))


def _vector_angle_deg(vector0: torch.Tensor, vector1: torch.Tensor) -> float:
    denominator = torch.linalg.vector_norm(vector0) * torch.linalg.vector_norm(vector1)
    if float(denominator) <= torch.finfo(torch.float64).eps:
        return float("nan")
    cosine = (vector0 @ vector1 / denominator).clamp(-1.0, 1.0)
    return float(torch.rad2deg(torch.acos(cosine)))
