"""Relative-pose recovery from an Essential matrix."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.geometry.epipolar import enforce_essential_constraints
from hybridsfm.geometry.triangulation import triangulate_points_dlt


@dataclass(frozen=True, slots=True)
class RelativePoseCandidate:
    """One algebraic pose candidate obtained by decomposing ``E``."""

    R: torch.Tensor
    t: torch.Tensor


@dataclass(frozen=True, slots=True)
class RelativePoseResult:
    """Cheirality-selected transform from camera 0 to camera 1.

    The transform follows ``X_camera1 = R_10 @ X_camera0 + t_10``. Translation
    has unit length because calibrated two-view geometry cannot recover scale.
    """

    R: torch.Tensor
    t: torch.Tensor
    candidate_index: int
    positive_depth_counts: torch.Tensor
    cheirality_mask: torch.Tensor

    @property
    def num_positive_depth(self) -> int:
        return int(self.cheirality_mask.sum())

    @property
    def camera1_center_in_camera0(self) -> torch.Tensor:
        return -(self.R.T @ self.t)


def decompose_essential(essential: torch.Tensor) -> tuple[RelativePoseCandidate, ...]:
    """Return the four ``(R, +/-t)`` candidates represented by ``E``."""

    matrix = enforce_essential_constraints(essential)
    u, _, vh = torch.linalg.svd(matrix)
    u = u.clone()
    vh = vh.clone()
    if bool(torch.linalg.det(u) < 0):
        u[:, -1] *= -1.0
    if bool(torch.linalg.det(vh) < 0):
        vh[-1, :] *= -1.0

    W = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=matrix.dtype,
        device=matrix.device,
    )
    rotation0 = _proper_rotation(u @ W @ vh)
    rotation1 = _proper_rotation(u @ W.T @ vh)
    translation = u[:, 2]
    translation = translation / torch.linalg.vector_norm(translation)
    return (
        RelativePoseCandidate(rotation0, translation),
        RelativePoseCandidate(rotation0, -translation),
        RelativePoseCandidate(rotation1, translation),
        RelativePoseCandidate(rotation1, -translation),
    )


def recover_relative_pose(
    essential: torch.Tensor,
    K0: torch.Tensor,
    K1: torch.Tensor,
    points0: torch.Tensor,
    points1: torch.Tensor,
) -> RelativePoseResult:
    """Select the unique Essential pose whose points lie in front of both views."""

    points0 = _validate_points(points0, "points0")
    points1 = _validate_points(points1, "points1").to(points0.device)
    if len(points0) != len(points1):
        raise ValueError("points0 and points1 must contain the same number of points")
    if len(points0) == 0:
        raise ValueError("at least one correspondence is required for pose recovery")

    K0 = torch.as_tensor(K0, dtype=torch.float64, device=points0.device)
    K1 = torch.as_tensor(K1, dtype=torch.float64, device=points0.device)
    identity = torch.eye(3, dtype=torch.float64, device=points0.device)
    zeros = torch.zeros(3, dtype=torch.float64, device=points0.device)
    camera0 = PinholeCamera(K=K0, R=identity, t=zeros)

    candidates = decompose_essential(
        torch.as_tensor(essential, dtype=torch.float64, device=points0.device)
    )
    counts: list[int] = []
    masks: list[torch.Tensor] = []
    median_errors: list[float] = []
    for candidate in candidates:
        camera1 = PinholeCamera(K=K1, R=candidate.R, t=candidate.t)
        triangulation = triangulate_points_dlt(
            camera0,
            camera1,
            points0,
            points1,
            max_reprojection_error_px=1e12,
            min_parallax_deg=0.0,
        )
        mask = triangulation.finite_mask & triangulation.cheirality_mask
        count = int(mask.sum())
        counts.append(count)
        masks.append(mask)
        if count:
            median_errors.append(
                float(triangulation.max_reprojection_errors[mask].median())
            )
        else:
            median_errors.append(float("inf"))

    best_index = min(range(4), key=lambda index: (-counts[index], median_errors[index]))
    if counts[best_index] == 0:
        raise RuntimeError("none of the Essential pose candidates has positive depth")
    best = candidates[best_index]
    return RelativePoseResult(
        R=best.R,
        t=best.t,
        candidate_index=best_index,
        positive_depth_counts=torch.tensor(
            counts, dtype=torch.int64, device=points0.device
        ),
        cheirality_mask=masks[best_index],
    )


def _proper_rotation(rotation: torch.Tensor) -> torch.Tensor:
    if bool(torch.linalg.det(rotation) < 0):
        return -rotation
    return rotation


def _validate_points(points: torch.Tensor, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(points, dtype=torch.float64).detach().contiguous()
    if tensor.ndim != 2 or tensor.shape[1] != 2:
        raise ValueError(f"{name} must have shape [N, 2]")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must contain only finite coordinates")
    return tensor
