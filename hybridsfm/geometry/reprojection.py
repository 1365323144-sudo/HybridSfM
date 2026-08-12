"""Homogeneous-coordinate and calibrated-camera reprojection utilities."""

from __future__ import annotations

import torch

from hybridsfm.geometry.camera import PinholeCamera


def to_homogeneous(points: torch.Tensor) -> torch.Tensor:
    """Convert ``[..., D]`` Euclidean points to ``[..., D+1]`` coordinates."""

    if points.ndim < 2:
        raise ValueError("points must have at least two dimensions")
    ones = torch.ones((*points.shape[:-1], 1), dtype=points.dtype, device=points.device)
    return torch.cat((points, ones), dim=-1)


def from_homogeneous(
    points: torch.Tensor, *, eps: float = 1e-12
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert homogeneous points and return ``(euclidean, valid_mask)``.

    Points whose last coordinate has absolute value no larger than ``eps`` are
    marked invalid and returned as ``inf`` so they cannot become RANSAC inliers.
    """

    if points.ndim < 2 or points.shape[-1] < 2:
        raise ValueError("homogeneous points must have shape [..., D+1]")
    scale = points[..., -1]
    valid = scale.abs() > eps
    safe_scale = torch.where(valid, scale, torch.ones_like(scale))
    euclidean = points[..., :-1] / safe_scale.unsqueeze(-1)
    euclidean = torch.where(
        valid.unsqueeze(-1), euclidean, torch.full_like(euclidean, torch.inf)
    )
    return euclidean, valid


def reprojection_errors_2d(
    predicted: torch.Tensor, observed: torch.Tensor
) -> torch.Tensor:
    """Compute one Euclidean pixel error per corresponding 2D point."""

    if predicted.shape != observed.shape or predicted.ndim != 2 or predicted.shape[1] != 2:
        raise ValueError("predicted and observed must both have shape [N, 2]")
    return torch.linalg.vector_norm(predicted - observed, dim=1)


def reprojection_residuals(
    camera: PinholeCamera,
    points_world: torch.Tensor,
    observed_pixels: torch.Tensor,
    *,
    min_depth: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``observed - predicted`` pixel residuals and a validity mask.

    This residual direction is the convention later used by PnP and bundle
    adjustment. Points behind the camera receive infinite residuals.
    """

    projection = camera.project(points_world, min_depth=min_depth)
    observed = torch.as_tensor(
        observed_pixels, dtype=torch.float64, device=camera.device
    ).detach().contiguous()
    if observed.shape != projection.pixels.shape:
        raise ValueError("observed_pixels must have shape [N, 2]")
    if not bool(torch.isfinite(observed).all()):
        raise ValueError("observed_pixels must contain only finite values")

    residuals = observed - projection.pixels
    residuals = torch.where(
        projection.valid_mask[:, None],
        residuals,
        torch.full_like(residuals, torch.inf),
    )
    return residuals, projection.valid_mask


def reprojection_errors(
    camera: PinholeCamera,
    points_world: torch.Tensor,
    observed_pixels: torch.Tensor,
    *,
    min_depth: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one Euclidean pixel reprojection error per 3D observation."""

    residuals, valid = reprojection_residuals(
        camera, points_world, observed_pixels, min_depth=min_depth
    )
    return torch.linalg.vector_norm(residuals, dim=1), valid
