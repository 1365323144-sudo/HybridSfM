"""Linear two-view triangulation and reconstruction-quality filtering."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.geometry.reprojection import from_homogeneous, reprojection_errors


@dataclass(frozen=True, slots=True)
class TriangulationResult:
    """Triangulated points plus masks explaining every rejection decision."""

    points3d: torch.Tensor
    valid_mask: torch.Tensor
    finite_mask: torch.Tensor
    cheirality_mask: torch.Tensor
    reprojection_mask: torch.Tensor
    parallax_mask: torch.Tensor
    depths0: torch.Tensor
    depths1: torch.Tensor
    reprojection_errors0: torch.Tensor
    reprojection_errors1: torch.Tensor
    parallax_angles_deg: torch.Tensor

    @property
    def num_points(self) -> int:
        return len(self.points3d)

    @property
    def num_valid(self) -> int:
        return int(self.valid_mask.sum())

    @property
    def valid_points(self) -> torch.Tensor:
        return self.points3d[self.valid_mask]

    @property
    def max_reprojection_errors(self) -> torch.Tensor:
        return torch.maximum(self.reprojection_errors0, self.reprojection_errors1)


def triangulate_points_dlt(
    camera0: PinholeCamera,
    camera1: PinholeCamera,
    points0: torch.Tensor,
    points1: torch.Tensor,
    *,
    max_reprojection_error_px: float = 3.0,
    min_parallax_deg: float = 1.0,
    min_depth: float = 1e-8,
) -> TriangulationResult:
    """Triangulate corresponding pixels with normalized linear DLT.

    Each correspondence creates four homogeneous linear equations ``A X = 0``.
    The right singular vector associated with the smallest singular value is
    the 3D point. A point is accepted only if it is finite, in front of both
    cameras, has small reprojection error, and has sufficient parallax.
    """

    if camera0.device != camera1.device:
        raise ValueError("camera0 and camera1 must be on the same device")
    if max_reprojection_error_px <= 0:
        raise ValueError("max_reprojection_error_px must be positive")
    if min_parallax_deg < 0 or min_parallax_deg >= 180:
        raise ValueError("min_parallax_deg must be in [0, 180)")
    if min_depth <= 0:
        raise ValueError("min_depth must be positive")

    points0 = _validate_pixels(points0, "points0", camera0.device)
    points1 = _validate_pixels(points1, "points1", camera0.device)
    if len(points0) != len(points1):
        raise ValueError("points0 and points1 must contain the same number of points")
    if len(points0) == 0:
        return _empty_result(camera0.device)

    normalized0 = camera0.pixel_to_normalized(points0)
    normalized1 = camera1.pixel_to_normalized(points1)
    projection0 = camera0.extrinsic_matrix
    projection1 = camera1.extrinsic_matrix
    x0, y0 = normalized0.unbind(dim=1)
    x1, y1 = normalized1.unbind(dim=1)

    design = torch.stack(
        (
            x0[:, None] * projection0[2] - projection0[0],
            y0[:, None] * projection0[2] - projection0[1],
            x1[:, None] * projection1[2] - projection1[0],
            y1[:, None] * projection1[2] - projection1[1],
        ),
        dim=1,
    )
    _, _, vh = torch.linalg.svd(design, full_matrices=True)
    points_h = vh[:, -1, :]
    points3d, homogeneous_valid = from_homogeneous(points_h)
    finite_mask = homogeneous_valid & torch.isfinite(points3d).all(dim=1)

    # ``PinholeCamera.project`` intentionally rejects non-finite inputs. Replace
    # points at infinity temporarily so one degenerate correspondence does not
    # abort the whole batch; ``finite_mask`` still rejects it below.
    safe_points3d = torch.where(
        finite_mask[:, None], points3d, torch.zeros_like(points3d)
    )
    projection_result0 = camera0.project(safe_points3d, min_depth=min_depth)
    projection_result1 = camera1.project(safe_points3d, min_depth=min_depth)
    depths0 = projection_result0.depths
    depths1 = projection_result1.depths
    cheirality_mask = finite_mask & (depths0 > min_depth) & (depths1 > min_depth)

    errors0, _ = reprojection_errors(
        camera0, safe_points3d, points0, min_depth=min_depth
    )
    errors1, _ = reprojection_errors(
        camera1, safe_points3d, points1, min_depth=min_depth
    )
    errors0 = torch.where(finite_mask, errors0, torch.full_like(errors0, torch.inf))
    errors1 = torch.where(finite_mask, errors1, torch.full_like(errors1, torch.inf))
    reprojection_mask = (
        finite_mask
        & (errors0 <= max_reprojection_error_px)
        & (errors1 <= max_reprojection_error_px)
    )

    parallax_angles, valid_rays = _parallax_angles_deg(
        points3d,
        camera0.camera_center_world,
        camera1.camera_center_world,
        finite_mask,
    )
    parallax_mask = finite_mask & valid_rays & (parallax_angles >= min_parallax_deg)
    valid_mask = finite_mask & cheirality_mask & reprojection_mask & parallax_mask

    return TriangulationResult(
        points3d=points3d,
        valid_mask=valid_mask,
        finite_mask=finite_mask,
        cheirality_mask=cheirality_mask,
        reprojection_mask=reprojection_mask,
        parallax_mask=parallax_mask,
        depths0=depths0,
        depths1=depths1,
        reprojection_errors0=errors0,
        reprojection_errors1=errors1,
        parallax_angles_deg=parallax_angles,
    )


def _parallax_angles_deg(
    points3d: torch.Tensor,
    center0: torch.Tensor,
    center1: torch.Tensor,
    finite_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    safe_points = torch.where(
        finite_mask[:, None], points3d, torch.zeros_like(points3d)
    )
    rays0 = safe_points - center0
    rays1 = safe_points - center1
    norms0 = torch.linalg.vector_norm(rays0, dim=1)
    norms1 = torch.linalg.vector_norm(rays1, dim=1)
    eps = torch.finfo(points3d.dtype).eps
    valid_rays = finite_mask & (norms0 > eps) & (norms1 > eps)
    denominator = torch.where(
        valid_rays, norms0 * norms1, torch.ones_like(norms0)
    )
    cosine = (rays0 * rays1).sum(dim=1) / denominator
    cosine = cosine.clamp(-1.0, 1.0)
    angles = torch.rad2deg(torch.acos(cosine))
    angles = torch.where(valid_rays, angles, torch.zeros_like(angles))
    return angles, valid_rays


def _validate_pixels(
    points: torch.Tensor, name: str, device: torch.device
) -> torch.Tensor:
    try:
        tensor = torch.as_tensor(
            points, dtype=torch.float64, device=device
        ).detach().contiguous()
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{name} cannot be converted to a tensor") from exc
    if tensor.ndim != 2 or tensor.shape[1] != 2:
        raise ValueError(f"{name} must have shape [N, 2]")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def _empty_result(device: torch.device) -> TriangulationResult:
    points = torch.empty((0, 3), dtype=torch.float64, device=device)
    floats = torch.empty(0, dtype=torch.float64, device=device)
    masks = torch.empty(0, dtype=torch.bool, device=device)
    return TriangulationResult(
        points3d=points,
        valid_mask=masks,
        finite_mask=masks.clone(),
        cheirality_mask=masks.clone(),
        reprojection_mask=masks.clone(),
        parallax_mask=masks.clone(),
        depths0=floats,
        depths1=floats.clone(),
        reprojection_errors0=floats.clone(),
        reprojection_errors1=floats.clone(),
        parallax_angles_deg=floats.clone(),
    )
