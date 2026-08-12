"""Calibrated DLT Perspective-n-Point estimation with robust sampling."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log1p, sqrt

import torch

from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.geometry.epipolar import normalize_camera_points
from hybridsfm.geometry.homography import normalize_points_2d
from hybridsfm.geometry.reprojection import reprojection_errors, to_homogeneous


@dataclass(frozen=True, slots=True)
class PnPRansacResult:
    """World-to-camera pose and its support among 2D--3D correspondences."""

    R: torch.Tensor
    t: torch.Tensor
    inlier_mask: torch.Tensor
    errors_px: torch.Tensor
    iterations: int
    valid_models: int

    @property
    def num_inliers(self) -> int:
        return int(self.inlier_mask.sum())


def estimate_pose_dlt(
    points3d: torch.Tensor, points2d: torch.Tensor, K: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate ``X_camera = R X_world + t`` from at least six correspondences."""

    points3d, points2d = _validate_correspondences(points3d, points2d, minimum=6)
    K = _validate_intrinsics(K, points3d.device)
    normalized2d = normalize_camera_points(points2d, K)
    conditioned2d, transform2d = normalize_points_2d(normalized2d)
    conditioned3d, transform3d = _normalize_points_3d(points3d)
    homogeneous3d = to_homogeneous(conditioned3d)
    x, y = conditioned2d.unbind(dim=1)
    zeros = torch.zeros_like(homogeneous3d)
    rows_x = torch.cat((homogeneous3d, zeros, -x[:, None] * homogeneous3d), dim=1)
    rows_y = torch.cat((zeros, homogeneous3d, -y[:, None] * homogeneous3d), dim=1)
    design = torch.stack((rows_x, rows_y), dim=1).reshape(-1, 12)
    if int(torch.linalg.matrix_rank(design)) < 11:
        raise ValueError("2D--3D correspondences are degenerate for PnP DLT")

    _, _, vh = torch.linalg.svd(design, full_matrices=True)
    conditioned_projection = vh[-1].reshape(3, 4)
    projection = torch.linalg.inv(transform2d) @ conditioned_projection @ transform3d
    matrix = projection[:, :3]
    determinant = torch.linalg.det(matrix)
    eps = torch.finfo(points3d.dtype).eps
    if not bool(determinant.abs() > eps):
        raise ValueError("estimated PnP projection has singular rotation block")

    _, singular_values, _ = torch.linalg.svd(matrix)
    signed_scale = torch.sign(determinant) * singular_values.mean()
    approximate_rotation = matrix / signed_scale
    u, _, vh_rotation = torch.linalg.svd(approximate_rotation)
    rotation = u @ vh_rotation
    if bool(torch.linalg.det(rotation) < 0):
        u = u.clone()
        u[:, -1] *= -1.0
        rotation = u @ vh_rotation
    scale = (matrix * rotation).sum() / 3.0
    if not bool(scale.abs() > eps):
        raise ValueError("estimated PnP projection has zero numerical scale")
    translation = projection[:, 3] / scale
    return rotation, translation


def ransac_pnp(
    points3d: torch.Tensor,
    points2d: torch.Tensor,
    K: torch.Tensor,
    *,
    threshold_px: float = 3.0,
    confidence: float = 0.999,
    max_iterations: int = 5000,
    seed: int = 0,
    sampling_scores: torch.Tensor | None = None,
) -> PnPRansacResult:
    """Robustly estimate a calibrated camera pose with six-point DLT samples."""

    points3d, points2d = _validate_correspondences(points3d, points2d, minimum=6)
    K = _validate_intrinsics(K, points3d.device)
    if threshold_px <= 0:
        raise ValueError("threshold_px must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    quality_order = None
    if sampling_scores is not None:
        scores = torch.as_tensor(
            sampling_scores, dtype=torch.float64, device=points3d.device
        ).detach().contiguous()
        if scores.shape != (len(points3d),) or not bool(torch.isfinite(scores).all()):
            raise ValueError("sampling_scores must be finite with shape [N]")
        quality_order = torch.argsort(scores, descending=True)

    generator = torch.Generator(device=points3d.device)
    generator.manual_seed(seed)
    best_rotation = None
    best_translation = None
    best_mask = None
    best_count = 0
    best_error = torch.inf
    valid_models = 0
    required_iterations = max_iterations
    iteration = 0
    count = len(points3d)
    while iteration < min(max_iterations, required_iterations):
        sample = _sample_indices(
            count=count,
            sample_size=6,
            iteration=iteration,
            max_iterations=max_iterations,
            generator=generator,
            device=points3d.device,
            quality_order=quality_order,
        )
        iteration += 1
        try:
            rotation, translation = estimate_pose_dlt(
                points3d[sample], points2d[sample], K
            )
            errors = _pose_errors(points3d, points2d, K, rotation, translation)
        except (ValueError, torch.linalg.LinAlgError):
            continue
        valid_models += 1
        mask = errors < threshold_px
        inlier_count = int(mask.sum())
        inlier_error = errors[mask].sum() if inlier_count else torch.inf
        is_better = inlier_count > best_count or (
            inlier_count == best_count and bool(inlier_error < best_error)
        )
        if not is_better:
            continue
        best_rotation = rotation
        best_translation = translation
        best_mask = mask
        best_count = inlier_count
        best_error = inlier_error
        required_iterations = min(
            required_iterations,
            _required_ransac_iterations(
                inlier_ratio=best_count / count,
                sample_size=6,
                confidence=confidence,
                maximum=max_iterations,
            ),
        )

    if best_rotation is None or best_translation is None or best_mask is None:
        raise RuntimeError("RANSAC could not find a valid PnP pose")
    if best_count < 6:
        raise RuntimeError("PnP RANSAC found fewer than six inliers")

    rotation = best_rotation
    translation = best_translation
    mask = best_mask
    for _ in range(2):
        try:
            rotation, translation = estimate_pose_dlt(points3d[mask], points2d[mask], K)
        except (ValueError, torch.linalg.LinAlgError):
            break
        errors = _pose_errors(points3d, points2d, K, rotation, translation)
        new_mask = errors < threshold_px
        if int(new_mask.sum()) < 6:
            break
        if torch.equal(mask, new_mask):
            mask = new_mask
            break
        mask = new_mask

    errors = _pose_errors(points3d, points2d, K, rotation, translation)
    mask = errors < threshold_px
    return PnPRansacResult(
        R=rotation,
        t=translation,
        inlier_mask=mask,
        errors_px=errors,
        iterations=iteration,
        valid_models=valid_models,
    )


def _pose_errors(
    points3d: torch.Tensor,
    points2d: torch.Tensor,
    K: torch.Tensor,
    rotation: torch.Tensor,
    translation: torch.Tensor,
) -> torch.Tensor:
    camera = PinholeCamera(K=K, R=rotation, t=translation)
    errors, _ = reprojection_errors(camera, points3d, points2d)
    return errors


def _normalize_points_3d(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    centroid = points.mean(dim=0)
    centered = points - centroid
    mean_distance = torch.linalg.vector_norm(centered, dim=1).mean()
    eps = torch.finfo(points.dtype).eps
    if not bool(mean_distance > eps):
        raise ValueError("points3d have insufficient spatial spread")
    scale = sqrt(3.0) / mean_distance
    transform = torch.eye(4, dtype=points.dtype, device=points.device)
    transform[:3, :3] *= scale
    transform[:3, 3] = -scale * centroid
    return centered * scale, transform


def _validate_correspondences(
    points3d: torch.Tensor,
    points2d: torch.Tensor,
    *,
    minimum: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    points3d = torch.as_tensor(points3d, dtype=torch.float64).detach().contiguous()
    points2d = torch.as_tensor(
        points2d, dtype=torch.float64, device=points3d.device
    ).detach().contiguous()
    if points3d.ndim != 2 or points3d.shape[1] != 3:
        raise ValueError("points3d must have shape [N, 3]")
    if points2d.shape != (len(points3d), 2):
        raise ValueError("points2d must have shape [N, 2]")
    if len(points3d) < minimum:
        raise ValueError(f"at least {minimum} 2D--3D correspondences are required")
    if not bool(torch.isfinite(points3d).all()) or not bool(torch.isfinite(points2d).all()):
        raise ValueError("2D--3D correspondences must contain only finite values")
    return points3d, points2d


def _validate_intrinsics(K: torch.Tensor, device: torch.device) -> torch.Tensor:
    matrix = torch.as_tensor(K, dtype=torch.float64, device=device).detach().contiguous()
    if matrix.shape != (3, 3) or not bool(torch.isfinite(matrix).all()):
        raise ValueError("K must be a finite matrix with shape [3, 3]")
    if not bool(torch.linalg.det(matrix).abs() > torch.finfo(matrix.dtype).eps):
        raise ValueError("K must be invertible")
    return matrix


def _sample_indices(
    *,
    count: int,
    sample_size: int,
    iteration: int,
    max_iterations: int,
    generator: torch.Generator,
    device: torch.device,
    quality_order: torch.Tensor | None,
) -> torch.Tensor:
    if quality_order is None or iteration % 5 == 4:
        return torch.randperm(count, generator=generator, device=device)[:sample_size]
    initial_pool = min(count, max(24, sample_size * 4))
    growth = int((count - initial_pool) * iteration / max(1, max_iterations - 1))
    pool_size = min(count, initial_pool + growth)
    selected = torch.randperm(pool_size, generator=generator, device=device)[:sample_size]
    return quality_order[selected]


def _required_ransac_iterations(
    *, inlier_ratio: float, sample_size: int, confidence: float, maximum: int
) -> int:
    all_inlier_probability = inlier_ratio**sample_size
    if all_inlier_probability <= 0.0:
        return maximum
    if all_inlier_probability >= 1.0:
        return 1
    denominator = log1p(-all_inlier_probability)
    return min(maximum, max(1, ceil(log1p(-confidence) / denominator)))
