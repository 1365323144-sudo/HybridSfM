"""Normalized DLT and RANSAC estimation of planar homographies."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log1p, sqrt
from time import perf_counter

import torch

from hybridsfm.data import FeatureSet, GeometricVerification, GeometryModel, MatchSet
from hybridsfm.geometry.reprojection import (
    from_homogeneous,
    reprojection_errors_2d,
    to_homogeneous,
)


@dataclass(frozen=True, slots=True)
class HomographyRansacResult:
    model: torch.Tensor
    inlier_mask: torch.Tensor
    errors: torch.Tensor
    iterations: int
    valid_models: int


def normalize_points_2d(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Hartley-normalize 2D points to zero mean and mean radius ``sqrt(2)``."""

    points = _validate_points(points, "points")
    centroid = points.mean(dim=0)
    centered = points - centroid
    mean_distance = torch.linalg.vector_norm(centered, dim=1).mean()
    eps = torch.finfo(points.dtype).eps
    if not bool(mean_distance > eps):
        raise ValueError("points have insufficient spatial spread")

    scale = sqrt(2.0) / mean_distance
    transform = torch.eye(3, dtype=points.dtype, device=points.device)
    transform[0, 0] = scale
    transform[1, 1] = scale
    transform[0, 2] = -scale * centroid[0]
    transform[1, 2] = -scale * centroid[1]

    normalized_h = (transform @ to_homogeneous(points).T).T
    normalized, valid = from_homogeneous(normalized_h)
    if not bool(valid.all()):
        raise ValueError("point normalization produced invalid coordinates")
    return normalized, transform


def estimate_homography_dlt(points0: torch.Tensor, points1: torch.Tensor) -> torch.Tensor:
    """Estimate ``H_01`` such that ``points1 ~ H_01 @ points0``."""

    points0, points1 = _validate_correspondences(points0, points1, minimum=4)
    normalized0, transform0 = normalize_points_2d(points0)
    normalized1, transform1 = normalize_points_2d(points1)

    x, y = normalized0.unbind(dim=1)
    xp, yp = normalized1.unbind(dim=1)
    zeros = torch.zeros_like(x)
    ones = torch.ones_like(x)
    rows_x = torch.stack(
        (-x, -y, -ones, zeros, zeros, zeros, xp * x, xp * y, xp), dim=1
    )
    rows_y = torch.stack(
        (zeros, zeros, zeros, -x, -y, -ones, yp * x, yp * y, yp), dim=1
    )
    design = torch.stack((rows_x, rows_y), dim=1).reshape(-1, 9)

    if int(torch.linalg.matrix_rank(design)) < 8:
        raise ValueError("point correspondences are degenerate for homography estimation")
    _, _, vh = torch.linalg.svd(design, full_matrices=True)
    normalized_h = vh[-1].reshape(3, 3)
    homography = torch.linalg.inv(transform1) @ normalized_h @ transform0
    homography = _normalize_homography_scale(homography)

    eps = 100.0 * torch.finfo(homography.dtype).eps
    if not bool(torch.isfinite(homography).all()) or bool(
        torch.linalg.det(homography).abs() <= eps
    ):
        raise ValueError("estimated homography is singular or non-finite")
    return homography


def project_homography(
    points: torch.Tensor, homography: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project 2D points through ``homography`` and return a validity mask."""

    points = _validate_points(points, "points")
    homography = torch.as_tensor(
        homography, dtype=points.dtype, device=points.device
    ).detach()
    if homography.shape != (3, 3):
        raise ValueError("homography must have shape [3, 3]")
    projected_h = (homography @ to_homogeneous(points).T).T
    return from_homogeneous(projected_h)


def homography_reprojection_errors(
    points0: torch.Tensor, points1: torch.Tensor, homography: torch.Tensor
) -> torch.Tensor:
    """Compute forward pixel errors from image 0 into image 1."""

    points0, points1 = _validate_correspondences(points0, points1, minimum=1)
    projected, valid = project_homography(points0, homography)
    errors = reprojection_errors_2d(projected, points1)
    return torch.where(valid, errors, torch.full_like(errors, torch.inf))


def ransac_homography(
    points0: torch.Tensor,
    points1: torch.Tensor,
    *,
    threshold_px: float = 3.0,
    confidence: float = 0.999,
    max_iterations: int = 2000,
    seed: int = 0,
) -> HomographyRansacResult:
    """Robustly estimate a homography from noisy correspondences and outliers."""

    points0, points1 = _validate_correspondences(points0, points1, minimum=4)
    if threshold_px <= 0:
        raise ValueError("threshold_px must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    generator = torch.Generator(device=points0.device)
    generator.manual_seed(seed)
    count = len(points0)
    best_model = None
    best_mask = None
    best_count = 0
    best_error = torch.inf
    valid_models = 0
    required_iterations = max_iterations
    iteration = 0

    while iteration < min(max_iterations, required_iterations):
        sample = torch.randperm(count, generator=generator, device=points0.device)[:4]
        iteration += 1
        try:
            model = estimate_homography_dlt(points0[sample], points1[sample])
        except (ValueError, torch.linalg.LinAlgError):
            continue
        valid_models += 1
        errors = homography_reprojection_errors(points0, points1, model)
        mask = errors < threshold_px
        inlier_count = int(mask.sum())
        inlier_error = errors[mask].sum() if inlier_count else torch.inf
        is_better = inlier_count > best_count or (
            inlier_count == best_count and bool(inlier_error < best_error)
        )
        if not is_better:
            continue

        best_model = model
        best_mask = mask
        best_count = inlier_count
        best_error = inlier_error
        required_iterations = min(
            required_iterations,
            _required_ransac_iterations(
                inlier_ratio=best_count / count,
                sample_size=4,
                confidence=confidence,
                maximum=max_iterations,
            ),
        )

    if best_model is None or best_mask is None or best_count < 4:
        raise RuntimeError("RANSAC could not find a valid homography")

    model = best_model
    mask = best_mask
    for _ in range(2):
        model = estimate_homography_dlt(points0[mask], points1[mask])
        errors = homography_reprojection_errors(points0, points1, model)
        new_mask = errors < threshold_px
        if int(new_mask.sum()) < 4:
            break
        if torch.equal(mask, new_mask):
            mask = new_mask
            break
        mask = new_mask
    errors = homography_reprojection_errors(points0, points1, model)
    mask = errors < threshold_px
    return HomographyRansacResult(
        model=model,
        inlier_mask=mask,
        errors=errors,
        iterations=iteration,
        valid_models=valid_models,
    )


def verify_homography(
    features0: FeatureSet,
    features1: FeatureSet,
    matches: MatchSet,
    *,
    threshold_px: float = 3.0,
    confidence: float = 0.999,
    max_iterations: int = 2000,
    seed: int = 0,
) -> GeometricVerification:
    """Estimate a planar model for an ordered ``FeatureSet``/``MatchSet`` pair."""

    matches.validate_against(features0, features1)
    if features0.device != features1.device or features0.device != matches.device:
        raise ValueError("features and matches must be on the same device")
    if len(matches) < 4:
        raise ValueError("at least four tentative matches are required")

    indices = matches.indices
    points0 = features0.keypoints[indices[:, 0]].to(torch.float64)
    points1 = features1.keypoints[indices[:, 1]].to(torch.float64)
    start = perf_counter()
    result = ransac_homography(
        points0,
        points1,
        threshold_px=threshold_px,
        confidence=confidence,
        max_iterations=max_iterations,
        seed=seed,
    )
    elapsed_seconds = perf_counter() - start
    return GeometricVerification(
        matches=matches,
        model_type=GeometryModel.HOMOGRAPHY,
        model=result.model,
        inlier_mask=result.inlier_mask,
        errors=result.errors,
        threshold_px=threshold_px,
        metadata={
            "estimator": "normalized_dlt_ransac",
            "confidence": confidence,
            "max_iterations": max_iterations,
            "iterations": result.iterations,
            "valid_models": result.valid_models,
            "seed": seed,
            "num_inliers": int(result.inlier_mask.sum()),
            "elapsed_seconds": elapsed_seconds,
            "error_metric": "forward_reprojection_l2_px",
        },
    )


def _validate_points(points: torch.Tensor, name: str) -> torch.Tensor:
    points = torch.as_tensor(points, dtype=torch.float64).detach().contiguous()
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"{name} must have shape [N, 2]")
    if not bool(torch.isfinite(points).all()):
        raise ValueError(f"{name} must contain only finite coordinates")
    return points


def _validate_correspondences(
    points0: torch.Tensor, points1: torch.Tensor, *, minimum: int
) -> tuple[torch.Tensor, torch.Tensor]:
    points0 = _validate_points(points0, "points0")
    points1 = _validate_points(points1, "points1").to(points0.device)
    if len(points0) != len(points1):
        raise ValueError("points0 and points1 must contain the same number of points")
    if len(points0) < minimum:
        raise ValueError(f"at least {minimum} point correspondences are required")
    return points0, points1


def _normalize_homography_scale(homography: torch.Tensor) -> torch.Tensor:
    eps = 100.0 * torch.finfo(homography.dtype).eps
    if bool(homography[2, 2].abs() > eps):
        return homography / homography[2, 2]
    norm = torch.linalg.matrix_norm(homography)
    if not bool(norm > eps):
        raise ValueError("homography has zero numerical scale")
    return homography / norm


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
