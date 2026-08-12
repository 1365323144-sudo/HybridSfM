"""Essential-matrix estimation and robust epipolar verification."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log1p
from time import perf_counter

import torch

from hybridsfm.data import FeatureSet, GeometricVerification, GeometryModel, MatchSet
from hybridsfm.geometry.homography import normalize_points_2d
from hybridsfm.geometry.reprojection import to_homogeneous


@dataclass(frozen=True, slots=True)
class EssentialRansacResult:
    """Robust Essential-matrix estimate aligned with all input matches."""

    model: torch.Tensor
    inlier_mask: torch.Tensor
    errors_px: torch.Tensor
    iterations: int
    valid_models: int


def normalize_camera_points(points_px: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Convert ``[N, 2]`` pixels into normalized camera coordinates."""

    points = _validate_points(points_px, "points_px")
    intrinsics = _validate_intrinsics(K, points.device)
    homogeneous = to_homogeneous(points)
    normalized_h = torch.linalg.solve(intrinsics, homogeneous.T).T
    scale = normalized_h[:, 2]
    eps = torch.finfo(points.dtype).eps
    if not bool((scale.abs() > eps).all()):
        raise ValueError("K produced invalid normalized camera coordinates")
    return normalized_h[:, :2] / scale[:, None]


def enforce_essential_constraints(matrix: torch.Tensor) -> torch.Tensor:
    """Project a ``3 x 3`` matrix onto the Essential-matrix manifold.

    A valid Essential matrix has singular values ``(s, s, 0)``.
    """

    essential = torch.as_tensor(matrix, dtype=torch.float64).detach().contiguous()
    if essential.shape != (3, 3):
        raise ValueError("matrix must have shape [3, 3]")
    if not bool(torch.isfinite(essential).all()):
        raise ValueError("matrix must contain only finite values")

    u, singular_values, vh = torch.linalg.svd(essential)
    u = u.clone()
    vh = vh.clone()
    if bool(torch.linalg.det(u) < 0):
        u[:, -1] *= -1.0
    if bool(torch.linalg.det(vh) < 0):
        vh[-1, :] *= -1.0
    repeated = 0.5 * (singular_values[0] + singular_values[1])
    constrained_values = torch.stack(
        (repeated, repeated, torch.zeros_like(repeated))
    )
    constrained = u @ torch.diag(constrained_values) @ vh
    norm = torch.linalg.matrix_norm(constrained)
    if not bool(norm > torch.finfo(constrained.dtype).eps):
        raise ValueError("matrix has zero numerical scale")
    return constrained / norm


def estimate_essential_eight_point(
    normalized0: torch.Tensor, normalized1: torch.Tensor
) -> torch.Tensor:
    """Estimate ``E_10`` from normalized-camera correspondences.

    The returned matrix satisfies ``x1.T @ E_10 @ x0 = 0``. Hartley point
    normalization is applied in addition to camera normalization for numerical
    conditioning, after which the Essential singular-value constraints are
    enforced.
    """

    points0, points1 = _validate_correspondences(
        normalized0, normalized1, minimum=8
    )
    conditioned0, transform0 = normalize_points_2d(points0)
    conditioned1, transform1 = normalize_points_2d(points1)

    x0, y0 = conditioned0.unbind(dim=1)
    x1, y1 = conditioned1.unbind(dim=1)
    ones = torch.ones_like(x0)
    design = torch.stack(
        (
            x1 * x0,
            x1 * y0,
            x1,
            y1 * x0,
            y1 * y0,
            y1,
            x0,
            y0,
            ones,
        ),
        dim=1,
    )
    if int(torch.linalg.matrix_rank(design)) < 8:
        raise ValueError("point correspondences are degenerate for Essential estimation")

    _, _, vh = torch.linalg.svd(design, full_matrices=True)
    conditioned_e = vh[-1].reshape(3, 3)
    essential = transform1.T @ conditioned_e @ transform0
    return enforce_essential_constraints(essential)


def essential_to_fundamental(
    essential: torch.Tensor, K0: torch.Tensor, K1: torch.Tensor
) -> torch.Tensor:
    """Convert ``E_10`` to pixel-coordinate ``F_10``."""

    matrix = torch.as_tensor(essential, dtype=torch.float64).detach().contiguous()
    if matrix.shape != (3, 3) or not bool(torch.isfinite(matrix).all()):
        raise ValueError("essential must be a finite matrix with shape [3, 3]")
    K0 = _validate_intrinsics(K0, matrix.device)
    K1 = _validate_intrinsics(K1, matrix.device)
    fundamental = torch.linalg.solve(K1.T, matrix) @ torch.linalg.inv(K0)
    norm = torch.linalg.matrix_norm(fundamental)
    if not bool(norm > torch.finfo(fundamental.dtype).eps):
        raise ValueError("fundamental matrix has zero numerical scale")
    return fundamental / norm


def sampson_distances(
    points0: torch.Tensor, points1: torch.Tensor, fundamental: torch.Tensor
) -> torch.Tensor:
    """Return first-order geometric epipolar distances in pixel units."""

    points0, points1 = _validate_correspondences(points0, points1, minimum=1)
    matrix = torch.as_tensor(
        fundamental, dtype=torch.float64, device=points0.device
    ).detach().contiguous()
    if matrix.shape != (3, 3) or not bool(torch.isfinite(matrix).all()):
        raise ValueError("fundamental must be a finite matrix with shape [3, 3]")

    homogeneous0 = to_homogeneous(points0)
    homogeneous1 = to_homogeneous(points1)
    lines1 = homogeneous0 @ matrix.T
    lines0 = homogeneous1 @ matrix
    residuals = (homogeneous1 * lines1).sum(dim=1)
    denominator = (
        lines1[:, 0].square()
        + lines1[:, 1].square()
        + lines0[:, 0].square()
        + lines0[:, 1].square()
    )
    eps = torch.finfo(points0.dtype).eps
    valid = denominator > eps
    safe_denominator = torch.where(valid, denominator, torch.ones_like(denominator))
    distances = residuals.abs() / torch.sqrt(safe_denominator)
    return torch.where(valid, distances, torch.full_like(distances, torch.inf))


def essential_sampson_distances(
    points0: torch.Tensor,
    points1: torch.Tensor,
    essential: torch.Tensor,
    K0: torch.Tensor,
    K1: torch.Tensor,
) -> torch.Tensor:
    """Evaluate an Essential matrix using approximate pixel distances."""

    fundamental = essential_to_fundamental(essential, K0, K1)
    return sampson_distances(points0, points1, fundamental)


def ransac_essential(
    points0: torch.Tensor,
    points1: torch.Tensor,
    K0: torch.Tensor,
    K1: torch.Tensor,
    *,
    threshold_px: float = 1.5,
    confidence: float = 0.999,
    max_iterations: int = 10000,
    seed: int = 0,
    sampling_scores: torch.Tensor | None = None,
) -> EssentialRansacResult:
    """Estimate an Essential matrix with quality-guided eight-point RANSAC."""

    points0, points1 = _validate_correspondences(points0, points1, minimum=8)
    K0 = _validate_intrinsics(K0, points0.device)
    K1 = _validate_intrinsics(K1, points0.device)
    if threshold_px <= 0:
        raise ValueError("threshold_px must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    quality_order = None
    if sampling_scores is not None:
        scores = torch.as_tensor(
            sampling_scores, dtype=torch.float64, device=points0.device
        ).detach().contiguous()
        if scores.shape != (len(points0),):
            raise ValueError("sampling_scores must have shape [N]")
        if not bool(torch.isfinite(scores).all()):
            raise ValueError("sampling_scores must contain only finite values")
        quality_order = torch.argsort(scores, descending=True)

    normalized0 = normalize_camera_points(points0, K0)
    normalized1 = normalize_camera_points(points1, K1)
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
        sample = _sample_indices(
            count=count,
            sample_size=8,
            iteration=iteration,
            max_iterations=max_iterations,
            generator=generator,
            device=points0.device,
            quality_order=quality_order,
        )
        iteration += 1
        try:
            model = estimate_essential_eight_point(
                normalized0[sample], normalized1[sample]
            )
        except (ValueError, torch.linalg.LinAlgError):
            continue
        valid_models += 1
        errors = essential_sampson_distances(points0, points1, model, K0, K1)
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
                sample_size=8,
                confidence=confidence,
                maximum=max_iterations,
            ),
        )

    if best_model is None or best_mask is None or best_count < 8:
        raise RuntimeError("RANSAC could not find a valid Essential matrix")

    model = best_model
    mask = best_mask
    for _ in range(2):
        try:
            model = estimate_essential_eight_point(normalized0[mask], normalized1[mask])
        except (ValueError, torch.linalg.LinAlgError):
            break
        errors = essential_sampson_distances(points0, points1, model, K0, K1)
        new_mask = errors < threshold_px
        if int(new_mask.sum()) < 8:
            break
        if torch.equal(mask, new_mask):
            mask = new_mask
            break
        mask = new_mask

    errors = essential_sampson_distances(points0, points1, model, K0, K1)
    mask = errors < threshold_px
    return EssentialRansacResult(
        model=model,
        inlier_mask=mask,
        errors_px=errors,
        iterations=iteration,
        valid_models=valid_models,
    )


def verify_essential(
    features0: FeatureSet,
    features1: FeatureSet,
    matches: MatchSet,
    K0: torch.Tensor,
    K1: torch.Tensor,
    *,
    threshold_px: float = 1.5,
    confidence: float = 0.999,
    max_iterations: int = 10000,
    seed: int = 0,
) -> GeometricVerification:
    """Robustly verify tentative feature matches with an Essential matrix."""

    matches.validate_against(features0, features1)
    if features0.device != features1.device or features0.device != matches.device:
        raise ValueError("features and matches must be on the same device")
    if len(matches) < 8:
        raise ValueError("at least eight tentative matches are required")

    indices = matches.indices
    points0 = features0.keypoints[indices[:, 0]].to(torch.float64)
    points1 = features1.keypoints[indices[:, 1]].to(torch.float64)
    start = perf_counter()
    result = ransac_essential(
        points0,
        points1,
        K0,
        K1,
        threshold_px=threshold_px,
        confidence=confidence,
        max_iterations=max_iterations,
        seed=seed,
        sampling_scores=matches.scores,
    )
    elapsed_seconds = perf_counter() - start
    return GeometricVerification(
        matches=matches,
        model_type=GeometryModel.ESSENTIAL,
        model=result.model,
        inlier_mask=result.inlier_mask,
        errors=result.errors_px,
        threshold_px=threshold_px,
        metadata={
            "estimator": "normalized_eight_point_quality_guided_ransac",
            "confidence": confidence,
            "max_iterations": max_iterations,
            "iterations": result.iterations,
            "valid_models": result.valid_models,
            "seed": seed,
            "num_inliers": int(result.inlier_mask.sum()),
            "elapsed_seconds": elapsed_seconds,
            "error_metric": "sampson_distance_px",
        },
    )


def _validate_points(points: torch.Tensor, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(points, dtype=torch.float64).detach().contiguous()
    if tensor.ndim != 2 or tensor.shape[1] != 2:
        raise ValueError(f"{name} must have shape [N, 2]")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must contain only finite coordinates")
    return tensor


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


def _validate_intrinsics(K: torch.Tensor, device: torch.device) -> torch.Tensor:
    matrix = torch.as_tensor(K, dtype=torch.float64, device=device).detach().contiguous()
    if matrix.shape != (3, 3):
        raise ValueError("K must have shape [3, 3]")
    if not bool(torch.isfinite(matrix).all()):
        raise ValueError("K must contain only finite values")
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

    initial_pool = min(count, max(32, sample_size * 4))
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
