"""General calibrated incremental Structure-from-Motion mapper.

This module owns the control flow that is deliberately absent from the
single-image registration primitive: initialization-pair selection, next-image
selection, retrying failed candidates after the map grows, and periodic global
bundle adjustment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

from hybridsfm.data import FeatureSet, ImagePair, MatchSet
from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.mini_sfm.bundle_adjustment import (
    BundleAdjustmentResult,
    apply_bundle_adjustment,
    bundle_adjust,
)
from hybridsfm.mini_sfm.incremental import (
    IncrementalRegistrationResult,
    register_image,
)
from hybridsfm.mini_sfm.tracks import TrackManager
from hybridsfm.mini_sfm.two_view import TwoViewReconstruction, reconstruct_two_view


@dataclass(frozen=True, slots=True)
class IncrementalMapperConfig:
    """Geometry thresholds and scheduling policy for incremental mapping."""

    essential_threshold_px: float = 1.5
    essential_max_iterations: int = 10000
    max_reprojection_error_px: float = 3.0
    min_parallax_deg: float = 1.0
    min_initial_points: int = 30
    max_initial_pair_candidates: int = 10
    min_pnp_correspondences: int = 12
    min_pnp_inliers: int = 10
    min_pnp_inlier_ratio: float = 0.25
    pnp_threshold_px: float = 3.0
    pnp_max_iterations: int = 5000
    bundle_adjustment_interval: int = 1
    ba_max_evaluations: int = 50
    ba_huber_scale_px: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.essential_threshold_px <= 0 or self.pnp_threshold_px <= 0:
            raise ValueError("geometric thresholds must be positive")
        if self.max_reprojection_error_px <= 0:
            raise ValueError("max_reprojection_error_px must be positive")
        if not 0 <= self.min_parallax_deg < 180:
            raise ValueError("min_parallax_deg must be in [0, 180)")
        if self.min_initial_points < 1:
            raise ValueError("min_initial_points must be positive")
        if self.max_initial_pair_candidates < 1:
            raise ValueError("max_initial_pair_candidates must be positive")
        if self.min_pnp_correspondences < 6 or self.min_pnp_inliers < 6:
            raise ValueError("PnP correspondence and inlier minima must be at least 6")
        if self.min_pnp_inliers > self.min_pnp_correspondences:
            raise ValueError("min_pnp_inliers cannot exceed min_pnp_correspondences")
        if not 0.0 <= self.min_pnp_inlier_ratio <= 1.0:
            raise ValueError("min_pnp_inlier_ratio must be in [0, 1]")
        if self.essential_max_iterations <= 0 or self.pnp_max_iterations <= 0:
            raise ValueError("RANSAC iteration limits must be positive")
        if self.bundle_adjustment_interval < 1:
            raise ValueError("bundle_adjustment_interval must be positive")
        if self.ba_max_evaluations < 0 or self.ba_huber_scale_px <= 0:
            raise ValueError("invalid bundle-adjustment settings")


@dataclass(frozen=True, slots=True)
class InitialPairSelection:
    """The best geometrically valid initialization among tested image pairs."""

    pair: ImagePair
    reconstruction: TwoViewReconstruction
    median_parallax_deg: float
    tested_pairs: int
    rejected_pairs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RegistrationCandidate:
    """Read-only score used to choose the next unregistered image."""

    image_id: int
    num_correspondences: int
    num_tentative_matches: int
    num_connected_registered_images: int


@dataclass(frozen=True, slots=True)
class RegistrationAttempt:
    """One candidate attempt, including failures that may be retried later."""

    image_id: int
    num_correspondences: int
    success: bool
    reason: str | None


@dataclass(frozen=True, slots=True)
class IncrementalStep:
    """One successful image registration and its optional global BA result."""

    image_id: int
    registration: IncrementalRegistrationResult
    bundle_adjustment: BundleAdjustmentResult | None
    num_registered_images: int
    num_tracks: int


@dataclass(frozen=True, slots=True)
class IncrementalReconstruction:
    """Final sparse map plus an auditable record of mapper decisions."""

    cameras: dict[int, PinholeCamera]
    tracks: TrackManager
    initial_pair: InitialPairSelection
    steps: tuple[IncrementalStep, ...]
    attempts: tuple[RegistrationAttempt, ...]
    registered_image_ids: tuple[int, ...]
    unregistered_image_ids: tuple[int, ...]


def reconstruct_incremental(
    features: Mapping[int, FeatureSet],
    pair_matches: Sequence[MatchSet],
    intrinsics: Mapping[int, torch.Tensor],
    *,
    config: IncrementalMapperConfig | None = None,
) -> IncrementalReconstruction:
    """Build a calibrated sparse model from two or more images.

    All provided matches remain tentative.  Essential-matrix RANSAC validates
    the initial pair, while PnP RANSAC and triangulation quality gates validate
    matches used during incremental registration.
    """

    config = IncrementalMapperConfig() if config is None else config
    feature_map = _validate_inputs(features, pair_matches, intrinsics)
    match_lookup = _build_match_lookup(pair_matches)
    initial = select_initial_pair(feature_map, pair_matches, intrinsics, config=config)

    reconstruction = initial.reconstruction
    tracks = TrackManager.from_two_view(
        reconstruction.points3d, reconstruction.valid_matches
    )
    cameras: dict[int, PinholeCamera] = {
        initial.pair.image_id0: reconstruction.camera0,
        initial.pair.image_id1: reconstruction.camera1,
    }
    registered_features = {
        image_id: feature_map[image_id] for image_id in cameras
    }
    remaining = set(feature_map) - set(cameras)
    steps: list[IncrementalStep] = []
    attempts: list[RegistrationAttempt] = []

    while remaining:
        candidates = rank_registration_candidates(
            cameras.keys(), remaining, feature_map, match_lookup, tracks
        )
        made_progress = False
        for candidate in candidates:
            if candidate.num_correspondences < config.min_pnp_correspondences:
                break
            matches_for_image = _matches_from_registered_images(
                cameras.keys(), candidate.image_id, match_lookup
            )
            try:
                registration = register_image(
                    cameras,
                    registered_features,
                    tracks,
                    feature_map[candidate.image_id],
                    matches_for_image,
                    intrinsics[candidate.image_id],
                    pnp_threshold_px=config.pnp_threshold_px,
                    pnp_max_iterations=config.pnp_max_iterations,
                    min_pnp_inliers=config.min_pnp_inliers,
                    min_pnp_inlier_ratio=config.min_pnp_inlier_ratio,
                    max_reprojection_error_px=config.max_reprojection_error_px,
                    min_parallax_deg=config.min_parallax_deg,
                    seed=config.seed + len(attempts),
                )
            except RuntimeError as exc:
                attempts.append(
                    RegistrationAttempt(
                        image_id=candidate.image_id,
                        num_correspondences=candidate.num_correspondences,
                        success=False,
                        reason=str(exc),
                    )
                )
                continue

            cameras[candidate.image_id] = registration.camera
            registered_features[candidate.image_id] = feature_map[candidate.image_id]
            remaining.remove(candidate.image_id)
            attempts.append(
                RegistrationAttempt(
                    image_id=candidate.image_id,
                    num_correspondences=candidate.num_correspondences,
                    success=True,
                    reason=None,
                )
            )

            ba_result = None
            successful_count = len(steps) + 1
            should_run_ba = (
                config.ba_max_evaluations > 0
                and successful_count % config.bundle_adjustment_interval == 0
            )
            if should_run_ba:
                ba_result = bundle_adjust(
                    cameras,
                    registered_features,
                    tracks,
                    fixed_camera_id=initial.pair.image_id0,
                    scale_anchor_camera_id=initial.pair.image_id1,
                    huber_scale_px=config.ba_huber_scale_px,
                    max_evaluations=config.ba_max_evaluations,
                )
                cameras = ba_result.cameras
                apply_bundle_adjustment(ba_result, tracks)

            steps.append(
                IncrementalStep(
                    image_id=candidate.image_id,
                    registration=registration,
                    bundle_adjustment=ba_result,
                    num_registered_images=len(cameras),
                    num_tracks=len(tracks),
                )
            )
            made_progress = True
            break

        if not made_progress:
            break

    return IncrementalReconstruction(
        cameras=dict(cameras),
        tracks=tracks,
        initial_pair=initial,
        steps=tuple(steps),
        attempts=tuple(attempts),
        registered_image_ids=tuple(sorted(cameras)),
        unregistered_image_ids=tuple(sorted(remaining)),
    )


def select_initial_pair(
    features: Mapping[int, FeatureSet],
    pair_matches: Sequence[MatchSet],
    intrinsics: Mapping[int, torch.Tensor],
    *,
    config: IncrementalMapperConfig,
) -> InitialPairSelection:
    """Select an initial pair by actual two-view reconstruction quality."""

    ranked = sorted(pair_matches, key=lambda value: len(value), reverse=True)
    ranked = ranked[: config.max_initial_pair_candidates]
    best: tuple[tuple[int, int, float], MatchSet, TwoViewReconstruction, float] | None = None
    rejected: list[str] = []
    for candidate_index, matches in enumerate(ranked):
        image0, image1 = matches.pair.image_id0, matches.pair.image_id1
        if len(matches) < 8:
            rejected.append(f"{image0}-{image1}: fewer than 8 matches")
            continue
        try:
            result = reconstruct_two_view(
                features[image0],
                features[image1],
                matches,
                intrinsics[image0],
                intrinsics[image1],
                essential_threshold_px=config.essential_threshold_px,
                essential_max_iterations=config.essential_max_iterations,
                max_reprojection_error_px=config.max_reprojection_error_px,
                min_parallax_deg=config.min_parallax_deg,
                seed=config.seed + candidate_index,
            )
        except (RuntimeError, ValueError) as exc:
            rejected.append(f"{image0}-{image1}: {exc}")
            continue
        valid_parallax = result.triangulation.parallax_angles_deg[
            result.triangulation.valid_mask
        ]
        median_parallax = (
            float(valid_parallax.median()) if len(valid_parallax) else 0.0
        )
        if result.num_points3d < config.min_initial_points:
            rejected.append(
                f"{image0}-{image1}: only {result.num_points3d} valid initial points"
            )
            continue
        score = (
            result.num_points3d,
            result.verification.num_inliers,
            median_parallax,
        )
        if best is None or score > best[0]:
            best = (score, matches, result, median_parallax)

    if best is None:
        detail = "; ".join(rejected) if rejected else "no candidate pairs were provided"
        raise RuntimeError(f"could not initialize a two-view model: {detail}")
    _, matches, result, median_parallax = best
    return InitialPairSelection(
        pair=matches.pair,
        reconstruction=result,
        median_parallax_deg=median_parallax,
        tested_pairs=len(ranked),
        rejected_pairs=tuple(rejected),
    )


def rank_registration_candidates(
    registered_image_ids: Sequence[int],
    unregistered_image_ids: Sequence[int],
    features: Mapping[int, FeatureSet],
    match_lookup: Mapping[tuple[int, int], MatchSet],
    tracks: TrackManager,
) -> tuple[RegistrationCandidate, ...]:
    """Rank images by usable unique 2D--3D support, without changing the map."""

    candidates = []
    for image_id in unregistered_image_ids:
        matches = _matches_from_registered_images(
            registered_image_ids, image_id, match_lookup
        )
        correspondences = tracks.build_2d3d_correspondences(
            matches, features[image_id]
        )
        candidates.append(
            RegistrationCandidate(
                image_id=image_id,
                num_correspondences=len(correspondences),
                num_tentative_matches=sum(len(value) for value in matches),
                num_connected_registered_images=len(matches),
            )
        )
    return tuple(
        sorted(
            candidates,
            key=lambda value: (
                -value.num_correspondences,
                -value.num_tentative_matches,
                -value.num_connected_registered_images,
                value.image_id,
            ),
        )
    )


def _validate_inputs(
    features: Mapping[int, FeatureSet],
    pair_matches: Sequence[MatchSet],
    intrinsics: Mapping[int, torch.Tensor],
) -> dict[int, FeatureSet]:
    if len(features) < 2:
        raise ValueError("incremental reconstruction needs at least two images")
    feature_map = dict(features)
    for image_id, feature_set in feature_map.items():
        if image_id != feature_set.image_id:
            raise ValueError("feature mapping key must equal FeatureSet.image_id")
        if image_id not in intrinsics:
            raise ValueError(f"intrinsics are missing image {image_id}")
        K = torch.as_tensor(intrinsics[image_id])
        if K.shape != (3, 3) or not bool(torch.isfinite(K).all()):
            raise ValueError(f"intrinsics for image {image_id} must be finite [3, 3]")
    for matches in pair_matches:
        image0, image1 = matches.pair.image_id0, matches.pair.image_id1
        if image0 not in feature_map or image1 not in feature_map:
            raise ValueError("a MatchSet refers to an unknown image")
        matches.validate_against(feature_map[image0], feature_map[image1])
    _build_match_lookup(pair_matches)
    return feature_map


def _build_match_lookup(
    pair_matches: Sequence[MatchSet],
) -> dict[tuple[int, int], MatchSet]:
    lookup: dict[tuple[int, int], MatchSet] = {}
    for matches in pair_matches:
        key = tuple(sorted((matches.pair.image_id0, matches.pair.image_id1)))
        if key in lookup:
            raise ValueError(f"duplicate MatchSet for unordered image pair {key}")
        lookup[key] = matches
    return lookup


def _matches_from_registered_images(
    registered_image_ids: Sequence[int],
    new_image_id: int,
    match_lookup: Mapping[tuple[int, int], MatchSet],
) -> tuple[MatchSet, ...]:
    result = []
    for registered_id in sorted(registered_image_ids):
        key = tuple(sorted((registered_id, new_image_id)))
        matches = match_lookup.get(key)
        if matches is None:
            continue
        result.append(_orient_match(matches, registered_id, new_image_id))
    return tuple(result)


def _orient_match(matches: MatchSet, image_id0: int, image_id1: int) -> MatchSet:
    if matches.pair == ImagePair(image_id0, image_id1):
        return matches
    if matches.pair != ImagePair(image_id1, image_id0):
        raise ValueError("MatchSet does not describe the requested image pair")
    return MatchSet(
        pair=ImagePair(image_id0, image_id1),
        matcher_type=matches.matcher_type,
        indices=matches.indices[:, [1, 0]],
        scores=matches.scores,
        metadata=matches.metadata,
    )
