"""Register a new image against an existing sparse reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

from hybridsfm.data import FeatureSet, MatchSet
from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.geometry.pnp import PnPRansacResult, ransac_pnp
from hybridsfm.geometry.triangulation import triangulate_points_dlt
from hybridsfm.mini_sfm.tracks import (
    Observation,
    TrackManager,
    TwoDThreeDCorrespondences,
)


@dataclass(frozen=True, slots=True)
class IncrementalRegistrationResult:
    """New camera pose plus all Track changes caused by its registration."""

    camera: PinholeCamera
    pnp: PnPRansacResult
    correspondences: TwoDThreeDCorrespondences
    num_pnp_observations_added: int
    num_tracks_extended: int
    num_new_tracks: int


def register_image(
    cameras: Mapping[int, PinholeCamera],
    features: Mapping[int, FeatureSet],
    tracks: TrackManager,
    new_features: FeatureSet,
    pair_matches: Sequence[MatchSet],
    K: torch.Tensor,
    *,
    pnp_threshold_px: float = 3.0,
    pnp_max_iterations: int = 5000,
    min_pnp_inliers: int = 6,
    min_pnp_inlier_ratio: float = 0.0,
    max_reprojection_error_px: float = 3.0,
    min_parallax_deg: float = 1.0,
    seed: int = 0,
) -> IncrementalRegistrationResult:
    """Register one image, attach observations, and triangulate unseen tracks.

    PnP quality is accepted before mutating ``tracks``.  This lets a mapper try
    another candidate image after a weak pose without contaminating the model.
    """

    new_image_id = new_features.image_id
    if min_pnp_inliers < 6:
        raise ValueError("min_pnp_inliers must be at least 6")
    if not 0.0 <= min_pnp_inlier_ratio <= 1.0:
        raise ValueError("min_pnp_inlier_ratio must be in [0, 1]")
    if new_image_id in cameras:
        raise ValueError(f"image {new_image_id} is already registered")
    for matches in pair_matches:
        if matches.pair.image_id1 != new_image_id:
            raise ValueError("pair matches must be ordered registered_image -> new_image")
        if matches.pair.image_id0 not in cameras:
            raise ValueError(f"image {matches.pair.image_id0} has no registered camera")
        if matches.pair.image_id0 not in features:
            raise ValueError(f"features are missing image {matches.pair.image_id0}")
        matches.validate_against(features[matches.pair.image_id0], new_features)

    correspondences = tracks.build_2d3d_correspondences(pair_matches, new_features)
    if len(correspondences) < 6:
        raise RuntimeError(
            f"only {len(correspondences)} unique 2D--3D correspondences; PnP needs at least 6"
        )
    pnp = ransac_pnp(
        correspondences.points3d,
        correspondences.points2d,
        K,
        threshold_px=pnp_threshold_px,
        max_iterations=pnp_max_iterations,
        sampling_scores=correspondences.scores,
        seed=seed,
    )
    inlier_ratio = pnp.num_inliers / len(correspondences)
    if pnp.num_inliers < min_pnp_inliers:
        raise RuntimeError(
            f"PnP found only {pnp.num_inliers} inliers; "
            f"at least {min_pnp_inliers} are required"
        )
    if inlier_ratio < min_pnp_inlier_ratio:
        raise RuntimeError(
            f"PnP inlier ratio {inlier_ratio:.3f} is below the required "
            f"{min_pnp_inlier_ratio:.3f}"
        )
    camera = PinholeCamera(
        K=K,
        R=pnp.R,
        t=pnp.t,
        image_size=new_features.image_size,
    )

    added_pnp = 0
    for track_id, keypoint_id, is_inlier in zip(
        correspondences.track_ids,
        correspondences.keypoint_ids,
        pnp.inlier_mask,
    ):
        if not bool(is_inlier):
            continue
        tracks.add_observation(
            int(track_id), Observation(new_image_id, int(keypoint_id))
        )
        added_pnp += 1

    extended = 0
    created = 0
    all_cameras = dict(cameras)
    all_cameras[new_image_id] = camera
    all_features = dict(features)
    all_features[new_image_id] = new_features
    for matches in pair_matches:
        extended += _extend_existing_tracks(
            matches,
            all_cameras,
            all_features,
            tracks,
            threshold_px=max_reprojection_error_px,
        )
        created += _triangulate_new_tracks(
            matches,
            all_cameras,
            all_features,
            tracks,
            max_reprojection_error_px=max_reprojection_error_px,
            min_parallax_deg=min_parallax_deg,
        )

    return IncrementalRegistrationResult(
        camera=camera,
        pnp=pnp,
        correspondences=correspondences,
        num_pnp_observations_added=added_pnp,
        num_tracks_extended=extended,
        num_new_tracks=created,
    )


def _extend_existing_tracks(
    matches: MatchSet,
    cameras: Mapping[int, PinholeCamera],
    features: Mapping[int, FeatureSet],
    tracks: TrackManager,
    *,
    threshold_px: float,
) -> int:
    image0 = matches.pair.image_id0
    image1 = matches.pair.image_id1
    order = matches.scores.argsort(descending=True, stable=True)
    added = 0
    for match_index in order:
        keypoint0, keypoint1 = (int(value) for value in matches.indices[match_index])
        track0 = tracks.track_id_for(image0, keypoint0)
        track1 = tracks.track_id_for(image1, keypoint1)
        if track0 is None and track1 is None:
            continue
        if track0 is not None and track1 is not None:
            continue
        track_id = track0 if track0 is not None else track1
        assert track_id is not None
        target_image = image1 if track1 is None else image0
        target_keypoint = keypoint1 if track1 is None else keypoint0
        if tracks.tracks[track_id].observation(target_image) is not None:
            continue
        observed = features[target_image].keypoints[target_keypoint].to(torch.float64)
        projection = cameras[target_image].project(
            tracks.tracks[track_id].point3d[None]
        )
        error = torch.linalg.vector_norm(projection.pixels[0] - observed)
        if bool(projection.valid_mask[0]) and bool(error <= threshold_px):
            try:
                tracks.add_observation(
                    track_id, Observation(target_image, target_keypoint)
                )
            except ValueError:
                continue
            added += 1
    return added


def _triangulate_new_tracks(
    matches: MatchSet,
    cameras: Mapping[int, PinholeCamera],
    features: Mapping[int, FeatureSet],
    tracks: TrackManager,
    *,
    max_reprojection_error_px: float,
    min_parallax_deg: float,
) -> int:
    image0 = matches.pair.image_id0
    image1 = matches.pair.image_id1
    candidate_rows = []
    for row in matches.indices:
        keypoint0, keypoint1 = int(row[0]), int(row[1])
        if tracks.track_id_for(image0, keypoint0) is not None:
            continue
        if tracks.track_id_for(image1, keypoint1) is not None:
            continue
        candidate_rows.append((keypoint0, keypoint1))
    if not candidate_rows:
        return 0

    indices = torch.tensor(candidate_rows, dtype=torch.int64, device=matches.device)
    points0 = features[image0].keypoints[indices[:, 0]].to(torch.float64)
    points1 = features[image1].keypoints[indices[:, 1]].to(torch.float64)
    result = triangulate_points_dlt(
        cameras[image0],
        cameras[image1],
        points0,
        points1,
        max_reprojection_error_px=max_reprojection_error_px,
        min_parallax_deg=min_parallax_deg,
    )

    created = 0
    for row, point, valid in zip(indices, result.points3d, result.valid_mask):
        if not bool(valid):
            continue
        keypoint0, keypoint1 = int(row[0]), int(row[1])
        if tracks.track_id_for(image0, keypoint0) is not None:
            continue
        if tracks.track_id_for(image1, keypoint1) is not None:
            continue
        tracks.create_track(
            point,
            observations=(
                Observation(image0, keypoint0),
                Observation(image1, keypoint1),
            ),
        )
        created += 1
    return created
