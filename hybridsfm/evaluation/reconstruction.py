"""Sparse-reconstruction metrics shared by Mini-SfM and COLMAP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from hybridsfm.data import FeatureSet
from hybridsfm.geometry.camera import PinholeCamera


@dataclass(frozen=True, slots=True)
class SparseReconstructionMetrics:
    num_registered_images: int
    num_points3d: int
    num_observations: int
    mean_track_length: float
    mean_reprojection_error_px: float
    reprojection_rmse_px: float


def evaluate_mini_sfm_reconstruction(
    cameras: Mapping[int, PinholeCamera], features: Mapping[int, FeatureSet], tracks
) -> SparseReconstructionMetrics:
    """Reproject every stored track observation after the final BA state."""

    errors = []
    observations = 0
    for track in tracks.sorted_tracks():
        for image_id, keypoint_id in track.observations.items():
            if image_id not in cameras:
                continue
            projection = cameras[image_id].project(track.point3d[None])
            if not bool(projection.valid_mask[0]):
                continue
            observed = features[image_id].keypoints[keypoint_id].to(torch.float64)
            errors.append(torch.linalg.vector_norm(projection.pixels[0] - observed))
            observations += 1
    if errors:
        tensor = torch.stack(errors)
        mean_error = float(tensor.mean())
        rmse = float(torch.sqrt(torch.mean(tensor.square())))
    else:
        mean_error = float("nan")
        rmse = float("nan")
    num_points = len(tracks)
    return SparseReconstructionMetrics(
        num_registered_images=len(cameras),
        num_points3d=num_points,
        num_observations=observations,
        mean_track_length=observations / num_points if num_points else 0.0,
        mean_reprojection_error_px=mean_error,
        reprojection_rmse_px=rmse,
    )
