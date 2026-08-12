"""Calibrated two-view SfM initialization."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hybridsfm.data import FeatureSet, GeometricVerification, MatchSet
from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.geometry.epipolar import verify_essential
from hybridsfm.geometry.pose import RelativePoseResult, recover_relative_pose
from hybridsfm.geometry.triangulation import (
    TriangulationResult,
    triangulate_points_dlt,
)


@dataclass(frozen=True, slots=True)
class TwoViewReconstruction:
    """Initial cameras, verified matches, and aligned sparse 3D points."""

    verification: GeometricVerification
    relative_pose: RelativePoseResult
    camera0: PinholeCamera
    camera1: PinholeCamera
    triangulation: TriangulationResult
    inlier_matches: MatchSet
    valid_matches: MatchSet

    @property
    def points3d(self) -> torch.Tensor:
        return self.triangulation.valid_points

    @property
    def num_points3d(self) -> int:
        return self.triangulation.num_valid


def reconstruct_two_view(
    features0: FeatureSet,
    features1: FeatureSet,
    matches: MatchSet,
    K0: torch.Tensor,
    K1: torch.Tensor,
    *,
    essential_threshold_px: float = 1.5,
    essential_confidence: float = 0.999,
    essential_max_iterations: int = 10000,
    max_reprojection_error_px: float = 3.0,
    min_parallax_deg: float = 1.0,
    seed: int = 0,
) -> TwoViewReconstruction:
    """Run robust relative pose recovery and triangulation for one image pair."""

    matches.validate_against(features0, features1)
    if features0.device != features1.device or features0.device != matches.device:
        raise ValueError("features and matches must be on the same device")
    device = features0.device
    K0 = torch.as_tensor(K0, dtype=torch.float64, device=device)
    K1 = torch.as_tensor(K1, dtype=torch.float64, device=device)

    verification = verify_essential(
        features0,
        features1,
        matches,
        K0,
        K1,
        threshold_px=essential_threshold_px,
        confidence=essential_confidence,
        max_iterations=essential_max_iterations,
        seed=seed,
    )
    inlier_matches = verification.inlier_matches
    indices = inlier_matches.indices
    points0 = features0.keypoints[indices[:, 0]].to(torch.float64)
    points1 = features1.keypoints[indices[:, 1]].to(torch.float64)

    relative_pose = recover_relative_pose(
        verification.model, K0, K1, points0, points1
    )
    identity = torch.eye(3, dtype=torch.float64, device=device)
    zeros = torch.zeros(3, dtype=torch.float64, device=device)
    camera0 = PinholeCamera(
        K=K0, R=identity, t=zeros, image_size=features0.image_size
    )
    camera1 = PinholeCamera(
        K=K1,
        R=relative_pose.R,
        t=relative_pose.t,
        image_size=features1.image_size,
    )
    triangulation = triangulate_points_dlt(
        camera0,
        camera1,
        points0,
        points1,
        max_reprojection_error_px=max_reprojection_error_px,
        min_parallax_deg=min_parallax_deg,
    )
    valid_matches = inlier_matches.filtered(triangulation.valid_mask)
    return TwoViewReconstruction(
        verification=verification,
        relative_pose=relative_pose,
        camera0=camera0,
        camera1=camera1,
        triangulation=triangulation,
        inlier_matches=inlier_matches,
        valid_matches=valid_matches,
    )
