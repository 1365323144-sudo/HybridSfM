"""Classical camera and multi-view geometry algorithms."""

from .camera import PinholeCamera, ProjectionResult
from .epipolar import (
    EssentialRansacResult,
    enforce_essential_constraints,
    essential_sampson_distances,
    essential_to_fundamental,
    estimate_essential_eight_point,
    normalize_camera_points,
    ransac_essential,
    sampson_distances,
    verify_essential,
)
from .homography import (
    HomographyRansacResult,
    estimate_homography_dlt,
    homography_reprojection_errors,
    normalize_points_2d,
    project_homography,
    ransac_homography,
    verify_homography,
)
from .reprojection import (
    from_homogeneous,
    reprojection_errors,
    reprojection_errors_2d,
    reprojection_residuals,
    to_homogeneous,
)
from .pose import (
    RelativePoseCandidate,
    RelativePoseResult,
    decompose_essential,
    recover_relative_pose,
)
from .pnp import PnPRansacResult, estimate_pose_dlt, ransac_pnp
from .triangulation import TriangulationResult, triangulate_points_dlt

__all__ = [
    "HomographyRansacResult",
    "EssentialRansacResult",
    "PinholeCamera",
    "PnPRansacResult",
    "ProjectionResult",
    "RelativePoseCandidate",
    "RelativePoseResult",
    "TriangulationResult",
    "estimate_homography_dlt",
    "estimate_pose_dlt",
    "decompose_essential",
    "enforce_essential_constraints",
    "essential_sampson_distances",
    "essential_to_fundamental",
    "estimate_essential_eight_point",
    "from_homogeneous",
    "homography_reprojection_errors",
    "normalize_points_2d",
    "normalize_camera_points",
    "project_homography",
    "ransac_homography",
    "ransac_essential",
    "ransac_pnp",
    "recover_relative_pose",
    "reprojection_errors",
    "reprojection_errors_2d",
    "reprojection_residuals",
    "to_homogeneous",
    "triangulate_points_dlt",
    "sampson_distances",
    "verify_essential",
    "verify_homography",
]
