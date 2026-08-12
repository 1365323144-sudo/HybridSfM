"""Pinhole-camera representation and projection utilities.

The project uses the world-to-camera convention throughout::

    X_camera = R_cw @ X_world + t_cw
    pixel ~ K @ X_camera

Consequently, the camera center in world coordinates is
``C_world = -R_cw.T @ t_cw``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from hybridsfm.data import ImageSize

ArrayLike = torch.Tensor | np.ndarray | Sequence[float] | Sequence[int]


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    """Result of projecting world points into one camera.

    Shapes:
        pixels: ``[N, 2]`` pixel coordinates in ``(x, y)`` order.
        depths: ``[N]`` camera-frame z coordinates.
        camera_points: ``[N, 3]`` points after the world-to-camera transform.
        valid_mask: ``[N]``; finite points lying in front of the camera.
    """

    pixels: torch.Tensor
    depths: torch.Tensor
    camera_points: torch.Tensor
    valid_mask: torch.Tensor


@dataclass(frozen=True, slots=True)
class PinholeCamera:
    """Calibrated pinhole camera using a world-to-camera pose.

    All camera matrices are converted to ``float64`` because multi-view
    geometry is especially sensitive to accumulated numerical error.
    """

    K: ArrayLike
    R: ArrayLike
    t: ArrayLike
    image_size: ImageSize | Sequence[int] | None = None

    def __post_init__(self) -> None:
        K = _as_float64_tensor(self.K, name="K")
        R = _as_float64_tensor(self.R, name="R", device=K.device)
        t = _as_float64_tensor(self.t, name="t", device=K.device)

        if K.shape != (3, 3):
            raise ValueError("K must have shape [3, 3]")
        if R.shape != (3, 3):
            raise ValueError("R must have shape [3, 3]")
        if t.shape not in ((3,), (3, 1)):
            raise ValueError("t must have shape [3] or [3, 1]")
        t = t.reshape(3)

        if not bool(torch.isfinite(K).all()):
            raise ValueError("K must contain only finite values")
        if not bool(torch.isfinite(R).all()):
            raise ValueError("R must contain only finite values")
        if not bool(torch.isfinite(t).all()):
            raise ValueError("t must contain only finite values")
        if not bool(K[0, 0] > 0) or not bool(K[1, 1] > 0):
            raise ValueError("K focal lengths fx and fy must be positive")

        expected_last_row = torch.tensor(
            [0.0, 0.0, 1.0], dtype=K.dtype, device=K.device
        )
        if not torch.allclose(K[2], expected_last_row, atol=1e-10, rtol=1e-10):
            raise ValueError("K must use the standard last row [0, 0, 1]")

        identity = torch.eye(3, dtype=R.dtype, device=R.device)
        if not torch.allclose(R.T @ R, identity, atol=1e-7, rtol=1e-7):
            raise ValueError("R must be an orthonormal rotation matrix")
        if not torch.allclose(
            torch.linalg.det(R),
            torch.tensor(1.0, dtype=R.dtype, device=R.device),
            atol=1e-7,
            rtol=1e-7,
        ):
            raise ValueError("R must have determinant +1")

        object.__setattr__(self, "K", K)
        object.__setattr__(self, "R", R)
        object.__setattr__(self, "t", t)
        if self.image_size is not None:
            object.__setattr__(self, "image_size", ImageSize.from_value(self.image_size))

    @classmethod
    def from_parameters(
        cls,
        *,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        R: ArrayLike | None = None,
        t: ArrayLike | None = None,
        image_size: ImageSize | Sequence[int] | None = None,
        device: torch.device | str | None = None,
    ) -> PinholeCamera:
        """Construct a camera from common intrinsic parameters."""

        K = torch.tensor(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=torch.float64,
            device=device,
        )
        rotation = (
            torch.eye(3, dtype=torch.float64, device=device) if R is None else R
        )
        translation = (
            torch.zeros(3, dtype=torch.float64, device=device) if t is None else t
        )
        return cls(K=K, R=rotation, t=translation, image_size=image_size)

    @property
    def device(self) -> torch.device:
        return self.K.device

    @property
    def extrinsic_matrix(self) -> torch.Tensor:
        """Return the world-to-camera matrix ``[R_cw | t_cw]``."""

        return torch.cat((self.R, self.t[:, None]), dim=1)

    @property
    def projection_matrix(self) -> torch.Tensor:
        """Return the pixel projection matrix ``K [R_cw | t_cw]``."""

        return self.K @ self.extrinsic_matrix

    @property
    def camera_center_world(self) -> torch.Tensor:
        """Return the optical center in world coordinates."""

        return -(self.R.T @ self.t)

    def world_to_camera(self, points_world: ArrayLike) -> torch.Tensor:
        """Transform ``[N, 3]`` world points into the camera frame."""

        points = _validate_points(
            points_world, dimensions=3, name="points_world", device=self.device
        )
        return points @ self.R.T + self.t

    def project(
        self, points_world: ArrayLike, *, min_depth: float = 1e-8
    ) -> ProjectionResult:
        """Project world points and report which points are visible in front."""

        if min_depth <= 0:
            raise ValueError("min_depth must be positive")
        camera_points = self.world_to_camera(points_world)
        depths = camera_points[:, 2]
        homogeneous_pixels = camera_points @ self.K.T
        scales = homogeneous_pixels[:, 2]
        finite = torch.isfinite(homogeneous_pixels).all(dim=1)
        nonzero_scale = scales.abs() > torch.finfo(scales.dtype).eps
        safe_scales = torch.where(nonzero_scale, scales, torch.ones_like(scales))
        pixels = homogeneous_pixels[:, :2] / safe_scales[:, None]
        pixels = torch.where(
            nonzero_scale[:, None], pixels, torch.full_like(pixels, torch.inf)
        )
        valid = finite & nonzero_scale & (depths > min_depth)
        return ProjectionResult(
            pixels=pixels,
            depths=depths,
            camera_points=camera_points,
            valid_mask=valid,
        )

    def pixel_to_normalized(self, pixels: ArrayLike) -> torch.Tensor:
        """Convert pixel coordinates to normalized camera-plane coordinates."""

        pixels_tensor = _validate_points(
            pixels, dimensions=2, name="pixels", device=self.device
        )
        ones = torch.ones(
            (len(pixels_tensor), 1),
            dtype=pixels_tensor.dtype,
            device=pixels_tensor.device,
        )
        homogeneous_pixels = torch.cat((pixels_tensor, ones), dim=1)
        normalized_h = torch.linalg.solve(self.K, homogeneous_pixels.T).T
        scale = normalized_h[:, 2]
        if not bool((scale.abs() > torch.finfo(scale.dtype).eps).all()):
            raise ValueError("K produced invalid normalized image coordinates")
        return normalized_h[:, :2] / scale[:, None]

    def normalized_to_pixel(self, points: ArrayLike) -> torch.Tensor:
        """Convert normalized camera-plane coordinates to pixels."""

        normalized = _validate_points(
            points, dimensions=2, name="points", device=self.device
        )
        ones = torch.ones(
            (len(normalized), 1), dtype=normalized.dtype, device=normalized.device
        )
        pixel_h = torch.cat((normalized, ones), dim=1) @ self.K.T
        scale = pixel_h[:, 2]
        if not bool((scale.abs() > torch.finfo(scale.dtype).eps).all()):
            raise ValueError("K produced invalid pixel coordinates")
        return pixel_h[:, :2] / scale[:, None]

    def to(self, device: torch.device | str) -> PinholeCamera:
        """Return a copy whose matrices are stored on ``device``."""

        return PinholeCamera(
            K=self.K.to(device),
            R=self.R.to(device),
            t=self.t.to(device),
            image_size=self.image_size,
        )


def _as_float64_tensor(
    value: ArrayLike,
    *,
    name: str,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    try:
        return torch.as_tensor(value, dtype=torch.float64, device=device).detach().contiguous()
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{name} cannot be converted to a tensor") from exc


def _validate_points(
    points: ArrayLike,
    *,
    dimensions: int,
    name: str,
    device: torch.device,
) -> torch.Tensor:
    tensor = _as_float64_tensor(points, name=name, device=device)
    if tensor.ndim != 2 or tensor.shape[1] != dimensions:
        raise ValueError(f"{name} must have shape [N, {dimensions}]")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must contain only finite values")
    return tensor
