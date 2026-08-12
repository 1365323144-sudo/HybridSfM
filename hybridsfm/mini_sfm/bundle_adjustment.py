"""Sparse bundle adjustment over calibrated cameras and feature tracks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from hybridsfm.data import FeatureSet
from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.mini_sfm.tracks import TrackManager


@dataclass(frozen=True, slots=True)
class BundleAdjustmentResult:
    """Optimized calibrated cameras and sparse points in one fixed gauge."""

    cameras: dict[int, PinholeCamera]
    points3d: dict[int, torch.Tensor]
    optimized_track_ids: tuple[int, ...]
    num_observations: int
    initial_rmse_px: float
    final_rmse_px: float
    initial_median_error_px: float
    final_median_error_px: float
    evaluations: int
    success: bool
    message: str


def bundle_adjust(
    cameras: Mapping[int, PinholeCamera],
    features: Mapping[int, FeatureSet],
    tracks: TrackManager,
    *,
    fixed_camera_id: int = 0,
    scale_anchor_camera_id: int = 1,
    huber_scale_px: float = 1.0,
    max_evaluations: int = 50,
) -> BundleAdjustmentResult:
    """Jointly minimize all Track reprojection residuals.

    The first camera pose is fixed to remove global rotation and translation.
    The scale-anchor camera translation is also fixed so monocular scale cannot
    drift, while its rotation remains optimizable.
    """

    if fixed_camera_id not in cameras:
        raise ValueError("fixed_camera_id is not registered")
    if scale_anchor_camera_id not in cameras:
        raise ValueError("scale_anchor_camera_id is not registered")
    if fixed_camera_id == scale_anchor_camera_id:
        raise ValueError("fixed and scale-anchor cameras must be different")
    if huber_scale_px <= 0 or max_evaluations <= 0:
        raise ValueError("huber_scale_px and max_evaluations must be positive")
    for image_id in cameras:
        if image_id not in features:
            raise ValueError(f"features are missing registered image {image_id}")

    camera_ids = tuple(sorted(cameras))
    track_ids = tuple(
        track.track_id
        for track in tracks.sorted_tracks()
        if sum(image_id in cameras for image_id in track.observations) >= 2
    )
    if not track_ids:
        raise ValueError("bundle adjustment needs at least one multi-view track")
    track_to_index = {track_id: index for index, track_id in enumerate(track_ids)}

    observation_camera_ids: list[int] = []
    observation_point_indices: list[int] = []
    observed_pixels: list[np.ndarray] = []
    for track_id in track_ids:
        track = tracks.tracks[track_id]
        for image_id, keypoint_id in sorted(track.observations.items()):
            if image_id not in cameras:
                continue
            observation_camera_ids.append(image_id)
            observation_point_indices.append(track_to_index[track_id])
            observed_pixels.append(
                features[image_id].keypoints[keypoint_id].detach().cpu().numpy()
            )
    if len(observed_pixels) < 2:
        raise ValueError("bundle adjustment needs at least two observations")

    layout = _ParameterLayout(
        camera_ids=camera_ids,
        track_ids=track_ids,
        fixed_camera_id=fixed_camera_id,
        scale_anchor_camera_id=scale_anchor_camera_id,
    )
    initial = layout.pack(cameras, tracks)
    observation_camera_ids_array = np.asarray(observation_camera_ids, dtype=np.int64)
    observation_point_indices_array = np.asarray(
        observation_point_indices, dtype=np.int64
    )
    observed_pixels_array = np.asarray(observed_pixels, dtype=np.float64)
    intrinsics = {
        image_id: cameras[image_id].K.detach().cpu().numpy() for image_id in camera_ids
    }
    fixed_rotations = {
        image_id: cameras[image_id].R.detach().cpu().numpy() for image_id in camera_ids
    }
    fixed_translations = {
        image_id: cameras[image_id].t.detach().cpu().numpy() for image_id in camera_ids
    }

    def residual_function(parameters: np.ndarray) -> np.ndarray:
        rotations, translations, points = layout.unpack(
            parameters, fixed_rotations, fixed_translations
        )
        residuals = np.empty((len(observed_pixels_array), 2), dtype=np.float64)
        for image_id in camera_ids:
            selected = np.flatnonzero(observation_camera_ids_array == image_id)
            if not len(selected):
                continue
            world_points = points[observation_point_indices_array[selected]]
            camera_points = world_points @ rotations[image_id].T + translations[image_id]
            pixel_h = camera_points @ intrinsics[image_id].T
            depth = pixel_h[:, 2]
            valid = depth > 1e-8
            safe_depth = np.where(valid, depth, 1.0)
            predicted = pixel_h[:, :2] / safe_depth[:, None]
            residuals[selected] = observed_pixels_array[selected] - predicted
            residuals[selected[~valid]] = 1e3
        return residuals.reshape(-1)

    sparsity = layout.jacobian_sparsity(
        observation_camera_ids_array, observation_point_indices_array
    )
    initial_residuals = residual_function(initial).reshape(-1, 2)
    optimized = least_squares(
        residual_function,
        initial,
        jac_sparsity=sparsity,
        method="trf",
        x_scale="jac",
        loss="huber",
        f_scale=huber_scale_px,
        max_nfev=max_evaluations,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )
    final_residuals = residual_function(optimized.x).reshape(-1, 2)
    optimized_rotations, optimized_translations, optimized_points = layout.unpack(
        optimized.x, fixed_rotations, fixed_translations
    )

    output_cameras = {
        image_id: PinholeCamera(
            K=cameras[image_id].K,
            R=optimized_rotations[image_id],
            t=optimized_translations[image_id],
            image_size=cameras[image_id].image_size,
        )
        for image_id in camera_ids
    }
    output_points = {
        track_id: torch.tensor(optimized_points[index], dtype=torch.float64)
        for index, track_id in enumerate(track_ids)
    }
    initial_errors = np.linalg.norm(initial_residuals, axis=1)
    final_errors = np.linalg.norm(final_residuals, axis=1)
    return BundleAdjustmentResult(
        cameras=output_cameras,
        points3d=output_points,
        optimized_track_ids=track_ids,
        num_observations=len(observed_pixels_array),
        initial_rmse_px=float(np.sqrt(np.mean(initial_errors**2))),
        final_rmse_px=float(np.sqrt(np.mean(final_errors**2))),
        initial_median_error_px=float(np.median(initial_errors)),
        final_median_error_px=float(np.median(final_errors)),
        evaluations=int(optimized.nfev),
        success=bool(optimized.success),
        message=str(optimized.message),
    )


def apply_bundle_adjustment(
    result: BundleAdjustmentResult, tracks: TrackManager
) -> None:
    """Update Track coordinates after the caller accepts a BA result."""

    for track_id, point in result.points3d.items():
        tracks.update_point(track_id, point)


@dataclass(frozen=True, slots=True)
class _ParameterLayout:
    camera_ids: tuple[int, ...]
    track_ids: tuple[int, ...]
    fixed_camera_id: int
    scale_anchor_camera_id: int

    @property
    def rotation_ids(self) -> tuple[int, ...]:
        return tuple(image_id for image_id in self.camera_ids if image_id != self.fixed_camera_id)

    @property
    def translation_ids(self) -> tuple[int, ...]:
        return tuple(
            image_id
            for image_id in self.camera_ids
            if image_id not in {self.fixed_camera_id, self.scale_anchor_camera_id}
        )

    @property
    def point_offset(self) -> int:
        return 3 * len(self.rotation_ids) + 3 * len(self.translation_ids)

    @property
    def num_parameters(self) -> int:
        return self.point_offset + 3 * len(self.track_ids)

    def rotation_slice(self, image_id: int) -> slice | None:
        if image_id not in self.rotation_ids:
            return None
        index = self.rotation_ids.index(image_id)
        return slice(3 * index, 3 * index + 3)

    def translation_slice(self, image_id: int) -> slice | None:
        if image_id not in self.translation_ids:
            return None
        offset = 3 * len(self.rotation_ids)
        index = self.translation_ids.index(image_id)
        return slice(offset + 3 * index, offset + 3 * index + 3)

    def point_slice(self, point_index: int) -> slice:
        start = self.point_offset + 3 * point_index
        return slice(start, start + 3)

    def pack(
        self, cameras: Mapping[int, PinholeCamera], tracks: TrackManager
    ) -> np.ndarray:
        parameters = np.empty(self.num_parameters, dtype=np.float64)
        for image_id in self.rotation_ids:
            rotation = cameras[image_id].R.detach().cpu().numpy()
            parameters[self.rotation_slice(image_id)] = cv2.Rodrigues(rotation)[0].ravel()
        for image_id in self.translation_ids:
            parameters[self.translation_slice(image_id)] = (
                cameras[image_id].t.detach().cpu().numpy()
            )
        for point_index, track_id in enumerate(self.track_ids):
            parameters[self.point_slice(point_index)] = (
                tracks.tracks[track_id].point3d.detach().cpu().numpy()
            )
        return parameters

    def unpack(
        self,
        parameters: np.ndarray,
        fixed_rotations: Mapping[int, np.ndarray],
        fixed_translations: Mapping[int, np.ndarray],
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray]:
        rotations = {image_id: value.copy() for image_id, value in fixed_rotations.items()}
        translations = {
            image_id: value.copy() for image_id, value in fixed_translations.items()
        }
        for image_id in self.rotation_ids:
            rotations[image_id] = cv2.Rodrigues(parameters[self.rotation_slice(image_id)])[0]
        for image_id in self.translation_ids:
            translations[image_id] = parameters[self.translation_slice(image_id)].copy()
        points = parameters[self.point_offset :].reshape(len(self.track_ids), 3)
        return rotations, translations, points

    def jacobian_sparsity(
        self,
        observation_camera_ids: np.ndarray,
        observation_point_indices: np.ndarray,
    ):
        matrix = lil_matrix((2 * len(observation_camera_ids), self.num_parameters), dtype=np.int8)
        for observation_index, (image_id, point_index) in enumerate(
            zip(observation_camera_ids, observation_point_indices)
        ):
            rows = slice(2 * observation_index, 2 * observation_index + 2)
            rotation = self.rotation_slice(int(image_id))
            translation = self.translation_slice(int(image_id))
            if rotation is not None:
                matrix[rows, rotation] = 1
            if translation is not None:
                matrix[rows, translation] = 1
            matrix[rows, self.point_slice(int(point_index))] = 1
        return matrix.tocsr()
