"""Convert PyCOLMAP sparse models to HybridSfM's camera/data conventions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from hybridsfm.geometry.camera import PinholeCamera


@dataclass(frozen=True, slots=True)
class ColmapSparseModel:
    """A backend-neutral view of a selected COLMAP reconstruction."""

    cameras: dict[int, PinholeCamera]
    points3d: np.ndarray
    colors: np.ndarray
    point3d_ids: np.ndarray
    track_lengths: np.ndarray
    num_observations: int
    mean_track_length: float
    mean_reprojection_error_px: float
    reprojection_rmse_px: float

    @property
    def registered_image_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self.cameras))

    @property
    def num_points3d(self) -> int:
        return len(self.points3d)


def convert_reconstruction(
    reconstruction,
    database_to_project_image_id: Mapping[int, int],
) -> ColmapSparseModel:
    """Convert poses from COLMAP's world-to-camera convention without inversion."""

    cameras: dict[int, PinholeCamera] = {}
    for database_image_id in reconstruction.reg_image_ids():
        image = reconstruction.image(database_image_id)
        project_image_id = database_to_project_image_id[int(database_image_id)]
        camera = reconstruction.camera(image.camera_id)
        pose = image.cam_from_world()
        cameras[project_image_id] = PinholeCamera(
            K=np.asarray(camera.calibration_matrix(), dtype=np.float64),
            R=np.asarray(pose.rotation.matrix(), dtype=np.float64),
            t=np.asarray(pose.translation, dtype=np.float64),
            image_size=(int(camera.width), int(camera.height)),
        )

    point_ids = sorted(int(point_id) for point_id in reconstruction.point3D_ids())
    if point_ids:
        points = np.stack(
            [np.asarray(reconstruction.point3D(point_id).xyz) for point_id in point_ids]
        ).astype(np.float64, copy=False)
        colors = np.stack(
            [np.asarray(reconstruction.point3D(point_id).color) for point_id in point_ids]
        ).astype(np.uint8, copy=False)
        track_lengths = np.asarray(
            [reconstruction.point3D(point_id).track.length() for point_id in point_ids],
            dtype=np.int64,
        )
    else:
        points = np.empty((0, 3), dtype=np.float64)
        colors = np.empty((0, 3), dtype=np.uint8)
        track_lengths = np.empty(0, dtype=np.int64)

    residuals = []
    for point_id in point_ids:
        point = reconstruction.point3D(point_id)
        for element in point.track.elements:
            image = reconstruction.image(element.image_id)
            observed = np.asarray(image.point2D(element.point2D_idx).xy)
            predicted = np.asarray(image.project_point(point.xyz))
            residuals.append(float(np.linalg.norm(observed - predicted)))
    reprojection_rmse = (
        float(np.sqrt(np.mean(np.square(residuals))))
        if residuals
        else float("nan")
    )

    return ColmapSparseModel(
        cameras=cameras,
        points3d=points,
        colors=colors,
        point3d_ids=np.asarray(point_ids, dtype=np.int64),
        track_lengths=track_lengths,
        num_observations=int(reconstruction.compute_num_observations()),
        mean_track_length=(
            float(reconstruction.compute_mean_track_length()) if point_ids else 0.0
        ),
        mean_reprojection_error_px=(
            float(reconstruction.compute_mean_reprojection_error())
            if point_ids
            else float("nan")
        ),
        reprojection_rmse_px=reprojection_rmse,
    )


def save_colmap_outputs(
    reconstruction,
    model: ColmapSparseModel,
    output_dir: Path | str,
) -> dict[str, Path]:
    """Persist native COLMAP files plus a compact NumPy interchange file."""

    output = Path(output_dir)
    binary_dir = output / "model"
    text_dir = output / "model_text"
    binary_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    reconstruction.write(binary_dir)
    reconstruction.write_text(text_dir)
    ply_path = output / "sparse.ply"
    reconstruction.export_PLY(ply_path)
    npz_path = output / "reconstruction.npz"
    registered = np.asarray(model.registered_image_ids, dtype=np.int64)
    np.savez_compressed(
        npz_path,
        registered_image_ids=registered,
        point3d_ids=model.point3d_ids,
        points3d=model.points3d,
        colors=model.colors,
        track_lengths=model.track_lengths,
        K=np.stack([model.cameras[index].K.numpy() for index in registered]),
        R_cw=np.stack([model.cameras[index].R.numpy() for index in registered]),
        t_cw=np.stack([model.cameras[index].t.numpy() for index in registered]),
        camera_centers=np.stack(
            [model.cameras[index].camera_center_world.numpy() for index in registered]
        ),
        scale_ambiguous=np.asarray(True, dtype=np.bool_),
    )
    return {
        "binary_model": binary_dir,
        "text_model": text_dir,
        "pointcloud": ply_path,
        "reconstruction": npz_path,
    }
