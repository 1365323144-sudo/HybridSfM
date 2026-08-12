"""COLMAP geometric verification and incremental-mapping backend."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Mapping, Sequence

import numpy as np
import torch

from hybridsfm.colmap.database import (
    ColmapDatabaseResult,
    database_statistics,
    write_colmap_database,
    write_pair_list,
)
from hybridsfm.colmap.io import (
    ColmapSparseModel,
    convert_reconstruction,
    save_colmap_outputs,
)
from hybridsfm.data import FeatureSet, MatchSet


@dataclass(frozen=True, slots=True)
class ColmapMapperConfig:
    """Small-scene settings kept explicit for reproducible comparisons."""

    verification_max_error_px: float = 1.5
    min_num_inliers: int = 15
    init_min_num_inliers: int = 30
    init_min_tri_angle_deg: float = 1.0
    abs_pose_max_error_px: float = 3.0
    abs_pose_min_num_inliers: int = 10
    abs_pose_min_inlier_ratio: float = 0.25
    filter_max_reprojection_error_px: float = 3.0
    filter_min_tri_angle_deg: float = 1.0
    ba_max_num_iterations: int = 200
    seed: int = 0

    def __post_init__(self) -> None:
        positive = (
            self.verification_max_error_px,
            self.init_min_tri_angle_deg,
            self.abs_pose_max_error_px,
            self.filter_max_reprojection_error_px,
            self.filter_min_tri_angle_deg,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("COLMAP geometric thresholds must be positive")
        if self.min_num_inliers < 8 or self.init_min_num_inliers < 8:
            raise ValueError("two-view inlier minima must be at least 8")
        if self.abs_pose_min_num_inliers < 4:
            raise ValueError("absolute-pose inlier minimum must be at least 4")
        if not 0.0 <= self.abs_pose_min_inlier_ratio <= 1.0:
            raise ValueError("absolute-pose inlier ratio must be in [0, 1]")
        if self.ba_max_num_iterations < 1:
            raise ValueError("BA iteration limit must be positive")


@dataclass(frozen=True, slots=True)
class ColmapMappingResult:
    """Selected sparse model and the files/audit information behind it."""

    reconstruction: object
    model: ColmapSparseModel
    database: ColmapDatabaseResult
    database_stats: dict[str, int]
    output_paths: dict[str, Path]
    num_models: int
    model_index: int


def reconstruct_with_colmap(
    image_paths: Mapping[int, Path | str],
    features: Mapping[int, FeatureSet],
    pair_matches: Sequence[MatchSet],
    intrinsics: Mapping[int, torch.Tensor | np.ndarray],
    output_dir: Path | str,
    *,
    config: ColmapMapperConfig | None = None,
    overwrite: bool = False,
) -> ColmapMappingResult:
    """Run COLMAP while keeping HybridSfM's externally computed front end."""

    pycolmap = _import_pycolmap()
    config = ColmapMapperConfig() if config is None else config
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    database_result = write_colmap_database(
        output / "database.db",
        image_paths,
        features,
        pair_matches,
        intrinsics,
        overwrite=overwrite,
    )
    pairs_path = write_pair_list(
        output / "pairs.txt", pair_matches, database_result.image_name_map
    )

    verification = pycolmap.TwoViewGeometryOptions()
    verification.min_num_inliers = config.min_num_inliers
    verification.detect_watermark = False
    verification.compute_relative_pose = True
    verification.ransac.max_error = config.verification_max_error_px
    verification.ransac.random_seed = config.seed
    pycolmap.verify_matches(database_result.path, pairs_path, verification)

    mapper_options = _mapper_options(pycolmap, config, len(features))
    native_output = output / "mapper"
    if overwrite and native_output.exists():
        if not native_output.is_dir():
            raise ValueError(f"COLMAP mapper output is not a directory: {native_output}")
        shutil.rmtree(native_output)
    native_output.mkdir(parents=True, exist_ok=True)
    common_parent = _common_image_parent(image_paths)
    reconstructions = pycolmap.incremental_mapping(
        database_path=database_result.path,
        image_path=common_parent,
        output_path=native_output,
        options=mapper_options,
    )
    if not reconstructions:
        stats = database_statistics(database_result.path)
        raise RuntimeError(
            "COLMAP could not initialize a reconstruction "
            f"({stats['num_inlier_matches']} verified inlier matches)"
        )

    model_index, reconstruction = max(
        reconstructions.items(),
        key=lambda item: (
            item[1].num_reg_images(),
            item[1].num_points3D(),
            item[1].compute_num_observations(),
        ),
    )
    inverse_image_ids = {
        database_id: project_id
        for project_id, database_id in database_result.image_id_map.items()
    }
    model = convert_reconstruction(reconstruction, inverse_image_ids)
    output_paths = save_colmap_outputs(reconstruction, model, output)
    output_paths["database"] = database_result.path
    output_paths["pairs"] = pairs_path
    return ColmapMappingResult(
        reconstruction=reconstruction,
        model=model,
        database=database_result,
        database_stats=database_statistics(database_result.path),
        output_paths=output_paths,
        num_models=len(reconstructions),
        model_index=int(model_index),
    )


def _mapper_options(pycolmap, config: ColmapMapperConfig, num_images: int):
    options = pycolmap.IncrementalPipelineOptions()
    options.min_num_matches = config.min_num_inliers
    options.multiple_models = False
    options.min_model_size = min(2, num_images)
    options.random_seed = config.seed
    options.extract_colors = True

    # Intrinsics were loaded from calibration files and are the same controlled
    # input for both backends.  Letting one backend change them would confound
    # the comparison.
    options.ba_refine_focal_length = False
    options.ba_refine_principal_point = False
    options.ba_refine_extra_params = False
    options.ba_local_max_num_iterations = config.ba_max_num_iterations
    options.ba_global_max_num_iterations = config.ba_max_num_iterations

    options.mapper.init_min_num_inliers = config.init_min_num_inliers
    options.mapper.init_min_tri_angle = config.init_min_tri_angle_deg
    options.mapper.abs_pose_max_error = config.abs_pose_max_error_px
    options.mapper.abs_pose_min_num_inliers = config.abs_pose_min_num_inliers
    options.mapper.abs_pose_min_inlier_ratio = config.abs_pose_min_inlier_ratio
    options.mapper.abs_pose_refine_focal_length = False
    options.mapper.abs_pose_refine_extra_params = False
    options.mapper.filter_max_reproj_error = config.filter_max_reprojection_error_px
    options.mapper.filter_min_tri_angle = config.filter_min_tri_angle_deg
    options.mapper.random_seed = config.seed

    options.triangulation.min_angle = config.filter_min_tri_angle_deg
    options.triangulation.merge_max_reproj_error = (
        config.filter_max_reprojection_error_px
    )
    options.triangulation.complete_max_reproj_error = (
        config.filter_max_reprojection_error_px
    )
    options.triangulation.ignore_two_view_tracks = False
    options.triangulation.random_seed = config.seed
    options.check()
    return options


def _common_image_parent(image_paths: Mapping[int, Path | str]) -> Path:
    resolved = [Path(path).resolve() for path in image_paths.values()]
    parents = {path.parent for path in resolved}
    if len(parents) != 1:
        raise ValueError("all COLMAP input images must currently share one directory")
    return parents.pop()


def _import_pycolmap():
    try:
        import pycolmap
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "PyCOLMAP is required for the COLMAP backend; install pycolmap first"
        ) from exc
    return pycolmap
