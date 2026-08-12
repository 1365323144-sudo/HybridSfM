"""Write HybridSfM features and matches to a COLMAP database.

COLMAP's mapper consumes an SQLite database.  This module is deliberately a
thin adapter: feature extraction and matching still happen in HybridSfM, and
only keypoint coordinates plus match index pairs cross the backend boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from hybridsfm.data import FeatureSet, MatchSet


@dataclass(frozen=True, slots=True)
class ColmapDatabaseResult:
    """IDs and counts produced while materializing a COLMAP database."""

    path: Path
    image_id_map: dict[int, int]
    camera_id_map: dict[int, int]
    image_name_map: dict[int, str]
    num_keypoints: int
    num_matches: int


def write_colmap_database(
    database_path: Path | str,
    image_paths: Mapping[int, Path | str],
    features: Mapping[int, FeatureSet],
    pair_matches: Sequence[MatchSet],
    intrinsics: Mapping[int, torch.Tensor | np.ndarray],
    *,
    overwrite: bool = False,
) -> ColmapDatabaseResult:
    """Create a database containing known pinhole cameras and external matches.

    The keypoint row number is preserved exactly, so a ``MatchSet`` row
    ``[i, j]`` remains a link between keypoint ``i`` and keypoint ``j`` in the
    database.  Descriptors are intentionally not written: after matching they
    are not needed by COLMAP's geometric verification or mapper.
    """

    pycolmap = _import_pycolmap()
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"COLMAP database already exists: {path}")
        if not path.is_file():
            raise ValueError(f"COLMAP database path is not a file: {path}")
        path.unlink()

    image_ids = sorted(features)
    _validate_inputs(image_ids, image_paths, features, pair_matches, intrinsics)
    image_names = _unique_image_names(image_ids, image_paths)

    database = pycolmap.Database.open(path)
    image_id_map: dict[int, int] = {}
    camera_id_map: dict[int, int] = {}
    try:
        for image_id in image_ids:
            feature = features[image_id]
            K = np.asarray(intrinsics[image_id], dtype=np.float64)
            camera = pycolmap.Camera(
                model="PINHOLE",
                width=feature.image_size.width,
                height=feature.image_size.height,
                params=np.asarray(
                    [K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=np.float64
                ),
                has_prior_focal_length=True,
            )
            camera_id = int(database.write_camera(camera))
            colmap_image = pycolmap.Image(
                name=image_names[image_id], camera_id=camera_id
            )
            database_image_id = int(database.write_image(colmap_image))
            keypoints = (
                feature.keypoints.detach().cpu().numpy().astype(np.float32, copy=False)
            )
            database.write_keypoints(database_image_id, keypoints)
            camera_id_map[image_id] = camera_id
            image_id_map[image_id] = database_image_id

        for matches in pair_matches:
            image0 = matches.pair.image_id0
            image1 = matches.pair.image_id1
            database_id0 = image_id_map[image0]
            database_id1 = image_id_map[image1]
            indices = (
                matches.indices.detach().cpu().numpy().astype(np.uint32, copy=False)
            )
            if database_id0 > database_id1:
                database_id0, database_id1 = database_id1, database_id0
                indices = indices[:, ::-1].copy()
            database.write_matches(database_id0, database_id1, indices)
    finally:
        database.close()

    return ColmapDatabaseResult(
        path=path,
        image_id_map=image_id_map,
        camera_id_map=camera_id_map,
        image_name_map=image_names,
        num_keypoints=sum(len(features[image_id]) for image_id in image_ids),
        num_matches=sum(len(matches) for matches in pair_matches),
    )


def write_pair_list(
    path: Path | str,
    pair_matches: Sequence[MatchSet],
    image_name_map: Mapping[int, str],
) -> Path:
    """Write the image-name pairs consumed by ``pycolmap.verify_matches``."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for matches in pair_matches:
        lines.append(
            f"{image_name_map[matches.pair.image_id0]} "
            f"{image_name_map[matches.pair.image_id1]}"
        )
    output.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return output


def database_statistics(database_path: Path | str) -> dict[str, int]:
    """Read compact raw/verified-match counts for reports and tests."""

    pycolmap = _import_pycolmap()
    database = pycolmap.Database.open(database_path)
    try:
        return {
            "num_cameras": int(database.num_cameras()),
            "num_images": int(database.num_images()),
            "num_keypoints": int(database.num_keypoints()),
            "num_raw_matches": int(database.num_matches()),
            "num_matched_pairs": int(database.num_matched_image_pairs()),
            "num_verified_pairs": int(database.num_verified_image_pairs()),
            "num_inlier_matches": int(database.num_inlier_matches()),
        }
    finally:
        database.close()


def _validate_inputs(
    image_ids: list[int],
    image_paths: Mapping[int, Path | str],
    features: Mapping[int, FeatureSet],
    pair_matches: Sequence[MatchSet],
    intrinsics: Mapping[int, torch.Tensor | np.ndarray],
) -> None:
    if len(image_ids) < 2:
        raise ValueError("COLMAP reconstruction needs at least two images")
    required = set(image_ids)
    for name, values in (("image_paths", image_paths), ("intrinsics", intrinsics)):
        if set(values) != required:
            raise ValueError(f"{name} IDs must exactly match feature IDs")
    for image_id in image_ids:
        if features[image_id].image_id != image_id:
            raise ValueError(f"feature mapping key {image_id} disagrees with FeatureSet")
        image_path = Path(image_paths[image_id])
        if not image_path.is_file():
            raise FileNotFoundError(f"input image does not exist: {image_path}")
        K = np.asarray(intrinsics[image_id], dtype=np.float64)
        if K.shape != (3, 3) or not np.isfinite(K).all():
            raise ValueError(f"intrinsics[{image_id}] must be a finite 3x3 matrix")
        if K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError(f"intrinsics[{image_id}] has an invalid focal length")
    seen_pairs: set[frozenset[int]] = set()
    for matches in pair_matches:
        if matches.pair.image_id0 not in required or matches.pair.image_id1 not in required:
            raise ValueError("a MatchSet refers to an unknown image")
        pair_key = frozenset((matches.pair.image_id0, matches.pair.image_id1))
        if pair_key in seen_pairs:
            raise ValueError("COLMAP database cannot contain a duplicate image pair")
        seen_pairs.add(pair_key)
        matches.validate_against(
            features[matches.pair.image_id0], features[matches.pair.image_id1]
        )


def _unique_image_names(
    image_ids: Sequence[int], image_paths: Mapping[int, Path | str]
) -> dict[int, str]:
    names = {image_id: Path(image_paths[image_id]).name for image_id in image_ids}
    if len(set(names.values())) != len(names):
        raise ValueError("COLMAP requires unique input image filenames")
    return names


def _import_pycolmap():
    try:
        import pycolmap
    except ImportError as exc:  # pragma: no cover - depends on the user environment
        raise RuntimeError(
            "PyCOLMAP is required for the COLMAP backend; install pycolmap first"
        ) from exc
    return pycolmap
