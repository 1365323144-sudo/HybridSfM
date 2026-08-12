"""Dataset manifests used by the reproducible experiment entry points."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Ordered image paths and their ground-truth calibration paths."""

    name: str
    images: tuple[Path, ...]
    cameras: tuple[Path, ...]

    def __post_init__(self) -> None:
        if len(self.images) < 2:
            raise ValueError("a dataset must contain at least two images")
        if len(self.images) != len(self.cameras):
            raise ValueError("images and cameras must contain the same number of paths")
        missing = [path for path in (*self.images, *self.cameras) if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"dataset manifest references missing file: {missing[0]}")


def load_dataset_manifest(path: Path | str) -> DatasetSpec:
    """Load a YAML/JSON manifest with explicit image and camera lists.

    Paths are resolved relative to the manifest directory.  A manifest may use
    either ``images``/``cameras`` lists or ``image_glob`` plus ``camera_suffix``
    for datasets whose calibrations follow the image naming convention.
    """

    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"dataset manifest does not exist: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as stream:
        values: Any = yaml.safe_load(stream) or {}
    if not isinstance(values, dict):
        raise ValueError("dataset manifest must contain a YAML mapping")

    root = manifest_path.parent / str(values.get("root", "."))
    image_values = values.get("images")
    if image_values is None:
        pattern = values.get("image_glob")
        if not pattern:
            raise ValueError("manifest requires 'images' or 'image_glob'")
        image_paths = sorted(root.glob(str(pattern)))
    else:
        if not isinstance(image_values, list) or not all(
            isinstance(item, (str, Path)) for item in image_values
        ):
            raise ValueError("manifest 'images' must be a list of paths")
        image_paths = [root / str(item) for item in image_values]

    camera_values = values.get("cameras")
    if camera_values is None:
        suffix = values.get("camera_suffix", ".camera")
        camera_paths = [Path(f"{image}{suffix}") for image in image_paths]
    else:
        if not isinstance(camera_values, list) or not all(
            isinstance(item, (str, Path)) for item in camera_values
        ):
            raise ValueError("manifest 'cameras' must be a list of paths")
        camera_paths = [root / str(item) for item in camera_values]

    return DatasetSpec(
        name=str(values.get("name", manifest_path.stem)),
        images=tuple(image_paths),
        cameras=tuple(camera_paths),
    )
