"""Prepare a HybridSfM COLMAP model for the official 3DGS trainer."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


MODEL_FILES = ("cameras.bin", "images.bin", "points3D.bin")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage a HybridSfM COLMAP model as a 3DGS dataset."
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="HybridSfM COLMAP binary model directory (contains cameras.bin, images.bin, points3D.bin)",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        required=True,
        help="Directory containing the image names recorded in the COLMAP model",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-text",
        type=Path,
        default=None,
        help="Optional model_text directory; defaults to <model>/../model_text",
    )
    parser.add_argument(
        "--images",
        nargs="+",
        type=Path,
        default=None,
        help="Explicit image paths, used when images.txt is unavailable",
    )
    parser.add_argument(
        "--link-images",
        action="store_true",
        help="Symlink images instead of copying them",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_3dgs_dataset(
        model_dir=args.model,
        image_root=args.image_root,
        output_dir=args.output_dir,
        model_text=args.model_text,
        explicit_images=args.images,
        link_images=args.link_images,
        overwrite=args.overwrite,
    )


def prepare_3dgs_dataset(
    *,
    model_dir: Path,
    image_root: Path,
    output_dir: Path,
    model_text: Path | None = None,
    explicit_images: list[Path] | None = None,
    link_images: bool = False,
    overwrite: bool = False,
) -> Path:
    """Create ``images`` and ``sparse/0`` in the layout consumed by 3DGS."""

    model_dir = model_dir.resolve()
    image_root = image_root.resolve()
    output_dir = output_dir.resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"COLMAP model directory does not exist: {model_dir}")
    missing = [name for name in MODEL_FILES if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"COLMAP model is missing {missing[0]}: expected binary sparse model files"
        )
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"3DGS dataset already exists: {output_dir}; pass --overwrite"
            )
        if not output_dir.is_dir():
            raise ValueError(f"output path is not a directory: {output_dir}")
        shutil.rmtree(output_dir)

    text_dir = (model_dir.parent / "model_text") if model_text is None else model_text
    image_names = _image_names(text_dir / "images.txt") if explicit_images is None else [
        path.name for path in explicit_images
    ]
    if len(image_names) < 2:
        raise ValueError("a 3DGS dataset needs at least two registered images")

    sparse_dir = output_dir / "sparse" / "0"
    images_dir = output_dir / "images"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        shutil.copy2(model_dir / name, sparse_dir / name)

    staged_images = []
    for name in image_names:
        relative_name = Path(name)
        if relative_name.is_absolute() or ".." in relative_name.parts:
            raise ValueError(f"image name must be relative to image-root: {name}")
        source = image_root / relative_name
        destination = images_dir / relative_name
        if not source.is_file():
            raise FileNotFoundError(f"COLMAP image is missing: {source}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if link_images:
            destination.symlink_to(source)
        else:
            shutil.copy2(source, destination)
        staged_images.append(str(relative_name))

    manifest = {
        "format": "3dgs-colmap",
        "source_model": str(model_dir),
        "source_image_root": str(image_root),
        "images": staged_images,
        "linked_images": link_images,
    }
    manifest_path = output_dir / "hybridsfm_3dgs_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"prepared 3DGS dataset: {output_dir}")
    print(f"registered images: {len(staged_images)}")
    print(f"sparse model: {sparse_dir}")
    return output_dir


def _image_names(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(
            f"COLMAP text model is required to discover image names: {path}; "
            "pass --images explicitly when it is unavailable"
        )
    names = []
    lines = path.read_text(encoding="utf-8").splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line or line.startswith("#"):
            index += 1
            continue
        fields = line.split()
        if len(fields) < 10:
            raise ValueError(f"invalid COLMAP image row in {path}: {line[:80]}")
        names.append(" ".join(fields[9:]))
        index += 2
    return names


if __name__ == "__main__":
    main()
