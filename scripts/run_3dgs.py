"""Run the official Vanilla 3DGS train, render, and metric stages."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimize and evaluate a prepared HybridSfM 3DGS scene."
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--gs-repo",
        type=Path,
        default=Path("external/gaussian-splatting"),
        help="Checkout of graphdeco-inria/gaussian-splatting",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter with the 3DGS CUDA extensions installed",
    )
    parser.add_argument("--iterations", type=int, default=30_000)
    parser.add_argument(
        "--resolution",
        type=int,
        default=-1,
        help="Official 3DGS image resolution setting (-1 keeps its 1.6K cap)",
    )
    parser.add_argument("--data-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def build_commands(
    *,
    python: str,
    gs_repo: Path,
    source_dir: Path,
    output_dir: Path,
    iterations: int,
    resolution: int,
    data_device: str,
) -> list[list[str]]:
    """Return official 3DGS commands with a held-out-view evaluation."""

    final_iteration = str(iterations)
    train = [
        python,
        "train.py",
        "-s",
        str(source_dir),
        "-m",
        str(output_dir),
        "--eval",
        "--iterations",
        final_iteration,
        "--test_iterations",
        final_iteration,
        "--save_iterations",
        final_iteration,
        "--resolution",
        str(resolution),
        "--data_device",
        data_device,
        "--disable_viewer",
    ]
    render = [python, "render.py", "-m", str(output_dir), "--iteration", final_iteration]
    metrics = [python, "metrics.py", "-m", str(output_dir)]
    return [train, render, metrics]


def run_pipeline(
    *,
    python: str,
    gs_repo: Path,
    source_dir: Path,
    output_dir: Path,
    iterations: int,
    resolution: int,
    data_device: str,
    overwrite: bool = False,
) -> Path:
    """Execute training, novel-view rendering, and PSNR/SSIM/LPIPS evaluation."""

    gs_repo = gs_repo.resolve()
    source_dir = source_dir.resolve()
    output_dir = output_dir.resolve()
    _validate_inputs(gs_repo, source_dir, output_dir, iterations, overwrite)

    commands = build_commands(
        python=python,
        gs_repo=gs_repo,
        source_dir=source_dir,
        output_dir=output_dir,
        iterations=iterations,
        resolution=resolution,
        data_device=data_device,
    )
    output_dir.mkdir(parents=True)
    started = time.time()
    metadata = {
        "format": "hybridsfm-vanilla-3dgs-run",
        "source_dir": str(source_dir),
        "gs_repo": str(gs_repo),
        "iterations": iterations,
        "resolution": resolution,
        "data_device": data_device,
        "commands": commands,
    }
    (output_dir / "hybridsfm_3dgs_run.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    for command in commands:
        subprocess.run(command, cwd=gs_repo, check=True)
    metadata["elapsed_seconds"] = time.time() - started
    results_path = output_dir / "results.json"
    if results_path.is_file():
        metadata["metrics"] = json.loads(results_path.read_text(encoding="utf-8"))
    (output_dir / "hybridsfm_3dgs_run.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return output_dir


def _validate_inputs(
    gs_repo: Path,
    source_dir: Path,
    output_dir: Path,
    iterations: int,
    overwrite: bool,
) -> None:
    if iterations < 1:
        raise ValueError("iterations must be positive")
    for script in ("train.py", "render.py", "metrics.py"):
        if not (gs_repo / script).is_file():
            raise FileNotFoundError(f"official 3DGS script is missing: {gs_repo / script}")
    required = ("images", "sparse/0/cameras.bin", "sparse/0/images.bin", "sparse/0/points3D.bin")
    missing = [path for path in required if not (source_dir / path).exists()]
    if missing:
        raise FileNotFoundError(f"prepared 3DGS scene is missing: {missing[0]}")
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"output directory is not empty: {output_dir}; pass --overwrite")
    if overwrite and output_dir.exists():
        for child in output_dir.iterdir():
            if child.is_dir():
                import shutil

                shutil.rmtree(child)
            else:
                child.unlink()


def main() -> None:
    args = parse_args()
    output = run_pipeline(
        python=args.python,
        gs_repo=args.gs_repo,
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        iterations=args.iterations,
        resolution=args.resolution,
        data_device=args.data_device,
        overwrite=args.overwrite,
    )
    print(f"Vanilla 3DGS run completed: {output}")


if __name__ == "__main__":
    main()
