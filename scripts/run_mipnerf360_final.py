"""Extract four Mip-NeRF 360 scenes and run the official Vanilla 3DGS pipeline."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path


SCENES = ("bonsai", "garden", "bicycle", "kitchen")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-dir", type=Path, default=Path("data/datasets/mipnerf360_archives"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/datasets/mipnerf360"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/mipnerf360_final"))
    parser.add_argument("--gs-repo", type=Path, default=Path("external/gaussian-splatting"))
    parser.add_argument("--iterations", type=int, default=30_000)
    parser.add_argument("--wait-pids", nargs="*", type=int, default=[])
    parser.add_argument("--python", default=sys.executable)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.archive_dir = args.archive_dir.resolve()
    args.dataset_dir = args.dataset_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.gs_repo = args.gs_repo.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _wait_for_downloads(args.wait_pids, args.archive_dir)
    records = []
    for scene in SCENES:
        archive = args.archive_dir / f"{scene}.zip"
        source = _extract_scene(archive, args.dataset_dir / scene)
        model = args.output_dir / scene
        model.mkdir(parents=True, exist_ok=True)
        log_path = model / "pipeline.log"
        started = time.time()
        commands = _commands(args.python, args.gs_repo, source, model, args.iterations)
        with log_path.open("w", encoding="utf-8") as log:
            for command in commands:
                log.write("$ " + " ".join(command) + "\n")
                log.flush()
                subprocess.run(command, cwd=args.gs_repo, check=True, stdout=log, stderr=subprocess.STDOUT)
        result_path = model / "results.json"
        metrics = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
        records.append({
            "scene": scene,
            "source": str(source),
            "model": str(model),
            "iterations": args.iterations,
            "elapsed_seconds": time.time() - started,
            "metrics": metrics,
            "log": str(log_path),
        })
        (model / "hybridsfm_mipnerf360_manifest.json").write_text(
            json.dumps(records[-1], indent=2) + "\n", encoding="utf-8"
        )
    (args.output_dir / "summary.json").write_text(
        json.dumps({"dataset": "Mip-NeRF 360", "scenes": records}, indent=2) + "\n",
        encoding="utf-8",
    )


def _wait_for_downloads(pids: list[int], archive_dir: Path) -> None:
    while any(_pid_alive(pid) for pid in pids):
        time.sleep(30)
    missing = [scene for scene in SCENES if not (archive_dir / f"{scene}.zip").is_file()]
    if missing:
        raise FileNotFoundError(f"Mip-NeRF 360 archives are missing: {missing}")
    for scene in SCENES:
        with zipfile.ZipFile(archive_dir / f"{scene}.zip") as archive:
            if archive.testzip() is not None:
                raise ValueError(f"corrupt Mip-NeRF 360 archive: {scene}.zip")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _extract_scene(archive_path: Path, destination: Path) -> Path:
    if destination.exists() and (destination / "images").is_dir() and (destination / "sparse/0").is_dir():
        return destination
    if destination.exists():
        shutil.rmtree(destination)
    staging = destination.parent / f".{destination.name}.extracting"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(staging)
    source = _find_scene_root(staging)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(destination))
    if not (destination / "images").is_dir() or not (destination / "sparse/0").is_dir():
        raise ValueError(f"archive does not contain a COLMAP 3DGS scene: {archive_path}")
    shutil.rmtree(staging, ignore_errors=True)
    return destination


def _find_scene_root(staging: Path) -> Path:
    candidates = [staging] + [path.parent for path in staging.rglob("images") if path.is_dir()]
    for candidate in candidates:
        if (candidate / "images").is_dir() and (candidate / "sparse/0").is_dir():
            return candidate
    raise ValueError(f"no images/sparse/0 COLMAP layout found under {staging}")


def _commands(python: str, repo: Path, source: Path, model: Path, iterations: int) -> list[list[str]]:
    final = str(iterations)
    return [
        [python, "train.py", "-s", str(source), "-m", str(model), "--eval", "--iterations", final,
         "--test_iterations", final, "--save_iterations", final, "--disable_viewer", "--data_device", "cuda"],
        [python, "render.py", "-m", str(model), "--iteration", final, "--skip_train"],
        [python, "metrics.py", "-m", str(model)],
    ]


if __name__ == "__main__":
    main()
