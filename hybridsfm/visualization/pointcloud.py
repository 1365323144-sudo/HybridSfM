"""Sparse point-cloud export utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def save_pointcloud_ply(
    path: Path | str,
    points3d: torch.Tensor | np.ndarray,
    colors: torch.Tensor | np.ndarray | None = None,
) -> Path:
    """Save finite ``XYZ`` points and optional ``RGB`` colors as ASCII PLY."""

    output = Path(path)
    points = _as_numpy(points3d, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points3d must have shape [N, 3]")
    if not bool(np.isfinite(points).all()):
        raise ValueError("points3d must contain only finite values")

    rgb = None
    if colors is not None:
        rgb = _as_numpy(colors, dtype=np.float64)
        if rgb.shape != points.shape:
            raise ValueError("colors must have shape [N, 3]")
        if not bool(np.isfinite(rgb).all()):
            raise ValueError("colors must contain only finite values")
        rgb = np.rint(np.clip(rgb, 0.0, 255.0)).astype(np.uint8)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="ascii", newline="\n") as stream:
        stream.write("ply\n")
        stream.write("format ascii 1.0\n")
        stream.write(f"element vertex {len(points)}\n")
        stream.write("property double x\n")
        stream.write("property double y\n")
        stream.write("property double z\n")
        if rgb is not None:
            stream.write("property uchar red\n")
            stream.write("property uchar green\n")
            stream.write("property uchar blue\n")
        stream.write("end_header\n")
        for index, point in enumerate(points):
            xyz = f"{point[0]:.12g} {point[1]:.12g} {point[2]:.12g}"
            if rgb is None:
                stream.write(f"{xyz}\n")
            else:
                color = rgb[index]
                stream.write(
                    f"{xyz} {int(color[0])} {int(color[1])} {int(color[2])}\n"
                )
    return output


def save_pointcloud_plot(
    path: Path | str,
    points3d: torch.Tensor | np.ndarray,
    colors: torch.Tensor | np.ndarray | None = None,
    *,
    camera_centers: torch.Tensor | np.ndarray | None = None,
    title: str = "Sparse two-view reconstruction",
) -> Path:
    """Render perspective, top, and side views of a sparse reconstruction."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(path)
    points = _as_numpy(points3d, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("points3d must have non-empty shape [N, 3]")
    if not bool(np.isfinite(points).all()):
        raise ValueError("points3d must contain only finite values")

    rgb = np.full((len(points), 3), 0.15, dtype=np.float64)
    if colors is not None:
        rgb = _as_numpy(colors, dtype=np.float64)
        if rgb.shape != points.shape:
            raise ValueError("colors must have shape [N, 3]")
        rgb = np.clip(rgb / 255.0, 0.0, 1.0)

    centers = None
    if camera_centers is not None:
        centers = _as_numpy(camera_centers, dtype=np.float64)
        if centers.ndim != 2 or centers.shape[1] != 3:
            raise ValueError("camera_centers must have shape [C, 3]")
        if not bool(np.isfinite(centers).all()):
            raise ValueError("camera_centers must contain only finite values")

    figure = plt.figure(figsize=(18, 5.8), constrained_layout=True)
    figure.suptitle(f"{title} | {len(points)} points | arbitrary scale", fontsize=14)
    perspective = figure.add_subplot(1, 3, 1, projection="3d")
    top = figure.add_subplot(1, 3, 2)
    side = figure.add_subplot(1, 3, 3)

    perspective.scatter(
        points[:, 0], points[:, 2], -points[:, 1], c=rgb, s=13, depthshade=False
    )
    perspective.set_xlabel("X (right)")
    perspective.set_ylabel("Z (forward/depth)")
    perspective.set_zlabel("-Y (up)")
    perspective.set_title("Perspective")
    perspective.view_init(elev=21, azim=-62)
    ranges = np.ptp(np.column_stack((points[:, 0], points[:, 2], -points[:, 1])), axis=0)
    perspective.set_box_aspect(np.maximum(ranges, 1e-6))

    top.scatter(points[:, 0], points[:, 2], c=rgb, s=13)
    top.set_xlabel("X (right)")
    top.set_ylabel("Z (forward/depth)")
    top.set_title("Top view: X-Z")
    top.set_aspect("equal", adjustable="box")

    side.scatter(points[:, 2], -points[:, 1], c=rgb, s=13)
    side.set_xlabel("Z (forward/depth)")
    side.set_ylabel("-Y (up)")
    side.set_title("Side view: Z-Y")
    side.set_aspect("equal", adjustable="box")

    if centers is not None:
        camera_colors = plt.get_cmap("tab10")(np.arange(len(centers)) % 10)
        for index, (center, color) in enumerate(zip(centers, camera_colors)):
            label = f"Camera {index}"
            perspective.scatter(
                center[0], center[2], -center[1], c=[color], s=90, marker="^", label=label
            )
            top.scatter(center[0], center[2], c=[color], s=90, marker="^")
            top.annotate(label, (center[0], center[2]), xytext=(5, 5), textcoords="offset points")
            side.scatter(center[2], -center[1], c=[color], s=90, marker="^")
            side.annotate(
                label, (center[2], -center[1]), xytext=(5, 5), textcoords="offset points"
            )
        perspective.legend(loc="upper left")

    for axes in (perspective, top, side):
        axes.grid(True, alpha=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def _as_numpy(value: torch.Tensor | np.ndarray, *, dtype: np.dtype) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)
