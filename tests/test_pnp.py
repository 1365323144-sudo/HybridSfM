import math
import unittest

import torch

from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.geometry.pnp import estimate_pose_dlt, ransac_pnp


def make_camera() -> PinholeCamera:
    K = torch.tensor(
        [[820.0, 0.0, 320.0], [0.0, 810.0, 240.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    angle = math.radians(8.0)
    R = torch.tensor(
        [
            [math.cos(angle), 0.0, math.sin(angle)],
            [0.0, 1.0, 0.0],
            [-math.sin(angle), 0.0, math.cos(angle)],
        ],
        dtype=torch.float64,
    )
    t = torch.tensor([-1.2, 0.15, 0.08], dtype=torch.float64)
    return PinholeCamera(K=K, R=R, t=t)


def make_points(count: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(71)
    points = torch.rand((count, 3), generator=generator, dtype=torch.float64)
    points[:, 0] = 4.0 * points[:, 0] - 2.0
    points[:, 1] = 3.0 * points[:, 1] - 1.5
    points[:, 2] = 5.0 * points[:, 2] + 5.0
    return points


class PnPDLTTest(unittest.TestCase):
    def test_recovers_exact_pose(self) -> None:
        camera = make_camera()
        points3d = make_points(30)
        points2d = camera.project(points3d).pixels

        R, t = estimate_pose_dlt(points3d, points2d, camera.K)

        self.assertTrue(torch.allclose(R, camera.R, atol=1e-9, rtol=1e-9))
        self.assertTrue(torch.allclose(t, camera.t, atol=1e-9, rtol=1e-9))

    def test_ransac_rejects_outlier_observations(self) -> None:
        camera = make_camera()
        points3d = make_points(100)
        generator = torch.Generator().manual_seed(73)
        points2d = camera.project(points3d).pixels
        points2d[:80] += 0.2 * torch.randn(
            (80, 2), generator=generator, dtype=torch.float64
        )
        points2d[80:] = torch.rand((20, 2), generator=generator, dtype=torch.float64)
        points2d[80:] *= torch.tensor([640.0, 480.0], dtype=torch.float64)
        scores = torch.cat((torch.ones(80), 0.1 * torch.ones(20)))

        result = ransac_pnp(
            points3d,
            points2d,
            camera.K,
            threshold_px=1.5,
            max_iterations=3000,
            sampling_scores=scores,
            seed=3,
        )

        self.assertGreaterEqual(int(result.inlier_mask[:80].sum()), 76)
        self.assertLessEqual(int(result.inlier_mask[80:].sum()), 1)
        rotation_cosine = ((torch.trace(result.R @ camera.R.T) - 1.0) / 2.0).clamp(-1, 1)
        rotation_error = torch.rad2deg(torch.acos(rotation_cosine))
        self.assertLess(float(rotation_error), 0.2)
        self.assertLess(float(torch.linalg.vector_norm(result.t - camera.t)), 0.05)


if __name__ == "__main__":
    unittest.main()
