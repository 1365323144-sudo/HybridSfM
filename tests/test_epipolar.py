import math
import unittest

import torch

from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.geometry.epipolar import (
    enforce_essential_constraints,
    essential_sampson_distances,
    estimate_essential_eight_point,
    normalize_camera_points,
    ransac_essential,
)


def skew(vector: torch.Tensor) -> torch.Tensor:
    x, y, z = vector
    return torch.stack(
        (
            torch.stack((torch.zeros_like(x), -z, y)),
            torch.stack((z, torch.zeros_like(x), -x)),
            torch.stack((-y, x, torch.zeros_like(x))),
        )
    )


def make_scene(count: int = 80) -> tuple[PinholeCamera, PinholeCamera, torch.Tensor]:
    K = torch.tensor(
        [[900.0, 0.0, 320.0], [0.0, 880.0, 240.0], [0.0, 0.0, 1.0]],
        dtype=torch.float64,
    )
    angle = math.radians(5.0)
    R = torch.tensor(
        [
            [math.cos(angle), 0.0, math.sin(angle)],
            [0.0, 1.0, 0.0],
            [-math.sin(angle), 0.0, math.cos(angle)],
        ],
        dtype=torch.float64,
    )
    t = torch.tensor([-1.0, 0.04, 0.02], dtype=torch.float64)
    camera0 = PinholeCamera(K=K, R=torch.eye(3), t=torch.zeros(3))
    camera1 = PinholeCamera(K=K, R=R, t=t)
    generator = torch.Generator().manual_seed(31)
    points = torch.rand((count, 3), generator=generator, dtype=torch.float64)
    points[:, 0] = 4.0 * points[:, 0] - 2.0
    points[:, 1] = 3.0 * points[:, 1] - 1.5
    points[:, 2] = 4.0 * points[:, 2] + 5.0
    return camera0, camera1, points


class EightPointEssentialTest(unittest.TestCase):
    def test_recovers_exact_essential_matrix(self) -> None:
        camera0, camera1, points = make_scene(30)
        pixels0 = camera0.project(points).pixels
        pixels1 = camera1.project(points).pixels
        normalized0 = normalize_camera_points(pixels0, camera0.K)
        normalized1 = normalize_camera_points(pixels1, camera1.K)

        estimated = estimate_essential_eight_point(normalized0, normalized1)
        expected = enforce_essential_constraints(skew(camera1.t) @ camera1.R)

        difference = min(
            torch.linalg.matrix_norm(estimated - expected),
            torch.linalg.matrix_norm(estimated + expected),
        )
        self.assertLess(float(difference), 1e-8)
        errors = essential_sampson_distances(
            pixels0, pixels1, estimated, camera0.K, camera1.K
        )
        self.assertLess(float(errors.max()), 1e-8)


class EssentialRansacTest(unittest.TestCase):
    def test_separates_noisy_inliers_from_outliers(self) -> None:
        camera0, camera1, points = make_scene(80)
        generator = torch.Generator().manual_seed(41)
        inliers0 = camera0.project(points).pixels
        inliers1 = camera1.project(points).pixels
        inliers0 += 0.15 * torch.randn(
            inliers0.shape, generator=generator, dtype=torch.float64
        )
        inliers1 += 0.15 * torch.randn(
            inliers1.shape, generator=generator, dtype=torch.float64
        )
        outliers0 = torch.rand((20, 2), generator=generator, dtype=torch.float64)
        outliers1 = torch.rand((20, 2), generator=generator, dtype=torch.float64)
        outliers0 *= torch.tensor([640.0, 480.0], dtype=torch.float64)
        outliers1 *= torch.tensor([640.0, 480.0], dtype=torch.float64)
        points0 = torch.cat((inliers0, outliers0), dim=0)
        points1 = torch.cat((inliers1, outliers1), dim=0)
        scores = torch.cat((torch.ones(80), 0.1 * torch.ones(20)))

        result = ransac_essential(
            points0,
            points1,
            camera0.K,
            camera1.K,
            threshold_px=1.0,
            max_iterations=3000,
            sampling_scores=scores,
            seed=7,
        )

        self.assertGreaterEqual(int(result.inlier_mask[:80].sum()), 76)
        self.assertLessEqual(int(result.inlier_mask[80:].sum()), 2)


if __name__ == "__main__":
    unittest.main()
