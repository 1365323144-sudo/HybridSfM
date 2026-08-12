import math
import unittest

import torch

from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.geometry.pose import decompose_essential, recover_relative_pose


def skew(vector: torch.Tensor) -> torch.Tensor:
    x, y, z = vector
    zero = torch.zeros_like(x)
    return torch.stack(
        (
            torch.stack((zero, -z, y)),
            torch.stack((z, zero, -x)),
            torch.stack((-y, x, zero)),
        )
    )


class EssentialPoseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.K = torch.tensor(
            [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=torch.float64,
        )
        angle = math.radians(7.0)
        self.R = torch.tensor(
            [
                [math.cos(angle), 0.0, math.sin(angle)],
                [0.0, 1.0, 0.0],
                [-math.sin(angle), 0.0, math.cos(angle)],
            ],
            dtype=torch.float64,
        )
        self.t = torch.tensor([-1.0, 0.05, 0.02], dtype=torch.float64)
        self.t /= torch.linalg.vector_norm(self.t)
        self.essential = skew(self.t) @ self.R

    def test_decomposition_returns_four_proper_candidates(self) -> None:
        candidates = decompose_essential(self.essential)

        self.assertEqual(len(candidates), 4)
        for candidate in candidates:
            self.assertTrue(
                torch.allclose(
                    candidate.R.T @ candidate.R,
                    torch.eye(3, dtype=torch.float64),
                    atol=1e-10,
                )
            )
            self.assertAlmostEqual(float(torch.linalg.det(candidate.R)), 1.0, places=10)
            self.assertAlmostEqual(
                float(torch.linalg.vector_norm(candidate.t)), 1.0, places=10
            )

    def test_cheirality_selects_correct_relative_pose(self) -> None:
        camera0 = PinholeCamera(K=self.K, R=torch.eye(3), t=torch.zeros(3))
        camera1 = PinholeCamera(K=self.K, R=self.R, t=self.t)
        generator = torch.Generator().manual_seed(13)
        points = torch.rand((50, 3), generator=generator, dtype=torch.float64)
        points[:, 0] = 3.0 * points[:, 0] - 1.5
        points[:, 1] = 2.0 * points[:, 1] - 1.0
        points[:, 2] = 4.0 * points[:, 2] + 5.0
        pixels0 = camera0.project(points).pixels
        pixels1 = camera1.project(points).pixels

        result = recover_relative_pose(
            self.essential, self.K, self.K, pixels0, pixels1
        )

        self.assertTrue(torch.allclose(result.R, self.R, atol=1e-10, rtol=1e-10))
        self.assertGreater(float(result.t @ self.t), 1.0 - 1e-10)
        self.assertEqual(result.num_positive_depth, len(points))
        self.assertEqual(int(result.positive_depth_counts.max()), len(points))
        expected_center = -(self.R.T @ self.t)
        self.assertTrue(
            torch.allclose(result.camera1_center_in_camera0, expected_center, atol=1e-10)
        )


if __name__ == "__main__":
    unittest.main()
