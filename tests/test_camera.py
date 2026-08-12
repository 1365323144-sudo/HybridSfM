import unittest

import torch

from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.geometry.reprojection import reprojection_errors, reprojection_residuals


class PinholeCameraTest(unittest.TestCase):
    def setUp(self) -> None:
        self.camera = PinholeCamera.from_parameters(
            fx=800.0,
            fy=800.0,
            cx=320.0,
            cy=240.0,
            image_size=(640, 480),
        )

    def test_projects_world_points_to_expected_pixels(self) -> None:
        points = torch.tensor(
            [[0.0, 0.0, 5.0], [1.0, 0.5, 4.0]], dtype=torch.float64
        )

        result = self.camera.project(points)

        expected = torch.tensor(
            [[320.0, 240.0], [520.0, 340.0]], dtype=torch.float64
        )
        self.assertTrue(torch.allclose(result.pixels, expected, atol=1e-12))
        self.assertTrue(bool(result.valid_mask.all()))
        self.assertEqual(result.depths.tolist(), [5.0, 4.0])

    def test_pixel_normalized_round_trip(self) -> None:
        pixels = torch.tensor(
            [[0.0, 0.0], [320.0, 240.0], [639.0, 479.0]], dtype=torch.float64
        )

        normalized = self.camera.pixel_to_normalized(pixels)
        recovered = self.camera.normalized_to_pixel(normalized)

        self.assertTrue(torch.allclose(recovered, pixels, atol=1e-12))

    def test_camera_center_matches_world_to_camera_translation(self) -> None:
        camera = PinholeCamera(
            K=self.camera.K,
            R=torch.eye(3, dtype=torch.float64),
            t=torch.tensor([-1.0, 0.0, 0.0], dtype=torch.float64),
        )

        self.assertTrue(
            torch.allclose(
                camera.camera_center_world,
                torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
            )
        )

    def test_points_behind_camera_are_invalid(self) -> None:
        result = self.camera.project(
            torch.tensor([[0.0, 0.0, -2.0]], dtype=torch.float64)
        )

        self.assertFalse(bool(result.valid_mask[0]))

    def test_reprojection_residual_direction_and_error(self) -> None:
        point = torch.tensor([[0.0, 0.0, 5.0]], dtype=torch.float64)
        observed = torch.tensor([[323.0, 244.0]], dtype=torch.float64)

        residuals, valid = reprojection_residuals(self.camera, point, observed)
        errors, _ = reprojection_errors(self.camera, point, observed)

        self.assertTrue(bool(valid[0]))
        self.assertEqual(residuals.tolist(), [[3.0, 4.0]])
        self.assertAlmostEqual(float(errors[0]), 5.0)

    def test_rejects_non_rotation_matrix(self) -> None:
        with self.assertRaisesRegex(ValueError, "orthonormal"):
            PinholeCamera(
                K=self.camera.K,
                R=2.0 * torch.eye(3, dtype=torch.float64),
                t=torch.zeros(3, dtype=torch.float64),
            )


if __name__ == "__main__":
    unittest.main()
