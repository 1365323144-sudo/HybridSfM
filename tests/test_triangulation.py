import unittest

import torch

from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.geometry.triangulation import triangulate_points_dlt


def make_camera_pair(baseline: float = 1.0) -> tuple[PinholeCamera, PinholeCamera]:
    camera0 = PinholeCamera.from_parameters(
        fx=800.0, fy=800.0, cx=320.0, cy=240.0
    )
    camera1 = PinholeCamera.from_parameters(
        fx=800.0,
        fy=800.0,
        cx=320.0,
        cy=240.0,
        t=torch.tensor([-baseline, 0.0, 0.0], dtype=torch.float64),
    )
    return camera0, camera1


class LinearTriangulationTest(unittest.TestCase):
    def test_recovers_exact_points_from_two_views(self) -> None:
        camera0, camera1 = make_camera_pair()
        points = torch.tensor(
            [
                [0.0, 0.0, 4.0],
                [0.5, -0.2, 5.0],
                [-0.8, 0.4, 7.0],
                [1.2, 0.7, 9.0],
                [-1.0, -0.5, 6.0],
            ],
            dtype=torch.float64,
        )
        pixels0 = camera0.project(points).pixels
        pixels1 = camera1.project(points).pixels

        result = triangulate_points_dlt(camera0, camera1, pixels0, pixels1)

        self.assertEqual(result.num_valid, len(points))
        self.assertTrue(torch.allclose(result.points3d, points, atol=1e-10, rtol=1e-10))
        self.assertLess(float(result.max_reprojection_errors.max()), 1e-9)

    def test_rejects_point_behind_both_cameras(self) -> None:
        camera0, camera1 = make_camera_pair()
        point = torch.tensor([[0.2, 0.1, -4.0]], dtype=torch.float64)
        pixels0 = camera0.project(point).pixels
        pixels1 = camera1.project(point).pixels

        result = triangulate_points_dlt(
            camera0, camera1, pixels0, pixels1, min_parallax_deg=0.0
        )

        self.assertTrue(bool(result.finite_mask[0]))
        self.assertFalse(bool(result.cheirality_mask[0]))
        self.assertFalse(bool(result.valid_mask[0]))

    def test_rejects_tiny_parallax(self) -> None:
        camera0, camera1 = make_camera_pair(baseline=0.001)
        point = torch.tensor([[0.0, 0.0, 100.0]], dtype=torch.float64)
        pixels0 = camera0.project(point).pixels
        pixels1 = camera1.project(point).pixels

        result = triangulate_points_dlt(
            camera0, camera1, pixels0, pixels1, min_parallax_deg=0.1
        )

        self.assertFalse(bool(result.parallax_mask[0]))
        self.assertFalse(bool(result.valid_mask[0]))

    def test_reports_reprojection_failure_for_inconsistent_observation(self) -> None:
        camera0, camera1 = make_camera_pair()
        point = torch.tensor([[0.2, 0.1, 5.0]], dtype=torch.float64)
        pixels0 = camera0.project(point).pixels
        pixels1 = camera1.project(point).pixels + torch.tensor(
            [[0.0, 20.0]], dtype=torch.float64
        )

        result = triangulate_points_dlt(
            camera0,
            camera1,
            pixels0,
            pixels1,
            max_reprojection_error_px=2.0,
            min_parallax_deg=0.0,
        )

        self.assertFalse(bool(result.reprojection_mask[0]))
        self.assertFalse(bool(result.valid_mask[0]))

    def test_accepts_empty_correspondence_set(self) -> None:
        camera0, camera1 = make_camera_pair()
        empty = torch.empty((0, 2), dtype=torch.float64)

        result = triangulate_points_dlt(camera0, camera1, empty, empty)

        self.assertEqual(result.points3d.shape, (0, 3))
        self.assertEqual(result.num_valid, 0)

    def test_point_at_infinity_does_not_abort_batch(self) -> None:
        camera0, camera1 = make_camera_pair()
        # Equal normalized image rays from translated cameras meet only at infinity.
        pixels = torch.tensor([[400.0, 240.0]], dtype=torch.float64)

        result = triangulate_points_dlt(camera0, camera1, pixels, pixels)

        self.assertFalse(bool(result.finite_mask[0]))
        self.assertFalse(bool(result.valid_mask[0]))
        self.assertTrue(bool(torch.isinf(result.max_reprojection_errors[0])))


if __name__ == "__main__":
    unittest.main()
