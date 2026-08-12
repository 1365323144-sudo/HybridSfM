import math
import unittest

import torch

from hybridsfm.data import FeatureSet
from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.mini_sfm.bundle_adjustment import bundle_adjust
from hybridsfm.mini_sfm.tracks import Observation, TrackManager


def rotation_y(degrees: float) -> torch.Tensor:
    angle = math.radians(degrees)
    return torch.tensor(
        [
            [math.cos(angle), 0.0, math.sin(angle)],
            [0.0, 1.0, 0.0],
            [-math.sin(angle), 0.0, math.cos(angle)],
        ],
        dtype=torch.float64,
    )


class BundleAdjustmentTest(unittest.TestCase):
    def test_reduces_joint_reprojection_error(self) -> None:
        K = torch.tensor(
            [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=torch.float64,
        )
        true_cameras = {
            0: PinholeCamera(K=K, R=torch.eye(3), t=torch.zeros(3)),
            1: PinholeCamera(K=K, R=rotation_y(3.0), t=torch.tensor([-1.0, 0.0, 0.0])),
            2: PinholeCamera(K=K, R=rotation_y(6.0), t=torch.tensor([-2.0, 0.1, 0.02])),
        }
        generator = torch.Generator().manual_seed(89)
        points = torch.rand((25, 3), generator=generator, dtype=torch.float64)
        points[:, 0] = 3.0 * points[:, 0] - 1.5
        points[:, 1] = 2.0 * points[:, 1] - 1.0
        points[:, 2] = 4.0 * points[:, 2] + 5.0
        features = {}
        for image_id, camera in true_cameras.items():
            pixels = camera.project(points).pixels.to(torch.float32)
            features[image_id] = FeatureSet(
                image_id=image_id,
                image_size=(640, 480),
                feature_type="synthetic",
                keypoints=pixels,
                descriptors=torch.arange(len(points), dtype=torch.float32)[:, None],
                scores=torch.ones(len(points)),
            )

        initial_cameras = {
            0: true_cameras[0],
            1: PinholeCamera(K=K, R=rotation_y(3.5), t=true_cameras[1].t),
            2: PinholeCamera(
                K=K,
                R=rotation_y(5.2),
                t=torch.tensor([-1.92, 0.16, -0.03], dtype=torch.float64),
            ),
        }
        noisy_points = points + 0.03 * torch.randn(
            points.shape, generator=generator, dtype=torch.float64
        )
        tracks = TrackManager()
        for point_index, point in enumerate(noisy_points):
            tracks.create_track(
                point,
                observations=(
                    Observation(0, point_index),
                    Observation(1, point_index),
                    Observation(2, point_index),
                ),
            )

        result = bundle_adjust(
            initial_cameras,
            features,
            tracks,
            max_evaluations=200,
        )

        self.assertLess(result.final_rmse_px, result.initial_rmse_px)
        self.assertLess(result.final_median_error_px, 0.05)
        self.assertTrue(torch.equal(result.cameras[0].R, initial_cameras[0].R))
        self.assertTrue(torch.equal(result.cameras[0].t, initial_cameras[0].t))
        self.assertTrue(torch.equal(result.cameras[1].t, initial_cameras[1].t))


if __name__ == "__main__":
    unittest.main()
