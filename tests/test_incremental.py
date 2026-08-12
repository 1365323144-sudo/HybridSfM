import math
import unittest

import torch

from hybridsfm.data import FeatureSet, ImagePair, MatchSet
from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.mini_sfm.incremental import register_image
from hybridsfm.mini_sfm.tracks import TrackManager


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


class IncrementalRegistrationTest(unittest.TestCase):
    def test_registers_third_camera_and_creates_new_tracks(self) -> None:
        K = torch.tensor(
            [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=torch.float64,
        )
        cameras = {
            0: PinholeCamera(K=K, R=torch.eye(3), t=torch.zeros(3)),
            1: PinholeCamera(K=K, R=rotation_y(3.0), t=torch.tensor([-1.0, 0.0, 0.0])),
            2: PinholeCamera(K=K, R=rotation_y(6.0), t=torch.tensor([-2.0, 0.08, 0.02])),
        }
        generator = torch.Generator().manual_seed(97)
        points = torch.rand((80, 3), generator=generator, dtype=torch.float64)
        points[:, 0] = 3.0 * points[:, 0] - 1.5
        points[:, 1] = 2.0 * points[:, 1] - 1.0
        points[:, 2] = 4.0 * points[:, 2] + 5.0
        features = {}
        for image_id, camera in cameras.items():
            keypoints = camera.project(points).pixels.to(torch.float32)
            features[image_id] = FeatureSet(
                image_id=image_id,
                image_size=(640, 480),
                feature_type="synthetic",
                keypoints=keypoints,
                descriptors=torch.arange(80, dtype=torch.float32)[:, None],
                scores=torch.ones(80),
            )

        initial_indices = torch.stack((torch.arange(50), torch.arange(50)), dim=1)
        initial_matches = MatchSet(
            pair=ImagePair(0, 1),
            matcher_type="synthetic",
            indices=initial_indices,
            scores=torch.ones(50),
        )
        tracks = TrackManager.from_two_view(points[:50], initial_matches)
        all_indices = torch.stack((torch.arange(80), torch.arange(80)), dim=1)
        matches02 = MatchSet(
            pair=ImagePair(0, 2),
            matcher_type="synthetic",
            indices=all_indices,
            scores=torch.ones(80),
        )
        matches12 = MatchSet(
            pair=ImagePair(1, 2),
            matcher_type="synthetic",
            indices=all_indices,
            scores=torch.ones(80),
        )

        result = register_image(
            {0: cameras[0], 1: cameras[1]},
            {0: features[0], 1: features[1]},
            tracks,
            features[2],
            (matches02, matches12),
            K,
            pnp_threshold_px=0.1,
            max_reprojection_error_px=0.1,
            min_parallax_deg=1.0,
            seed=5,
        )

        self.assertEqual(len(result.correspondences), 50)
        self.assertEqual(result.pnp.num_inliers, 50)
        self.assertEqual(result.num_new_tracks, 30)
        self.assertEqual(len(tracks), 80)
        self.assertTrue(all(2 in track.observations for track in tracks.sorted_tracks()))
        rotation_cosine = ((torch.trace(result.camera.R @ cameras[2].R.T) - 1.0) / 2.0).clamp(-1, 1)
        self.assertLess(float(torch.rad2deg(torch.acos(rotation_cosine))), 1e-5)
        self.assertTrue(torch.allclose(result.camera.t, cameras[2].t, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
