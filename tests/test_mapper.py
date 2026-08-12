import math
import unittest

import torch

from hybridsfm.data import FeatureSet, ImagePair, MatchSet
from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.mini_sfm.mapper import (
    IncrementalMapperConfig,
    reconstruct_incremental,
)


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


class IncrementalMapperTest(unittest.TestCase):
    def test_selects_initial_pair_and_registers_multiple_images(self) -> None:
        K = torch.tensor(
            [[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=torch.float64,
        )
        cameras = {
            image_id: PinholeCamera(
                K=K,
                R=rotation_y(2.0 * image_id),
                t=torch.tensor([-float(image_id), 0.0, 0.0], dtype=torch.float64),
                image_size=(640, 480),
            )
            for image_id in range(4)
        }
        generator = torch.Generator().manual_seed(211)
        points = torch.rand((90, 3), generator=generator, dtype=torch.float64)
        points[:, 0] = 3.0 * points[:, 0] - 1.5
        points[:, 1] = 2.0 * points[:, 1] - 1.0
        points[:, 2] = 4.0 * points[:, 2] + 6.0
        descriptors = torch.arange(90, dtype=torch.float32)[:, None]
        features = {
            image_id: FeatureSet(
                image_id=image_id,
                image_size=(640, 480),
                feature_type="synthetic",
                keypoints=camera.project(points).pixels.to(torch.float32),
                descriptors=descriptors,
                scores=torch.ones(90),
            )
            for image_id, camera in cameras.items()
        }

        pair_point_ids = {
            (0, 1): list(range(70)),
            (0, 2): list(range(50)) + list(range(70, 80)),
            (1, 2): list(range(50)) + list(range(70, 80)),
            (0, 3): list(range(30)),
            (1, 3): list(range(30)),
            (2, 3): list(range(45)) + list(range(80, 90)),
        }
        matches = [
            _identity_matches(pair, point_ids) for pair, point_ids in pair_point_ids.items()
        ]
        config = IncrementalMapperConfig(
            essential_threshold_px=0.5,
            essential_max_iterations=3000,
            max_reprojection_error_px=0.1,
            min_parallax_deg=0.1,
            min_initial_points=50,
            min_pnp_correspondences=20,
            min_pnp_inliers=20,
            min_pnp_inlier_ratio=0.8,
            pnp_threshold_px=0.1,
            pnp_max_iterations=1000,
            ba_max_evaluations=0,
            seed=17,
        )

        result = reconstruct_incremental(
            features,
            matches,
            {image_id: K for image_id in features},
            config=config,
        )

        self.assertEqual(result.initial_pair.pair, ImagePair(0, 1))
        self.assertEqual(tuple(step.image_id for step in result.steps), (2, 3))
        self.assertEqual(result.registered_image_ids, (0, 1, 2, 3))
        self.assertEqual(result.unregistered_image_ids, ())
        self.assertEqual(len(result.tracks), 90)
        self.assertEqual(result.steps[0].registration.num_new_tracks, 10)
        self.assertEqual(result.steps[1].registration.num_new_tracks, 10)
        for image_id in (2, 3):
            rotation_cosine = (
                (torch.trace(result.cameras[image_id].R @ cameras[image_id].R.T) - 1.0)
                / 2.0
            ).clamp(-1, 1)
            rotation_error = torch.rad2deg(torch.acos(rotation_cosine))
            self.assertLess(float(rotation_error), 1e-4)
            self.assertTrue(
                torch.allclose(result.cameras[image_id].t, cameras[image_id].t, atol=1e-4)
            )

    def test_leaves_images_without_3d_support_unregistered(self) -> None:
        K = torch.tensor(
            [[700.0, 0.0, 320.0], [0.0, 700.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=torch.float64,
        )
        cameras = {
            0: PinholeCamera(K=K, R=torch.eye(3), t=torch.zeros(3)),
            1: PinholeCamera(K=K, R=torch.eye(3), t=torch.tensor([-1.0, 0.0, 0.0])),
            2: PinholeCamera(K=K, R=torch.eye(3), t=torch.tensor([-2.0, 0.0, 0.0])),
        }
        generator = torch.Generator().manual_seed(223)
        points = torch.rand((50, 3), generator=generator, dtype=torch.float64)
        points[:, :2] -= 0.5
        points[:, 2] += 5.0
        descriptors = torch.arange(50, dtype=torch.float32)[:, None]
        features = {
            image_id: FeatureSet(
                image_id=image_id,
                image_size=(640, 480),
                feature_type="synthetic",
                keypoints=camera.project(points).pixels.to(torch.float32),
                descriptors=descriptors,
                scores=torch.ones(50),
            )
            for image_id, camera in cameras.items()
        }
        matches = [_identity_matches((0, 1), range(50))]
        config = IncrementalMapperConfig(
            essential_threshold_px=0.5,
            essential_max_iterations=2000,
            max_reprojection_error_px=0.1,
            min_parallax_deg=0.1,
            min_initial_points=30,
            min_pnp_correspondences=10,
            min_pnp_inliers=10,
            ba_max_evaluations=0,
            seed=19,
        )

        result = reconstruct_incremental(
            features,
            matches,
            {image_id: K for image_id in features},
            config=config,
        )

        self.assertEqual(result.registered_image_ids, (0, 1))
        self.assertEqual(result.unregistered_image_ids, (2,))
        self.assertEqual(len(result.steps), 0)
        self.assertEqual(len(result.tracks), 50)


def _identity_matches(pair: tuple[int, int], point_ids) -> MatchSet:
    point_ids = torch.tensor(list(point_ids), dtype=torch.int64)
    return MatchSet(
        pair=ImagePair(*pair),
        matcher_type="synthetic",
        indices=torch.stack((point_ids, point_ids), dim=1),
        scores=torch.ones(len(point_ids)),
    )


if __name__ == "__main__":
    unittest.main()
