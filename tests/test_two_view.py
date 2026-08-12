import math
import unittest

import torch

from hybridsfm.data import FeatureSet, ImagePair, MatchSet
from hybridsfm.geometry.camera import PinholeCamera
from hybridsfm.mini_sfm.two_view import reconstruct_two_view


class TwoViewReconstructionTest(unittest.TestCase):
    def test_preserves_match_alignment_through_pose_and_triangulation(self) -> None:
        K = torch.tensor(
            [[850.0, 0.0, 320.0], [0.0, 840.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=torch.float64,
        )
        angle = math.radians(4.0)
        R = torch.tensor(
            [
                [math.cos(angle), 0.0, math.sin(angle)],
                [0.0, 1.0, 0.0],
                [-math.sin(angle), 0.0, math.cos(angle)],
            ],
            dtype=torch.float64,
        )
        t = torch.tensor([-1.0, 0.03, 0.01], dtype=torch.float64)
        t /= torch.linalg.vector_norm(t)
        camera0 = PinholeCamera(K=K, R=torch.eye(3), t=torch.zeros(3))
        camera1 = PinholeCamera(K=K, R=R, t=t)

        generator = torch.Generator().manual_seed(53)
        points = torch.rand((60, 3), generator=generator, dtype=torch.float64)
        points[:, 0] = 3.0 * points[:, 0] - 1.5
        points[:, 1] = 2.0 * points[:, 1] - 1.0
        points[:, 2] = 4.0 * points[:, 2] + 5.0
        pixels0 = camera0.project(points).pixels
        pixels1 = camera1.project(points).pixels
        outliers0 = torch.rand((15, 2), generator=generator, dtype=torch.float64)
        outliers1 = torch.rand((15, 2), generator=generator, dtype=torch.float64)
        outliers0 *= torch.tensor([640.0, 480.0], dtype=torch.float64)
        outliers1 *= torch.tensor([640.0, 480.0], dtype=torch.float64)
        keypoints0 = torch.cat((pixels0, outliers0), dim=0).to(torch.float32)
        keypoints1 = torch.cat((pixels1, outliers1), dim=0).to(torch.float32)
        count = len(keypoints0)
        descriptors = torch.arange(count, dtype=torch.float32)[:, None]
        features0 = FeatureSet(
            image_id=0,
            image_size=(640, 480),
            feature_type="synthetic",
            keypoints=keypoints0,
            descriptors=descriptors,
            scores=torch.ones(count),
        )
        features1 = FeatureSet(
            image_id=1,
            image_size=(640, 480),
            feature_type="synthetic",
            keypoints=keypoints1,
            descriptors=descriptors,
            scores=torch.ones(count),
        )
        matches = MatchSet(
            pair=ImagePair(0, 1),
            matcher_type="synthetic",
            indices=torch.stack((torch.arange(count), torch.arange(count)), dim=1),
            scores=torch.cat((torch.ones(60), 0.1 * torch.ones(15))),
        )

        reconstruction = reconstruct_two_view(
            features0,
            features1,
            matches,
            K,
            K,
            essential_threshold_px=0.5,
            essential_max_iterations=3000,
            max_reprojection_error_px=1.0,
            min_parallax_deg=1.0,
            seed=9,
        )

        self.assertGreaterEqual(reconstruction.num_points3d, 58)
        self.assertEqual(len(reconstruction.valid_matches), reconstruction.num_points3d)
        self.assertTrue(bool((reconstruction.valid_matches.indices[:, 0] < 60).all()))
        self.assertTrue(torch.allclose(reconstruction.relative_pose.R, R, atol=1e-5))
        self.assertGreater(float(reconstruction.relative_pose.t @ t), 1.0 - 1e-5)
        self.assertLess(
            float(
                reconstruction.triangulation.max_reprojection_errors[
                    reconstruction.triangulation.valid_mask
                ].max()
            ),
            1e-3,
        )


if __name__ == "__main__":
    unittest.main()
