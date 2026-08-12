import unittest

import torch

from hybridsfm.data import FeatureSet, ImagePair, MatchSet
from hybridsfm.geometry.homography import (
    estimate_homography_dlt,
    project_homography,
    ransac_homography,
    verify_homography,
)


TRUE_H = torch.tensor(
    [[1.1, 0.08, 35.0], [-0.03, 0.95, 22.0], [0.0004, -0.0002, 1.0]],
    dtype=torch.float64,
)


class HomographyDLTTest(unittest.TestCase):
    def test_recovers_exact_projective_transform(self) -> None:
        points0 = torch.tensor(
            [
                [0.0, 0.0],
                [300.0, 0.0],
                [300.0, 200.0],
                [0.0, 200.0],
                [100.0, 50.0],
                [220.0, 130.0],
            ],
            dtype=torch.float64,
        )
        points1, valid = project_homography(points0, TRUE_H)
        self.assertTrue(bool(valid.all()))

        estimated = estimate_homography_dlt(points0, points1)

        self.assertTrue(torch.allclose(estimated, TRUE_H, atol=1e-8, rtol=1e-8))

    def test_rejects_collinear_correspondences(self) -> None:
        points0 = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]
        )
        points1 = points0 + torch.tensor([5.0, 2.0])

        with self.assertRaisesRegex(ValueError, "degenerate"):
            estimate_homography_dlt(points0, points1)


class HomographyRansacTest(unittest.TestCase):
    def test_recovers_model_with_noise_and_outliers(self) -> None:
        generator = torch.Generator().manual_seed(19)
        inlier_points0 = torch.rand((60, 2), generator=generator, dtype=torch.float64)
        inlier_points0 *= torch.tensor([640.0, 480.0], dtype=torch.float64)
        inlier_points1, _ = project_homography(inlier_points0, TRUE_H)
        inlier_points1 += 0.2 * torch.randn(
            inlier_points1.shape, generator=generator, dtype=torch.float64
        )
        outlier_points0 = torch.rand((20, 2), generator=generator, dtype=torch.float64)
        outlier_points0 *= torch.tensor([640.0, 480.0], dtype=torch.float64)
        outlier_points1 = torch.rand((20, 2), generator=generator, dtype=torch.float64)
        outlier_points1 *= torch.tensor([640.0, 480.0], dtype=torch.float64)
        points0 = torch.cat((inlier_points0, outlier_points0), dim=0)
        points1 = torch.cat((inlier_points1, outlier_points1), dim=0)

        result = ransac_homography(
            points0,
            points1,
            threshold_px=1.5,
            confidence=0.999,
            max_iterations=2000,
            seed=5,
        )

        self.assertGreaterEqual(int(result.inlier_mask[:60].sum()), 58)
        self.assertLessEqual(int(result.inlier_mask[60:].sum()), 1)
        projected, _ = project_homography(inlier_points0, result.model)
        median_error = torch.linalg.vector_norm(projected - inlier_points1, dim=1).median()
        self.assertLess(float(median_error), 0.5)

    def test_wrapper_preserves_match_alignment(self) -> None:
        points0 = torch.tensor(
            [[0.0, 0.0], [100.0, 0.0], [100.0, 80.0], [0.0, 80.0], [50.0, 40.0]],
            dtype=torch.float32,
        )
        points1, _ = project_homography(points0, TRUE_H.to(torch.float32))
        descriptors = torch.eye(5, dtype=torch.float32)
        features0 = FeatureSet(
            image_id=0,
            image_size=(640, 480),
            feature_type="synthetic",
            keypoints=points0,
            descriptors=descriptors,
            scores=torch.ones(5),
        )
        features1 = FeatureSet(
            image_id=1,
            image_size=(640, 480),
            feature_type="synthetic",
            keypoints=points1,
            descriptors=descriptors,
            scores=torch.ones(5),
        )
        matches = MatchSet(
            pair=ImagePair(0, 1),
            matcher_type="synthetic",
            indices=torch.stack((torch.arange(5), torch.arange(5)), dim=1),
            scores=torch.ones(5),
        )

        verification = verify_homography(
            features0, features1, matches, threshold_px=0.1, seed=2
        )

        self.assertEqual(verification.num_inliers, 5)
        self.assertEqual(verification.inlier_matches.indices.tolist(), matches.indices.tolist())


if __name__ == "__main__":
    unittest.main()

