import unittest

import numpy as np
import torch

from hybridsfm.data import (
    FeatureSet,
    GeometricVerification,
    GeometryModel,
    ImagePair,
    ImageSize,
    MatchSet,
)


def make_features(image_id: int, count: int = 3) -> FeatureSet:
    return FeatureSet(
        image_id=image_id,
        image_size=(640, 480),
        feature_type="sift",
        keypoints=np.arange(count * 2, dtype=np.float32).reshape(count, 2),
        descriptors=np.ones((count, 128), dtype=np.float32),
        scores=np.linspace(0.5, 1.0, count, dtype=np.float32),
        scales=np.ones(count, dtype=np.float32),
        orientations=np.zeros(count, dtype=np.float32),
    )


class FeatureSetTest(unittest.TestCase):
    def test_normalizes_arrays_and_adapts_to_lightglue(self) -> None:
        features = make_features(1)

        self.assertEqual(features.image_size, ImageSize(640, 480))
        self.assertEqual(features.keypoints.dtype, torch.float32)
        self.assertEqual(features.descriptors.shape, (3, 128))

        lightglue = features.as_lightglue_input()
        self.assertEqual(lightglue["keypoints"].shape, (1, 3, 2))
        self.assertEqual(lightglue["descriptors"].shape, (1, 3, 128))
        self.assertEqual(lightglue["image_size"].tolist(), [[640.0, 480.0]])
        self.assertIn("oris", lightglue)

    def test_rejects_misaligned_descriptors(self) -> None:
        with self.assertRaises(ValueError):
            FeatureSet(
                image_id=1,
                image_size=(640, 480),
                feature_type="sift",
                keypoints=np.zeros((3, 2), dtype=np.float32),
                descriptors=np.zeros((2, 128), dtype=np.float32),
                scores=np.ones(3, dtype=np.float32),
            )


class MatchSetTest(unittest.TestCase):
    def test_ordered_pairs_have_distinct_cache_keys(self) -> None:
        pair = ImagePair(1, 2)
        self.assertEqual(pair.cache_key, "1-2")
        self.assertEqual(pair.reversed().cache_key, "2-1")

    def test_validates_bounds_and_filters(self) -> None:
        features0 = make_features(1)
        features1 = make_features(2, count=4)
        matches = MatchSet(
            pair=ImagePair(1, 2),
            matcher_type="lightglue",
            indices=[[0, 1], [2, 3]],
            scores=[0.9, 0.8],
        )

        matches.validate_against(features0, features1)
        filtered = matches.filtered([True, False])
        self.assertEqual(filtered.indices.tolist(), [[0, 1]])

    def test_rejects_out_of_range_match(self) -> None:
        matches = MatchSet(
            pair=ImagePair(1, 2),
            matcher_type="nearest_neighbor",
            indices=[[0, 3]],
            scores=[0.5],
        )
        with self.assertRaises(ValueError):
            matches.validate_against(make_features(1), make_features(2))


class GeometricVerificationTest(unittest.TestCase):
    def test_preserves_candidate_alignment(self) -> None:
        matches = MatchSet(
            pair=ImagePair(1, 2),
            matcher_type="lightglue",
            indices=[[0, 0], [1, 1], [2, 2]],
            scores=[0.9, 0.8, 0.7],
        )
        verification = GeometricVerification(
            matches=matches,
            model_type=GeometryModel.ESSENTIAL,
            model=torch.eye(3),
            inlier_mask=[True, False, True],
            errors=[0.1, 3.0, 0.2],
            threshold_px=1.0,
        )

        self.assertEqual(verification.num_inliers, 2)
        self.assertAlmostEqual(verification.inlier_ratio, 2 / 3)
        self.assertEqual(
            verification.inlier_matches.indices.tolist(), [[0, 0], [2, 2]]
        )


if __name__ == "__main__":
    unittest.main()
