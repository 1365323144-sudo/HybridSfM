import unittest

import numpy as np

from hybridsfm.data import (
    FeatureSet,
    GeometricVerification,
    GeometryModel,
    ImagePair,
    MatchSet,
)
from hybridsfm.visualization import (
    draw_homography_verification,
    draw_keypoints,
    draw_matches,
)


class KeypointVisualizationTest(unittest.TestCase):
    def test_draws_bgr_visualization_without_mutating_features(self) -> None:
        image = np.zeros((64, 96), dtype=np.uint8)
        features = FeatureSet(
            image_id=0,
            image_size=(96, 64),
            feature_type="sift",
            keypoints=[[20.0, 30.0], [70.0, 40.0]],
            descriptors=np.ones((2, 128), dtype=np.float32),
            scores=[0.9, 0.5],
            scales=[8.0, 5.0],
            orientations=[0.0, np.pi / 2],
        )

        result = draw_keypoints(image, features, max_keypoints=1)

        self.assertEqual(result.shape, (64, 96, 3))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(len(features), 2)

    def test_draws_side_by_side_matches(self) -> None:
        image0 = np.zeros((48, 64), dtype=np.uint8)
        image1 = np.zeros((60, 80), dtype=np.uint8)
        features0 = FeatureSet(
            image_id=0,
            image_size=(64, 48),
            feature_type="sift",
            keypoints=[[20.0, 30.0]],
            descriptors=np.ones((1, 128), dtype=np.float32),
            scores=[1.0],
        )
        features1 = FeatureSet(
            image_id=1,
            image_size=(80, 60),
            feature_type="sift",
            keypoints=[[30.0, 35.0]],
            descriptors=np.ones((1, 128), dtype=np.float32),
            scores=[1.0],
        )
        matches = MatchSet(
            pair=ImagePair(0, 1),
            matcher_type="nearest_neighbor",
            indices=[[0, 0]],
            scores=[0.9],
            metadata={"ratio_threshold": 0.8, "mutual_check": True},
        )

        result = draw_matches(
            image0, image1, features0, features1, matches, max_matches=1
        )

        self.assertEqual(result.shape, (60, 144, 3))
        self.assertEqual(result.dtype, np.uint8)

        verification = GeometricVerification(
            matches=matches,
            model_type=GeometryModel.HOMOGRAPHY,
            model=np.eye(3),
            inlier_mask=[True],
            errors=[0.0],
            threshold_px=3.0,
        )
        classified = draw_homography_verification(
            image0, image1, features0, features1, verification
        )
        self.assertEqual(classified.shape, (60, 144, 3))


if __name__ == "__main__":
    unittest.main()
