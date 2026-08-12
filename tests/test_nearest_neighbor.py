import unittest

import numpy as np

from hybridsfm.data import FeatureSet
from hybridsfm.matchers import NearestNeighborMatcher


def make_features(image_id: int, descriptors: list[list[float]]) -> FeatureSet:
    descriptor_array = np.asarray(descriptors, dtype=np.float32)
    count = len(descriptor_array)
    return FeatureSet(
        image_id=image_id,
        image_size=(64, 48),
        feature_type="synthetic",
        keypoints=np.zeros((count, 2), dtype=np.float32),
        descriptors=descriptor_array,
        scores=np.ones(count, dtype=np.float32),
    )


class NearestNeighborMatcherTest(unittest.TestCase):
    def test_finds_known_mutual_matches(self) -> None:
        features0 = make_features(0, [[0, 0], [10, 0], [20, 0]])
        features1 = make_features(1, [[0.1, 0], [10.1, 0], [20.1, 0], [100, 0]])
        matcher = NearestNeighborMatcher(ratio_threshold=0.8, mutual_check=True)

        matches = matcher.match(features0, features1)

        self.assertEqual(matches.indices.tolist(), [[0, 0], [1, 1], [2, 2]])
        self.assertTrue(bool((matches.scores > 0).all()))

    def test_ratio_test_rejects_ambiguous_match(self) -> None:
        features0 = make_features(0, [[0, 0]])
        features1 = make_features(1, [[1, 0], [-1.01, 0]])
        matcher = NearestNeighborMatcher(ratio_threshold=0.8)

        matches = matcher.match(features0, features1)

        self.assertEqual(len(matches), 0)
        self.assertEqual(matches.metadata["num_ratio_matches"], 0)

    def test_mutual_check_removes_one_to_many_candidate(self) -> None:
        features0 = make_features(0, [[0, 0], [0.1, 0]])
        features1 = make_features(1, [[0.09, 0], [10, 0]])
        matcher = NearestNeighborMatcher(ratio_threshold=0.8, mutual_check=True)

        matches = matcher.match(features0, features1)

        self.assertEqual(matches.metadata["num_ratio_matches"], 2)
        self.assertEqual(matches.indices.tolist(), [[1, 0]])

    def test_returns_empty_when_second_neighbor_does_not_exist(self) -> None:
        features0 = make_features(0, [[0, 0]])
        features1 = make_features(1, [[0.1, 0]])

        matches = NearestNeighborMatcher().match(features0, features1)

        self.assertEqual(matches.indices.shape, (0, 2))
        self.assertEqual(matches.scores.shape, (0,))

    def test_rejects_descriptor_dimension_mismatch(self) -> None:
        features0 = make_features(0, [[0, 0]])
        features1 = make_features(1, [[0, 0, 0], [1, 1, 1]])

        with self.assertRaisesRegex(ValueError, "descriptor dimensions must match"):
            NearestNeighborMatcher().match(features0, features1)


if __name__ == "__main__":
    unittest.main()

