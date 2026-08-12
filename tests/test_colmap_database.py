import tempfile
import unittest
from pathlib import Path

import numpy as np

from hybridsfm.colmap.database import database_statistics, write_colmap_database
from hybridsfm.data import FeatureSet, ImagePair, MatchSet


class ColmapDatabaseTest(unittest.TestCase):
    def test_round_trips_external_keypoints_and_matches(self):
        try:
            import pycolmap
        except ImportError:
            self.skipTest("PyCOLMAP is not installed")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {0: root / "image0.png", 1: root / "image1.png"}
            for path in paths.values():
                path.write_bytes(b"test placeholder")
            features = {
                image_id: FeatureSet(
                    image_id=image_id,
                    image_size=(64, 48),
                    feature_type="sift",
                    keypoints=np.asarray([[10, 11], [20, 21], [30, 31]], np.float32),
                    descriptors=np.eye(3, dtype=np.float32),
                    scores=np.ones(3, dtype=np.float32),
                )
                for image_id in paths
            }
            matches = MatchSet(
                pair=ImagePair(0, 1),
                matcher_type="nearest_neighbor",
                indices=np.asarray([[0, 1], [2, 2]], np.int64),
                scores=np.asarray([0.9, 0.8], np.float32),
            )
            K = np.asarray([[50, 0, 32], [0, 51, 24], [0, 0, 1]], np.float64)
            result = write_colmap_database(
                root / "database.db",
                paths,
                features,
                [matches],
                {0: K, 1: K},
            )
            stats = database_statistics(result.path)
            self.assertEqual(stats["num_images"], 2)
            self.assertEqual(stats["num_keypoints"], 6)
            self.assertEqual(stats["num_raw_matches"], 2)

            database = pycolmap.Database.open(result.path)
            try:
                stored = database.read_matches(
                    result.image_id_map[0], result.image_id_map[1]
                )
                np.testing.assert_array_equal(stored, matches.indices.numpy())
            finally:
                database.close()


if __name__ == "__main__":
    unittest.main()
