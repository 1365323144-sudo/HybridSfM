from pathlib import Path
import unittest

import cv2
import numpy as np
import torch

from hybridsfm.data import ImageRecord
from hybridsfm.features.sift import SIFTExtractor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = PROJECT_ROOT / "data" / "classical_baseline"


class SIFTExtractorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.extractor = SIFTExtractor(max_num_keypoints=4096)

    def test_extracts_valid_features_from_official_sample(self) -> None:
        path = SAMPLE_DIR / "box.png"
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(image)
        height, width = image.shape
        record = ImageRecord(image_id=0, path=path, size=(width, height))

        features = self.extractor.extract(image, record)

        self.assertGreater(len(features), 0)
        self.assertEqual(features.image_id, 0)
        self.assertEqual(features.feature_type, "sift")
        self.assertEqual(features.keypoints.shape, (len(features), 2))
        self.assertEqual(features.descriptors.shape, (len(features), 128))
        self.assertEqual(features.scores.shape, (len(features),))
        self.assertEqual(features.scales.shape, (len(features),))
        self.assertEqual(features.orientations.shape, (len(features),))
        self.assertTrue(bool((features.keypoints[:, 0] >= 0).all()))
        self.assertTrue(bool((features.keypoints[:, 0] < width).all()))
        self.assertTrue(bool((features.keypoints[:, 1] >= 0).all()))
        self.assertTrue(bool((features.keypoints[:, 1] < height).all()))
        self.assertTrue(bool((features.orientations >= 0).all()))
        self.assertTrue(bool((features.orientations < 2 * np.pi).all()))

    def test_blank_image_returns_valid_empty_feature_set(self) -> None:
        image = np.zeros((64, 96), dtype=np.uint8)
        record = ImageRecord(image_id=3, path="blank.png", size=(96, 64))

        features = self.extractor.extract(image, record)

        self.assertEqual(len(features), 0)
        self.assertEqual(features.keypoints.shape, (0, 2))
        self.assertEqual(features.descriptors.shape, (0, 128))
        self.assertEqual(features.scores.shape, (0,))

    def test_accepts_normalized_chw_torch_image(self) -> None:
        path = SAMPLE_DIR / "box_in_scene.png"
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        self.assertIsNotNone(bgr)
        height, width = bgr.shape[:2]
        chw = torch.from_numpy(bgr.copy()).permute(2, 0, 1).float() / 255.0
        record = ImageRecord(image_id=1, path=path, size=(width, height))

        features = self.extractor.extract(chw, record)

        self.assertGreater(len(features), 0)
        self.assertEqual(features.descriptors.shape[1], 128)

    def test_rejects_image_record_size_mismatch(self) -> None:
        image = np.zeros((64, 96), dtype=np.uint8)
        record = ImageRecord(image_id=3, path="blank.png", size=(95, 64))

        with self.assertRaisesRegex(ValueError, "does not match ImageRecord"):
            self.extractor.extract(image, record)

    def test_rejects_unsupported_channel_count(self) -> None:
        image = np.zeros((64, 96, 4), dtype=np.uint8)
        record = ImageRecord(image_id=3, path="rgba.png", size=(96, 64))

        with self.assertRaisesRegex(ValueError, "image must have shape"):
            self.extractor.extract(image, record)


if __name__ == "__main__":
    unittest.main()

