import unittest

import numpy as np
import torch

from hybridsfm.data import ImageRecord
from hybridsfm.features import SuperPointExtractor


class _FakeSuperPoint(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("anchor", torch.zeros(1))
        self.last_image = None
        self.last_resize = None

    def extract(self, image, *, resize):
        self.last_image = image.detach().clone()
        self.last_resize = resize
        device = image.device
        return {
            "keypoints": torch.tensor(
                [[[10.0, 12.0], [30.0, 22.0]]], device=device
            ),
            "descriptors": torch.arange(
                512, dtype=torch.float32, device=device
            ).reshape(1, 2, 256),
            "keypoint_scores": torch.tensor([[0.9, 0.7]], device=device),
            "image_size": torch.tensor([[64.0, 48.0]], device=device),
        }


class SuperPointExtractorTest(unittest.TestCase):
    def test_adapts_official_prediction_to_feature_set(self) -> None:
        model = _FakeSuperPoint()
        extractor = SuperPointExtractor(
            max_num_keypoints=2,
            resize=512,
            device="cpu",
            model=model,
        )
        bgr = np.zeros((48, 64, 3), dtype=np.uint8)
        bgr[..., 0] = 255
        record = ImageRecord(4, "synthetic.png", (64, 48))

        features = extractor.extract(bgr, record)

        self.assertEqual(features.image_id, 4)
        self.assertEqual(features.feature_type, "superpoint")
        self.assertEqual(features.keypoints.shape, (2, 2))
        self.assertEqual(features.descriptors.shape, (2, 256))
        self.assertEqual(features.device.type, "cpu")
        self.assertEqual(model.last_resize, 512)
        self.assertEqual(tuple(model.last_image.shape), (3, 48, 64))
        self.assertEqual(float(model.last_image[0].max()), 0.0)
        self.assertEqual(float(model.last_image[2].min()), 1.0)

    def test_rejects_image_record_size_mismatch(self) -> None:
        extractor = SuperPointExtractor(device="cpu", model=_FakeSuperPoint())
        with self.assertRaisesRegex(ValueError, "image size"):
            extractor.extract(
                np.zeros((20, 30, 3), dtype=np.uint8),
                ImageRecord(0, "bad.png", (31, 20)),
            )


if __name__ == "__main__":
    unittest.main()
