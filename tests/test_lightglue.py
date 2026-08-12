import unittest

import torch

from hybridsfm.data import FeatureSet
from hybridsfm.matchers import LightGlueMatcher


class _FakeLightGlue(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("anchor", torch.zeros(1))
        self.last_data = None

    def forward(self, data):
        self.last_data = data
        device = data["image0"]["keypoints"].device
        return {
            "matches": [torch.tensor([[0, 1], [2, 0]], device=device)],
            "scores": [torch.tensor([0.9, 0.6], device=device)],
            "stop": 4,
        }


class LightGlueMatcherTest(unittest.TestCase):
    def test_matches_sift_and_applies_rootsift_without_mutation(self) -> None:
        features0 = _sift_features(0)
        features1 = _sift_features(1)
        original = features0.descriptors.clone()
        model = _FakeLightGlue()
        matcher = LightGlueMatcher("sift", device="cpu", model=model)

        matches = matcher.match(features0, features1)

        self.assertEqual(matches.indices.tolist(), [[0, 1], [2, 0]])
        self.assertTrue(torch.allclose(matches.scores, torch.tensor([0.9, 0.6])))
        prepared = model.last_data["image0"]["descriptors"]
        norms = torch.linalg.vector_norm(prepared, dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-6))
        self.assertTrue(torch.equal(features0.descriptors, original))
        self.assertEqual(matches.metadata["transformer_layers"], 4)

    def test_rejects_features_incompatible_with_loaded_weights(self) -> None:
        matcher = LightGlueMatcher("superpoint", device="cpu", model=_FakeLightGlue())
        with self.assertRaisesRegex(ValueError, "does not match"):
            matcher.match(_sift_features(0), _sift_features(1))

    def test_returns_empty_match_set_without_running_model(self) -> None:
        model = _FakeLightGlue()
        matcher = LightGlueMatcher("superpoint", device="cpu", model=model)
        empty = FeatureSet(
            image_id=0,
            image_size=(64, 48),
            feature_type="superpoint",
            keypoints=torch.empty((0, 2)),
            descriptors=torch.empty((0, 256)),
            scores=torch.empty(0),
        )
        nonempty = FeatureSet(
            image_id=1,
            image_size=(64, 48),
            feature_type="superpoint",
            keypoints=torch.tensor([[1.0, 2.0]]),
            descriptors=torch.ones((1, 256)),
            scores=torch.ones(1),
        )

        matches = matcher.match(empty, nonempty)

        self.assertEqual(len(matches), 0)
        self.assertIsNone(model.last_data)


def _sift_features(image_id: int) -> FeatureSet:
    return FeatureSet(
        image_id=image_id,
        image_size=(64, 48),
        feature_type="sift",
        keypoints=torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        descriptors=torch.arange(1, 385, dtype=torch.float32).reshape(3, 128),
        scores=torch.tensor([0.8, 0.7, 0.6]),
        scales=torch.tensor([2.0, 3.0, 4.0]),
        orientations=torch.tensor([0.1, 0.2, 0.3]),
    )


if __name__ == "__main__":
    unittest.main()
