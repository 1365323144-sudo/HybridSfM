"""Interface implemented by every local-feature extractor."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch

from hybridsfm.data import FeatureSet, ImageRecord

ImageInput = np.ndarray | torch.Tensor


class FeatureExtractor(ABC):
    """Extract local features in the shared :class:`FeatureSet` format."""

    @property
    @abstractmethod
    def feature_type(self) -> str:
        """Stable method name used in caches and reports."""

    @abstractmethod
    def extract(self, image: ImageInput, image_record: ImageRecord) -> FeatureSet:
        """Extract unbatched local features in original image coordinates."""
