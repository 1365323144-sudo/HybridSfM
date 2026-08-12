"""Local-feature extraction interfaces and implementations."""

from .base import FeatureExtractor, ImageInput
from .sift import SIFTExtractor
from .superpoint import SuperPointExtractor

__all__ = ["FeatureExtractor", "ImageInput", "SIFTExtractor", "SuperPointExtractor"]
