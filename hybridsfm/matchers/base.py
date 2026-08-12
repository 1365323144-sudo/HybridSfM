"""Interface implemented by every local-feature matcher."""

from __future__ import annotations

from abc import ABC, abstractmethod

from hybridsfm.data import FeatureSet, MatchSet


class FeatureMatcher(ABC):
    """Match two :class:`FeatureSet` objects without geometric verification."""

    @property
    @abstractmethod
    def matcher_type(self) -> str:
        """Stable method name used in caches and reports."""

    @abstractmethod
    def match(self, features0: FeatureSet, features1: FeatureSet) -> MatchSet:
        """Return tentative matches ordered as ``(features0, features1)``."""
