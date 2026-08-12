"""Classical L2 nearest-neighbor matching for floating-point descriptors."""

from __future__ import annotations

from time import perf_counter

import torch

from hybridsfm.data import FeatureSet, ImagePair, MatchSet
from hybridsfm.matchers.base import FeatureMatcher


class NearestNeighborMatcher(FeatureMatcher):
    """Match descriptors with L2 distance, Lowe ratio, and mutual checking.

    The ratio test is evaluated from ``features0`` to ``features1``. If mutual
    checking is enabled, an accepted pair ``(i, j)`` must additionally satisfy
    that ``i`` is the nearest descriptor to ``j`` in the reverse direction.
    """

    def __init__(
        self,
        ratio_threshold: float = 0.8,
        mutual_check: bool = True,
        chunk_size: int = 2048,
    ) -> None:
        if not 0.0 < ratio_threshold < 1.0:
            raise ValueError("ratio_threshold must be between 0 and 1")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.ratio_threshold = ratio_threshold
        self.mutual_check = mutual_check
        self.chunk_size = chunk_size

    @property
    def matcher_type(self) -> str:
        return "nearest_neighbor"

    def match(self, features0: FeatureSet, features1: FeatureSet) -> MatchSet:
        pair = ImagePair(features0.image_id, features1.image_id)
        if features0.descriptor_dim != features1.descriptor_dim:
            raise ValueError(
                "descriptor dimensions must match: "
                f"{features0.descriptor_dim} != {features1.descriptor_dim}"
            )
        if features0.device != features1.device:
            raise ValueError("both FeatureSet objects must be on the same device")

        start = perf_counter()
        num_raw_candidates = len(features0) if len(features1) >= 2 else 0
        if len(features0) == 0 or len(features1) < 2:
            return self._empty_result(
                pair,
                device=features0.device,
                elapsed_seconds=perf_counter() - start,
                num_raw_candidates=num_raw_candidates,
            )

        forward_distances, forward_indices = self._nearest(
            features0.descriptors, features1.descriptors, k=2
        )
        best_distances = forward_distances[:, 0]
        second_distances = forward_distances[:, 1]
        best_indices = forward_indices[:, 0]

        ratio_mask = best_distances < self.ratio_threshold * second_distances
        num_ratio_matches = int(ratio_mask.sum())

        query_indices = torch.arange(
            len(features0), dtype=torch.int64, device=features0.device
        )
        if self.mutual_check:
            _, reverse_indices = self._nearest(
                features1.descriptors, features0.descriptors, k=1
            )
            mutual_mask = reverse_indices[:, 0][best_indices] == query_indices
            keep_mask = ratio_mask & mutual_mask
        else:
            keep_mask = ratio_mask

        kept_queries = query_indices[keep_mask]
        kept_trains = best_indices[keep_mask]
        indices = torch.stack((kept_queries, kept_trains), dim=1)

        eps = torch.finfo(best_distances.dtype).eps
        ratios = best_distances / second_distances.clamp_min(eps)
        scores = (1.0 - ratios[keep_mask]).clamp(0.0, 1.0).to(torch.float32)

        result = MatchSet(
            pair=pair,
            matcher_type=self.matcher_type,
            indices=indices,
            scores=scores,
            metadata={
                "distance": "l2",
                "ratio_threshold": self.ratio_threshold,
                "mutual_check": self.mutual_check,
                "chunk_size": self.chunk_size,
                "num_features0": len(features0),
                "num_features1": len(features1),
                "num_raw_candidates": num_raw_candidates,
                "num_ratio_matches": num_ratio_matches,
                "num_final_matches": len(indices),
                "elapsed_seconds": perf_counter() - start,
            },
        )
        result.validate_against(features0, features1)
        return result

    def _nearest(
        self, queries: torch.Tensor, references: torch.Tensor, *, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        distance_chunks = []
        index_chunks = []
        for start in range(0, len(queries), self.chunk_size):
            query_chunk = queries[start : start + self.chunk_size]
            distances = torch.cdist(query_chunk, references, p=2)
            values, indices = torch.topk(
                distances, k=k, dim=1, largest=False, sorted=True
            )
            distance_chunks.append(values)
            index_chunks.append(indices)
        return torch.cat(distance_chunks, dim=0), torch.cat(index_chunks, dim=0)

    def _empty_result(
        self,
        pair: ImagePair,
        *,
        device: torch.device,
        elapsed_seconds: float,
        num_raw_candidates: int,
    ) -> MatchSet:
        return MatchSet(
            pair=pair,
            matcher_type=self.matcher_type,
            indices=torch.empty((0, 2), dtype=torch.int64, device=device),
            scores=torch.empty((0,), dtype=torch.float32, device=device),
            metadata={
                "distance": "l2",
                "ratio_threshold": self.ratio_threshold,
                "mutual_check": self.mutual_check,
                "chunk_size": self.chunk_size,
                "num_raw_candidates": num_raw_candidates,
                "num_ratio_matches": 0,
                "num_final_matches": 0,
                "elapsed_seconds": elapsed_seconds,
            },
        )
