"""Feature-track storage and 2D--3D correspondence construction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import torch

from hybridsfm.data import FeatureSet, MatchSet


@dataclass(frozen=True, slots=True, order=True)
class Observation:
    """One keypoint observation of a reconstructed 3D point."""

    image_id: int
    keypoint_id: int

    def __post_init__(self) -> None:
        if self.image_id < 0 or self.keypoint_id < 0:
            raise ValueError("image_id and keypoint_id must be non-negative")


@dataclass(slots=True)
class Track:
    """A 3D point and its at-most-one keypoint observation per image."""

    track_id: int
    point3d: torch.Tensor
    observations: dict[int, int] = field(default_factory=dict)
    color: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.track_id < 0:
            raise ValueError("track_id must be non-negative")
        self.point3d = _point3d_tensor(self.point3d)
        self.observations = {int(image): int(keypoint) for image, keypoint in self.observations.items()}
        if any(image < 0 or keypoint < 0 for image, keypoint in self.observations.items()):
            raise ValueError("track observations must use non-negative IDs")
        if self.color is not None:
            color = torch.as_tensor(self.color, dtype=torch.uint8).detach().contiguous()
            if color.shape != (3,):
                raise ValueError("track color must have shape [3]")
            self.color = color

    def observation(self, image_id: int) -> Observation | None:
        keypoint_id = self.observations.get(image_id)
        return None if keypoint_id is None else Observation(image_id, keypoint_id)


@dataclass(frozen=True, slots=True)
class TwoDThreeDCorrespondences:
    """PnP-ready correspondences with source Track identities preserved."""

    points3d: torch.Tensor
    points2d: torch.Tensor
    track_ids: torch.Tensor
    keypoint_ids: torch.Tensor
    scores: torch.Tensor

    def __post_init__(self) -> None:
        count = len(self.points3d)
        if self.points3d.shape != (count, 3):
            raise ValueError("points3d must have shape [N, 3]")
        if self.points2d.shape != (count, 2):
            raise ValueError("points2d must have shape [N, 2]")
        for name, value in (("track_ids", self.track_ids), ("keypoint_ids", self.keypoint_ids), ("scores", self.scores)):
            if value.shape != (count,):
                raise ValueError(f"{name} must have shape [N]")

    def __len__(self) -> int:
        return len(self.points3d)

    def filtered(self, mask: torch.Tensor) -> TwoDThreeDCorrespondences:
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.points3d.device)
        if mask.shape != (len(self),):
            raise ValueError("mask must have shape [N]")
        return TwoDThreeDCorrespondences(
            points3d=self.points3d[mask],
            points2d=self.points2d[mask],
            track_ids=self.track_ids[mask],
            keypoint_ids=self.keypoint_ids[mask],
            scores=self.scores[mask],
        )


class TrackManager:
    """Maintain one-to-one observation ownership across sparse 3D tracks."""

    def __init__(self) -> None:
        self.tracks: dict[int, Track] = {}
        self._observation_to_track: dict[Observation, int] = {}
        self._next_track_id = 0

    @classmethod
    def from_two_view(
        cls,
        points3d: torch.Tensor,
        matches: MatchSet,
        *,
        colors: torch.Tensor | None = None,
    ) -> TrackManager:
        """Create one two-observation Track per aligned triangulated point."""

        points = torch.as_tensor(points3d, dtype=torch.float64).detach().contiguous()
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points3d must have shape [N, 3]")
        if len(points) != len(matches):
            raise ValueError("points3d and matches must have the same length")
        color_values = None
        if colors is not None:
            color_values = torch.as_tensor(colors, dtype=torch.uint8).detach().contiguous()
            if color_values.shape != (len(points), 3):
                raise ValueError("colors must have shape [N, 3]")

        manager = cls()
        for index, (point, match) in enumerate(zip(points, matches.indices)):
            manager.create_track(
                point,
                observations=(
                    Observation(matches.pair.image_id0, int(match[0])),
                    Observation(matches.pair.image_id1, int(match[1])),
                ),
                color=None if color_values is None else color_values[index],
            )
        return manager

    def __len__(self) -> int:
        return len(self.tracks)

    def create_track(
        self,
        point3d: torch.Tensor,
        *,
        observations: Iterable[Observation],
        color: torch.Tensor | None = None,
    ) -> int:
        observations = tuple(observations)
        if len(observations) < 2:
            raise ValueError("a new triangulated track needs at least two observations")
        if len({observation.image_id for observation in observations}) != len(observations):
            raise ValueError("a track cannot have multiple observations in one image")
        for observation in observations:
            if observation in self._observation_to_track:
                raise ValueError(f"observation {observation} already belongs to a track")

        track_id = self._next_track_id
        self._next_track_id += 1
        track = Track(
            track_id=track_id,
            point3d=point3d,
            observations={item.image_id: item.keypoint_id for item in observations},
            color=color,
        )
        self.tracks[track_id] = track
        for observation in observations:
            self._observation_to_track[observation] = track_id
        return track_id

    def add_observation(self, track_id: int, observation: Observation) -> None:
        track = self.tracks[track_id]
        owner = self._observation_to_track.get(observation)
        if owner is not None and owner != track_id:
            raise ValueError(f"observation {observation} belongs to track {owner}")
        existing_keypoint = track.observations.get(observation.image_id)
        if existing_keypoint is not None and existing_keypoint != observation.keypoint_id:
            raise ValueError(
                f"track {track_id} already has keypoint {existing_keypoint} "
                f"in image {observation.image_id}"
            )
        track.observations[observation.image_id] = observation.keypoint_id
        self._observation_to_track[observation] = track_id

    def update_point(self, track_id: int, point3d: torch.Tensor) -> None:
        self.tracks[track_id].point3d = _point3d_tensor(point3d)

    def track_id_for(self, image_id: int, keypoint_id: int) -> int | None:
        return self._observation_to_track.get(Observation(image_id, keypoint_id))

    def build_2d3d_correspondences(
        self,
        pair_matches: Sequence[MatchSet],
        new_features: FeatureSet,
    ) -> TwoDThreeDCorrespondences:
        """Resolve registered-image matches into unique Track--keypoint pairs."""

        proposals: list[tuple[float, int, int]] = []
        new_image_id = new_features.image_id
        for matches in pair_matches:
            if matches.pair.image_id1 != new_image_id:
                raise ValueError("each MatchSet must be ordered registered_image -> new_image")
            for indices, score in zip(matches.indices, matches.scores):
                track_id = self.track_id_for(matches.pair.image_id0, int(indices[0]))
                if track_id is None:
                    continue
                proposals.append((float(score), track_id, int(indices[1])))

        proposals.sort(key=lambda item: item[0], reverse=True)
        selected: list[tuple[float, int, int]] = []
        used_tracks: set[int] = set()
        used_keypoints: set[int] = set()
        for score, track_id, keypoint_id in proposals:
            if track_id in used_tracks or keypoint_id in used_keypoints:
                continue
            selected.append((score, track_id, keypoint_id))
            used_tracks.add(track_id)
            used_keypoints.add(keypoint_id)

        device = new_features.device
        if not selected:
            return TwoDThreeDCorrespondences(
                points3d=torch.empty((0, 3), dtype=torch.float64, device=device),
                points2d=torch.empty((0, 2), dtype=torch.float64, device=device),
                track_ids=torch.empty(0, dtype=torch.int64, device=device),
                keypoint_ids=torch.empty(0, dtype=torch.int64, device=device),
                scores=torch.empty(0, dtype=torch.float32, device=device),
            )

        track_ids = torch.tensor([item[1] for item in selected], dtype=torch.int64, device=device)
        keypoint_ids = torch.tensor([item[2] for item in selected], dtype=torch.int64, device=device)
        points3d = torch.stack(
            [self.tracks[int(track_id)].point3d.to(device) for track_id in track_ids]
        )
        return TwoDThreeDCorrespondences(
            points3d=points3d,
            points2d=new_features.keypoints[keypoint_ids].to(torch.float64),
            track_ids=track_ids,
            keypoint_ids=keypoint_ids,
            scores=torch.tensor([item[0] for item in selected], dtype=torch.float32, device=device),
        )

    def sorted_tracks(self) -> list[Track]:
        return [self.tracks[track_id] for track_id in sorted(self.tracks)]


def _point3d_tensor(point: torch.Tensor) -> torch.Tensor:
    tensor = torch.as_tensor(point, dtype=torch.float64).detach().contiguous()
    if tensor.shape != (3,) or not bool(torch.isfinite(tensor).all()):
        raise ValueError("point3d must be a finite tensor with shape [3]")
    return tensor
