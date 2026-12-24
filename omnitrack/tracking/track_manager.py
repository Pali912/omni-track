"""Manage object-track creation, association, recovery, and deletion."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from omnitrack.detection.detector import Detection
from omnitrack.tracking.association import associate_detections_to_tracks
from omnitrack.tracking.track import (
    Track,
    TrackSnapshot,
    TrackStatus,
    validate_detection,
)


class TrackManager:
    """Update a collection of tracks from detections in successive frames.

    The manager predicts every non-deleted track, associates predicted boxes
    to current detections using threshold-aware Hungarian assignment, updates
    matches, marks unmatched tracks as missed, and creates tracks for
    unmatched detections.

    Class-aware association is enabled by default so detections with different
    labels cannot be assigned to the same identity. Optional motion gating uses
    each track's predicted Kalman center and innovation covariance to reject
    implausible track/detection pairs before Hungarian assignment. Motion
    gating is disabled by default to preserve the original IoU-only behavior.
    """

    def __init__(
        self,
        *,
        iou_threshold: float = 0.30,
        max_age: int = 30,
        min_hits: int = 3,
        class_aware: bool = True,
        motion_gating: bool = False,
        mahalanobis_threshold: float = 5.991,
    ) -> None:
        if not math.isfinite(iou_threshold) or not 0.0 < iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be finite and in (0, 1].")
        if isinstance(max_age, bool) or not isinstance(max_age, int) or max_age < 0:
            raise ValueError("max_age must be a non-negative integer.")
        if isinstance(min_hits, bool) or not isinstance(min_hits, int) or min_hits < 1:
            raise ValueError("min_hits must be a positive integer.")
        if not isinstance(class_aware, bool):
            raise TypeError("class_aware must be a bool.")
        if not isinstance(motion_gating, bool):
            raise TypeError("motion_gating must be a bool.")
        if not math.isfinite(mahalanobis_threshold) or mahalanobis_threshold <= 0.0:
            raise ValueError("mahalanobis_threshold must be finite and positive.")

        self.iou_threshold = float(iou_threshold)
        self.max_age = max_age
        self.min_hits = min_hits
        self.class_aware = class_aware
        self.motion_gating = motion_gating
        self.mahalanobis_threshold = float(mahalanobis_threshold)

        self._tracks: list[Track] = []
        self._next_track_id = 1
        self.frame_count = 0

    @property
    def next_track_id(self) -> int:
        """ID that will be assigned to the next newly created track."""

        return self._next_track_id

    @property
    def all_tracks(self) -> tuple[TrackSnapshot, ...]:
        """Snapshots of every non-deleted track, including tentative/lost ones."""

        return tuple(track.snapshot() for track in self._tracks)

    def get_tracks(
        self,
        *,
        include_tentative: bool = False,
        include_lost: bool = False,
    ) -> tuple[TrackSnapshot, ...]:
        """Return track snapshots suitable for display or downstream modules.

        By default only confirmed tracks observed in the current frame are
        returned. Set ``include_lost`` to include recoverable stale tracks and
        ``include_tentative`` to include tracks that have not yet been confirmed.
        Deleted tracks are never returned.
        """

        selected = []
        for track in self._tracks:
            if track.status == TrackStatus.DELETED:
                continue
            if track.status == TrackStatus.TENTATIVE and not include_tentative:
                continue
            if track.status == TrackStatus.LOST and not include_lost:
                continue
            if (
                track.status == TrackStatus.CONFIRMED
                and track.time_since_update > 0
                and not include_lost
            ):
                continue
            selected.append(track.snapshot())
        return tuple(sorted(selected, key=lambda item: item.track_id))

    def update(self, detections: Sequence[Detection]) -> tuple[TrackSnapshot, ...]:
        """Advance the tracker by one frame and return currently visible tracks.

        Args:
            detections: Detections from one frame. Pass an empty sequence when
                no objects were detected in the frame.

        Returns:
            Confirmed tracks that were matched in this frame, sorted by ID.
            Tentative tracks are hidden until confirmed; lost tracks are
            available through :meth:`get_tracks` with ``include_lost=True``.
        """

        if isinstance(detections, (str, bytes)):
            raise TypeError("detections must be a sequence of Detection objects.")
        validated_detections = list(detections)
        for detection in validated_detections:
            validate_detection(detection)

        self.frame_count += 1
        # Keep list order stable: association indices map directly back to
        # this list and then to the original detection sequence.
        live_tracks = list(self._tracks)
        predicted_boxes = [track.predict() for track in live_tracks]
        detection_boxes = [
            (detection.x1, detection.y1, detection.x2, detection.y2)
            for detection in validated_detections
        ]

        matches, unmatched_track_indices, unmatched_detection_indices = self._associate(
            live_tracks,
            predicted_boxes,
            validated_detections,
            detection_boxes,
        )

        for track_index, detection_index in matches:
            live_tracks[track_index].update(validated_detections[detection_index])
        for track_index in unmatched_track_indices:
            live_tracks[track_index].mark_missed()
        for detection_index in unmatched_detection_indices:
            self._create_track(validated_detections[detection_index])

        self._tracks = [
            track for track in self._tracks if track.status != TrackStatus.DELETED
        ]
        return self.get_tracks()

    def _associate(
        self,
        tracks: list[Track],
        predicted_boxes: list[tuple[float, float, float, float]],
        detections: list[Detection],
        detection_boxes: list[tuple[float, float, float, float]],
    ) -> tuple[list[tuple[int, int]], tuple[int, ...], tuple[int, ...]]:
        """Associate globally or independently within each semantic class."""

        track_count = len(tracks)
        detection_count = len(detections)

        def associate_subset(
            local_track_indices: list[int],
            local_detection_indices: list[int],
        ) -> tuple[tuple[int, int], ...]:
            local_motion_distances = None
            association_kwargs: dict[str, object] = {}
            if self.motion_gating:
                local_motion_distances = np.asarray(
                    [
                        [
                            tracks[track_index].squared_mahalanobis_distance(
                                detections[detection_index]
                            )
                            for detection_index in local_detection_indices
                        ]
                        for track_index in local_track_indices
                    ],
                    dtype=np.float64,
                ).reshape(len(local_track_indices), len(local_detection_indices))
                association_kwargs = {
                    "motion_distance_matrix": local_motion_distances,
                    "mahalanobis_threshold": self.mahalanobis_threshold,
                }

            result = associate_detections_to_tracks(
                [predicted_boxes[index] for index in local_track_indices],
                [detection_boxes[index] for index in local_detection_indices],
                iou_threshold=self.iou_threshold,
                **association_kwargs,
            )
            return tuple(
                (local_track_indices[track_index], local_detection_indices[detection_index])
                for track_index, detection_index in result.matches
            )

        if not self.class_aware:
            matches = associate_subset(list(range(track_count)), list(range(detection_count)))
            matched_tracks = {track_index for track_index, _ in matches}
            matched_detections = {detection_index for _, detection_index in matches}
            unmatched_tracks = tuple(
                index for index in range(track_count) if index not in matched_tracks
            )
            unmatched_detections = tuple(
                index for index in range(detection_count) if index not in matched_detections
            )
            return list(matches), unmatched_tracks, unmatched_detections

        track_groups: dict[int, list[int]] = {}
        detection_groups: dict[int, list[int]] = {}
        for index, track in enumerate(tracks):
            track_groups.setdefault(track.label_id, []).append(index)
        for index, detection in enumerate(detections):
            detection_groups.setdefault(int(detection.label_id), []).append(index)

        matches_list: list[tuple[int, int]] = []
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        for label in sorted(set(track_groups) | set(detection_groups)):
            local_track_indices = track_groups.get(label, [])
            local_detection_indices = detection_groups.get(label, [])
            if not local_track_indices or not local_detection_indices:
                continue
            local_matches = associate_subset(local_track_indices, local_detection_indices)
            matches_list.extend(local_matches)
            matched_tracks.update(track_index for track_index, _ in local_matches)
            matched_detections.update(detection_index for _, detection_index in local_matches)

        matches_list.sort(key=lambda pair: pair[0])
        unmatched_tracks = tuple(
            index for index in range(track_count) if index not in matched_tracks
        )
        unmatched_detections = tuple(
            index for index in range(detection_count) if index not in matched_detections
        )
        return matches_list, unmatched_tracks, unmatched_detections

    def _create_track(self, detection: Detection) -> Track:
        """Allocate a never-before-used ID and create a tentative track."""

        track = Track(
            self._next_track_id,
            detection,
            min_hits=self.min_hits,
            max_age=self.max_age,
        )
        self._next_track_id += 1
        self._tracks.append(track)
        return track

    def reset(self, *, reset_ids: bool = True) -> None:
        """Clear all tracks and reset the frame counter.

        Set ``reset_ids=False`` when IDs must remain unique across multiple
        clips processed by the same manager instance.
        """

        if not isinstance(reset_ids, bool):
            raise TypeError("reset_ids must be a bool.")
        self._tracks.clear()
        self.frame_count = 0
        if reset_ids:
            self._next_track_id = 1
