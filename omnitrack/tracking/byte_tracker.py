"""Two-stage ByteTrack-style association built on OmniTrack primitives.

The tracker first associates existing tracks with high-confidence detections,
then attempts to recover unmatched tracks using low-confidence detections.
Only unmatched high-confidence detections can create new tracks.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from omnitrack.detection.detector import Detection
from omnitrack.tracking.association import associate_detections_to_tracks
from omnitrack.tracking.track import (
    Track,
    TrackSnapshot,
    TrackStatus,
    validate_detection,
)


@dataclass(frozen=True)
class ByteTrackResult:
    """Immutable diagnostics returned after processing one frame.

    Match pairs contain ``(track_id, original_detection_index)``. Detection
    indices always refer to the sequence passed to :meth:`ByteTrack.update`.
    """

    tracks: tuple[TrackSnapshot, ...]
    high_matches: tuple[tuple[int, int], ...]
    low_matches: tuple[tuple[int, int], ...]
    unmatched_high_detection_indices: tuple[int, ...]
    unmatched_low_detection_indices: tuple[int, ...]
    unmatched_track_ids: tuple[int, ...]
    new_track_ids: tuple[int, ...]
    deleted_track_ids: tuple[int, ...]
    high_detection_indices: tuple[int, ...]
    low_detection_indices: tuple[int, ...]
    dropped_detection_indices: tuple[int, ...]


class ByteTrack:
    """ByteTrack-style tracker with high- and low-score association.

    Args:
        track_threshold: Scores at or above this value enter first-stage
            association.
        low_threshold: Scores in ``[low_threshold, track_threshold)`` enter
            second-stage recovery association. Lower-score detections are
            ignored.
        new_track_threshold: Minimum score for an unmatched high-score
            detection to create a new track.
        high_iou_threshold: Minimum IoU for first-stage association.
        low_iou_threshold: Minimum IoU for second-stage association.
        max_age: Number of missed frames a lost track may survive.
        min_hits: Consecutive matched observations required for confirmation.
        class_aware: Prevent associations across different detector classes.

    Notes:
        This is an OmniTrack ByteTrack-style implementation using the
        project's KalmanBoxFilter, Track lifecycle and Hungarian IoU matcher.
        It implements the core two-stage association strategy; it is not a
        claim of bit-for-bit equivalence to a particular upstream ByteTrack
        implementation. Hyperparameters require validation on a held-out set.
    """

    def __init__(
        self,
        *,
        track_threshold: float = 0.50,
        low_threshold: float = 0.10,
        new_track_threshold: float = 0.60,
        high_iou_threshold: float = 0.20,
        low_iou_threshold: float = 0.10,
        max_age: int = 30,
        min_hits: int = 3,
        class_aware: bool = True,
    ) -> None:
        self._validate_threshold("low_threshold", low_threshold, allow_zero=True)
        self._validate_threshold("track_threshold", track_threshold, allow_zero=False)
        self._validate_threshold("new_track_threshold", new_track_threshold, allow_zero=True)
        self._validate_threshold("high_iou_threshold", high_iou_threshold, allow_zero=False)
        self._validate_threshold("low_iou_threshold", low_iou_threshold, allow_zero=False)

        if low_threshold >= track_threshold:
            raise ValueError("low_threshold must be lower than track_threshold.")
        if new_track_threshold < track_threshold:
            raise ValueError("new_track_threshold must be >= track_threshold.")
        if isinstance(max_age, bool) or not isinstance(max_age, int) or max_age < 0:
            raise ValueError("max_age must be a non-negative integer.")
        if isinstance(min_hits, bool) or not isinstance(min_hits, int) or min_hits < 1:
            raise ValueError("min_hits must be a positive integer.")
        if not isinstance(class_aware, bool):
            raise TypeError("class_aware must be a bool.")

        self.track_threshold = float(track_threshold)
        self.low_threshold = float(low_threshold)
        self.new_track_threshold = float(new_track_threshold)
        self.high_iou_threshold = float(high_iou_threshold)
        self.low_iou_threshold = float(low_iou_threshold)
        self.max_age = max_age
        self.min_hits = min_hits
        self.class_aware = class_aware

        self._tracks: list[Track] = []
        self._next_track_id = 1
        self.frame_count = 0
        self.last_result: ByteTrackResult | None = None

    @staticmethod
    def _validate_threshold(name: str, value: float, *, allow_zero: bool) -> None:
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite number in [0, 1].") from exc
        lower_ok = numeric >= 0.0 if allow_zero else numeric > 0.0
        if not math.isfinite(numeric) or not lower_ok or numeric > 1.0:
            interval = "[0, 1]" if allow_zero else "(0, 1]"
            raise ValueError(f"{name} must be finite and in {interval}.")

    @property
    def next_track_id(self) -> int:
        """ID that will be assigned to the next new track."""

        return self._next_track_id

    @property
    def all_tracks(self) -> tuple[TrackSnapshot, ...]:
        """Snapshots of all non-deleted tracks, including tentative/lost."""

        return tuple(track.snapshot() for track in self._tracks)

    def get_tracks(
        self,
        *,
        include_tentative: bool = False,
        include_lost: bool = False,
    ) -> tuple[TrackSnapshot, ...]:
        """Return selected track snapshots sorted by track ID."""

        selected: list[TrackSnapshot] = []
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

    def update(self, detections: Sequence[Detection]) -> ByteTrackResult:
        """Advance one frame and perform two-stage detection association."""

        if isinstance(detections, (str, bytes)):
            raise TypeError("detections must be a sequence of Detection objects.")
        frame_detections = list(detections)
        for detection in frame_detections:
            validate_detection(detection)

        indexed_high = [
            index
            for index, detection in enumerate(frame_detections)
            if detection.confidence >= self.track_threshold
        ]
        indexed_low = [
            index
            for index, detection in enumerate(frame_detections)
            if self.low_threshold <= detection.confidence < self.track_threshold
        ]
        indexed_dropped = [
            index
            for index, detection in enumerate(frame_detections)
            if detection.confidence < self.low_threshold
        ]

        self.frame_count += 1
        live_tracks = list(self._tracks)
        statuses_before = [track.status for track in live_tracks]
        predicted_boxes = [track.predict() for track in live_tracks]

        high_matches, unmatched_tracks_after_high, unmatched_high = self._associate_indices(
            live_tracks,
            predicted_boxes,
            frame_detections,
            tuple(range(len(live_tracks))),
            tuple(indexed_high),
            self.high_iou_threshold,
        )

        # ByteTrack's second stage is intended to recover currently tracked
        # objects, not stale lost tracks or tentative identities.
        low_candidate_tracks = tuple(
            track_index
            for track_index in unmatched_tracks_after_high
            if statuses_before[track_index] == TrackStatus.CONFIRMED
        )
        low_matches, _, unmatched_low = self._associate_indices(
            live_tracks,
            predicted_boxes,
            frame_detections,
            low_candidate_tracks,
            tuple(indexed_low),
            self.low_iou_threshold,
        )

        for track_index, detection_index in high_matches + low_matches:
            live_tracks[track_index].update(frame_detections[detection_index])

        matched_track_indices = {
            track_index for track_index, _ in high_matches + low_matches
        }
        unmatched_track_indices = tuple(
            index for index in range(len(live_tracks)) if index not in matched_track_indices
        )

        deleted_ids: list[int] = []
        for track_index in unmatched_track_indices:
            track = live_tracks[track_index]
            previous_status = track.status
            track.mark_missed()
            if track.status == TrackStatus.DELETED and previous_status != TrackStatus.DELETED:
                deleted_ids.append(track.track_id)

        # Only high-score detections may instantiate identities. Low-score
        # detections are used exclusively to recover an existing track.
        new_track_ids: list[int] = []
        for detection_index in unmatched_high:
            detection = frame_detections[detection_index]
            if detection.confidence >= self.new_track_threshold:
                track = Track(
                    self._next_track_id,
                    detection,
                    min_hits=self.min_hits,
                    max_age=self.max_age,
                )
                self._next_track_id += 1
                self._tracks.append(track)
                new_track_ids.append(track.track_id)

        self._tracks = [
            track for track in self._tracks if track.status != TrackStatus.DELETED
        ]
        visible_tracks = self.get_tracks()

        high_pairs = tuple(
            (live_tracks[track_index].track_id, detection_index)
            for track_index, detection_index in high_matches
        )
        low_pairs = tuple(
            (live_tracks[track_index].track_id, detection_index)
            for track_index, detection_index in low_matches
        )
        unmatched_track_ids = tuple(
            live_tracks[index].track_id for index in unmatched_track_indices
        )

        result = ByteTrackResult(
            tracks=visible_tracks,
            high_matches=high_pairs,
            low_matches=low_pairs,
            unmatched_high_detection_indices=tuple(unmatched_high),
            unmatched_low_detection_indices=tuple(unmatched_low),
            unmatched_track_ids=unmatched_track_ids,
            new_track_ids=tuple(new_track_ids),
            deleted_track_ids=tuple(sorted(deleted_ids)),
            high_detection_indices=tuple(indexed_high),
            low_detection_indices=tuple(indexed_low),
            dropped_detection_indices=tuple(indexed_dropped),
        )
        self.last_result = result
        return result

    def _associate_indices(
        self,
        tracks: list[Track],
        predicted_boxes: list[tuple[float, float, float, float]],
        detections: list[Detection],
        track_indices: tuple[int, ...],
        detection_indices: tuple[int, ...],
        iou_threshold: float,
    ) -> tuple[
        tuple[tuple[int, int], ...],
        tuple[int, ...],
        tuple[int, ...],
    ]:
        """Associate selected global indices, optionally by semantic class."""

        if not track_indices or not detection_indices:
            return (), track_indices, detection_indices

        if not self.class_aware:
            result = associate_detections_to_tracks(
                [predicted_boxes[index] for index in track_indices],
                [self._detection_box(detections[index]) for index in detection_indices],
                iou_threshold=iou_threshold,
            )
            matches = tuple(
                (track_indices[local_track], detection_indices[local_detection])
                for local_track, local_detection in result.matches
            )
            unmatched_tracks = tuple(
                track_indices[index] for index in result.unmatched_track_indices
            )
            unmatched_detections = tuple(
                detection_indices[index] for index in result.unmatched_detection_indices
            )
            return matches, unmatched_tracks, unmatched_detections

        track_groups: dict[int, list[int]] = {}
        detection_groups: dict[int, list[int]] = {}
        for track_index in track_indices:
            track_groups.setdefault(tracks[track_index].label_id, []).append(track_index)
        for detection_index in detection_indices:
            detection_groups.setdefault(
                int(detections[detection_index].label_id), []
            ).append(detection_index)

        matches: list[tuple[int, int]] = []
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        for label_id in sorted(set(track_groups) | set(detection_groups)):
            local_tracks = track_groups.get(label_id, [])
            local_detections = detection_groups.get(label_id, [])
            if not local_tracks or not local_detections:
                continue
            result = associate_detections_to_tracks(
                [predicted_boxes[index] for index in local_tracks],
                [self._detection_box(detections[index]) for index in local_detections],
                iou_threshold=iou_threshold,
            )
            for local_track, local_detection in result.matches:
                track_index = local_tracks[local_track]
                detection_index = local_detections[local_detection]
                matches.append((track_index, detection_index))
                matched_tracks.add(track_index)
                matched_detections.add(detection_index)

        matches.sort(key=lambda pair: pair[0])
        unmatched_tracks = tuple(index for index in track_indices if index not in matched_tracks)
        unmatched_detections = tuple(
            index for index in detection_indices if index not in matched_detections
        )
        return tuple(matches), unmatched_tracks, unmatched_detections

    @staticmethod
    def _detection_box(detection: Detection) -> tuple[float, float, float, float]:
        return detection.x1, detection.y1, detection.x2, detection.y2

    def reset(self, *, reset_ids: bool = True) -> None:
        """Clear tracker state and optionally reset the track-ID counter."""

        if not isinstance(reset_ids, bool):
            raise TypeError("reset_ids must be a bool.")
        self._tracks.clear()
        self.frame_count = 0
        self.last_result = None
        if reset_ids:
            self._next_track_id = 1
