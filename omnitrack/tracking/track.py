"""Individual object-track state and lifecycle transitions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from omnitrack.detection.detector import Detection
from omnitrack.tracking.kalman_filter import KalmanBoxFilter


class TrackStatus(StrEnum):
    """Lifecycle state of an object track."""

    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    DELETED = "deleted"


def validate_detection(detection: Detection) -> tuple[float, float, float, float]:
    """Validate a detection and return its ``xyxy`` box.

    Validation is deliberately performed at the tracking boundary so malformed
    detector output cannot corrupt a Kalman state or association matrix.
    """

    if not isinstance(detection, Detection):
        raise TypeError("Each detection must be an omnitrack Detection instance.")
    if not isinstance(detection.label, str) or not detection.label.strip():
        raise ValueError("Detection label must be a non-empty string.")
    if not math.isfinite(float(detection.confidence)):
        raise ValueError("Detection confidence must be finite.")
    if not 0.0 <= float(detection.confidence) <= 1.0:
        raise ValueError("Detection confidence must be in [0, 1].")

    coordinates = (
        float(detection.x1),
        float(detection.y1),
        float(detection.x2),
        float(detection.y2),
    )
    if not all(math.isfinite(value) for value in coordinates):
        raise ValueError("Detection bounding-box coordinates must be finite.")
    x1, y1, x2, y2 = coordinates
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Detection bounding box must have positive width and height.")
    if int(detection.label_id) < 0:
        raise ValueError("Detection label_id must be non-negative.")
    return coordinates


@dataclass(frozen=True)
class TrackSnapshot:
    """Immutable, serialization-friendly view of a track at one frame."""

    track_id: int
    label_id: int
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]
    status: TrackStatus
    age: int
    hits: int
    hit_streak: int
    time_since_update: int


class Track:
    """One tracked object backed by a constant-velocity Kalman filter.

    A newly created track is tentative unless ``min_hits`` is one. Tentative
    tracks are deleted on their first unmatched frame. Confirmed tracks become
    lost when unmatched and can be recovered by a later association. A lost
    track is deleted after its missed-frame count exceeds ``max_age``.
    """

    def __init__(
        self,
        track_id: int,
        detection: Detection,
        *,
        min_hits: int = 3,
        max_age: int = 30,
    ) -> None:
        if isinstance(track_id, bool) or not isinstance(track_id, int) or track_id < 1:
            raise ValueError("track_id must be a positive integer.")
        if isinstance(min_hits, bool) or not isinstance(min_hits, int) or min_hits < 1:
            raise ValueError("min_hits must be a positive integer.")
        if isinstance(max_age, bool) or not isinstance(max_age, int) or max_age < 0:
            raise ValueError("max_age must be a non-negative integer.")

        bbox = validate_detection(detection)
        self.track_id = track_id
        self.min_hits = min_hits
        self.max_age = max_age
        self.kalman_filter = KalmanBoxFilter(bbox)
        self.label_id = int(detection.label_id)
        self.label = detection.label
        self.confidence = float(detection.confidence)
        self.status = TrackStatus.CONFIRMED if min_hits == 1 else TrackStatus.TENTATIVE
        self._prediction_pending = False

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """Return the current estimated bounding box in ``xyxy`` format."""

        values = self.kalman_filter.to_bbox()
        return tuple(float(value) for value in values)

    @property
    def age(self) -> int:
        """Number of frames from track creation through the current frame."""

        return self.kalman_filter.age + 1

    @property
    def hits(self) -> int:
        """Total number of detections associated with this track."""

        return self.kalman_filter.hits

    @property
    def hit_streak(self) -> int:
        """Number of consecutive matched observations, if currently visible."""

        return self.kalman_filter.hit_streak

    @property
    def time_since_update(self) -> int:
        """Number of frames since the last associated detection."""

        return self.kalman_filter.time_since_update

    @property
    def is_confirmed(self) -> bool:
        """Whether the track has passed its confirmation requirement."""

        return self.status == TrackStatus.CONFIRMED

    @property
    def is_deleted(self) -> bool:
        """Whether the track has reached its terminal deleted state."""

        return self.status == TrackStatus.DELETED

    def squared_mahalanobis_distance(self, detection: Detection) -> float:
        """Return the predicted center's squared Mahalanobis distance to a detection.

        The track must have been predicted for the current frame before this
        method is called. The underlying Kalman query is read-only.
        """

        if self.is_deleted:
            raise RuntimeError("Cannot calculate motion distance for a deleted track.")
        if not self._prediction_pending:
            raise RuntimeError(
                "A track must be predicted before calculating motion distance."
            )
        bbox = validate_detection(detection)
        return self.kalman_filter.squared_mahalanobis_distance(bbox, position_only=True)

    def predict(self) -> tuple[float, float, float, float]:
        """Advance this track by one frame and return its predicted box."""

        if self.is_deleted:
            raise RuntimeError("Cannot predict a deleted track.")
        if self._prediction_pending:
            raise RuntimeError("Track has already been predicted for this update cycle.")
        values = self.kalman_filter.predict()
        self._prediction_pending = True
        return tuple(float(value) for value in values)

    def update(self, detection: Detection) -> TrackSnapshot:
        """Correct the Kalman estimate and apply confirmation/recovery logic."""

        if self.is_deleted:
            raise RuntimeError("Cannot update a deleted track.")
        if not self._prediction_pending:
            raise RuntimeError("A track must be predicted before it can be updated.")

        bbox = validate_detection(detection)
        self.kalman_filter.update(bbox)
        self._prediction_pending = False

        self.label_id = int(detection.label_id)
        self.label = detection.label
        self.confidence = float(detection.confidence)

        if self.status in {TrackStatus.TENTATIVE, TrackStatus.LOST}:
            if self.status == TrackStatus.LOST or self.hit_streak >= self.min_hits:
                self.status = TrackStatus.CONFIRMED
        return self.snapshot()

    def mark_missed(self) -> TrackStatus:
        """Apply lifecycle transitions after this frame had no match.

        ``predict`` must have been called once for the current frame before
        calling this method. Tentative tracks are discarded immediately;
        confirmed tracks become lost; lost tracks expire after ``max_age``.
        """

        if self.is_deleted:
            return self.status
        if not self._prediction_pending:
            raise RuntimeError("A track must be predicted before it can be marked missed.")

        self.kalman_filter.hit_streak = 0
        self._prediction_pending = False

        if self.status == TrackStatus.TENTATIVE:
            self.status = TrackStatus.DELETED
        elif self.time_since_update > self.max_age:
            self.status = TrackStatus.DELETED
        else:
            self.status = TrackStatus.LOST
        return self.status

    def snapshot(self) -> TrackSnapshot:
        """Create an immutable view of the current track state."""

        return TrackSnapshot(
            track_id=self.track_id,
            label_id=self.label_id,
            label=self.label,
            confidence=self.confidence,
            bbox=self.bbox,
            status=self.status,
            age=self.age,
            hits=self.hits,
            hit_streak=self.hit_streak,
            time_since_update=self.time_since_update,
        )
