"""SORT-style online multi-object tracker built from OmniTrack components."""

from __future__ import annotations

from collections.abc import Sequence

from omnitrack.detection.detector import Detection
from omnitrack.tracking.track import TrackSnapshot
from omnitrack.tracking.track_manager import TrackManager


class SortTracker:
    """Online SORT tracker using Kalman prediction and Hungarian IoU matching.

    The tracker composes OmniTrack's existing :class:`TrackManager`, which
    performs one prediction/association/update cycle per call to ``update``.
    Only confirmed tracks matched in the current frame are returned by
    default. Tentative and lost tracks can be inspected with ``get_tracks``.

    Args:
        iou_threshold: Minimum IoU for a valid track/detection assignment.
        max_age: Number of consecutive missed frames a confirmed track may
            survive before deletion. The underlying lifecycle removes a track
            when its missed-frame count becomes greater than this value.
        min_hits: Consecutive matched observations required for confirmation.
        class_aware: Prevent associations between different detector classes.

    Notes:
        This is an IoU-based SORT baseline. It does not use appearance/Re-ID
        features, camera-motion compensation, or ByteTrack's two-stage matching.
    """

    def __init__(
        self,
        *,
        iou_threshold: float = 0.30,
        max_age: int = 30,
        min_hits: int = 3,
        class_aware: bool = True,
    ) -> None:
        self._manager = TrackManager(
            iou_threshold=iou_threshold,
            max_age=max_age,
            min_hits=min_hits,
            class_aware=class_aware,
        )

    @property
    def frame_count(self) -> int:
        """Number of frames processed by this tracker instance."""

        return self._manager.frame_count

    @property
    def all_tracks(self) -> tuple[TrackSnapshot, ...]:
        """Snapshots of all non-deleted tracks, including tentative/lost."""

        return self._manager.all_tracks

    def update(self, detections: Sequence[Detection]) -> tuple[TrackSnapshot, ...]:
        """Process one frame of detections and return visible confirmed tracks."""

        return self._manager.update(detections)

    def get_tracks(
        self,
        *,
        include_tentative: bool = False,
        include_lost: bool = False,
    ) -> tuple[TrackSnapshot, ...]:
        """Inspect current tracks with optional tentative/lost states."""

        return self._manager.get_tracks(
            include_tentative=include_tentative,
            include_lost=include_lost,
        )

    def reset(self, *, reset_ids: bool = True) -> None:
        """Clear the current video state.

        By default IDs restart at one. Use ``reset_ids=False`` to maintain
        monotonic IDs when processing multiple clips as one logical stream.
        """

        self._manager.reset(reset_ids=reset_ids)
