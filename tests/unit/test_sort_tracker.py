"""Unit tests for the public SORT tracker wrapper."""

import pytest

from omnitrack.detection.detector import Detection
from omnitrack.tracking.sort_tracker import SortTracker
from omnitrack.tracking.track import TrackStatus


def person(x1: float, y1: float = 10.0, x2: float | None = None,
           y2: float = 90.0, confidence: float = 0.9,
           label_id: int = 1, label: str = "person") -> Detection:
    return Detection(
        label_id=label_id,
        label=label,
        confidence=confidence,
        x1=x1,
        y1=y1,
        x2=x2 if x2 is not None else x1 + 30.0,
        y2=y2,
    )


def test_tracker_confirms_track_after_required_hits() -> None:
    tracker = SortTracker(min_hits=2)
    assert tracker.update([person(10.0)]) == ()
    visible = tracker.update([person(11.0)])
    assert len(visible) == 1
    assert visible[0].track_id == 1
    assert visible[0].status == TrackStatus.CONFIRMED


def test_tracker_preserves_id_for_moving_detection() -> None:
    tracker = SortTracker(min_hits=1, iou_threshold=0.2)
    first = tracker.update([person(10.0)])[0]
    second = tracker.update([person(12.0)])[0]
    assert first.track_id == second.track_id == 1


def test_tracker_creates_distinct_ids_for_separate_objects() -> None:
    tracker = SortTracker(min_hits=1)
    visible = tracker.update([person(10.0), person(150.0)])
    assert [item.track_id for item in visible] == [1, 2]


def test_tracker_does_not_emit_lost_track_as_visible() -> None:
    tracker = SortTracker(min_hits=1, max_age=3)
    tracker.update([person(10.0)])
    assert tracker.update([]) == ()
    lost = tracker.get_tracks(include_lost=True)
    assert len(lost) == 1
    assert lost[0].status == TrackStatus.LOST


def test_tracker_recovers_lost_track_with_same_id() -> None:
    tracker = SortTracker(min_hits=1, max_age=3, iou_threshold=0.2)
    first = tracker.update([person(10.0)])[0]
    tracker.update([])
    recovered = tracker.update([person(11.0)])[0]
    assert recovered.track_id == first.track_id
    assert recovered.status == TrackStatus.CONFIRMED


def test_tracker_frame_count_advances_on_empty_frames() -> None:
    tracker = SortTracker()
    tracker.update([])
    tracker.update([])
    assert tracker.frame_count == 2


def test_tracker_reset_clears_state_and_resets_ids() -> None:
    tracker = SortTracker(min_hits=1)
    assert tracker.update([person(10.0)])[0].track_id == 1
    tracker.reset()
    assert tracker.frame_count == 0
    assert tracker.update([person(10.0)])[0].track_id == 1


def test_tracker_reset_can_preserve_monotonic_ids() -> None:
    tracker = SortTracker(min_hits=1)
    assert tracker.update([person(10.0)])[0].track_id == 1
    tracker.reset(reset_ids=False)
    assert tracker.update([person(10.0)])[0].track_id == 2


def test_class_aware_tracker_does_not_cross_match_labels() -> None:
    tracker = SortTracker(min_hits=1, class_aware=True)
    first = tracker.update([person(10.0, label_id=1)])[0]
    second = tracker.update([person(10.0, label_id=2)])[0]
    assert second.track_id != first.track_id


def test_class_agnostic_tracker_can_match_different_labels() -> None:
    tracker = SortTracker(min_hits=1, class_aware=False)
    first = tracker.update([person(10.0, label_id=1)])[0]
    second = tracker.update([person(10.0, label_id=2)])[0]
    assert second.track_id == first.track_id


def test_constructor_rejects_invalid_iou_threshold() -> None:
    with pytest.raises(ValueError):
        SortTracker(iou_threshold=0.0)


def test_constructor_rejects_invalid_age() -> None:
    with pytest.raises(ValueError):
        SortTracker(max_age=-1)


def test_constructor_rejects_invalid_min_hits() -> None:
    with pytest.raises(ValueError):
        SortTracker(min_hits=0)
