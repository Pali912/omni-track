"""Tests for OmniTrack's two-stage ByteTrack-style tracker."""

import pytest

from omnitrack.detection.detector import Detection
from omnitrack.tracking.byte_tracker import ByteTrack
from omnitrack.tracking.track import TrackStatus


def det(x1=10.0, y1=10.0, x2=30.0, y2=60.0, score=0.9, label_id=0):
    return Detection(
        label_id=label_id,
        label="person" if label_id == 0 else "car",
        confidence=score,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


def test_high_confidence_detection_creates_tentative_track():
    tracker = ByteTrack(min_hits=2)
    result = tracker.update([det(score=0.9)])
    assert result.new_track_ids == (1,)
    assert result.tracks == ()
    assert tracker.all_tracks[0].status == TrackStatus.TENTATIVE


def test_high_confidence_track_confirms_after_consecutive_hits():
    tracker = ByteTrack(min_hits=2)
    tracker.update([det(score=0.9)])
    result = tracker.update([det(x1=11, x2=31, score=0.9)])
    assert len(result.tracks) == 1
    assert result.tracks[0].track_id == 1
    assert result.tracks[0].status == TrackStatus.CONFIRMED
    assert result.high_matches == ((1, 0),)


def test_low_confidence_detection_recovers_unmatched_confirmed_track():
    tracker = ByteTrack(min_hits=1)
    first = tracker.update([det(score=0.95)])
    assert first.tracks[0].track_id == 1

    second = tracker.update([det(x1=11, x2=31, score=0.25)])
    assert second.low_matches == ((1, 0),)
    assert second.high_matches == ()
    assert len(second.tracks) == 1
    assert second.tracks[0].track_id == 1
    assert second.tracks[0].status == TrackStatus.CONFIRMED


def test_low_confidence_detection_does_not_create_new_track():
    tracker = ByteTrack(min_hits=1)
    result = tracker.update([det(score=0.25)])
    assert result.new_track_ids == ()
    assert result.tracks == ()
    assert tracker.all_tracks == ()


def test_detection_below_low_threshold_is_dropped():
    tracker = ByteTrack(low_threshold=0.1, track_threshold=0.5)
    result = tracker.update([det(score=0.05)])
    assert result.dropped_detection_indices == (0,)
    assert result.low_detection_indices == ()
    assert result.high_detection_indices == ()


def test_unmatched_high_detection_creates_track_only_above_new_track_threshold():
    tracker = ByteTrack(track_threshold=0.5, new_track_threshold=0.7)
    result = tracker.update([det(score=0.6)])
    assert result.high_detection_indices == (0,)
    assert result.unmatched_high_detection_indices == (0,)
    assert result.new_track_ids == ()
    assert tracker.all_tracks == ()


def test_high_detection_at_new_track_threshold_creates_track():
    tracker = ByteTrack(track_threshold=0.5, new_track_threshold=0.7)
    result = tracker.update([det(score=0.7)])
    assert result.new_track_ids == (1,)


def test_lost_track_can_be_recovered_by_high_detection():
    tracker = ByteTrack(min_hits=1, max_age=3)
    tracker.update([det(score=0.95)])
    missed = tracker.update([])
    assert tracker.all_tracks[0].status == TrackStatus.LOST
    recovered = tracker.update([det(x1=11, x2=31, score=0.95)])
    assert recovered.high_matches == ((1, 0),)
    assert recovered.tracks[0].track_id == 1
    assert tracker.all_tracks[0].status == TrackStatus.CONFIRMED
    assert missed.tracks == ()


def test_lost_track_is_not_recovered_by_low_score_stage():
    tracker = ByteTrack(min_hits=1, max_age=3)
    tracker.update([det(score=0.95)])
    tracker.update([])
    result = tracker.update([det(score=0.25)])
    assert result.low_matches == ()
    assert tracker.all_tracks[0].status == TrackStatus.LOST


def test_low_score_association_only_uses_previously_confirmed_tracks():
    tracker = ByteTrack(min_hits=2)
    tracker.update([det(score=0.95)])
    result = tracker.update([det(score=0.25)])
    assert result.low_matches == ()
    assert tracker.all_tracks == ()


def test_new_track_is_not_created_from_low_detection_when_other_track_unmatched():
    tracker = ByteTrack(min_hits=1)
    tracker.update([det(score=0.95)])
    result = tracker.update([det(x1=200, x2=220, score=0.25)])
    assert result.new_track_ids == ()
    assert result.low_matches == ()
    assert len(tracker.all_tracks) == 1
    assert tracker.all_tracks[0].status == TrackStatus.LOST


def test_high_stage_prefers_high_confidence_category_and_reports_indices():
    tracker = ByteTrack(min_hits=1)
    result = tracker.update([
        det(score=0.8),
        det(x1=100, x2=120, score=0.3),
        det(x1=200, x2=220, score=0.05),
    ])
    assert result.high_detection_indices == (0,)
    assert result.low_detection_indices == (1,)
    assert result.dropped_detection_indices == (2,)


def test_low_stage_updates_existing_confirmed_track_and_preserves_id():
    tracker = ByteTrack(min_hits=1)
    tracker.update([det(score=0.9)])
    result = tracker.update([det(x1=12, x2=32, score=0.2)])
    assert result.low_matches == ((1, 0),)
    assert result.tracks[0].track_id == 1
    assert result.tracks[0].confidence == pytest.approx(0.2)


def test_unmatched_track_is_reported_and_becomes_lost():
    tracker = ByteTrack(min_hits=1)
    tracker.update([det(score=0.9)])
    result = tracker.update([])
    assert result.unmatched_track_ids == (1,)
    assert tracker.all_tracks[0].status == TrackStatus.LOST


def test_max_age_deletes_lost_track():
    tracker = ByteTrack(min_hits=1, max_age=1)
    tracker.update([det(score=0.9)])
    tracker.update([])
    result = tracker.update([])
    assert result.deleted_track_ids == (1,)
    assert tracker.all_tracks == ()


def test_class_aware_association_prevents_cross_class_matching():
    tracker = ByteTrack(min_hits=1, class_aware=True)
    tracker.update([det(score=0.9, label_id=0)])
    result = tracker.update([det(score=0.9, label_id=1)])
    assert result.high_matches == ()
    assert result.new_track_ids == (2,)


def test_class_agnostic_association_allows_cross_class_matching():
    tracker = ByteTrack(min_hits=1, class_aware=False)
    tracker.update([det(score=0.9, label_id=0)])
    result = tracker.update([det(score=0.9, label_id=1)])
    assert result.high_matches == ((1, 0),)
    assert result.new_track_ids == ()


def test_empty_frames_advance_counter_and_keep_lost_track():
    tracker = ByteTrack(min_hits=1, max_age=3)
    tracker.update([det(score=0.9)])
    tracker.update([])
    tracker.update([])
    assert tracker.frame_count == 3
    assert tracker.all_tracks[0].status == TrackStatus.LOST


def test_reset_clears_state_and_resets_ids():
    tracker = ByteTrack(min_hits=1)
    tracker.update([det(score=0.9)])
    tracker.reset()
    assert tracker.frame_count == 0
    assert tracker.all_tracks == ()
    assert tracker.next_track_id == 1
    assert tracker.last_result is None


def test_reset_can_preserve_monotonic_ids():
    tracker = ByteTrack(min_hits=1)
    tracker.update([det(score=0.9)])
    tracker.reset(reset_ids=False)
    result = tracker.update([det(score=0.9)])
    assert result.new_track_ids == (2,)


def test_invalid_threshold_order_is_rejected():
    with pytest.raises(ValueError, match="lower than"):
        ByteTrack(low_threshold=0.5, track_threshold=0.5)


def test_new_track_threshold_cannot_be_lower_than_track_threshold():
    with pytest.raises(ValueError, match="new_track_threshold"):
        ByteTrack(track_threshold=0.6, new_track_threshold=0.5)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_score_threshold_is_rejected(value):
    with pytest.raises(ValueError):
        ByteTrack(low_threshold=value)


@pytest.mark.parametrize("value", [0.0, -0.1, 1.1, float("nan"), float("inf")])
def test_invalid_high_iou_threshold_is_rejected(value):
    with pytest.raises(ValueError):
        ByteTrack(high_iou_threshold=value)


def test_invalid_max_age_is_rejected():
    with pytest.raises(ValueError):
        ByteTrack(max_age=-1)


def test_invalid_min_hits_is_rejected():
    with pytest.raises(ValueError):
        ByteTrack(min_hits=0)


def test_invalid_class_aware_type_is_rejected():
    with pytest.raises(TypeError):
        ByteTrack(class_aware=1)


def test_invalid_detection_does_not_advance_frame():
    tracker = ByteTrack()
    invalid = Detection(0, "person", 1.5, 10, 10, 30, 60)
    with pytest.raises(ValueError):
        tracker.update([invalid])
    assert tracker.frame_count == 0
