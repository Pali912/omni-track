"""Unit tests for multi-track lifecycle management."""

import pytest

from omnitrack.detection.detector import Detection
from omnitrack.tracking.track import TrackStatus
from omnitrack.tracking.track_manager import TrackManager


def make_detection(
    x1: float = 10.0,
    y1: float = 10.0,
    x2: float = 30.0,
    y2: float = 50.0,
    *,
    confidence: float = 0.9,
    label: str = "person",
    label_id: int = 0,
) -> Detection:
    return Detection(
        label_id=label_id,
        label=label,
        confidence=confidence,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


def test_first_detection_creates_hidden_tentative_track() -> None:
    manager = TrackManager(min_hits=3)

    visible = manager.update([make_detection()])

    assert visible == ()
    assert len(manager.all_tracks) == 1
    assert manager.all_tracks[0].track_id == 1
    assert manager.all_tracks[0].status == TrackStatus.TENTATIVE


def test_track_is_returned_after_minimum_consecutive_hits() -> None:
    manager = TrackManager(min_hits=3)

    assert manager.update([make_detection()]) == ()
    assert manager.update([make_detection(x1=11, x2=31)]) == ()
    visible = manager.update([make_detection(x1=12, x2=32)])

    assert len(visible) == 1
    assert visible[0].track_id == 1
    assert visible[0].status == TrackStatus.CONFIRMED
    assert visible[0].hits == 3


def test_unmatched_tentative_track_is_deleted_and_id_is_not_reused() -> None:
    manager = TrackManager(min_hits=3)
    manager.update([make_detection()])

    manager.update([])
    assert manager.all_tracks == ()

    manager.update([make_detection(x1=100, x2=120)])
    assert manager.all_tracks[0].track_id == 2
    assert manager.next_track_id == 3


def test_matched_detection_preserves_track_id() -> None:
    manager = TrackManager(min_hits=1)
    first = manager.update([make_detection()])
    second = manager.update([make_detection(x1=11, x2=31, confidence=0.8)])

    assert first[0].track_id == second[0].track_id == 1
    assert second[0].hits == 2
    assert second[0].confidence == pytest.approx(0.8)


def test_confirmed_track_becomes_lost_when_detection_disappears() -> None:
    manager = TrackManager(min_hits=1, max_age=2)
    manager.update([make_detection()])

    assert manager.update([]) == ()
    assert manager.all_tracks[0].status == TrackStatus.LOST
    assert manager.all_tracks[0].time_since_update == 1


def test_lost_track_is_recovered_with_same_id() -> None:
    manager = TrackManager(min_hits=1, max_age=3)
    manager.update([make_detection()])
    manager.update([])

    visible = manager.update([make_detection(x1=11, x2=31)])

    assert len(visible) == 1
    assert visible[0].track_id == 1
    assert visible[0].status == TrackStatus.CONFIRMED
    assert visible[0].time_since_update == 0


def test_lost_track_is_removed_after_max_age() -> None:
    manager = TrackManager(min_hits=1, max_age=1)
    manager.update([make_detection()])

    manager.update([])
    assert len(manager.all_tracks) == 1
    assert manager.all_tracks[0].status == TrackStatus.LOST

    manager.update([])
    assert manager.all_tracks == ()


def test_lost_track_is_visible_only_when_requested() -> None:
    manager = TrackManager(min_hits=1, max_age=3)
    manager.update([make_detection()])
    manager.update([])

    assert manager.get_tracks() == ()
    lost = manager.get_tracks(include_lost=True)
    assert len(lost) == 1
    assert lost[0].status == TrackStatus.LOST


def test_new_detection_creates_second_track_while_first_is_matched() -> None:
    manager = TrackManager(min_hits=1)
    manager.update([make_detection()])

    visible = manager.update(
        [
            make_detection(x1=11, x2=31),
            make_detection(x1=100, x2=120),
        ]
    )

    assert [track.track_id for track in visible] == [1, 2]


def test_multiple_tracks_keep_distinct_ids() -> None:
    manager = TrackManager(min_hits=1)
    visible = manager.update(
        [
            make_detection(x1=10, x2=30),
            make_detection(x1=100, x2=120),
        ]
    )

    assert [track.track_id for track in visible] == [1, 2]


def test_class_aware_association_prevents_cross_class_identity_switch() -> None:
    manager = TrackManager(min_hits=1, class_aware=True)
    manager.update([make_detection(label="person", label_id=0)])

    visible = manager.update(
        [make_detection(label="car", label_id=2)]
    )

    assert [track.track_id for track in visible] == [2]
    assert visible[0].label == "car"
    assert manager.all_tracks[0].track_id == 1
    assert manager.all_tracks[0].status == TrackStatus.LOST


def test_class_agnostic_association_can_reuse_track_across_labels() -> None:
    manager = TrackManager(min_hits=1, class_aware=False)
    manager.update([make_detection(label="person", label_id=0)])

    visible = manager.update([make_detection(label="car", label_id=2)])

    assert len(visible) == 1
    assert visible[0].track_id == 1
    assert visible[0].label == "car"


def test_empty_frames_advance_frame_counter() -> None:
    manager = TrackManager()

    assert manager.update([]) == ()
    assert manager.update([]) == ()
    assert manager.frame_count == 2


def test_reset_clears_tracks_frame_count_and_ids_by_default() -> None:
    manager = TrackManager(min_hits=1)
    manager.update([make_detection()])
    manager.update([])

    manager.reset()

    assert manager.all_tracks == ()
    assert manager.frame_count == 0
    assert manager.next_track_id == 1
    assert manager.update([make_detection()])[0].track_id == 1


def test_reset_can_preserve_monotonic_ids() -> None:
    manager = TrackManager(min_hits=1)
    manager.update([make_detection()])
    manager.reset(reset_ids=False)

    visible = manager.update([make_detection()])
    assert visible[0].track_id == 2


def test_invalid_detection_type_raises() -> None:
    manager = TrackManager()

    with pytest.raises(TypeError, match="Detection"):
        manager.update([object()])  # type: ignore[list-item]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"iou_threshold": 0.0},
        {"iou_threshold": 1.1},
        {"max_age": -1},
        {"min_hits": 0},
        {"class_aware": 1},
    ],
)
def test_invalid_manager_configuration_raises(kwargs: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        TrackManager(**kwargs)  # type: ignore[arg-type]


def test_invalid_detection_confidence_raises_before_mutating_frame() -> None:
    manager = TrackManager()
    invalid = make_detection(confidence=float("nan"))

    with pytest.raises(ValueError, match="confidence"):
        manager.update([invalid])

    assert manager.frame_count == 0
    assert manager.all_tracks == ()


def test_output_is_sorted_by_track_id() -> None:
    manager = TrackManager(min_hits=1)
    visible = manager.update(
        [
            make_detection(x1=100, x2=120),
            make_detection(x1=10, x2=30),
        ]
    )

    assert [track.track_id for track in visible] == [1, 2]


def test_include_tentative_returns_unconfirmed_track() -> None:
    manager = TrackManager(min_hits=3)
    manager.update([make_detection()])

    tentative = manager.get_tracks(include_tentative=True)
    assert len(tentative) == 1
    assert tentative[0].status == TrackStatus.TENTATIVE
