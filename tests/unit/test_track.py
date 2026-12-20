"""Unit tests for single-track lifecycle behavior."""

from dataclasses import FrozenInstanceError

import pytest

from omnitrack.detection.detector import Detection
from omnitrack.tracking.track import Track, TrackStatus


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


def test_new_track_starts_tentative_with_first_hit() -> None:
    track = Track(1, make_detection(), min_hits=3)

    assert track.status == TrackStatus.TENTATIVE
    assert track.track_id == 1
    assert track.hits == 1
    assert track.hit_streak == 1
    assert track.age == 1
    assert track.time_since_update == 0


def test_min_hits_one_creates_confirmed_track() -> None:
    track = Track(1, make_detection(), min_hits=1)

    assert track.status == TrackStatus.CONFIRMED
    assert track.is_confirmed


def test_track_confirms_after_required_consecutive_hits() -> None:
    track = Track(1, make_detection(), min_hits=3)

    track.predict()
    track.update(make_detection(x1=11, x2=31))
    assert track.status == TrackStatus.TENTATIVE
    assert track.hit_streak == 2

    track.predict()
    track.update(make_detection(x1=12, x2=32))
    assert track.status == TrackStatus.CONFIRMED
    assert track.hit_streak == 3
    assert track.hits == 3


def test_tentative_track_is_deleted_on_first_miss() -> None:
    track = Track(1, make_detection(), min_hits=3)
    track.predict()

    assert track.mark_missed() == TrackStatus.DELETED
    assert track.is_deleted


def test_confirmed_track_becomes_lost_when_missed() -> None:
    track = Track(1, make_detection(), min_hits=1, max_age=3)
    track.predict()

    assert track.mark_missed() == TrackStatus.LOST
    assert track.status == TrackStatus.LOST
    assert track.time_since_update == 1
    assert track.hit_streak == 0


def test_lost_track_can_be_recovered() -> None:
    track = Track(1, make_detection(), min_hits=1, max_age=3)
    track.predict()
    track.mark_missed()

    track.predict()
    snapshot = track.update(make_detection(x1=11, x2=31))

    assert track.status == TrackStatus.CONFIRMED
    assert track.time_since_update == 0
    assert track.hit_streak == 1
    assert snapshot.status == TrackStatus.CONFIRMED


def test_lost_track_is_deleted_after_max_age_is_exceeded() -> None:
    track = Track(1, make_detection(), min_hits=1, max_age=1)

    track.predict()
    assert track.mark_missed() == TrackStatus.LOST

    track.predict()
    assert track.mark_missed() == TrackStatus.DELETED


def test_track_update_refreshes_detection_metadata() -> None:
    track = Track(1, make_detection(), min_hits=1)
    track.predict()
    track.update(
        make_detection(
            x1=12,
            x2=32,
            confidence=0.75,
            label="pedestrian",
            label_id=1,
        )
    )

    assert track.label == "pedestrian"
    assert track.label_id == 1
    assert track.confidence == pytest.approx(0.75)


def test_snapshot_is_immutable() -> None:
    snapshot = Track(1, make_detection(), min_hits=1).snapshot()

    with pytest.raises(FrozenInstanceError):
        snapshot.track_id = 2  # type: ignore[misc]


def test_deleted_track_cannot_be_predicted_or_updated() -> None:
    track = Track(1, make_detection(), min_hits=3)
    track.predict()
    track.mark_missed()

    with pytest.raises(RuntimeError, match="deleted"):
        track.predict()
    with pytest.raises(RuntimeError, match="deleted"):
        track.update(make_detection())


def test_mark_missed_requires_prior_prediction() -> None:
    track = Track(1, make_detection(), min_hits=1)

    with pytest.raises(RuntimeError, match="predicted"):
        track.mark_missed()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"track_id": 0},
        {"track_id": -1},
        {"min_hits": 0},
        {"max_age": -1},
    ],
)
def test_invalid_track_configuration_raises(kwargs: dict[str, int]) -> None:
    config = {"track_id": 1, "min_hits": 3, "max_age": 30}
    config.update(kwargs)

    with pytest.raises(ValueError):
        Track(
            config["track_id"],
            make_detection(),
            min_hits=config["min_hits"],
            max_age=config["max_age"],
        )


def test_invalid_detection_confidence_raises() -> None:
    with pytest.raises(ValueError, match="confidence"):
        Track(1, make_detection(confidence=1.5))


def test_invalid_detection_box_raises() -> None:
    with pytest.raises(ValueError, match="positive width"):
        Track(1, make_detection(x1=20, x2=20))


def test_track_cannot_be_predicted_twice_without_update_or_miss() -> None:
    track = Track(1, make_detection(), min_hits=1)
    track.predict()

    with pytest.raises(RuntimeError, match="already been predicted"):
        track.predict()


def test_track_cannot_be_updated_without_prediction() -> None:
    track = Track(1, make_detection(), min_hits=1)

    with pytest.raises(RuntimeError, match="predicted"):
        track.update(make_detection())


def test_track_cannot_be_marked_missed_twice_for_one_prediction() -> None:
    track = Track(1, make_detection(), min_hits=1)
    track.predict()
    track.mark_missed()

    with pytest.raises(RuntimeError, match="predicted"):
        track.mark_missed()
