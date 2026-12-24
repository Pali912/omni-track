"""Unit tests for Kalman motion-gated Hungarian association (MOT-015)."""

from __future__ import annotations

import numpy as np
import pytest

from omnitrack.detection.detector import Detection
from omnitrack.tracking.association import (
    MAHALANOBIS_GATE_95,
    MAHALANOBIS_GATE_99,
    associate_detections_to_tracks,
)
from omnitrack.tracking.kalman_filter import KalmanBoxFilter
from omnitrack.tracking.track import TrackStatus
from omnitrack.tracking.track_manager import TrackManager


def _detection(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    label_id: int = 1,
) -> Detection:
    return Detection(
        label_id=label_id,
        label="person" if label_id == 1 else "vehicle",
        confidence=0.95,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


def test_chi_square_gate_constants_are_two_dimensional_critical_values() -> None:
    assert MAHALANOBIS_GATE_95 == pytest.approx(5.991)
    assert MAHALANOBIS_GATE_99 == pytest.approx(9.210)
    assert MAHALANOBIS_GATE_99 > MAHALANOBIS_GATE_95


def test_mahalanobis_distance_is_zero_for_predicted_box() -> None:
    kalman_filter = KalmanBoxFilter((10.0, 20.0, 30.0, 60.0))
    predicted_box = kalman_filter.predict()

    distance = kalman_filter.squared_mahalanobis_distance(predicted_box)

    assert distance == pytest.approx(0.0, abs=1e-10)


def test_mahalanobis_distance_increases_with_center_displacement() -> None:
    kalman_filter = KalmanBoxFilter((10.0, 20.0, 110.0, 120.0))
    predicted_box = kalman_filter.predict()
    near_box = predicted_box + np.array([2.0, 0.0, 2.0, 0.0])
    far_box = predicted_box + np.array([30.0, 0.0, 30.0, 0.0])

    near_distance = kalman_filter.squared_mahalanobis_distance(near_box)
    far_distance = kalman_filter.squared_mahalanobis_distance(far_box)

    assert near_distance < far_distance


def test_position_only_distance_ignores_box_shape_change_at_same_center() -> None:
    kalman_filter = KalmanBoxFilter((10.0, 10.0, 30.0, 50.0))
    predicted_box = kalman_filter.predict()
    center_x = (predicted_box[0] + predicted_box[2]) / 2.0
    center_y = (predicted_box[1] + predicted_box[3]) / 2.0
    shape_changed_box = np.array(
        [center_x - 20.0, center_y - 40.0, center_x + 20.0, center_y + 40.0]
    )

    position_distance = kalman_filter.squared_mahalanobis_distance(
        shape_changed_box,
        position_only=True,
    )
    full_distance = kalman_filter.squared_mahalanobis_distance(
        shape_changed_box,
        position_only=False,
    )

    assert position_distance == pytest.approx(0.0, abs=1e-10)
    assert full_distance > position_distance


def test_mahalanobis_query_does_not_mutate_filter_state_or_covariance() -> None:
    kalman_filter = KalmanBoxFilter((0.0, 0.0, 20.0, 40.0))
    kalman_filter.predict()
    state_before = kalman_filter.state
    covariance_before = kalman_filter.covariance

    kalman_filter.squared_mahalanobis_distance((1.0, 0.0, 21.0, 40.0))

    assert np.array_equal(kalman_filter.state, state_before)
    assert np.array_equal(kalman_filter.covariance, covariance_before)


def test_mahalanobis_query_rejects_invalid_position_only_argument() -> None:
    kalman_filter = KalmanBoxFilter((0.0, 0.0, 20.0, 40.0))
    kalman_filter.predict()

    with pytest.raises(TypeError, match="position_only"):
        kalman_filter.squared_mahalanobis_distance(
            (0.0, 0.0, 20.0, 40.0),
            position_only=1,  # type: ignore[arg-type]
        )


def test_invalid_bbox_is_rejected_by_mahalanobis_query() -> None:
    kalman_filter = KalmanBoxFilter((0.0, 0.0, 20.0, 40.0))
    kalman_filter.predict()

    with pytest.raises(ValueError, match="positive width"):
        kalman_filter.squared_mahalanobis_distance((0.0, 0.0, 0.0, 40.0))


def test_motion_gate_rejects_high_distance_pair_even_when_iou_is_valid() -> None:
    result = associate_detections_to_tracks(
        track_boxes=[(0.0, 0.0, 100.0, 100.0)],
        detection_boxes=[(30.0, 0.0, 130.0, 100.0)],
        iou_threshold=0.30,
        motion_distance_matrix=[[8.0]],
        mahalanobis_threshold=MAHALANOBIS_GATE_95,
    )

    assert result.iou_matrix[0, 0] > 0.30
    assert result.matches == ()
    assert result.unmatched_track_indices == (0,)
    assert result.unmatched_detection_indices == (0,)


def test_motion_gate_accepts_pair_within_both_iou_and_motion_thresholds() -> None:
    result = associate_detections_to_tracks(
        track_boxes=[(0.0, 0.0, 100.0, 100.0)],
        detection_boxes=[(5.0, 0.0, 105.0, 100.0)],
        iou_threshold=0.30,
        motion_distance_matrix=[[2.0]],
        mahalanobis_threshold=MAHALANOBIS_GATE_95,
    )

    assert result.matches == ((0, 0),)
    assert result.unmatched_track_indices == ()
    assert result.unmatched_detection_indices == ()


def test_motion_gating_is_optional_and_iou_only_behavior_is_preserved() -> None:
    result = associate_detections_to_tracks(
        track_boxes=[(0.0, 0.0, 100.0, 100.0)],
        detection_boxes=[(30.0, 0.0, 130.0, 100.0)],
        iou_threshold=0.30,
    )

    assert result.matches == ((0, 0),)


def test_motion_gating_preserves_maximum_valid_match_cardinality() -> None:
    result = associate_detections_to_tracks(
        track_boxes=[(0.0, 0.0, 10.0, 10.0), (20.0, 0.0, 30.0, 10.0)],
        detection_boxes=[(0.0, 0.0, 10.0, 10.0), (20.0, 0.0, 30.0, 10.0)],
        iou_threshold=0.30,
        motion_distance_matrix=[[1.0, 7.0], [2.0, 1.0]],
        mahalanobis_threshold=MAHALANOBIS_GATE_95,
    )

    assert result.matches == ((0, 0), (1, 1))


@pytest.mark.parametrize(
    ("motion_distance_matrix", "mahalanobis_threshold"),
    [([[0.0]], None), (None, MAHALANOBIS_GATE_95)],
)
def test_motion_arguments_must_be_supplied_together(
    motion_distance_matrix: list[list[float]] | None,
    mahalanobis_threshold: float | None,
) -> None:
    with pytest.raises(ValueError, match="must be supplied together"):
        associate_detections_to_tracks(
            [(0.0, 0.0, 10.0, 10.0)],
            [(0.0, 0.0, 10.0, 10.0)],
            motion_distance_matrix=motion_distance_matrix,
            mahalanobis_threshold=mahalanobis_threshold,
        )


@pytest.mark.parametrize("threshold", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_mahalanobis_threshold_raises(threshold: float) -> None:
    with pytest.raises(ValueError, match="Mahalanobis threshold"):
        associate_detections_to_tracks(
            [(0.0, 0.0, 10.0, 10.0)],
            [(0.0, 0.0, 10.0, 10.0)],
            motion_distance_matrix=[[0.0]],
            mahalanobis_threshold=threshold,
        )


@pytest.mark.parametrize(
    "motion_distance_matrix",
    [
        [[0.0, 1.0]],
        [[float("nan")]],
        [[-0.1]],
    ],
)
def test_invalid_motion_distance_matrix_raises(
    motion_distance_matrix: list[list[float]],
) -> None:
    with pytest.raises(ValueError):
        associate_detections_to_tracks(
            [(0.0, 0.0, 10.0, 10.0)],
            [(0.0, 0.0, 10.0, 10.0)],
            motion_distance_matrix=motion_distance_matrix,
            mahalanobis_threshold=MAHALANOBIS_GATE_95,
        )


def test_track_manager_motion_gating_is_disabled_by_default() -> None:
    manager = TrackManager()

    assert manager.motion_gating is False
    assert manager.mahalanobis_threshold == pytest.approx(MAHALANOBIS_GATE_95)


def test_track_manager_motion_gate_rejects_inconsistent_detection() -> None:
    manager = TrackManager(
        iou_threshold=0.30,
        min_hits=1,
        motion_gating=True,
        mahalanobis_threshold=MAHALANOBIS_GATE_95,
    )
    initial_detection = _detection(0.0, 0.0, 100.0, 100.0)
    manager.update([initial_detection])
    for _ in range(8):
        manager.update([initial_detection])

    # This box still has IoU > 0.30 with the predicted track, but its center
    # displacement is implausible after the filter has observed a stable object.
    displaced_detection = _detection(30.0, 0.0, 130.0, 100.0)
    manager.update([displaced_detection])

    tracks = manager.all_tracks
    assert len(tracks) == 2
    assert tracks[0].track_id == 1
    assert tracks[0].status == TrackStatus.LOST
    assert tracks[1].track_id == 2
    assert tracks[1].status == TrackStatus.CONFIRMED


def test_track_manager_without_motion_gate_keeps_iou_match() -> None:
    manager = TrackManager(iou_threshold=0.30, min_hits=1, motion_gating=False)
    first = _detection(0.0, 0.0, 100.0, 100.0)
    manager.update([first])
    for _ in range(8):
        manager.update([first])

    manager.update([_detection(30.0, 0.0, 130.0, 100.0)])

    tracks = manager.all_tracks
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].status == TrackStatus.CONFIRMED


def test_track_manager_rejects_invalid_motion_configuration() -> None:
    with pytest.raises(TypeError, match="motion_gating"):
        TrackManager(motion_gating=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mahalanobis_threshold"):
        TrackManager(mahalanobis_threshold=0.0)
