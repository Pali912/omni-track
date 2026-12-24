"""Unit tests for threshold-aware Hungarian track/detection assignment."""

import pytest

import omnitrack.tracking.association as association
from omnitrack.tracking.association import associate_detections_to_tracks


def test_identical_track_and_detection_boxes_match() -> None:
    result = associate_detections_to_tracks(
        track_boxes=[(0, 0, 10, 10)],
        detection_boxes=[(0, 0, 10, 10)],
    )

    assert result.matches == ((0, 0),)
    assert result.unmatched_track_indices == ()
    assert result.unmatched_detection_indices == ()
    assert result.iou_matrix.shape == (1, 1)
    assert result.iou_matrix[0, 0] == pytest.approx(1.0)


def test_non_overlapping_boxes_remain_unmatched() -> None:
    result = associate_detections_to_tracks(
        track_boxes=[(0, 0, 10, 10)],
        detection_boxes=[(20, 20, 30, 30)],
        iou_threshold=0.3,
    )

    assert result.matches == ()
    assert result.unmatched_track_indices == (0,)
    assert result.unmatched_detection_indices == (0,)
    assert result.iou_matrix[0, 0] == pytest.approx(0.0)


def test_pairs_below_iou_threshold_are_rejected() -> None:
    result = associate_detections_to_tracks(
        track_boxes=[(0, 0, 10, 10)],
        detection_boxes=[(5, 0, 15, 10)],
        iou_threshold=0.5,
    )

    assert result.iou_matrix[0, 0] == pytest.approx(1.0 / 3.0)
    assert result.matches == ()
    assert result.unmatched_track_indices == (0,)
    assert result.unmatched_detection_indices == (0,)


def test_one_track_can_match_only_one_detection() -> None:
    result = associate_detections_to_tracks(
        track_boxes=[(0, 0, 10, 10)],
        detection_boxes=[(0, 0, 10, 10), (1, 1, 11, 11)],
        iou_threshold=0.3,
    )

    assert len(result.matches) == 1
    assert result.matches[0][0] == 0
    assert result.unmatched_track_indices == ()
    assert len(result.unmatched_detection_indices) == 1


def test_one_detection_can_match_only_one_track() -> None:
    result = associate_detections_to_tracks(
        track_boxes=[(0, 0, 10, 10), (1, 1, 11, 11)],
        detection_boxes=[(0, 0, 10, 10)],
        iou_threshold=0.3,
    )

    assert len(result.matches) == 1
    assert result.matches[0][1] == 0
    assert len(result.unmatched_track_indices) == 1
    assert result.unmatched_detection_indices == ()


def test_empty_tracks_returns_all_detections_unmatched() -> None:
    result = associate_detections_to_tracks(
        track_boxes=[],
        detection_boxes=[(0, 0, 10, 10), (20, 20, 30, 30)],
    )

    assert result.matches == ()
    assert result.unmatched_track_indices == ()
    assert result.unmatched_detection_indices == (0, 1)
    assert result.iou_matrix.shape == (0, 2)


def test_empty_detections_returns_all_tracks_unmatched() -> None:
    result = associate_detections_to_tracks(
        track_boxes=[(0, 0, 10, 10), (20, 20, 30, 30)],
        detection_boxes=[],
    )

    assert result.matches == ()
    assert result.unmatched_track_indices == (0, 1)
    assert result.unmatched_detection_indices == ()
    assert result.iou_matrix.shape == (2, 0)


def test_both_inputs_empty() -> None:
    result = associate_detections_to_tracks([], [])

    assert result.matches == ()
    assert result.unmatched_track_indices == ()
    assert result.unmatched_detection_indices == ()
    assert result.iou_matrix.shape == (0, 0)


def test_hungarian_assignment_finds_global_optimum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The diagonal is the greedy choice for track 0, but the off-diagonal
    # assignment has the larger global IoU sum: 0.80 + 0.85 > 0.90 + 0.10.
    iou_values = {
        (0.0, 100.0): 0.90,
        (0.0, 200.0): 0.80,
        (20.0, 100.0): 0.85,
        (20.0, 200.0): 0.10,
    }

    def fake_iou(track_box: tuple[float, ...], det_box: tuple[float, ...]) -> float:
        return iou_values[(track_box[0], det_box[0])]

    monkeypatch.setattr(association, "calculate_iou", fake_iou)

    result = associate_detections_to_tracks(
        track_boxes=[(0, 0, 10, 10), (20, 0, 30, 10)],
        detection_boxes=[(100, 0, 110, 10), (200, 0, 210, 10)],
        iou_threshold=0.3,
    )

    assert result.matches == ((0, 1), (1, 0))


def test_assignment_maximizes_valid_match_count_before_iou(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A raw maximum-sum assignment would select 0.99 + 0.29, leaving one
    # valid match after thresholding. The threshold-aware solver selects
    # 0.50 + 0.50 and therefore returns two valid matches.
    iou_values = {
        (0.0, 100.0): 0.99,
        (0.0, 200.0): 0.50,
        (20.0, 100.0): 0.50,
        (20.0, 200.0): 0.29,
    }

    def fake_iou(track_box: tuple[float, ...], det_box: tuple[float, ...]) -> float:
        return iou_values[(track_box[0], det_box[0])]

    monkeypatch.setattr(association, "calculate_iou", fake_iou)

    result = associate_detections_to_tracks(
        track_boxes=[(0, 0, 10, 10), (20, 0, 30, 10)],
        detection_boxes=[(100, 0, 110, 10), (200, 0, 210, 10)],
        iou_threshold=0.3,
    )

    assert result.matches == ((0, 1), (1, 0))
    assert result.unmatched_track_indices == ()
    assert result.unmatched_detection_indices == ()


def test_multiple_matches_are_sorted_by_track_index() -> None:
    result = associate_detections_to_tracks(
        track_boxes=[(20, 0, 30, 10), (0, 0, 10, 10)],
        detection_boxes=[(0, 0, 10, 10), (20, 0, 30, 10)],
    )

    assert result.matches == ((0, 1), (1, 0))


def test_iou_matrix_is_read_only() -> None:
    result = associate_detections_to_tracks(
        track_boxes=[(0, 0, 10, 10)],
        detection_boxes=[(0, 0, 10, 10)],
    )

    with pytest.raises(ValueError):
        result.iou_matrix[0, 0] = 0.0


@pytest.mark.parametrize("threshold", [0.0, -0.1, 1.1, float("nan"), float("inf")])
def test_invalid_iou_threshold_raises_value_error(threshold: float) -> None:
    with pytest.raises(ValueError, match="IoU threshold"):
        associate_detections_to_tracks(
            track_boxes=[(0, 0, 10, 10)],
            detection_boxes=[(0, 0, 10, 10)],
            iou_threshold=threshold,
        )


@pytest.mark.parametrize(
    "boxes",
    [
        [(0, 0, 10)],
        [(0, 0, 10, 10, 20)],
        [(0, 0, 0, 10)],
        [(0, 0, 10, 0)],
        [(0, 0, float("nan"), 10)],
        [(0, 0, float("inf"), 10)],
        [[0, 0, 10, 10], [0, 0, 10]],
    ],
)
def test_invalid_track_boxes_raise_value_error(boxes: list) -> None:
    with pytest.raises(ValueError):
        associate_detections_to_tracks(
            track_boxes=boxes,
            detection_boxes=[(0, 0, 10, 10)],
        )


@pytest.mark.parametrize(
    "boxes",
    [
        [(0, 0, 10)],
        [(0, 0, 10, 10, 20)],
        [(0, 0, 0, 10)],
        [(0, 0, 10, 0)],
        [(0, 0, float("nan"), 10)],
        [(0, 0, float("inf"), 10)],
        [[0, 0, 10, 10], [0, 0, 10]],
    ],
)
def test_invalid_detection_boxes_raise_value_error(boxes: list) -> None:
    with pytest.raises(ValueError):
        associate_detections_to_tracks(
            track_boxes=[(0, 0, 10, 10)],
            detection_boxes=boxes,
        )
