import pytest

from omnitrack.detection.metrics import calculate_iou


def test_identical_boxes_have_iou_one():
    box = (0.0, 0.0, 10.0, 10.0)

    assert calculate_iou(box, box) == pytest.approx(1.0)


def test_non_overlapping_boxes_have_zero_iou():
    box_a = (0.0, 0.0, 10.0, 10.0)
    box_b = (20.0, 20.0, 30.0, 30.0)

    assert calculate_iou(box_a, box_b) == 0.0


def test_partial_overlap():
    box_a = (0.0, 0.0, 10.0, 10.0)
    box_b = (5.0, 5.0, 15.0, 15.0)

    expected_iou = 25.0 / 175.0

    assert calculate_iou(box_a, box_b) == pytest.approx(
        expected_iou
    )


def test_invalid_box_raises_error():
    with pytest.raises(ValueError):
        calculate_iou(
            (10.0, 10.0, 0.0, 0.0),
            (0.0, 0.0, 10.0, 10.0),
        )