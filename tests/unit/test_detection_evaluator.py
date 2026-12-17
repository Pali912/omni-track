import pytest

from omnitrack.detection.detector import Detection
from omnitrack.detection.evaluator import (
    evaluate_mot17_pedestrian_ap,
)
from omnitrack.detection.mot_format import MOTAnnotation


def make_gt(
    class_id=1,
    mark=1,
    bbox=(0.0, 0.0, 10.0, 10.0),
    frame=1,
    identity_id=1,
):
    return MOTAnnotation(
        frame=frame,
        identity_id=identity_id,
        bbox=bbox,
        mark=mark,
        class_id=class_id,
        visibility=1.0,
    )


def make_prediction(
    confidence=0.9,
    label="person",
    bbox=(0.0, 0.0, 10.0, 10.0),
):
    return Detection(
        label_id=0,
        label=label,
        confidence=confidence,
        x1=bbox[0],
        y1=bbox[1],
        x2=bbox[2],
        y2=bbox[3],
    )


def test_perfect_pedestrian_detection():
    gt = {
        ("sequence_01", 1): [make_gt()],
    }

    predictions = {
        ("sequence_01", 1): [make_prediction()],
    }

    result = evaluate_mot17_pedestrian_ap(gt, predictions)

    assert result["ap50"] == pytest.approx(1.0)
    assert result["map50_95"] == pytest.approx(1.0)
    assert result["num_ground_truth_pedestrians"] == 1

    assert result["operating_point"]["true_positives"] == 1
    assert result["operating_point"]["false_positives"] == 0
    assert result["operating_point"]["false_negatives"] == 0


def test_high_confidence_false_positive_reduces_ap():
    gt = {
        ("sequence_01", 1): [make_gt()],
    }

    predictions = {
        ("sequence_01", 1): [
            make_prediction(
                confidence=0.95,
                bbox=(20.0, 20.0, 30.0, 30.0),
            ),
            make_prediction(
                confidence=0.80,
            ),
        ],
    }

    result = evaluate_mot17_pedestrian_ap(gt, predictions)

    assert result["ap50"] == pytest.approx(0.5)

    operating_point = result["operating_point"]

    assert operating_point["true_positives"] == 1
    assert operating_point["false_positives"] == 1
    assert operating_point["false_negatives"] == 0


def test_mot17_distractor_prediction_is_removed():
    gt = {
        ("sequence_01", 1): [
            make_gt(
                class_id=8,
                bbox=(0.0, 0.0, 10.0, 10.0),
            )
        ],
    }

    predictions = {
        ("sequence_01", 1): [make_prediction()],
    }

    result = evaluate_mot17_pedestrian_ap(gt, predictions)

    assert result["num_distractor_filtered_predictions"] == 1
    assert result["num_person_predictions_evaluated"] == 0
    assert result["ap50"] == 0.0


def test_non_person_predictions_are_not_evaluated():
    gt = {
        ("sequence_01", 1): [make_gt()],
    }

    predictions = {
        ("sequence_01", 1): [
            make_prediction(label="boat"),
        ],
    }

    result = evaluate_mot17_pedestrian_ap(gt, predictions)

    assert result["num_person_predictions_evaluated"] == 0
    assert result["ap50"] == 0.0

    assert result["operating_point"]["false_negatives"] == 1


def test_sequences_with_same_frame_number_are_separate():
    gt = {
        ("sequence_01", 1): [make_gt()],
        ("sequence_02", 1): [
            make_gt(identity_id=2),
        ],
    }

    predictions = {
        ("sequence_01", 1): [make_prediction()],
        ("sequence_02", 1): [make_prediction(confidence=0.8)],
    }

    result = evaluate_mot17_pedestrian_ap(gt, predictions)

    assert result["num_sequences"] == 2
    assert result["num_frames"] == 2
    assert result["num_ground_truth_pedestrians"] == 2
    assert result["ap50"] == pytest.approx(1.0)


def test_zero_marked_person_is_not_valid_ground_truth():
    gt = {
        ("sequence_01", 1): [
            make_gt(mark=0),
        ],
    }

    predictions = {
        ("sequence_01", 1): [make_prediction()],
    }

    result = evaluate_mot17_pedestrian_ap(gt, predictions)

    assert result["num_ground_truth_pedestrians"] == 0
    assert result["ap50"] == 0.0