import pytest

from omnitrack.detection.average_precision import average_precision_101


def test_perfect_detections_have_ap_one():
    result = average_precision_101(
        true_positives=[True, True],
        false_positives=[False, False],
        num_ground_truths=2,
    )

    assert result == pytest.approx(1.0)


def test_false_positive_before_true_positive():
    result = average_precision_101(
        true_positives=[False, True],
        false_positives=[True, False],
        num_ground_truths=1,
    )

    assert result == pytest.approx(0.5)


def test_no_predictions_have_zero_ap():
    result = average_precision_101(
        true_positives=[],
        false_positives=[],
        num_ground_truths=5,
    )

    assert result == 0.0


def test_no_ground_truth_has_zero_ap():
    result = average_precision_101(
        true_positives=[],
        false_positives=[],
        num_ground_truths=0,
    )

    assert result == 0.0


def test_unequal_tp_fp_lengths_raise_error():
    with pytest.raises(ValueError):
        average_precision_101(
            true_positives=[True],
            false_positives=[],
            num_ground_truths=1,
        )


def test_invalid_tp_fp_pair_raises_error():
    with pytest.raises(ValueError):
        average_precision_101(
            true_positives=[False],
            false_positives=[False],
            num_ground_truths=1,
        )