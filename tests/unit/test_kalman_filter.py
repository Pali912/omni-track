"""Unit tests for the NumPy-based Kalman bounding-box filter."""

import numpy as np
import pytest

from omnitrack.tracking.kalman_filter import KalmanBoxFilter


def _center_x(bbox: np.ndarray) -> float:
    return float((bbox[0] + bbox[2]) / 2.0)


def test_initial_state_reconstructs_input_box() -> None:
    bbox = (10.0, 20.0, 30.0, 60.0)
    kalman_filter = KalmanBoxFilter(bbox)

    assert np.allclose(kalman_filter.to_bbox(), bbox)
    assert kalman_filter.hits == 1
    assert kalman_filter.hit_streak == 1
    assert kalman_filter.age == 0
    assert kalman_filter.time_since_update == 0


def test_state_and_covariance_have_expected_dimensions() -> None:
    kalman_filter = KalmanBoxFilter((10.0, 20.0, 30.0, 60.0))

    assert kalman_filter.state.shape == (7,)
    assert kalman_filter.covariance.shape == (7, 7)
    assert kalman_filter.F.shape == (7, 7)
    assert kalman_filter.H.shape == (4, 7)


def test_predict_advances_lifecycle_and_returns_valid_box() -> None:
    kalman_filter = KalmanBoxFilter((10.0, 20.0, 30.0, 60.0))

    predicted = kalman_filter.predict()

    assert predicted.shape == (4,)
    assert np.isfinite(predicted).all()
    assert predicted[2] > predicted[0]
    assert predicted[3] > predicted[1]
    assert kalman_filter.age == 1
    assert kalman_filter.time_since_update == 1
    assert kalman_filter.hit_streak == 1


def test_update_moves_estimate_toward_new_measurement() -> None:
    kalman_filter = KalmanBoxFilter((10.0, 20.0, 30.0, 60.0))
    new_bbox = (12.0, 20.0, 32.0, 60.0)

    kalman_filter.predict()
    before_update = kalman_filter.to_bbox()
    after_update = kalman_filter.update(new_bbox)

    target_center = _center_x(np.asarray(new_bbox))
    assert abs(_center_x(after_update) - target_center) < abs(
        _center_x(before_update) - target_center
    )
    assert kalman_filter.time_since_update == 0
    assert kalman_filter.hits == 2
    assert kalman_filter.hit_streak == 2


def test_velocity_estimate_projects_motion_forward() -> None:
    first_bbox = (10.0, 20.0, 30.0, 60.0)
    second_bbox = (12.0, 20.0, 32.0, 60.0)
    kalman_filter = KalmanBoxFilter(first_bbox)

    kalman_filter.predict()
    kalman_filter.update(second_bbox)
    projected_bbox = kalman_filter.predict()

    assert _center_x(projected_bbox) > _center_x(np.asarray(second_bbox))


def test_hit_streak_resets_after_consecutive_unmatched_predictions() -> None:
    kalman_filter = KalmanBoxFilter((10.0, 20.0, 30.0, 60.0))

    kalman_filter.predict()
    kalman_filter.update((10.0, 20.0, 30.0, 60.0))
    assert kalman_filter.hit_streak == 2

    # A prediction immediately after an observation preserves the streak.
    kalman_filter.predict()
    assert kalman_filter.hit_streak == 2
    assert kalman_filter.time_since_update == 1

    # Another prediction without an intervening update breaks the streak.
    kalman_filter.predict()
    assert kalman_filter.hit_streak == 0
    assert kalman_filter.time_since_update == 2


def test_covariance_remains_symmetric_and_finite() -> None:
    kalman_filter = KalmanBoxFilter((10.0, 20.0, 30.0, 60.0))

    for frame_index in range(30):
        kalman_filter.predict()
        if frame_index % 2 == 0:
            shift = float(frame_index + 1)
            kalman_filter.update(
                (10.0 + shift, 20.0, 30.0 + shift, 60.0)
            )

    covariance = kalman_filter.covariance
    assert np.isfinite(covariance).all()
    assert np.allclose(covariance, covariance.T, atol=1e-10)
    assert np.linalg.eigvalsh(covariance).min() > -1e-7


def test_properties_return_copies() -> None:
    kalman_filter = KalmanBoxFilter((10.0, 20.0, 30.0, 60.0))

    state_copy = kalman_filter.state
    covariance_copy = kalman_filter.covariance
    state_copy[0] = -1000.0
    covariance_copy[0, 0] = -1000.0

    assert kalman_filter.state[0] != -1000.0
    assert kalman_filter.covariance[0, 0] != -1000.0


@pytest.mark.parametrize(
    "bbox",
    [
        (0.0, 0.0, 0.0, 10.0),
        (0.0, 0.0, 10.0, 0.0),
        (10.0, 0.0, 5.0, 10.0),
        (0.0, 10.0, 10.0, 5.0),
        (0.0, 0.0, float("nan"), 10.0),
        (0.0, 0.0, 10.0, float("inf")),
        (0.0, 0.0, 10.0),
        (0.0, 0.0, 10.0, 10.0, 20.0),
    ],
)
def test_invalid_initial_bbox_raises_value_error(
    bbox: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError):
        KalmanBoxFilter(bbox)


def test_invalid_update_bbox_raises_value_error() -> None:
    kalman_filter = KalmanBoxFilter((10.0, 20.0, 30.0, 60.0))

    with pytest.raises(ValueError):
        kalman_filter.update((0.0, 0.0, 0.0, 10.0))
