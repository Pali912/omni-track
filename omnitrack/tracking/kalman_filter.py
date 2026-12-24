"""Constant-velocity Kalman filter for axis-aligned bounding boxes.

The public bounding-box format is ``(x1, y1, x2, y2)``. Internally, the
filter uses the seven-dimensional SORT-style state

    [center_x, center_y, area, aspect_ratio, velocity_x, velocity_y,
     velocity_area]

and the four-dimensional observation

    [center_x, center_y, area, aspect_ratio].

One call to :meth:`predict` advances the state by one video frame. This
module implements the Kalman equations directly with NumPy; it does not
use FilterPy or another Kalman-filter package.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
_EPSILON = 1e-6


class KalmanBoxFilter:
    """Estimate a bounding box and its constant velocity over time.

    Args:
        bbox: Initial bounding box in ``(x1, y1, x2, y2)`` format.

    Notes:
        The initial box is treated as the first observation. ``hits`` and
        ``hit_streak`` therefore start at one. The lifecycle counters are
        provided for the tracker built in a later milestone; this class does
        not create, associate, or delete tracks itself.
    """

    STATE_DIM = 7
    OBSERVATION_DIM = 4
    POSITION_DIM = 2

    def __init__(self, bbox: Sequence[float] | NDArray[np.floating]) -> None:
        measurement = self._bbox_to_measurement(bbox)

        self.x: FloatArray = np.zeros((self.STATE_DIM, 1), dtype=np.float64)
        self.x[: self.OBSERVATION_DIM, 0] = measurement

        # Constant-velocity transition model with one-frame time steps.
        self.F: FloatArray = np.eye(self.STATE_DIM, dtype=np.float64)
        self.F[0, 4] = 1.0
        self.F[1, 5] = 1.0
        self.F[2, 6] = 1.0

        # Only position/shape components are directly observed.
        self.H: FloatArray = np.zeros((self.OBSERVATION_DIM, self.STATE_DIM), dtype=np.float64)
        self.H[: self.OBSERVATION_DIM, : self.OBSERVATION_DIM] = np.eye(
            self.OBSERVATION_DIM,
            dtype=np.float64,
        )

        # Initial uncertainty: velocity is much less certain than position.
        self.P: FloatArray = np.eye(self.STATE_DIM, dtype=np.float64)
        self.P[4:, 4:] *= 1000.0
        self.P *= 10.0

        # Measurement and process noise. These are conventional SORT-style
        # starting values; they should be tuned only through validation data.
        self.R: FloatArray = np.eye(self.OBSERVATION_DIM, dtype=np.float64)
        self.R[2:, 2:] *= 10.0

        self.Q: FloatArray = np.eye(self.STATE_DIM, dtype=np.float64)
        self.Q[-1, -1] *= 0.01
        self.Q[4:, 4:] *= 0.01

        # Basic lifecycle information for the future track manager.
        self.age = 0
        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1

    @staticmethod
    def _validate_bbox(
        bbox: Sequence[float] | NDArray[np.floating],
    ) -> FloatArray:
        """Validate and return an ``xyxy`` box as float64 values."""

        try:
            values = np.asarray(bbox, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("Bounding box must contain four numeric values.") from exc

        if values.shape != (4,):
            raise ValueError(
                "Bounding box must have shape (4,) in (x1, y1, x2, y2) format."
            )
        if not np.isfinite(values).all():
            raise ValueError("Bounding-box coordinates must be finite.")

        x1, y1, x2, y2 = values
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Bounding box must have positive width and height.")
        return values

    @classmethod
    def _bbox_to_measurement(
        cls,
        bbox: Sequence[float] | NDArray[np.floating],
    ) -> FloatArray:
        """Convert ``xyxy`` into ``[cx, cy, area, aspect_ratio]``."""

        x1, y1, x2, y2 = cls._validate_bbox(bbox)
        width = x2 - x1
        height = y2 - y1
        center_x = x1 + width / 2.0
        center_y = y1 + height / 2.0
        area = width * height
        aspect_ratio = width / height
        return np.array([center_x, center_y, area, aspect_ratio], dtype=np.float64)

    def to_bbox(self) -> FloatArray:
        """Return the current state estimate as an ``xyxy`` bounding box.

        Area and aspect ratio are clamped to a small positive value only when
        converting the state to a box, preventing invalid square roots or
        division by zero during temporary prediction uncertainty.
        """

        center_x = float(self.x[0, 0])
        center_y = float(self.x[1, 0])
        area = max(float(self.x[2, 0]), _EPSILON)
        aspect_ratio = max(float(self.x[3, 0]), _EPSILON)
        width = float(np.sqrt(area * aspect_ratio))
        height = area / width
        return np.array(
            [
                center_x - width / 2.0,
                center_y - height / 2.0,
                center_x + width / 2.0,
                center_y + height / 2.0,
            ],
            dtype=np.float64,
        )

    @property
    def state(self) -> FloatArray:
        """Return a copy of the seven-dimensional state vector."""

        return self.x[:, 0].copy()

    @property
    def covariance(self) -> FloatArray:
        """Return a copy of the state covariance matrix."""

        return self.P.copy()

    def squared_mahalanobis_distance(
        self,
        bbox: Sequence[float] | NDArray[np.floating],
        *,
        position_only: bool = True,
    ) -> float:
        """Measure a detection's residual from the current Kalman prediction.

        The default uses only the observed center coordinates ``(cx, cy)``.
        Its squared distance follows a two-degree-of-freedom chi-square gate,
        making thresholds such as 5.991 (95%) and 9.210 (99%) appropriate.
        Set ``position_only=False`` to include area and aspect ratio, which
        yields a four-dimensional residual and requires a four-DoF threshold.

        This method does not modify the filter state or covariance. Call it
        after :meth:`predict` when using the prediction for the current frame.
        """

        if not isinstance(position_only, bool):
            raise TypeError("position_only must be a bool.")

        measurement = self._bbox_to_measurement(bbox)
        dimensions = self.POSITION_DIM if position_only else self.OBSERVATION_DIM

        predicted_measurement = (self.H @ self.x)[:dimensions, 0]
        innovation = measurement[:dimensions] - predicted_measurement
        innovation_covariance = self.H @ self.P @ self.H.T + self.R
        covariance = innovation_covariance[:dimensions, :dimensions]

        try:
            solved = np.linalg.solve(covariance, innovation)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("Kalman innovation covariance is singular.") from exc

        distance = float(innovation @ solved)
        if not np.isfinite(distance):
            raise RuntimeError("Mahalanobis distance is not finite.")
        # Round-off can produce a tiny negative value for a theoretically
        # non-negative quadratic form.
        return max(distance, 0.0)

    def _symmetrize_covariance(self) -> None:
        """Remove small numerical asymmetries introduced by matrix operations."""

        self.P = (self.P + self.P.T) * 0.5

    def predict(self) -> FloatArray:
        """Advance the state by one frame and return the predicted ``xyxy`` box."""

        # Avoid predicting a non-positive area when the estimated area velocity
        # would otherwise move the area through zero.
        if self.x[2, 0] + self.x[6, 0] <= _EPSILON:
            self.x[6, 0] = 0.0
            self.x[2, 0] = max(float(self.x[2, 0]), _EPSILON)

        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self._symmetrize_covariance()

        self.age += 1
        # Match SORT lifecycle semantics: preserve the streak for the first
        # prediction after an observation; reset it only after consecutive
        # unmatched frames.
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self.to_bbox()

    def update(self, bbox: Sequence[float] | NDArray[np.floating]) -> FloatArray:
        """Correct the predicted state using a detected ``xyxy`` box."""

        measurement = self._bbox_to_measurement(bbox).reshape(self.OBSERVATION_DIM, 1)
        innovation = measurement - self.H @ self.x
        innovation_covariance = self.H @ self.P @ self.H.T + self.R
        covariance_observation = self.P @ self.H.T

        # K = P H^T (H P H^T + R)^-1. Solve the linear system instead of
        # explicitly computing a matrix inverse.
        kalman_gain = np.linalg.solve(
            innovation_covariance,
            covariance_observation.T,
        ).T
        self.x = self.x + kalman_gain @ innovation

        # Joseph-form covariance update is more numerically stable than the
        # simplified (I - K H) P expression.
        identity = np.eye(self.STATE_DIM, dtype=np.float64)
        residual_transform = identity - kalman_gain @ self.H
        self.P = (
            residual_transform @ self.P @ residual_transform.T
            + kalman_gain @ self.R @ kalman_gain.T
        )
        self._symmetrize_covariance()

        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        return self.to_bbox()
