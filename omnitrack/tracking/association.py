"""Threshold-aware Hungarian assignment for bounding-box association.

The module associates predicted track boxes with detection boxes. Both inputs
use the public ``(x1, y1, x2, y2)`` coordinate convention used throughout
OmniTrack. It deliberately does not create or update tracks; the tracker layer
will consume the returned indices in a later milestone.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from omnitrack.detection.metrics import calculate_iou

FloatArray = NDArray[np.float64]
Box = Sequence[float] | NDArray[np.floating]


@dataclass(frozen=True)
class AssociationResult:
    """Result of associating track boxes with detection boxes.

    Attributes:
        matches: ``(track_index, detection_index)`` pairs, sorted by track
            index. Each index appears in at most one pair.
        unmatched_track_indices: Track indices not assigned to a detection.
        unmatched_detection_indices: Detection indices not assigned to a
            track.
        iou_matrix: Original pairwise IoU matrix with shape
            ``(number_of_tracks, number_of_detections)``. The returned array is
            read-only. This is useful for diagnostics and later tracker logic.
    """

    matches: tuple[tuple[int, int], ...]
    unmatched_track_indices: tuple[int, ...]
    unmatched_detection_indices: tuple[int, ...]
    iou_matrix: FloatArray


def _validate_boxes(boxes: Sequence[Box], name: str) -> FloatArray:
    """Convert a sequence of xyxy boxes to a validated float64 matrix."""

    try:
        values = np.asarray(boxes, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric bounding boxes.") from exc

    if values.size == 0:
        if values.shape not in {(0,), (0, 4)}:
            raise ValueError(f"{name} must have shape (N, 4).")
        return np.empty((0, 4), dtype=np.float64)

    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError(f"{name} must have shape (N, 4).")

    if not np.isfinite(values).all():
        raise ValueError(f"{name} coordinates must be finite.")

    widths = values[:, 2] - values[:, 0]
    heights = values[:, 3] - values[:, 1]
    if np.any(widths <= 0.0) or np.any(heights <= 0.0):
        raise ValueError(f"{name} boxes must have positive width and height.")

    return np.ascontiguousarray(values, dtype=np.float64)


def _build_iou_matrix(
    track_boxes: FloatArray, detection_boxes: FloatArray
) -> FloatArray:
    """Compute pairwise IoU using OmniTrack's shared IoU implementation."""

    matrix = np.zeros(
        (len(track_boxes), len(detection_boxes)),
        dtype=np.float64,
    )

    for track_index, track_box in enumerate(track_boxes):
        track_tuple = tuple(float(value) for value in track_box)
        for detection_index, detection_box in enumerate(detection_boxes):
            detection_tuple = tuple(float(value) for value in detection_box)
            matrix[track_index, detection_index] = calculate_iou(
                track_tuple,
                detection_tuple,
            )

    return matrix


def associate_detections_to_tracks(
    track_boxes: Sequence[Box] | NDArray[np.floating],
    detection_boxes: Sequence[Box] | NDArray[np.floating],
    iou_threshold: float = 0.30,
) -> AssociationResult:
    """Match detections to predicted tracks using threshold-aware Hungarian assignment.

    Args:
        track_boxes: Predicted track boxes in ``xyxy`` format. Their sequence
            positions are the track indices returned in the result.
        detection_boxes: Current-frame detection boxes in ``xyxy`` format.
            Their sequence positions are the detection indices in the result.
        iou_threshold: Minimum IoU required for a valid association. Must be
            finite and in ``(0, 1]``.

    Returns:
        An :class:`AssociationResult` containing one-to-one matches and the
        indices that remain unmatched.

    Notes:
        The assignment first maximizes the number of associations that meet
        the IoU threshold, then prefers higher-IoU assignments among solutions
        with the same number of valid matches. This avoids a low-IoU assignment
        blocking two otherwise valid associations. Invalid pairs are never
        returned as matches.
    """

    if not np.isfinite(iou_threshold) or not 0.0 < iou_threshold <= 1.0:
        raise ValueError("IoU threshold must be finite and in (0, 1].")

    validated_tracks = _validate_boxes(track_boxes, "track_boxes")
    validated_detections = _validate_boxes(detection_boxes, "detection_boxes")

    track_count = len(validated_tracks)
    detection_count = len(validated_detections)

    iou_matrix = _build_iou_matrix(validated_tracks, validated_detections)

    if track_count == 0 or detection_count == 0:
        iou_matrix.setflags(write=False)
        return AssociationResult(
            matches=(),
            unmatched_track_indices=tuple(range(track_count)),
            unmatched_detection_indices=tuple(range(detection_count)),
            iou_matrix=iou_matrix,
        )

    valid_pairs = iou_matrix >= float(iou_threshold)

    # Every assignment contains min(track_count, detection_count) pairs.
    # A penalty larger than the maximum possible sum of valid edge costs makes
    # the solver maximize valid-match cardinality before optimizing IoU.
    assignment_size = min(track_count, detection_count)
    invalid_pair_penalty = float(assignment_size + 1)

    cost_matrix = np.where(
        valid_pairs,
        1.0 - iou_matrix,
        invalid_pair_penalty,
    )

    assigned_track_indices, assigned_detection_indices = linear_sum_assignment(
        cost_matrix
    )

    matches = tuple(
        sorted(
            (
                (int(track_index), int(detection_index))
                for track_index, detection_index in zip(
                    assigned_track_indices,
                    assigned_detection_indices,
                    strict=True,
                )
                if valid_pairs[track_index, detection_index]
            ),
            key=lambda pair: pair[0],
        )
    )

    matched_track_indices = {track_index for track_index, _ in matches}
    matched_detection_indices = {detection_index for _, detection_index in matches}

    unmatched_tracks = tuple(
        index for index in range(track_count) if index not in matched_track_indices
    )
    unmatched_detections = tuple(
        index
        for index in range(detection_count)
        if index not in matched_detection_indices
    )

    iou_matrix.setflags(write=False)

    return AssociationResult(
        matches=matches,
        unmatched_track_indices=unmatched_tracks,
        unmatched_detection_indices=unmatched_detections,
        iou_matrix=iou_matrix,
    )
