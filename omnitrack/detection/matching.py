"""Matching utilities for MOT17 pedestrian detection evaluation."""

from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from omnitrack.detection.detector import Detection
from omnitrack.detection.metrics import calculate_iou
from omnitrack.detection.mot_format import (
    MOT17_DISTRACTOR_CLASS_IDS,
    MOTAnnotation,
)


def _detection_box(detection: Detection) -> tuple[float, float, float, float]:
    """Return a detection as an xyxy bounding box."""

    return (
        detection.x1,
        detection.y1,
        detection.x2,
        detection.y2,
    )


def remove_mot17_distractor_predictions(
    annotations: Sequence[MOTAnnotation],
    predictions: Sequence[Detection],
    iou_threshold: float = 0.5,
) -> tuple[list[Detection], int]:
    """Apply MOT17-style distractor suppression.

    Predictions are assigned to all GT annotations using Hungarian
    matching. Predictions assigned to designated distractor classes
    are removed.

    The remaining predictions are evaluated against valid pedestrians.
    """

    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("IoU threshold must be in (0, 1].")

    predictions = list(predictions)

    if not annotations or not predictions:
        return predictions, 0

    similarities = np.zeros(
        (len(annotations), len(predictions)),
        dtype=np.float64,
    )

    for gt_index, annotation in enumerate(annotations):
        for pred_index, prediction in enumerate(predictions):
            similarities[gt_index, pred_index] = calculate_iou(
                annotation.bbox,
                _detection_box(prediction),
            )

    epsilon = np.finfo(np.float64).eps

    similarities[
        similarities < iou_threshold - epsilon
    ] = 0.0

    gt_indices, pred_indices = linear_sum_assignment(
        -similarities
    )

    removed_indices = set()

    for gt_index, pred_index in zip(
        gt_indices,
        pred_indices,
        strict=True,
    ):
        matched_iou = similarities[gt_index, pred_index]

        if matched_iou <= epsilon:
            continue

        if (
            annotations[gt_index].class_id
            in MOT17_DISTRACTOR_CLASS_IDS
        ):
            removed_indices.add(int(pred_index))

    retained = [
        prediction
        for index, prediction in enumerate(predictions)
        if index not in removed_indices
    ]

    return retained, len(removed_indices)


def match_frame_predictions(
    predictions: Sequence[Detection],
    ground_truth: Sequence[MOTAnnotation],
    iou_threshold: float,
) -> list[tuple[int, bool]]:
    """Match predictions to GT within a single frame.

    Predictions are processed in descending confidence order.

    Returns:
        List of (original_prediction_index, is_true_positive).
    """

    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("IoU threshold must be in (0, 1].")

    predictions = list(predictions)
    ground_truth = list(ground_truth)

    prediction_order = sorted(
        range(len(predictions)),
        key=lambda index: (
            -predictions[index].confidence,
            index,
        ),
    )

    matched_gt_indices: set[int] = set()
    outcomes = []

    for prediction_index in prediction_order:
        prediction = predictions[prediction_index]

        best_gt_index = None
        best_iou = 0.0

        for gt_index, annotation in enumerate(ground_truth):
            if gt_index in matched_gt_indices:
                continue

            overlap = calculate_iou(
                annotation.bbox,
                _detection_box(prediction),
            )

            if overlap > best_iou:
                best_iou = overlap
                best_gt_index = gt_index

        is_true_positive = (
            best_gt_index is not None
            and best_iou >= iou_threshold
        )

        if is_true_positive:
            matched_gt_indices.add(best_gt_index)

        outcomes.append(
            (prediction_index, is_true_positive)
        )

    return outcomes