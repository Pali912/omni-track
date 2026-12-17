"""MOT17-preprocessed pedestrian detection evaluation."""

import math
from collections.abc import Mapping, Sequence
from statistics import mean

from omnitrack.detection.average_precision import average_precision_101
from omnitrack.detection.detector import Detection
from omnitrack.detection.matching import (
    match_frame_predictions,
    remove_mot17_distractor_predictions,
)
from omnitrack.detection.mot_format import (
    PEDESTRIAN_CLASS_ID,
    MOTAnnotation,
)

FrameKey = tuple[str, int]

DEFAULT_IOU_THRESHOLDS = tuple(
    round(0.50 + index * 0.05, 2)
    for index in range(10)
)


def evaluate_mot17_pedestrian_ap(
    ground_truth: Mapping[FrameKey, Sequence[MOTAnnotation]],
    predictions: Mapping[FrameKey, Sequence[Detection]],
    iou_thresholds: Sequence[float] = DEFAULT_IOU_THRESHOLDS,
    confidence_threshold: float = 0.30,
    person_label: str = "person",
    distractor_iou_threshold: float = 0.50,
) -> dict:
    """Evaluate pedestrian detection AP over multiple sequences.

    This is an OmniTrack custom AP protocol using MOT17-style
    distractor preprocessing and 101-point interpolated AP.

    It is not an official MOTChallenge tracking metric.
    """

    if not iou_thresholds:
        raise ValueError("At least one IoU threshold is required.")

    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("Confidence threshold must be in [0, 1].")

    thresholds = tuple(float(value) for value in iou_thresholds)

    if any(
        not math.isfinite(value) or not 0.0 < value <= 1.0
        for value in thresholds
    ):
        raise ValueError("All IoU thresholds must be in (0, 1].")

    if len(set(thresholds)) != len(thresholds):
        raise ValueError("IoU thresholds must be unique.")

    if 0.50 not in thresholds:
        raise ValueError("IoU thresholds must include 0.50 for AP50.")

    all_frame_keys = sorted(
        set(ground_truth.keys()) | set(predictions.keys())
    )

    valid_gt_by_frame = {}
    predictions_by_frame = {}

    total_ground_truths = 0
    total_person_predictions_before_filter = 0
    total_distractor_removed = 0

    for sequence, frame in all_frame_keys:
        if not sequence or frame < 1:
            raise ValueError("Invalid sequence or frame key.")

        frame_gt = list(ground_truth.get((sequence, frame), []))

        # Only evaluate the pedestrian category.
        frame_predictions = [
            prediction
            for prediction in predictions.get(
                (sequence, frame), []
            )
            if prediction.label.casefold()
            == person_label.casefold()
        ]

        for prediction in frame_predictions:
            if (
                not math.isfinite(prediction.confidence)
                or not 0.0 <= prediction.confidence <= 1.0
            ):
                raise ValueError(
                    "Prediction confidences must be finite and in [0, 1]."
                )

        total_person_predictions_before_filter += len(
            frame_predictions
        )

        # Remove predictions matched to MOT17 distractor classes.
        filtered_predictions, removed_count = (
            remove_mot17_distractor_predictions(
                frame_gt,
                frame_predictions,
                iou_threshold=distractor_iou_threshold,
            )
        )

        total_distractor_removed += removed_count

        valid_pedestrians = [
            annotation
            for annotation in frame_gt
            if (
                annotation.class_id == PEDESTRIAN_CLASS_ID
                and annotation.mark != 0
            )
        ]

        valid_gt_by_frame[(sequence, frame)] = valid_pedestrians
        predictions_by_frame[(sequence, frame)] = filtered_predictions

        total_ground_truths += len(valid_pedestrians)

    total_evaluated_predictions = sum(
        len(frame_predictions)
        for frame_predictions in predictions_by_frame.values()
    )

    ap_by_iou = {}
    operating_point = None

    for iou_threshold in thresholds:
        records = []

        for sequence, frame in all_frame_keys:
            frame_predictions = predictions_by_frame[
                (sequence, frame)
            ]

            frame_gt = valid_gt_by_frame[(sequence, frame)]

            outcomes = match_frame_predictions(
                frame_predictions,
                frame_gt,
                iou_threshold,
            )

            for prediction_index, is_tp in outcomes:
                prediction = frame_predictions[prediction_index]

                records.append(
                    (
                        prediction.confidence,
                        is_tp,
                        sequence,
                        frame,
                        prediction_index,
                    )
                )

        # Globally rank predictions by confidence.
        records.sort(
            key=lambda record: (
                -record[0],
                record[2],
                record[3],
                record[4],
            )
        )

        tp_flags = [record[1] for record in records]
        fp_flags = [not record[1] for record in records]

        ap = average_precision_101(
            true_positives=tp_flags,
            false_positives=fp_flags,
            num_ground_truths=total_ground_truths,
        )

        ap_by_iou[f"{iou_threshold:.2f}"] = ap

        if math.isclose(iou_threshold, 0.50):
            selected = [
                record
                for record in records
                if record[0] >= confidence_threshold
            ]

            tp = sum(record[1] for record in selected)
            fp = len(selected) - tp
            fn = total_ground_truths - tp

            precision = tp / (tp + fp) if (tp + fp) else 0.0

            recall = (
                tp / total_ground_truths
                if total_ground_truths
                else 0.0
            )

            f1 = (
                2.0 * precision * recall / (precision + recall)
                if (precision + recall)
                else 0.0
            )

            operating_point = {
                "iou_threshold": 0.50,
                "confidence_threshold": confidence_threshold,
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }

    standard_thresholds = tuple(
        DEFAULT_IOU_THRESHOLDS
    )

    is_standard_sweep = thresholds == standard_thresholds

    result = {
        "protocol": "OmniTrack custom MOT17-preprocessed pedestrian AP",
        "ap_interpolation": "101-point",
        "person_label": person_label,
        "num_sequences": len({key[0] for key in all_frame_keys}),
        "num_frames": len(all_frame_keys),
        "num_ground_truth_pedestrians": total_ground_truths,
        "num_person_predictions_before_distractor_filter": (
            total_person_predictions_before_filter
        ),
        "num_distractor_filtered_predictions": (
            total_distractor_removed
        ),
        "num_person_predictions_evaluated": (
            total_evaluated_predictions
        ),
        "distractor_iou_threshold": distractor_iou_threshold,
        "confidence_threshold": confidence_threshold,
        "ap_by_iou": ap_by_iou,
        "ap50": ap_by_iou["0.50"],
        "map50_95": (
            mean(ap_by_iou.values())
            if is_standard_sweep
            else None
        ),
        "operating_point": operating_point,
    }

    return result