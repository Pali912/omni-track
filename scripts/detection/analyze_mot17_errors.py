"""Analyze MOT17 pedestrian detection errors for an OmniTrack benchmark run.

The operating-point TP/FP/FN analysis follows the same custom protocol used by
OmniTrack's evaluator:
  1. Remove predictions assigned to MOT17 distractor annotations using the
     project's Hungarian-IoU preprocessing.
  2. Greedily match remaining person predictions to valid pedestrians in
     descending confidence order.
  3. Count predictions at the configured confidence threshold.

Size and visibility groups are diagnostic bins defined in this script. They
are not official MOTChallenge or COCO size categories.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from configparser import ConfigParser
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from omnitrack.detection.detector import Detection
from omnitrack.detection.evaluator import evaluate_mot17_pedestrian_ap
from omnitrack.detection.matching import remove_mot17_distractor_predictions
from omnitrack.detection.metrics import calculate_iou
from omnitrack.detection.mot17_dataset import discover_frames
from omnitrack.detection.mot_format import (
    PEDESTRIAN_CLASS_ID,
    MOTAnnotation,
    group_by_frame,
    read_mot_annotations,
)

DEFAULT_DATASET_ROOT = Path(r"D:\omni-track-data\datasets\MOT17")

# Custom resolution-normalized pedestrian-height bins.
SMALL_HEIGHT_RATIO = 0.05
MEDIUM_HEIGHT_RATIO = 0.15

# Custom visibility bins based on the MOT17 visibility fraction.
LOW_VISIBILITY_MAX = 0.50
MEDIUM_VISIBILITY_MAX = 0.75


def load_json(path: Path) -> Any:
    """Load JSON and report the source path on malformed input."""
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc


def write_json(path: Path, value: Any) -> None:
    """Atomically write JSON so an interrupted run does not leave a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Write a CSV file with a stable column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_sequence_dimensions(sequence_dir: Path) -> tuple[str, str, int, int]:
    """Read image directory, extension, width, and height from seqinfo.ini."""
    seqinfo_path = sequence_dir / "seqinfo.ini"
    if not seqinfo_path.is_file():
        raise FileNotFoundError(seqinfo_path)

    parser = ConfigParser()
    parser.read(seqinfo_path, encoding="utf-8")
    if not parser.has_section("Sequence"):
        raise ValueError(f"Missing [Sequence] section in {seqinfo_path}")

    section = parser["Sequence"]
    try:
        image_dir = section.get("imDir", "img1")
        image_extension = section.get("imExt", ".jpg")
        image_width = section.getint("imWidth")
        image_height = section.getint("imHeight")
    except (ValueError, KeyError) as exc:
        raise ValueError(f"Invalid image metadata in {seqinfo_path}") from exc

    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Invalid image dimensions in {seqinfo_path}")

    return image_dir, image_extension, image_width, image_height


def load_predictions(path: Path, expected_sequence: str) -> dict[int, list[Detection]]:
    """Load one sequence's saved prediction records."""
    records = load_json(path)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {path}")

    by_frame: dict[int, list[Detection]] = {}
    for record_index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Invalid record {record_index} in {path}")

        sequence = record.get("sequence")
        frame = record.get("frame")
        if sequence != expected_sequence:
            raise ValueError(
                f"Unexpected sequence {sequence!r} in {path}; "
                f"expected {expected_sequence!r}."
            )
        if not isinstance(frame, int) or frame < 1:
            raise ValueError(f"Invalid frame number in record {record_index} of {path}")
        if frame in by_frame:
            raise ValueError(f"Duplicate frame {frame} in {path}")

        raw_detections = record.get("detections", [])
        if not isinstance(raw_detections, list):
            raise ValueError(f"Invalid detections for frame {frame} in {path}")

        detections: list[Detection] = []
        for raw_detection in raw_detections:
            try:
                detection = Detection(
                    label_id=int(raw_detection["label_id"]),
                    label=str(raw_detection["label"]),
                    confidence=float(raw_detection["confidence"]),
                    x1=float(raw_detection["x1"]),
                    y1=float(raw_detection["y1"]),
                    x2=float(raw_detection["x2"]),
                    y2=float(raw_detection["y2"]),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid detection in {path}, frame {frame}: {raw_detection!r}"
                ) from exc

            values = (
                detection.confidence,
                detection.x1,
                detection.y1,
                detection.x2,
                detection.y2,
            )
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Non-finite detection value in {path}, frame {frame}")
            if not 0.0 <= detection.confidence <= 1.0:
                raise ValueError(f"Invalid confidence in {path}, frame {frame}")
            if detection.x2 <= detection.x1 or detection.y2 <= detection.y1:
                raise ValueError(f"Invalid bounding box in {path}, frame {frame}")
            detections.append(detection)

        by_frame[frame] = detections

    return by_frame


def valid_pedestrians(annotations: list[MOTAnnotation]) -> list[MOTAnnotation]:
    """Return marked pedestrian annotations, matching evaluator.py."""
    return [
        annotation
        for annotation in annotations
        if annotation.class_id == PEDESTRIAN_CLASS_ID and annotation.mark != 0
    ]


def match_at_operating_point(
    predictions: list[Detection],
    ground_truth: list[MOTAnnotation],
    iou_threshold: float,
    confidence_threshold: float,
) -> tuple[list[tuple[int, int]], list[int], set[int]]:
    """Return (prediction-index/GT-index matches, FP prediction indices, matched GT).

    The ordering and tie behavior mirror match_frame_predictions(): predictions
    are confidence-sorted with original index as a stable tie breaker, and each
    prediction selects the highest-IoU currently-unmatched GT.
    """
    prediction_order = sorted(
        range(len(predictions)),
        key=lambda index: (-predictions[index].confidence, index),
    )

    matches: list[tuple[int, int]] = []
    false_positive_indices: list[int] = []
    matched_gt_indices: set[int] = set()

    for prediction_index in prediction_order:
        prediction = predictions[prediction_index]
        if prediction.confidence < confidence_threshold:
            # Remaining predictions are no more confident.
            break

        prediction_box = (
            prediction.x1,
            prediction.y1,
            prediction.x2,
            prediction.y2,
        )
        best_gt_index: int | None = None
        best_iou = 0.0

        for gt_index, annotation in enumerate(ground_truth):
            if gt_index in matched_gt_indices:
                continue
            overlap = calculate_iou(annotation.bbox, prediction_box)
            if overlap > best_iou:
                best_iou = overlap
                best_gt_index = gt_index

        if best_gt_index is not None and best_iou >= iou_threshold:
            matched_gt_indices.add(best_gt_index)
            matches.append((prediction_index, best_gt_index))
        else:
            false_positive_indices.append(prediction_index)

    return matches, false_positive_indices, matched_gt_indices


def size_bucket(annotation: MOTAnnotation, image_height: int) -> tuple[str, float, float]:
    """Bucket a pedestrian by bbox height divided by image height."""
    x1, y1, x2, y2 = annotation.bbox
    height_px = max(0.0, y2 - y1)
    height_ratio = height_px / image_height
    if height_ratio < SMALL_HEIGHT_RATIO:
        bucket = "small"
    elif height_ratio < MEDIUM_HEIGHT_RATIO:
        bucket = "medium"
    else:
        bucket = "large"
    return bucket, height_px, height_ratio


def visibility_bucket(visibility: float) -> str:
    """Bucket annotation visibility using explicit custom thresholds."""
    if visibility < LOW_VISIBILITY_MAX:
        return "low"
    if visibility < MEDIUM_VISIBILITY_MAX:
        return "medium"
    return "high"


def safe_ratio(numerator: float, denominator: float) -> float | None:
    """Return None for an undefined ratio (for example, 0/0)."""
    return numerator / denominator if denominator else None


def f1_from_counts(
    true_positives: int,
    false_positives: int,
    false_negatives: int,
) -> float | None:
    """Compute F1 directly from counts, returning None when undefined."""
    denominator = 2 * true_positives + false_positives + false_negatives
    return (2 * true_positives / denominator) if denominator else None


def format_metric(value: float | None, digits: int = 4) -> str:
    """Format a metric without disguising undefined values as zero."""
    return "N/A" if value is None else f"{value:.{digits}f}"


def draw_error_visualization(
    image_path: Path,
    output_path: Path,
    matches: list[tuple[int, int]],
    false_positive_indices: list[int],
    missed_gt_indices: list[int],
    predictions: list[Detection],
    ground_truth: list[MOTAnnotation],
) -> None:
    """Save a frame with matched, false-positive, and missed boxes."""
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    # Matched GT and TP prediction boxes are both shown to inspect localization.
    for prediction_index, gt_index in matches:
        gt = ground_truth[gt_index]
        draw.rectangle(gt.bbox, outline="#00BFFF", width=2)
        gx1, gy1, _, _ = gt.bbox
        draw.text(
            (max(0, gx1), max(0, gy1)),
            f"GT matched ID {gt.identity_id}",
            fill="#00BFFF",
            font=font,
        )

        prediction = predictions[prediction_index]
        draw.rectangle(
            (prediction.x1, prediction.y1, prediction.x2, prediction.y2),
            outline="#00CC66",
            width=3,
        )
        draw.text(
            (max(0, prediction.x1), max(0, prediction.y1)),
            f"TP {prediction.confidence:.2f}",
            fill="#00CC66",
            font=font,
        )

    for gt_index in missed_gt_indices:
        gt = ground_truth[gt_index]
        draw.rectangle(gt.bbox, outline="#FF3333", width=3)
        gx1, gy1, _, _ = gt.bbox
        draw.text(
            (max(0, gx1), max(0, gy1)),
            f"FN ID {gt.identity_id} vis={gt.visibility:.2f}",
            fill="#FF3333",
            font=font,
        )

    for prediction_index in false_positive_indices:
        prediction = predictions[prediction_index]
        draw.rectangle(
            (prediction.x1, prediction.y1, prediction.x2, prediction.y2),
            outline="#FF9900",
            width=3,
        )
        draw.text(
            (max(0, prediction.x1), max(0, prediction.y1)),
            f"FP {prediction.confidence:.2f}",
            fill="#FF9900",
            font=font,
        )

    legend = (
        "TP prediction: green | matched GT: cyan | FP: orange | missed GT: red"
    )
    text_box = draw.textbbox((8, 8), legend, font=font)
    draw.rectangle(
        (5, 5, text_box[2] + 11, text_box[3] + 11),
        fill="black",
    )
    draw.text((8, 8), legend, fill="white", font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=92)


def analyze_sequence(
    sequence: str,
    dataset_root: Path,
    run_dir: Path,
    output_dir: Path,
    expected_frames: list[int],
    confidence_threshold: float,
    iou_threshold: float,
    max_visualizations: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Analyze one sequence and return summary, frame rows, FP rows, and FN rows."""
    sequence_dir = dataset_root / "train" / sequence
    if not sequence_dir.is_dir():
        raise FileNotFoundError(sequence_dir)

    image_directory, image_extension, image_width, image_height = (
        read_sequence_dimensions(sequence_dir)
    )
    image_dir = sequence_dir / image_directory
    frame_paths, frame_errors = discover_frames(image_dir, image_extension)
    if frame_errors:
        raise RuntimeError(
            f"Invalid frame directory for {sequence}:\n" + "\n".join(frame_errors)
        )

    available_frames = sorted(frame_paths)
    if expected_frames != available_frames[: len(expected_frames)]:
        raise ValueError(
            f"Dataset frame numbering for {sequence} does not match the run configuration."
        )

    prediction_path = run_dir / sequence / f"{sequence}_predictions.json"
    evaluation_path = run_dir / sequence / f"{sequence}_evaluation.json"
    if not prediction_path.is_file():
        raise FileNotFoundError(prediction_path)
    if not evaluation_path.is_file():
        raise FileNotFoundError(evaluation_path)

    print(f"Analyzing {sequence} ({len(expected_frames)} frames)...")
    predictions_by_frame = load_predictions(prediction_path, sequence)
    if set(predictions_by_frame) != set(expected_frames):
        missing = sorted(set(expected_frames) - set(predictions_by_frame))[:10]
        extra = sorted(set(predictions_by_frame) - set(expected_frames))[:10]
        raise ValueError(
            f"Prediction-frame mismatch for {sequence}; missing={missing}, extra={extra}."
        )

    annotations = read_mot_annotations(sequence_dir / "gt" / "gt.txt")
    annotations_by_frame = group_by_frame(annotations)

    sequence_evaluation = load_json(evaluation_path)
    ap50 = float(sequence_evaluation.get("ap50", 0.0))
    map50_95_value = sequence_evaluation.get("map50_95")
    map50_95 = (
        float(map50_95_value) if map50_95_value is not None else None
    )

    frame_rows: list[dict[str, Any]] = []
    false_positive_rows: list[dict[str, Any]] = []
    missed_gt_rows: list[dict[str, Any]] = []
    frame_diagnostics: list[dict[str, Any]] = []

    total_gt = 0
    total_predictions_before_filter = 0
    total_distractor_removed = 0
    total_predictions_at_threshold = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0

    size_stats: dict[str, dict[str, int]] = {
        bucket: {"ground_truth": 0, "matched": 0, "missed": 0}
        for bucket in ("small", "medium", "large")
    }
    visibility_stats: dict[str, dict[str, int]] = {
        bucket: {"ground_truth": 0, "matched": 0, "missed": 0}
        for bucket in ("low", "medium", "high")
    }

    for frame in expected_frames:
        frame_annotations = annotations_by_frame.get(frame, [])
        pedestrians = valid_pedestrians(frame_annotations)
        raw_predictions = predictions_by_frame[frame]

        filtered_predictions, removed_count = remove_mot17_distractor_predictions(
            frame_annotations,
            raw_predictions,
            iou_threshold=0.50,
        )
        matches, fp_indices, matched_gt_indices = match_at_operating_point(
            filtered_predictions,
            pedestrians,
            iou_threshold=iou_threshold,
            confidence_threshold=confidence_threshold,
        )
        missed_indices = [
            index for index in range(len(pedestrians))
            if index not in matched_gt_indices
        ]

        frame_tp = len(matches)
        frame_fp = len(fp_indices)
        frame_fn = len(missed_indices)
        predictions_at_threshold = sum(
            prediction.confidence >= confidence_threshold
            for prediction in filtered_predictions
        )

        total_gt += len(pedestrians)
        total_predictions_before_filter += len(raw_predictions)
        total_distractor_removed += removed_count
        total_predictions_at_threshold += predictions_at_threshold
        total_tp += frame_tp
        total_fp += frame_fp
        total_fn += frame_fn

        matched_gt_to_prediction = {
            gt_index: prediction_index
            for prediction_index, gt_index in matches
        }

        for gt_index, annotation in enumerate(pedestrians):
            size_name, height_px, height_ratio = size_bucket(annotation, image_height)
            visibility_name = visibility_bucket(annotation.visibility)
            size_stats[size_name]["ground_truth"] += 1
            visibility_stats[visibility_name]["ground_truth"] += 1

            if gt_index in matched_gt_to_prediction:
                size_stats[size_name]["matched"] += 1
                visibility_stats[visibility_name]["matched"] += 1
            else:
                size_stats[size_name]["missed"] += 1
                visibility_stats[visibility_name]["missed"] += 1
                x1, y1, x2, y2 = annotation.bbox
                missed_gt_rows.append({
                    "sequence": sequence,
                    "frame": frame,
                    "identity_id": annotation.identity_id,
                    "visibility": annotation.visibility,
                    "height_px": round(height_px, 3),
                    "height_ratio_of_image": round(height_ratio, 6),
                    "size_bucket": size_name,
                    "visibility_bucket": visibility_name,
                    "x1": round(x1, 3),
                    "y1": round(y1, 3),
                    "x2": round(x2, 3),
                    "y2": round(y2, 3),
                })

        for prediction_index in fp_indices:
            prediction = filtered_predictions[prediction_index]
            false_positive_rows.append({
                "sequence": sequence,
                "frame": frame,
                "confidence": round(prediction.confidence, 6),
                "label": prediction.label,
                "x1": round(prediction.x1, 3),
                "y1": round(prediction.y1, 3),
                "x2": round(prediction.x2, 3),
                "y2": round(prediction.y2, 3),
            })

        frame_rows.append({
            "sequence": sequence,
            "frame": frame,
            "ground_truth_pedestrians": len(pedestrians),
            "person_predictions_before_distractor_filter": len(raw_predictions),
            "distractor_predictions_removed": removed_count,
            "predictions_at_confidence_threshold": predictions_at_threshold,
            "true_positives": frame_tp,
            "false_positives": frame_fp,
            "false_negatives": frame_fn,
        })

        frame_diagnostics.append({
            "frame": frame,
            "errors": frame_fp + frame_fn,
            "tp": frame_tp,
            "fp": frame_fp,
            "fn": frame_fn,
            "image_path": str(frame_paths[frame]),
            "predictions": filtered_predictions,
            "ground_truth": pedestrians,
            "matches": matches,
            "fp_indices": fp_indices,
            "missed_indices": missed_indices,
        })

    precision = safe_ratio(total_tp, total_tp + total_fp)
    recall = safe_ratio(total_tp, total_tp + total_fn)
    f1 = f1_from_counts(total_tp, total_fp, total_fn)

    size_summary = {
        name: {
            **counts,
            "recall": safe_ratio(counts["matched"], counts["ground_truth"]),
        }
        for name, counts in size_stats.items()
    }
    visibility_summary = {
        name: {
            **counts,
            "recall": safe_ratio(counts["matched"], counts["ground_truth"]),
        }
        for name, counts in visibility_stats.items()
    }

    # Only visualize frames with at least one FP or FN; prioritize the most
    # error-heavy frames and use frame number for deterministic tie-breaking.
    error_frames = sorted(
        (item for item in frame_diagnostics if item["errors"] > 0),
        key=lambda item: (-item["errors"], item["frame"]),
    )[:max_visualizations]

    for item in error_frames:
        frame = item["frame"]
        output_path = (
            output_dir / "visualizations" / sequence / f"frame_{frame:06d}_errors.jpg"
        )
        draw_error_visualization(
            image_path=Path(item["image_path"]),
            output_path=output_path,
            matches=item["matches"],
            false_positive_indices=item["fp_indices"],
            missed_gt_indices=item["missed_indices"],
            predictions=item["predictions"],
            ground_truth=item["ground_truth"],
        )

    summary = {
        "sequence": sequence,
        "frames": len(expected_frames),
        "image_width": image_width,
        "image_height": image_height,
        "ground_truth_pedestrians": total_gt,
        "person_predictions_before_distractor_filter": total_predictions_before_filter,
        "distractor_predictions_removed": total_distractor_removed,
        "predictions_at_confidence_threshold": total_predictions_at_threshold,
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ap50_from_run_evaluation": ap50,
        "map50_95_from_run_evaluation": map50_95,
        "size_recall": size_summary,
        "visibility_recall": visibility_summary,
        "visualizations_written": len(error_frames),
    }

    print(
        f"  TP={total_tp:,} FP={total_fp:,} FN={total_fn:,} "
        f"precision={precision:.4f} recall={recall:.4f} F1={f1:.4f}"
    )

    return summary, frame_rows, false_positive_rows, missed_gt_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze false positives, missed pedestrians, and localization errors."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Completed MOT17 benchmark run directory containing run_config.json.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to RUN_DIR/error_analysis.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=None,
        help="Operating threshold; defaults to the value recorded in run_config.json.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.50,
        help="IoU threshold for TP/FP/FN diagnostics (default: 0.50).",
    )
    parser.add_argument(
        "--max-visualizations-per-sequence",
        type=int,
        default=3,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    dataset_root = args.dataset_root.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else run_dir / "error_analysis"
    )

    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)
    if not 0.0 < args.iou_threshold <= 1.0:
        raise ValueError("--iou-threshold must be in (0, 1].")
    if args.max_visualizations_per_sequence < 0:
        raise ValueError("--max-visualizations-per-sequence cannot be negative.")

    config_path = run_dir / "run_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Missing {config_path}. Run this script against a run_full_mot17 output directory."
        )
    run_config = load_json(config_path)

    sequences = run_config.get("sequences")
    if not isinstance(sequences, list) or not sequences:
        raise ValueError("run_config.json must contain a non-empty 'sequences' list.")
    if len(set(sequences)) != len(sequences):
        raise ValueError("run_config.json contains duplicate sequences.")

    recorded_threshold = run_config.get("evaluation_threshold", 0.30)
    confidence_threshold = (
        float(args.confidence_threshold)
        if args.confidence_threshold is not None
        else float(recorded_threshold)
    )
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("Confidence threshold must be in [0, 1].")

    max_frames = int(run_config.get("max_frames", 0))
    if max_frames < 0:
        raise ValueError("Invalid max_frames value in run_config.json.")

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("OMNITRACK MOT17 DETECTION ERROR ANALYSIS")
    print("=" * 72)
    print("Run:", run_dir)
    print("Sequences:", len(sequences))
    print("IoU threshold:", args.iou_threshold)
    print("Confidence threshold:", confidence_threshold)
    print("Output:", output_dir)

    pooled_ground_truth: dict[tuple[str, int], list[MOTAnnotation]] = {}
    pooled_predictions: dict[tuple[str, int], list[Detection]] = {}
    sequence_summaries: list[dict[str, Any]] = []
    all_frame_rows: list[dict[str, Any]] = []
    all_false_positive_rows: list[dict[str, Any]] = []
    all_missed_gt_rows: list[dict[str, Any]] = []

    for sequence in sequences:
        sequence_dir = dataset_root / "train" / sequence
        image_directory, image_extension, _, _ = read_sequence_dimensions(sequence_dir)
        frame_paths, frame_errors = discover_frames(
            sequence_dir / image_directory,
            image_extension,
        )
        if frame_errors:
            raise RuntimeError(
                f"Invalid frame directory for {sequence}:\n" + "\n".join(frame_errors)
            )
        available_frames = sorted(frame_paths)
        expected_frames = (
            available_frames[:max_frames]
            if max_frames > 0
            else available_frames
        )
        if not expected_frames:
            raise ValueError(f"No frames found for {sequence}.")

        summary, frame_rows, fp_rows, fn_rows = analyze_sequence(
            sequence=sequence,
            dataset_root=dataset_root,
            run_dir=run_dir,
            output_dir=output_dir,
            expected_frames=expected_frames,
            confidence_threshold=confidence_threshold,
            iou_threshold=args.iou_threshold,
            max_visualizations=args.max_visualizations_per_sequence,
        )
        sequence_summaries.append(summary)
        all_frame_rows.extend(frame_rows)
        all_false_positive_rows.extend(fp_rows)
        all_missed_gt_rows.extend(fn_rows)

        annotations = read_mot_annotations(sequence_dir / "gt" / "gt.txt")
        annotations_by_frame = group_by_frame(annotations)
        predictions_by_frame = load_predictions(
            run_dir / sequence / f"{sequence}_predictions.json",
            sequence,
        )
        for frame in expected_frames:
            key = (sequence, frame)
            pooled_ground_truth[key] = annotations_by_frame.get(frame, [])
            pooled_predictions[key] = predictions_by_frame[frame]

    print("\nComputing pooled AP using the existing OmniTrack evaluator...")
    pooled_evaluation = evaluate_mot17_pedestrian_ap(
        ground_truth=pooled_ground_truth,
        predictions=pooled_predictions,
        confidence_threshold=confidence_threshold,
        person_label="person",
    )

    total_tp = sum(item["true_positives"] for item in sequence_summaries)
    total_fp = sum(item["false_positives"] for item in sequence_summaries)
    total_fn = sum(item["false_negatives"] for item in sequence_summaries)
    total_gt = sum(item["ground_truth_pedestrians"] for item in sequence_summaries)
    total_frames = sum(item["frames"] for item in sequence_summaries)
    precision = safe_ratio(total_tp, total_tp + total_fp)
    recall = safe_ratio(total_tp, total_tp + total_fn)
    f1 = f1_from_counts(total_tp, total_fp, total_fn)

    total_size = {
        bucket: {"ground_truth": 0, "matched": 0, "missed": 0}
        for bucket in ("small", "medium", "large")
    }
    total_visibility = {
        bucket: {"ground_truth": 0, "matched": 0, "missed": 0}
        for bucket in ("low", "medium", "high")
    }
    for sequence_summary in sequence_summaries:
        for bucket, values in sequence_summary["size_recall"].items():
            for key in ("ground_truth", "matched", "missed"):
                total_size[bucket][key] += values[key]
        for bucket, values in sequence_summary["visibility_recall"].items():
            for key in ("ground_truth", "matched", "missed"):
                total_visibility[bucket][key] += values[key]

    pooled_size_recall = {
        bucket: {
            **counts,
            "recall": safe_ratio(counts["matched"], counts["ground_truth"]),
        }
        for bucket, counts in total_size.items()
    }
    pooled_visibility_recall = {
        bucket: {
            **counts,
            "recall": safe_ratio(counts["matched"], counts["ground_truth"]),
        }
        for bucket, counts in total_visibility.items()
    }

    summary = {
        "protocol": "OmniTrack custom MOT17-preprocessed pedestrian error analysis",
        "run_directory": str(run_dir),
        "dataset_root": str(dataset_root),
        "sequences": sequences,
        "num_sequences": len(sequences),
        "num_frames": total_frames,
        "iou_threshold": args.iou_threshold,
        "confidence_threshold": confidence_threshold,
        "prediction_confidence_floor_from_run": run_config.get("prediction_threshold"),
        "pooled_ap": pooled_evaluation,
        "operating_point": {
            "true_positives": total_tp,
            "false_positives": total_fp,
            "false_negatives": total_fn,
            "ground_truth_pedestrians": total_gt,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        "size_bins": {
            "definition": {
                "basis": "pedestrian bounding-box height divided by image height",
                "small": f"< {SMALL_HEIGHT_RATIO:.0%}",
                "medium": (
                    f">= {SMALL_HEIGHT_RATIO:.0%} and "
                    f"< {MEDIUM_HEIGHT_RATIO:.0%}"
                ),
                "large": f">= {MEDIUM_HEIGHT_RATIO:.0%}",
                "note": "Custom resolution-normalized diagnostic bins; not official categories.",
            },
            "recall": pooled_size_recall,
        },
        "visibility_bins": {
            "definition": {
                "low": f"< {LOW_VISIBILITY_MAX:.2f}",
                "medium": (
                    f">= {LOW_VISIBILITY_MAX:.2f} and "
                    f"< {MEDIUM_VISIBILITY_MAX:.2f}"
                ),
                "high": f">= {MEDIUM_VISIBILITY_MAX:.2f}",
                "note": "Custom visibility-fraction diagnostic bins.",
            },
            "recall": pooled_visibility_recall,
        },
        "per_sequence": sequence_summaries,
        "artifacts": {
            "frame_summary_csv": str(output_dir / "frame_summary.csv"),
            "false_positives_csv": str(output_dir / "false_positives.csv"),
            "missed_ground_truth_csv": str(output_dir / "missed_ground_truth.csv"),
            "visualizations_directory": str(output_dir / "visualizations"),
        },
    }

    write_json(output_dir / "error_analysis_summary.json", summary)
    write_csv(
        output_dir / "sequence_summary.csv",
        [
            "sequence", "frames", "ground_truth_pedestrians",
            "person_predictions_before_distractor_filter",
            "distractor_predictions_removed", "predictions_at_confidence_threshold",
            "true_positives", "false_positives", "false_negatives",
            "precision", "recall", "f1", "ap50_from_run_evaluation",
            "map50_95_from_run_evaluation", "visualizations_written",
        ],
        sequence_summaries,
    )
    write_csv(
        output_dir / "frame_summary.csv",
        [
            "sequence", "frame", "ground_truth_pedestrians",
            "person_predictions_before_distractor_filter",
            "distractor_predictions_removed", "predictions_at_confidence_threshold",
            "true_positives", "false_positives", "false_negatives",
        ],
        all_frame_rows,
    )
    write_csv(
        output_dir / "false_positives.csv",
        ["sequence", "frame", "confidence", "label", "x1", "y1", "x2", "y2"],
        all_false_positive_rows,
    )
    write_csv(
        output_dir / "missed_ground_truth.csv",
        [
            "sequence", "frame", "identity_id", "visibility", "height_px",
            "height_ratio_of_image", "size_bucket", "visibility_bucket",
            "x1", "y1", "x2", "y2",
        ],
        all_missed_gt_rows,
    )

    print("\n" + "=" * 72)
    print("POOLED MOT17 ERROR ANALYSIS")
    print("=" * 72)
    print(f"Sequences: {len(sequences)}")
    print(f"Frames: {total_frames:,}")
    print(f"Ground-truth pedestrians: {total_gt:,}")
    print(f"TP: {total_tp:,} | FP: {total_fp:,} | FN: {total_fn:,}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall: {recall:.6f}")
    print(f"F1: {f1:.6f}")
    print(f"Pooled AP50: {pooled_evaluation['ap50']:.6f}")
    print(f"Pooled mAP50-95: {pooled_evaluation['map50_95']:.6f}")
    print("\nRecall by relative pedestrian height:")
    for bucket, values in pooled_size_recall.items():
        print(
            f"  {bucket:6s}: {format_metric(values['recall'])} "
            f"({values['matched']:,}/{values['ground_truth']:,})"
        )
    print("Recall by visibility:")
    for bucket, values in pooled_visibility_recall.items():
        print(
            f"  {bucket:6s}: {format_metric(values['recall'])} "
            f"({values['matched']:,}/{values['ground_truth']:,})"
        )
    print("\nError-analysis report:", output_dir / "error_analysis_summary.json")
    print("Sequence summary:", output_dir / "sequence_summary.csv")
    print("Frame summary:", output_dir / "frame_summary.csv")
    print("False positives:", output_dir / "false_positives.csv")
    print("Missed pedestrians:", output_dir / "missed_ground_truth.csv")
    print("Visualizations:", output_dir / "visualizations")


if __name__ == "__main__":
    main()
