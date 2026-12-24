"""Build pooled MOT17 pedestrian AP metrics from a completed benchmark run."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from omnitrack.detection.detector import Detection
from omnitrack.detection.evaluator import evaluate_mot17_pedestrian_ap
from omnitrack.detection.mot17_dataset import discover_frames, load_sequence_info
from omnitrack.detection.mot_format import group_by_frame, read_mot_annotations


def read_json(path: Path) -> Any:
    """Read JSON with a useful error if the file is incomplete or invalid."""
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON in {path}: {exc}") from exc


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a JSON report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def selected_frame_numbers(
    dataset_root: Path,
    sequence_name: str,
    max_frames: int,
) -> tuple[list[int], dict[int, list]]:
    """Load frame IDs and GT rows for exactly the frames used by inference."""
    sequence_dir = dataset_root / "train" / sequence_name
    if not sequence_dir.is_dir():
        raise FileNotFoundError(f"MOT17 sequence directory not found: {sequence_dir}")

    info = load_sequence_info(sequence_dir / "seqinfo.ini")
    image_dir = sequence_dir / info.image_directory
    frame_paths, frame_errors = discover_frames(image_dir, info.image_extension)

    if frame_errors:
        raise RuntimeError(
            f"Invalid frame directory for {sequence_name}:\n"
            + "\n".join(frame_errors)
        )

    frame_numbers = sorted(frame_paths)
    if max_frames > 0:
        frame_numbers = frame_numbers[:max_frames]

    if not frame_numbers:
        raise RuntimeError(f"No image frames found for {sequence_name}.")

    annotations = read_mot_annotations(sequence_dir / "gt" / "gt.txt")
    annotations_by_frame = group_by_frame(annotations)
    return frame_numbers, annotations_by_frame


def load_sequence_predictions(
    path: Path,
    sequence_name: str,
    expected_frames: set[int],
) -> dict[tuple[str, int], list[Detection]]:
    """Load and validate one sequence's serialized prediction records."""
    if not path.is_file():
        raise FileNotFoundError(f"Prediction file is missing: {path}")

    records = read_json(path)
    if not isinstance(records, list):
        raise RuntimeError(f"Expected a JSON list in {path}.")

    predictions: dict[tuple[str, int], list[Detection]] = {}

    for record_index, record in enumerate(records):
        if not isinstance(record, dict):
            raise RuntimeError(
                f"Prediction record {record_index} in {path} is not an object."
            )

        record_sequence = record.get("sequence")
        frame_number = record.get("frame")
        if record_sequence != sequence_name:
            raise RuntimeError(
                f"Unexpected sequence {record_sequence!r} in {path}; "
                f"expected {sequence_name!r}."
            )
        if isinstance(frame_number, bool) or not isinstance(frame_number, int):
            raise RuntimeError(
                f"Invalid frame number in prediction record {record_index} of {path}."
            )
        if frame_number not in expected_frames:
            raise RuntimeError(
                f"Unexpected frame {frame_number} in {path}; "
                "it is not part of the configured benchmark frame set."
            )

        key = (sequence_name, frame_number)
        if key in predictions:
            raise RuntimeError(f"Duplicate prediction record for {key} in {path}.")

        detections_data = record.get("detections")
        if not isinstance(detections_data, list):
            raise RuntimeError(
                f"The detections field for {key} in {path} must be a list."
            )

        try:
            predictions[key] = [Detection(**item) for item in detections_data]
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Invalid detection data for {key} in {path}: {exc}"
            ) from exc

    actual_frames = {frame for _, frame in predictions}
    missing_frames = sorted(expected_frames - actual_frames)
    if missing_frames:
        preview = missing_frames[:10]
        suffix = "..." if len(missing_frames) > len(preview) else ""
        raise RuntimeError(
            f"Prediction file {path} is missing {len(missing_frames)} frame records: "
            f"{preview}{suffix}"
        )

    return predictions


def validate_sequence_report(
    evaluation_path: Path,
    sequence_name: str,
    expected_frame_count: int,
    prediction_threshold: float,
    evaluation_threshold: float,
) -> dict[str, Any]:
    """Check the per-sequence report matches the run configuration."""
    if not evaluation_path.is_file():
        raise FileNotFoundError(f"Evaluation file is missing: {evaluation_path}")

    report = read_json(evaluation_path)
    if not isinstance(report, dict):
        raise RuntimeError(f"Expected a JSON object in {evaluation_path}.")

    if report.get("sequence") != sequence_name:
        raise RuntimeError(
            f"Evaluation report {evaluation_path} does not match {sequence_name}."
        )

    benchmark = report.get("benchmark")
    if not isinstance(benchmark, dict):
        raise RuntimeError(f"Missing benchmark metadata in {evaluation_path}.")

    if benchmark.get("frames_processed") != expected_frame_count:
        raise RuntimeError(
            f"Frame-count mismatch in {evaluation_path}: "
            f"{benchmark.get('frames_processed')} != {expected_frame_count}."
        )

    stored_prediction_threshold = benchmark.get("prediction_confidence_floor")
    stored_evaluation_threshold = benchmark.get("evaluation_confidence_threshold")
    if not isinstance(stored_prediction_threshold, (int, float)) or not math.isclose(
        float(stored_prediction_threshold), prediction_threshold, abs_tol=1e-12
    ):
        raise RuntimeError(
            f"Prediction threshold mismatch in {evaluation_path}."
        )
    if not isinstance(stored_evaluation_threshold, (int, float)) or not math.isclose(
        float(stored_evaluation_threshold), evaluation_threshold, abs_tol=1e-12
    ):
        raise RuntimeError(
            f"Evaluation threshold mismatch in {evaluation_path}."
        )

    return report


def aggregate_run(run_dir: Path, dataset_root_override: Path | None = None) -> Path:
    """Compute true pooled AP for the selected sequences in a benchmark run."""
    config_path = run_dir / "run_config.json"
    progress_path = run_dir / "progress.json"
    if not config_path.is_file() or not progress_path.is_file():
        raise FileNotFoundError(
            f"Expected run_config.json and progress.json in {run_dir}."
        )

    config = read_json(config_path)
    progress = read_json(progress_path)
    if not isinstance(config, dict) or not isinstance(progress, dict):
        raise RuntimeError("Run configuration and progress must be JSON objects.")
    if progress.get("config") != config:
        raise RuntimeError("progress.json configuration does not match run_config.json.")
    if progress.get("status") != "complete":
        raise RuntimeError(
            "The benchmark run is not marked complete. Finish all configured "
            "sequences before calculating aggregate metrics."
        )

    sequences = config.get("sequences")
    if not isinstance(sequences, list) or not sequences:
        raise RuntimeError("run_config.json does not contain a valid sequences list.")
    if len(set(sequences)) != len(sequences):
        raise RuntimeError("run_config.json contains duplicate sequence names.")

    completed = progress.get("completed_sequences", {})
    if not isinstance(completed, dict):
        raise RuntimeError("progress.json has an invalid completed_sequences field.")

    max_frames = config.get("max_frames")
    prediction_threshold = config.get("prediction_threshold")
    evaluation_threshold = config.get("evaluation_threshold")
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 0:
        raise RuntimeError("Invalid max_frames in run_config.json.")
    if not isinstance(prediction_threshold, (int, float)) or not 0 <= prediction_threshold <= 1:
        raise RuntimeError("Invalid prediction_threshold in run_config.json.")
    if not isinstance(evaluation_threshold, (int, float)) or not 0 <= evaluation_threshold <= 1:
        raise RuntimeError("Invalid evaluation_threshold in run_config.json.")

    dataset_root = dataset_root_override or Path(
        r"D:\omni-track-data\datasets\MOT17"
    )
    all_ground_truth: dict[tuple[str, int], list] = {}
    all_predictions: dict[tuple[str, int], list[Detection]] = {}
    per_sequence: dict[str, dict[str, Any]] = {}
    benchmark_records: list[tuple[int, dict[str, Any]]] = []

    for sequence_name in sequences:
        print(f"Loading {sequence_name}...")
        progress_record = completed.get(sequence_name)
        if not isinstance(progress_record, dict) or progress_record.get("status") != "complete":
            raise RuntimeError(f"{sequence_name} is not marked complete in progress.json.")

        sequence_dir = run_dir / sequence_name
        prediction_path = sequence_dir / f"{sequence_name}_predictions.json"
        evaluation_path = sequence_dir / f"{sequence_name}_evaluation.json"

        frame_numbers, annotations_by_frame = selected_frame_numbers(
            dataset_root,
            sequence_name,
            max_frames,
        )
        expected_frames = set(frame_numbers)
        sequence_ground_truth = {
            (sequence_name, frame): annotations_by_frame.get(frame, [])
            for frame in frame_numbers
        }
        sequence_predictions = load_sequence_predictions(
            prediction_path,
            sequence_name,
            expected_frames,
        )
        sequence_report = validate_sequence_report(
            evaluation_path,
            sequence_name,
            len(frame_numbers),
            float(prediction_threshold),
            float(evaluation_threshold),
        )

        all_ground_truth.update(sequence_ground_truth)
        all_predictions.update(sequence_predictions)

        benchmark = sequence_report["benchmark"]
        benchmark_records.append((len(frame_numbers), benchmark))
        per_sequence[sequence_name] = {
            "frames_processed": len(frame_numbers),
            "ground_truth_pedestrians": sequence_report.get(
                "num_ground_truth_pedestrians"
            ),
            "person_predictions_evaluated": sequence_report.get(
                "num_person_predictions_evaluated"
            ),
            "ap50": sequence_report.get("ap50"),
            "map50_95": sequence_report.get("map50_95"),
            "benchmark": benchmark,
        }

    print("\nComputing pooled AP across all selected sequences...")
    pooled_evaluation = evaluate_mot17_pedestrian_ap(
        ground_truth=all_ground_truth,
        predictions=all_predictions,
        confidence_threshold=float(evaluation_threshold),
        person_label="person",
    )

    total_frames = sum(frame_count for frame_count, _ in benchmark_records)
    total_sequence_time = sum(
        float(benchmark["total_inference_time_sec"])
        for _, benchmark in benchmark_records
    )
    weighted_mean_latency = sum(
        float(benchmark["mean_latency_ms"]) * frame_count
        for frame_count, benchmark in benchmark_records
    ) / total_frames

    allocated_memory = [
        float(benchmark["peak_gpu_memory_allocated_gb"])
        for _, benchmark in benchmark_records
        if "peak_gpu_memory_allocated_gb" in benchmark
    ]
    reserved_memory = [
        float(benchmark["peak_gpu_memory_reserved_gb"])
        for _, benchmark in benchmark_records
        if "peak_gpu_memory_reserved_gb" in benchmark
    ]

    performance = {
        "total_frames_processed": total_frames,
        "sum_of_sequence_inference_wall_times_sec": total_sequence_time,
        "combined_effective_fps": (
            total_frames / total_sequence_time if total_sequence_time > 0 else None
        ),
        "frame_weighted_mean_latency_ms": weighted_mean_latency,
        "global_p95_latency_ms": None,
        "global_p95_note": (
            "Not computed: the saved per-sequence summaries do not contain the "
            "per-frame latency samples needed to calculate a pooled percentile."
        ),
        "peak_gpu_memory_allocated_gb_max_across_sequences": (
            max(allocated_memory) if allocated_memory else None
        ),
        "peak_gpu_memory_reserved_gb_max_across_sequences": (
            max(reserved_memory) if reserved_memory else None
        ),
        "per_sequence_benchmarks": {
            sequence: summary["benchmark"]
            for sequence, summary in per_sequence.items()
        },
    }

    output = {
        "experiment": {
            "run_name": run_dir.name,
            "dataset": config.get("dataset"),
            "variant": config.get("variant"),
            "model": config.get("model"),
            "precision": config.get("precision"),
            "prediction_confidence_floor": float(prediction_threshold),
            "evaluation_confidence_threshold": float(evaluation_threshold),
            "max_frames_per_sequence": max_frames,
            "sequences": sequences,
            "evaluation_protocol": pooled_evaluation["protocol"],
            "interpretation": (
                "Pooled custom detection AP computed from all selected frames and "
                "sequences in one evaluator call. This is not an official "
                "MOTChallenge tracking metric."
            ),
        },
        "pooled_evaluation": pooled_evaluation,
        "per_sequence": per_sequence,
        "performance": performance,
    }

    output_path = run_dir / "aggregate_evaluation.json"
    write_json(output_path, output)

    print("\n" + "=" * 68)
    print("POOLED MOT17 DETECTION RESULTS")
    print("=" * 68)
    print(f"Sequences: {pooled_evaluation['num_sequences']}")
    print(f"Frames: {pooled_evaluation['num_frames']}")
    print(f"Ground-truth pedestrians: {pooled_evaluation['num_ground_truth_pedestrians']}")
    print(f"Person predictions evaluated: {pooled_evaluation['num_person_predictions_evaluated']}")
    print(f"Pooled AP50: {pooled_evaluation['ap50']:.6f}")
    print(f"Pooled mAP50-95: {pooled_evaluation['map50_95']:.6f}")
    print(f"Combined effective FPS: {performance['combined_effective_fps']:.3f}")
    print(f"Frame-weighted mean latency: {weighted_mean_latency:.3f} ms")
    print(f"\nAggregate report: {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute pooled MOT17 pedestrian AP from a completed "
            "run_full_mot17 benchmark directory."
        )
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Run directory containing run_config.json and sequence outputs.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(r"D:\omni-track-data\datasets\MOT17"),
    )
    args = parser.parse_args()

    aggregate_run(args.run_dir, args.dataset_root)


if __name__ == "__main__":
    main()
