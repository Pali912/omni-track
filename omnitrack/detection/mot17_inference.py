"""Run RT-DETR pedestrian inference on MOT17 sequences."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

from omnitrack.detection.detector import Detection, RTDetrDetector
from omnitrack.detection.evaluation_report import save_evaluation_report
from omnitrack.detection.evaluator import evaluate_mot17_pedestrian_ap
from omnitrack.detection.mot17_dataset import discover_frames, load_sequence_info
from omnitrack.detection.mot_format import (
    PEDESTRIAN_CLASS_ID,
    group_by_frame,
    read_mot_annotations,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "detection" / "rtdetr_r18.yaml"

DEFAULT_DATASET_ROOT = Path(r"D:\omni-track-data\datasets\MOT17")
DEFAULT_OUTPUT_ROOT = Path(
    r"D:\omni-track-data\outputs\detection\mot17_pilot"
)


def synchronize(device: torch.device) -> None:
    """Wait for pending CUDA operations before measuring elapsed time."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def draw_comparison(
    image: Image.Image,
    predictions: list[Detection],
    annotations: list,
    visualization_threshold: float = 0.30,
) -> Image.Image:
    """Draw valid pedestrian ground truth in red and predictions in green."""
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default()

    # Valid pedestrian ground truth.
    for annotation in annotations:
        if (
            annotation.class_id != PEDESTRIAN_CLASS_ID
            or annotation.mark == 0
        ):
            continue

        x1, y1, x2, y2 = annotation.bbox
        draw.rectangle(
            (x1, y1, x2, y2),
            outline="red",
            width=3,
        )
        draw.text(
            (max(0, x1), max(0, y1)),
            f"GT {annotation.identity_id}",
            fill="red",
            font=font,
        )

    # Visualization filtering does not change the predictions used for AP.
    for prediction in predictions:
        if prediction.confidence < visualization_threshold:
            continue

        box = (
            prediction.x1,
            prediction.y1,
            prediction.x2,
            prediction.y2,
        )
        draw.rectangle(
            box,
            outline="#00CC66",
            width=3,
        )
        draw.text(
            (
                max(0, prediction.x1),
                max(0, prediction.y1),
            ),
            f"P {prediction.confidence:.2f}",
            fill="#00CC66",
            font=font,
        )

    return output


def parse_frame_numbers(value: str) -> set[int]:
    """Parse comma-separated frame numbers for visualization."""
    if not value.strip():
        return set()

    try:
        frames = {int(part.strip()) for part in value.split(",")}
    except ValueError as exc:
        raise ValueError(
            "Visualization frames must be comma-separated integers."
        ) from exc

    if any(frame < 1 for frame in frames):
        raise ValueError("Frame numbers must be positive.")

    return frames


def _write_json_atomically(path: Path, data: object) -> None:
    """Write JSON via a temporary file to avoid incomplete output files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def run_sequence(
    sequence_name: str,
    dataset_root: Path,
    output_dir: Path,
    max_frames: int,
    prediction_threshold: float,
    evaluation_threshold: float,
    visualization_frames: set[int],
) -> dict:
    """Run inference and evaluate one MOT17 sequence."""
    if max_frames < 0:
        raise ValueError("max_frames cannot be negative.")
    if not 0.0 <= prediction_threshold <= 1.0:
        raise ValueError("prediction_threshold must be between 0 and 1.")
    if not 0.0 <= evaluation_threshold <= 1.0:
        raise ValueError("evaluation_threshold must be between 0 and 1.")

    sequence_dir = dataset_root / "train" / sequence_name
    if not sequence_dir.is_dir():
        raise FileNotFoundError(sequence_dir)

    info = load_sequence_info(sequence_dir / "seqinfo.ini")
    image_dir = sequence_dir / info.image_directory
    frame_paths, frame_errors = discover_frames(
        image_dir,
        info.image_extension,
    )

    if frame_errors:
        raise RuntimeError(
            "Invalid frame directory:\n" + "\n".join(frame_errors)
        )

    frame_numbers = sorted(frame_paths)
    if not frame_numbers:
        raise RuntimeError(f"No image frames found in {image_dir}.")

    if max_frames > 0:
        frame_numbers = frame_numbers[:max_frames]

    print("Loading ground truth...")
    annotations = read_mot_annotations(sequence_dir / "gt" / "gt.txt")
    annotations_by_frame = group_by_frame(annotations)

    ground_truth = {
        (sequence_name, frame): annotations_by_frame.get(frame, [])
        for frame in frame_numbers
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(f"Detection config not found: {CONFIG_PATH}")

    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("model"), dict):
        raise ValueError(f"Invalid model configuration in {CONFIG_PATH}")

    model_config = config["model"]
    print("\nLoading detector...")
    print("Checkpoint:", model_config["checkpoint"])
    print("Prediction confidence floor:", prediction_threshold)

    detector = RTDetrDetector(
        checkpoint=model_config["checkpoint"],
        device=model_config["device"],
        confidence_threshold=prediction_threshold,
        use_fp16=False,
        local_files_only=True,
    )

    # Warm up on each of the first few frames. These frames are processed
    # again below and remain part of the evaluation dataset.
    warmup_count = min(5, len(frame_numbers))
    print(f"\nWarming up model with {warmup_count} frames...")

    for frame_number in frame_numbers[:warmup_count]:
        with Image.open(frame_paths[frame_number]) as source:
            warmup_image = source.convert("RGB")
        detector.predict(warmup_image)

    synchronize(detector.device)
    print("Warm-up completed.")

    predictions_by_frame: dict[tuple[str, int], list[Detection]] = {}
    latencies: list[float] = []

    if detector.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(detector.device)

    start_total = perf_counter()

    print("\nStarting inference...")
    print("Sequence:", sequence_name)
    print("Frames:", len(frame_numbers))

    for index, frame_number in enumerate(frame_numbers, start=1):
        image_path = frame_paths[frame_number]
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        synchronize(detector.device)
        start = perf_counter()
        detections = detector.predict(image)
        synchronize(detector.device)

        latency_ms = (perf_counter() - start) * 1000
        latencies.append(latency_ms)

        # Retain person detections; evaluator applies its confidence threshold.
        person_detections = [
            detection
            for detection in detections
            if detection.label.casefold() == "person"
        ]
        predictions_by_frame[(sequence_name, frame_number)] = person_detections

        frame_gt = annotations_by_frame.get(frame_number, [])
        if frame_number in visualization_frames:
            comparison = draw_comparison(
                image,
                person_detections,
                frame_gt,
                visualization_threshold=0.30,
            )
            visualization_path = (
                output_dir / f"frame_{frame_number:06d}_comparison.jpg"
            )
            comparison.save(visualization_path, quality=95)

        if index % 10 == 0 or index == len(frame_numbers):
            total_person_detections = sum(
                len(items) for items in predictions_by_frame.values()
            )
            print(
                f"Processed {index}/{len(frame_numbers)} frames | "
                f"person detections: {total_person_detections}"
            )

    total_elapsed = perf_counter() - start_total
    print("\nCalculating AP metrics...")

    evaluation = evaluate_mot17_pedestrian_ap(
        ground_truth=ground_truth,
        predictions=predictions_by_frame,
        confidence_threshold=evaluation_threshold,
        person_label="person",
    )

    sorted_latencies = sorted(latencies)
    p95_index = math.ceil(0.95 * len(sorted_latencies)) - 1

    benchmark = {
        "sequence": sequence_name,
        "frames_processed": len(frame_numbers),
        # This elapsed time includes image loading and optional visualization.
        "total_inference_time_sec": total_elapsed,
        "mean_latency_ms": mean(latencies),
        "median_latency_ms": median(latencies),
        "p95_latency_ms": sorted_latencies[p95_index],
        "effective_fps": len(frame_numbers) / total_elapsed,
        "device": str(detector.device),
        "precision": "FP32",
        "prediction_confidence_floor": prediction_threshold,
        "evaluation_confidence_threshold": evaluation_threshold,
        "warmup_frames": warmup_count,
    }

    if detector.device.type == "cuda":
        benchmark["peak_gpu_memory_allocated_gb"] = (
            torch.cuda.max_memory_allocated(detector.device) / (1024**3)
        )
        benchmark["peak_gpu_memory_reserved_gb"] = (
            torch.cuda.max_memory_reserved(detector.device) / (1024**3)
        )

    evaluation["sequence"] = sequence_name
    evaluation["benchmark"] = benchmark

    prediction_records = [
        {
            "sequence": sequence,
            "frame": frame,
            "detections": [detection.to_dict() for detection in detections],
        }
        for (sequence, frame), detections in predictions_by_frame.items()
    ]

    prediction_path = output_dir / f"{sequence_name}_predictions.json"
    _write_json_atomically(prediction_path, prediction_records)

    evaluation_path = output_dir / f"{sequence_name}_evaluation.json"
    save_evaluation_report(evaluation, evaluation_path)

    print("\n" + "=" * 65)
    print("MOT17 SEQUENCE RESULTS")
    print("=" * 65)
    print("Sequence:", sequence_name)
    print("Frames:", len(frame_numbers))
    print("Ground-truth pedestrians:", evaluation["num_ground_truth_pedestrians"])
    print("Person predictions:", evaluation["num_person_predictions_evaluated"])
    print("AP50:", round(evaluation["ap50"], 6))
    print("mAP50-95:", round(evaluation["map50_95"], 6))
    print("Mean latency:", round(benchmark["mean_latency_ms"], 3), "ms")
    print("p95 latency:", round(benchmark["p95_latency_ms"], 3), "ms")
    print("Effective FPS:", round(benchmark["effective_fps"], 3))
    print("\nPredictions:", prediction_path)
    print("Evaluation:", evaluation_path)

    return evaluation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run OmniTrack MOT17 pedestrian detection evaluation."
    )
    parser.add_argument(
        "--sequence",
        default="MOT17-11-FRCNN",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=100,
        help="Maximum chronological frames. Use 0 for the complete sequence.",
    )
    parser.add_argument(
        "--prediction-threshold",
        type=float,
        default=0.001,
    )
    parser.add_argument(
        "--evaluation-threshold",
        type=float,
        default=0.30,
    )
    parser.add_argument(
        "--visualization-frames",
        type=str,
        default="1,50,100",
    )

    args = parser.parse_args()

    if args.max_frames < 0:
        parser.error("--max-frames cannot be negative.")
    if not 0.0 <= args.prediction_threshold <= 1.0:
        parser.error("--prediction-threshold must be between 0 and 1.")
    if not 0.0 <= args.evaluation_threshold <= 1.0:
        parser.error("--evaluation-threshold must be between 0 and 1.")

    try:
        visualization_frames = parse_frame_numbers(args.visualization_frames)
    except ValueError as exc:
        parser.error(str(exc))

    run_sequence(
        sequence_name=args.sequence,
        dataset_root=args.dataset_root,
        output_dir=args.output_dir / args.sequence,
        max_frames=args.max_frames,
        prediction_threshold=args.prediction_threshold,
        evaluation_threshold=args.evaluation_threshold,
        visualization_frames=visualization_frames,
    )


if __name__ == "__main__":
    main()
