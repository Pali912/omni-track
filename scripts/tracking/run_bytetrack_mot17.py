"""Run OmniTrack ByteTrack-style tracking on cached MOT17 detections.

The input prediction JSON is produced by the existing RT-DETR MOT17 inference
pipeline. Detections are passed to ByteTrack with their original confidence
scores so its high- and low-confidence association stages can operate.
"""

from __future__ import annotations

import argparse
import configparser
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from omnitrack.detection.detector import Detection
from omnitrack.tracking.byte_tracker import ByteTrack, ByteTrackResult
from omnitrack.tracking.mot_result_writer import write_motchallenge_results

DEFAULT_DATASET_ROOT = Path(r"D:\omni-track-data\datasets\MOT17")
DEFAULT_SEQUENCES = (
    "MOT17-02-FRCNN",
    "MOT17-04-FRCNN",
    "MOT17-05-FRCNN",
    "MOT17-09-FRCNN",
    "MOT17-10-FRCNN",
    "MOT17-11-FRCNN",
    "MOT17-13-FRCNN",
)


def parse_frame_list(value: str) -> set[int]:
    """Parse comma-separated, one-based frame numbers."""

    if not value.strip():
        return set()
    try:
        frames = {int(part.strip()) for part in value.split(",") if part.strip()}
    except ValueError as exc:
        raise ValueError("Visualization frames must be comma-separated integers.") from exc
    if any(frame < 1 for frame in frames):
        raise ValueError("Visualization frame numbers must be positive.")
    return frames


def load_sequence_info(
    dataset_root: Path, sequence: str
) -> tuple[int, int, int, str, str, Path]:
    """Load sequence dimensions, length and image location from seqinfo.ini."""

    sequence_dir = dataset_root / "train" / sequence
    seqinfo_path = sequence_dir / "seqinfo.ini"
    if not seqinfo_path.is_file():
        raise FileNotFoundError(seqinfo_path)

    parser = configparser.ConfigParser()
    parser.read(seqinfo_path, encoding="utf-8")
    if not parser.has_section("Sequence"):
        raise ValueError(f"Missing [Sequence] section in {seqinfo_path}.")

    try:
        section = parser["Sequence"]
        width = section.getint("imWidth")
        height = section.getint("imHeight")
        sequence_length = section.getint("seqLength")
        image_directory = section.get("imDir", fallback="img1")
        image_extension = section.get("imExt", fallback=".jpg")
    except (KeyError, ValueError, configparser.Error) as exc:
        raise ValueError(f"Invalid sequence metadata in {seqinfo_path}.") from exc

    if width < 1 or height < 1 or sequence_length < 1:
        raise ValueError(f"Non-positive dimensions or sequence length in {seqinfo_path}.")
    if not image_extension.startswith("."):
        image_extension = f".{image_extension}"

    image_dir = sequence_dir / image_directory
    return width, height, sequence_length, image_directory, image_extension, image_dir


def load_prediction_frames(
    prediction_path: Path,
    sequence: str,
    *,
    expected_sequence_length: int | None = None,
) -> dict[int, list[Detection]]:
    """Read the cached per-frame Detection JSON for one sequence.

    All person detections are retained here regardless of confidence. ByteTrack
    performs the confidence partitioning internally.
    """

    if not prediction_path.is_file():
        raise FileNotFoundError(prediction_path)

    try:
        records = json.loads(prediction_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {prediction_path}.") from exc

    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {prediction_path}.")

    frames: dict[int, list[Detection]] = {}
    for record_index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Prediction record {record_index} must be an object.")
        if record.get("sequence") != sequence:
            raise ValueError(
                f"Prediction file {prediction_path} contains an unexpected sequence."
            )

        frame_number = record.get("frame")
        if (
            isinstance(frame_number, bool)
            or not isinstance(frame_number, int)
            or frame_number < 1
        ):
            raise ValueError("Prediction frame numbers must be positive integers.")
        if frame_number in frames:
            raise ValueError(f"Duplicate prediction record for frame {frame_number}.")

        raw_detections = record.get("detections")
        if not isinstance(raw_detections, list):
            raise ValueError(f"Frame {frame_number} detections must be a list.")

        detections: list[Detection] = []
        for detection_index, item in enumerate(raw_detections):
            if not isinstance(item, dict):
                raise ValueError(
                    f"Frame {frame_number}, detection {detection_index} must be an object."
                )
            try:
                detection = Detection(**item)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid detection in frame {frame_number}, index {detection_index}."
                ) from exc
            if detection.label.casefold() == "person":
                detections.append(detection)

        frames[frame_number] = detections

    if not frames:
        raise ValueError(f"No frame records found in {prediction_path}.")

    frames = dict(sorted(frames.items()))
    frame_numbers = list(frames)
    if frame_numbers != list(range(1, len(frame_numbers) + 1)):
        raise ValueError(
            f"Prediction frames for {sequence} must be contiguous and start at frame 1."
        )
    if (
        expected_sequence_length is not None
        and len(frames) != expected_sequence_length
    ):
        raise ValueError(
            f"Prediction file for {sequence} contains {len(frames)} frames; "
            f"seqinfo.ini declares {expected_sequence_length}."
        )
    return frames


def draw_tracks(
    image_path: Path,
    output_path: Path,
    tracks: tuple,
) -> None:
    """Render confirmed ByteTrack observations on the original frame."""

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for track in tracks:
        x1, y1, x2, y2 = track.bbox
        draw.rectangle((x1, y1, x2, y2), outline="#00CC66", width=3)
        draw.text(
            (max(0, int(x1)), max(0, int(y1))),
            f"ID {track.track_id} {track.confidence:.2f}",
            fill="#00CC66",
            font=font,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=95)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a JSON report."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def run_sequence(
    *,
    sequence: str,
    prediction_path: Path,
    dataset_root: Path,
    output_dir: Path,
    max_frames: int,
    track_threshold: float,
    low_threshold: float,
    new_track_threshold: float,
    high_iou_threshold: float,
    low_iou_threshold: float,
    max_age: int,
    min_hits: int,
    visualization_frames: set[int],
) -> dict[str, Any]:
    """Run ByteTrack over one sequence of cached detector predictions."""

    (
        image_width,
        image_height,
        sequence_length,
        _image_directory,
        image_extension,
        image_dir,
    ) = load_sequence_info(dataset_root, sequence)

    frames = load_prediction_frames(
        prediction_path,
        sequence,
        expected_sequence_length=sequence_length if max_frames == 0 else None,
    )
    frame_numbers = list(frames)
    if max_frames > 0:
        frame_numbers = frame_numbers[:max_frames]
    if not frame_numbers:
        raise RuntimeError(f"No frames selected for {sequence}.")

    tracker = ByteTrack(
        track_threshold=track_threshold,
        low_threshold=low_threshold,
        new_track_threshold=new_track_threshold,
        high_iou_threshold=high_iou_threshold,
        low_iou_threshold=low_iou_threshold,
        max_age=max_age,
        min_hits=min_hits,
        class_aware=True,
    )

    observations = []
    observations_by_id: dict[int, list[int]] = defaultdict(list)
    detections_seen = 0
    high_detections = 0
    low_detections = 0
    dropped_detections = 0
    high_matches = 0
    low_matches = 0
    new_tracks_created = 0
    visualized: set[int] = set()
    visualization_dir = output_dir / "visualizations" / sequence

    print(f"Processing {sequence}: {len(frame_numbers)} frames")
    for index, frame_number in enumerate(frame_numbers, start=1):
        frame_detections = frames[frame_number]
        detections_seen += len(frame_detections)
        result: ByteTrackResult = tracker.update(frame_detections)

        high_detections += len(result.high_detection_indices)
        low_detections += len(result.low_detection_indices)
        dropped_detections += len(result.dropped_detection_indices)
        high_matches += len(result.high_matches)
        low_matches += len(result.low_matches)
        new_tracks_created += len(result.new_track_ids)

        for track in result.tracks:
            observations.append((frame_number, track))
            observations_by_id[track.track_id].append(frame_number)

        if frame_number in visualization_frames:
            image_path = image_dir / f"{frame_number:06d}{image_extension}"
            if image_path.is_file():
                draw_tracks(
                    image_path,
                    visualization_dir / f"frame_{frame_number:06d}_bytetrack.jpg",
                    result.tracks,
                )
                visualized.add(frame_number)

        if index % 100 == 0 or index == len(frame_numbers):
            print(
                f"  {index}/{len(frame_numbers)} frames | "
                f"detections={detections_seen:,} | "
                f"high={high_detections:,} low={low_detections:,} "
                f"dropped={dropped_detections:,} | "
                f"visible observations={len(observations):,}"
            )

    result_path = output_dir / "mot_results" / f"{sequence}.txt"
    write_motchallenge_results(
        result_path,
        observations,
        image_size=(image_width, image_height),
    )

    track_lengths = [len(frame_list) for frame_list in observations_by_id.values()]
    summary: dict[str, Any] = {
        "sequence": sequence,
        "frames_processed": len(frame_numbers),
        "first_frame": frame_numbers[0],
        "last_frame": frame_numbers[-1],
        "person_detections_received": detections_seen,
        "high_confidence_detections": high_detections,
        "low_confidence_detections": low_detections,
        "detections_below_low_threshold": dropped_detections,
        "high_stage_matches": high_matches,
        "low_stage_matches": low_matches,
        "new_tracks_created": new_tracks_created,
        "track_observations_emitted": len(observations),
        "unique_confirmed_track_ids": len(observations_by_id),
        "mean_observations_per_track": mean(track_lengths) if track_lengths else 0.0,
        "max_observations_per_track": max(track_lengths, default=0),
        "configuration": {
            "track_threshold": track_threshold,
            "low_threshold": low_threshold,
            "new_track_threshold": new_track_threshold,
            "high_iou_threshold": high_iou_threshold,
            "low_iou_threshold": low_iou_threshold,
            "max_age": max_age,
            "min_hits": min_hits,
            "class_aware": True,
        },
        "visualized_frames": sorted(visualized),
        "motchallenge_result_file": str(result_path),
        "metrics_note": (
            "Track counts and stage matches are descriptive diagnostics, not "
            "MOTA, IDF1, or HOTA. Evaluate the MOT result files with TrackEval."
        ),
    }
    save_json(output_dir / f"{sequence}_bytetrack_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run OmniTrack's two-stage ByteTrack-style tracker on cached MOT17 detections."
        )
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Detection run directory containing per-sequence prediction JSON files.",
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--sequence", default=None)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--track-threshold", type=float, default=0.50)
    parser.add_argument("--low-threshold", type=float, default=0.10)
    parser.add_argument("--new-track-threshold", type=float, default=0.60)
    parser.add_argument("--high-iou-threshold", type=float, default=0.20)
    parser.add_argument("--low-iou-threshold", type=float, default=0.10)
    parser.add_argument("--max-age", type=int, default=30)
    parser.add_argument("--min-hits", type=int, default=3)
    parser.add_argument("--visualization-frames", default="1,50,100")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.max_frames < 0:
        parser.error("--max-frames cannot be negative.")
    if args.max_age < 0:
        parser.error("--max-age cannot be negative.")
    if args.min_hits < 1:
        parser.error("--min-hits must be at least one.")
    score_values = {
        "track-threshold": args.track_threshold,
        "low-threshold": args.low_threshold,
        "new-track-threshold": args.new_track_threshold,
    }
    for name, value in score_values.items():
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            parser.error(f"--{name} must be finite and in [0, 1].")
    if args.low_threshold >= args.track_threshold:
        parser.error("--low-threshold must be lower than --track-threshold.")
    if args.new_track_threshold < args.track_threshold:
        parser.error("--new-track-threshold must be >= --track-threshold.")
    for name, value in {
        "high-iou-threshold": args.high_iou_threshold,
        "low-iou-threshold": args.low_iou_threshold,
    }.items():
        if not math.isfinite(value) or not 0.0 < value <= 1.0:
            parser.error(f"--{name} must be finite and in (0, 1].")
    try:
        visualization_frames = parse_frame_list(args.visualization_frames)
    except ValueError as exc:
        parser.error(str(exc))

    if not args.run_dir.is_dir():
        parser.error(f"Detection run directory does not exist: {args.run_dir}")

    output_dir = args.output_dir or (args.run_dir / "bytetrack")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.sequence:
        sequences = [args.sequence]
    else:
        discovered = {
            path.name.removesuffix("_predictions.json")
            for path in args.run_dir.glob("*/*_predictions.json")
        }
        sequences = [sequence for sequence in DEFAULT_SEQUENCES if sequence in discovered]
        if not sequences:
            sequences = sorted(discovered)
    if not sequences:
        parser.error("No per-sequence prediction JSON files found.")

    configuration = {
        "tracker": "OmniTrack ByteTrack-style two-stage tracker",
        "detection_run_dir": str(args.run_dir),
        "dataset_root": str(args.dataset_root),
        "sequences": sequences,
        "max_frames": args.max_frames,
        "track_threshold": args.track_threshold,
        "low_threshold": args.low_threshold,
        "new_track_threshold": args.new_track_threshold,
        "high_iou_threshold": args.high_iou_threshold,
        "low_iou_threshold": args.low_iou_threshold,
        "max_age": args.max_age,
        "min_hits": args.min_hits,
        "class_aware": True,
    }
    config_path = output_dir / "run_config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != configuration:
            parser.error(
                "Output directory contains a different run configuration. "
                "Choose a new --output-dir for a separate experiment."
            )
    else:
        save_json(config_path, configuration)

    summaries = []
    for sequence in sequences:
        prediction_path = args.run_dir / sequence / f"{sequence}_predictions.json"
        summaries.append(
            run_sequence(
                sequence=sequence,
                prediction_path=prediction_path,
                dataset_root=args.dataset_root,
                output_dir=output_dir,
                max_frames=args.max_frames,
                track_threshold=args.track_threshold,
                low_threshold=args.low_threshold,
                new_track_threshold=args.new_track_threshold,
                high_iou_threshold=args.high_iou_threshold,
                low_iou_threshold=args.low_iou_threshold,
                max_age=args.max_age,
                min_hits=args.min_hits,
                visualization_frames=visualization_frames,
            )
        )

    aggregate = {
        **configuration,
        "frames_processed": sum(item["frames_processed"] for item in summaries),
        "person_detections_received": sum(
            item["person_detections_received"] for item in summaries
        ),
        "high_confidence_detections": sum(
            item["high_confidence_detections"] for item in summaries
        ),
        "low_confidence_detections": sum(
            item["low_confidence_detections"] for item in summaries
        ),
        "detections_below_low_threshold": sum(
            item["detections_below_low_threshold"] for item in summaries
        ),
        "high_stage_matches": sum(item["high_stage_matches"] for item in summaries),
        "low_stage_matches": sum(item["low_stage_matches"] for item in summaries),
        "new_tracks_created": sum(item["new_tracks_created"] for item in summaries),
        "track_observations_emitted": sum(
            item["track_observations_emitted"] for item in summaries
        ),
        "unique_track_ids_across_sequences": sum(
            item["unique_confirmed_track_ids"] for item in summaries
        ),
        "sequence_summaries": summaries,
        "metrics_note": (
            "These are descriptive diagnostics. HOTA, MOTA, IDF1 and identity "
            "switches must be computed separately with TrackEval."
        ),
    }
    summary_path = output_dir / "bytetrack_run_summary.json"
    save_json(summary_path, aggregate)

    print("\n" + "=" * 70)
    print("OMNITRACK BYTETRACK RUN COMPLETE")
    print("=" * 70)
    for item in summaries:
        print(
            f"{item['sequence']:20s} "
            f"frames={item['frames_processed']:5d} "
            f"track_ids={item['unique_confirmed_track_ids']:5d} "
            f"observations={item['track_observations_emitted']:7d} "
            f"low_matches={item['low_stage_matches']:7d}"
        )
    print("Total frames:", aggregate["frames_processed"])
    print("High-stage matches:", aggregate["high_stage_matches"])
    print("Low-stage recovery matches:", aggregate["low_stage_matches"])
    print("Result directory:", output_dir)
    print("Aggregate summary:", summary_path)


if __name__ == "__main__":
    main()
