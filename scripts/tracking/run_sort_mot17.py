"""Run the SORT baseline on saved MOT17 detector predictions."""

from __future__ import annotations

import argparse
import configparser
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

from omnitrack.detection.detector import Detection
from omnitrack.tracking.mot_result_writer import write_motchallenge_results
from omnitrack.tracking.sort_tracker import SortTracker

DEFAULT_DATASET_ROOT = Path(r"D:\omni-track-data\datasets\MOT17")


def _parse_frame_list(value: str) -> set[int]:
    if not value.strip():
        return set()
    try:
        frames = {int(part.strip()) for part in value.split(",") if part.strip()}
    except ValueError as exc:
        raise ValueError("Visualization frames must be comma-separated integers.") from exc
    if any(frame < 1 for frame in frames):
        raise ValueError("Visualization frame numbers must be positive.")
    return frames


def _load_sequence_dimensions(dataset_root: Path, sequence: str) -> tuple[int, int]:
    seqinfo_path = dataset_root / "train" / sequence / "seqinfo.ini"
    if not seqinfo_path.is_file():
        raise FileNotFoundError(seqinfo_path)
    parser = configparser.ConfigParser()
    parser.read(seqinfo_path, encoding="utf-8")
    try:
        width = parser.getint("Sequence", "imWidth")
        height = parser.getint("Sequence", "imHeight")
    except (configparser.Error, ValueError) as exc:
        raise ValueError(f"Invalid image dimensions in {seqinfo_path}.") from exc
    if width < 1 or height < 1:
        raise ValueError(f"Invalid image dimensions in {seqinfo_path}.")
    return width, height


def _load_sequence_frames(prediction_path: Path, sequence: str) -> dict[int, list[Detection]]:
    if not prediction_path.is_file():
        raise FileNotFoundError(prediction_path)
    records = json.loads(prediction_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {prediction_path}.")

    frames: dict[int, list[Detection]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each prediction record must be a JSON object.")
        if record.get("sequence") != sequence:
            raise ValueError(
                f"Prediction file {prediction_path} contains an unexpected sequence."
            )
        frame_number = record.get("frame")
        if isinstance(frame_number, bool) or not isinstance(frame_number, int) or frame_number < 1:
            raise ValueError("Prediction frame numbers must be positive integers.")
        if frame_number in frames:
            raise ValueError(f"Duplicate prediction record for frame {frame_number}.")
        raw_detections = record.get("detections")
        if not isinstance(raw_detections, list):
            raise ValueError(f"Frame {frame_number} detections must be a list.")
        detections = []
        for item in raw_detections:
            if not isinstance(item, dict):
                raise ValueError("Each detection must be a JSON object.")
            detections.append(Detection(**item))
        frames[frame_number] = detections

    if not frames:
        raise ValueError(f"No frame records found in {prediction_path}.")
    return dict(sorted(frames.items()))


def _draw_tracks(
    image_path: Path,
    output_path: Path,
    tracks,
) -> None:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for track in tracks:
        x1, y1, x2, y2 = track.bbox
        draw.rectangle((x1, y1, x2, y2), outline="#00CC66", width=3)
        draw.text(
            (max(0, x1), max(0, y1)),
            f"ID {track.track_id} {track.confidence:.2f}",
            fill="#00CC66",
            font=font,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=95)


def _save_json(path: Path, payload: dict) -> None:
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
    iou_threshold: float,
    max_age: int,
    min_hits: int,
    detection_threshold: float,
    visualization_frames: set[int],
) -> dict:
    """Run SORT over one sequence of cached detections."""

    frames = _load_sequence_frames(prediction_path, sequence)
    frame_numbers = list(frames)
    if max_frames > 0:
        frame_numbers = frame_numbers[:max_frames]
    if not frame_numbers:
        raise RuntimeError(f"No frames selected for {sequence}.")

    image_width, image_height = _load_sequence_dimensions(dataset_root, sequence)
    seqinfo = configparser.ConfigParser()
    seqinfo.read(dataset_root / "train" / sequence / "seqinfo.ini", encoding="utf-8")
    image_directory = seqinfo.get("Sequence", "imDir", fallback="img1")
    image_dir = dataset_root / "train" / sequence / image_directory
    image_extension = seqinfo.get("Sequence", "imExt", fallback=".jpg")
    if not image_extension.startswith("."):
        image_extension = "." + image_extension

    tracker = SortTracker(
        iou_threshold=iou_threshold,
        max_age=max_age,
        min_hits=min_hits,
        class_aware=True,
    )

    observations = []
    observations_by_id: dict[int, list[int]] = defaultdict(list)
    detections_seen = 0
    visualized = set()
    visualization_dir = output_dir / "visualizations" / sequence

    print(f"Processing {sequence}: {len(frame_numbers)} frames")
    for index, frame_number in enumerate(frame_numbers, start=1):
        frame_detections = [
            detection
            for detection in frames[frame_number]
            if detection.label.casefold() == "person"
            and detection.confidence >= detection_threshold
        ]
        detections_seen += len(frame_detections)
        visible_tracks = tracker.update(frame_detections)

        for track in visible_tracks:
            observations.append((frame_number, track))
            observations_by_id[track.track_id].append(frame_number)

        if frame_number in visualization_frames:
            image_path = image_dir / f"{frame_number:06d}{image_extension}"
            if image_path.is_file():
                _draw_tracks(
                    image_path,
                    visualization_dir / f"frame_{frame_number:06d}_sort.jpg",
                    visible_tracks,
                )
                visualized.add(frame_number)

        if index % 100 == 0 or index == len(frame_numbers):
            print(
                f"  {index}/{len(frame_numbers)} frames | "
                f"detections={detections_seen:,} | "
                f"visible track observations={len(observations):,}"
            )

    mot_path = output_dir / "mot_results" / f"{sequence}.txt"
    write_motchallenge_results(
        mot_path,
        observations,
        image_size=(image_width, image_height),
    )

    track_lengths = [len(frame_list) for frame_list in observations_by_id.values()]
    summary = {
        "sequence": sequence,
        "frames_processed": len(frame_numbers),
        "first_frame": frame_numbers[0],
        "last_frame": frame_numbers[-1],
        "detections_after_threshold": detections_seen,
        "track_observations_emitted": len(observations),
        "unique_confirmed_track_ids": len(observations_by_id),
        "mean_observations_per_track": mean(track_lengths) if track_lengths else 0.0,
        "max_observations_per_track": max(track_lengths, default=0),
        "iou_threshold": iou_threshold,
        "max_age": max_age,
        "min_hits": min_hits,
        "detection_threshold": detection_threshold,
        "visualized_frames": sorted(visualized),
        "motchallenge_result_file": str(mot_path),
        "metrics_note": (
            "Track counts and observations are descriptive diagnostics, not MOTA, IDF1, or HOTA."
        ),
    }
    _save_json(output_dir / f"{sequence}_sort_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the OmniTrack SORT baseline on cached MOT17 detections."
    )
    parser.add_argument(
    "--run-dir",
    type=Path,
    required=True,
    help=(
        "Detection run directory containing per-sequence "
        "prediction JSON files."
    ),
)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--sequence", default=None,
                        help="Optional single sequence, e.g. MOT17-11-FRCNN.")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Maximum chronological frames; 0 processes every saved frame.")
    parser.add_argument("--iou-threshold", type=float, default=0.30)
    parser.add_argument("--max-age", type=int, default=30)
    parser.add_argument("--min-hits", type=int, default=3)
    parser.add_argument("--detection-threshold", type=float, default=0.001)
    parser.add_argument("--visualization-frames", default="1,50,100")
    args = parser.parse_args()

    if args.max_frames < 0:
        parser.error("--max-frames cannot be negative.")
    if not math.isfinite(args.iou_threshold) or not 0.0 < args.iou_threshold <= 1.0:
        parser.error("--iou-threshold must be finite and in (0, 1].")
    if args.max_age < 0:
        parser.error("--max-age cannot be negative.")
    if args.min_hits < 1:
        parser.error("--min-hits must be at least one.")
    if not math.isfinite(args.detection_threshold) or not 0.0 <= args.detection_threshold <= 1.0:
        parser.error("--detection-threshold must be finite and in [0, 1].")
    try:
        visualization_frames = _parse_frame_list(args.visualization_frames)
    except ValueError as exc:
        parser.error(str(exc))

    if not args.run_dir.is_dir():
        parser.error(f"Detection run directory does not exist: {args.run_dir}")
    output_dir = args.output_dir or (args.run_dir / "sort_tracking")

    if args.sequence:
        sequences = [args.sequence]
    else:
        sequences = sorted(
            path.name.removesuffix("_predictions.json")
            for path in args.run_dir.glob("*/*_predictions.json")
        )
    if not sequences:
        parser.error("No prediction JSON files found in the run directory.")

    summaries = []
    for sequence in sequences:
        prediction_path = (
            args.run_dir / sequence / f"{sequence}_predictions.json"
        )
        summaries.append(
            run_sequence(
                sequence=sequence,
                prediction_path=prediction_path,
                dataset_root=args.dataset_root,
                output_dir=output_dir,
                max_frames=args.max_frames,
                iou_threshold=args.iou_threshold,
                max_age=args.max_age,
                min_hits=args.min_hits,
                detection_threshold=args.detection_threshold,
                visualization_frames=visualization_frames,
            )
        )

    aggregate = {
        "tracker": "OmniTrack SORT baseline",
        "sequences": len(summaries),
        "frames_processed": sum(item["frames_processed"] for item in summaries),
        "track_observations_emitted": sum(
            item["track_observations_emitted"] for item in summaries
        ),
        "unique_track_ids_across_sequences": sum(
            item["unique_confirmed_track_ids"] for item in summaries
        ),
        "configuration": {
            "iou_threshold": args.iou_threshold,
            "max_age": args.max_age,
            "min_hits": args.min_hits,
            "detection_threshold": args.detection_threshold,
        },
        "sequence_summaries": summaries,
        "metrics_note": (
            "This run writes MOTChallenge-format tracks and descriptive counts. "
            "Official tracking metrics must be computed separately with a validated evaluator."
        ),
    }
    _save_json(output_dir / "sort_run_summary.json", aggregate)

    print("\n" + "=" * 68)
    print("OMNITRACK SORT RUN COMPLETE")
    print("=" * 68)
    for item in summaries:
        print(
            f"{item['sequence']:20s} "
            f"frames={item['frames_processed']:5d} "
            f"track_ids={item['unique_confirmed_track_ids']:5d} "
            f"observations={item['track_observations_emitted']:7d}"
        )
    print("Total frames:", aggregate["frames_processed"])
    print("Result directory:", output_dir)
    print("Aggregate summary:", output_dir / "sort_run_summary.json")


if __name__ == "__main__":
    main()
