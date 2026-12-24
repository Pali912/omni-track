"""Resumable full MOT17 pedestrian detection benchmark."""

import argparse
import json
from pathlib import Path

from omnitrack.detection.mot17_dataset import (
    MOT17_TRAIN_FRCNN_SEQUENCES,
)
from omnitrack.detection.mot17_inference import run_sequence

DEFAULT_DATASET = Path(
    r"D:\omni-track-data\datasets\MOT17"
)

DEFAULT_OUTPUT = Path(
    r"D:\omni-track-data\outputs\detection\mot17_full"
)


def save_json(path: Path, data: dict) -> None:
    """Atomically save JSON to avoid partially written reports."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(data, indent=4, allow_nan=False),
        encoding="utf-8",
    )

    temporary.replace(path)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run resumable MOT17 detection evaluation."
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET,
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--run-name",
        default="full_frcnn_rtdetr_r18_fp32",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="0 means the complete sequence.",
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
        "--sequences",
        default=",".join(MOT17_TRAIN_FRCNN_SEQUENCES),
    )

    parser.add_argument(
        "--visualization-frames",
        default="1,100,500",
    )

    args = parser.parse_args()

    if args.max_frames < 0:
        parser.error("--max-frames cannot be negative.")

    if not 0.0 <= args.prediction_threshold <= 1.0:
        parser.error("Invalid prediction threshold.")

    if not 0.0 <= args.evaluation_threshold <= 1.0:
        parser.error("Invalid evaluation threshold.")

    if (
        not args.run_name
        or Path(args.run_name).name != args.run_name
        or args.run_name in {".", ".."}
    ):
        parser.error("--run-name must be a single directory name.")

    selected_sequences = [
        item.strip()
        for item in args.sequences.split(",")
        if item.strip()
    ]

    if not selected_sequences:
        parser.error("No sequences selected.")

    if len(set(selected_sequences)) != len(selected_sequences):
        parser.error("Duplicate sequences specified.")

    invalid_sequences = [
        item
        for item in selected_sequences
        if item not in MOT17_TRAIN_FRCNN_SEQUENCES
    ]

    if invalid_sequences:
        parser.error(
            f"Unsupported sequences: {invalid_sequences}"
        )

    visualization_frames = {
        int(item.strip())
        for item in args.visualization_frames.split(",")
        if item.strip()
    }

    if any(frame < 1 for frame in visualization_frames):
        parser.error("Visualization frame numbers must be positive.")

    run_dir = args.output_root / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "dataset": "MOT17",
        "variant": "FRCNN",
        "model": "PekingU/rtdetr_r18vd",
        "precision": "FP32",
        "max_frames": args.max_frames,
        "prediction_threshold": args.prediction_threshold,
        "evaluation_threshold": args.evaluation_threshold,
        "sequences": selected_sequences,
        "visualization_frames": sorted(visualization_frames),
    }

    config_path = run_dir / "run_config.json"
    progress_path = run_dir / "progress.json"

    # Never silently reuse results from another configuration.
    if config_path.exists():
        existing_config = load_json(config_path)

        if existing_config != config:
            raise RuntimeError(
                "Existing run configuration differs. "
                "Choose a new --run-name to start a separate experiment."
            )
    else:
        existing_results = any(
            (run_dir / sequence / f"{sequence}_evaluation.json").exists()
            for sequence in selected_sequences
        )

        if existing_results:
            raise RuntimeError(
                "Results exist without a run configuration. "
                "Inspect them before continuing."
            )

        save_json(config_path, config)

    completed = {}

    if progress_path.exists():
        old_progress = load_json(progress_path)

        if old_progress.get("config") != config:
            raise RuntimeError("Progress configuration mismatch.")

        completed = old_progress.get("completed_sequences", {})

    print("=" * 70)
    print("OMNITRACK FULL MOT17 BENCHMARK")
    print("=" * 70)

    print("Run:", args.run_name)
    print("Sequences:", len(selected_sequences))
    print("Frames per sequence:", args.max_frames or "ALL")
    print("Completed already:", len(completed))

    for index, sequence in enumerate(selected_sequences, start=1):

        print("\n" + "-" * 70)
        print(f"[{index}/{len(selected_sequences)}] {sequence}")
        print("-" * 70)

        sequence_dir = run_dir / sequence

        prediction_path = (
            sequence_dir / f"{sequence}_predictions.json"
        )

        evaluation_path = (
            sequence_dir / f"{sequence}_evaluation.json"
        )

        # Resume completed sequences.
        if prediction_path.is_file() and evaluation_path.is_file():
            report = load_json(evaluation_path)

            completed[sequence] = {
                "status": "complete",
                "evaluation_file": str(evaluation_path),
                "prediction_file": str(prediction_path),
                "ap50": report["ap50"],
                "map50_95": report["map50_95"],
            }

            print("Sequence already completed. Skipping inference.")

        else:
            report = run_sequence(
                sequence_name=sequence,
                dataset_root=args.dataset_root,
                output_dir=sequence_dir,
                max_frames=args.max_frames,
                prediction_threshold=args.prediction_threshold,
                evaluation_threshold=args.evaluation_threshold,
                visualization_frames=visualization_frames,
            )

            completed[sequence] = {
                "status": "complete",
                "evaluation_file": str(evaluation_path),
                "prediction_file": str(prediction_path),
                "ap50": report["ap50"],
                "map50_95": report["map50_95"],
            }

        # Save progress after every completed sequence.
        save_json(
            progress_path,
            {
                "config": config,
                "completed_sequences": completed,
                "completed_count": len(completed),
                "total_sequences": len(selected_sequences),
                "status": (
                    "complete"
                    if len(completed) == len(selected_sequences)
                    else "in_progress"
                ),
            },
        )

        print(
            f"Checkpoint saved: "
            f"{len(completed)}/{len(selected_sequences)} sequences"
        )

    print("\n" + "=" * 70)
    print("BENCHMARK RUN FINISHED")
    print("=" * 70)

    for sequence in selected_sequences:
        result = completed[sequence]

        print(
            f"{sequence:20s} "
            f"AP50={result['ap50']:.4f} "
            f"mAP50-95={result['map50_95']:.4f}"
        )

    print("\nProgress file:", progress_path)
    print("Run directory:", run_dir)


if __name__ == "__main__":
    main()