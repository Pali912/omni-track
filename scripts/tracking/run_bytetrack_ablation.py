"""Run a reproducible ByteTrack confidence-threshold ablation on MOT17 sequences.

The default validation panel contains MOT17-02-FRCNN and MOT17-10-FRCNN,
which were challenging for the first SORT/ByteTrack baselines. This is an
exploratory development validation panel, not an untouched test set.

The runner reuses cached RT-DETR detections and writes one TrackEval-compatible
MOTChallenge result file per (variant, sequence).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.tracking.run_bytetrack_mot17 import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_SEQUENCES,
    run_sequence,
    save_json,
)

VALIDATION_SEQUENCES = (
    "MOT17-02-FRCNN",
    "MOT17-10-FRCNN",
)

FIXED_PARAMETERS = {
    "high_iou_threshold": 0.20,
    "low_iou_threshold": 0.10,
    "max_age": 30,
    "min_hits": 3,
    "class_aware": True,
}

# Sequential comparisons isolate one threshold change at a time after BT-01.
ABLATION_VARIANTS: dict[str, dict[str, float]] = {
    "BT-01": {
        "track_threshold": 0.50,
        "low_threshold": 0.10,
        "new_track_threshold": 0.60,
    },
    "BT-02": {
        "track_threshold": 0.50,
        "low_threshold": 0.10,
        "new_track_threshold": 0.50,
    },
    "BT-03": {
        "track_threshold": 0.40,
        "low_threshold": 0.10,
        "new_track_threshold": 0.50,
    },
    "BT-04": {
        "track_threshold": 0.40,
        "low_threshold": 0.05,
        "new_track_threshold": 0.50,
    },
    "BT-05": {
        "track_threshold": 0.40,
        "low_threshold": 0.05,
        "new_track_threshold": 0.40,
    },
}


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read valid JSON from {path}.") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _variant_config(variant: str, thresholds: dict[str, float]) -> dict[str, Any]:
    return {
        "tracker": "OmniTrack ByteTrack-style threshold ablation",
        "variant": variant,
        **thresholds,
        **FIXED_PARAMETERS,
    }


def _summarize_variant(
    variant: str,
    variant_config: dict[str, Any],
    sequence_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    sum_fields = (
        "frames_processed",
        "person_detections_received",
        "high_confidence_detections",
        "low_confidence_detections",
        "detections_below_low_threshold",
        "high_stage_matches",
        "low_stage_matches",
        "new_tracks_created",
        "track_observations_emitted",
        "unique_confirmed_track_ids",
    )
    aggregate: dict[str, Any] = {
        "variant": variant,
        "configuration": variant_config,
        "sequences": [item["sequence"] for item in sequence_summaries],
        "sequence_summaries": sequence_summaries,
        "metrics_note": (
            "Descriptive ByteTrack diagnostics only. Calculate HOTA, MOTA, "
            "IDF1 and identity switches separately with TrackEval."
        ),
    }
    for field in sum_fields:
        aggregate[field] = sum(int(item[field]) for item in sequence_summaries)
    return aggregate


def run_ablation(
    *,
    detection_run_dir: Path,
    dataset_root: Path,
    output_dir: Path,
    sequences: tuple[str, ...],
    selected_variants: tuple[str, ...],
    visualization_frames: set[int],
) -> dict[str, Any]:
    """Run selected threshold variants and checkpoint each sequence."""

    if not detection_run_dir.is_dir():
        raise FileNotFoundError(detection_run_dir)
    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)
    if not sequences:
        raise ValueError("At least one sequence must be selected.")
    if len(set(sequences)) != len(sequences):
        raise ValueError("Sequence list contains duplicates.")
    invalid_sequences = sorted(set(sequences) - set(DEFAULT_SEQUENCES))
    if invalid_sequences:
        raise ValueError(f"Unsupported FRCNN sequences: {invalid_sequences}")
    if not selected_variants:
        raise ValueError("At least one ablation variant must be selected.")
    if len(set(selected_variants)) != len(selected_variants):
        raise ValueError("Variant list contains duplicates.")
    invalid_variants = sorted(set(selected_variants) - set(ABLATION_VARIANTS))
    if invalid_variants:
        raise ValueError(f"Unknown variants: {invalid_variants}")
    if any(frame < 1 for frame in visualization_frames):
        raise ValueError("Visualization frame numbers must be positive.")

    output_dir.mkdir(parents=True, exist_ok=True)
    root_config_path = output_dir / "ablation_config.json"
    if not root_config_path.exists() and any(output_dir.iterdir()):
        raise RuntimeError(
            "Output directory is not empty and has no ablation configuration. "
            "Choose a new --output-dir to avoid overwriting existing results."
        )

    root_config = {
        "experiment": "MOT-011 ByteTrack threshold ablation",
        "detection_run_dir": str(detection_run_dir),
        "dataset_root": str(dataset_root),
        "sequences": list(sequences),
        "variants": list(selected_variants),
        "visualization_frames": sorted(visualization_frames),
        "fixed_parameters": FIXED_PARAMETERS,
        "validation_note": (
            "Default validation panel is MOT17-02-FRCNN and MOT17-10-FRCNN. "
            "This is an exploratory development split, not an untouched test set."
        ),
    }
    if root_config_path.exists():
        if _load_json(root_config_path) != root_config:
            raise RuntimeError(
                "A different ablation configuration already exists in this output directory. "
                "Choose a new --output-dir."
            )
    else:
        save_json(root_config_path, root_config)

    all_variant_summaries: list[dict[str, Any]] = []
    for variant in selected_variants:
        thresholds = ABLATION_VARIANTS[variant]
        config = _variant_config(variant, thresholds)
        variant_dir = output_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        variant_config_path = variant_dir / "run_config.json"
        if variant_config_path.exists():
            if _load_json(variant_config_path) != config:
                raise RuntimeError(f"Configuration mismatch for {variant}.")
        else:
            save_json(variant_config_path, config)

        completed: dict[str, dict[str, Any]] = {}
        progress_path = variant_dir / "progress.json"
        if progress_path.exists():
            previous = _load_json(progress_path)
            if previous.get("configuration") != config:
                raise RuntimeError(f"Progress configuration mismatch for {variant}.")
            raw_completed = previous.get("completed_sequences", {})
            if not isinstance(raw_completed, dict):
                raise ValueError(f"Invalid progress file for {variant}.")
            completed = raw_completed

        print(f"\n{'=' * 68}\nRunning {variant}\n{'=' * 68}")
        for sequence in sequences:
            summary_path = variant_dir / f"{sequence}_bytetrack_summary.json"
            result_path = variant_dir / "mot_results" / f"{sequence}.txt"
            if sequence in completed and summary_path.is_file() and result_path.is_file():
                summary = _load_json(summary_path)
                print(f"{variant} {sequence}: already complete; skipping.")
            else:
                prediction_path = (
                    detection_run_dir / sequence / f"{sequence}_predictions.json"
                )
                summary = run_sequence(
                    sequence=sequence,
                    prediction_path=prediction_path,
                    dataset_root=dataset_root,
                    output_dir=variant_dir,
                    max_frames=0,
                    track_threshold=thresholds["track_threshold"],
                    low_threshold=thresholds["low_threshold"],
                    new_track_threshold=thresholds["new_track_threshold"],
                    high_iou_threshold=FIXED_PARAMETERS["high_iou_threshold"],
                    low_iou_threshold=FIXED_PARAMETERS["low_iou_threshold"],
                    max_age=FIXED_PARAMETERS["max_age"],
                    min_hits=FIXED_PARAMETERS["min_hits"],
                    visualization_frames=visualization_frames,
                )
                save_json(summary_path, summary)
                completed[sequence] = {
                    "status": "complete",
                    "summary_file": str(summary_path),
                    "result_file": str(result_path),
                }
                save_json(
                    progress_path,
                    {
                        "configuration": config,
                        "completed_sequences": completed,
                        "completed_count": len(completed),
                        "total_sequences": len(sequences),
                    },
                )

        sequence_summaries = [
            _load_json(variant_dir / f"{sequence}_bytetrack_summary.json")
            for sequence in sequences
        ]
        variant_summary = _summarize_variant(variant, config, sequence_summaries)
        save_json(variant_dir / "ablation_summary.json", variant_summary)
        all_variant_summaries.append(variant_summary)
        print(
            f"{variant}: frames={variant_summary['frames_processed']:,} "
            f"observations={variant_summary['track_observations_emitted']:,} "
            f"low_matches={variant_summary['low_stage_matches']:,}"
        )

    final_summary = {
        **root_config,
        "variant_summaries": all_variant_summaries,
    }
    summary_path = output_dir / "ablation_summary.json"
    save_json(summary_path, final_summary)
    print(f"\nAblation complete. Summary: {summary_path}")
    return final_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run controlled ByteTrack threshold ablations on cached MOT17 detections."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--sequences",
        default=",".join(VALIDATION_SEQUENCES),
        help="Comma-separated sequence list; defaults to the two-sequence validation panel.",
    )
    parser.add_argument(
        "--variants",
        default=",".join(ABLATION_VARIANTS),
        help=f"Comma-separated variants: {','.join(ABLATION_VARIANTS)}",
    )
    parser.add_argument(
        "--visualization-frames",
        default="",
        help="Optional comma-separated frame numbers to visualize.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    sequences = tuple(item.strip() for item in args.sequences.split(",") if item.strip())
    variants = tuple(item.strip().upper() for item in args.variants.split(",") if item.strip())
    try:
        visualization_frames = {
            int(item.strip())
            for item in args.visualization_frames.split(",")
            if item.strip()
        }
        if any(frame < 1 for frame in visualization_frames):
            raise ValueError("Visualization frame numbers must be positive.")
    except ValueError as exc:
        parser.error(str(exc))

    try:
        run_ablation(
            detection_run_dir=args.run_dir,
            dataset_root=args.dataset_root,
            output_dir=args.output_dir,
            sequences=sequences,
            selected_variants=variants,
            visualization_frames=visualization_frames,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
