"""Run a reproducible ByteTrack track-lifecycle ablation on MOT17 sequences.

The experiment keeps the selected BT-02 confidence and association settings
fixed, varying only the minimum number of consecutive hits required to confirm
an identity. It reuses cached RT-DETR detections and writes TrackEval-compatible
MOTChallenge results for every (variant, sequence) pair.

The default validation panel is MOT17-02-FRCNN and MOT17-10-FRCNN. Pass
--sequences to run the full seven-sequence MOT17 FRCNN training panel.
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

# BT-02 is the candidate selected from the full seven-sequence threshold study.
# These settings remain fixed so the lifecycle experiment changes min_hits only.
FIXED_PARAMETERS: dict[str, Any] = {
    "track_threshold": 0.50,
    "low_threshold": 0.10,
    "new_track_threshold": 0.50,
    "high_iou_threshold": 0.20,
    "low_iou_threshold": 0.10,
    "max_age": 30,
    "class_aware": True,
}

LIFECYCLE_VARIANTS: dict[str, int] = {
    "LC-01": 3,
    "LC-02": 4,
    "LC-03": 5,
}

SUM_FIELDS = (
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


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object, raising a useful error for malformed files."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read valid JSON from {path}.") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _variant_config(variant: str, min_hits: int) -> dict[str, Any]:
    """Return the complete, immutable-by-convention config for one variant."""
    if variant not in LIFECYCLE_VARIANTS:
        raise ValueError(f"Unknown lifecycle variant: {variant}")
    if min_hits != LIFECYCLE_VARIANTS[variant]:
        raise ValueError(f"min_hits does not match the definition for {variant}.")
    return {
        "tracker": "OmniTrack ByteTrack-style lifecycle ablation",
        "experiment": "MOT-014 ByteTrack track lifecycle ablation",
        "variant": variant,
        **FIXED_PARAMETERS,
        "min_hits": min_hits,
    }


def _summarize_variant(
    variant: str,
    variant_config: dict[str, Any],
    sequence_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate descriptive counters without presenting them as accuracy."""
    aggregate: dict[str, Any] = {
        "variant": variant,
        "configuration": variant_config,
        "sequences": [item["sequence"] for item in sequence_summaries],
        "sequence_summaries": sequence_summaries,
        "metrics_note": (
            "Descriptive tracker diagnostics only. Calculate HOTA, MOTA, IDF1 "
            "and identity switches separately with TrackEval."
        ),
    }
    for field in SUM_FIELDS:
        aggregate[field] = sum(int(item[field]) for item in sequence_summaries)
    return aggregate


def run_lifecycle_ablation(
    *,
    detection_run_dir: Path,
    dataset_root: Path,
    output_dir: Path,
    sequences: tuple[str, ...],
    selected_variants: tuple[str, ...],
    visualization_frames: set[int],
) -> dict[str, Any]:
    """Run lifecycle variants, checkpointing after each completed sequence."""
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
        raise ValueError("At least one lifecycle variant must be selected.")
    if len(set(selected_variants)) != len(selected_variants):
        raise ValueError("Variant list contains duplicates.")
    invalid_variants = sorted(set(selected_variants) - set(LIFECYCLE_VARIANTS))
    if invalid_variants:
        raise ValueError(f"Unknown lifecycle variants: {invalid_variants}")
    if any(frame < 1 for frame in visualization_frames):
        raise ValueError("Visualization frame numbers must be positive.")

    output_dir.mkdir(parents=True, exist_ok=True)
    root_config_path = output_dir / "lifecycle_ablation_config.json"
    root_config = {
        "experiment": "MOT-014 ByteTrack track lifecycle ablation",
        "detection_run_dir": str(detection_run_dir),
        "dataset_root": str(dataset_root),
        "sequences": list(sequences),
        "variants": list(selected_variants),
        "visualization_frames": sorted(visualization_frames),
        "fixed_parameters": FIXED_PARAMETERS,
        "variant_min_hits": {
            variant: LIFECYCLE_VARIANTS[variant] for variant in selected_variants
        },
        "validation_note": (
            "Default validation panel is MOT17-02-FRCNN and MOT17-10-FRCNN. "
            "The full seven-sequence FRCNN panel is part of the MOT17 training "
            "split, not an untouched test set."
        ),
    }

    if not root_config_path.exists() and any(output_dir.iterdir()):
        raise RuntimeError(
            "Output directory is not empty and has no lifecycle configuration. "
            "Choose a new --output-dir to avoid overwriting existing results."
        )
    if root_config_path.exists():
        if _load_json(root_config_path) != root_config:
            raise RuntimeError(
                "A different lifecycle-ablation configuration already exists "
                "in this output directory. Choose a new --output-dir."
            )
    else:
        save_json(root_config_path, root_config)

    all_variant_summaries: list[dict[str, Any]] = []
    for variant in selected_variants:
        config = _variant_config(variant, LIFECYCLE_VARIANTS[variant])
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

        print(f"\n{'=' * 68}\nRunning {variant} (min_hits={config['min_hits']})\n{'=' * 68}")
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
                    track_threshold=FIXED_PARAMETERS["track_threshold"],
                    low_threshold=FIXED_PARAMETERS["low_threshold"],
                    new_track_threshold=FIXED_PARAMETERS["new_track_threshold"],
                    high_iou_threshold=FIXED_PARAMETERS["high_iou_threshold"],
                    low_iou_threshold=FIXED_PARAMETERS["low_iou_threshold"],
                    max_age=FIXED_PARAMETERS["max_age"],
                    min_hits=config["min_hits"],
                    visualization_frames=visualization_frames,
                )
                save_json(summary_path, summary)
                if not result_path.is_file():
                    raise RuntimeError(
                        "The sequence runner returned without creating its expected "
                        f"MOT result file: {result_path}"
                    )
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
        save_json(variant_dir / "lifecycle_ablation_summary.json", variant_summary)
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
    summary_path = output_dir / "lifecycle_ablation_summary.json"
    save_json(summary_path, final_summary)
    print(f"\nLifecycle ablation complete. Summary: {summary_path}")
    return final_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run controlled ByteTrack min_hits lifecycle ablations "
            "on cached MOT17 detections."
        )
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
        default=",".join(LIFECYCLE_VARIANTS),
        help=f"Comma-separated lifecycle variants: {','.join(LIFECYCLE_VARIANTS)}",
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
        run_lifecycle_ablation(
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
