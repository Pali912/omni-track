"""Tests for the MOT-014 ByteTrack lifecycle-ablation runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.tracking import run_bytetrack_lifecycle_ablation as lifecycle

EXPECTED_COUNTERS = {
    "frames_processed": 10,
    "person_detections_received": 100,
    "high_confidence_detections": 30,
    "low_confidence_detections": 50,
    "detections_below_low_threshold": 20,
    "high_stage_matches": 20,
    "low_stage_matches": 10,
    "new_tracks_created": 5,
    "track_observations_emitted": 25,
    "unique_confirmed_track_ids": 3,
}


def _fake_sequence_runner(**kwargs: Any) -> dict[str, Any]:
    """Create the result file expected from the real sequence runner."""
    result_dir = Path(kwargs["output_dir"]) / "mot_results"
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / f"{kwargs['sequence']}.txt").write_text(
        "1,1,10,10,20,30,0.9,-1,-1,-1\n",
        encoding="utf-8",
    )
    return {"sequence": kwargs["sequence"], **EXPECTED_COUNTERS}


def _make_input_dirs(tmp_path: Path) -> tuple[Path, Path]:
    detection_dir = tmp_path / "detections"
    dataset_dir = tmp_path / "dataset"
    detection_dir.mkdir()
    dataset_dir.mkdir()
    return detection_dir, dataset_dir


def test_lifecycle_variants_change_only_min_hits() -> None:
    assert lifecycle.LIFECYCLE_VARIANTS == {
        "LC-01": 3,
        "LC-02": 4,
        "LC-03": 5,
    }
    assert lifecycle.FIXED_PARAMETERS == {
        "track_threshold": 0.50,
        "low_threshold": 0.10,
        "new_track_threshold": 0.50,
        "high_iou_threshold": 0.20,
        "low_iou_threshold": 0.10,
        "max_age": 30,
        "class_aware": True,
    }


@pytest.mark.parametrize(("variant", "min_hits"), [("LC-01", 3), ("LC-02", 4), ("LC-03", 5)])
def test_variant_config_uses_bt02_and_expected_min_hits(
    variant: str, min_hits: int
) -> None:
    config = lifecycle._variant_config(variant, min_hits)
    assert config["track_threshold"] == 0.50
    assert config["low_threshold"] == 0.10
    assert config["new_track_threshold"] == 0.50
    assert config["high_iou_threshold"] == 0.20
    assert config["low_iou_threshold"] == 0.10
    assert config["max_age"] == 30
    assert config["min_hits"] == min_hits


def test_variant_config_rejects_min_hits_mismatch() -> None:
    with pytest.raises(ValueError, match="does not match"):
        lifecycle._variant_config("LC-02", 3)


def test_lifecycle_summary_aggregates_sequence_counters() -> None:
    config = lifecycle._variant_config("LC-01", 3)
    first = {"sequence": "MOT17-02-FRCNN", **EXPECTED_COUNTERS}
    second = {"sequence": "MOT17-10-FRCNN", **EXPECTED_COUNTERS}
    result = lifecycle._summarize_variant("LC-01", config, [first, second])
    assert result["frames_processed"] == 20
    assert result["low_stage_matches"] == 20
    assert result["track_observations_emitted"] == 50
    assert result["unique_confirmed_track_ids"] == 6
    assert result["sequences"] == ["MOT17-02-FRCNN", "MOT17-10-FRCNN"]
    assert "TrackEval" in result["metrics_note"]


def test_run_rejects_unknown_variant(tmp_path: Path) -> None:
    detection_dir, dataset_dir = _make_input_dirs(tmp_path)
    with pytest.raises(ValueError, match="Unknown lifecycle variants"):
        lifecycle.run_lifecycle_ablation(
            detection_run_dir=detection_dir,
            dataset_root=dataset_dir,
            output_dir=tmp_path / "out",
            sequences=lifecycle.VALIDATION_SEQUENCES,
            selected_variants=("LC-99",),
            visualization_frames=set(),
        )


def test_run_rejects_duplicate_sequences(tmp_path: Path) -> None:
    detection_dir, dataset_dir = _make_input_dirs(tmp_path)
    with pytest.raises(ValueError, match="duplicates"):
        lifecycle.run_lifecycle_ablation(
            detection_run_dir=detection_dir,
            dataset_root=dataset_dir,
            output_dir=tmp_path / "out",
            sequences=("MOT17-02-FRCNN", "MOT17-02-FRCNN"),
            selected_variants=("LC-01",),
            visualization_frames=set(),
        )


def test_run_rejects_duplicate_variants(tmp_path: Path) -> None:
    detection_dir, dataset_dir = _make_input_dirs(tmp_path)
    with pytest.raises(ValueError, match="Variant list contains duplicates"):
        lifecycle.run_lifecycle_ablation(
            detection_run_dir=detection_dir,
            dataset_root=dataset_dir,
            output_dir=tmp_path / "out",
            sequences=lifecycle.VALIDATION_SEQUENCES,
            selected_variants=("LC-01", "LC-01"),
            visualization_frames=set(),
        )


def test_run_rejects_unsupported_sequence(tmp_path: Path) -> None:
    detection_dir, dataset_dir = _make_input_dirs(tmp_path)
    with pytest.raises(ValueError, match="Unsupported FRCNN sequences"):
        lifecycle.run_lifecycle_ablation(
            detection_run_dir=detection_dir,
            dataset_root=dataset_dir,
            output_dir=tmp_path / "out",
            sequences=("MOT17-99-FRCNN",),
            selected_variants=("LC-01",),
            visualization_frames=set(),
        )


def test_run_rejects_nonempty_output_without_config(tmp_path: Path) -> None:
    detection_dir, dataset_dir = _make_input_dirs(tmp_path)
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "unrelated.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not empty"):
        lifecycle.run_lifecycle_ablation(
            detection_run_dir=detection_dir,
            dataset_root=dataset_dir,
            output_dir=output_dir,
            sequences=lifecycle.VALIDATION_SEQUENCES,
            selected_variants=("LC-01",),
            visualization_frames=set(),
        )


def test_run_executes_with_variant_min_hits_and_is_resumable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    detection_dir, dataset_dir = _make_input_dirs(tmp_path)
    output_dir = tmp_path / "out"
    calls: list[dict[str, Any]] = []

    def fake_runner(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return _fake_sequence_runner(**kwargs)

    monkeypatch.setattr(lifecycle, "run_sequence", fake_runner)
    result = lifecycle.run_lifecycle_ablation(
        detection_run_dir=detection_dir,
        dataset_root=dataset_dir,
        output_dir=output_dir,
        sequences=("MOT17-02-FRCNN",),
        selected_variants=("LC-02",),
        visualization_frames=set(),
    )

    assert len(calls) == 1
    assert calls[0]["min_hits"] == 4
    assert calls[0]["track_threshold"] == 0.50
    assert calls[0]["low_threshold"] == 0.10
    assert calls[0]["new_track_threshold"] == 0.50
    assert result["variant_summaries"][0]["configuration"]["min_hits"] == 4
    assert (output_dir / "lifecycle_ablation_summary.json").is_file()
    assert (output_dir / "LC-02" / "mot_results" / "MOT17-02-FRCNN.txt").is_file()

    # A second invocation with the identical configuration must resume/skip.
    lifecycle.run_lifecycle_ablation(
        detection_run_dir=detection_dir,
        dataset_root=dataset_dir,
        output_dir=output_dir,
        sequences=("MOT17-02-FRCNN",),
        selected_variants=("LC-02",),
        visualization_frames=set(),
    )
    assert len(calls) == 1


def test_run_rejects_existing_output_with_different_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    detection_dir, dataset_dir = _make_input_dirs(tmp_path)
    output_dir = tmp_path / "out"
    monkeypatch.setattr(lifecycle, "run_sequence", _fake_sequence_runner)
    lifecycle.run_lifecycle_ablation(
        detection_run_dir=detection_dir,
        dataset_root=dataset_dir,
        output_dir=output_dir,
        sequences=("MOT17-02-FRCNN",),
        selected_variants=("LC-01",),
        visualization_frames=set(),
    )
    with pytest.raises(RuntimeError, match="different lifecycle-ablation configuration"):
        lifecycle.run_lifecycle_ablation(
            detection_run_dir=detection_dir,
            dataset_root=dataset_dir,
            output_dir=output_dir,
            sequences=("MOT17-02-FRCNN",),
            selected_variants=("LC-02",),
            visualization_frames=set(),
        )


def test_run_rejects_corrupt_progress_json(tmp_path: Path) -> None:
    detection_dir, dataset_dir = _make_input_dirs(tmp_path)
    output_dir = tmp_path / "out"
    variant_dir = output_dir / "LC-01"
    variant_dir.mkdir(parents=True)
    config = lifecycle._variant_config("LC-01", 3)
    (output_dir / "lifecycle_ablation_config.json").write_text(
        json.dumps(
            {
                "experiment": "MOT-014 ByteTrack track lifecycle ablation",
                "detection_run_dir": str(detection_dir),
                "dataset_root": str(dataset_dir),
                "sequences": ["MOT17-02-FRCNN"],
                "variants": ["LC-01"],
                "visualization_frames": [],
                "fixed_parameters": lifecycle.FIXED_PARAMETERS,
                "variant_min_hits": {"LC-01": 3},
                "validation_note": (
                    "Default validation panel is MOT17-02-FRCNN and MOT17-10-FRCNN. "
                    "The full seven-sequence FRCNN panel is part of the MOT17 training "
                    "split, not an untouched test set."
                ),
            }
        ),
        encoding="utf-8",
    )
    (variant_dir / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    (variant_dir / "progress.json").write_text("{bad json", encoding="utf-8")

    with pytest.raises(ValueError, match="Could not read valid JSON"):
        lifecycle.run_lifecycle_ablation(
            detection_run_dir=detection_dir,
            dataset_root=dataset_dir,
            output_dir=output_dir,
            sequences=("MOT17-02-FRCNN",),
            selected_variants=("LC-01",),
            visualization_frames=set(),
        )


def test_parser_exposes_lifecycle_variants() -> None:
    parser = lifecycle.build_parser()
    help_text = parser.format_help()
    assert "LC-01,LC-02,LC-03" in help_text
    assert "min_hits" in help_text
