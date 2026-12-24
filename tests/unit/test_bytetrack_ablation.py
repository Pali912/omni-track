"""Tests for the MOT-011 ByteTrack threshold-ablation configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.tracking.run_bytetrack_ablation import (
    ABLATION_VARIANTS,
    FIXED_PARAMETERS,
    VALIDATION_SEQUENCES,
    _summarize_variant,
    _variant_config,
    run_ablation,
)


def test_ablation_variants_have_valid_threshold_ordering() -> None:
    for thresholds in ABLATION_VARIANTS.values():
        assert 0.0 <= thresholds["low_threshold"] < thresholds["track_threshold"]
        assert thresholds["track_threshold"] <= thresholds["new_track_threshold"] <= 1.0


def test_ablation_keeps_motion_and_association_parameters_fixed() -> None:
    assert FIXED_PARAMETERS == {
        "high_iou_threshold": 0.20,
        "low_iou_threshold": 0.10,
        "max_age": 30,
        "min_hits": 3,
        "class_aware": True,
    }


def test_validation_panel_is_explicit_and_sequence_local() -> None:
    assert VALIDATION_SEQUENCES == ("MOT17-02-FRCNN", "MOT17-10-FRCNN")
    assert len(set(VALIDATION_SEQUENCES)) == len(VALIDATION_SEQUENCES)


def test_variant_config_contains_thresholds_and_fixed_parameters() -> None:
    config = _variant_config("BT-01", ABLATION_VARIANTS["BT-01"])
    assert config["track_threshold"] == 0.50
    assert config["low_threshold"] == 0.10
    assert config["new_track_threshold"] == 0.60
    assert config["high_iou_threshold"] == 0.20
    assert config["max_age"] == 30


def test_variant_summary_aggregates_sequence_counts() -> None:
    config = _variant_config("BT-01", ABLATION_VARIANTS["BT-01"])
    rows = [
        {
            "sequence": "MOT17-02-FRCNN",
            "frames_processed": 600,
            "person_detections_received": 1000,
            "high_confidence_detections": 200,
            "low_confidence_detections": 500,
            "detections_below_low_threshold": 300,
            "high_stage_matches": 150,
            "low_stage_matches": 50,
            "new_tracks_created": 20,
            "track_observations_emitted": 180,
            "unique_confirmed_track_ids": 10,
        },
        {
            "sequence": "MOT17-10-FRCNN",
            "frames_processed": 654,
            "person_detections_received": 1200,
            "high_confidence_detections": 250,
            "low_confidence_detections": 600,
            "detections_below_low_threshold": 350,
            "high_stage_matches": 180,
            "low_stage_matches": 60,
            "new_tracks_created": 24,
            "track_observations_emitted": 210,
            "unique_confirmed_track_ids": 12,
        },
    ]
    result = _summarize_variant("BT-01", config, rows)
    assert result["frames_processed"] == 1254
    assert result["low_stage_matches"] == 110
    assert result["track_observations_emitted"] == 390
    assert result["unique_confirmed_track_ids"] == 22


def test_run_ablation_rejects_unknown_variant(tmp_path: Path) -> None:
    detection_dir = tmp_path / "detections"
    dataset_dir = tmp_path / "dataset"
    detection_dir.mkdir()
    dataset_dir.mkdir()
    with pytest.raises(ValueError, match="Unknown variants"):
        run_ablation(
            detection_run_dir=detection_dir,
            dataset_root=dataset_dir,
            output_dir=tmp_path / "out",
            sequences=VALIDATION_SEQUENCES,
            selected_variants=("BT-99",),
            visualization_frames=set(),
        )


def test_run_ablation_rejects_duplicate_sequences(tmp_path: Path) -> None:
    detection_dir = tmp_path / "detections"
    dataset_dir = tmp_path / "dataset"
    detection_dir.mkdir()
    dataset_dir.mkdir()
    with pytest.raises(ValueError, match="duplicates"):
        run_ablation(
            detection_run_dir=detection_dir,
            dataset_root=dataset_dir,
            output_dir=tmp_path / "out",
            sequences=("MOT17-02-FRCNN", "MOT17-02-FRCNN"),
            selected_variants=("BT-01",),
            visualization_frames=set(),
        )


def test_run_ablation_rejects_incomplete_input_directories(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        run_ablation(
            detection_run_dir=tmp_path / "missing",
            dataset_root=dataset_dir,
            output_dir=tmp_path / "out",
            sequences=VALIDATION_SEQUENCES,
            selected_variants=("BT-01",),
            visualization_frames=set(),
        )
