"""Integration tests for the cached-prediction ByteTrack MOT17 runner."""

import json
from pathlib import Path

from PIL import Image

from scripts.tracking.run_bytetrack_mot17 import load_prediction_frames, run_sequence


def _record(sequence: str, frame: int, score: float, x_offset: float = 0.0) -> dict:
    return {
        "sequence": sequence,
        "frame": frame,
        "detections": [
            {
                "label_id": 0,
                "label": "person",
                "confidence": score,
                "x1": 10.0 + x_offset,
                "y1": 10.0,
                "x2": 30.0 + x_offset,
                "y2": 60.0,
            }
        ],
    }


def _make_dataset(tmp_path: Path, sequence: str, frames: int = 3) -> Path:
    dataset_root = tmp_path / "dataset"
    sequence_dir = dataset_root / "train" / sequence
    image_dir = sequence_dir / "img1"
    image_dir.mkdir(parents=True)
    (sequence_dir / "seqinfo.ini").write_text(
        "[Sequence]\n"
        f"name={sequence}\n"
        "imDir=img1\n"
        "frameRate=30\n"
        f"seqLength={frames}\n"
        "imWidth=100\n"
        "imHeight=100\n"
        "imExt=.jpg\n",
        encoding="utf-8",
    )
    for frame in range(1, frames + 1):
        Image.new("RGB", (100, 100), "white").save(
            image_dir / f"{frame:06d}.jpg"
        )
    return dataset_root


def test_load_prediction_frames_preserves_low_confidence_person_detections(tmp_path):
    sequence = "MOT17-99-FRCNN"
    prediction_path = tmp_path / "predictions.json"
    prediction_path.write_text(
        json.dumps(
            [
                _record(sequence, 1, 0.95),
                _record(sequence, 2, 0.25, 1.0),
                {
                    "sequence": sequence,
                    "frame": 3,
                    "detections": [
                        _record(sequence, 3, 0.9)["detections"][0],
                        {
                            "label_id": 2,
                            "label": "car",
                            "confidence": 0.99,
                            "x1": 1.0,
                            "y1": 1.0,
                            "x2": 20.0,
                            "y2": 20.0,
                        },
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )

    frames = load_prediction_frames(
        prediction_path, sequence, expected_sequence_length=3
    )

    assert sorted(frames) == [1, 2, 3]
    assert [len(frames[index]) for index in (1, 2, 3)] == [1, 1, 1]
    assert frames[2][0].confidence == 0.25


def test_run_sequence_uses_low_score_recovery_and_writes_mot_output(tmp_path):
    sequence = "MOT17-99-FRCNN"
    dataset_root = _make_dataset(tmp_path, sequence)
    prediction_path = tmp_path / "predictions.json"
    prediction_path.write_text(
        json.dumps(
            [
                _record(sequence, 1, 0.95),
                _record(sequence, 2, 0.25, 1.0),
                _record(sequence, 3, 0.90, 2.0),
            ]
        ),
        encoding="utf-8",
    )

    output_dir = tmp_path / "output"
    summary = run_sequence(
        sequence=sequence,
        prediction_path=prediction_path,
        dataset_root=dataset_root,
        output_dir=output_dir,
        max_frames=0,
        track_threshold=0.50,
        low_threshold=0.10,
        new_track_threshold=0.60,
        high_iou_threshold=0.20,
        low_iou_threshold=0.10,
        max_age=30,
        min_hits=1,
        visualization_frames={2},
    )

    assert summary["frames_processed"] == 3
    assert summary["high_confidence_detections"] == 2
    assert summary["low_confidence_detections"] == 1
    assert summary["low_stage_matches"] == 1
    assert summary["unique_confirmed_track_ids"] == 1
    assert summary["track_observations_emitted"] == 3
    assert (output_dir / "visualizations" / sequence / "frame_000002_bytetrack.jpg").is_file()

    result_path = output_dir / "mot_results" / f"{sequence}.txt"
    rows = result_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 3
    assert [row.split(",")[1] for row in rows] == ["1", "1", "1"]


def test_run_sequence_rejects_incomplete_full_sequence_predictions(tmp_path):
    sequence = "MOT17-99-FRCNN"
    dataset_root = _make_dataset(tmp_path, sequence, frames=3)
    prediction_path = tmp_path / "predictions.json"
    prediction_path.write_text(
        json.dumps([_record(sequence, 1, 0.9), _record(sequence, 2, 0.9)]),
        encoding="utf-8",
    )

    try:
        run_sequence(
            sequence=sequence,
            prediction_path=prediction_path,
            dataset_root=dataset_root,
            output_dir=tmp_path / "output",
            max_frames=0,
            track_threshold=0.50,
            low_threshold=0.10,
            new_track_threshold=0.60,
            high_iou_threshold=0.20,
            low_iou_threshold=0.10,
            max_age=30,
            min_hits=1,
            visualization_frames=set(),
        )
    except ValueError as exc:
        assert "seqinfo.ini declares 3" in str(exc)
    else:
        raise AssertionError("Incomplete full-sequence predictions should be rejected.")
