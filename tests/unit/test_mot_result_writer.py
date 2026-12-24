"""Unit tests for MOTChallenge result serialization."""

from pathlib import Path

import pytest

from omnitrack.tracking.mot_result_writer import (
    format_motchallenge_row,
    write_motchallenge_results,
)
from omnitrack.tracking.track import TrackSnapshot, TrackStatus


def snapshot(track_id: int, bbox=(9.0, 19.0, 39.0, 99.0), confidence=0.875):
    return TrackSnapshot(
        track_id=track_id,
        label_id=1,
        label="person",
        confidence=confidence,
        bbox=bbox,
        status=TrackStatus.CONFIRMED,
        age=4,
        hits=4,
        hit_streak=4,
        time_since_update=0,
    )


def test_writer_converts_xyxy_to_one_based_xywh() -> None:
    row = format_motchallenge_row(3, snapshot(7))
    assert row == "3,7,10.000000,20.000000,30.000000,80.000000,0.875000,-1,-1,-1"


def test_writer_clips_boxes_to_image_dimensions() -> None:
    track = snapshot(2, bbox=(-5.0, -4.0, 30.0, 40.0))
    row = format_motchallenge_row(1, track, image_size=(20, 30))
    assert row.startswith("1,2,1.000000,1.000000,20.000000,30.000000,")


def test_writer_rejects_invalid_frame() -> None:
    with pytest.raises(ValueError):
        format_motchallenge_row(0, snapshot(1))


def test_writer_rejects_invalid_image_size() -> None:
    with pytest.raises(ValueError):
        format_motchallenge_row(1, snapshot(1), image_size=(0, 20))


def test_writer_sorts_by_frame_then_track_id(tmp_path: Path) -> None:
    output = tmp_path / "results.txt"
    write_motchallenge_results(
        output,
        [(2, snapshot(3)), (1, snapshot(2)), (1, snapshot(1))],
    )
    rows = output.read_text(encoding="utf-8").splitlines()
    assert [row.split(",")[:2] for row in rows] == [["1", "1"], ["1", "2"], ["2", "3"]]


def test_writer_rejects_duplicate_frame_track_pair(tmp_path: Path) -> None:
    output = tmp_path / "results.txt"
    with pytest.raises(ValueError, match="Duplicate observation"):
        write_motchallenge_results(output, [(1, snapshot(1)), (1, snapshot(1))])
    assert not output.exists()


def test_writer_creates_empty_file_for_no_observations(tmp_path: Path) -> None:
    output = tmp_path / "empty.txt"
    write_motchallenge_results(output, [])
    assert output.is_file()
    assert output.read_text(encoding="utf-8") == ""
