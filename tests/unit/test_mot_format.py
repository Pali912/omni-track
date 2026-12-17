from pathlib import Path

import pytest

from omnitrack.detection.mot_format import (
    MOTAnnotation,
    group_by_frame,
    read_mot_annotations,
    split_pedestrian_annotations,
)


def test_read_mot_annotations_converts_coordinates(tmp_path: Path):
    gt_file = tmp_path / "gt.txt"

    gt_file.write_text(
        "1,10,11,21,30,40,1,1,0.9\n",
        encoding="utf-8",
    )

    annotations = read_mot_annotations(gt_file)

    assert len(annotations) == 1

    annotation = annotations[0]

    assert annotation.frame == 1
    assert annotation.identity_id == 10
    assert annotation.bbox == (10.0, 20.0, 40.0, 60.0)
    assert annotation.class_id == 1


def test_split_pedestrians_and_distractors(tmp_path: Path):
    gt_file = tmp_path / "gt.txt"

    gt_file.write_text(
        "1,10,11,21,30,40,1,1,0.9\n"
        "1,11,51,61,20,30,1,2,1.0\n"
        "1,12,71,81,10,10,0,1,0.5\n",
        encoding="utf-8",
    )

    annotations = read_mot_annotations(gt_file)

    pedestrians, distractors = split_pedestrian_annotations(
        annotations
    )

    assert len(pedestrians) == 1
    assert len(distractors) == 1

    assert pedestrians[0].identity_id == 10
    assert distractors[0].class_id == 2


def test_group_by_frame():
    annotations = [
        MOTAnnotation(
            frame=1,
            identity_id=1,
            bbox=(0, 0, 10, 20),
            mark=1,
            class_id=1,
            visibility=1.0,
        ),
        MOTAnnotation(
            frame=2,
            identity_id=2,
            bbox=(10, 10, 20, 30),
            mark=1,
            class_id=1,
            visibility=0.8,
        ),
    ]

    grouped = group_by_frame(annotations)

    assert len(grouped) == 2
    assert grouped[1][0].identity_id == 1
    assert grouped[2][0].identity_id == 2


def test_invalid_annotation_raises_error(tmp_path: Path):
    gt_file = tmp_path / "gt.txt"

    gt_file.write_text(
        "1,10,11,21,30,40,1,1\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        read_mot_annotations(gt_file)


def test_missing_annotation_file_raises_error(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        read_mot_annotations(tmp_path / "missing.txt")