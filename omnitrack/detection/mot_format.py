"""MOTChallenge annotation parsing and preprocessing."""

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

# MOT17 class IDs used by TrackEval preprocessing.
PEDESTRIAN_CLASS_ID = 1

MOT17_DISTRACTOR_CLASS_IDS = frozenset({
    2,   # person_on_vehicle
    7,   # static_person
    8,   # distractor
    12,  # reflection
})


@dataclass(frozen=True)
class MOTAnnotation:
    """One MOTChallenge ground-truth annotation."""

    frame: int
    identity_id: int
    bbox: tuple[float, float, float, float]
    mark: int
    class_id: int
    visibility: float


def read_mot_annotations(path: str | Path) -> list[MOTAnnotation]:
    """Read and validate a MOTChallenge ground-truth text file.

    MOTChallenge coordinates are one-based xywh.
    Internal coordinates are zero-based xyxy.
    """

    annotation_path = Path(path)

    if not annotation_path.is_file():
        raise FileNotFoundError(annotation_path)

    annotations = []

    with annotation_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as file:
        reader = csv.reader(file)

        for line_number, row in enumerate(reader, start=1):

            if not row or not any(value.strip() for value in row):
                continue

            if len(row) < 9:
                raise ValueError(
                    f"Invalid annotation at line {line_number}: "
                    f"expected at least 9 columns, got {len(row)}."
                )

            try:
                values = [float(value.strip()) for value in row[:9]]
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric annotation at line {line_number}."
                ) from exc

            if not all(math.isfinite(value) for value in values):
                raise ValueError(
                    f"Non-finite value at line {line_number}."
                )

            frame_value, identity_value = values[:2]
            left, top, width, height = values[2:6]
            mark_value, class_value, visibility = values[6:9]

            integer_values = (
                frame_value,
                identity_value,
                mark_value,
                class_value,
            )

            if any(value != int(value) for value in integer_values):
                raise ValueError(
                    f"Expected integer identifiers at line {line_number}."
                )

            frame = int(frame_value)

            if frame < 1:
                raise ValueError(
                    f"Invalid frame number at line {line_number}."
                )

            if width <= 0 or height <= 0:
                raise ValueError(
                    f"Invalid bounding-box dimensions at line {line_number}."
                )

            # Convert 1-based xywh into zero-based xyxy.
            x1 = left - 1.0
            y1 = top - 1.0
            x2 = x1 + width
            y2 = y1 + height

            annotations.append(
                MOTAnnotation(
                    frame=frame,
                    identity_id=int(identity_value),
                    bbox=(x1, y1, x2, y2),
                    mark=int(mark_value),
                    class_id=int(class_value),
                    visibility=visibility,
                )
            )

    return annotations


def group_by_frame(
    annotations: list[MOTAnnotation],
) -> dict[int, list[MOTAnnotation]]:
    """Group annotations by their video frame."""

    grouped = defaultdict(list)

    for annotation in annotations:
        grouped[annotation.frame].append(annotation)

    return dict(grouped)


def split_pedestrian_annotations(
    annotations: list[MOTAnnotation],
) -> tuple[
    list[MOTAnnotation],
    list[MOTAnnotation],
]:
    """Separate valid pedestrians from MOT17 distractor annotations.

    Valid pedestrian:
        class_id == 1 and mark != 0

    Distractors:
        class IDs used by MOTChallenge pedestrian preprocessing.
    """

    pedestrians = []
    distractors = []

    for annotation in annotations:

        if (
            annotation.class_id == PEDESTRIAN_CLASS_ID
            and annotation.mark != 0
        ):
            pedestrians.append(annotation)

        elif annotation.class_id in MOT17_DISTRACTOR_CLASS_IDS:
            distractors.append(annotation)

    return pedestrians, distractors