"""Write tracked observations in the MOTChallenge result-file format."""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path

from omnitrack.tracking.track import TrackSnapshot

TrackObservation = tuple[int, TrackSnapshot]


def format_motchallenge_row(
    frame_number: int,
    track: TrackSnapshot,
    *,
    image_size: tuple[int, int] | None = None,
) -> str:
    """Format one observation as a ten-column MOTChallenge CSV row.

    OmniTrack uses zero-based, continuous ``xyxy`` boxes internally. The
    MOTChallenge result format uses one-based ``x/y`` plus ``width/height``;
    therefore one is added to the left/top coordinates during export.

    Args:
        frame_number: One-based frame index.
        track: Confirmed track observation for this frame.
        image_size: Optional ``(width, height)`` used to clip boxes to the
            image boundary before serialization.
    """

    if isinstance(frame_number, bool) or not isinstance(frame_number, int):
        raise ValueError("frame_number must be a positive integer.")
    if frame_number < 1:
        raise ValueError("frame_number must be a positive integer.")
    if not isinstance(track, TrackSnapshot):
        raise TypeError("track must be a TrackSnapshot.")
    if track.track_id < 1:
        raise ValueError("track_id must be a positive integer.")
    if not math.isfinite(float(track.confidence)) or not 0.0 <= track.confidence <= 1.0:
        raise ValueError("track confidence must be finite and in [0, 1].")

    x1, y1, x2, y2 = (float(value) for value in track.bbox)
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("Track coordinates must be finite.")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Track bounding box must have positive width and height.")

    if image_size is not None:
        if (
            len(image_size) != 2
            or isinstance(image_size[0], bool)
            or isinstance(image_size[1], bool)
            or not isinstance(image_size[0], int)
            or not isinstance(image_size[1], int)
            or image_size[0] < 1
            or image_size[1] < 1
        ):
            raise ValueError("image_size must be a positive (width, height) pair.")
        image_width, image_height = image_size
        x1 = min(max(x1, 0.0), float(image_width))
        y1 = min(max(y1, 0.0), float(image_height))
        x2 = min(max(x2, 0.0), float(image_width))
        y2 = min(max(y2, 0.0), float(image_height))
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Track box is outside the image after clipping.")

    width = x2 - x1
    height = y2 - y1
    left_one_based = x1 + 1.0
    top_one_based = y1 + 1.0

    values = (
        frame_number,
        track.track_id,
        left_one_based,
        top_one_based,
        width,
        height,
        float(track.confidence),
        -1,
        -1,
        -1,
    )
    return ",".join(
        str(value) if isinstance(value, int) else f"{value:.6f}"
        for value in values
    )


def write_motchallenge_results(
    path: str | Path,
    observations: Iterable[TrackObservation],
    *,
    image_size: tuple[int, int] | None = None,
) -> Path:
    """Atomically write sorted MOTChallenge rows and return the output path."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    normalized: list[TrackObservation] = []
    seen: set[tuple[int, int]] = set()
    for frame_number, track in observations:
        key = (frame_number, track.track_id)
        if key in seen:
            raise ValueError(
                f"Duplicate observation for frame {frame_number}, track {track.track_id}."
            )
        # Validate and format now, before touching the destination file.
        format_motchallenge_row(frame_number, track, image_size=image_size)
        seen.add(key)
        normalized.append((frame_number, track))

    normalized.sort(key=lambda item: (item[0], item[1].track_id))
    rows = [
        format_motchallenge_row(frame_number, track, image_size=image_size)
        for frame_number, track in normalized
    ]
    content = "\n".join(rows)
    if rows:
        content += "\n"

    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary_path.write_text(content, encoding="utf-8", newline="\n")
    temporary_path.replace(output_path)
    return output_path
