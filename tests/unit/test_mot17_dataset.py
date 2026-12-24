from pathlib import Path

from PIL import Image

from omnitrack.detection.mot17_dataset import (
    load_sequence_info,
    validate_sequence,
)


def create_sequence(
    root: Path,
    sequence_name: str = "MOT17-02-FRCNN",
    frame_count: int = 3,
    image_size: tuple[int, int] = (32, 24),
) -> Path:
    """Create a small synthetic MOT17 sequence."""

    sequence = root / sequence_name
    image_dir = sequence / "img1"
    gt_dir = sequence / "gt"

    image_dir.mkdir(parents=True)
    gt_dir.mkdir(parents=True)

    width, height = image_size

    (sequence / "seqinfo.ini").write_text(
        f"""[Sequence]
name={sequence_name}
imDir=img1
frameRate=30
seqLength={frame_count}
imWidth={width}
imHeight={height}
imExt=.jpg
""",
        encoding="utf-8",
    )

    for frame in range(1, frame_count + 1):
        image = Image.new("RGB", image_size, "white")

        image.save(
            image_dir / f"{frame:06d}.jpg"
        )

    annotation_lines = [
        f"{frame},1,1,1,10,10,1,1,1.0"
        for frame in range(1, frame_count + 1)
    ]

    (gt_dir / "gt.txt").write_text(
        "\n".join(annotation_lines) + "\n",
        encoding="utf-8",
    )

    return sequence


def test_load_sequence_metadata(tmp_path: Path):
    sequence = create_sequence(tmp_path)

    info = load_sequence_info(
        sequence / "seqinfo.ini"
    )

    assert info.name == "MOT17-02-FRCNN"
    assert info.sequence_length == 3
    assert info.image_width == 32
    assert info.image_height == 24
    assert info.image_extension == ".jpg"


def test_valid_sequence_passes_validation(tmp_path: Path):
    sequence = create_sequence(tmp_path)

    result = validate_sequence(sequence)

    assert result["valid"] is True
    assert result["image_count"] == 3
    assert result["annotation_count"] == 3
    assert result["valid_pedestrian_count"] == 3
    assert result["verified_image_count"] == 3


def test_missing_frame_is_detected(tmp_path: Path):
    sequence = create_sequence(tmp_path)

    missing_frame = sequence / "img1" / "000002.jpg"
    missing_frame.unlink()

    result = validate_sequence(sequence)

    assert result["valid"] is False
    assert any(
        "missing frame numbers" in error
        for error in result["errors"]
    )


def test_invalid_image_dimensions_are_detected(tmp_path: Path):
    sequence = create_sequence(tmp_path)

    wrong_image = Image.new("RGB", (100, 100), "white")

    wrong_image.save(
        sequence / "img1" / "000001.jpg"
    )

    result = validate_sequence(sequence)

    assert result["valid"] is False
    assert any(
        "dimension mismatch" in error
        for error in result["errors"]
    )


def test_out_of_range_ground_truth_frame_is_detected(tmp_path: Path):
    sequence = create_sequence(tmp_path)

    gt_file = sequence / "gt" / "gt.txt"

    with gt_file.open("a", encoding="utf-8") as file:
        file.write("99,2,1,1,10,10,1,1,1.0\n")

    result = validate_sequence(sequence)

    assert result["valid"] is False
    assert any(
        "out-of-range frames" in error
        for error in result["errors"]
    )