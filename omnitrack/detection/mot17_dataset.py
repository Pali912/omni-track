"""MOT17 sequence discovery and dataset integrity validation."""

import configparser
import hashlib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from omnitrack.detection.mot_format import (
    MOT17_DISTRACTOR_CLASS_IDS,
    PEDESTRIAN_CLASS_ID,
    read_mot_annotations,
)

MOT17_TRAIN_FRCNN_SEQUENCES = (
    "MOT17-02-FRCNN",
    "MOT17-04-FRCNN",
    "MOT17-05-FRCNN",
    "MOT17-09-FRCNN",
    "MOT17-10-FRCNN",
    "MOT17-11-FRCNN",
    "MOT17-13-FRCNN",
)


@dataclass(frozen=True)
class SequenceInfo:
    """Metadata parsed from a MOTChallenge seqinfo.ini file."""

    name: str
    image_directory: str
    frame_rate: int
    sequence_length: int
    image_width: int
    image_height: int
    image_extension: str


def load_sequence_info(path: Path) -> SequenceInfo:
    """Read and validate sequence metadata."""

    if not path.is_file():
        raise FileNotFoundError(path)

    config = configparser.ConfigParser(interpolation=None)

    try:
        loaded = config.read(path, encoding="utf-8")
    except configparser.Error as exc:
        raise ValueError(f"Invalid sequence metadata: {path}") from exc

    if not loaded or "Sequence" not in config:
        raise ValueError(f"Missing [Sequence] section in {path}")

    section = config["Sequence"]

    try:
        info = SequenceInfo(
            name=section["name"],
            image_directory=section["imDir"],
            frame_rate=section.getint("frameRate"),
            sequence_length=section.getint("seqLength"),
            image_width=section.getint("imWidth"),
            image_height=section.getint("imHeight"),
            image_extension=section["imExt"],
        )
    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"Invalid or missing sequence metadata fields in {path}"
        ) from exc

    if min(
        info.frame_rate,
        info.sequence_length,
        info.image_width,
        info.image_height,
    ) <= 0:
        raise ValueError(f"Non-positive metadata values in {path}")

    if not info.image_extension.startswith("."):
        raise ValueError(f"Invalid image extension in {path}")

    image_dir = Path(info.image_directory)

    if image_dir.is_absolute() or ".." in image_dir.parts:
        raise ValueError(f"Unsafe image directory in {path}")

    return info


def sha256_file(path: Path) -> str:
    """Calculate a file SHA-256 checksum."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def discover_frames(
    image_directory: Path,
    image_extension: str,
) -> tuple[dict[int, Path], list[str]]:
    """Discover numerically named video frames."""

    frames = {}
    errors = []

    expected_extension = image_extension.casefold()

    for path in image_directory.iterdir():
        if not path.is_file():
            continue

        if path.suffix.casefold() != expected_extension:
            continue

        if not path.stem.isdigit():
            errors.append(
                f"Non-numeric image filename: {path.name}"
            )
            continue

        frame_number = int(path.stem)

        if frame_number in frames:
            errors.append(
                f"Duplicate frame number {frame_number}: "
                f"{frames[frame_number].name}, {path.name}"
            )
            continue

        frames[frame_number] = path

    return frames, errors


def validate_sequence(
    sequence_directory: Path,
    verify_all_images: bool = False,
) -> dict:
    """Validate images, metadata and ground-truth annotations."""

    errors = []
    warnings = []

    sequence_name = sequence_directory.name

    info_path = sequence_directory / "seqinfo.ini"
    gt_path = sequence_directory / "gt" / "gt.txt"

    # STEP 1: Load metadata BEFORE using info.
    try:
        info = load_sequence_info(info_path)
    except (FileNotFoundError, ValueError) as exc:
        return {
            "sequence": sequence_name,
            "valid": False,
            "errors": [str(exc)],
            "warnings": [],
        }

    if info.name != sequence_name:
        errors.append(
            f"Sequence name mismatch: {info.name} != {sequence_name}"
        )

    # STEP 2: Now it is safe to access info.image_directory.
    image_dir = sequence_directory / info.image_directory

    if not image_dir.is_dir():
        errors.append(f"Image directory missing: {image_dir}")

    if not gt_path.is_file():
        errors.append(f"Ground-truth file missing: {gt_path}")

    if errors:
        return {
            "sequence": sequence_name,
            "valid": False,
            "metadata": asdict(info),
            "errors": errors,
            "warnings": warnings,
        }

    info_path = sequence_directory / "seqinfo.ini"
    image_dir = sequence_directory / info.image_directory
    gt_path = sequence_directory / "gt" / "gt.txt"

    try:
        info = load_sequence_info(info_path)
    except (FileNotFoundError, ValueError) as exc:
        return {
            "sequence": sequence_name,
            "valid": False,
            "errors": [str(exc)],
            "warnings": [],
        }

    if info.name != sequence_name:
        errors.append(
            f"Sequence name mismatch: {info.name} != {sequence_name}"
        )

    if not image_dir.is_dir():
        errors.append(f"Image directory missing: {image_dir}")

    if not gt_path.is_file():
        errors.append(f"Ground-truth file missing: {gt_path}")

    if errors:
        return {
            "sequence": sequence_name,
            "valid": False,
            "errors": errors,
            "warnings": warnings,
        }

    frames, frame_errors = discover_frames(
        image_dir,
        info.image_extension,
    )

    errors.extend(frame_errors)

    frame_numbers = sorted(frames)

    expected_frames = set(
        range(1, info.sequence_length + 1)
    )

    actual_frames = set(frame_numbers)

    missing_frames = sorted(expected_frames - actual_frames)
    unexpected_frames = sorted(actual_frames - expected_frames)

    if missing_frames:
        errors.append(
            f"{len(missing_frames)} missing frame numbers. "
            f"Examples: {missing_frames[:10]}"
        )

    if unexpected_frames:
        errors.append(
            f"{len(unexpected_frames)} unexpected frame numbers. "
            f"Examples: {unexpected_frames[:10]}"
        )

    if len(frames) != info.sequence_length:
        errors.append(
            f"Frame count mismatch: expected "
            f"{info.sequence_length}, found {len(frames)}"
        )

    # Verify representative images or every image.
    image_numbers = (
        frame_numbers
        if verify_all_images
        else sorted({
            frame_numbers[index]
            for index in (
                0,
                len(frame_numbers) // 2,
                len(frame_numbers) - 1,
            )
        } if frame_numbers else set())
    )

    verified_images = 0

    for frame_number in image_numbers:
        image_path = frames[frame_number]

        try:
            with Image.open(image_path) as image:
                image.verify()

            with Image.open(image_path) as image:
                actual_size = image.size

            expected_size = (
                info.image_width,
                info.image_height,
            )

            if actual_size != expected_size:
                errors.append(
                    f"Frame {frame_number} dimension mismatch: "
                    f"{actual_size} != {expected_size}"
                )
                continue

            verified_images += 1

        except (OSError, ValueError) as exc:
            errors.append(
                f"Invalid image at frame {frame_number}: {exc}"
            )

    try:
        annotations = read_mot_annotations(gt_path)
    except (ValueError, OSError) as exc:
        annotations = []
        errors.append(f"Could not parse ground truth: {exc}")

    annotations_by_frame = Counter(
        annotation.frame
        for annotation in annotations
    )

    invalid_gt_frames = [
        frame
        for frame in annotations_by_frame
        if frame < 1 or frame > info.sequence_length
    ]

    if invalid_gt_frames:
        errors.append(
            f"Ground truth contains out-of-range frames: "
            f"{invalid_gt_frames[:10]}"
        )

    class_counts = Counter(
        annotation.class_id
        for annotation in annotations
    )

    pedestrian_count = sum(
        1
        for annotation in annotations
        if (
            annotation.class_id == PEDESTRIAN_CLASS_ID
            and annotation.mark != 0
        )
    )

    ignored_pedestrian_count = sum(
        1
        for annotation in annotations
        if (
            annotation.class_id == PEDESTRIAN_CLASS_ID
            and annotation.mark == 0
        )
    )

    distractor_count = sum(
        count
        for class_id, count in class_counts.items()
        if class_id in MOT17_DISTRACTOR_CLASS_IDS
    )

    invalid_boxes = sum(
        1
        for annotation in annotations
        if (
            annotation.bbox[0] < -1
            or annotation.bbox[1] < -1
            or annotation.bbox[2] > info.image_width + 1
            or annotation.bbox[3] > info.image_height + 1
        )
    )

    if invalid_boxes:
        warnings.append(
            f"{invalid_boxes} annotation boxes extend beyond "
            "the image boundaries by more than one pixel."
        )

    if pedestrian_count == 0:
        errors.append("No valid pedestrian ground truth found.")

    return {
        "sequence": sequence_name,
        "valid": not errors,
        "metadata": asdict(info),
        "image_count": len(frames),
        "verified_image_count": verified_images,
        "frames_with_annotations": len(annotations_by_frame),
        "annotation_count": len(annotations),
        "valid_pedestrian_count": pedestrian_count,
        "ignored_pedestrian_count": ignored_pedestrian_count,
        "distractor_count": distractor_count,
        "class_distribution": {
            str(key): value
            for key, value in sorted(class_counts.items())
        },
        "out_of_bounds_annotation_count": invalid_boxes,
        "gt_sha256": sha256_file(gt_path),
        "seqinfo_sha256": sha256_file(info_path),
        "errors": errors,
        "warnings": warnings,
    }


def validate_mot17_training(
    dataset_root: Path,
    verify_all_images: bool = False,
) -> dict:
    """Validate the seven canonical MOT17 FRCNN training sequences."""

    results = []

    for sequence_name in MOT17_TRAIN_FRCNN_SEQUENCES:
        sequence_directory = dataset_root / "train" / sequence_name

        if not sequence_directory.is_dir():
            results.append({
                "sequence": sequence_name,
                "valid": False,
                "errors": [
                    f"Sequence directory missing: {sequence_directory}"
                ],
                "warnings": [],
            })
            continue

        results.append(
            validate_sequence(
                sequence_directory,
                verify_all_images=verify_all_images,
            )
        )

    return {
        "dataset": "MOT17",
        "split": "train",
        "detector_variant": "FRCNN",
        "sequence_count": len(results),
        "valid_sequence_count": sum(
            1 for item in results if item["valid"]
        ),
        "failed_sequence_count": sum(
            1 for item in results if not item["valid"]
        ),
        "total_images": sum(
            item.get("image_count", 0)
            for item in results
        ),
        "total_annotations": sum(
            item.get("annotation_count", 0)
            for item in results
        ),
        "total_valid_pedestrians": sum(
            item.get("valid_pedestrian_count", 0)
            for item in results
        ),
        "sequences": results,
        "valid": all(item["valid"] for item in results),
    }