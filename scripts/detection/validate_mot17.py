"""Validate canonical MOT17 FRCNN training sequences."""

import argparse
import json
from pathlib import Path

from omnitrack.detection.mot17_dataset import (
    validate_mot17_training,
)

DEFAULT_ROOT = Path(
    r"D:\omni-track-data\datasets\MOT17"
)

DEFAULT_OUTPUT = Path(
    r"D:\omni-track-data\manifests"
    r"\mot17_train_frcnn_manifest.json"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate MOT17 FRCNN training data."
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_ROOT,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--verify-all-images",
        action="store_true",
        help="Open and verify every image instead of sampling three per sequence.",
    )

    args = parser.parse_args()

    print("Validating MOT17 training dataset...")
    print("Dataset:", args.dataset_root)

    report = validate_mot17_training(
        dataset_root=args.dataset_root,
        verify_all_images=args.verify_all_images,
    )

    print("\nSequence validation results")
    print("=" * 65)

    for sequence in report["sequences"]:
        status = "PASS" if sequence["valid"] else "FAIL"

        print(f"\n[{status}] {sequence['sequence']}")

        if "metadata" in sequence:
            print(
                "Frames:",
                sequence["image_count"],
                "/",
                sequence["metadata"]["sequence_length"],
            )

            print(
                "Ground-truth annotations:",
                sequence["annotation_count"],
            )

            print(
                "Valid pedestrians:",
                sequence["valid_pedestrian_count"],
            )

            print(
                "Verified images:",
                sequence["verified_image_count"],
            )

        for warning in sequence["warnings"]:
            print("WARNING:", warning)

        for error in sequence["errors"]:
            print("ERROR:", error)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\n" + "=" * 65)
    print("DATASET SUMMARY")
    print("=" * 65)

    print("Sequences:", report["sequence_count"])
    print("Valid:", report["valid_sequence_count"])
    print("Failed:", report["failed_sequence_count"])
    print("Images:", report["total_images"])
    print("Annotations:", report["total_annotations"])
    print("Valid pedestrians:", report["total_valid_pedestrians"])

    print("\nDataset valid:", report["valid"])
    print("Manifest:", args.output)

    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()