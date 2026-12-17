"""Analyze MOT17 ground-truth bounding boxes near image boundaries."""

import json
from collections import defaultdict
from pathlib import Path

from omnitrack.detection.mot17_dataset import (
    MOT17_TRAIN_FRCNN_SEQUENCES,
    load_sequence_info,
)
from omnitrack.detection.mot_format import (
    MOT17_DISTRACTOR_CLASS_IDS,
    PEDESTRIAN_CLASS_ID,
    read_mot_annotations,
)

DATASET_ROOT = Path(r"D:\omni-track-data\datasets\MOT17")
OUTPUT_PATH = Path(
    r"D:\omni-track-data\manifests\mot17_boundary_analysis.json"
)


def main() -> None:
    counts = defaultdict(
        lambda: {"total": 0, "flagged": 0}
    )

    side_counts = {
        "left": 0,
        "top": 0,
        "right": 0,
        "bottom": 0,
    }

    examples = []
    total_annotations = 0
    total_flagged = 0
    maximum_excursion = 0.0

    for sequence_name in MOT17_TRAIN_FRCNN_SEQUENCES:
        sequence_dir = DATASET_ROOT / "train" / sequence_name

        info = load_sequence_info(
            sequence_dir / "seqinfo.ini"
        )

        annotations = read_mot_annotations(
            sequence_dir / "gt" / "gt.txt"
        )

        width = info.image_width
        height = info.image_height

        for annotation in annotations:
            x1, y1, x2, y2 = annotation.bbox

            excess = {
                "left": max(0.0, -x1),
                "top": max(0.0, -y1),
                "right": max(0.0, x2 - width),
                "bottom": max(0.0, y2 - height),
            }

            flagged = any(value > 1.0 for value in excess.values())

            class_id = annotation.class_id

            if class_id == PEDESTRIAN_CLASS_ID:
                category = (
                    "valid_pedestrian"
                    if annotation.mark != 0
                    else "ignored_pedestrian"
                )
            elif class_id in MOT17_DISTRACTOR_CLASS_IDS:
                category = "distractor"
            else:
                category = "other_class"

            counts[category]["total"] += 1
            total_annotations += 1

            if flagged:
                counts[category]["flagged"] += 1
                total_flagged += 1

                for side, value in excess.items():
                    if value > 1.0:
                        side_counts[side] += 1

                maximum = max(excess.values())
                maximum_excursion = max(
                    maximum_excursion,
                    maximum,
                )

                examples.append({
                    "sequence": sequence_name,
                    "frame": annotation.frame,
                    "identity_id": annotation.identity_id,
                    "class_id": class_id,
                    "mark": annotation.mark,
                    "category": category,
                    "bbox_xyxy": [
                        round(value, 2)
                        for value in annotation.bbox
                    ],
                    "image_width": width,
                    "image_height": height,
                    "boundary_excess": {
                        key: round(value, 2)
                        for key, value in excess.items()
                    },
                })

    # Show the most severe examples first.
    examples.sort(
        key=lambda item: max(
            item["boundary_excess"].values()
        ),
        reverse=True,
    )

    result = {
        "dataset": "MOT17",
        "split": "train",
        "variant": "FRCNN",
        "total_annotations": total_annotations,
        "total_flagged": total_flagged,
        "flagged_percentage": (
            100.0 * total_flagged / total_annotations
            if total_annotations else 0.0
        ),
        "maximum_boundary_excursion_pixels": maximum_excursion,
        "boundary_side_counts": side_counts,
        "category_breakdown": dict(counts),
        "top_20_examples": examples[:20],
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(result, indent=4),
        encoding="utf-8",
    )

    print("=" * 65)
    print("MOT17 BOUNDARY ANALYSIS")
    print("=" * 65)

    print("Total annotations:", total_annotations)
    print("Flagged annotations:", total_flagged)
    print("Flagged percentage:", round(result["flagged_percentage"], 2))
    print(
        "Maximum excursion:",
        round(maximum_excursion, 2),
        "pixels",
    )

    print("\nCategory breakdown:")

    for category, values in counts.items():
        print(
            f"{category:22s} "
            f"total={values['total']:8d} "
            f"flagged={values['flagged']:8d}"
        )

    print("\nBoundary side counts:")

    for side, count in side_counts.items():
        print(f"{side:12s}: {count}")

    print("\nMost severe examples:")

    for example in examples[:10]:
        print(
            example["sequence"],
            "frame=", example["frame"],
            "class=", example["class_id"],
            "category=", example["category"],
            "bbox=", example["bbox_xyxy"],
            "excess=", example["boundary_excess"],
        )

    print("\nAnalysis saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()