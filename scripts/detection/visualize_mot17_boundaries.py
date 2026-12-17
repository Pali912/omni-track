"""Visualize MOT17 annotations extending beyond image borders."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from omnitrack.detection.mot17_dataset import load_sequence_info

REPORT_PATH = Path(
    r"D:\omni-track-data\manifests\mot17_boundary_analysis.json"
)

DATASET_ROOT = Path(
    r"D:\omni-track-data\datasets\MOT17"
)

OUTPUT_DIR = Path(
    r"D:\omni-track-data\outputs\boundary_diagnostics"
)


def main() -> None:
    with REPORT_PATH.open("r", encoding="utf-8") as file:
        report = json.load(file)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    examples = report["top_20_examples"][:10]

    for index, item in enumerate(examples, start=1):
        sequence = item["sequence"]
        frame_number = item["frame"]

        sequence_dir = (
            DATASET_ROOT / "train" / sequence
        )

        info = load_sequence_info(
            sequence_dir / "seqinfo.ini"
        )

        image_path = (
            sequence_dir
            / info.image_directory
            / f"{frame_number:06d}{info.image_extension}"
        )

        if not image_path.is_file():
            print("Missing image:", image_path)
            continue

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()

        x1, y1, x2, y2 = item["bbox_xyxy"]

        # Draw the original, unmodified box.
        # PIL clips drawing to the visible canvas.
        color = "red" if item["category"] == "valid_pedestrian" else "blue"

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=4,
        )

        description = (
            f"{sequence} | Frame {frame_number} | "
            f"Class {item['class_id']} | "
            f"{item['category']}"
        )

        draw.rectangle(
            (0, 0, image.width, 20),
            fill="white",
        )

        draw.text(
            (5, 5),
            description,
            fill="black",
            font=font,
        )

        output_path = OUTPUT_DIR / (
            f"{index:02d}_{sequence}_{frame_number:06d}.jpg"
        )

        image.save(output_path, quality=95)

        print("Saved:", output_path)

    print("\nBoundary visualizations generated.")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()