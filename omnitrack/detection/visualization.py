"""Visualization utilities for object detection."""

from PIL import Image, ImageDraw, ImageFont

from omnitrack.detection.detector import Detection


def draw_detections(
    image: Image.Image,
    detections: list[Detection],
) -> Image.Image:
    """Draw bounding boxes and confidence labels."""

    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()

    colors = [
        "#00D084",
        "#00A8FF",
        "#FFB020",
        "#FF4D6D",
        "#B388FF",
    ]

    width, height = annotated.size

    for index, detection in enumerate(detections):
        color = colors[index % len(colors)]

        x1 = max(0, min(width - 1, int(detection.x1)))
        y1 = max(0, min(height - 1, int(detection.y1)))
        x2 = max(0, min(width - 1, int(detection.x2)))
        y2 = max(0, min(height - 1, int(detection.y2)))

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=3,
        )

        text = (
            f"{detection.label} "
            f"{detection.confidence:.2f}"
        )

        text_box = draw.textbbox(
            (x1, y1),
            text,
            font=font,
        )

        text_height = text_box[3] - text_box[1]

        background_y = max(0, y1 - text_height - 5)

        draw.rectangle(
            (x1, background_y, text_box[2] + 4, y1),
            fill=color,
        )

        draw.text(
            (x1 + 2, background_y + 1),
            text,
            fill="black",
            font=font,
        )

    return annotated