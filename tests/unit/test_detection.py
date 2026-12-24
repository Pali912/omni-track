from PIL import Image

from omnitrack.detection.detector import Detection
from omnitrack.detection.visualization import draw_detections


def test_detection_serialization():
    detection = Detection(
        label_id=1,
        label="person",
        confidence=0.95,
        x1=10.0,
        y1=20.0,
        x2=50.0,
        y2=100.0,
    )

    result = detection.to_dict()

    assert result["label"] == "person"
    assert result["confidence"] == 0.95
    assert result["x1"] == 10.0


def test_visualization_preserves_image_dimensions():
    image = Image.new("RGB", (100, 100), "white")

    detection = Detection(
        label_id=1,
        label="person",
        confidence=0.95,
        x1=10.0,
        y1=10.0,
        x2=60.0,
        y2=70.0,
    )

    annotated = draw_detections(image, [detection])

    assert annotated.size == image.size
    assert annotated is not image
    assert annotated.getpixel((10, 10)) != (255, 255, 255)