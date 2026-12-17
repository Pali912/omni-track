"""RT-DETR inference and detection result representation."""

from dataclasses import asdict, dataclass

import torch
from PIL import Image

from omnitrack.detection.model_loader import load_rtdetr


@dataclass(frozen=True)
class Detection:
    """One detected object in original-image coordinates."""

    label_id: int
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def to_dict(self) -> dict:
        """Convert detection into a JSON-compatible dictionary."""
        return asdict(self)


class RTDetrDetector:
    """Reusable RT-DETR object detection engine."""

    def __init__(
        self,
        checkpoint: str = "PekingU/rtdetr_r18vd",
        device: str = "auto",
        confidence_threshold: float = 0.30,
        use_fp16: bool = False,
        local_files_only: bool = True,
    ) -> None:

        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("Confidence threshold must be between 0 and 1.")

        self.processor, self.model, self.device = load_rtdetr(
            checkpoint=checkpoint,
            device=device,
            local_files_only=local_files_only,
        )

        if use_fp16 and self.device.type != "cuda":
            raise ValueError("FP16 mode requires a CUDA device.")

        self.checkpoint = checkpoint
        self.threshold = confidence_threshold
        self.use_fp16 = use_fp16

    def predict(self, image: Image.Image) -> list[Detection]:
        """Detect objects and return boxes in original-image coordinates."""

        if not isinstance(image, Image.Image):
            raise TypeError("Input must be a PIL Image.")

        image = image.convert("RGB")
        width, height = image.size

        inputs = self.processor(
            images=image,
            return_tensors="pt",
        )

        inputs = {
            name: tensor.to(self.device)
            for name, tensor in inputs.items()
        }

        with torch.inference_mode():
            if self.use_fp16:
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):
                    outputs = self.model(**inputs)
            else:
                outputs = self.model(**inputs)

        target_sizes = torch.tensor(
            [[height, width]],
            dtype=torch.int64,
        )

        results = self.processor.post_process_object_detection(
            outputs,
            target_sizes=target_sizes,
            threshold=self.threshold,
        )

        result = results[0]

        boxes = result["boxes"].detach().cpu().tolist()
        scores = result["scores"].detach().cpu().tolist()
        labels = result["labels"].detach().cpu().tolist()

        detections = []

        for box, score, label_id in zip(
            boxes, scores, labels, strict=True
            ):
            label_id = int(label_id)
            label = self.model.config.id2label.get(
                label_id,
                self.model.config.id2label.get(str(label_id), str(label_id)),
            )

            detections.append(
                Detection(
                    label_id=label_id,
                    label=label,
                    confidence=float(score),
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                )
            )

        return detections