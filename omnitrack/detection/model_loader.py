"""Loading and initializing the pretrained RT-DETR model."""

from transformers import RTDetrForObjectDetection, RTDetrImageProcessor

DEFAULT_CHECKPOINT = "PekingU/rtdetr_r18vd"


def load_rtdetr(
    checkpoint: str = DEFAULT_CHECKPOINT,
    device: str = "auto",
    local_files_only: bool = True,
):
    """Load an RT-DETR image processor and pretrained model."""

    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    processor = RTDetrImageProcessor.from_pretrained(
        checkpoint,
        local_files_only=local_files_only,
    )

    model = RTDetrForObjectDetection.from_pretrained(
        checkpoint,
        local_files_only=local_files_only,
    )

    model.to(device)
    model.eval()

    return processor, model, torch.device(device)