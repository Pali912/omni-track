"""Verify the OmniTrack Python and CUDA development environment."""

import json
import platform

import torch


def main() -> None:
    """Run environment checks and a real CUDA matrix multiplication."""

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check your PyTorch installation."
        )

    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_properties(device)

    with torch.inference_mode():
        x = torch.randn(2048, 2048, device=device)
        y = x @ x

        torch.cuda.synchronize()

        if not torch.isfinite(y).all().item():
            raise RuntimeError("GPU computation returned invalid values.")

    report = {
        "project": "OmniTrack",
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu.name,
        "gpu_vram_gb": round(gpu.total_memory / (1024**3), 2),
        "device": str(device),
        "test_matrix_shape": list(y.shape),
        "gpu_computation": "SUCCESS",
    }

    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()