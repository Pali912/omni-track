"""Inference benchmarking utilities."""

import math
from statistics import mean, median
from time import perf_counter

import torch
from PIL import Image

from omnitrack.detection.detector import RTDetrDetector


def benchmark_detector(
    detector: RTDetrDetector,
    image: Image.Image,
    warmup_iterations: int = 5,
    measured_iterations: int = 30,
) -> dict:
    """Measure single-image end-to-end inference performance."""

    if warmup_iterations < 0 or measured_iterations < 1:
        raise ValueError("Invalid benchmark iteration counts.")

    def synchronize() -> None:
        if detector.device.type == "cuda":
            torch.cuda.synchronize(detector.device)

    # Warm-up
    for _ in range(warmup_iterations):
        detector.predict(image)

    synchronize()

    # Reset GPU memory statistics after warm-up
    if detector.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(detector.device)

    # Measure inference latency
    latencies = []

    for _ in range(measured_iterations):
        synchronize()
        start = perf_counter()

        detector.predict(image)

        synchronize()
        elapsed_ms = (perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

    # Calculate statistical measurements
    sorted_latencies = sorted(latencies)

    mean_latency = mean(latencies)
    median_latency = median(latencies)

    # Nearest-rank 95th percentile
    p95_index = math.ceil(0.95 * len(sorted_latencies)) - 1
    p95_latency = sorted_latencies[p95_index]

    results = {
        "iterations": measured_iterations,
        "warmup_iterations": warmup_iterations,
        "mean_latency_ms": mean_latency,
        "median_latency_ms": median_latency,
        "p95_latency_ms": p95_latency,
        "effective_single_image_fps": 1000.0 / mean_latency,
        "device": str(detector.device),
    }

    # GPU memory measurements
    if detector.device.type == "cuda":
        results["peak_gpu_memory_allocated_gb"] = (
            torch.cuda.max_memory_allocated(detector.device)
            / (1024 ** 3)
        )

        results["peak_gpu_memory_reserved_gb"] = (
            torch.cuda.max_memory_reserved(detector.device)
            / (1024 ** 3)
        )

    return results