"""Run the OmniTrack RT-DETR detection baseline."""

import argparse
import json
from pathlib import Path

import yaml
from PIL import Image

from omnitrack.detection.benchmark import benchmark_detector
from omnitrack.detection.detector import RTDetrDetector
from omnitrack.detection.visualization import draw_detections

CONFIG_PATH = Path("configs/detection/rtdetr_r18.yaml")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OmniTrack RT-DETR detection baseline."
    )

    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--no-benchmark", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Configuration not found: {CONFIG_PATH}")

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    model_config = config["model"]
    benchmark_config = config["benchmark"]
    storage_config = config["storage"]

    image_path = Path(
        args.image or storage_config["sample_image"]
    )

    output_dir = Path(
        args.output_dir or storage_config["output_dir"]
    )

    threshold = (
        args.threshold
        if args.threshold is not None
        else model_config["confidence_threshold"]
    )

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    device = model_config["device"]

    print("\nLoading RT-DETR...")
    print("Checkpoint:", model_config["checkpoint"])
    print("Device:", device)

    detector = RTDetrDetector(
        checkpoint=model_config["checkpoint"],
        device=device,
        confidence_threshold=threshold,
        use_fp16=model_config["use_fp16"] or args.fp16,
        local_files_only=model_config["local_files_only"],
    )

    print("Model loaded successfully.")

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    print("\nRunning detection...")
    detections = detector.predict(image)

    annotated = draw_detections(image, detections)

    stem = image_path.stem

    image_output = output_dir / f"{stem}_annotated.jpg"
    json_output = output_dir / f"{stem}_predictions.json"

    annotated.save(image_output, quality=95)

    prediction_data = {
        "project": "OmniTrack",
        "model": detector.checkpoint,
        "device": str(detector.device),
        "input_image": str(image_path),
        "image_width": image.width,
        "image_height": image.height,
        "confidence_threshold": threshold,
        "detection_count": len(detections),
        "detections": [
            detection.to_dict()
            for detection in detections
        ],
    }

    with json_output.open("w", encoding="utf-8") as file:
        json.dump(prediction_data, file, indent=4)

    print("\nDetection results:")
    print("Total detections:", len(detections))

    for detection in detections:
        print(
            f"{detection.label:20s} "
            f"confidence={detection.confidence:.3f} "
            f"box={[round(v, 2) for v in (detection.x1, detection.y1, detection.x2, detection.y2)]}"
        )

    print("\nAnnotated image:", image_output)
    print("Predictions JSON:", json_output)

    if not args.no_benchmark and benchmark_config["enabled"]:
        warmup = (
            args.warmup
            if args.warmup is not None
            else benchmark_config["warmup_iterations"]
        )

        iterations = (
            args.iterations
            if args.iterations is not None
            else benchmark_config["measured_iterations"]
        )

        print("\nRunning inference benchmark...")

        benchmark_results = benchmark_detector(
            detector,
            image,
            warmup_iterations=warmup,
            measured_iterations=iterations,
        )

        benchmark_output = output_dir / f"{stem}_benchmark.json"

        with benchmark_output.open("w", encoding="utf-8") as file:
            json.dump(benchmark_results, file, indent=4)

        print("\nBenchmark results:")
        print(json.dumps(benchmark_results, indent=4))

        print("Benchmark JSON:", benchmark_output)


if __name__ == "__main__":
    main()