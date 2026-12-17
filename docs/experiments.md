# Experiment Log

Record every meaningful experiment, including unsuccessful runs. Do not enter estimated or fabricated metrics.

## Experiment template

```yaml
experiment_id: "EXP-YYYYMMDD-001"
phase: ""
question: ""
git_commit: ""
config_path: ""
dataset:
  name: ""
  version_or_source: ""
  split: ""
seed: 42
model:
  architecture: ""
  checkpoint: ""
hardware:
  os: ""
  cpu: ""
  gpu: ""
  vram_gb: null
  ram_gb: null
software:
  python: ""
  pytorch: ""
  cuda: ""
metrics: {}
artifacts: []
observations: ""
limitations: ""
```

## Runs

_No experiments have been run yet._

## DET-001: RT-DETR-R18 Inference Smoke Test

Status: Successful

### Configuration
- Model: PekingU/rtdetr_r18vd
- Architecture: RT-DETR-R18
- Framework: PyTorch 2.12.1
- Transformers: 5.27.1
- Precision: FP32
- GPU: NVIDIA RTX 4050 Laptop GPU
- CUDA: 13.2
- Image: COCO fixture 000000257813.jpg
- Resolution: 640 x 360
- Confidence threshold: 0.30
- Warmup: 10
- Iterations: 100

### Results
- Mean latency: 45.2841 ms
- Median latency: 43.3846 ms
- P95 latency: 59.2389 ms
- Effective single-image FPS: 22.0828
- Peak allocated GPU memory: 0.1797 GB
- Peak reserved GPU memory: 0.2559 GB
- Detections: 23

### Validation
- CUDA inference successful
- Bounding-box postprocessing successful
- Visualization successful
- JSON export successful
- Pytest: 8 passed
- Ruff: All checks passed

### Limitations
This experiment is an inference smoke test.
The image is not a pedestrian-specific evaluation sample.
No detection accuracy or mAP claims are made.