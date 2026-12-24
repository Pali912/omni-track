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

## DET-005 — MOT17 Dataset Validation

Status: Structural validation successful.

Dataset:
- MOT17 training split
- FRCNN variants
- Seven underlying sequences
- 5,316 images
- 204,701 total annotations
- 112,297 valid pedestrian annotations

Image verification:
- All 5,316 images verified.
- Sequence metadata validated.
- Frame numbering validated.
- Ground-truth annotation parsing successful.

Boundary analysis:
- 26,122 annotations extend beyond image boundaries.
- This is consistent with the MOTChallenge annotation
  convention of annotating the full extent of cropped people.

Policy:
- Original annotations are preserved.
- No bounding boxes are automatically clipped.
- Distractor preprocessing follows MOTChallenge conventions.
- Boundary cases are documented for evaluation.

Dataset manifest:
D:/omni-track-data/manifests/
mot17_train_frcnn_manifest.json

## DET-005 — MOT17 Dataset Validation

Status: Successful

- Dataset: MOT17 training split
- Selected variant: FRCNN
- Sequences validated: 7
- Images verified: 5,316 / 5,316
- Total annotations: 204,701
- Valid pedestrian annotations: 112,297
- All sequence metadata validated.
- Original annotations preserved.
- Boundary annotations visually inspected.

## DET-006 — MOT17 Pedestrian Detection Pilot

Status: Preliminary results

- Model: RT-DETR-R18
- GPU: NVIDIA RTX 4050 Laptop GPU
- Precision: FP32
- Sequence: MOT17-11-FRCNN
- Frames evaluated: 100
- Prediction confidence floor: 0.001
- Operating-point confidence: 0.30

Results:
- AP50: 0.520913
- mAP50-95: 0.351908
- Mean latency: 62.023 ms
- P95 latency: 65.414 ms
- Effective FPS: 13.886
- Ground-truth pedestrians: 1,439
- Predictions after preprocessing: 10,855

Note:
These are preliminary custom-evaluator pilot results.
Full seven-sequence benchmarking and protocol validation
remain pending. 

## Experiment: Full MOT17 RT-DETR-R18 FP32 Baseline

- Dataset: MOT17 train, FRCNN variant
- Sequences: 7
- Frames: 5,316
- Ground-truth pedestrians: 112,297
- Model: PekingU/rtdetr_r18vd
- Precision: FP32
- Prediction confidence floor: 0.001
- Operating confidence threshold: 0.30
- Evaluation: OmniTrack custom 101-point pedestrian AP
- IoU thresholds: 0.50 to 0.95

### Pooled results

- AP50: 0.588283
- mAP50-95: 0.310251
- Effective FPS: 11.638
- Frame-weighted mean latency: 66.606 ms
- Predictions evaluated: 425,729

### Per-sequence results

| Sequence | AP50 | mAP50-95 |
|---|---:|---:|
| MOT17-02-FRCNN | 0.4342 | 0.2334 |
| MOT17-04-FRCNN | 0.6286 | 0.3553 |
| MOT17-05-FRCNN | 0.7037 | 0.3270 |
| MOT17-09-FRCNN | 0.7462 | 0.4505 |
| MOT17-10-FRCNN | 0.6334 | 0.3054 |
| MOT17-11-FRCNN | 0.6772 | 0.4393 |
| MOT17-13-FRCNN | 0.5996 | 0.2710 |

Results:
D:\omni-track-data\outputs\detection\mot17_full\full_frcnn_rtdetr_r18_fp32

Note: These are custom detection AP metrics, not official MOTChallenge tracking metrics.

## Experiment: MOT17 Full Detection Error Analysis

Dataset: MOT17 train, FRCNN
Frames: 5,316
Sequences: 7
Ground-truth pedestrians: 112,297

Operating point:
- Confidence threshold: 0.30
- IoU threshold: 0.50

### Pooled metrics

- True positives: 58,046
- False positives: 18,181
- False negatives: 54,251
- Precision: 0.761489
- Recall: 0.516897
- F1: 0.615794
- AP50: 0.588283
- mAP50-95: 0.310251

### Recall by relative pedestrian height

| Category | TP | GT | Recall |
|---|---:|---:|---:|
| Small | 680 | 4,653 | 0.1461 |
| Medium | 16,595 | 47,813 | 0.3471 |
| Large | 40,771 | 59,831 | 0.6814 |

### Recall by visibility

| Category | TP | GT | Recall |
|---|---:|---:|---:|
| Low | 8,091 | 45,904 | 0.1763 |
| Medium | 9,854 | 18,098 | 0.5445 |
| High | 40,101 | 48,295 | 0.8303 |

### Main observations

1. Low-visibility pedestrian detection is a major weakness.
2. Small pedestrians have substantially lower recall.
3. MOT17-02 has the lowest sequence-level F1.
4. MOT17-04 has high precision but substantial missed detections.
5. MOT17-09 has the strongest sequence-level F1.

These are custom OmniTrack diagnostic metrics, not official MOTChallenge tracking metrics.

Results:
D:\omni-track-data\outputs\detection\mot17_full\full_frcnn_rtdetr_r18_fp32\error_analysis


## Experiment: OmniTrack SORT — Full MOT17 FRCNN Tracking Evaluation

### Experimental configuration

- Tracker: OmniTrack SORT
- Detector: RT-DETR-R18 FP32
- Dataset: MOT17 training split, FRCNN variant
- Sequences: 7
- Frames: 5,316
- Ground-truth pedestrian detections: 112,297
- Detection confidence threshold: 0.30
- IoU association threshold: 0.30
- Minimum track hits: 3
- Maximum track age: 30 frames
- Evaluation toolkit: TrackEval
- Evaluation metrics: HOTA, CLEAR, Identity
- MOT17 preprocessing: Enabled

### Combined tracking results

| Metric | Result |
|---|---:|
| HOTA | 37.764 |
| DetA | 37.698 |
| AssA | 38.476 |
| MOTA | 37.840 |
| IDF1 | 43.727 |
| IDP | 57.540 |
| IDR | 35.262 |
| ID switches | 1,223 |
| False positives | 12,551 |
| False negatives | 56,030 |
| Fragmentations | 2,058 |
| Mostly tracked | 126 |
| Partially tracked | 257 |
| Mostly lost | 163 |

### Per-sequence results

| Sequence | HOTA | MOTA | IDF1 |
|---|---:|---:|---:|
| MOT17-02-FRCNN | 29.431 | 21.710 | 35.628 |
| MOT17-04-FRCNN | 40.201 | 42.044 | 46.529 |
| MOT17-05-FRCNN | 43.565 | 41.680 | 57.076 |
| MOT17-09-FRCNN | 43.769 | 50.817 | 50.582 |
| MOT17-10-FRCNN | 29.557 | 39.131 | 32.532 |
| MOT17-11-FRCNN | 44.680 | 42.423 | 46.794 |
| MOT17-13-FRCNN | 32.970 | 33.053 | 41.091 |

### Research observations

1. IoU-based association provides a functional SORT baseline.
2. Detection coverage remains a significant limitation.
3. Identity association requires improvement.
4. MOT17-02 and MOT17-10 are particularly challenging.
5. Appearance-based Re-ID and low-confidence detection association are promising next research directions.

These results represent the seven-sequence MOT17 FRCNN training subset, not the official MOT17 test benchmark.

### Output configuration

- SORT results: D:\omni-track-data\outputs\tracking\mot17_sort_rtdetr_r18_conf030
- Evaluation data: D:\omni-track-data\tracking_evaluation
- Evaluator: TrackEval


## Experiment: OmniTrack ByteTrack — Full MOT17 Evaluation

### Configuration

- Detector: RT-DETR-R18 FP32
- Tracker: OmniTrack ByteTrack-style two-stage association
- Dataset: MOT17 FRCNN training subset
- Sequences: 7
- Frames: 5,316
- High confidence threshold: 0.50
- Low confidence threshold: 0.10
- New track threshold: 0.60
- High-stage IoU: 0.20
- Low-stage IoU: 0.10
- Maximum track age: 30
- Minimum hits: 3
- Evaluation: TrackEval
- Metrics: HOTA, CLEAR, Identity
- MOT17 preprocessing: Enabled

### Combined results

| Metric | SORT | ByteTrack |
|---|---:|---:|
| HOTA | 37.764 | 37.833 |
| DetA | 37.698 | 32.596 |
| AssA | 38.476 | 44.392 |
| MOTA | 37.840 | 32.672 |
| IDF1 | 43.727 | 43.561 |
| ID switches | 1223 | 379 |
| False positives | 12551 | 10221 |
| False negatives | 56030 | 65007 |

### ByteTrack diagnostics

- Frames processed: 5,316
- Track observations emitted: 59,917
- High-stage matches: 44,668
- Low-stage recovery matches: 15,816
- Sequence-local track IDs (summed): 500

### Research observations

1. ByteTrack increased AssA by 5.916 percentage points.
2. Identity switches decreased by approximately 69%.
3. False positives decreased by 2,330.
4. False negatives increased by 8,977.
5. MOTA decreased by 5.168 percentage points.
6. Overall HOTA remained nearly unchanged.
7. MOT17-10 showed the strongest HOTA improvement.
8. MOT17-02 requires further investigation.

Conclusion:
Two-stage association improved identity association and reduced
identity switches, but detection coverage declined under the
current confidence and track-creation thresholds.

These are development results on the seven-sequence MOT17 FRCNN
training subset, not official test-set leaderboard results.

Results:
D:\omni-track-data\outputs\tracking\mot17_bytetrack_rtdetr_r18git reset --mixed HEAD~1


## ByteTrack New-Track Threshold Ablation — Full MOT17 FRCNN

### Objective

Evaluate the effect of changing ByteTrack's new-track confidence threshold while keeping all other tracker parameters fixed.

The experiment compares BT-01 and BT-02 using cached RT-DETR detections across all seven MOT17 FRCNN training sequences.

### Experimental setup

- Dataset: MOT17 train, FRCNN detector variant
- Sequences: MOT17-02, 04, 05, 09, 10, 11, 13
- Total frames: 5,316
- Detector: RT-DETR R18, cached FP32 predictions
- Evaluation: TrackEval
- Metrics: HOTA, CLEAR, Identity

### Tracker configurations

| Parameter | BT-01 | BT-02 |
|---|---:|---:|
| Track threshold | 0.50 | 0.50 |
| Low threshold | 0.10 | 0.10 |
| New-track threshold | 0.60 | 0.50 |
| High IoU threshold | 0.20 | 0.20 |
| Low IoU threshold | 0.10 | 0.10 |
| Max age | 30 | 30 |
| Minimum hits | 3 | 3 |
| Class-aware association | True | True |

Only the new-track threshold changes.

### Combined TrackEval results

| Metric | BT-01 | BT-02 |
|---|---:|---:|
| HOTA | 37.833 | 38.607 |
| DetA | 32.596 | 35.295 |
| AssA | 44.392 | 42.760 |
| MOTA | 32.672 | 35.525 |
| IDF1 | 43.561 | 45.338 |
| ID switches | 379 | 435 |
| False positives | 10,221 | 11,901 |
| False negatives | 65,007 | 60,068 |

### Sequence-level HOTA

| Sequence | BT-01 | BT-02 |
|---|---:|---:|
| MOT17-02-FRCNN | 24.632 | 25.419 |
| MOT17-04-FRCNN | 40.183 | 41.315 |
| MOT17-05-FRCNN | 41.684 | 42.249 |
| MOT17-09-FRCNN | 41.068 | 41.597 |
| MOT17-10-FRCNN | 37.495 | 37.553 |
| MOT17-11-FRCNN | 45.515 | 45.405 |
| MOT17-13-FRCNN | 33.543 | 34.481 |

### Analysis

BT-02 improves combined HOTA by 0.774 percentage points, DetA by 2.699 percentage points, MOTA by 2.853 percentage points, and IDF1 by 1.777 percentage points.

However, AssA decreases by 1.632 percentage points. ID switches increase from 379 to 435, and false positives increase from 10,221 to 11,901. False negatives decrease by 4,939.

BT-02 improves detection performance and overall tracking metrics, but the increase in false positives and identity switches indicates a trade-off between track recovery and identity consistency.

### Conclusion

BT-02 is a promising experimental configuration, but it is not yet established as a universal replacement for BT-01.

BT-01 remains the reference baseline. Further experiments should investigate track lifecycle management and association quality, particularly reducing false-positive tracks and identity switches without sacrificing detection recall.

These results cover the seven FRCNN sequences from the MOT17 training split. They must not be interpreted as independent test-set results.



## ByteTrack Track Lifecycle Ablation — Full MOT17 FRCNN

### Objective

Evaluate the effect of the minimum number of consecutive hits required to confirm a track.

BT-02 confidence thresholds were held constant:
- Track threshold: 0.50
- Low threshold: 0.10
- New-track threshold: 0.50

### Experimental configurations

| Configuration | Min hits |
|---|---:|
| LC-01 | 3 |
| LC-02 | 4 |
| LC-03 | 5 |

All other parameters were held constant.

### Dataset and evaluation

- Dataset: MOT17 training split
- Detector variant: FRCNN
- Sequences: MOT17-02, 04, 05, 09, 10, 11, 13
- Total frames: 5,316 per configuration
- Evaluation framework: TrackEval
- Metrics: HOTA, CLEAR, Identity

### Combined results

| Metric | LC-01 | LC-02 | LC-03 |
|---|---:|---:|---:|
| HOTA | 38.607 | 38.638 | 38.460 |
| DetA | 35.295 | 34.493 | 33.921 |
| AssA | 42.760 | 43.786 | 44.083 |
| MOTA | 35.525 | 34.810 | 34.419 |
| IDF1 | 45.338 | 45.432 | 45.107 |
| ID switches | 435 | 405 | 361 |
| FP | 11,901 | 11,053 | 10,373 |
| FN | 60,068 | 61,748 | 62,911 |
| Fragments | 767 | 720 | 674 |

### Sequence-level HOTA

| Sequence | LC-01 | LC-02 | LC-03 |
|---|---:|---:|---:|
| MOT17-02-FRCNN | 25.419 | 25.258 | 24.989 |
| MOT17-04-FRCNN | 41.315 | 41.731 | 41.528 |
| MOT17-05-FRCNN | 42.249 | 42.168 | 41.491 |
| MOT17-09-FRCNN | 41.597 | 41.886 | 41.924 |
| MOT17-10-FRCNN | 37.553 | 36.437 | 36.387 |
| MOT17-11-FRCNN | 45.405 | 45.559 | 46.106 |
| MOT17-13-FRCNN | 34.481 | 34.335 | 33.783 |

### Analysis

Increasing min_hits reduces false positives, identity switches, and track fragmentation.

LC-02 achieves the highest combined HOTA and IDF1, with modest improvements over LC-01. LC-03 achieves the lowest ID switches and false positives, but increases false negatives and slightly reduces HOTA and IDF1.

### Conclusion

LC-02 (min_hits=4) is the preferred experimental candidate because it provides the best overall balance in this evaluation.

LC-01 remains the reference baseline. LC-03 is retained as a conservative alternative.

These results are from the seven FRCNN sequences in the MOT17 training split and are not independent test-set results.
