# OmniTrack

**Open-world multimodal multi-camera tracking, re-identification, and temporal video retrieval.**

OmniTrack is a research and engineering project to build a reproducible computer-vision system that detects and tracks objects in authorized video datasets, forms tracklets, associates observations across camera views, and retrieves relevant video segments using text, images, and temporal descriptions.

> **Project status:** Foundation and detection baseline completed. Core multi-object tracking algorithms implemented and evaluated. Tracking optimization and research experiments are in progress.

The project emphasizes implementing core algorithms, conducting controlled experiments, benchmarking against established metrics, and documenting engineering and research decisions.

---

## Project goals

1. Implement and evaluate core detection and multi-object tracking algorithms.
2. Train person re-identification models and evaluate cross-domain generalization.
3. Associate tracklets across cameras while representing uncertainty explicitly.
4. Retrieve tracklets and temporal video segments from natural-language, image, and video queries.
5. Refine retrieved results with video segmentation and evidence clips.
6. Optimize and serve the system with reproducible latency, throughput, and accuracy measurements.
7. Publish a technical report with baselines, ablations, error analysis, and documented limitations.

## Current implementation

The following components have been implemented and tested:

### Object detection

- RT-DETR R18 pretrained detector baseline.
- MOT17 FRCNN dataset loading and validation.
- Cached inference predictions and resumable evaluation.
- Detection benchmarking and latency measurement.
- Detection error analysis by object size and visibility.
- Precision, recall, F1 and mAP evaluation.

### Multi-object tracking

- Seven-dimensional Kalman bounding-box filter implemented using NumPy.
- Hungarian assignment with IoU-based matching.
- Track lifecycle management.
- Tentative, confirmed, lost and deleted track states.
- SORT tracker implementation.
- ByteTrack-style two-stage high/low-confidence association.
- Track ID management and sequence-local identities.
- MOTChallenge-format result writer.
- MOT17 tracking evaluation using TrackEval.
- Controlled confidence-threshold and lifecycle ablations.

The ByteTrack implementation is an independently implemented ByteTrack-style tracker. It should not be interpreted as a bit-for-bit reproduction of the upstream ByteTrack implementation.

### Research and engineering

- Reproducible experiment configurations.
- Unit tests and project-wide validation.
- Separate development and TrackEval Python environments.
- Detailed experiment records and benchmark comparisons.
- Git-based development workflow.

---

## Benchmark results

All reported detection and tracking benchmark results below use the seven MOT17 FRCNN training sequences:

- MOT17-02-FRCNN
- MOT17-04-FRCNN
- MOT17-05-FRCNN
- MOT17-09-FRCNN
- MOT17-10-FRCNN
- MOT17-11-FRCNN
- MOT17-13-FRCNN

**Total: 5,316 frames and 112,297 pedestrian ground-truth annotations.**

These are development results on the MOT17 training split, not official full MOT17 benchmark results or independent test-set results.

### 1. Object detection — RT-DETR R18

The initial detection baseline uses the pretrained RT-DETR R18 model (`PekingU/rtdetr_r18vd`).

| Metric | Result |
|---|---:|
| Frames evaluated | 5,316 |
| Ground-truth pedestrians | 112,297 |
| AP50 | 0.588283 |
| mAP50–95 | 0.310251 |
| Effective FPS | 11.638 |
| Frame-weighted mean latency | 66.606 ms |

Detection error analysis at confidence threshold 0.30 and IoU threshold 0.50:

| Metric | Result |
|---|---:|
| True positives | 58,046 |
| False positives | 18,181 |
| False negatives | 54,251 |
| Precision | 0.761489 |
| Recall | 0.516897 |
| F1 | 0.615794 |

The analysis identifies small and low-visibility pedestrians as particularly challenging cases.

### 2. Multi-object tracking — SORT and ByteTrack-style baseline

Tracking performance is evaluated using TrackEval with HOTA, CLEAR MOT and Identity metrics.

| Metric | SORT | ByteTrack-style BT-01 |
|---|---:|---:|
| HOTA | 37.764 | 37.833 |
| DetA | 37.698 | 32.596 |
| AssA | 38.476 | 44.392 |
| MOTA | 37.840 | 32.672 |
| IDF1 | 43.727 | 43.561 |
| ID switches | 1,223 | 379 |
| False positives | 12,551 | 10,221 |
| False negatives | 56,030 | 65,007 |

The ByteTrack-style implementation substantially reduces identity switches compared with the SORT baseline, while showing a detection-recall trade-off.

The two configurations use different confidence-handling strategies, so the results should be interpreted as a comparison of complete tracker configurations rather than an isolated algorithmic change.

### 3. ByteTrack confidence-threshold ablation

The initial threshold experiment evaluated five configurations. A subsequent full seven-sequence experiment compared BT-01 and BT-02.

| Parameter | BT-01 | BT-02 |
|---|---:|---:|
| Track threshold | 0.50 | 0.50 |
| Low threshold | 0.10 | 0.10 |
| New-track threshold | 0.60 | 0.50 |
| High IoU threshold | 0.20 | 0.20 |
| Low IoU threshold | 0.10 | 0.10 |
| Max age | 30 | 30 |
| Min hits | 3 | 3 |

Full seven-sequence results:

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

BT-02 improves HOTA, DetA, MOTA and IDF1, but also increases false positives and identity switches.

BT-02 is retained as the leading experimental configuration, not an established universal replacement.

### 4. Track lifecycle ablation

The lifecycle experiment investigates the minimum number of consecutive hits required to confirm a track.

The BT-02 confidence thresholds and all other tracker parameters are held constant.

| Configuration | Min hits |
|---|---:|
| LC-01 | 3 |
| LC-02 | 4 |
| LC-03 | 5 |

Full seven-sequence TrackEval results:

| Metric | LC-01 | LC-02 | LC-03 |
|---|---:|---:|---:|
| HOTA | 38.607 | 38.638 | 38.460 |
| DetA | 35.295 | 34.493 | 33.921 |
| AssA | 42.760 | 43.786 | 44.083 |
| MOTA | 35.525 | 34.810 | 34.419 |
| IDF1 | 45.338 | 45.432 | 45.107 |
| ID switches | 435 | 405 | 361 |
| False positives | 11,901 | 11,053 | 10,373 |
| False negatives | 60,068 | 61,748 | 62,911 |
| Track fragments | 767 | 720 | 674 |

LC-02 achieves the highest combined HOTA and IDF1, while LC-03 produces the lowest identity-switch and false-positive counts.

Increasing the confirmation threshold reduces false positives and identity switches, but also increases false negatives.

LC-02 (`min_hits=4`) is the current preferred experimental candidate. LC-01 remains the reference configuration, and LC-03 is retained as a conservative alternative.

### Evaluation limitations

- All tracking results use the seven MOT17 FRCNN training sequences.
- These results do not represent the complete 21-sequence MOT17 detector-variant benchmark.
- The experiments do not constitute an independent test-set evaluation.
- Metric improvements on this validation setup do not establish generalization to other datasets or camera environments.
- Detection and tracking results are reported separately.
- The proposed research contributions remain under investigation.

Detailed configurations, methodologies, per-sequence results, ablations and error analysis are documented in [`docs/experiments.md`](docs/experiments.md).

---

## Research contributions under investigation

These are proposed research directions, not established novelty claims. Their novelty must be checked through a literature review and measured against strong baselines.

### 1. UTIG — Uncertainty-aware Temporal Identity Graph

Represent tracklets as graph nodes and candidate cross-camera associations as edges. Candidate compatibility may use identity appearance, motion, camera topology, temporal feasibility, and observation quality.

The system should be able to **match, reject, or abstain as uncertain** rather than forcing every pair into an identity link.

**Research question:** Does quality-aware, uncertainty-calibrated graph association improve cross-camera identity consistency and reduce false links compared with appearance-only and simpler spatio-temporal baselines?

### 2. TSR — Temporal Semantic Retrieval

Aggregate visual, semantic, and temporal information across tracklets or video segments so retrieval can distinguish between visually similar observations with different temporal context.

**Research question:** Does temporal aggregation improve text-to-tracklet retrieval and temporal moment localization compared with frame-level image-text similarity?

### 3. DG-ReID — Domain-Generalized Re-Identification

Evaluate and improve the transfer of identity representations across datasets, camera environments, viewpoints, illumination conditions, and occlusion levels.

**Research question:** Which training and representation strategies reduce the performance gap on unseen camera domains?

---

## System architecture

The following is the target architecture. Implemented modules are being integrated with the remaining planned subsystems.

```mermaid
flowchart TD
    A[Authorized video datasets / camera streams] --> B[Ingestion, decoding and timestamp synchronization]
    B --> C[Object detection: pretrained baseline]
    B --> D[Custom PyTorch detector]
    C --> E[Per-camera multi-object tracker]
    D --> E
    E --> F[Tracklet construction and quality estimation]
    F --> G[Identity encoder: Re-ID]
    F --> H[Semantic encoder: CLIP / SigLIP family]
    F --> I[Motion and temporal representation]
    G --> J[UTIG cross-camera association]
    H --> K[TSR multimodal and temporal retrieval]
    I --> J
    I --> K
    J --> L[(Tracklet metadata and identity graph)]
    H --> M[(Qdrant vector index)]
    K --> M
    L --> N[Search API and query orchestration]
    M --> N
    N --> O[Temporal localization and ranked results]
    O --> P[SAM 2 mask refinement and evidence clips]
    P --> Q[FastAPI / WebSocket service]
    Q --> R[React dashboard]
    Q --> S[Metrics, logs and monitoring]
    T[PostgreSQL metadata] <--> Q
```

### Representation boundaries

OmniTrack keeps these representations distinct until a fusion method is explicitly calibrated and evaluated:

- **Identity representation:** whether observations may depict the same identity.
- **Semantic representation:** whether visual content matches a language or image description.
- **Temporal representation:** what happens and when it happens.
- **Quality / uncertainty:** how reliable an observation or association is.

Semantic similarity is not proof of identity. An uncertain cross-camera association must not be presented as a verified identity match.

---

## Roadmap and release gates

Each phase should produce working code, tests, configuration, documentation, and recorded experimental results before it is considered complete. Version tags are created only after the phase's acceptance criteria pass.

| Phase | Target release | Scope | Status |
|---|---|---|---|
| 0. Foundation | `v0.0` | Git repository, Python environment, project conventions, tests, documentation, hardware verification | Complete |
| 1. Detection baseline | `v0.1` | Pretrained detector baseline, dataset preparation, inference, benchmarking and error analysis | Complete |
| 2. Detector from scratch | `v0.2` | PyTorch backbone/neck/head, assignment, losses, decoding, NMS, mAP evaluator | Planned |
| 3. Tracking from scratch | `v0.3` | Kalman filter, Hungarian assignment, two-stage association, camera-motion compensation and lifecycle management | In progress |
| 4. Person Re-ID | `v0.4` | ResNet-family baselines, CE/triplet losses, PK sampling, evaluation and embedding export | Planned |
| 5. Cross-camera baseline | `v0.5` | Tracklet extraction, camera topology, temporal constraints and baseline clustering | Planned |
| 6. UTIG | `v0.6` | Graph nodes/edges, quality-aware scoring, calibration, constraints and global association | Planned |
| 7. Multimodal search | `v0.7` | Text/image encoders, tracklet aggregation, Qdrant, metadata filters and reranking | Planned |
| 8. TSR and temporal grounding | `v0.8` | Temporal pooling/attention, segment scoring, event intervals and temporal retrieval | Planned |
| 9. Segmentation and evidence | `v0.9` | SAM 2 refinement on retrieved clips, masks, clip generation and provenance | Planned |
| 10. Inference optimization | `v0.10` | PyTorch/ONNX/TensorRT comparisons, FP16/INT8 where supported, batching and profiling | Planned |
| 11. Application and operations | `v0.11` | FastAPI, WebSockets, React dashboard, PostgreSQL, Docker, monitoring and CI | Planned |
| 12. Research release | `v1.0` | Literature review, methodology, complete ablations, error analysis, model/data cards and technical report | Planned |

**Indicative schedule:** approximately 26–28 weeks for one developer, depending on hardware, dataset access, training time, and the depth of experiments. This is a planning estimate, not a deadline guarantee.

### Advanced extensions — only after the core system works

- Open-world / unknown-object discovery and class-agnostic tracking.
- Action recognition and human-object interaction understanding.
- Continual learning and drift detection, with forgetting evaluation.
- Active-learning workflows for authorized annotation and review.
- Edge inference and adaptive stream scheduling.
- Federated learning or multi-node inference as separate research extensions.

These extensions are not prerequisites for the `v1.0` core release.

---

## Planned technology stack

| Area | Candidate technology |
|---|---|
| Language | Python |
| Deep learning | PyTorch |
| Image/video processing | OpenCV, FFmpeg |
| Detection | Current pretrained detector baseline plus custom PyTorch implementation |
| Tracking | Custom Kalman, assignment, two-stage association and camera-motion modules |
| Re-ID | ResNet-50 / ResNet-50-IBN family and metric-learning objectives |
| Vision-language retrieval | CLIP / SigLIP family, selected after compatibility and license review |
| Segmentation | SAM 2 |
| Vector search | Qdrant |
| Metadata | PostgreSQL |
| API | FastAPI and WebSockets |
| Frontend | React |
| Optimization | ONNX Runtime and TensorRT, when supported by the hardware/OS combination |
| Experiments | MLflow |
| Tests and quality | pytest, Ruff, pre-commit, GitHub Actions |
| Packaging and deployment | Docker Compose |
| Monitoring | Prometheus and Grafana |

### Verified development environment

The current development environment includes:

| Component | Configuration |
|---|---|
| Operating system | Windows 11 |
| Python | 3.11.9 |
| PyTorch | 2.12.1+cu132 |
| CUDA | 13.2 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| GPU VRAM | 6 GB |
| Primary development IDE | Visual Studio Code |

Development and evaluation dependencies are isolated into separate Python environments to avoid incompatible package versions.

Dependencies and versions will be pinned after hardware and platform compatibility are verified. Do not install CUDA or TensorRT versions by guesswork.

---

## Dataset and evaluation plan

Datasets will be added only after their terms, access requirements, intended split, and suitability for the task have been checked. Preserve original splits where required and document any derived split.

| Task | Candidate datasets / tools | Main metrics |
|---|---|---|
| Detection | MOT17, CrowdHuman; VisDrone as a distinct aerial/small-object stress test | mAP50, mAP50–95, precision, recall, per-class AP |
| Tracking | MOT17, MOT20; TrackEval | HOTA, IDF1, MOTA, ID switches, fragmentation |
| Person Re-ID | Market-1501, MSMT17 subject to access terms | Rank-1, Rank-5, mAP |
| Cross-camera | WILDTRACK and appropriately licensed multi-camera data | Association precision/recall/F1, IDF1, false-link rate |
| Text-person retrieval | CUHK-PEDES and other licensed text-image Re-ID benchmarks | Recall@K, mAP, MRR |
| Temporal grounding | Charades-STA, ActivityNet Captions, subject to terms | Recall@IoU, temporal mAP, localization error |
| Segmentation | SAM 2 evaluation clips with documented rights | Mask IoU, Dice, propagation quality |
| Systems | Fixed, documented hardware and workloads | FPS, throughput, p50/p95 latency, GPU memory |

A separate OmniTrack evaluation set may be curated from authorized data with tracklet-pair labels, camera/time metadata, text descriptions, temporal intervals, and hard negatives. Avoid identity/clip leakage between training and evaluation. Do not use DukeMTMC.

---

## Experiment and reproducibility policy

Every result must record:

- Experiment ID, timestamp, Git commit, configuration, and random seed.
- Dataset source/version, split, and preprocessing.
- Model architecture, checkpoint, and dependency versions.
- Hardware, GPU, VRAM, CPU, RAM, operating system, and runtime versions.
- Training duration and inference measurement protocol.
- Metrics, failure cases, and known limitations.

Use multiple seeds where computationally feasible. Report actual measured results only; do not invent or extrapolate benchmark numbers. Include negative results and failed experiments in `docs/experiments.md`.

### Experiment documentation

Detailed experimental records are maintained in:

- `docs/experiments.md` — detector baselines, detection error analysis, SORT evaluation, ByteTrack evaluation, confidence-threshold ablation and track lifecycle ablation.
- Additional documentation will be added as Re-ID, cross-camera association and temporal retrieval experiments are implemented.

Large datasets, prediction files, model weights and TrackEval outputs are kept outside Git. Small, reproducible metrics and plots may be versioned when appropriate.

---

## Repository layout (target)

```text
omni-track/
├── configs/                  # Phase-specific YAML configurations
├── omnitrack/
│   ├── ingestion/             # Decode, synchronize and manage streams
│   ├── detection/             # Baselines, scratch detector, losses and evaluation
│   ├── tracking/              # Kalman, assignment, two-stage tracking and CMC
│   ├── reid/                  # Models, losses, samplers, training and evaluation
│   ├── crosscam/              # Tracklets, topology, graph association and UTIG
│   ├── temporal/              # Motion, actions, events and temporal grounding
│   ├── search/                # Encoders, Qdrant, query parsing, reranking and TSR
│   ├── segmentation/          # SAM 2 refinement and evidence clips
│   ├── optim/                 # ONNX, TensorRT, quantization and profiling
│   ├── serving/               # FastAPI and WebSocket services
│   ├── privacy/               # Retention, redaction and audit controls
│   └── utils/
├── scripts/                   # Training, evaluation, data and demo entry points
├── datasets/                  # Manifests and local-data instructions; no raw data in Git
├── tests/                     # Unit, integration, evaluation and regression tests
├── benchmarks/                # Benchmark protocols and result schemas
├── dashboard/                 # React application
├── docker/                    # Build and runtime assets
├── docs/                      # Architecture, research, datasets and experiments
├── results/                   # Small, versioned metrics and plots; no private video
├── pyproject.toml
├── .gitignore
└── README.md
```

Directories will be added as their phase starts; this is the target architecture, not a requirement to create empty folders immediately.

---

## Engineering workflow

1. Work on one focused branch or phase at a time.
2. Keep `main` as the stable integration branch and use feature branches for active development.
3. Make small commits with clear messages.
4. Add or update tests with each implementation step.
5. Run formatting, tests, and the relevant benchmark before pushing.
6. Record the Git commit associated with each experiment.
7. Update both `README.md` and `docs/experiments.md` when completing a significant milestone.
8. Merge completed work into `main` through a reviewed Pull Request.
9. Create version tags only after the relevant phase's acceptance criteria pass.
10. Keep datasets, model weights, credentials, personal data, and large generated artifacts out of Git. Use documented storage or DVC where appropriate.

Suggested commit prefixes: `chore:`, `docs:`, `feat:`, `fix:`, `test:`, `refactor:`, `perf:`.

---

## Responsible-use and privacy boundaries

OmniTrack is intended for education and research on authorized, appropriately licensed datasets.

Multi-camera person re-identification is surveillance-sensitive. Do not deploy it to identify or track private individuals without valid consent and a lawful basis.

Minimize raw-video retention, restrict access, document data provenance and retention, and provide uncertainty rather than asserting an identity when evidence is insufficient. These measures reduce risk but do not eliminate it.

---

## License

**To be determined after dependency, model-weight, and dataset license review.**

Do not assume that every dependency or pretrained checkpoint is MIT-compatible. See `THIRD_PARTY_NOTICES.md` when it is added. No third-party dataset or model weights are included in this repository by default.

---

## Current status

| Phase | Status |
|---|---|
| Phase 0: Environment and repository foundation | Complete |
| Phase 1: Detection baseline | Complete |
| Phase 2: Custom detector | Pending |
| Phase 3: Tracking from scratch | In progress |
| Phase 4: Person Re-ID | Planned |
| Phase 5: Cross-camera baseline | Planned |
| Phase 6: UTIG | Planned |
| Phase 7: Multimodal search | Planned |
| Phase 8: TSR and temporal grounding | Planned |
| Phase 9: Segmentation and evidence | Planned |
| Phase 10: Inference optimization | Planned |
| Phase 11: Application and operations | Planned |
| Phase 12: Research release | Planned |

**OmniTrack is a work in progress.** Claims about accuracy, speed, scalability, or research novelty will be added only after the relevant experiments have been completed and documented.

