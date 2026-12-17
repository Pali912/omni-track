# OmniTrack

**Open-world multimodal multi-camera tracking, re-identification, and temporal video retrieval.**

OmniTrack is a research and engineering project to build a reproducible computer-vision system that detects and tracks objects in authorized video datasets, forms tracklets, associates observations across camera views, and retrieves relevant video segments using text, images, and temporal descriptions.

> **Project status:** Planning / Phase 0 — repository and environment setup. No benchmark results are claimed yet.

## Project goals

1. Implement and evaluate core detection and multi-object tracking algorithms.
2. Train person re-identification models and evaluate cross-domain generalization.
3. Associate tracklets across cameras while representing uncertainty explicitly.
4. Retrieve tracklets and temporal video segments from natural-language, image, and video queries.
5. Refine retrieved results with video segmentation and evidence clips.
6. Optimize and serve the system with reproducible latency, throughput, and accuracy measurements.
7. Publish a technical report with baselines, ablations, error analysis, and documented limitations.

## Research contributions under investigation

These are proposed research directions, not established novelty claims. Their novelty must be checked through a literature review and measured against strong baselines.

### 1. UTIG — Uncertainty-aware Temporal Identity Graph

Represent tracklets as graph nodes and candidate cross-camera associations as edges. Candidate compatibility may use identity appearance, motion, camera topology, temporal feasibility, and observation quality. The system should be able to **match**, **reject**, or **abstain as uncertain** rather than forcing every pair into an identity link.

**Research question:** Does quality-aware, uncertainty-calibrated graph association improve cross-camera identity consistency and reduce false links compared with appearance-only and simpler spatio-temporal baselines?

### 2. TSR — Temporal Semantic Retrieval

Aggregate visual, semantic, and temporal information across tracklets or video segments so retrieval can distinguish between visually similar observations with different temporal context.

**Research question:** Does temporal aggregation improve text-to-tracklet retrieval and temporal moment localization compared with frame-level image-text similarity?

### 3. DG-ReID — Domain-Generalized Re-Identification

Evaluate and improve the transfer of identity representations across datasets, camera environments, viewpoints, illumination conditions, and occlusion levels.

**Research question:** Which training and representation strategies reduce the performance gap on unseen camera domains?

## System architecture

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

## Roadmap and release gates

Each phase should produce working code, tests, configuration, documentation, and recorded experimental results before it is considered complete. Version tags are created only after the phase's acceptance criteria pass.

| Phase | Target release | Scope | Exit criteria |
|---|---|---|---|
| 0. Foundation | `v0.0` | Git repository, Python environment, project conventions, tests, documentation, hardware verification | Clean environment; import and test checks pass; setup is documented |
| 1. Detection baseline | `v0.1` | Compare suitable pretrained detector baselines; dataset preparation; inference and evaluation scripts | Reproducible detection metrics and latency report |
| 2. Detector from scratch | `v0.2` | PyTorch backbone/neck/head, assignment, losses, decoding, NMS, mAP evaluator | Train/evaluate/infer pipeline works; mathematical unit tests pass |
| 3. Tracking from scratch | `v0.3` | Kalman filter, Hungarian assignment, two-stage association, camera-motion compensation, lifecycle management | Tracker tests and standardized MOT evaluation completed |
| 4. Person Re-ID | `v0.4` | ResNet-family baselines, CE/triplet losses, PK sampling, evaluation and embedding export | Rank-1/mAP results and reproducible checkpoints |
| 5. Cross-camera baseline | `v0.5` | Tracklet extraction, camera topology, temporal constraints, baseline clustering | Baseline association metrics and error analysis |
| 6. UTIG | `v0.6` | Graph nodes/edges, quality-aware scoring, calibration, constraints, global association | Ablations against multiple baselines; false-link and calibration analysis |
| 7. Multimodal search | `v0.7` | Text/image encoders, tracklet aggregation, Qdrant, metadata filters and reranking | Retrieval benchmark with Recall@K, mAP and MRR |
| 8. TSR and temporal grounding | `v0.8` | Temporal pooling/attention, segment scoring, event intervals and temporal retrieval | Temporal localization benchmark and ablations |
| 9. Segmentation and evidence | `v0.9` | SAM 2 refinement on retrieved clips, masks, clip generation and provenance | Reproducible mask/evidence output on evaluation clips |
| 10. Inference optimization | `v0.10` | PyTorch/ONNX/TensorRT comparisons, FP16/INT8 where supported, batching and profiling | Accuracy-versus-latency/throughput report on recorded hardware |
| 11. Application and operations | `v0.11` | FastAPI, WebSockets, React dashboard, PostgreSQL, Docker, monitoring and CI | End-to-end demo, API/integration tests and deployment instructions |
| 12. Research release | `v1.0` | Literature review, methodology, complete ablations, error analysis, model/data cards and technical report | Reproducible report and documented demonstration |

**Indicative schedule:** approximately 26–28 weeks for one developer, depending on hardware, dataset access, training time, and the depth of experiments. This is a planning estimate, not a deadline guarantee.

### Advanced extensions — only after the core system works

- Open-world / unknown-object discovery and class-agnostic tracking.
- Action recognition and human-object interaction understanding.
- Continual learning and drift detection, with forgetting evaluation.
- Active-learning workflows for authorized annotation and review.
- Edge inference and adaptive stream scheduling.
- Federated learning or multi-node inference as separate research extensions.

These extensions are not prerequisites for the `v1.0` core release.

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

Dependencies and versions will be pinned after hardware and platform compatibility are verified. Do not install CUDA or TensorRT versions by guesswork.

## Dataset and evaluation plan

Datasets will be added only after their terms, access requirements, intended split, and suitability for the task have been checked. Preserve original splits where required and document any derived split.

| Task | Candidate datasets / tools | Main metrics |
|---|---|---|
| Detection | MOT17, CrowdHuman; VisDrone as a distinct aerial/small-object stress test | mAP50, mAP50-95, precision, recall, per-class AP |
| Tracking | MOT17, MOT20; TrackEval | HOTA, IDF1, MOTA, ID switches, fragmentation |
| Person Re-ID | Market-1501, MSMT17 subject to access terms | Rank-1, Rank-5, mAP |
| Cross-camera | WILDTRACK and appropriately licensed multi-camera data | Association precision/recall/F1, IDF1, false-link rate |
| Text-person retrieval | CUHK-PEDES and other licensed text-image Re-ID benchmarks | Recall@K, mAP, MRR |
| Temporal grounding | Charades-STA, ActivityNet Captions, subject to terms | Recall@IoU, temporal mAP, localization error |
| Segmentation | SAM 2 evaluation clips with documented rights | Mask IoU, Dice, propagation quality |
| Systems | Fixed, documented hardware and workloads | FPS, throughput, p50/p95 latency, GPU memory |

A separate OmniTrack evaluation set may be curated from authorized data with tracklet-pair labels, camera/time metadata, text descriptions, temporal intervals, and hard negatives. Avoid identity/clip leakage between training and evaluation. Do not use DukeMTMC.

## Experiment and reproducibility policy

Every result must record:

- Experiment ID, timestamp, Git commit, configuration, and random seed.
- Dataset source/version, split, and preprocessing.
- Model architecture, checkpoint, and dependency versions.
- Hardware, GPU, VRAM, CPU, RAM, operating system, and runtime versions.
- Training duration and inference measurement protocol.
- Metrics, failure cases, and known limitations.

Use multiple seeds where computationally feasible. Report actual measured results only; do not invent or extrapolate benchmark numbers. Include negative results and failed experiments in `docs/experiments.md`.

## Repository layout (target)

```text
omni-track/
├── configs/                 # Phase-specific YAML configurations
├── omnitrack/
│   ├── ingestion/            # Decode, synchronize and manage streams
│   ├── detection/            # Baselines, scratch detector, losses and evaluation
│   ├── tracking/             # Kalman, assignment, two-stage tracking and CMC
│   ├── reid/                 # Models, losses, samplers, training and evaluation
│   ├── crosscam/             # Tracklets, topology, graph association and UTIG
│   ├── temporal/             # Motion, actions, events and temporal grounding
│   ├── search/               # Encoders, Qdrant, query parsing, reranking and TSR
│   ├── segmentation/         # SAM 2 refinement and evidence clips
│   ├── optim/                # ONNX, TensorRT, quantization and profiling
│   ├── serving/              # FastAPI and WebSocket services
│   ├── privacy/              # Retention, redaction and audit controls
│   └── utils/
├── scripts/                  # Training, evaluation, data and demo entry points
├── datasets/                 # Manifests and local-data instructions; no raw data in Git
├── tests/                    # Unit, integration, evaluation and regression tests
├── benchmarks/               # Benchmark protocols and result schemas
├── dashboard/                # React application
├── docker/                   # Build and runtime assets
├── docs/                     # Architecture, research, datasets and experiments
├── results/                  # Small, versioned metrics and plots; no private video
├── pyproject.toml
├── .gitignore
└── README.md
```

Directories will be added as their phase starts; this is the target architecture, not a requirement to create empty folders immediately.

## Engineering workflow

1. Work on one focused branch or phase at a time.
2. Make small commits with clear messages.
3. Add or update tests with each implementation step.
4. Run formatting, tests, and the relevant benchmark before pushing.
5. Record the Git commit associated with each experiment.
6. Merge completed phase branches to `main` and create the corresponding version tag.
7. Keep datasets, model weights, credentials, personal data, and large generated artifacts out of Git. Use documented storage or DVC where appropriate.

Suggested commit prefixes: `chore:`, `docs:`, `feat:`, `fix:`, `test:`, `refactor:`, `perf:`.

## Responsible-use and privacy boundaries

OmniTrack is intended for education and research on authorized, appropriately licensed datasets. Multi-camera person re-identification is surveillance-sensitive. Do not deploy it to identify or track private individuals without valid consent and a lawful basis. Minimize raw-video retention, restrict access, document data provenance and retention, and provide uncertainty rather than asserting an identity when evidence is insufficient. These measures reduce risk but do not eliminate it.

## License

**To be determined after dependency, model-weight, and dataset license review.** Do not assume that every dependency or pretrained checkpoint is MIT-compatible. See `THIRD_PARTY_NOTICES.md` when it is added. No third-party dataset or model weights are included in this repository by default.

## Current status

- [ ] Phase 0: environment and repository foundation
- [ ] Phase 1: detection baseline
- [ ] Phase 2: custom detector
- [ ] Phase 3: tracking from scratch
- [ ] Phase 4: person Re-ID
- [ ] Phase 5: cross-camera baseline
- [ ] Phase 6: UTIG
- [ ] Phase 7: multimodal search
- [ ] Phase 8: TSR and temporal grounding
- [ ] Phase 9: segmentation and evidence
- [ ] Phase 10: inference optimization
- [ ] Phase 11: application and operations
- [ ] Phase 12: research release

---

**OmniTrack is a work in progress.** Claims about accuracy, speed, scalability, or research novelty will be added only after the relevant experiments have been completed and documented.
