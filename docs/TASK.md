# Development Checklist

Progress based on the developer's edited learning context; completion is self-reported, not independently verified.

## Phase 1 — Environment
- [x] Create project directories.
- [x] Configure Python virtual environment.
- [x] Install CUDA-compatible PyTorch.
- [x] Verify GPU availability.
- [x] Install AI development dependencies.
- [ ] Record Python, package, CUDA and GPU versions; freeze working dependencies.

## Phase 2 — Dataset engineering (current)
- [x] Identify target environment.
- [x] Select and download two public datasets.
- [x] Decide independent detectors.
- [x] Inspect archives initially.
- [ ] Inventory source files and original labels for each dataset.
- [ ] Verify licenses, attribution and versions.
- [ ] Complete EDA notebooks: dimensions, class counts, example overlays and quality issues.
- [ ] Validate annotations and identify corrupt, duplicate or missing files.
- [ ] Establish grouping and leakage-safe splits; record manifests.
- [ ] Prepare verified class maps and data.yaml files.
- [ ] Review audit report before training.

## Phase 3 — Training
- [ ] Run short damage model smoke test.
- [ ] Train YOLO11n damage baseline; save results.
- [ ] Run short waste model smoke test.
- [ ] Train YOLO11n waste baseline; save results.
- [ ] Train YOLO11s candidates using comparable settings.
- [ ] Analyze loss curves, overfitting and failure modes; tune using validation only.

## Phase 4 — Evaluation
- [ ] Freeze candidate models and operating thresholds.
- [ ] Evaluate per-class precision, recall, F1, mAP50 and mAP50–95.
- [ ] Analyze confusion matrix, PR curves and false detections.
- [ ] Perform qualitative local canal testing and document domain gap.
- [ ] Record held-out results and model selection rationale.

## Phase 5 — Edge AI
- [ ] Export ONNX and TFLite in compatible environment.
- [ ] Verify preprocessing, output schema and prediction parity.
- [ ] Compare FP16 and INT8 variants using training-only calibration.
- [ ] Measure sizes, latency, memory, sustained performance and accuracy changes.
- [ ] Package chosen model manifests and attribution.

## Phase 6 — Android app (Jetpack Compose)
- [ ] Create app and implement scan mode selection.
- [ ] Implement single-model lifecycle and camera/photo inference.
- [ ] Display detection overlays and confidence.
- [ ] Implement preliminary recommendations and inconclusive states.
- [ ] Save local history, photos, optional GPS and PDF reports.
- [ ] Test permissions, offline behavior, mode switching and errors.
- [ ] Benchmark on representative phones and document limitations.

## Immediate next task
Work on `01_damage_dataset_analysis.ipynb` first. Inventory images and annotations, inspect class metadata, display sample ground-truth boxes and calculate class distributions. Repeat independently for waste. Do not start full training until the dataset gate in DATASET.md passes.

## Definition of done per task
Implementation works; developer can explain why; inputs/outputs and assumptions are documented; tests or evidence are recorded; no fabricated results; checklist is updated only after completion.
