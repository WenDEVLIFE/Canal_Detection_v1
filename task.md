# CanalGuard AI Development Tasks

This checklist is the execution plan for the two-model offline canal-inspection prototype. Keep structural-damage and waste detection pipelines independent, preserve raw data, and mark a task complete only when its evidence is recorded.

## Quick status

| Phase | Status | Current gate |
|---|---|---|
| 1. Environment setup | Mostly complete; version evidence pending | Record reproducible environment metadata |
| 2. Dataset engineering | Audit complete; provenance/class mapping caveats remain | Confirm DamSegment class IDs and provenance policy |
| 3. Model training | Not started | Dataset gate must pass |
| 4. Model evaluation | Not started | Candidate models required |
| 5. Edge AI optimization | Not started | Exported candidate required |
| 6. Mobile development | Not started | Stable model contract required |

## Phase 1 — Environment setup

- [x] Create project directories.
- [x] Configure the Python virtual environment.
- [x] Install CUDA-compatible PyTorch.
- [x] Verify GPU availability.
- [x] Install AI development dependencies.
- [ ] Record Python, PyTorch, CUDA, GPU, driver and package versions.
- [ ] Freeze the working dependency set.

## Phase 2 — Dataset engineering

### Source and architecture

- [x] Identify the target environment: visible concrete roadside drainage canals.
- [x] Select public datasets for structural damage and floating waste/vegetation.
- [x] Download both datasets and preserve the raw archives.
- [x] Decide on two independent models and scanning modes.
- [x] Inspect archive structure and annotation formats.

### Audit and validation

- [x] Perform exploratory data analysis.
- [x] Validate image-label pairing and YOLO annotation geometry.
- [x] Cross-check DamSegment JSON and YOLO annotations.
- [x] Analyze class distributions.
- [x] Identify corrupted images and exact duplicates.
- [x] Verify dataset licenses, DOIs and attribution requirements.
- [x] Generate per-image manifests with SHA-256 and perceptual hashes.
- [x] Record audit findings under `reports/`.

### Splits and leakage control

- [x] Preserve the publisher-provided Banjarmasin split.
- [x] Create a conservative DamSegment perceptual-group split.
- [x] Assign perceptual groups atomically to one split.
- [x] Verify that no generated perceptual group crosses train/validation/test.
- [ ] Recover author-provided DamSegment parent-image/source-group metadata.
- [ ] Confirm DamSegment class-ID names from authoritative source documentation.
- [ ] Replace the proxy split if author provenance becomes available.
- [ ] Create verified `data.yaml` files after class mappings are confirmed.
- [ ] Review the dataset gate in `docs/DATASET.md` before training.

## Phase 3 — Model training

- [ ] Establish a reproducible baseline configuration for each model.
- [ ] Run a short structural-damage smoke test.
- [ ] Fine-tune the structural-damage YOLO11n model.
- [ ] Run a short waste-detection smoke test.
- [ ] Fine-tune the waste YOLO11n model.
- [ ] Train comparable YOLO11s candidates.
- [ ] Save effective configuration, seeds, checkpoints and logs.
- [ ] Analyze training curves for overfitting and underfitting.
- [ ] Tune hyperparameters using validation data only.
- [ ] Keep the two model pipelines, weights and datasets independent.

## Phase 4 — Model evaluation

- [ ] Freeze candidate checkpoints and operating thresholds.
- [ ] Measure per-class precision and recall.
- [ ] Measure F1-score, mAP50 and mAP50–95.
- [ ] Generate confusion matrices and precision-recall curves.
- [ ] Review false positives and false negatives by failure mode.
- [ ] Evaluate on the untouched test split.
- [ ] Test generalization on local canal images without tuning on them.
- [ ] Document domain mismatch and model-selection rationale.
- [ ] Do not infer real-world safety from dataset metrics.

## Phase 5 — Edge AI optimization

- [ ] Export candidate models to ONNX.
- [ ] Convert compatible candidates to TensorFlow Lite.
- [ ] Verify preprocessing, output schema and prediction parity.
- [ ] Evaluate FP16 variants.
- [ ] Evaluate INT8 variants using training-only calibration data.
- [ ] Compare model file sizes.
- [ ] Benchmark inference latency and sustained performance.
- [ ] Measure mobile memory consumption.
- [ ] Quantify accuracy changes after optimization.
- [ ] Record the selected deployment artifact and attribution.

## Phase 6 — Mobile development

- [ ] Create the Flutter application shell.
- [ ] Implement structural-damage scanning mode.
- [ ] Implement waste-detection scanning mode.
- [ ] Load only the selected model for the active mode.
- [ ] Implement camera and photo inference.
- [ ] Render detection overlays and confidence values.
- [ ] Implement preliminary maintenance assessment with inconclusive states.
- [ ] Implement offline inspection records.
- [ ] Preserve user control of photos and optional location data.
- [ ] Test permissions, offline behavior, mode switching and error handling.
- [ ] Test on representative physical mobile devices.

## Engineering principles

- Preserve original raw datasets and keep generated data out of Git.
- Maintain separate training pipelines, weights and model contracts.
- Prevent leakage by splitting groups, not merely individual files.
- Make experiments reproducible with configuration, seeds and logs.
- Verify schemas, class IDs and licenses from evidence.
- Measure performance instead of guessing.
- Keep solutions minimal and explain architectural tradeoffs.
- Treat local canal images as qualitative generalization checks, not a benchmark.
- Do not claim hidden-damage detection, structural certification or automatic repair advice.

## Definition of done

A task is complete only when the implementation works, the developer can explain the reasoning, inputs/outputs and assumptions are documented, and tests or other evidence are recorded. Do not fabricate counts, accuracy, class mappings, license terms or benchmark results.

## Immediate next task

Resolve the remaining DamSegment dataset gate: obtain authoritative class-ID mapping and decide whether to retain the perceptual-group proxy split or replace it with author-provided provenance metadata. Do not begin full training until that decision is documented.
