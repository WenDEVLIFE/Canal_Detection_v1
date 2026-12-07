# CanalGuard AI Development Tasks

This checklist is the execution plan for the two-model offline canal-inspection prototype. Keep structural-damage and waste detection pipelines independent, preserve raw data, and mark a task complete only when its evidence is recorded.

## Quick status

| Phase | Status | Current gate |
|---|---|---|
| 1. Environment setup | Mostly complete; version evidence pending | Record reproducible environment metadata |
| 2. Dataset engineering | Audit complete; provenance/class mapping caveats remain | Confirm DamSegment class IDs and provenance policy |
| 3. Model training | Damage and waste baselines complete | Waste is now single-class `floater`; yolo11s comparison pending for waste |
| 4. Model evaluation | Damage and waste test evaluation complete | Verify DamSegment class-ID mapping wording before quoting class names |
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
- [ ] Confirm DamSegment class-ID names from authoritative source documentation. Partially resolved: `0 = crack`, `1 = spalling`, corroborated from the dataset's own published figures (Data in Brief 2026;66:112671, PMC13247583) and local box geometry — see `DAMAGE_LABELS` provenance comment. Written author confirmation is still outstanding.
- [ ] Replace the proxy split if author provenance becomes available.
- [x] Create `data.yaml` files for both datasets. Evidence: `datasets/processed/{damage,waste}/data.yaml`, validated by each trainer and by `check_det_dataset`. Damage class names remain placeholders in the YAML until retraining with the resolved mapping.
- [ ] Review the dataset gate in `docs/DATASET.md` before training.

## Phase 3 — Model training

- [ ] Establish a reproducible baseline configuration for each model.
- [x] Run a short structural-damage smoke test. Evidence: 3 epochs, `experiments/damage/yolo11n_640_20261203_102614_392325/`.
- [x] Fine-tune the structural-damage YOLO11n model. Evidence: 100 epochs, val mAP50 0.629, `experiments/damage/yolo11n_640_20261203_104219_646251/`, weights promoted to `models/trained/damage/`.
- [x] Run a short waste-detection smoke test. Evidence: 3 epochs, `experiments/waste/yolo11n_640_20261203_103715_297422/`. Metrics not meaningful because the 3-epoch warmup consumed the whole run.
- [x] Fine-tune the waste YOLO11n model. Evidence: IWHR_AI_Lable_Floater_V1, single class `floater`, 100 epochs on 2402 train images, `experiments/waste/yolo11n_640_20261207_100628_360421/`, promoted to `models/trained/waste/`. Test mAP50 0.9133, mAP50-95 0.6447, P 0.936, R 0.825, `rect=False`.
- [ ] Train comparable YOLO11s candidates. Damage candidate trained: val mAP50 0.652, `experiments/damage/yolo11s_640_20261203_120436_786581/`. Waste candidate pending.
- [x] Save effective configuration, seeds, checkpoints and logs. Evidence: per-run `args.yaml`, `results.csv`, `weights/best.pt`, and `reports/damage_training/*.json`.
- [x] Analyze training curves for overfitting and underfitting. Evidence: damage run plateaus ~epoch 75; `val/cls_loss` flat from epoch 75 while `train/cls_loss` keeps falling.
- [ ] Tune hyperparameters using validation data only.
- [ ] Keep the two model pipelines, weights and datasets independent.

## Phase 4 — Model evaluation

- [x] Freeze candidate checkpoints and operating thresholds. Evidence: damage `best.pt` promoted; thresholds selected on validation only (macro 0.28–0.30, damage_0 0.27, damage_1 0.41).
- [x] Measure per-class precision and recall. Evidence: `reports/damage_evaluation/damage_test/class_metrics.csv`.
- [x] Measure F1-score, mAP50 and mAP50–95. Evidence: `reports/damage_evaluation/damage_test/evaluation_metrics.json`.
- [x] Generate confusion matrices and precision-recall curves. Evidence: `reports/damage_evaluation/damage_test/*.png`.
- [x] Review false positives and false negatives by failure mode. Evidence: cross-class confusion is 8/3100 boxes; damage_0 AP50 0.484 vs AP50-95 0.246 indicates ambiguous box extent.
- [x] Evaluate on the untouched test split. Evidence: damage test mAP50 0.5432, mAP50-95 0.3253, per-class AP50 0.4544 (damage_0) / 0.6319 (damage_1), 228 images, `rect=False`. Waste test mAP50 0.9133, mAP50-95 0.6447, 300 images, `rect=False`.
- [x] Evaluate the waste model end to end. Evidence: `WasteDetector` + coverage + assessment produce `POSSIBLE_WASTE_DETECTED` with `floating_debris` and a `CLEANING_ASSESSMENT` action.
- [ ] Re-run the per-class precision/recall and confusion-matrix reports with `rect=False` so they match the test-split numbers above.
- [ ] Test generalization on local canal images without tuning on them.
- [ ] Document domain mismatch and model-selection rationale.
- [ ] Do not infer real-world safety from dataset metrics.

## Phase 5 — Edge AI optimization

- [x] Export candidate models to ONNX. Evidence: `models/exported/onnx/damage.onnx`, FP32, opset 17, batch 1, 640. Output `(1, 6, 8400)` with `embedded_nms: False`.
- [ ] Convert compatible candidates to TensorFlow Lite. Blocked: LiteRT export corrupted the training venv and then failed with a duplicate `aten.miopen_batch_norm` registration. Decision taken: ship ONNX instead; use an isolated venv if TFLite is ever revisited.
- [x] Verify preprocessing, output schema and prediction parity. Evidence: tensor parity mean abs error 1.5e-5 (synthetic) and 1.95e-5 (real image); PyTorch vs ONNX val mAP50 0.5929 vs 0.5928 under identical settings.
- [ ] Evaluate FP16 variants.
- [x] Evaluate INT8 variants using training-only calibration data. Evidence: dynamic INT8 via onnxruntime (no calibration set required). Damage: `damage_int8.onnx`, val mAP50 0.5814 vs 0.5928, gate passed. Waste: `waste_int8.onnx`, `rect=False` val mAP50 0.8474 vs FP32 0.8534 (−0.0060), test 0.9086 vs 0.9133 (−0.0047), gate passed on both splits. FP32 ONNX reproduces the PyTorch numbers exactly (val 0.8534, test 0.9133), which is stronger evidence of export fidelity than tensor parity alone.
- [x] Compare model file sizes. Evidence: `.pt` 5.26 MiB, ONNX FP32 10.13 MiB, ONNX INT8 2.87 MiB (28.4%).
- [x] Benchmark inference latency and sustained performance. Evidence: desktop CPU only, see Deployment candidates below. Sustained/thermal performance and on-device latency remain unmeasured.
- [ ] Measure mobile memory consumption.
- [x] Quantify accuracy changes after optimization. Evidence: INT8 delta mAP50 -0.0114 (-1.9%) at 640; 480-vs-640 costs -0.0355 test mAP50.
- [ ] Record the selected deployment artifact and attribution. Decision open — see below.

### Deployment candidates (damage model)

All accuracy figures below are `rect=False`. Latency harness: 20 test images, 3 warmup + 30 measured iterations, ONNX Runtime 1.32.0 on `CPUExecutionProvider`, AMD Ryzen 7 5700G. ONNX rows exclude NMS; the `.pt` row includes it. Do not compare these numbers against the earlier benchmark-harness figures.

| Candidate | Size | Test mAP50 | Test AP50 c0 / c1 | CPU latency (1 thr) | CPU latency (4 thr) |
|---|---:|---:|---|---:|---:|
| 640 ONNX FP32 | 10.13 MiB | 0.5432 | 0.4544 / 0.6319 | 99.01 ms | 48.47 ms |
| 480 ONNX FP32 | 10.13 MiB | 0.5077 | 0.4401 / 0.5754 | 49.81 ms | 21.77 ms |
| 480 ONNX INT8 | 2.80 MiB | not re-measured at 480 | — | 220.86 ms | 81.85 ms |
| 640 ONNX INT8 | 2.87 MiB | gate passed at 640 (val −0.0114) | — | 327.36 ms | 153.31 ms |

Findings that constrain the choice:

- Smaller input buys roughly 2× latency, not 4×, for a 0.0355 test-mAP50 cost. The loss concentrates on `damage_1` (−0.0565); `damage_0` barely moves (−0.0143).
- INT8 is 3× to 4× **slower** than FP32 on this x86 CPU at both thread counts. The ONNX Runtime QDQ path is unaccelerated here. INT8 is only viable through an ARM hardware delegate (XNNPACK/QNN/NNAPI) and must be re-measured on a device.
- ONNX FP32 at 1 thread (49.81 ms, no NMS) costs about the same as PyTorch at 1 thread including NMS (49.06 ms). The export's value is portability, not raw speed.
- **The 30 FPS / 33.3 ms target is not supported by any measurement so far.** Best desktop CPU case is 21.77 ms plus NMS at 4 threads. A mid-range phone will be slower. Revise the target or measure on hardware before claiming it.

Selection is deliberately unresolved: 640 (0.543 mAP) versus 480 (0.507 mAP, ~2× faster) cannot be settled without an on-device measurement, which is gated on Phase 6 hardware.

Artifact map for `models/exported/onnx/` (gitignored, machine-local):

| File | Contents |
|---|---|
| `damage.onnx` | 640 FP32 — canonical path written by the export script |
| `damage_640_int8.onnx` | 640 dynamic INT8 |
| `damage_480.onnx` | 480 FP32 |
| `damage_480_int8.onnx` | 480 dynamic INT8 |
| `waste.onnx` | 640 FP32, single class `floater` |
| `waste_int8.onnx` | 640 dynamic INT8, 2.87 MiB (28.4% of FP32) |

The 640 PyTorch checkpoint remains the promoted model at `models/trained/damage/best.pt`; the 480 candidate lives only in its experiment directory. The waste pair is promoted at `models/trained/waste/best.pt`.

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

Two decisions are now blocking further progress, in priority order:

1. **Waste dataset replaced.** Banjarmasin (97 train images) is superseded by IWHR_AI_Lable_Floater_V1 (2402 train images, single class `floater`). Banjarmasin is retained as an external-domain test set. The 2-class waste design (`floating_waste` + `river_vegetation`) is retired: no public dataset found supplies a reliable aquatic-vegetation class, and IWHR's single `floater` class covers both litter and water plants.
2. **DamSegment class-ID mapping.** The damage model separates its two classes almost perfectly (8 cross-class errors in ~3,100 test boxes), but `damage_0` and `damage_1` still have no verified semantic names. Do not describe them as "crack" and "spalling" until the authoritative source confirms the mapping.

Known ceiling for damage: `damage_0` AP50 is ~0.45 on the test split with `rect=False`, on data that is natively 640×640 with geometrically clean annotations. Model capacity, resolution and label corruption have each been tested and rejected as causes. The remaining cause is ambiguous box extent, so further gains require relabeling or task redefinition, not more training.

## Evaluation protocol

Every reported metric must state its evaluation harness. Ultralytics' `rect` flag alone changes mAP50 by roughly 0.04 on this dataset, and the shift is not the same direction on every split (test: `rect=False` 0.5432 vs `rect=True` 0.5045; the training run's internal validation of 0.6293 came from a different harness and is not comparable). Standardize on `rect=False` for all quoted numbers, and never compare figures produced by different harnesses.
