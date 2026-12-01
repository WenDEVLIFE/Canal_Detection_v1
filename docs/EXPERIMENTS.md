# Experiments and Evaluation Protocol

**Status:** No completed training runs or measured metrics recorded.

## Research questions
1. How well does each pretrained detector transfer to its selected dataset?
2. Does YOLO11s improve detection quality enough over YOLO11n to justify mobile cost?
3. How much quality and speed change after FP16 or INT8 export?
4. Which failure modes occur on open Philippine roadside canals?

## Proposed baseline settings
These are starting hypotheses, not measured optimal settings. Use the same data split and comparable training settings for architecture comparisons.
| Setting | Initial value |
|---|---|
| Pretrained weights | YOLO11n, then YOLO11s |
| Image size | 640 (experiment with higher resolution for thin cracks if justified) |
| Epochs | Up to 100 |
| Batch | Start at 8; adjust for GPU memory |
| Device | CUDA device 0 after verification |
| Seed | 42 |
| Early stopping patience | 20 epochs |
| Optimizer/LR | Record actual resolved settings; tune using validation only |
| Augmentation | Training only; record effective parameters |

Start with a short smoke run before full training. Save config, dataset manifest/checksum, environment lock, library versions, GPU, seed, commit, resolved hyperparameters and checkpoint location for every run. Deterministic seeds improve reproducibility but do not guarantee bitwise-identical GPU runs.

## Planned run matrix
| Run ID | Task | Architecture | Status |
|---|---|---|---|
| D-N-01 | Damage | YOLO11n | Planned |
| D-S-01 | Damage | YOLO11s | Planned |
| W-N-01 | Waste | YOLO11n | Planned |
| W-S-01 | Waste | YOLO11s | Planned |

Use validation to choose candidates and thresholds. Hold out test data until choices are frozen; do not repeatedly tune on test results. Compare export variants on a fixed validation/calibration protocol, then evaluate final candidates on held-out data. INT8 calibration must use representative training data, never test data.

## Metrics
- Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = harmonic mean of precision and recall.
- IoU = intersection area / union area for predicted and reference boxes. Detection TP matching requires appropriate class and IoU criteria.
- mAP50: mean average precision at IoU 0.50; mAP50–95: average across IoU 0.50 to 0.95 in 0.05 steps.
- Report per-class AP, precision/recall, PR curves, confusion matrix, and false positives/negatives at a documented operating threshold.
- Inspect misses on thin cracks, small trash, shadows, water reflections, normal concrete texture and occlusions.
- Report dataset metrics separately from local-domain qualitative examples; two local photos cannot establish real-world accuracy.

## Run record template
| Field | Value |
|---|---|
| Run ID / date / commit | TBD |
| Dataset version / split hash | TBD |
| Model / pretrained source | TBD |
| Config / seed / environment | TBD |
| Training time / best epoch | TBD |
| Validation mAP50 / mAP50–95 | TBD |
| Per-class AP / precision / recall | TBD |
| Test metrics (after freeze) | TBD |
| Checkpoint / plots | TBD |
| Observations / next hypothesis | TBD |

## Export and device benchmark
Compare PyTorch reference predictions with ONNX/TFLite on identical input images; check class, box and score differences and aggregate metrics. Test FP32 reference, FP16 and representative-data INT8 when supported. Record actual file size, runtime, delegate, device, input size and thermal conditions. Benchmark warm-up and repeated runs; report median and p95 inference latency plus end-to-end latency, effective FPS, peak memory and sustained heating/battery observations. Document unsupported ops and fallback. Do not promise real-time performance before measuring it.

## Decision rule
Select independently for each mode based on per-class recall/precision, held-out accuracy, target-device latency and memory. Define acceptable tradeoffs after baseline measurements and before final test. Prefer smaller models when quality meets the agreed requirements. Document why the final choice was made.
