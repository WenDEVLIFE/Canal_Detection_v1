# System Architecture

## Decision: independent models and scanning modes
The user chooses damage or waste scanning. Only that model runs and remains loaded during the session. Training datasets, weights and evaluations remain separate. Inspection records can be combined without combining inference.

```mermaid
flowchart TD
 A[Jetpack Compose camera or photo] --> B{Selected scan mode}
 B -->|Damage| C[damage.tflite]
 B -->|Waste| D[waste.tflite]
 C --> E[Decode and filter detections]
 D --> E
 E --> F[Overlay and assessment rules]
 F --> G[Local inspection record]
 G --> H[History and PDF report]
```

## Training pipeline (per task)
Raw archive → audit → validated dataset → grouped split → pretrained YOLO11n/s fine-tuning → validation selection → held-out test → export → parity check → device benchmark → release candidate.

## Module responsibilities
| Path | Responsibility |
|---|---|
| `src/preprocessing/` | Inspect, validate and convert source annotations; create split manifests |
| `src/training/` | Independent configurable training entry points |
| `src/evaluation/` | Held-out metrics, failure analysis, benchmarks |
| `src/inference/` | Preprocessing, detection decoding and camera/image inference |
| `src/optimization/` | ONNX/TFLite export and quantization experiments |
| `src/assessment/` | Deterministic preliminary recommendation rules |
| `mobile/` | Android app: Compose UI, LiteRT model lifecycle, local records and reporting |

## Inference contract
Each model has a manifest with model ID/version, verified class map, input shape, tensor layout/dtype, color order, normalization, letterboxing, output tensor schema, quantization scales and zero points, confidence threshold and NMS settings. Determine these from the actual export, not assumed YOLO layouts. Match training preprocessing, map boxes back to the original image and camera preview, and avoid double NMS if included in export.

Suggested detection record: `class_id`, `class_name`, `confidence`, normalized `bbox_xyxy`, `model_version`. Suggested inspection record: `id`, `mode`, `captured_at`, optional latitude/longitude and accuracy, evidence path, detections, assessment, model version. Store location only with permission; allow inspection without GPS.

## Model lifecycle
`idle → loading → ready → scanning → stopping → idle` with an error state. Stop accepting frames, wait for in-flight inference, release interpreter and camera resources, then load the next model. Keep at most one inference in flight; skip stale frames. Handle permission denial, backgrounding, rotation and failed model loading. Use photo mode as a lower-compute fallback.

## Assessment policy
| Visible result | Preliminary recommendation |
|---|---|
| Garbage | Cleaning assessment |
| Aquatic vegetation | Clearing assessment |
| Crack or spalling | Professional structural inspection |
| No detections | No target defect detected; routine monitoring, not a safety finding |
| Poor visibility, submerged surface or failed scan | Not assessable / retry from a safe viewpoint |

Confidence represents model detection confidence, not severity or structural risk. A detector cannot determine hydraulic capacity or certify safety. No automatic repair specifications.

## Mobile release artifacts
`damage.tflite`, `waste.tflite`, per-model manifest/class map, license and attribution, evaluation summary and export checksum. Expected raw weight sizes for two YOLO11n models are about 10 MB at FP16 or 5 MB at INT8; two YOLO11s models about 38 MB or 19 MB respectively. Actual export size, RAM and latency must be measured. Select runtime delegate only after testing target devices; retain supported fallback.

## Privacy and safety
Offline by default. Do not upload photos or GPS without explicit authorization. Provide deletion of local records. Inspect from safe public viewpoints; never enter canals or approach unstable walls for a scan.
