# CanalGuard AI

Offline computer vision for preliminary inspection of open concrete roadside drainage canals. Two independent object detectors identify visible concrete cracks/spalling and floating debris. The app provides preliminary maintenance recommendations, not structural safety certification.

## Project status

Both detection models are trained, evaluated on held-out test splits, and exported for Android.
The Python inference and assessment pipeline works end to end. The worker mobile app, the
admin dashboard and on-site validation remain pending.

| Component | Status |
|---|---|
| Damage model (crack / spalling) | Test mAP50 **0.5432** · mAP50-95 **0.3253** |
| Waste model (floating debris) | Test mAP50 **0.9133** · mAP50-95 **0.6447** |
| On-device export | ONNX + TFLite (FP32 / FP16 / dynamic INT8) |
| Assessment pipeline | Working: detections → coverage → severity → recommendation |
| Desktop test harness | Working (Tkinter, `src/gui/test_harness.py`) |
| Mobile app (Jetpack Compose) | Not started |
| Admin dashboard | Not started |

All accuracy figures are from held-out **test** splits with `rect=False`, `conf=0.001`,
`iou=0.7`. Do not compare them against numbers produced with a different harness.

Weights are not committed. They are published on the
[Hugging Face Hub](https://huggingface.co/) with SHA-256 checksums — see
[Model artifacts](docs/MODELS.md).

## What it does

A worker points a phone at a canal, takes a photo and scans. Detection runs **entirely on
device**; no image leaves the phone. The app reports what it saw and what to do next:

| Detected | Preliminary recommendation |
|---|---|
| Crack or spalling | Structural / repair inspection by a professional |
| Floating debris | Cleaning assessment |
| Nothing detected | Routine monitoring — **not** a safety finding |

The output never certifies safety, never estimates hidden or submerged damage and never
prescribes repairs.

## Repository layout

```
datasets/raw/{damsegment,iwhr}/          original archives, untouched
datasets/processed/{damage,waste_iwhr}/  validated YOLO splits (gitignored)
src/preprocessing/                       audit and annotation conversion
src/training/                            independent training entry points
src/evaluation/                          held-out metrics and benchmarks
src/inference/                           decoding and camera inference
src/assessment/                          coverage, severity and recommendations
src/optimization/                        ONNX export and quantization
src/gui/                                 desktop test harness
test/                                    automated tests
docs/                                    specification, architecture, contracts
models/                                  weights and exports (gitignored)
reports/                                 audit, export and benchmark evidence
```

## Setup (WSL2 Ubuntu)

PyTorch must be a CUDA build installed from the official selector first; `requirements.txt`
deliberately does not pin `torch`, because a bare `pip install torch` installs the CPU
wheel and silently replaces the CUDA build.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# install CUDA-compatible PyTorch + torchvision for your driver, then:
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

TensorFlow-era exports (TFLite) need a **separate** environment. Ultralytics' current
`format="litert"` exporter rewrites the environment and has already broken this project's
training venv once; convert ONNX to TFLite with `onnx2tf` in its own venv instead.

## Datasets

| Mode | Dataset | Images | Licence |
|---|---|---:|---|
| Damage | [DamSegment](https://data.mendeley.com/datasets/z5z6gtt5t4/1) | 1,500 | CC BY 4.0 |
| Waste | [IWHR_AI_Lable_Floater_V1](https://doi.org/10.6084/m9.figshare.27376851.v1) | 3,000 | **none stated** on figshare |

The earlier Banjarmasin waste dataset is retired as training data: its publisher split gave
only 97 training images. It is kept only as an external-domain test set.

Class mapping for DamSegment (`0 = crack`, `1 = spalling`) is corroborated from the
dataset's published figures, not stated in prose by its authors. See the comment on
`DAMAGE_LABELS` in `src/assessment/condition_assessment.py`.

Splits are group-aware: near-duplicate frames are grouped (dHash) and a group never crosses
train/val/test. Perceptual grouping is a proxy, not recovered source provenance.

## Running

```bash
# desktop test harness (opens a window under WSLg)
python -m src.gui.test_harness

# headless single scan
python -m src.gui.test_harness --headless --mode waste \
    --image datasets/processed/waste_iwhr/images/test/p1_0014.jpg

# train a model
python src/training/train_waste.py --data datasets/processed/waste_iwhr/data.yaml \
    --epochs 100 --batch 16 --imgsz 640 --device 0

# evaluate on the held-out test split
python src/evaluation/evaluate_damage.py --split test
```

## Documentation

- [Project specification](docs/PROJECT.md)
- [Dataset engineering](docs/DATASET.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Model artifacts and metrics](docs/MODELS.md)
- [Inspection record contract](docs/INSPECTION_RECORD.md)
- [Experiments](docs/EXPERIMENTS.md)
- [Task checklist](task.md)
- [AI mentoring rules](AGENTS.md)

## Next step

Build the worker app in Jetpack Compose against the TFLite artifacts: CameraX capture,
letterbox preprocessing, decode + NMS in Kotlin, local record storage, and sync of
record metadata only (photos stay on the phone). The record schema is fixed in
[docs/INSPECTION_RECORD.md](docs/INSPECTION_RECORD.md).

Before shipping, validate on photos of real local canals. Every number above comes from
datasets captured in the United States and China; the model has never seen a Philippine
canal.

## Licensing and limitations

- **Ultralytics YOLO — AGPL-3.0.** Fine-tuned weights are part of the derivative work:
  distributing an app built on them requires the whole project to be AGPL-3.0 with source
  published, or a paid Enterprise License. Resolve this before any commercial release.
- Dataset licences are separate and must be checked before redistribution. The IWHR waste
  dataset states **no licence**; do not describe it as openly licensed.
- This is an educational prototype. It cannot certify canal safety, detect hidden or
  submerged defects, or prescribe structural repairs. No detections means no target defect
  was visible in that photo — not that the canal is safe.
