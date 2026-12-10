# CanalGuard AI — Project Specification

**Status:** Dataset engineering | **Version:** 0.1 (planned MVP)

## Overview
CanalGuard AI: A Computer Vision-Based Drainage Canal Damage Detection and Maintenance Assessment System is an offline mobile inspection application for open concrete roadside drainage canals in the Philippines. It is also a hands-on AI engineering learning project focused on transfer learning, evaluation, optimization and deployment.

## Objectives
- Detect visible concrete cracks and spalling using a dedicated structural damage detector.
- Detect floating garbage and aquatic vegetation using a separate waste detector.
- Run only the selected detector on-device in the Android app (Jetpack Compose, Kotlin).
- Provide preliminary cleaning, clearing or professional inspection recommendations.
- Save inspection evidence and history locally; support GPS tagging and PDF reports.
- Compare model quality, size, latency and memory before selecting deployment artifacts.

## Scope
| In scope | Out of scope |
|---|---|
| Open roadside canals with exposed water and concrete walls | Underground pipes, closed sewers, manholes and road potholes |
| Visible defects and waste | Submerged or concealed defects, water quality testing |
| Independent damage and waste scanning | Simultaneous dual-model inference in V1 |
| Existing public datasets | Large manual training-data collection in V1 |
| Offline inference and local reports | Cloud inference, structural certification, automated repair design |

## Functional requirements
| ID | Requirement |
|---|---|
| FR-01 | Select structural damage or waste scanning mode. |
| FR-02 | Capture a photo or process camera frames using the selected model. |
| FR-03 | Display detected classes, confidence and bounding boxes. |
| FR-04 | Generate preliminary maintenance recommendations from visible detections. |
| FR-05 | Save evidence, scan time, model version and optional location locally. |
| FR-06 | View inspection history and export an inspection report. |
| FR-07 | Release the previous model and camera resources when switching modes. |
| FR-08 | Show unavailable or inconclusive results when inference fails or the surface is not assessable. |

## Non-functional requirements
Offline inference; reproducible training; transparent uncertainty; responsive UI; bounded camera-frame processing; privacy-conscious location storage; maintainable code. Performance thresholds will be set after baseline benchmarking on representative phones, not assumed in advance.

## Stack
Python 3.11, PyTorch, Ultralytics YOLO11n/s, OpenCV, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, Jupyter; ONNX and TensorFlow Lite/LiteRT for export experiments; Jetpack Compose (Kotlin), LiteRT, CameraX, Room and Firebase for the Android app; Next.js with Tailwind CSS for the admin dashboard. Training hardware: RTX 3060 12 GB, Ryzen 7 5700G, 64 GB RAM, WSL2 Ubuntu.

## Success criteria
Both datasets audited; independent reproducible baselines and held-out evaluations recorded; exported models checked for numerical/detection parity; only one detector active in mobile mode; offline scanning and evidence saving demonstrated; limitations documented. No numerical accuracy claim until evaluated. No safety certification.

## Current status
Environment setup and archive inspection are marked complete by the developer. EDA and annotation validation are next. Actual archive contents, licenses and class mappings remain unverified in this documentation. No training results yet.
