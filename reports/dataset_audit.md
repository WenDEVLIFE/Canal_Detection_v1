# Dataset audit

Audit date: 2026-12-01

## Summary

| Dataset | Images | Annotation pairs | Corrupt images | Exact duplicate groups | Split source |
|---|---:|---:|---:|---:|---|
| DamSegment detection | 1,500 | 1,500 | 0 | 0 | Deterministic SHA-256 ordering (70/15/15) |
| Banjarmasin waste | 570 | 570 | 0 | 0 | Archive-provided train/val/test split |

All image/label pairs were present. YOLO annotations passed field-count, numeric, class-ID, normalized-coordinate, and positive box-size validation. DamSegment Pascal-VOC JSON and YOLO labels were also cross-checked: **0 mismatched files**.

## Class distributions

### DamSegment detection

The raw files contain class IDs `0` and `1`, with 19,229 and 481 instances respectively. The source page describes the task as cracks and spalling, but the local annotation files do not contain class names; the ID-to-name mapping remains **unverified** and must not be silently assumed.

### Banjarmasin waste

The local `data.yaml` verifies `0: floating_waste` and `1: river_vegetation`.

| Class | Instances | Share |
|---|---:|---:|
| floating_waste | 2,122 | 84.2% |
| river_vegetation | 397 | 15.8% |

## Image integrity and duplicates

- All 2,070 JPEG files opened and verified successfully.
- No exact SHA-256 duplicate groups were found within either raw dataset.
- Perceptual hashes are recorded in the manifests, but near-duplicate grouping was not used as an automatic exclusion rule; visually similar frames still require source-group metadata or manual review.

## Leakage controls and limitations

- Banjarmasin keeps the publisher-provided split. The publisher states that frames from one video source remain in one subset, but the local archive does not expose the 24 source-group IDs, so that claim cannot be independently rechecked from local files.
- DamSegment had no split metadata or source-group field. The generated split uses deterministic SHA-256 ordering and exact-duplicate checking. This prevents exact duplicate files from crossing subsets, but it **does not prove source-scene or near-duplicate separation**.
- Do not report the DamSegment split as fully group-aware until source provenance or a reviewed similarity clustering is available.

## Generated artifacts

- `reports/dataset_audit.json`
- `reports/damage_manifest.csv`
- `reports/waste_manifest.csv`
- `datasets/processed/damage/{images,labels}/{train,val,test}/`
- `datasets/processed/waste/{images,labels}/{train,val,test}/`
