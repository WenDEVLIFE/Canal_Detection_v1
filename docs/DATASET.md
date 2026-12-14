# Dataset Engineering Guide

## Selected sources
| Dataset | Source | Intended task | Local raw path |
|---|---|---|---|
| DamSegment | https://data.mendeley.com/datasets/z5z6gtt5t4/1 | Cracks and concrete spalling | `datasets/raw/damsegment/` |
| Banjarmasin Floating Waste | https://data.mendeley.com/datasets/j26w4m645z/2 | Floating garbage and aquatic vegetation | `datasets/raw/banjarmasin/` |
| TIP Merged Trash | https://universe.roboflow.com/technological-institute-of-the-philippines/merged-trash/dataset/1 | Land litter composition, not canal detection | `datasets/raw/philippine_trash/` |

*Merged Trash* is **not** a canal dataset. Its 712 images are dry pavement and road scenes after a cleanup event. Median box sides span 18-74 px per class: `face_mask` (18 px) and `metal` (30 px) sit mostly below the ~48 px line under which a crop stops being usable, while `paper_bag` (74 px) and `tetra_pak` (72 px) hold up. So it cannot train or fine-tune the floater detector, and most of its classes cannot supply stage-2 classifier crops. See `datasets/processed/philippine_trash/conversion_report.md` after running `python -m src.preprocessing.prepare_philippine_trash --force` (add `--path-style windows` if Ultralytics runs outside WSL).

All three archives have been downloaded and initially inspected according to the developer's progress checklist. This documentation does not independently verify their contents. Record publisher, version, DOI, license, attribution, archive checksum, annotation format, original counts and source grouping before preparing a dataset. Public availability does not imply unrestricted redistribution or commercial use.

## Label policy
Provisional target concepts are crack/spalling and garbage/vegetation. Do not assume these are exact source class names or IDs. Inspect original metadata and annotations, then create an explicit source-to-training mapping. Never invent labels for broken walls, sediment or obstruction severity. Normal water is not a defect. A clean negative image may have an empty label file; missing annotations are not automatically valid negatives.

## EDA workflow
Use `notebooks/01_damage_dataset_analysis.ipynb` and `notebooks/02_waste_dataset_analysis.ipynb` independently.
1. Inventory folders, file extensions and annotation formats; count original images and label files.
2. Open representative images and overlay their ground-truth annotations.
3. Check dimensions, aspect ratio, corrupt files, missing pairs and empty labels.
4. Count images per class and objects per class; inspect imbalance, object sizes and scenes.
5. Validate class IDs and geometry; for YOLO boxes, check finite normalized coordinates, positive width/height and bounds.
6. Identify exact duplicates by hash and near duplicates by image similarity; inspect video frames, augmented variants and source groups.
7. Check domain mismatch: dry dam surfaces vs wet canal walls; broad waterways vs narrow concrete canals; shadows, reflections, small cracks and partial occlusion.
8. Record exclusions and reasons without modifying originals.

## Splitting and preprocessing
Respect an official split if it is usable and leakage-free; otherwise create a reproducible group-aware split (proposed 70/15/15, adjustable to group availability). Group by original image, video, location or source scene where possible. If provenance is missing, use similarity-based grouping and document residual risk. Split before augmentation; training-only augmentation. Keep test data untouched during tuning. Convert annotations only after inspecting their original schema. Preserve aspect ratio in training preprocessing. Do not silently drop ambiguous labels.

## Target layout (each task independently)
```
datasets/processed/damage/  # or waste/
  images/{train,val,test}/
  labels/{train,val,test}/
  data.yaml
```
YOLO configuration template (replace placeholders after verification):
```yaml
path: /absolute/path/to/datasets/processed/damage
train: images/train
val: images/val
test: images/test
names:
  0: VERIFIED_CLASS_0
  1: VERIFIED_CLASS_1
```
Use the real number of classes, their verified order and paths. This template is not training-ready.

## Audit record template
| Field | Damage | Waste |
|---|---|---|
| Archive checksum/version | TBD | TBD |
| License/attribution | TBD | TBD |
| Original images / labels | TBD | TBD |
| Verified class IDs and names | TBD | TBD |
| Corrupt / missing / duplicate files | TBD | TBD |
| Train / val / test counts | TBD | TBD |
| Grouping method and seed | TBD | TBD |
| Domain limitations | TBD | TBD |

Save manifests with source path, group ID, split, hash and exclusion reason. Keep raw files read-only. Store EDA summaries under `reports/`. The two local canal photos are qualitative examples only; they are not a statistically meaningful benchmark. Do not tune on them and later claim independent testing.

## Gate before training
Both tasks have documented licenses, valid image-label pairs, verified class maps, reviewed overlays, disjoint splits and saved audit reports. Any unresolved issues must be reported.
