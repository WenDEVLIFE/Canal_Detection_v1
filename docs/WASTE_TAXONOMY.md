# Waste Taxonomy — CanalGuard Stage 2

Class definitions for the trash **classifier** that runs on detector crops. Read this with
`docs/CLASS_CAPTURE.md` (how to shoot) and `docs/DATASET.md` (where the data lives).

## Why a classifier and not more detector classes

The detector answers *"is there trash here"*. The classifier answers *"what kind"* on the
crop the detector returns. Splitting them is not a preference, it is a consequence of scale:

| | sachet in a 640 px canal frame | sachet in a 224 px classifier crop |
|---|---|---|
| object width | ~10–20 px | ~120–180 px |

A multi-class detector would have to distinguish *type* at 10–20 px. That is not a tuning
problem, it is missing information. Upscaling the crop is what makes the pixels exist.

The TIP Merged Trash audit is the evidence: its boxes have median sides of 18–32 px for
`face_mask`, `metal` and `plastic_bottle`, which is why those classes could not be used.
See `datasets/processed/philippine_trash/conversion_report.md`.

## Classes

Six proposed. **Only 0–3 are settled** — 4 and 5 are open decisions, marked below.

| id | class | what it is | size in frame |
|---:|---|---|---|
| 0 | `plastic_bottle` | PET water/soda bottles, whole or crushed, with or without cap | large |
| 1 | `sachet_wrapper` | single-use sachets, coffee/candy/shampoo foil packs, cup wrappers | **small** |
| 2 | `plastic_bag` | carrier bags, "plastic labo", grocery bags, torn fragments | medium |
| 3 | `styrofoam` | foam food containers, cups, packaging, broken foam pieces | medium |
| 4 | `can_metal` | aluminium/steel cans — **decided: the LGU treats cans differently** | medium |
| 5 | `aquatic_vegetation` | water hyacinth, algae mats, floating plants — **decided: reported separately** | large |

`other_trash` exists only as a classifier fallback for cropped objects that fit none of the
above. It is never a detector class and never a reported category.

### Both open questions are answered

Settled 2026-12-14: the LGU does something different with cans (they go to a separate
stream), and workers do report plants separately from trash (clearing is not collecting).
So the taxonomy is **six reported classes plus `other_trash`**.

### Why `aquatic_vegetation` is on the list at all

The IWHR and Banjarmasin detectors lump floating plants together with trash under a single
`floater` label. For a barangay report that conflates two different actions: vegetation is
cleared, trash is collected. Without this class the composition table counts plants as
garbage.

### `other_trash` is not a dumping ground

A measured finding from the classifier pilot: the `other` class only rejects classes that
are *similar to what it was trained on*. Adding unrelated clutter (canal scenes, a pipe, a
leaf) did not teach rejection of plastic bags — it made the model more confident about them.

So every non-target category you can name belongs in `other_trash` explicitly: shoelaces,
diapers, food waste, tetra-pak cartons if they are not a reported class, and so on. What is
not represented will be force-fitted into a reported class with high confidence.

## Inclusion rules — the ones that actually come up

### `sachet_wrapper` (id 1)
- **Include:** any foil/plastic single-serving pack — 3-in-1 coffee, shampoo sachet, candy
  wrapper, cup-noodle lid, seasoning pack. Crushed, torn, floating or half-submerged.
- **Exclude:** a sachet *inside* a transparent bag — the bag is the object at that scale,
  label `plastic_bag`. A sachet smaller than about 15 px in the crop — unlabelable, skip it.
- **Edge case:** a long strip of joined sachets still unused is one `sachet_wrapper`, not
  twelve. Label what the model can see as one object.

### `styrofoam` (id 3)
- **Include:** foam food containers (the hinged "styro" box), foam cups, foam packing
  peanuts in a clump, broken foam fragments with visible cell texture.
- **Exclude:** white plastic that is not foam — a white HDPE bottle is `plastic_bottle`.
  Test: foam has visible texture and breaks into beads; plastic does not.
- **Edge case:** a foam box used as a planter with soil and a plant is still `styrofoam` —
  the object is the container.

### `plastic_bottle` (id 0)
- **Include:** whole or crushed PET bottles, clear or coloured, with or without label.
- **Exclude:** sachets, cups, tubs, buckets — a bucket is not a bottle.
- **Edge case:** a bottle cap alone is too small to be its own class; if it is attached, it is
  part of the bottle.

### `plastic_bag` (id 2)
- **Include:** any film bag — grocery, sari-sari "plastic labo", trash bag, torn fragments.
- **Exclude:** sachets (id 1) and woven/rice sacks, which are a different material.
- **Edge case:** a bag full of other trash is still one `plastic_bag` at detection scale. Do
  not label its contents unless they are separately visible.

### `can_metal` (id 4)
- **Include:** beverage cans, tin cans, whole, crushed or rusty. Aluminium and steel together.
- **Exclude:** can *lids* torn off and floating alone at this scale, and aerosol cans, which
  are a hazard category of their own and should not be lumped in silently.
- **Edge case:** a can half-filled with mud is still `can_metal` — the object is the container.

### `aquatic_vegetation` (id 5)
- **Include:** water hyacinth, algae mats, duckweed, floating plant clumps, cut grass in water.
- **Exclude:** a single floating leaf. Vegetation here means biomass that has to be cleared as
  a mat or clump, not leaf litter.
- **Edge case:** vegetation tangled around a bottle — label the vegetation in the bucket and
  the bottle separately if both are visible, because the two actions differ.

## The bias you must not hide

Detected counts are **not** composition. Recall differs by object size and class: a bottle is
easier than a sachet, so a canal that is mostly sachets will be reported as bottle-heavy.

So the app reports:

> *"Detected items: 12 bottles, 3 sachets, 1 foam container"*

and **never** *"waste composition is 75% plastic"*. If the LGU needs true composition, that
requires counting by weight or by area, not by detections. This belongs in the report labels,
not only in a design document.

## What the classifier must report per class

Per-class precision and recall on a held-out, canal-grouped split, plus the confusion
matrix. Not a single accuracy number: a 6-class classifier at 85% overall can be at 40% on
sachets and still look acceptable, which is exactly the failure this project cannot afford.
