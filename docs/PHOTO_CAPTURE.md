# Photo Capture Protocol — Philippine Canals

Data collection plan for closing the domain gap. The current models were trained on
close-up 640×640 concrete crops from Kansas (damage) and Beijing (waste). They have never
seen a Philippine canal at scene scale, which is why wide shots produce false positives on
vegetation, tree bark and canal edges.

Read this before shooting. Bad photos are worse than no photos — they cost annotation time
and teach the model the wrong thing.

---

## 1. Where the files go

```
datasets/raw/ph_canals/
  positives/     canal surface WITH visible damage or floating debris
  negatives/     hard negatives — see §4
  incoming/      unsorted; the audit script will tell you which is which
```

Layout inside `positives/` and `negatives/` may be flat. Grouping for the train/val/test
split is derived from the file name (§3), not from folders.

## 2. What counts as a positive

Shoot **canal surface**, not a landscape. Two framings, both useful:

- **Close-up (fill the frame with concrete)** — this is what the model was trained on and
  what the app will use. Roughly 1–2 m from the surface, canal filling 80%+ of the frame.
- **Context shot** — the canal in its surroundings, so the model learns what is *not* damage
  at scene scale. Label only what is genuinely damage.

Per canal, shoot:

| Target | Why |
|---|---|
| 3–5 clean surface close-ups | teach "intact concrete" |
| 3–5 with visible cracks or spalling | positives |
| 2–3 with floating debris or vegetation in the water | waste positives |
| 2–3 wide context shots | scene-level negatives and framing |

Aim for **8–15 photos per canal, 8–12 canals** → 80–180 photos. More canals beats more
photos per canal: the split is grouped by canal, so each canal you add is one more
independent scene.

Include variety deliberately: wet and dry, morning and midday sun, shade, different phones
if available, near and far viewpoints.

## 3. File naming — required

```
<canal_id>_<yyyymmdd>_<nnn>.jpg
```

Example: `halang_20261215_003.jpg`

- `canal_id` — lowercase, no spaces (the same id you will use in the admin dashboard)
- `yyyymmdd` — capture date
- `nnn` — sequence within that canal and day

**This is not cosmetic.** Grouping by `canal_id + date` is how the split avoids leakage:
photos of the same canal on the same day must never straddle train and test. Without the
naming, the split is guesswork.

## 4. Hard negatives — the important part

A hard negative is a photo that *looks* like it might contain damage but does not. These
directly target the failure we observed.

Shoot at least **40**, spread across:

- tree trunks and bark next to a canal
- bamboo fences, wooden planks, plywood
- dense grass or weeds overgrowing the canal edge
- clean concrete with joints, formwork lines, stains, moss
- water surface with reflections, shadows or floating leaves
- drain gratings, pipes, rebar
- shadows across concrete, and harsh noon light

Do **not** crop the confusing object out. The whole point is that the model sees it in
context and learns to leave it alone. Label file: an empty `.txt` (zero objects) — no
annotation needed beyond confirming "nothing here".

## 5. Quality rules

- Hold still; blurry photos teach nothing (the audit flags them)
- Do not zoom digitally — walk closer
- No screenshots, no photos of a screen
- Strip nothing manually; the audit reports EXIF presence (GPS is a privacy issue — the app
  must not upload it)
- Avoid heavy filters, HDR artefacts, or night shots with heavy noise
- Same canal, different day → fine, but the date in the filename must change

## 6. Safety

Inspect from public, safe viewpoints. Do not enter canals, do not lean over unstable walls,
do not stand in traffic. This is in `AGENTS.md` and applies to photo collection too.

## 7. Workflow

```
shoot → put files in incoming/ → run the audit → annotate positives → merge → retrain
```

The audit script reports duplicates, blur, resolution and whether names follow §3. Only
after it passes should you spend time annotating.

Annotation: any Pascal VOC or YOLO export works (Roboflow, LabelImg, CVAT). Export YOLO
format with the same class ids as training: `0 = damage_0 (crack)`, `1 = damage_1
(spalling)`, or `0 = floater` for the waste model. Do not invent new classes.

This protocol feeds the **detector**. For trash-class photographs that feed the classifier,
follow `docs/CLASS_CAPTURE.md` instead, and read `docs/WASTE_TAXONOMY.md` for the class
definitions. Do not mix the two: a scene photo is a detector sample, a close-up of one object
is a classifier sample.

## 8. What "enough" looks like

Stop collecting when:

- 8+ distinct canals represented
- 80+ positives and 40+ hard negatives pass the audit
- the audit reports no duplicate groups spanning different canals

Two photos is an anecdote. That threshold is a dataset.
