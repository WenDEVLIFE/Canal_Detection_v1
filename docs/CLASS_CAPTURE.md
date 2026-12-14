# Class Capture Protocol — Trash Classifier Crops

How to photograph trash so the stage-2 classifier can actually learn it. This is the
companion to `docs/PHOTO_CAPTURE.md` (scene photography for the detector). Different target,
different rules:

| | `PHOTO_CAPTURE.md` | this document |
|---|---|---|
| feeds | the floater detector | the trash classifier |
| framing | canal surface, scene or close-up | one object, filling the frame |
| output | a 640 px frame with boxes | a 224 px crop per object |
| mistake that hurts most | a wide shot with no trash | an object too small to identify |

Read `docs/WASTE_TAXONOMY.md` first — the class definitions decide what you are shooting.

## 1. Where the files go

```
datasets/raw/trash_classes/
  <class>/          bottle/ sachet/ bag/ styrofoam/ can/ vegetation/    keyword-named
  incoming/         unsorted; sorted later
```

`<class>` matches the taxonomy ids: `bottle`, `sachet`, `bag`, `styrofoam`, `can`,
`vegetation`. All six are settled classes as of 2026-12-14 — the LGU treats cans as a
separate stream and workers report plants separately from trash, so both are labelled.

Naming: `<class>_<place>_<yyyymmdd>_<nnn>.jpg`, e.g. `sachet_bankahan_20261220_004.jpg`.
The place tag is how the train/test split stays honest: sachets photographed at one sari-sari
store on one day are a scene, and scenes must not straddle the split.

## 2. How to shoot one object

The single rule that decides whether a photo is usable: **the object must fill roughly a
quarter to a half of the frame.**

- Phone at **20–40 cm** for a sachet, **40–80 cm** for a bottle, bag or foam box. Walk closer;
  never zoom.
- The object's longest side at **150 px or more** in the final crop. Below ~48 px a classifier
  is guessing; below 150 px it is learning texture, not shape.
- Hold the phone roughly parallel to the object, not at a steep angle. Oblique shots are fine
  only if you are deliberately recording how the object looks from an angle.
- Keep the **real background** — wet pavement, murky water, canal wall, mud. Do not lay the
  object on a clean table. A classifier trained on clean backgrounds fails in the field, which
  is exactly what happened with the public datasets.

### What to avoid
- The object smaller than a quarter of the frame — this is the most common mistake and the
  crop will be the same 22 px problem the TIP dataset already gave us.
- Glare where the object is unreadable, deep shadow, motion blur.
- Photographing the same single object twenty times in a row. Twenty near-identical crops add
  one sample's worth of information and twenty samples' worth of overfitting.

## 3. What varies per class

Vary what the model will actually meet, and nothing else:

| class | must include | pointless variation |
|---|---|---|
| `sachet` | flat and crushed, dry and wet, floating and on the bank, colours, print-side up and down | different brands with identical shape |
| `bottle` | crushed, upright, floating, half-submerged, label on and off, clear and coloured | the same bottle from 6 angles |
| `bag` | open, knotted, floating inflated, sunk, torn fragments, black and white film | studio lighting |
| `styrofoam` | hinged box open and closed, cup, broken fragments, wet, dirty | foam peanuts alone |

## 4. How much

| stage | per class | what it is for |
|---|---|---|
| pilot | **60** | proves the pipeline end to end; do this before any bulk shooting |
| usable | **300** | an honest first classifier |
| solid | **500** | where per-class recall becomes trustworthy |

Start with sachets and styrofoam — those two cannot come from anywhere public, and they are
the two classes the LGU acts on differently. Bottles and bags can ride along as you see them
in the field, but their current public crops (22–45 px) are not enough, so re-shoot them too.

**Hard negatives matter as much here.** 100+ crops of things that get misclassified:
- crumpled paper on wet ground
- wet leaves and vegetation mats
- bottle caps, straws, small plastic fragments
- white plastic that is not foam
- reflections and foam on the water surface

An empty label file is not enough for the classifier — a negative crop is a crop labelled
`other_trash`, and it keeps the classifier from forcing every crop into a class.

**A measured warning about `other_trash`.** The classifier pilot showed the reject class only
rejects things *similar to what it was trained on*: adding unrelated clutter (canal scenes, a
pipe, a leaf) did not teach it to reject plastic bags and in fact made it more confident about
them. So shoot `other_trash` crops deliberately, covering the categories your workers will
actually meet — diapers, food waste, shoelaces, straws, cut grass, wrappers — rather than
assuming "miscellaneous" generalises.

## 5. From a photo to a labelled crop

Shooting is half the work. The other half is turning photos into crops without hand-cropping
300 images:

```
shoot → incoming/ → run the detector to propose crops → review crops on a contact sheet
      → label by number (keep / reassign / discard) → train → evaluate per class
```

The detector proposes, you decide. That ordering matters: the classifier must learn from
crops **the detector actually produces**, including its sloppy ones, or it will be trained on
neat hand-cut crops and evaluated on messy detector output.

(A crop-extraction tool is not written yet. Until it is, hand-crop with any photo editor —
the pilot's 60 per class is small enough to do by hand, and it will show you what the tool
must automate.)

## 6. Passing the gate

Before a class is usable:

- every crop has a class, `other_trash`, or is discarded — no unlabelled files
- no crop where the object is under ~48 px on the longest side
- the split never puts the same `place_yyyymmdd` in both train and test
- per-class counts within roughly 3× of each other, or the imbalance is written down

## 7. Safety

Same rules as `docs/PHOTO_CAPTURE.md` §6. Sachets and foam collect at canal edges, sari-sari
store drains and street gutters — all reachable from a public, safe position. Do not enter
water, do not reach into a drain, do not photograph people's faces. If a shot needs you to
stand where you would not stand with a child, do not take it.
