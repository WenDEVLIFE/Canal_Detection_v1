# Result Contract — what the app may claim

The single source for the result screen's wording and states. Every UI string that describes
a scan comes from here; if a screen needs a state not in this table, the table is wrong, not
the screen.

Two rules decide almost everything below, and both come from measurement or from the safety
rules in `docs/mobile/PROJECT.md`:

1. **No detection is not a clean canal.** Absence of a detection is not evidence of absence.
   Hidden damage, murky water and a badly framed shot all look identical to "nothing there".
2. **Never show a severity when nothing was detected.** The assessment engine bands coverage,
   so zero coverage lands in the lowest band and a clean canal renders as "Minor". That is a
   labelling defect, not a finding.

## States

Five result states. `INCONCLUSIVE` is a first-class outcome, not an error.

| id | when | headline | detail | action offered |
|---|---|---|---|---|
| `DETECTED` | detection above threshold, class above confidence threshold | "Possible damage detected" / "Possible debris detected" | class name, count, confidence | Save record, add note |
| `DETECTED_UNSURE_TYPE` | detection above threshold, class below confidence threshold | "Debris detected — type not identified" | count only, no class name | Save record, add note |
| `DETECTED_OTHER` | detection above threshold, class is `other_trash` | "Debris detected — not a reported type" | count only | Save record, add note |
| `NOTHING_DETECTED` | no detection in a frame that passed the framing check | "No debris detected in this frame" | framing hint only | Rescan, save as "nothing found" |
| `INCONCLUSIVE` | framing failed, or confidence below threshold, or capture error | "Could not assess this frame" | the reason, in one clause | Reframe and rescan |

### What each state must NOT say

- `NOTHING_DETECTED` must never become "clean", "safe", "no problem", "OK", or a green
  checkmark. The record stores *"no detection"*, and the PDF prints it that way.
- `DETECTED*` must never become "damage", "crack", "severe", "critical", or a repair
  instruction. The app is not a safety certification and does not prescribe repairs.
- No state may show a percentage of canal condition, a severity score out of ten, or any
  number that reads as a measurement of the canal rather than of the detection.
- `INCONCLUSIVE` must never be hidden to keep a record looking complete. A saved record with
  `INCONCLUSIVE` is more useful than a guess.

## Severity

Severity is shown **only** for `DETECTED` and only when the engine returns a named band. It is
never shown for `NOTHING_DETECTED`, `INCONCLUSIVE`, or `DETECTED_OTHER`.

When shown, it is always qualified in the same screen:

> *Based on how much of the photo the detection covers, not on how deep or dangerous the
> defect is.*

The engine's `inconclusive` band means the coverage sits within the band margin — the wording
must never be "uncertain about the damage".

## Confidence thresholds

The classifier is closed-set: it must choose one of its classes for every crop, so a novel
object receives a confident wrong answer. Two gates, in this order:

1. **detection threshold** — the detector's confidence, already selected per model;
2. **class confidence threshold** — default **0.90**. Below it the state is
   `DETECTED_UNSURE_TYPE`, not a named class.

Measured basis, on a 3-class pilot with an `other_trash` class: at 0.90 the app kept 89% of
correct detections and routed 85% of an adjacent unseen class to `other`. The threshold does
**not** catch unknown-unknowns — a genuinely novel object can still be named confidently.
That is why no state speaks with certainty.

Thresholds are configuration, recorded with each model version, never hard-coded in a screen.

## Copy

English and Tagalog, shown per the device locale. These are the only user-facing strings for
results; new strings go through this table first.

| state | en | fil |
|---|---|---|
| `DETECTED` (damage) | Possible damage detected · {count} · confidence {pct}. Check the marked area before saving. | May posibleng pinsala · {count} · tiwala {pct}. Tingnan ang minarkahang bahagi bago i-save. |
| `DETECTED` (waste) | Possible debris detected · {count} · confidence {pct}. | May posibleng basura · {count} · tiwala {pct}. |
| `DETECTED_UNSURE_TYPE` | Debris detected, type not identified. | May nakitaan ng basura, hindi matukoy ang uri. |
| `DETECTED_OTHER` | Debris detected — not a type this report tracks. | May basura — hindi ito uri na sinusubaybayan ng ulat. |
| `NOTHING_DETECTED` | No debris detected in this frame. | Walang nakitang basura sa kuha. |
| `INCONCLUSIVE` (framing) | Could not assess. Move closer so the canal fills the frame. | Hindi ma-assess. Lumapit para mapuno ng kanal ang kuha. |
| `INCONCLUSIVE` (blur) | Could not assess. The photo is blurry. | Hindi ma-assess. Malabo ang larawan. |
| `INCONCLUSIVE` (light) | Could not assess. Too dark or too bright. | Hindi ma-assess. Masyadong madilim o maliwanag. |

`{count}` and `{pct}` are the only interpolations. No free text, no model names, no technical
identifiers in the result screen — a worker should never read "floater" or "mAP".

## Framing gate

Before inference, the app checks framing and can return `INCONCLUSIVE` without running a model:

- the selected region must be at least 30% of the frame — the models were trained on surfaces
  filling most of the image, and a canal occupying 10% of a wide shot produced 16 false
  positives out of 18 in field testing;
- a blur check, because a soft photo teaches nothing and detects nothing.

Failing the gate is a normal outcome and is logged as `INCONCLUSIVE (framing)`, not as a scan.

## What the record stores

Per scan: mode, model version, detection count, per-class counts, the state id, the reason for
`INCONCLUSIVE`, and the photo. The state id is stored, not the copy — copy changes with
translation, the state does not.

## Relationship to the assessment engine

`src/assessment/condition_assessment.py` decides `status`, `severity`, `action` and
`recommendation`; the Kotlin port in `assessment/` must match it. **This contract sits above
that engine**: it decides which of the engine's outputs may reach a screen and in what words.
An engine output that this table does not admit is not shown, and a state that needs an engine
value the engine cannot produce is a bug in this table.
