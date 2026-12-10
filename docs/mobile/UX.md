# Mobile — UX

Task flows, budgets, microcopy and safety wording. UI mechanics are in `UI.md`; the
contract that flows produce is `docs/INSPECTION_RECORD.md` §2.

Persona: a barangay worker, outdoors, one hand, possibly gloves, mid-range Android,
patchy data, holding a phone over a canal from a safe public viewpoint.

## 1. Core flow — Home to saved record

Budget: **3 taps**, **≤ 8 s** from tapping *Scan canal* to a saved record.

```
Home (mode preselected)
  tap 1 ──► [Scan canal]
                │
Camera  ────────┤ mode banner already correct, framing hint visible, shutter enabled
  tap 2 ──► shutter ──► capture ──► letterbox ──► inference (≤ 2 s) ──► NMS ──► rules
                │
Result  ────────┤ verdict + severity chip + 3 tiles + recommendation
  tap 3 ──► [Save] ──► Room write ──► sync_state=pending ──► toast-less return to Home
                │
                └─ optional: [Add note] opens sheet (+3 taps, not counted)
```

Rules that keep it at three taps:

- The mode chosen on Home is carried into Camera. No mode picker inside Camera.
- The note is optional and never blocks Save. Save is enabled the moment the verdict
  renders.
- No confirmation dialogue after Save. The record row appears on Home with `pending`.
- Location is opt-in and asked **once**, at first scan, never per scan. Declining is a
  single tap and does not return.

## 2. First run and sign-in

1. Launch → language defaults to system locale if it is `fil`, otherwise English.
2. Sign-in screen. Email, password, *Forgot password* opens the reset email flow.
3. Successful sign-in → claims read → `role != worker` refuses with "This account is not a
   worker account."
4. Assigned canals download once, cached. Home renders from cache offline.
5. No onboarding carousel, no permission requests at launch. Camera permission is asked
   the first time the Camera screen opens; location only when a scan is saved.

## 3. Switching mode

Home → segmented control → tap the other mode. Old interpreter is released before the new
one loads. The button reads "Loading scanner…" for ≤ 1.5 s. If the load fails, the
selector is disabled and the button reads "Scanner unavailable — contact your supervisor."

Mode is a per-scan decision, not a global setting. It is remembered for the session only.

## 4. Reviewing records

```
Records ──► row (canal, time, severity chip, sync state) ──► detail
                                                              ├─ photo (local only)
                                                              ├─ verdict + metrics
                                                              ├─ note
                                                              └─ meta: id, versions
```

- Newest first, grouped by day with a `meta` 14 date header.
- A `failed` record stays in the list with its reason; it is never hidden or auto-deleted.
- Records are immutable. A correction is a new scan, and the detail screen says so:
  "Records cannot be edited. Scan again to add a correction."

## 5. Interaction budgets

| Interaction | Budget | Enforcement |
|---|---|---|
| Cold start to Home | ≤ 2.5 s | splash held no longer than the first frame |
| Model load (mode switch) | ≤ 1.5 s | load on switch, not on shutter |
| Shutter press → verdict | ≤ 2.0 s | p90 on the target device; 4 s timeout → "Scan did not complete — retake" |
| Save (local write) | ≤ 300 ms | Room insert + file rename on the same thread, no network on the path |
| Sync of one record | ≤ 1 s after network | WorkManager, batch of 10, exponential backoff 30 s → 8 min |
| Any tap acknowledgement | ≤ 100 ms | ripple or pressed state; a dead tap is a bug |
| Home → saved record | 3 taps | see §1 |

The 2 s scan budget is a target for a **still photo**, not a frame rate. Do not add a live
overlay to chase 30 FPS; it costs battery and gains nothing for the task.

## 6. Errors and recovery

Every failure names the action, never the exception. No dialog unless data is at risk.

| Situation | Copy | Recovery offered |
|---|---|---|
| Blur detected at capture | "Blurry — retake" | shutter stays ready; nothing saved |
| Frame too dark | "Too dark — retake" | torch toggle highlighted |
| No detections | "No target defect visible in this photo." | Save still enabled |
| Inference timeout | "Scan did not complete — retake" | retake |
| Model missing / corrupt | "Scanner unavailable — contact your supervisor." | mode selector disabled |
| Camera permission denied | "CanalGuard needs the camera to scan. You can enable it in Settings." | "Open settings" |
| Location denied | *(no message)* | scanning continues without coordinates |
| Storage full | "Not enough storage — free some space, then save" | retry Save |
| Sync rejected: unknown canal | "This canal is not on your list. Your supervisor can add it." | record stays `failed`; no data loss |
| Sync auth expired | "Sign in again to send your scans." | re-auth; queue preserved |
| Wrong role at sign-in | "This account is not a worker account." | sign out |

Rules: retry is always the same single action, never "try again later" without a button.
A failed sync never marks the record as lost. A failed scan never saves a half-record.

## 7. Accessibility

- Targets ≥ 48dp; primary action 56dp; shutter 72dp.
- TalkBack: every icon button has a label; the severity chip announces
  "Severity, moderate" (icon is decorative, word is the label).
- The Result screen announces the verdict once on entry via `liveRegion = Polite`, so a
  worker does not need to hunt for it.
- Numeric tiles announce "Coverage, 12.4 percent" — never the bare number.
- System font scale to 200% without clipping; layouts wrap, they do not truncate.
  A two-line button grows to 64dp.
- Contrast: body ≥ 4.5:1, severity labels and primary buttons ≥ 7:1. Verified on a phone
  in sunlight, not on a monitor.
- No time-limited interaction, no auto-dismissing snackbar that carries information the
  worker needs, no autoplay audio, no audio-only cue.
- Colour is never the only channel. This applies at 200% scale and in grayscale.

## 8. Safety wording

The app reports what a detector saw in one photograph. It cannot see under water, behind a
wall, or inside a crack.

| Never write | Write instead |
|---|---|
| "Canal is safe" / "No risk" | "No target defect visible in this photo." |
| "Passed inspection" / "Certified" | "Scan completed. Routine monitoring." |
| "Structurally sound" | "Crack visible — professional structural inspection advised." |
| "Repair with 1:3 mortar, 20 mm" | "Professional structural inspection advised." |
| "0% risk" / "Clean" | "No waste detected in this photo." |
| "AI is confident" | omit confidence entirely from worker UI |

Also forbidden: rendering `NO_DAMAGE_DETECTED` / `NO_WASTE_DETECTED` /
`NO_TARGET_DEFECTS_DETECTED` as green, a tick, a shield, or the word "OK". Status text uses
the neutral grey of `ink-muted` plus the sentence above (`docs/INSPECTION_RECORD.md` §3).

## 9. What the interface must never claim

1. That a canal is safe, stable, or fit for purpose.
2. That a defect is absent because a model found nothing.
3. That a detection is a diagnosis — severity is a heuristic over visible area, not a
   structural rating.
4. That the record is a legal or engineering document.
5. That the photo left the device. It did not, and the Records copy says
   "Photo stays on this phone."
6. Accuracy figures, mAP, model names or class ids in the worker path. Settings only.
7. That a `pending` record is on the server. Until the sync pill reads `Synced`, it is not.

Safety-critical strings exist in both `values/strings.xml` and `values-fil/strings.xml` and
are reviewed by a native speaker before release. Machine translation of a reassurance is a
safety defect (`docs/DESIGN.md` §9).
