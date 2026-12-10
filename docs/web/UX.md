# Web — UX

How an admin works, what the screen may say, and what it must never imply.
UI mechanics: `UI.md`. Contract: `docs/INSPECTION_RECORD.md` §1–§3.

## 1. Who this is for

A supervisor or engineer sitting at a desk, reviewing a week of field scans. They have no
photo, no model and no ability to re-run anything. Their only inputs are the record fields
and the worker's note. The interface must make that limitation obvious rather than paper
over it.

## 2. Triage flow

Budget: **2 clicks** from Overview to a record detail, **3 interactions** from a URL to a
filtered list.

```
Sign in ──► Overview (default landing)
                │
                ├─ click severity tile ──► Records, filtered by severity   (1)
                │                              └─ click row ──► Record detail (2)
                │
                └─ click "worst canal" row ──► Canal detail
                                                  └─ click record ──► Record detail (2)

Record detail ──► read: severity, coverage, recommendation, worker note
              ──► act: outside the system (call, schedule, walk the canal)
```

There is no "mark as reviewed" button in v1. The dashboard has no write path for records,
by design — a reviewed flag would need a place to live and a person to trust it. When that
changes, it becomes a new field in the contract first.

Filters serialise to the URL (`?canal=…&from=…&to=…&severity=severe`). A supervisor must be
able to send a colleague the exact view they are looking at.

## 3. What the admin can and cannot see

| Can see | Cannot see |
|---|---|
| `assessment.severity`, `status` | The photograph |
| `class_counts` (canonical labels only) | Raw model class names (`damage_0`, `floater`) |
| `coverage_ratio`, formatted as a percentage | Bounding boxes, per-box confidence |
| `assessment.recommendation` verbatim | Any confidence, mAP or threshold |
| `worker_note` (≤ 300 chars) | GPS unless granted for that scan |
| `model_version`, `app_version`, `schema_version` | The photo's local path |
| `has_photo`, as a badge | A way to request the photo |

`has_photo` is evidence that a photo exists on **one specific phone**. The detail page says
so in one line, and never offers a download, a request, or a "view photo" disabled button.

## 4. Reading a record

Order on the page, and it matters:

1. **Canal + severity chip** — the two facts that decide whether to keep reading.
2. **When, mode, worker** — one meta line.
3. **Numbers** — detections, coverage. Coverage is a share of frame area, not a severity
   score; the caption says "of frame" so nobody reads it as damage extent.
4. **Recommendation** — the engine's sentence, verbatim. Never rewritten by the UI.
5. **Worker note** — the only human context. Styled as a callout, not a grey column cell.

If the note is empty, show "No note from the worker." — absence is information, silence is
not.

## 5. Interaction budgets

| Interaction | Budget |
|---|---|
| Sign-in submit → Overview painted | ≤ 2.5 s |
| Overview first paint with data | ≤ 1.5 s for the 7-day window (500-doc cap) |
| Filter change → table repainted | ≤ 800 ms; the filter bar shows a 2px `water` progress line, no full-screen spinner |
| Row click → detail | ≤ 500 ms; the shell and title stay, only the content block loads |
| Page change (50 rows) | ≤ 800 ms |
| Any click acknowledgement | ≤ 100 ms (row hover/active state) |

No modal on the triage path. No carousel, no auto-refresh that reorders rows under the
cursor. A record list can update when the user navigates, not while they read it — a moving
table is how someone triages the wrong canal.

## 6. Errors and recovery

| Situation | Copy | Recovery |
|---|---|---|
| Offline | "You are offline. Data may be stale." | banner only, no dialog |
| Query fails | "Could not load records. Try again." | Retry button re-runs the same query |
| Missing index | "This filter needs a database index. Ask the developer." | "Clear filters" |
| Permission denied | "This account cannot view records." | "Sign out" |
| Session expired | "Session expired. Sign in again." | returns to sign-in with `?next=` intact |
| Record deleted between list and detail | "This record no longer exists." | "Back to records" |
| Unknown canal id | inline chip "Unknown canal" + raw id | record still readable |
| Incomplete record | "This record is missing assessment data." | raw id + whatever fields exist |
| Empty filter result | "No records match these filters." | "Clear filters" |

Every message names the action, not the cause. No error page is a blank page. A failure in
one panel must not blank the other panel.

## 7. Accessibility

- Keyboard: every row, chip link and control is reachable and activated with Enter/Space.
  Focus is visible (2px `water` ring). No keyboard trap except a modal, and there are none
  on read paths.
- Table semantics: `<th scope="col">`, a `<caption>` naming the current filter set, sticky
  header repeated. Sort order is announced in the caption ("newest first").
- Severity is announced as "Severity: severe" — the icon is `aria-hidden`, the word is text.
- Colour is never the only channel; the dashboard must work in grayscale.
- Contrast: body ≥ 4.5:1, severity labels ≥ 7:1, verified with a real contrast checker, not
  by eye.
- Charts: the trend is a CSS bar row with a text summary line above it
  ("Worst severity this month: severe, on 3 Dec"). No chart library, no canvas, no
  hover-only values.
- Text resizes to 200% without loss of content; the table scrolls horizontally rather than
  clipping, and the sticky first two columns stay usable.

## 8. Safety wording

| Never write | Write instead |
|---|---|
| "Canal is safe" / "No issues" / "Clean" | "No target defect reported in the scan." |
| "Passed" / "OK" / "Verified" | "Routine monitoring." |
| "0% risk", "healthy", "good condition" | omit the judgement entirely |
| "Repair required: 1:3 mortar" | "Professional structural inspection advised." |
| "AI detected a crack — confirmed" | "Possible damage detected (crack)." |
| "Photo available" | "Photo on the worker's device." |

A `NO_DAMAGE_DETECTED`, `NO_WASTE_DETECTED` or `NO_TARGET_DEFECTS_DETECTED` status means
*nothing was found in that frame*. It is not a pass, not a clearance, and never green
(`docs/INSPECTION_RECORD.md` §3). Hidden, submerged and out-of-frame defects are outside the
system's scope, and the Overview footer states it once: "Detections reflect visible
features in a single photograph. Absence of a detection is not evidence of safety."

## 9. Language decision

**English only for v1.** Stated as a decision so it is not mistaken for an omission:

- The users are municipal engineers and supervisors, not field workers; the Tagalog toggle
  exists for the person holding the phone.
- Every string still lives in one dictionary module with a `t()` helper, so adding `tl` is a
  data change, not a refactor (`docs/DESIGN.md` §9).
- Safety strings — severity words, "no target defect reported", the footer sentence — will
  require native-speaker review before a second language ships.
- Layout avoids fixed-width labels, so a longer translation will not break the table
  (`TYPOGRAPHY.md` §7).

## 10. What the dashboard must never claim

1. That a canal is safe, or that a record clears it for any purpose.
2. That no detection means no defect.
3. That the photo was reviewed — nobody on this screen can see it.
4. That a record is current if it is `pending` on the phone and has not arrived.
5. That severity is a structural rating. It is a heuristic over visible area in one frame.
6. That the recommendation is an engineering instruction. It names a next step, not a method.
7. That the model is accurate, or quote a number, anywhere in the UI.
8. That a record can be corrected here. Corrections are new records from the field.
