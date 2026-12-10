# Web — UI Specification

Layout, components and states for the admin dashboard. Colour and type tokens are shared
(`docs/DESIGN.md` §2–§4); this file fixes the browser measurements.

## 1. Colour usage

| Element | Fill | Border | Text |
|---|---|---|---|
| Page background | `paper` `#F7F6F3` | — | `ink` |
| Sidebar | `surface` `#FFFFFF` | 1px `line` right | `ink` |
| Panel / card / table container | `surface` | 1px `line` | `ink` |
| Table header row | `paper` | 1px `line` bottom | `ink-muted` 12/600 uppercase +0.4px |
| Table row hover | `paper` | — | `ink` |
| Table row selected | `paper` + 2px `water` left inset | — | `ink` |
| Primary text | — | — | `ink` `#12181B` |
| Secondary text, labels | — | — | `ink-muted` `#475569` |
| Link, active nav item | — | 2px `water` bottom or left | `water-ink` `#0B5F66` |
| Focus ring | — | 2px `water`, 2px offset | — |
| Primary button | `ink` | — | `surface` |
| Severity `severe` | 12% tint | 1px `severe` | `severe` `#B3261E` |
| Severity `moderate` | 12% tint | 1px `moderate` | `moderate` `#A65D00` |
| Severity `minor` | 12% tint | 1px `minor` | `minor` `#7A6A00` |
| `inconclusive` / no defect | `paper` | 1px `line` | `ink-muted` |
| "Photo on device" badge | `paper` | 1px `line`, dashed | `ink-muted` |
| Stale / offline banner | `paper` | 1px `moderate` left | `moderate` |

No green, no success colour, no status dot that means "fine". A `NO_*` status renders like
`inconclusive`: neutral. Severity is always icon + word + colour.

## 2. Spacing and shape

- Grid 4px. Allowed values: **4, 8, 12, 16, 24, 32, 48**.
- Shell: sidebar 240px fixed, content padding 24px, content max-width 1200px, top bar 56px.
- Table cell padding 8px 12px; panel padding 24px; gap between panels 24px, inside a panel 8px.
- Radii: 8px panels, cards, buttons, inputs; 6px severity chips; 999px pills and badges.
- Borders 1px `line`. **No box-shadow anywhere**; no `ring` except focus, which is `water`.
- Minimum supported viewport 1024×720. There is no phone layout — the dashboard is a
  desktop tool. Below 1024px the page scrolls and a one-line notice reads
  "This dashboard is designed for a wider screen."

## 3. Component inventory

| Component | Dimensions | Detail |
|---|---|---|
| Sidebar item | 40px tall, 12px h padding | 16px icon + 12px gap + label `text-meta`; active = `water-ink` text + 2px `water` left bar + `paper` fill |
| Top bar | 56px, 1px `line` bottom | page title `text-title`, right side: sync health line + account menu |
| Filter bar | 48px tall, 12px gaps | canal `<select>`, date range (two inputs), severity multi-select, mode toggle; "Clear" text button at the end |
| Severity chip | 24px tall, radius 6px, 8px h padding | icon 12px + 4px gap + word `text-caption` 600. 32px version on the detail page |
| Metric tile | 112px min height, padding 16px | caption `text-meta` muted, value `font-mono text-display` (32/600), optional third line `text-caption` muted. No sparkline |
| Coverage bar | 6px tall, radius 999, 120px wide | track `line`, fill `ink`, percentage `text-meta` mono 8px to the right |
| Data table | row 44px, header 40px | `table-layout: fixed`, `colgroup` in percentages; sticky header; first two columns sticky-left |
| "Photo on device" badge | 20px tall, radius 999, dashed `line` | `text-caption`, camera-off glyph. Never a thumbnail, never a link |
| Pagination | 40px controls | `Previous` / `Next` + "Showing 1–50 of ~N". No page numbers; it is a cursor |
| Primary button | 40px tall, radius 8px | `ink` fill, `surface` label `text-meta` 600. Only on sign-in and admin forms |
| Text button | 40px target, no chrome | `water-ink`, underline on hover only |
| Empty state | 240px block, centred | `text-section` headline, `text-meta` body, no illustration |
| Note callout | padding 16px, radius 8px | 2px `water` left border on `surface`; label "Worker note" `text-caption` uppercase; text `text-body` |

## 4. Screens

### 4.1 Sign in

Centred card 400px wide on `paper`, 32px padding, radius 8px, 1px `line`. Title
`text-title`, email + password fields 40px tall, primary button full width, error text
below the field in `severe`. Footer: "Accounts are created by an administrator."

### 4.2 Overview

```
Page title "Overview"                        sync health, right
[ Scans today ][ Severe ][ Moderate ][ Minor ][ Inconclusive ]   5 tiles, 24px gap
Panels, 2 columns (60 / 40):
  left  : Canals by worst recent scan      table, 8 rows, link to canal detail
  right : Records last 7 days              table, 10 rows, link to record
Note under tiles: "Window: last 7 days · N records"
```

Metric tile values are mono. Severity tiles carry the chip, not a coloured number alone.
"Scans today" uses the device-recorded `captured_at` date, not the server receipt time.

### 4.3 Records

```
filter bar (48px)
table: canal | captured_at | mode | severity | detections | coverage | note | photo
pagination (40px)
```

- Columns: canal 18%, captured_at 16%, mode 8%, severity 14%, detections 8%, coverage 12%,
  note 18%, photo 6%.
- Row click opens the detail page. The whole row is a link; the badge is not separately
  clickable.
- Sort is fixed: `captured_at` descending. No column sorting in v1 — a second sort order
  needs a second index, and nobody has asked.
- Note column clamps to one line with an ellipsis and a "Read note" affordance that opens
  the record detail anchored to the note.

### 4.4 Record detail

Two columns: 60% data, 40% context.

```
Title: <canal name>  ·  severity chip (32px)
meta line: captured_at · mode · worker_id
[ detections ][ coverage ][ schema_version ]
Recommendation (text-body, max 500 chars)
Worker note — callout, 2px water left, never truncated
Right column:
  Photo: "Photo stays on the worker's device" + "Photo on device" badge
  Model: model_version, app_version
  Record: id (mono, caption), sync receipt
  Canal: link, assigned workers
```

No image element exists on this page. No map in v1.

### 4.5 Canal detail

Header with canal name and id. Then: last inspection summary + severity chip; a severity
trend as 8 weekly bars (CSS only, `line` track, `ink` fill, no library); a table of the last
20 records for the canal, same columns as Records; assigned workers list in `text-meta`.

### 4.6 Admin

Two panels: worker accounts (email, uid, role, `canal_ids`, created) and the canal list
(id, name, assigned workers). Creating an account is the only write in v1, and it goes
through a server route with the Admin SDK — explicitly out of scope for this document's
read-only surfaces.

## 5. States

| Screen | Loading | Empty | Offline / stale | Error |
|---|---|---|---|---|
| Sign in | button label → spinner, height fixed 40px | — | "Cannot reach Firebase. Check your connection." | field-level message; auth/invalid-credential reads "Email or password is incorrect." |
| Overview | 5 skeleton tiles, 96px shimmer-free blocks in `paper` | "No scans in this window." | banner + "Data may be stale." | "Could not load the overview." + Retry |
| Records | table skeleton, 10 rows at 44px, header stays | "No records match these filters." + "Clear filters" | banner; rows remain, banner labels them stale | "Could not load records." + Retry; index error names the filter |
| Record detail | title skeleton + 3 blocks | — | banner | "Record not found." for missing doc; "Incomplete record" for a schema miss |
| Canal detail | header + bars skeleton | "No records for this canal yet." | banner | "Could not load this canal." + Retry |
| 403 | — | — | — | "This account cannot view records." + Sign out |
| Admin mutation | button disabled + spinner | — | mutation disabled offline | inline error under the field |

Loading states use fixed-height blocks so nothing jumps when data lands. Every error offers
the next action; no error text is a stack trace.

## 6. Hard rules

1. Padding and gaps from `{4, 8, 12, 16, 24, 32, 48}` only.
2. Radii 6 / 8 / 999 only. Radius 6 exists solely for the severity chip.
3. No shadows. 1px `line` borders only.
4. No `Storage` import, no `<img>`, no `background-image` for records, ever.
5. Row height 44px, header 40px, panel padding 24px, sidebar 240px — constants in one
   module, not repeated literals.
6. Table column widths live in `colgroup` percentages.
7. Severity = icon + word + colour. The chip's word is always visible, even at 50 rows.
8. The worker note is never truncated on the detail page and never hidden behind a tooltip.
9. No colour-only signals; no green; no "OK"/"passed" label for a `NO_*` status.
10. Every number in `font-mono tabular-nums`, right-aligned in its column.
11. Focus is always visible: 2px `water` ring, 2px offset. Keyboard order follows visual order.
12. One primary button per screen; on Records and Overview there is none, and that is correct.
