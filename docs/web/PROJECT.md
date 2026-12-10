# Web Dashboard — Project

The admin client. Next.js, read-only, no camera, no model, no images.
Shared design decisions: `docs/DESIGN.md`. Data contract: `docs/INSPECTION_RECORD.md`.

## 1. Purpose

Give a supervisor a truthful view of what workers recorded in the field: what was scanned,
where, when, how severe the visible problem looked, and what the worker wrote about it.
The dashboard triages. It does not assess, score, or certify anything.

## 2. Scope

| In scope | Out of scope |
|---|---|
| Overview of recent activity and severity mix | Model inference of any kind |
| Records table with filters and cursor pagination | Photo upload, thumbnails, image storage |
| Record detail, including the worker note | Editing or deleting records |
| Canal detail with severity trend and history | Creating canals, users, or assignments in v1 |
| Canal, worker and account administration by an admin | Map rendering in v1 |
| English only | Tagalog, other locales (decision, see `UX.md` §9) |

Read-only is a hard constraint, not a phase-1 shortcut. A record is immutable once
accepted; corrections arrive as new records from the phone.

## 3. Stack

| Layer | Choice |
|---|---|
| Framework | Next.js (App Router), TypeScript, React Server Components where they help |
| Styling | Tailwind CSS v4, tokens declared in CSS via `@theme` — no `tailwind.config.js` |
| Auth | Firebase Auth (email + password), admin role from custom claims |
| Data | Cloud Firestore, browser SDK read-only |
| Deploy | `next build` standalone output on a Node 20 host |
| Fonts | Inter and IBM Plex Mono, self-hosted through `next/font` |

No `firebase-admin` in v1: there is no server-side mutation and no privileged read. The
browser SDK plus security rules is the whole data path. Revisit only if a server action
needs to write.

## 4. Module map

```
web/
  app/
    layout.tsx                 root, fonts, theme tokens import
    (auth)/sign-in/page.tsx
    (app)/layout.tsx           shell: sidebar, top bar, role guard
    (app)/page.tsx             Overview
    (app)/records/page.tsx     Records table
    (app)/records/[id]/page.tsx
    (app)/canals/[id]/page.tsx
    (app)/admin/page.tsx       accounts + canal list
  components/                  SeverityChip, MetricTile, CoverageBar, PhotoBadge,
                               DataTable, FilterBar, Pagination, EmptyState
  lib/firebase.ts              app init, auth, firestore
  lib/records.ts               typed query + mapping to the contract
  lib/claims.ts                role gate
  styles/tokens.css            @theme { --color-*; --font-*; }
```

Route-level guard, not a client-side effect: the layout resolves the ID token, reads
claims, and renders the sign-in route or a 403 view. A worker token must never paint a
dashboard frame, even for one frame.

## 5. Data flow

```
Firestore `inspections/{id}`  ──read──►  lib/records.ts  ──►  typed Record
        (no Storage, no binaries)              │
                                               ├─► Overview (bounded window)
                                               ├─► Records table (page of 50)
                                               └─► Record detail / canal history
```

Two query shapes only:

1. **Page query** — `orderBy captured_at desc, where (optional filters), limit 51`. The
   51st row tells us there is a next page; the cursor is `(captured_at, id)`.
2. **Window query** — Overview reads `captured_at >= now − 7 d`, `limit 500`, and
   aggregates in the browser. Bounded and cheap at current volume; at > 500 records per
   week this moves to a rollup document, and that change is recorded here before it ships.

Fields read are exactly those in `docs/INSPECTION_RECORD.md` §2, minus `latitude` and
`longitude` unless present. Unknown extra fields are ignored, never rendered.

What does **not** cross the network in either direction: JPEGs, local URIs, raw boxes,
per-box confidences, GPS unless the worker granted it. The dashboard has no Storage
dependency and no image component.

## 6. Auth model

- Firebase email + password; accounts are created by an admin.
- `role` from custom claims must be `"admin"`. `worker` is refused with a plain 403 view.
- ID token is refreshed before it expires; `getIdToken(true)` runs on a `permission-denied`
  error once, then the page shows an auth error rather than looping.
- Security rules: admins read all `inspections`; workers read only their own. The dashboard
  relies on rules, never on hiding UI as the only control.
- Sign-out clears the token and returns to `/sign-in`. No "remember me" beyond the default
  Firebase persistence.

## 7. Offline behaviour

The dashboard **requires a network connection**. It is an office tool, not a field tool, and
attempting an offline-first admin UI would add cache complexity to a surface that never
needs it.

| Situation | Behaviour |
|---|---|
| Offline / DNS failure | Persistent banner "You are offline. Data may be stale." Existing rows stay visible; no retry loop |
| Reconnect | Banner clears; the page re-runs its query on refocus |
| Snapshot listener drops | "Live updates paused — reload" with a reload button |
| Token refresh fails offline | Read-only stale view; no navigation to admin |

Never show a cached record as if it were live. Stale data is labelled, not hidden and not
silently trusted.

## 8. External dependencies

Firebase Auth, Cloud Firestore, Next.js, React, Tailwind CSS v4, `next/font`. Nothing else
in v1 — no chart library (the trend is a CSS bar row), no table library (a plain `<table>`),
no date library beyond `Intl.DateTimeFormat`.

## 9. Failure modes

| Failure | Detection | Result |
|---|---|---|
| Missing composite index | Firestore error with a console link | "This filter needs an index. Ask the developer." Filters reset to default |
| `permission-denied` | SDK error | 403 view with "This account cannot view records." |
| Record unknown canal | `canal_id` not in the canal list | Row renders the raw id + "Unknown canal" chip; the record is still visible |
| Missing `assessment` block | Schema mismatch | Row flagged "Incomplete record", detail shows the raw id; never a crash |
| Empty result set | `docs.length === 0` | Empty state, not an error |
| Overview over budget | 500-doc cap hit | "Showing the last 500 records of 7 days" note under the tiles |
| Clock skew on the client | timestamp diff > 5 min | All times render from server-recorded `captured_at`, not `now` |

## 10. Build and run

```bash
cd web

npm install
npm run dev          # http://localhost:3000
npm run build
npm run start

npx tsc --noEmit     # type check, part of CI
npm run lint
```

Requires `.env.local` with the Firebase web config (`NEXT_PUBLIC_FIREBASE_*`). That file is
gitignored. Without it the app fails at init with a single readable error, not a blank page.

## 11. Relationship to the rest of the repo

No import from `src/`. No model, no TFLite, no Python. The only shared artefact is this
documentation and the JSON contract; the dashboard must keep working when a detector is
retrained, because it never touches a model.
