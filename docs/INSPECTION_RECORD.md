# Inspection Record Contract

The contract between the worker mobile app and the admin dashboard. Both sides must
implement this file; neither may add a required field without updating it.

**Photographs never leave the phone.** Only the record below is synced. Inference runs
on-device; the admin dashboard performs no model inference. See
`docs/ARCHITECTURE.md:55` (offline by default).

---

## 1. What is sent vs. what stays on the device

| Data | Sent to admin | Stays on phone |
|---|---|---|
| `id`, `worker_id`, `canal_id`, `mode`, `captured_at` | yes | — |
| `assessment` block (status, severity, counts, coverage, actions, recommendation) | yes | — |
| `model_version`, `app_version`, `schema_version` | yes | — |
| `worker_note`, `has_photo` | yes | — |
| Photo file (JPEG) | **never** | yes |
| Photo path / local URI | **never** (meaningless on the server) | yes |
| Raw detection boxes (`bounding_box`, per-box confidence) | no | yes |
| GPS coordinates | only with explicit per-scan permission | yes |

Rationale: a supervisor who cannot see the photo cannot interpret raw boxes, so boxes are
not synced. `has_photo` tells the admin that evidence exists on a specific phone.

---

## 2. Record schema — `schema_version: 1`

All fields are required unless marked optional. Unknown extra fields must be ignored by
the receiver, never rejected.

| Field | Type | Constraints |
|---|---|---|
| `schema_version` | integer | currently `1` |
| `id` | string | UUID v4, generated on device at capture; the idempotency key |
| `worker_id` | string | Firebase UID of the signed-in worker (see `docs/DESIGN.md` §7) |
| `canal_id` | string | must exist in the admin's canal list; reject unknown ids |
| `mode` | string enum | `damage` \| `waste` |
| `captured_at` | string | ISO 8601 with offset, e.g. `2026-12-07T10:45:12+08:00` |
| `assessment.status` | string enum | see §3 |
| `assessment.severity` | string enum, nullable | `minor` \| `moderate` \| `severe` \| `inconclusive` \| `null` |
| `assessment.class_counts` | object | canonical labels only (§4), integer counts ≥ 1 |
| `assessment.coverage_ratio` | number | 0.0 – 1.0 |
| `assessment.actions` | array of enum | see §5, at least one |
| `assessment.recommendation` | string | 1 – 500 chars, the engine's text verbatim |
| `model_version` | string | e.g. `damage-yolo11n-640-20261203`; identifies the weights |
| `app_version` | string | semantic version of the mobile app |
| `has_photo` | boolean | whether a local photo exists for this record |
| `worker_note` | string, nullable | ≤ 300 chars; free text or a preset label |
| `latitude`, `longitude` | number, optional | only when the worker granted location for this scan |

### Version conventions

`model_version` = `<mode>-<architecture>-<imgsz>-<yyyymmdd>` of the promoted weights.
It is not optional: without it you cannot tell which records were produced by a retrained
model, which makes trends across a model upgrade meaningless.

---

## 3. `assessment.status` values

Taken verbatim from `AssessmentStatus` in `src/assessment/condition_assessment.py`.

| Status | Meaning |
|---|---|
| `POSSIBLE_DAMAGE_DETECTED` | damage of a known type detected |
| `POSSIBLE_WASTE_DETECTED` | waste or vegetation detected |
| `DAMAGE_TYPE_UNVERIFIED` | damage detected, type not classifiable |
| `MULTIPLE_MAINTENANCE_CONCERNS` | both damage and waste concerns in one frame |
| `NO_DAMAGE_DETECTED` / `NO_WASTE_DETECTED` | scan completed, nothing found |
| `NO_TARGET_DEFECTS_DETECTED` | combined report, nothing found |
| `UNRECOGNIZED_DETECTIONS` | model emitted classes outside the known map |

`NO_*` statuses mean *nothing was detected in this scan*. They are **not** a safety
finding — hidden or submerged defects are outside the model's scope. Admin UI must never
render these as "safe" or "passed".

---

## 4. Canonical class labels

Only these may appear as keys in `assessment.class_counts`:

```
crack, spalling, unclassified_damage, floating_debris, garbage, vegetation
```

The mobile app must send the assessment engine's canonical output, not raw model class
names. Raw names (`damage_0`, `damage_1`, `floater`) must never reach the admin.

---

## 5. `assessment.actions` values

```
ROUTINE_MONITORING, STRUCTURAL_INSPECTION, REPAIR_INSPECTION,
CLEANING_ASSESSMENT, VEGETATION_CLEARING, RESCAN_REQUIRED, MANUAL_REVIEW
```

Use the engine's wording. Do not invent an action such as "CLEAN_CRACK" — cracks are
inspected and repaired, they are not cleaned.

---

## 6. Example payload

```json
{
  "schema_version": 1,
  "id": "0f2b7c1e-6d3a-4a58-9b4e-1c2d3e4f5a6b",
  "worker_id": "w-0042",
  "canal_id": "canal-07-barangay-halang",
  "mode": "waste",
  "captured_at": "2026-12-07T10:45:12+08:00",
  "assessment": {
    "status": "POSSIBLE_WASTE_DETECTED",
    "severity": "minor",
    "class_counts": { "floating_debris": 6 },
    "coverage_ratio": 0.0017,
    "actions": ["CLEANING_ASSESSMENT"],
    "recommendation": "Inspect and assess floating debris accumulation."
  },
  "model_version": "waste-yolo11n-640-20261207",
  "app_version": "0.1.0",
  "has_photo": true,
  "worker_note": "Basura sa ilalim ng tulay, mahirap abutin"
}
```

---

## 7. Sync semantics

The mobile app is offline-first. Records are written to local storage first and synced
later; the admin never assumes a record exists until the server acknowledges it.

Local-only sync fields (never sent):

| Field | Type | Notes |
|---|---|---|
| `sync_state` | enum | `pending` \| `synced` \| `failed` |
| `sync_attempts` | integer | retry counter |
| `last_error` | string, nullable | last failure reason |
| `last_attempt_at` | string, nullable | ISO 8601 |

Rules:

- Upload in batches; each record is independent.
- `id` is the idempotency key. Resending a record that already exists must return success
  and must not create a duplicate.
- A record that keeps failing must not block the rest of the queue.
- The admin dashboard must display records as they arrive; a record is immutable once
  accepted, corrections are new records.
- Photo deletion is a local policy only; deleting a photo must not delete the record.

---

## 8. Open decisions (not yet fixed)

1. **Photo retention on device** — 30 days? Until admin confirms? Unbounded? Evidence for
   a disputed inspection lives on exactly one phone, so this is an operational risk, not a
   storage detail.
2. **Who assigns `canal_id`** — admin-managed list downloaded to the phone, or free text?
   A free-text canal id makes per-canal history impossible.
3. **Note vocabulary** — fixed dropdown labels, free text, or both. The admin has no photo
   and no AI, so the note is the only human context available.
4. **Authentication — resolved.** Firebase Auth, email + password for v1 (admin-provisioned,
   no self-registration), phone OTP considered for v2. Roles live in custom claims, not in
   client-writable fields. `worker_id` is the Firebase UID. Details in `docs/DESIGN.md` §7.
