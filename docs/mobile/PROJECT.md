# Mobile App — Project

The worker client. One Android app, two detectors, one selected at a time.
Shared design decisions live in `docs/DESIGN.md`; this file records how the app is built.

## 1. Purpose

A field instrument for a barangay worker inspecting open concrete roadside canals.
The worker selects a mode, photographs the canal surface, gets a preliminary
assessment, and saves a record. Records sync when a network appears; photographs never
leave the device.

## 2. Scope

| In scope | Out of scope |
|---|---|
| Android only, Jetpack Compose, one activity | iOS, tablets, foldable-specific layouts |
| Damage **or** waste inference, selected per scan | Both models in one frame |
| Still-photo scan, ≤ 2 s per scan on target device | Video stream, 30 FPS, frame-by-frame AR |
| Local record store, offline by default | Cloud inference, server-side scoring |
| Sync of record metadata only | Photo upload, storage buckets |
| English + Tagalog UI | Self-registration, password reset by the app |
| Assigned canal list (downloaded) | Canal creation or editing on the phone |

Non-goals that are also safety rules: the app does not certify structural safety, does
not estimate hydraulic capacity, and does not issue repair specifications.

## 3. Stack

| Layer | Choice |
|---|---|
| Language / UI | Kotlin, Jetpack Compose, Material 3 as a base only (tokens from `Theme.kt`) |
| Min SDK / target | 26 / 35 (single `minSdk` for the whole app); `compileSdk 35` |
| Inference | LiteRT, `com.google.ai.edge.litert:litert:2.3.0` |
| Models | TFLite from `WenDEVLIFE/canalguard-ai`, `*_dynamic_int8.tflite` preferred |
| Camera | CameraX (`ImageCapture` stills, `Preview` for framing) |
| Auth | Firebase Auth, email + password |
| Remote data | Cloud Firestore, offline persistence enabled |
| Local records | Room, plus the app's private files dir for JPEGs |
| i18n | `res/values/strings.xml`, `res/values-fil/strings.xml`, `res/xml/locale_config.xml` |

Never ship `*_full_integer_quant.tflite` — see `docs/MODELS.md` §2.

## 4. Module map

```
mobile/android/
  app/src/main/java/ph/canalguard/
    core/theme/        Theme.kt  — ColorScheme + Typography, the only colour source
    core/l10n/         LocaleController — AppCompatDelegate.setApplicationLocales
    core/location/     LocationGate — per-scan permission, opt-in
    auth/              SignInScreen, AuthRepository, RoleGate
    canal/             CanalRepository (cached assigned-canals list)
    capture/           CameraScreen, CaptureController
    inference/         Letterbox, Detector, Nms, ModelRegistry, ModelLifecycle
    assessment/        Kotlin port of `src/assessment/condition_assessment.py`
    result/            ResultScreen, NoteSheet, SaveUseCase
    records/           RecordsScreen, RecordDetailScreen, Room DAO
    sync/              SyncWorker (WorkManager), SyncQueue, SyncStatus
```

`assessment/` is a port, not a rewrite of the rules. Status, severity, action and
recommendation text must match the Python engine verbatim, because the contract in
`docs/INSPECTION_RECORD.md` §3–§5 is defined by that engine.

## 5. Data flow

```
CameraX still ──> Bitmap ──> letterbox 640×640 (grey 114, BGR→RGB, /255)
                                  │
                                  ▼
                       LiteRT interpreter (one model)
                                  │  (1,6,8400) damage | (1,5,8400) waste
                                  ▼
                     decode cx,cy,w,h in px ──> NMS IoU 0.7 ──> boxes in photo space
                                  │
                                  ▼
                  assessment rules ──> Record (UUID v4 at capture)
                                  │
                    ┌─────────────┴──────────────┐
                    ▼                            ▼
             Room row + JPEG path          sync_state = pending
                    │                            │
                    └────────► SyncWorker ──► Firestore `inspections/{id}`
```

What syncs: the fields in `docs/INSPECTION_RECORD.md` §2, minus local-only fields
(§7). What never syncs: the JPEG, the local URI, raw boxes, and GPS unless the worker
granted location for that scan.

## 6. Auth model

- Email + password only. The admin provisions accounts; there is no sign-up screen.
- `worker_id` is the Firebase UID, taken from `FirebaseAuth.currentUser.uid`.
- Role and canal assignment come from custom claims `{ role, canal_ids }`, refreshed on
  sign-in and on `getIdToken(true)` after a 403.
- A worker with `role != "worker"` is refused at `RoleGate`, before Home renders.
- Session persists after the first successful sign-in, so a device that goes offline
  for days keeps working. Sign-out requires a network round-trip; if it fails, clear
  local data anyway and report it.
- Firestore rules are the enforcement point: create only with own UID and a `canal_id`
  in the claim; read only own records.

## 7. Offline behaviour

Offline is the normal state, not an error state.

| Situation | Behaviour |
|---|---|
| No network, signed in | Full scan → assess → save. Sync pill shows `Offline · N pending` |
| First launch without network | Blocked at sign-in with "Connect once to sign in" |
| Token expired while offline | Scans still save; sync defers until refresh succeeds |
| Quiet network | `SyncWorker` drains the queue, batch of 10, retry with backoff 30 s → 8 min |
| One record rejected (unknown canal) | Marked `failed`, queue continues, record stays visible |
| Duplicate upload | Server `set` on the record id is a no-op; treat as success |

Photo deletion is a local policy and never deletes the record (`docs/INSPECTION_RECORD.md` §7).

## 8. Model lifecycle

`idle → loading → ready → scanning → stopping → idle`, with an `error` state reachable
from `loading` and `scanning`. Only one interpreter is resident. Switching mode stops
accepting input, waits for the in-flight scan, releases the interpreter, then loads the
other model. Reuse the interpreter across scans in a session; never reload per photo.

## 9. External dependencies

Firebase Auth, Cloud Firestore, CameraX, Room, WorkManager, LiteRT 2.3.0, the two TFLite
artifacts, Inter and IBM Plex Mono (bundled font resources, not downloadable fonts — the
field device may never see the network).

Model files are not in Git (`docs/MODELS.md` §5). The build downloads them and verifies
`checksums.txt`.

## 10. Failure modes

| Failure | Detection | User-visible result |
|---|---|---|
| Model file missing or hash mismatch | Load-time check | "Scanner unavailable — contact your supervisor." Mode selector disabled |
| Interpreter OOM | `OutOfMemoryError` on allocate | Release, retry once, then same message as above |
| Camera permission denied | Permission result | Explanation + "Open settings" |
| Location denied | Permission result | Save proceeds without coordinates; no nag |
| Blur or too dark | Capture-time heuristic / low mean confidence | "Blurry — retake" / "Too dark — retake" |
| No detections | Empty NMS output | "No target defect visible in this photo." (neutral, not green) |
| Sync rejected as unknown canal | Firestore error | `failed`, `last_error` set, note on the record row |
| Storage full | `IOException` on photo write | "Not enough storage — free some space, then save" |

## 11. Build and run

```bash
cd mobile/android

# debug build (uses the checked-out model files under app/src/main/assets/models/)
./gradlew :app:assembleDebug

# install on the connected device
./gradlew :app:installDebug

# unit tests only; no instrumentation in v1
./gradlew :app:testDebugUnitTest

# release bundle
./gradlew :app:bundleRelease
```

`assembleDebug` requires `google-services.json`; the build fails without it. Do not
commit that file. Model assets are fetched by `app/download_models.ps1` and verified with
`Get-FileHash -Algorithm SHA256` before Gradle packages them.
