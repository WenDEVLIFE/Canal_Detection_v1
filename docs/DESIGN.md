# Design Specification

Covers the worker mobile app (Jetpack Compose) and the admin dashboard (Next.js + Tailwind),
sharing one token set. UI copy is **English by default, Tagalog switchable** (see §9).

## 1. Design intent — "field instrument"

The worker is outdoors, in direct sunlight, holding the phone one-handed, possibly wearing
gloves, on a mid-range Android device. Design for a survey tool, not a consumer app.

Consequences, and they are not negotiable:

- High contrast over decoration; light theme first, dark theme secondary.
- Large targets (≥ 48dp, primary action 56dp), generous spacing.
- Borders, not shadows — shadows vanish in sunlight and cost GPU on cheap phones.
- No thin font weights, no text below 14sp for anything a worker must read.
- Colour is **meaning**, never ornament.

## 2. Colour

Base palette — concrete and water, deliberately muted so severity colours carry the signal.

| Token | Value | Use |
|---|---|---|
| `ink` | `#12181B` | primary text |
| `ink-muted` | `#475569` | secondary text, meta |
| `paper` | `#F7F6F3` | app background (warm off-white, not `#FFFFFF`) |
| `surface` | `#FFFFFF` | cards, sheets |
| `line` | `#C9C6BF` | 1px borders, dividers |
| `water` | `#0E7C86` | accent, focus ring, active mode |
| `water-ink` | `#0B5F66` | accent text on light |

Severity — one ramp, always paired with an icon and a word:

| Severity | Value | Icon |
|---|---|---|
| `severe` | `#B3261E` | ▲ |
| `moderate` | `#A65D00` | ● |
| `minor` | `#7A6A00` | ○ |
| `inconclusive` | `#475569` | ? |
| no target defect | `#475569` | — |

**Never green for "no defect".** Green reads as "safe"; the system cannot certify safety.
No-detection renders as neutral text: *"No target defect visible in this photo."*

Contrast targets: ≥ 4.5:1 body, ≥ 7:1 for severity labels and primary buttons. Verify on a
real phone in sunlight, not on a monitor.

## 3. Typography

| Role | Font | Size | Weight |
|---|---|---|---|
| Display | Inter | 32 | 600 |
| Title | Inter | 24 | 600 |
| Section | Inter | 20 | 600 |
| Body | Inter | 16 | 400 |
| Meta | Inter | 14 | 400 |
| Caption | Inter | 12 | 400 |
| Numeric | IBM Plex Mono (tabular) | matches role | 400/600 |

Weights: **400 and 600 only.** Line height 1.4 body, 1.2 headings. Numeric figures must be
tabular so counts and percentages do not shift while updating.

## 4. Space and shape

4/8 grid. Radii: 8 (cards, buttons), 12 (bottom sheets), 999 (chips).
Elevation: 0 for cards; a single 1px `line` border instead. Sheets may use a 2dp top border.

## 5. Components

- **Severity chip** — icon + word + colour, 32dp tall, never colour alone
- **Metric tile** — big tabular number, small caption, no sparkline
- **Coverage bar** — 8dp, neutral fill, percentage in mono
- **Mode segmented control** — Damage | Waste, `water` when active
- **Sync pill** — `Offline · N pending` / `Synced 2 min ago`
- **Primary button** — 56dp full-width, `ink` background, white label
- **Shutter** — 72dp circle, bottom centre, reachable one-handed

## 6. Worker mobile flow

```
Launch → Sign in → Home → Camera → Result → Save → Records
```

**Sign in** (see §7) — email + password, "Forgot password", language toggle.

**Home** — worker name and assigned canal count, big **Scan canal** button, mode selector,
sync pill, last three records with sync state.

**Camera** — mode banner (`DAMAGE` / `WASTE`), framing hint *"Fill the frame with the canal
surface"*, torch toggle, shutter. Inline hints: *"Too dark"*, *"Hold steady"*. Capture is a
still photo, not a video stream — a scan at 1–2 s is acceptable, 30 FPS is not a requirement.

**Result** — photo with boxes, severity chip, three numbers (detections, coverage %,
severity), one-sentence recommendation, optional note (preset choices + free text), **Save**.

**Records** — list with sync state, open for detail, photo available locally only.

Rules:

- Three taps from Home to Save.
- Never show mAP, model version, class IDs or raw boxes to a worker — Settings only.
- Offline is the default state, not an error.
- Every failure says what to do: *"Blurry — retake"*, never *"error"*.

## 7. Authentication (Firebase)

Workers must sign in. The record's `worker_id` is the Firebase UID.

**v1 — email + password, admin-provisioned.** The admin creates the account in the dashboard;
no self-registration. Uses `signInWithEmailAndPassword`. Simple, no SMS cost, works offline
after first sign-in (Firebase persists the session).

**v2 — phone OTP** as an alternative or second factor, using
`PhoneAuthProvider.verifyPhoneNumber` with `PhoneAuthOptions`. Natural for PH workers, but
adds SMS billing and reCAPTCHA handling. Do not block v1 on it.

Roles come from **custom claims**, not from a Firestore field the client can edit:

```
{ role: "worker" | "admin", canal_ids: [ ... ] }
```

Security rules:

- workers may create an inspection only with their own UID, and only for a `canal_id` in
  their claim
- workers read only their own records; admins read all
- `inspections/{id}` where `id` is the record UUID → duplicate upload is a no-op, which gives
  idempotent retries for free
- no Storage writes: photos never leave the device

## 8. Admin dashboard

Read-only, dense, fast. No camera, no inference.

- **Overview** — scans today, severity distribution, canals ranked by worst recent scan, sync health
- **Records** — filter by canal, date, severity; a **"photo on device"** badge, since the
  contract never uploads images
- **Canal detail** — timeline, severity trend, last inspection, assigned workers

The worker note is the admin's only human context. Surface it prominently, not in a hidden
column.

## 9. Language — English default, Tagalog switchable

Every user-facing string lives in a resource file from day one. No string literals in
Compose or in JSX.

**Android:** `res/values/strings.xml` (English, fallback) and `res/values-fil/strings.xml`
(Filipino). Declare both in `res/xml/locale_config.xml` and switch in-app with per-app
locales (`AppCompatDelegate.setApplicationLocales`); read strings via `ContextCompat.getString`
so per-app locales are respected. Verify the `fil` qualifier resolves on the target devices —
test the switch, do not assume it.

**Next.js:** a single dictionary module (`en`, `tl`) behind a `t()` helper, with the choice
stored in a cookie. Enough for an admin UI; avoids pulling in a routing framework.

**Safety-critical strings must be reviewed by a native speaker in both languages.** Machine
translation of "no target defect visible" or a severity label is unacceptable — a mistranslated
reassurance is a safety defect. Keep `AGENTS.md`'s rule: no wording may imply the canal is safe.

## 10. Accessibility

- 48dp minimum targets; TalkBack labels on every icon button
- Severity conveyed by icon + word, never colour alone
- Support system font scaling to 200% without clipping
- Do not autoplay audio; no time-limited interactions

## 11. Token pipeline

```
design/tokens.json  →  Compose  (Theme.kt: ColorScheme + Typography)
                    →  Tailwind (@theme { --color-…; --font-…; })
```

Tailwind v4 defines theme tokens in CSS via `@theme`, not in a JS config object, so generate
CSS variables rather than a config file.
