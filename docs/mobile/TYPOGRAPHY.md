# Mobile — Typography

Fonts, scale and Compose mapping. Values are the shared tokens from `docs/DESIGN.md` §3,
expressed for Android (`sp`, `FontWeight`).

## 1. Fonts and why

| Font | Role | Why |
|---|---|---|
| **Inter** | all UI text | tall x-height and open apertures survive sunlight and cheap LCD panels; neutral enough that severity colour carries the signal |
| **IBM Plex Mono** | numbers | tabular figures by default; a count that changes from `9` to `10` must not shift the layout or flicker between updates |

Both are bundled as font resources (`res/font/`), not fetched with downloadable fonts.
The field device may never see the network.

Weights: **400 and 600 only**. No 300, no 700. `SemiBold` is `FontWeight(600)`; the
default `SemiBold` (600) is what we use, not `Bold` (700).

## 2. Scale

Line height is a decision, not a multiplier left to the platform: 1.2 on the three
heading roles, 1.4 on body and below. Letter-spacing is not specified in `docs/DESIGN.md`;
the values below are fixed here so both platforms match.

| Role | Token | Size | Weight | Line height | Letter-spacing |
|---|---|---:|---:|---:|---:|
| Display | `type.display` | 32sp | 600 | 38sp | −0.5sp |
| Title | `type.title` | 24sp | 600 | 29sp | −0.25sp |
| Section | `type.section` | 20sp | 600 | 24sp | 0 |
| Body | `type.body` | 16sp | 400 | 22sp | 0 |
| Meta | `type.meta` | 14sp | 400 | 20sp | +0.1sp |
| Caption | `type.caption` | 12sp | 400 | 16sp | +0.2sp |
| Numeric-L | `type.numericLarge` | 32sp | 600 | 38sp | 0 |
| Numeric-M | `type.numericMedium` | 20sp | 600 | 24sp | 0 |
| Numeric-S | `type.numericSmall` | 14sp | 400 | 20sp | 0 |

Nothing below 12sp exists in the app. Nothing a worker must read to complete a scan is
below 14sp. Caption is therefore restricted — see §4.

## 3. Compose mapping

`core/theme/Theme.kt` exposes a single `Typography` object; screens read named styles,
never construct a `TextStyle` inline.

```kotlin
// Theme.kt — the only place font sizes are declared
private val InterFamily = FontFamily(
    Font(R.font.inter_regular, FontWeight.Normal),
    Font(R.font.inter_semibold, FontWeight.SemiBold),
)
private val MonoFamily = FontFamily(
    Font(R.font.ibm_plex_mono_regular, FontWeight.Normal),
    Font(R.font.ibm_plex_mono_semibold, FontWeight.SemiBold),
)

val CanalTypography = Typography(
    displayLarge = TextStyle(
        fontFamily = InterFamily, fontWeight = FontWeight(600),
        fontSize = 32.sp, lineHeight = 38.sp, letterSpacing = (-0.5).sp,
    ),
    // titleLarge = 24/600/29, headlineSmall = 20/600/24,
    // bodyLarge = 16/400/22, bodyMedium = 14/400/20, labelSmall = 12/400/16
)

// numbers: mono + tabular figures, size taken from the role it replaces
val numericLarge = TextStyle(
    fontFamily = MonoFamily, fontWeight = FontWeight(600),
    fontSize = 32.sp, lineHeight = 38.sp,
    fontFeatureSettings = "tnum",
)
```

`fontFeatureSettings = "tnum"` is mandatory on every numeric style. Plex Mono is tabular
by default, but the flag makes the intent explicit and survives a font swap.

Do not use `MaterialTheme.typography` defaults: they arrive at 400/500 weights and sizes
(28, 22, 16) that are not this scale. Map our styles onto the Material slots and use ours.

## 4. Where each role appears

| Role | Used on |
|---|---|
| Display 32 | Result verdict only (`POSSIBLE DAMAGE DETECTED`, sentence case) and the sign-in wordmark |
| Title 24 | Screen bar: Home, Camera, Records, Record detail, Settings |
| Section 20 | Card and list-group headings; `assessment` block heading on Result |
| Body 16 | Recommendation sentence, note text, canal name, all form values |
| Meta 14 | Timestamps, canal id, sync state detail, field labels, list subtitles |
| Caption 12 | App version in Settings; record `id` on detail. **Never** on the scan path |
| Numeric-L 32 | Coverage percentage on Result; the number in a metric tile |
| Numeric-M 20 | Detection count on Result |
| Numeric-S 14 | Pending count in the sync pill; counts in Records rows |

A worker never sees: mAP, precision/recall, raw class ids, model architecture, box
coordinates. Those live in Settings, in Meta or Numeric-S, and nowhere else.

## 5. Numerals

- Every count, percentage, duration, timestamp and record count is mono, tabular.
- Never format numbers in Inter, not even a single `3` inside a sentence that also has
  Inter words — compose the line from two `Text` spans instead.
- Percentages: one decimal (`12.4%`), no space before `%`. Counts: integer, no thousands
  separator below 1000. Timestamps: 24-hour `HH:mm`, date `d MMM yyyy` per locale.
- Coverage under 1% renders `<1%`, never `0%`, never `0.04%`.

## 6. Rules

**Do**

1. Take every size from `CanalTypography`; if a screen needs a new size, add it to
   `Theme.kt` with a token name, not a literal at the call site.
2. Keep `lineHeight` explicit on multi-line body text — Tagalog notes wrap onto three
   lines and default leading is too tight.
3. Use `TextUnit` in `sp` for everything so the system font scale can reach 200%.
4. Pair numeric text with an accessible label: TalkBack must read "Coverage, 12.4
   percent", not "12.4".

**Don't**

1. Don't use `fontWeight = FontWeight.Bold` or `Light`. 600 is the maximum weight in the
   product.
2. Don't put safety wording in Caption 12 — a mistranslated reassurance is a safety defect,
   and an unreadably small one is no better.
3. Don't truncate severity words or recommendation text with `TextOverflow.Ellipsis`.
   Ellipsis is only allowed on canal names and worker names in list rows.
4. Don't letter-space body text. Only the two small roles carry tracking.

## 7. Localisation caveat

Tagalog strings run longer than English — plan for +25% width, not +5%. `Filipino` also
uses the same Latin script, so the risk is purely length, plus longer compound words.

- No fixed-width text containers. Buttons and chips grow; wrapped label height wins over
  truncation. A two-line primary button is 64dp tall, not 56dp.
- One-line-only is for these, and only these: list tiles with `maxLines = 1` + ellipsis
  (canal name), and the mode banner. Everything else is `maxLines` unset.
- Test every layout at 200% font scale in `fil`, on a 5.5" screen. Clipping in `en` is a
  bug; clipping in `fil` at 200% is a release blocker.
- Severity words are single words in both languages (`severe` / `malala`); do not split
  them across lines — the chip does not wrap, it widens or the layout reflows.
- Strings are read with `ContextCompat.getString`, never `context.getString`, so per-app
  locales resolve correctly. Never concatenate a sentence from fragments; translators
  need the whole sentence.
