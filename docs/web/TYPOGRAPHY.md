# Web — Typography

Fonts and scale for the admin dashboard. Same tokens as mobile
(`docs/DESIGN.md` §3), expressed for the browser. Root font size is 16px and is **not**
changed by any utility or media query.

## 1. Fonts and why

| Font | Stack | Why |
|---|---|---|
| **Inter** | `Inter, ui-sans-serif, system-ui, sans-serif` | matches the phone, so a record read on the dashboard looks like the record the worker saw |
| **IBM Plex Mono** | `IBM Plex Mono, ui-monospace, SFMono-Regular, monospace` | tabular figures in a dense table; columns of counts and percentages align vertically |

Both are self-hosted with `next/font/google`, which downloads at build time and serves from
the same origin. No runtime request to a font CDN: the dashboard is an office tool on a
managed network, and a blocked font request must not shift the table.

Weights: **400 and 600 only**. `font-semibold` (600) is the maximum; `font-bold` (700) must
not appear in the codebase.

## 2. Tailwind v4 tokens

Theme lives in CSS, not a JS config (`docs/DESIGN.md` §11). Declare sizes as `--text-*`
with `--text-*--line-height` so the size utility carries its leading.

```css
/* styles/tokens.css */
@theme {
  --font-sans: Inter, ui-sans-serif, system-ui, sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, monospace;

  --text-display: 2rem;      --text-display--line-height: 2.375rem;
  --text-display--letter-spacing: -0.03125rem;

  --text-title: 1.5rem;      --text-title--line-height: 1.8125rem;
  --text-title--letter-spacing: -0.015625rem;

  --text-section: 1.25rem;   --text-section--line-height: 1.5rem;
  --text-body: 1rem;         --text-body--line-height: 1.375rem;
  --text-meta: 0.875rem;     --text-meta--line-height: 1.25rem;
  --text-meta--letter-spacing: 0.00625rem;
  --text-caption: 0.75rem;   --text-caption--line-height: 1rem;
  --text-caption--letter-spacing: 0.0125rem;
}
```

Usage is `text-body`, `text-meta font-semibold`, `font-mono text-meta tabular-nums`.
`tabular-nums` is mandatory on every number rendered in the mono family; it is explicit
even though Plex Mono defaults to tabular.

## 3. Scale

| Role | Token | px | rem | Weight | Line height | Tracking |
|---|---|---:|---:|---:|---:|---:|
| Display | `text-display` | 32 | 2 | 600 | 38px / 2.375rem | −0.5px |
| Title | `text-title` | 24 | 1.5 | 600 | 29px / 1.8125rem | −0.25px |
| Section | `text-section` | 20 | 1.25 | 600 | 24px / 1.5rem | 0 |
| Body | `text-body` | 16 | 1 | 400 | 22px / 1.375rem | 0 |
| Meta | `text-meta` | 14 | 0.875 | 400 | 20px / 1.25rem | +0.1px |
| Caption | `text-caption` | 12 | 0.75 | 400 | 16px / 1rem | +0.2px |

Numeric text keeps the role's size and weight but switches family to `font-mono`. There is
no separate numeric size in web; the density is already set by the row height.

## 4. Where each role appears

| Role | Used for |
|---|---|
| Display 32 | Page heading: Overview, Records, Canal detail |
| Title 24 | Panel headings, record-detail verdict |
| Section 20 | Metric tile value slot overrides only when the number is a short count; card headers; table section headers |
| Body 16 | Paragraphs, the worker note, recommendation text |
| Meta 14 | **Default table cell size**, filter labels, timestamps, secondary fields |
| Caption 12 | Badges (severity chip, "photo on device"), record id, `model_version`, `schema_version` |

The dense table is Meta 14 because a supervisor scans 50 rows, not 5. Two exceptions stay
at 16px regardless of density: the **worker note** and the **recommendation sentence** —
they are the only human context in the system.

## 5. Numerals

- Counts, percentages, durations: `font-mono tabular-nums`, right-aligned in table cells.
- Percentages: one decimal (`12.4%`), no space before `%`. Coverage under 1% renders `<1%`.
- Timestamps: `Intl.DateTimeFormat` with the admin's locale, `HH:mm` 24-hour, date
  `d MMM yyyy`. Never relative time in a table cell ("2 h ago" is a lie once the page is
  left open); relative time is allowed only in the "last sync" line of the Overview.
- Record ids: `font-mono text-caption`, full UUID on the detail page, first 8 characters in
  a table cell with the full value in `title`.

## 6. Rules

**Do**

1. Use the six size utilities only. A `text-[13px]` arbitrary value is a review rejection.
2. Pair every mono number with a text label in the same row, so a screen reader and a
   glance both work.
3. Let tables wrap on the two long-text columns (canal, note) and keep numeric columns
   fixed-width and right-aligned.
4. Use `text-meta` as the floor for anything a supervisor must read in a decision.

**Don't**

1. Don't use `font-bold`, `font-light`, `italic`, or `uppercase` for sentences. Uppercase
   is allowed only for the two-character severity icon and the mode label (`DAMAGE`,
   `WASTE`) with `tracking-wide`.
2. Don't truncate the worker note. It clamps to 3 lines in the table with an explicit
   "Read note" affordance, and is never truncated on the detail page.
3. Don't shrink text to fit a column. Widen the column, wrap the text, or move the field to
   the detail page.
4. Don't set a fixed `width`/`min-width` on a text element; only on numeric columns and
   icon slots.
5. Don't scale the table with `zoom` or a transform when it overflows. Overflow scrolls
   horizontally, and the first two columns (canal, captured_at) are sticky.

## 7. Localisation caveat

v1 is English only — that is a decision, not an oversight (see `PROJECT.md` §2 and
`UX.md` §9). The cost of adding Tagalog later is bounded only if the layout avoids the four
traps now:

- No fixed-width labels, buttons, or table headers. Every text container sizes to content.
- No string concatenation in JSX (`{count} + " records"`). Even in English this breaks on
  pluralisation; use `Intl.NumberFormat` and whole sentences.
- Column widths are declared as percentages on `colgroup`, not pixels, and the table
  scrolls rather than compressing.
- The two long-text fields (note, recommendation) already wrap and clamp; a longer
  translation changes height, never layout width.

If a Tagalog dictionary is added, it follows `docs/DESIGN.md` §9: one dictionary module
(`en`, `tl`) behind `t()`, choice in a cookie, no routing framework. Safety strings
(severity words, "no target defect visible") require native-speaker review before shipping.
