"""Build the local-canal generalisation report from the batch-run CSVs.

The batch harness writes one `summary.csv` per scanning mode; this turns those
into `reports/local_canal_generalization.md`. The report is generated rather than
hand-typed so the numbers cannot drift from the run that produced them.

Two things this deliberately does NOT do, because the data does not support them:

- it never computes precision, recall or any correctness percentage. Those need
  ground-truth annotations, which the 18 field photos do not have. The verdict
  column is filled by a human and is reported as counts of reviewed photos, never
  as a rate.
- it never presents the `severity` column as damage severity. That column is a
  banding of frame-coverage ratio, so it measures how much of the photo the boxes
  cover. The report states this next to the table instead of quietly relying on it.

Usage:

    python -m src.evaluation.build_local_canal_report
    python -m src.evaluation.build_local_canal_report --verdicts reports/verdicts.csv
    python -m src.evaluation.build_local_canal_report --stdout
"""

from __future__ import annotations

import argparse
import csv
import io
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

from src.assessment.severity import COVERAGE_MARGIN, MINOR_MAX_RATIO, MODERATE_MAX_RATIO

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BATCH_ROOT = ROOT / "reports" / "batch_test"
DEFAULT_OUTPUT = ROOT / "reports" / "local_canal_generalization.md"
DEFAULT_VERDICTS = ROOT / "reports" / "local_canal_verdicts.csv"

SUMMARY_COLUMNS = (
    "file",
    "detections",
    "top_confidence",
    "coverage_ratio",
    "status",
    "severity",
)
#: Statuses that mean "the model found nothing". A severity beside one of these
#: is a reporting defect: the severity of nothing is not "minor".
CLEAN_STATUSES = {"NO_WASTE_DETECTED", "NO_DAMAGE_DETECTED", "CLEAN"}
VERDICTS = ("correct", "false", "uncertain")
UNREVIEWED = "not reviewed"


class ReportError(RuntimeError):
    """Raised when the batch output cannot be turned into an honest report."""


@dataclass
class Row:
    """One photo's result from the batch harness, plus a human verdict if present."""

    file: str
    detections: int
    top_confidence: float
    coverage_ratio: float
    status: str
    severity: str
    verdict: str = UNREVIEWED
    note: str = ""

    @property
    def is_clean(self) -> bool:
        """True only when the harness found nothing.

        Derived from the count alone. Trusting the status string as well would let
        a row that says `NO_WASTE_DETECTED` with 3 detections be counted both as
        detected and as clean, and the report would then print a claim that
        contradicts its own table.
        """
        return self.detections == 0


@dataclass
class ModeResult:
    """Everything one scanning mode produced."""

    mode: str
    source: Path
    rows: list[Row] = field(default_factory=list)

    @property
    def detected(self) -> list[Row]:
        return [row for row in self.rows if row.detections > 0]

    @property
    def clean(self) -> list[Row]:
        return [row for row in self.rows if row.is_clean]

    @property
    def total_detections(self) -> int:
        return sum(row.detections for row in self.rows)


def _read_text(path: Path) -> str:
    """Read a CSV as text, tolerating a UTF-8 BOM and refusing other encodings.

    Decoding the whole file up front rather than streaming a handle: a lazy
    decode would surface a legacy-encoded byte from the middle of the file as a
    raw UnicodeDecodeError inside the row loop, far from this message.
    """
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ReportError(
            f"{path}: not UTF-8 (byte 0x{exc.object[exc.start]:02x} at offset {exc.start}). "
            "Re-save it as UTF-8. A spreadsheet's 'CSV UTF-8' export is fine; a legacy "
            "Windows-1252 export is not."
        ) from exc
    except OSError as exc:
        raise ReportError(f"{path}: {exc}") from exc


def read_summary(path: Path) -> list[Row]:
    """Parse a batch `summary.csv`, rejecting columns this report would misread."""
    if not path.is_file():
        raise ReportError(f"missing batch summary: {path}")
    reader = csv.DictReader(io.StringIO(_read_text(path)))
    missing = [name for name in SUMMARY_COLUMNS if name not in (reader.fieldnames or [])]
    if missing:
        raise ReportError(f"{path}: missing column(s) {missing}")
    rows: list[Row] = []
    seen: set[tuple[str, str]] = set()
    for lineno, raw in enumerate(reader, start=2):
        try:
            row = Row(
                file=raw["file"].strip(),
                detections=int(raw["detections"]),
                top_confidence=float(raw["top_confidence"]),
                coverage_ratio=float(raw["coverage_ratio"]),
                status=raw["status"].strip(),
                severity=raw["severity"].strip(),
            )
        except (TypeError, ValueError) as exc:
            raise ReportError(f"{path}:{lineno}: {exc}") from exc
        if not row.file:
            raise ReportError(f"{path}:{lineno}: empty file name")
        if row.file in seen:
            raise ReportError(
                f"{path}:{lineno}: {row.file!r} listed more than once; the totals would "
                "double-count it"
            )
        seen.add(row.file)
        if row.detections < 0:
            raise ReportError(f"{path}:{lineno}: negative detection count")
        if not 0.0 <= row.coverage_ratio <= 1.0:
            raise ReportError(f"{path}:{lineno}: coverage_ratio outside [0,1]")
        rows.append(row)
    if not rows:
        raise ReportError(f"{path}: no rows")
    return rows


def load_verdicts(path: Path) -> dict[tuple[str, str], tuple[str, str]]:
    """Read the human verdict file, keyed by (mode, file).

    The key must include the mode: the same photo appears in every scanning mode,
    and a clean verdict for damage says nothing about whether the waste mode found
    trash in it.
    """
    if not path.is_file():
        return {}
    verdicts: dict[tuple[str, str], tuple[str, str]] = {}
    reader = csv.DictReader(io.StringIO(_read_text(path)))
    fields = reader.fieldnames or []
    if not {"mode", "file", "verdict"} <= set(fields):
        raise ReportError(f"{path}: needs at least 'mode', 'file' and 'verdict' columns")
    for lineno, raw in enumerate(reader, start=2):
        mode = (raw.get("mode") or "").strip()
        name = (raw.get("file") or "").strip()
        verdict = (raw.get("verdict") or "").strip().lower()
        note = (raw.get("note") or "").strip()
        if not verdict:
            # An unfilled template row is simply not reviewed yet.
            continue
        if not mode or not name:
            raise ReportError(
                f"{path}:{lineno}: a verdict needs both 'mode' and 'file'; "
                f"got mode={mode!r} file={name!r}. Dropping it silently would mark the photo "
                "as unreviewed without saying so."
            )
        if verdict not in VERDICTS:
            raise ReportError(
                f"{path}:{lineno}: verdict {verdict!r} is not one of {list(VERDICTS)}"
            )
        verdicts[(mode, name)] = (verdict, note)
    return verdicts


def write_verdict_template(results: list[ModeResult], path: Path) -> None:
    """Write a fill-in verdicts sheet listing every photo, once."""
    if path.exists():
        raise ReportError(f"{path} already exists; fill it rather than regenerating it")
    seen: set[tuple[str, str]] = set()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mode", "file", "verdict", "note"])
        for result in results:
            for row in result.rows:
                key = (result.mode, row.file)
                if key in seen:
                    continue
                seen.add(key)
                writer.writerow([result.mode, row.file, "", ""])
    print(f"wrote {path} ({len(seen)} rows) - fill 'verdict' with correct, false or uncertain")


def collect(batch_root: Path, verdicts_path: Path) -> list[ModeResult]:
    """Load every mode the batch run produced and merge in any verdicts.

    A mode directory without a `summary.csv` is an error, not a silent omission:
    the harness writes its CSV only at the very end, so a crash leaves exactly
    that shape, and a report that quietly drops the mode reads as a complete run.
    """
    verdicts = load_verdicts(verdicts_path)
    results: list[ModeResult] = []
    for summary in sorted(batch_root.glob("*/summary.csv")):
        mode = summary.parent.name
        rows = read_summary(summary)
        for row in rows:
            row.verdict, row.note = verdicts.get((mode, row.file), (UNREVIEWED, ""))
        results.append(ModeResult(mode=mode, source=summary, rows=rows))
    if not results:
        raise ReportError(f"no */summary.csv found under {batch_root}")
    incomplete = sorted(
        directory.name
        for directory in batch_root.iterdir()
        if directory.is_dir() and not (directory / "summary.csv").is_file()
    )
    if incomplete:
        raise ReportError(
            f"{batch_root}: mode director{'y' if len(incomplete) == 1 else 'ies'} "
            f"{incomplete} ha{'s' if len(incomplete) == 1 else 've'} no summary.csv. The batch "
            "run most likely did not finish; a report built without those modes would read as a "
            "complete run."
        )
    pairs = {(result.mode, row.file) for result in results for row in result.rows}
    unknown = sorted(set(verdicts) - pairs)
    if unknown:
        raise ReportError(
            f"{verdicts_path}: verdict names that appear in no summary: {unknown}. "
            "A typo here would silently drop a human judgement."
        )
    # The harness writes its CSV last, so a crash during that write leaves a file
    # that parses and is simply short. Comparing the photo sets across modes is the
    # only cheap way to notice: the same sweep should have covered the same photos.
    sets = {result.mode: {row.file for row in result.rows} for result in results}
    reference = max(sets.values(), key=len)
    short = {mode: sorted(reference - files) for mode, files in sets.items() if files != reference}
    if short:
        detail = "; ".join(f"{mode} is missing {missing}" for mode, missing in short.items())
        raise ReportError(
            f"{batch_root}: modes cover different photo sets, so at least one run is "
            f"incomplete ({detail}). A truncated summary.csv parses cleanly and would "
            "otherwise produce a confident, short report."
        )
    return results


def _relative(path: Path) -> str:
    """Return the path relative to the repository, so the committed report is portable."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _facts(result: ModeResult, verdict_source: str = "") -> list[str]:
    """Return the sentences this data can support, and no others."""
    detected = result.detected
    lines = [
        f"- Photos: {len(result.rows)}",
        f"- Detections: {result.total_detections} across {len(detected)} photo(s); "
        f"{len(result.clean)} photo(s) returned nothing",
    ]
    if detected:
        confidences = [row.top_confidence for row in detected]
        coverages = [row.coverage_ratio for row in detected]
        lines.append(
            f"- Top confidence, over the {len(detected)} photo(s) with a detection: "
            f"median {statistics.median(confidences):.3f}, max {max(confidences):.3f}"
        )
        lines.append(
            f"- Total box coverage of the frame, over those same {len(detected)} photo(s): "
            f"{_pct(min(coverages))} to {_pct(max(coverages))}. The "
            f"{len(result.clean)} photo(s) with no detection have coverage 0 and are excluded "
            "from that range, as the table shows."
        )
        widest = max(detected, key=lambda row: row.coverage_ratio)
        lines.append(
            f"- Largest total coverage on one photo: {_pct(widest.coverage_ratio)} "
            f"({_cell(widest.file, 80)}, {widest.detections} detection(s) combined)"
        )
    if len(detected) == len(result.rows):
        lines.append(
            "- **Every photo in this set returned a detection.** Within these "
            f"{len(result.rows)} photos the model did not separate affected from unaffected "
            "surfaces, so a positive result here carries no triage value. That is a statement "
            "about this sample, not a measured false-positive rate."
        )
    reviewed = [row for row in result.rows if row.verdict != UNREVIEWED]
    if reviewed:
        tally = {verdict: sum(1 for row in reviewed if row.verdict == verdict) for verdict in VERDICTS}
        lines.append(
            f"- Verdicts: {tally['correct']} correct, {tally['false']} false, "
            f"{tally['uncertain']} uncertain ({len(reviewed)} of {len(result.rows)} photos "
            "reviewed"
            + ("; the source is named at the top of this document)" if verdict_source else ")")
        )
    else:
        lines.append(
            "- Verdicts: none recorded. The detection counts above are not "
            "correctness: without a verdict per photo this report makes no accuracy claim."
        )
    return lines


def _anomalies(result: ModeResult) -> list[str]:
    """Flag rows whose labels contradict each other, rather than hiding them."""
    notes: list[str] = []

    worthless_severity = [
        row for row in result.rows if row.is_clean and row.severity in {"minor", "moderate", "severe"}
    ]
    if worthless_severity:
        names = ", ".join(f"`{_cell(row.file, 80)}`" for row in worthless_severity)
        notes.append(
            f"- {len(worthless_severity)} photo(s) report no detections yet still carry a "
            f"severity band: {names}. `severity.py` bands the coverage ratio, and a coverage of "
            "zero falls in the lowest band, so `minor` here means *nothing was found*. A UI that "
            "renders it will report a clean canal as a minor problem."
        )

    oversized = [row for row in result.rows if row.coverage_ratio > MODERATE_MAX_RATIO]
    for row in oversized:
        notes.append(
            f"- `{_cell(row.file, 80)}`: {row.detections} box(es) together cover "
            f"{_pct(row.coverage_ratio)} of the frame. On a close-up of a canal wall that "
            "usually means the boxes follow the surface rather than pick out a defect, so this "
            "column cannot distinguish a real defect from the whole wall being boxed."
        )

    contradicted = [
        row for row in result.rows if row.detections > 0 and row.status in CLEAN_STATUSES
    ]
    for row in contradicted:
        notes.append(
            f"- `{_cell(row.file, 80)}`: status `{_cell(row.status, 60)}` but {row.detections} detection(s). The status "
            "string and the count disagree; the count is used here and the mismatch is reported "
            "rather than hidden."
        )

    posited = [row for row in result.rows if row.severity == "inconclusive" and row.detections > 0]
    if posited:
        names = ", ".join(f"`{_cell(row.file, 80)}`" for row in posited)
        notes.append(
            f"- {len(posited)} photo(s) land in `inconclusive`: {names}. That means the coverage "
            f"ratio sits within the +/-{COVERAGE_MARGIN:.2f} band margin, not that the finding "
            "itself is doubtful. Do not read it as uncertainty about the damage."
        )
    return notes


def _cell(text: str, limit: int = 200) -> str:
    """Make a human note safe to place in a markdown table cell.

    The note comes from a file a person edits, so it is untrusted: a newline or a
    pipe would break out of the table, and a line starting with `#` would become a
    heading in a document whose whole purpose is to refuse accuracy claims.
    """
    flat = " ".join(text.split())
    flat = flat.replace("|", "\\|").replace("`", "'")
    if len(flat) > limit:
        flat = flat[: limit - 1].rstrip() + "…"
    return flat


def _table(result: ModeResult) -> list[str]:
    lines = [
        "| photo | detections | top conf | coverage | status | severity | verdict | note |",
        "|---|---:|---:|---:|---|---|---|---|",
    ]
    for row in result.rows:
        verdict = row.verdict if row.verdict != UNREVIEWED else f"*{UNREVIEWED}*"
        lines.append(
            f"| {_cell(row.file, 80)} | {row.detections} | {row.top_confidence:.3f} | "
            f"{row.coverage_ratio:.4f} | {_cell(row.status, 60)} | {_cell(row.severity, 20)} | "
            f"{verdict} | {_cell(row.note)} |"
        )
    return lines


def build_report(
    results: list[ModeResult],
    verdicts_path: Path,
    verdicts_input: Path,
    verdict_source: str = "",
) -> str:
    """Render the whole markdown document.

    ``verdict_source`` names who assigned the verdicts. It is printed rather than
    assumed, because a verdict sheet filled by a script or by someone who never
    saw the photo is not the same evidence as a field reviewer's.
    """
    photo_count = len({row.file for result in results for row in result.rows})
    lines = [
        "# Local canal generalisation — Davao City field photos",
        "",
        "Generated by `python -m src.evaluation.build_local_canal_report`. Edit the batch run,",
        "not this file: the tables and counts are derived from the harness output, which is",
        "machine-local and not committed. The numbers are reproduced here so the document stands",
        "on its own; regenerate only when the batch is re-run.",
        "",
        f"- Batch root: `{_relative(results[0].source.parent.parent)}`",
        f"- Verdict sheet: `{_relative(verdicts_path)}`"
        + ("" if verdicts_input.is_file() else " (absent — no verdicts recorded)"),
        f"- Verdict source: {verdict_source or '**not recorded** — provenance of the verdicts is unknown'}",
        f"- Photos in this report: {photo_count}",
        "- Provenance of the claim that these photos are held out: they appear in no dataset",
        "  manifest in this repository (`datasets/processed/*/manifest.csv` covers only the",
        "  public training sources), and the batch run used the promoted checkpoints without",
        "  any fine-tuning on them. That is the evidence available; it is an audit of the",
        "  repository, not a signed statement from whoever ran the batch.",
        "",
        "## What this document can and cannot claim",
        "",
        "**Can:** detection counts per photo, confidence per photo, and total box coverage per",
        "photo — that is, how much of the frame the boxes cover between them.",
        "",
        "**Cannot:** precision, recall, accuracy or any correctness percentage. Those require",
        "ground-truth annotations for these photos, which do not exist. The photos are not known",
        "to be clean or affected; the verdicts record a reviewer's judgement from the annotated",
        "output, and who made that judgement is stated above. A count of verdicts is not a rate —",
        "a handful of photos is a sample of behaviour, not a benchmark.",
        "",
        "**Also not claimed:** that `severity` is damage severity. `src/assessment/severity.py`",
        f"bands the coverage ratio: below {MINOR_MAX_RATIO:.2f} minor, up to "
        f"{MODERATE_MAX_RATIO:.2f} moderate, above that severe — but the band is only named when",
        f"the ratio and both of its bounds (ratio +/- {COVERAGE_MARGIN:.2f}) fall in the same band.",
        "When they straddle a boundary the result is `inconclusive`. So this column describes box",
        "coverage and its proximity to a threshold, not the severity of any defect, and no",
        "coverage ratio certifies structural safety.",
        "",
    ]
    for result in results:
        lines += [
            f"## {result.mode.capitalize()} model",
            "",
            f"Source: `{_relative(result.source)}`",
            "",
            "### Findings",
            "",
        ]
        lines += _facts(result, verdict_source)
        lines += ["", "### Per photo", ""]
        lines += _table(result)
        anomalies = _anomalies(result)
        lines += ["", "### Labelling observations", ""]
        lines += anomalies or ["- None."]
        lines += [""]
    unreviewed = [
        row.file for result in results for row in result.rows if row.verdict == UNREVIEWED
    ]
    lines += ["## Next step", ""]
    if unreviewed:
        lines += [
            f"{len(unreviewed)} photo(s) still carry no verdict. Fill them in the verdict file",
            "and re-run this script; until then the verdict tallies describe only the photos",
            "that were reviewed.",
            "",
        ]
    lines += [
        "Re-run the batch with the crop selection enabled as well, and record it as a separate",
        "mode: the difference between the uncropped and cropped columns is the domain-gap",
        "measurement, and it is the finding worth carrying into the app's wording.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the local-canal generalisation report from batch CSVs."
    )
    parser.add_argument("--batch-root", type=Path, default=DEFAULT_BATCH_ROOT)
    parser.add_argument("--verdicts", type=Path, default=DEFAULT_VERDICTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--verdict-source",
        default="",
        help="who assigned the verdicts, printed in the report (e.g. 'field review by J. Cruz')",
    )
    parser.add_argument("--stdout", action="store_true", help="print the report instead of writing it")
    parser.add_argument(
        "--emit-verdict-template",
        action="store_true",
        help="write a blank verdicts sheet for the photos and exit",
    )
    args = parser.parse_args(argv)

    try:
        results = collect(args.batch_root, args.verdicts)
        if args.emit_verdict_template:
            write_verdict_template(results, args.verdicts)
            return 0
        report = build_report(results, args.verdicts, args.verdicts, args.verdict_source)
    except ReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.stdout:
        print(report)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
