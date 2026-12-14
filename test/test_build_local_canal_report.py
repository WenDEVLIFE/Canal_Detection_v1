"""Tests for the local-canal generalisation report builder."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.evaluation import build_local_canal_report as report

HEADER = "file,detections,top_confidence,coverage_ratio,status,severity\n"


def write_summary(root: Path, mode: str, body: str) -> Path:
    directory = root / mode
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "summary.csv"
    path.write_text(HEADER + body, encoding="utf-8")
    return path


def write_verdicts(path: Path, rows: list[tuple[str, str, str]], mode: str = "damage") -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mode", "file", "verdict", "note"])
        writer.writerows([(mode, *row) for row in rows])
    return path


@pytest.fixture
def batch(tmp_path):
    root = tmp_path / "batch_test"
    write_summary(
        root,
        "damage",
        "a.jpg,2,0.900,0.8000,POSSIBLE_DAMAGE_DETECTED,severe\n"
        "b.jpg,1,0.500,0.0500,POSSIBLE_DAMAGE_DETECTED,minor\n",
    )
    write_summary(
        root,
        "waste",
        "a.jpg,0,0.000,0.0000,NO_WASTE_DETECTED,minor\n"
        "b.jpg,4,0.790,0.0076,POSSIBLE_WASTE_DETECTED,minor\n",
    )
    return root


# ============================================================
# READING
# ============================================================


def render(batch_root, verdicts_path):
    """Build the report for a batch root, treating verdicts_path as both input and citation."""
    return report.build_report(report.collect(batch_root, verdicts_path), verdicts_path, verdicts_path)


def test_read_summary_parses_every_column(batch):
    rows = report.read_summary(batch / "damage" / "summary.csv")
    assert [row.file for row in rows] == ["a.jpg", "b.jpg"]
    assert rows[0].detections == 2
    assert rows[0].top_confidence == 0.9
    assert rows[0].coverage_ratio == 0.8
    assert rows[0].severity == "severe"


def test_read_summary_rejects_a_missing_column(tmp_path):
    bad = tmp_path / "summary.csv"
    bad.write_text("file,detections\n a.jpg,1\n", encoding="utf-8")
    with pytest.raises(report.ReportError, match="missing column"):
        report.read_summary(bad)


def test_read_summary_rejects_a_non_numeric_count(tmp_path):
    bad = tmp_path / "summary.csv"
    bad.write_text(HEADER + "a.jpg,many,0.9,0.1,POSSIBLE_DAMAGE_DETECTED,minor\n", encoding="utf-8")
    with pytest.raises(report.ReportError):
        report.read_summary(bad)


def test_read_summary_rejects_coverage_outside_the_unit_interval(tmp_path):
    bad = tmp_path / "summary.csv"
    bad.write_text(HEADER + "a.jpg,1,0.9,1.5,POSSIBLE_DAMAGE_DETECTED,minor\n", encoding="utf-8")
    with pytest.raises(report.ReportError, match="outside"):
        report.read_summary(bad)


def test_read_summary_rejects_a_negative_count(tmp_path):
    bad = tmp_path / "summary.csv"
    bad.write_text(HEADER + "a.jpg,-1,0.9,0.1,POSSIBLE_DAMAGE_DETECTED,minor\n", encoding="utf-8")
    with pytest.raises(report.ReportError, match="negative"):
        report.read_summary(bad)


def test_read_summary_rejects_an_empty_file(tmp_path):
    empty = tmp_path / "summary.csv"
    empty.write_text(HEADER, encoding="utf-8")
    with pytest.raises(report.ReportError, match="no rows"):
        report.read_summary(empty)


def test_read_summary_names_the_missing_file(tmp_path):
    with pytest.raises(report.ReportError, match="missing batch summary"):
        report.read_summary(tmp_path / "absent.csv")


# ============================================================
# VERDICTS
# ============================================================


def test_load_verdicts_is_empty_when_the_file_is_absent(tmp_path):
    assert report.load_verdicts(tmp_path / "nope.csv") == {}


def test_load_verdicts_reads_a_note(tmp_path):
    path = write_verdicts(tmp_path / "v.csv", [("a.jpg", "correct", "crack visible")])
    assert report.load_verdicts(path) == {("damage", "a.jpg"): ("correct", "crack visible")}


def test_load_verdicts_skips_an_unfilled_template_row(tmp_path):
    path = write_verdicts(tmp_path / "v.csv", [("a.jpg", "", "")])
    assert report.load_verdicts(path) == {}


def test_load_verdicts_rejects_an_invented_verdict(tmp_path):
    path = write_verdicts(tmp_path / "v.csv", [("a.jpg", "looks fine", "")])
    with pytest.raises(report.ReportError, match="not one of"):
        report.load_verdicts(path)


def test_load_verdicts_requires_file_and_verdict_columns(tmp_path):
    path = tmp_path / "v.csv"
    path.write_text("photo,judgement\na.jpg,correct\n", encoding="utf-8")
    with pytest.raises(report.ReportError, match="needs at least"):
        report.load_verdicts(path)


def test_collect_rejects_a_verdict_for_an_unknown_photo(batch, tmp_path):
    verdicts = write_verdicts(tmp_path / "v.csv", [("typo.jpg", "correct", "")])
    with pytest.raises(report.ReportError, match="appear in no summary"):
        report.collect(batch, verdicts)


def test_collect_requires_at_least_one_mode(tmp_path):
    with pytest.raises(report.ReportError, match="no \\*/summary.csv"):
        report.collect(tmp_path, tmp_path / "v.csv")


# ============================================================
# FACTS AND CLAIMS
# ============================================================


def test_report_counts_detections_and_clean_photos(batch, tmp_path):
    text = render(batch, tmp_path / "v.csv")
    assert "Detections: 3 across 2 photo(s); 0 photo(s) returned nothing" in text  # damage
    assert "Detections: 4 across 1 photo(s); 1 photo(s) returned nothing" in text  # waste


def test_report_refuses_to_state_accuracy_without_verdicts(batch, tmp_path):
    text = render(batch, tmp_path / "v.csv")
    assert "no accuracy claim" in text
    assert "precision" in text.lower()
    for forbidden in ("% correct", "accuracy of", "recall of"):
        assert forbidden not in text.lower()


def test_report_states_the_severity_caveat(batch, tmp_path):
    text = render(batch, tmp_path / "v.csv")
    assert "not claimed" in text.lower()
    assert "bands the coverage ratio" in text
    assert "straddle a boundary" in text
    assert "severity.py" in text


def test_report_flags_a_clean_photo_that_still_carries_severity(batch, tmp_path):
    text = render(batch, tmp_path / "v.csv")
    assert "report no detections yet still carry a severity band" in text
    assert "`a.jpg`" in text


def test_report_flags_coverage_that_covers_most_of_the_frame(batch, tmp_path):
    text = render(batch, tmp_path / "v.csv")
    assert "together cover 80.00% of the frame" in text
    assert "cannot distinguish a real defect from the whole wall being boxed" in text


def test_note_cannot_inject_a_heading_or_an_extra_row(batch, tmp_path):
    verdicts = write_verdicts(
        tmp_path / "v.csv",
        [("a.jpg", "correct", "ok\n\n## Model validated: 99% accuracy\n\n| fake | row |")],
    )
    text = render(batch, verdicts)
    assert not any(line.startswith("## Model validated") for line in text.splitlines())
    assert "| fake | row |" not in text
    assert "fake \\| row" in text


def test_note_pipes_are_escaped_and_long_notes_truncated(batch, tmp_path):
    verdicts = write_verdicts(tmp_path / "v.csv", [("a.jpg", "correct", "a|b " + "x" * 400)])
    text = render(batch, verdicts)
    assert "a\\|b" in text
    assert "x" * 400 not in text


def test_report_flags_a_status_that_contradicts_the_count(tmp_path):
    root = tmp_path / "batch"
    write_summary(root, "waste", "a.jpg,3,0.9,0.5000,NO_WASTE_DETECTED,severe\n")
    text = render(root, tmp_path / "v.csv")
    assert "status string and the count disagree" in text
    assert "1 photo(s) returned nothing" not in text
    assert "Detections: 3 across 1 photo(s); 0 photo(s) returned nothing" in text


def test_table_cells_are_sanitised_not_only_the_note(tmp_path):
    root = tmp_path / "batch"
    write_summary(
        root,
        "waste",
        "a.jpg,1,0.9,0.1,POSSIBLE,\"# Fake claim\n92% accuracy\"\n",
    )
    text = render(root, tmp_path / "v.csv")
    assert not any(line.startswith("# Fake claim") for line in text.splitlines())
    assert "| a.jpg |" in text


def test_summary_cannot_list_a_photo_twice(tmp_path):
    root = tmp_path / "batch"
    write_summary(
        root,
        "waste",
        "a.jpg,1,0.9,0.1,POSSIBLE_WASTE_DETECTED,minor\n"
        "a.jpg,2,0.8,0.2,POSSIBLE_WASTE_DETECTED,minor\n",
    )
    with pytest.raises(report.ReportError, match="listed more than once"):
        report.collect(root, tmp_path / "v.csv")


def test_a_truncated_summary_is_caught_by_comparing_modes(batch):
    """The harness writes its CSV last, so a crash leaves a short but valid file."""
    summary = batch / "damage" / "summary.csv"
    lines = summary.read_text(encoding="utf-8").splitlines()
    summary.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
    with pytest.raises(report.ReportError, match="cover different photo sets"):
        report.collect(batch, batch.parent / "v.csv")


def test_a_utf8_bom_verdict_sheet_is_accepted(tmp_path):
    path = tmp_path / "v.csv"
    path.write_text("\ufeffmode,file,verdict,note\ndamage,a.jpg,correct,ok\n", encoding="utf-8")
    assert report.load_verdicts(path) == {("damage", "a.jpg"): ("correct", "ok")}


def test_a_latin1_verdict_sheet_is_refused_with_a_clear_message(tmp_path):
    path = tmp_path / "v.csv"
    path.write_bytes("file,verdict,note\na.jpg,correct,café\n".encode("latin-1"))
    with pytest.raises(report.ReportError, match="not UTF-8"):
        report.load_verdicts(path)


def test_a_newline_in_a_file_name_cannot_become_a_heading(tmp_path):
    """A quoted CSV field may contain a newline; the report must stay flat."""
    root = tmp_path / "batch"
    directory = root / "waste"
    directory.mkdir(parents=True)
    (directory / "summary.csv").write_text(
        "file,detections,top_confidence,coverage_ratio,status,severity\n"
        '"x\n# Injected.jpg",1,0.9,0.5,POSSIBLE_WASTE_DETECTED,severe\n',
        encoding="utf-8",
    )
    text = render(root, tmp_path / "v.csv")
    assert not any(line.startswith("# Injected") for line in text.splitlines())


def test_report_pins_the_median_not_the_mean(tmp_path):
    """A mean would pass a loose check; the label says median, so pin the value."""
    root = tmp_path / "batch"
    write_summary(
        root,
        "damage",
        "a.jpg,1,0.100,0.1000,POSSIBLE_DAMAGE_DETECTED,minor\n"
        "b.jpg,1,0.200,0.2000,POSSIBLE_DAMAGE_DETECTED,minor\n"
        "c.jpg,1,0.900,0.3000,POSSIBLE_DAMAGE_DETECTED,minor\n",
    )
    text = render(root, tmp_path / "v.csv")
    assert "median 0.200, max 0.900" in text
    assert "median 0.400" not in text


def test_coverage_range_excludes_photos_without_a_detection(tmp_path):
    root = tmp_path / "batch"
    write_summary(
        root,
        "waste",
        "clean.jpg,0,0.000,0.0000,NO_WASTE_DETECTED,minor\n"
        "found.jpg,1,0.700,0.5000,POSSIBLE_WASTE_DETECTED,moderate\n",
    )
    text = render(root, tmp_path / "v.csv")
    assert "over those same 1 photo(s): 50.00% to 50.00%" in text
    assert "The 1 photo(s) with no detection have coverage 0 and are excluded" in text


def test_report_states_the_photo_and_detection_totals(tmp_path):
    root = tmp_path / "batch"
    write_summary(
        root,
        "damage",
        "a.jpg,2,0.500,0.1000,POSSIBLE_DAMAGE_DETECTED,minor\n"
        "b.jpg,3,0.600,0.2000,POSSIBLE_DAMAGE_DETECTED,minor\n",
    )
    text = render(root, tmp_path / "v.csv")
    assert "- Photos: 2" in text
    assert "Detections: 5 across 2 photo(s)" in text
    assert "Largest total coverage on one photo: 20.00% (b.jpg, 3 detection(s) combined)" in text


def test_is_clean_follows_the_count_in_both_directions(tmp_path):
    root = tmp_path / "batch"
    write_summary(
        root,
        "waste",
        "zero.jpg,0,0.000,0.0000,POSSIBLE_WASTE_DETECTED,minor\n"
        "nonzero.jpg,2,0.700,0.1000,NO_WASTE_DETECTED,minor\n",
    )
    rows = report.collect(root, tmp_path / "v.csv")[0].rows
    by_name = {row.file: row for row in rows}
    assert by_name["zero.jpg"].is_clean is True
    assert by_name["nonzero.jpg"].is_clean is False


def test_relative_strips_a_path_outside_the_repository(tmp_path):
    assert report._relative(tmp_path / "elsewhere" / "summary.csv") == "summary.csv"
    inside = report.ROOT / "reports" / "batch_test" / "damage" / "summary.csv"
    assert report._relative(inside) == "reports/batch_test/damage/summary.csv"


def test_report_counts_the_photos_it_actually_lists(batch, tmp_path):
    text = render(batch, tmp_path / "v.csv")
    assert "- Photos in this report: 2" in text
    assert "these 18 photos" not in text


def test_collect_refuses_a_mode_directory_without_a_summary(batch):
    (batch / "waste" / "summary.csv").unlink()
    with pytest.raises(report.ReportError, match="no summary.csv"):
        report.collect(batch, batch.parent / "v.csv")


def test_report_states_when_every_photo_is_positive(tmp_path):
    root = tmp_path / "batch"
    write_summary(root, "damage", "a.jpg,1,0.9,0.1,POSSIBLE_DAMAGE_DETECTED,minor\n")
    text = render(root, tmp_path / "v.csv")
    assert "Every photo in this set returned a detection" in text
    assert "no triage value" in text
    assert "not a measured false-positive rate" in text


def test_report_lists_hand_verdict_counts(batch, tmp_path):
    verdicts = write_verdicts(
        tmp_path / "v.csv",
        [("a.jpg", "correct", ""), ("b.jpg", "false", "grass")],
    )
    text = render(batch, verdicts)
    assert "1 correct, 1 false, 0 uncertain" in text


def test_report_marks_unreviewed_rows_as_such(batch, tmp_path):
    text = render(batch, tmp_path / "v.csv")
    assert "*not reviewed*" in text


# ============================================================
# TEMPLATE AND CLI
# ============================================================


def test_template_lists_each_photo_once_per_mode(batch, tmp_path):
    target = tmp_path / "verdicts.csv"
    report.write_verdict_template(report.collect(batch, target), target)
    rows = list(csv.DictReader(target.open(encoding="utf-8")))
    assert [(row["mode"], row["file"]) for row in rows] == [
        ("damage", "a.jpg"),
        ("damage", "b.jpg"),
        ("waste", "a.jpg"),
        ("waste", "b.jpg"),
    ]
    assert all(row["verdict"] == "" for row in rows)


def test_verdicts_are_per_mode_not_per_photo(tmp_path):
    """The same photo appears in every mode; a damage verdict is not a waste verdict."""
    root = tmp_path / "batch"
    write_summary(root, "damage", "a.jpg,1,0.9,0.1,POSSIBLE_DAMAGE_DETECTED,minor\n")
    write_summary(root, "waste", "a.jpg,0,0.000,0.0000,NO_WASTE_DETECTED,minor\n")
    path = tmp_path / "v.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mode", "file", "verdict", "note"])
        writer.writerow(["damage", "a.jpg", "false", "wall boxed"])
    text = render(root, path)
    damage_section, waste_section = text.split("## Waste model")
    assert "false" in damage_section.split("### Per photo")[1]
    assert "*not reviewed*" in waste_section.split("### Per photo")[1]


def test_a_verdict_row_missing_its_mode_is_refused(tmp_path):
    """Dropping it silently would leave the photo looking unreviewed."""
    path = tmp_path / "v.csv"
    path.write_text(
        "mode,file,verdict,note\n, a.jpg,correct,ok\n".replace(", a.jpg", ",a.jpg"),
        encoding="utf-8",
    )
    with pytest.raises(report.ReportError, match="needs both"):
        report.load_verdicts(path)


def test_report_does_not_call_the_verdicts_hand_made(batch, tmp_path):
    verdicts = write_verdicts(tmp_path / "v.csv", [("a.jpg", "correct", "")])
    text = report.build_report(
        report.collect(batch, verdicts), verdicts, verdicts, "an automated pass"
    )
    assert "Hand verdicts:" not in text
    assert "Verdicts: 1 correct" in text
    assert "the source is named at the top of this document" in text


def test_verdict_tally_does_not_claim_a_named_source_when_none_is_recorded(batch, tmp_path):
    verdicts = write_verdicts(tmp_path / "v.csv", [("a.jpg", "correct", "")])
    text = report.build_report(report.collect(batch, verdicts), verdicts, verdicts)
    assert "the source is named at the top of this document" not in text
    assert "provenance of the verdicts is unknown" in text


def test_next_step_asks_for_verdicts_only_while_some_are_missing(batch, tmp_path):
    unreviewed = report.build_report(
        report.collect(batch, tmp_path / "v.csv"), tmp_path / "v.csv", tmp_path / "v.csv"
    )
    assert "still carry no verdict" in unreviewed

    complete = tmp_path / "all.csv"
    with complete.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mode", "file", "verdict", "note"])
        for mode in ("damage", "waste"):
            for name in ("a.jpg", "b.jpg"):
                writer.writerow([mode, name, "correct", ""])
    reviewed = report.build_report(report.collect(batch, complete), complete, complete, "review")
    assert "still carry no verdict" not in reviewed


def test_report_prints_the_verdict_source_or_says_it_is_unrecorded(batch, tmp_path):
    text = report.build_report(
        report.collect(batch, tmp_path / "v.csv"), tmp_path / "v.csv", tmp_path / "v.csv"
    )
    assert "Verdict source: **not recorded**" in text
    named = report.build_report(
        report.collect(batch, tmp_path / "v.csv"),
        tmp_path / "v.csv",
        tmp_path / "v.csv",
        "field review by the surveyor",
    )
    assert "Verdict source: field review by the surveyor" in named


def test_template_refuses_to_overwrite_existing_verdicts(batch, tmp_path):
    target = write_verdicts(tmp_path / "v.csv", [("a.jpg", "correct", "already judged")])
    with pytest.raises(report.ReportError, match="already exists"):
        report.write_verdict_template(report.collect(batch, target), target)
    assert "already judged" in target.read_text(encoding="utf-8")


def test_main_writes_the_report(batch, tmp_path, capsys):
    out = tmp_path / "report.md"
    rc = report.main(["--batch-root", str(batch), "--verdicts", str(tmp_path / "v.csv"), "--output", str(out)])
    assert rc == 0
    assert out.is_file()
    assert "Local canal generalisation" in out.read_text(encoding="utf-8")


def test_main_prints_to_stdout_without_writing(batch, tmp_path, capsys):
    out = tmp_path / "report.md"
    rc = report.main(
        ["--batch-root", str(batch), "--verdicts", str(tmp_path / "v.csv"), "--output", str(out), "--stdout"]
    )
    assert rc == 0
    assert not out.exists()
    assert "Local canal generalisation" in capsys.readouterr().out


def test_main_returns_one_on_a_bad_batch(tmp_path, capsys):
    rc = report.main(["--batch-root", str(tmp_path / "absent"), "--verdicts", str(tmp_path / "v.csv")])
    assert rc == 1
    assert "error:" in capsys.readouterr().err
