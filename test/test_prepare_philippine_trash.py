"""Tests for the TIP *Merged Trash* -> 8-class YOLO converter."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from src.preprocessing import prepare_philippine_trash as ppt

RAW_EXPORT = ppt.DEFAULT_RAW
PROCESSED = ppt.DEFAULT_OUTPUT


# ============================================================
# CLASS REMAP
# ============================================================


def test_class_remap_covers_every_source_id():
    assert set(ppt.CLASS_REMAP) == set(range(len(ppt.SOURCE_NAMES)))


def test_class_remap_folds_duplicate_tetra_classes_into_one():
    assert ppt.CLASS_REMAP[7] == ppt.CLASS_REMAP[8] == 7
    assert ppt.OUTPUT_NAMES[7] == "tetra_pak"


def test_output_has_eight_classes_not_nine():
    assert len(ppt.SOURCE_NAMES) == 9
    assert len(ppt.OUTPUT_NAMES) == 8
    assert len(set(ppt.OUTPUT_NAMES)) == 8


def test_class_ids_are_contiguous():
    assert sorted(set(ppt.CLASS_REMAP.values())) == list(range(8))


# ============================================================
# LABEL REWRITING
# ============================================================


def write_label(path: Path, rows: list[str]) -> Path:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_remap_rewrites_tetra_pak_id_to_merged_id(tmp_path):
    label = write_label(tmp_path / "a.txt", ["8 0.5 0.5 0.1 0.2", "7 0.25 0.25 0.3 0.3"])
    lines, source_counts, output_counts = ppt.remap_label_rows(label)

    assert [line.split()[0] for line in lines] == ["7", "7"]
    assert source_counts == {8: 1, 7: 1}
    assert output_counts == {7: 2}


def test_remap_pins_the_full_class_table(tmp_path):
    """Every source id must land on exactly one output id: a swap is silent otherwise."""
    rows = [f"{source} 0.5 0.5 0.2 0.2" for source in range(9)]
    label = write_label(tmp_path / "all.txt", rows)
    lines, _, output_counts = ppt.remap_label_rows(label)
    assert [int(line.split()[0]) for line in lines] == [0, 1, 2, 3, 4, 5, 6, 7, 7]
    assert output_counts == {0: 1, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 2}


def test_remap_rejects_a_box_that_rounds_to_zero(tmp_path):
    label = write_label(tmp_path / "a.txt", ["0 0.5 0.5 0.0000001 0.2"])
    with pytest.raises(ppt.ConversionError, match="degenerate"):
        ppt.remap_label_rows(label)


def test_remap_output_is_readable_by_this_module(tmp_path):
    """The written label must survive a re-read; otherwise a re-run rejects it."""
    label = write_label(tmp_path / "a.txt", ["0 0.5 0.5 0.2 0.2"])
    lines, _, _ = ppt.remap_label_rows(label)
    again = write_label(tmp_path / "b.txt", lines)
    assert ppt.remap_label_rows(again)[0] == lines


def test_remap_preserves_coordinates_to_six_places(tmp_path):
    label = write_label(tmp_path / "a.txt", ["3 0.123456789 0.987654321 0.5 0.25"])
    lines, _, _ = ppt.remap_label_rows(label)
    assert lines == ["3 0.123457 0.987654 0.500000 0.250000"]


def test_remap_leaves_low_class_ids_untouched(tmp_path):
    label = write_label(tmp_path / "a.txt", ["0 0.1 0.1 0.1 0.1", "4 0.6 0.6 0.2 0.2"])
    lines, _, _ = ppt.remap_label_rows(label)
    assert [line.split()[0] for line in lines] == ["0", "4"]


def test_remap_skips_blank_lines(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("0 0.5 0.5 0.2 0.2\n\n\n", encoding="utf-8")
    lines, _, _ = ppt.remap_label_rows(label)
    assert len(lines) == 1


@pytest.mark.parametrize(
    "row",
    [
        "0 0.5 0.5 0.2",  # only 4 fields
        "0 0.5 0.5 0.2 0.2 0.9",  # 6 fields
        "9 0.5 0.5 0.2 0.2",  # class id out of range
        "-1 0.5 0.5 0.2 0.2",  # negative class id
        "0 1.5 0.5 0.2 0.2",  # centre x > 1
        "0 0.5 -0.1 0.2 0.2",  # centre y < 0
        "0 0.5 0.5 0.0 0.2",  # zero width
        "0 0.5 0.5 0.2 1.5",  # height > 1
        "0 abc 0.5 0.2 0.2",  # non-numeric
    ],
)
def test_remap_rejects_bad_rows(tmp_path, row):
    label = write_label(tmp_path / "a.txt", [row])
    with pytest.raises(ppt.ConversionError):
        ppt.remap_label_rows(label)


# ============================================================
# SPLIT COLLECTION
# ============================================================


def build_fake_export(root: Path, boxes: dict[str, list[str]], with_yaml: bool = True) -> Path:
    """Create a minimal Roboflow-shaped export.

    Every split folder is always created (empty ones included), so a test can
    populate only the split it cares about. ``boxes`` maps split -> label rows
    for a single ``<split>_frame`` image. The export's own ``data.yaml`` is
    written too, because the converter validates it before converting anything.
    """
    from PIL import Image

    for split in ("train", "valid", "test"):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        rows = boxes.get(split)
        if rows is None:
            continue
        name = f"{split}_frame"
        Image.new("RGB", (640, 640), (90, 90, 90)).save(root / split / "images" / f"{name}.jpg")
        write_label(root / split / "labels" / f"{name}.txt", rows)
    if with_yaml:
        write_source_yaml(root, ppt.SOURCE_NAMES)
    return root


def test_collect_samples_maps_source_splits_to_output_splits(tmp_path):
    raw = build_fake_export(
        tmp_path / "raw",
        {"train": ["0 0.5 0.5 0.2 0.2"], "valid": ["1 0.5 0.5 0.2 0.2"], "test": ["2 0.5 0.5 0.2 0.2"]},
    )
    samples = ppt.collect_samples(raw)
    assert sorted(sample.split for sample in samples) == ["test", "train", "val"]


def test_collect_samples_reads_image_dimensions(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    [sample] = ppt.collect_samples(raw)
    assert (sample.width, sample.height) == (640, 640)
    assert len(sample.sha256) == 64


def test_collect_samples_rejects_image_without_label(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    (raw / "train" / "images" / "extra.jpg").write_bytes((raw / "train" / "images" / "train_frame.jpg").read_bytes())
    with pytest.raises(ppt.ConversionError, match="without label"):
        ppt.collect_samples(raw)


def test_collect_samples_rejects_label_without_image(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    write_label(raw / "train" / "labels" / "ghost.txt", ["0 0.5 0.5 0.2 0.2"])
    with pytest.raises(ppt.ConversionError, match="without image"):
        ppt.collect_samples(raw)


def test_collect_samples_rejects_duplicate_stems_across_splits(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    from PIL import Image

    for sub in ("images", "labels"):
        (raw / "valid" / sub).mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (640, 640)).save(raw / "valid" / "images" / "train_frame.jpg")
    write_label(raw / "valid" / "labels" / "train_frame.txt", ["0 0.5 0.5 0.2 0.2"])
    with pytest.raises(ppt.ConversionError, match="would leak that scene into evaluation"):
        ppt.collect_samples(raw)


def test_collect_samples_requires_all_three_split_folders(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    for split in ("valid", "test"):
        (raw / split / "images").rmdir()
        (raw / split / "labels").rmdir()
        (raw / split).rmdir()
    with pytest.raises(ppt.ConversionError, match="missing split directory"):
        ppt.collect_samples(raw)


# ============================================================
# SOURCE CLASS-NAME VALIDATION
# ============================================================


def write_source_yaml(raw: Path, names: list[str], nc: int | None = None) -> Path:
    payload = {"nc": len(names) if nc is None else nc, "names": names}
    (raw / "data.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
    return raw / "data.yaml"


def test_read_source_names_accepts_the_declared_order(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {})
    write_source_yaml(raw, ppt.SOURCE_NAMES)
    assert ppt.read_source_names(raw) == ppt.SOURCE_NAMES


def test_read_source_names_rejects_a_reordered_export(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {})
    reordered = list(reversed(ppt.SOURCE_NAMES))
    write_source_yaml(raw, reordered)
    with pytest.raises(ppt.ConversionError, match="do not match SOURCE_NAMES"):
        ppt.read_source_names(raw)


def test_read_source_names_rejects_a_renamed_class(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {})
    renamed = list(ppt.SOURCE_NAMES)
    renamed[0] = "Cardboard box"
    write_source_yaml(raw, renamed)
    with pytest.raises(ppt.ConversionError, match="do not match SOURCE_NAMES"):
        ppt.read_source_names(raw)


def test_read_source_names_rejects_a_mismatched_nc(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {})
    write_source_yaml(raw, ppt.SOURCE_NAMES, nc=10)
    with pytest.raises(ppt.ConversionError, match="nc=10"):
        ppt.read_source_names(raw)


def test_read_source_names_rejects_a_dict_keyed_from_one(tmp_path):
    """Keys 1..9 with the right order must not pass: the label ids are 0..8."""
    raw = build_fake_export(tmp_path / "raw", {})
    payload = {"nc": 9, "names": {index + 1: name for index, name in enumerate(ppt.SOURCE_NAMES)}}
    (raw / "data.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ppt.ConversionError, match="keys must be exactly"):
        ppt.read_source_names(raw)


def test_read_source_names_accepts_a_dict_of_names(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {})
    payload = {"nc": len(ppt.SOURCE_NAMES), "names": dict(enumerate(ppt.SOURCE_NAMES))}
    (raw / "data.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
    assert ppt.read_source_names(raw) == ppt.SOURCE_NAMES


def test_read_source_names_requires_the_yaml(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {}, with_yaml=False)
    with pytest.raises(ppt.ConversionError, match="missing export config"):
        ppt.read_source_names(raw)


def test_collect_samples_refuses_an_export_without_data_yaml(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]}, with_yaml=False)
    with pytest.raises(ppt.ConversionError, match="missing export config"):
        ppt.collect_samples(raw)


def test_collect_samples_rejects_a_truncated_image(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    image = raw / "train" / "images" / "train_frame.jpg"
    image.write_bytes(image.read_bytes()[: len(image.read_bytes()) // 2])
    with pytest.raises(ppt.ConversionError, match="unreadable image"):
        ppt.collect_samples(raw)


def test_collect_samples_rejects_a_case_only_name_collision(tmp_path):
    """Two names differing only by case collide once the tree reaches NTFS."""
    probe = tmp_path / "case_probe"
    probe.write_text("x", encoding="utf-8")
    if (tmp_path / "CASE_PROBE").exists():
        pytest.skip("filesystem is case-insensitive; the collision cannot be constructed here")
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    from PIL import Image

    Image.new("RGB", (640, 640)).save(raw / "train" / "images" / "TRAIN_FRAME.jpg")
    (raw / "train" / "labels" / "TRAIN_FRAME.txt").write_text("0 0.5 0.5 0.2 0.2", encoding="utf-8")
    with pytest.raises(ppt.ConversionError, match="differ only by letter case"):
        ppt.collect_samples(raw)


def test_collect_samples_rejects_two_images_sharing_a_stem(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    from PIL import Image

    Image.new("RGB", (640, 640)).save(raw / "train" / "images" / "train_frame.png")
    with pytest.raises(ppt.ConversionError, match="share the stem"):
        ppt.collect_samples(raw)


# ============================================================
# OUTPUT SAFETY
# ============================================================


def make_previous_run(out: Path) -> None:
    """Fabricate a directory that carries this converter's provenance signature."""
    (out / "images" / "train").mkdir(parents=True)
    (out / "labels" / "train").mkdir(parents=True)
    (out / "labels" / "train" / "old.txt").write_text("7 0.5 0.5 0.2 0.2", encoding="utf-8")
    ppt.write_data_yaml(out, "wsl")
    (out / "manifest.csv").write_text("filename\n", encoding="utf-8")
    (out / "conversion_report.md").write_text(
        f"{ppt.REPORT_TITLE}\n\nstale report\n", encoding="utf-8"
    )


def test_validate_output_accepts_an_absent_directory(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {})
    ppt.validate_output(tmp_path / "out", raw)


def test_validate_output_refuses_a_populated_directory_without_provenance(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {})
    out = tmp_path / "out"
    (out / "labels" / "train").mkdir(parents=True)
    (out / "labels" / "train" / "old.txt").write_text("0 0.5 0.5 0.2 0.2", encoding="utf-8")
    with pytest.raises(ppt.ConversionError, match="no provenance signature"):
        ppt.validate_output(out, raw)


def test_validate_output_refuses_a_sibling_dataset_that_shares_entry_names(tmp_path):
    """datasets/processed/waste_iwhr has images/, labels/, data.yaml and a report."""
    raw = build_fake_export(tmp_path / "raw", {})
    sibling = tmp_path / "waste_iwhr"
    (sibling / "images" / "train").mkdir(parents=True)
    (sibling / "labels" / "train").mkdir(parents=True)
    (sibling / "data.yaml").write_text("nc: 1\nnames:\n  0: floater\n", encoding="utf-8")
    (sibling / "manifest.csv").write_text("filename\n", encoding="utf-8")
    (sibling / "conversion_report.md").write_text("# IWHR floater conversion\n", encoding="utf-8")
    with pytest.raises(ppt.ConversionError, match="provenance signature"):
        ppt.validate_output(sibling, raw)


def test_validate_output_refuses_a_directory_with_foreign_entries(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {})
    out = tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(ppt.ConversionError, match="does not own"):
        ppt.validate_output(out, raw)


def test_validate_output_refuses_a_path_that_is_a_file(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {})
    out = tmp_path / "out"
    out.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ppt.ConversionError, match="not a directory"):
        ppt.validate_output(out, raw)


def test_validate_output_never_deletes_a_foreign_file(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {})
    out = tmp_path / "out"
    (out / "images" / "train").mkdir(parents=True)
    keep = out / "notes.txt"
    keep.write_text("mine", encoding="utf-8")
    with pytest.raises(ppt.ConversionError):
        ppt.validate_output(out, raw)
    assert keep.read_text(encoding="utf-8") == "mine"


def test_validate_output_refuses_the_repository_root(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {})
    repo_root = Path(__file__).resolve().parents[1]
    with pytest.raises(ppt.ConversionError):
        ppt.validate_output(repo_root, raw)
    assert (repo_root / "src").is_dir()



def test_main_replaces_a_previous_run_in_place(tmp_path, capsys):
    """End-to-end: the destructive path is exercised, not skipped."""
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    out = tmp_path / "out"
    assert ppt.main(["--raw", str(raw), "--output", str(out)]) == 0
    first = {path.name for path in out.iterdir()}
    assert ppt.main(["--raw", str(raw), "--output", str(out)]) == 1, "a populated output needs --force"
    assert ppt.main(["--raw", str(raw), "--output", str(out), "--force"]) == 0
    assert {path.name for path in out.iterdir()} == first
    leftovers = [path.name for path in tmp_path.iterdir() if "staging" in path.name or "previous" in path.name]
    assert leftovers == [], f"swap left temporary directories behind: {leftovers}"


def test_main_keeps_the_previous_dataset_when_staging_fails(tmp_path, monkeypatch):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    out = tmp_path / "out"
    assert ppt.main(["--raw", str(raw), "--output", str(out)]) == 0
    keep = out / "data.yaml"
    before = keep.read_text(encoding="utf-8")

    def explode(*args, **kwargs):
        raise OSError("simulated write failure")

    monkeypatch.setattr(ppt, "write_manifest", explode)
    assert ppt.main(["--raw", str(raw), "--output", str(out), "--force"]) == 1
    assert keep.is_file(), "the previous dataset must survive a failed staging run"
    assert keep.read_text(encoding="utf-8") == before


def test_main_restores_the_previous_dataset_when_the_swap_fails(tmp_path, monkeypatch):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    out = tmp_path / "out"
    assert ppt.main(["--raw", str(raw), "--output", str(out)]) == 0
    before = (out / "data.yaml").read_text(encoding="utf-8")

    real_rename = Path.rename

    def stubborn_rename(self, target):
        if ".staging-" in str(self):
            raise OSError("simulated swap failure")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", stubborn_rename)
    assert ppt.main(["--raw", str(raw), "--output", str(out), "--force"]) == 1
    monkeypatch.undo()
    assert out.is_dir()
    assert (out / "data.yaml").read_text(encoding="utf-8") == before
    assert sorted(path.name for path in out.iterdir()) == [
        "conversion_report.md",
        "data.yaml",
        "images",
        "labels",
        "manifest.csv",
    ]


def test_validate_output_refuses_to_write_inside_the_export(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {})
    with pytest.raises(ppt.ConversionError, match="read-only export"):
        ppt.validate_output(raw / "nested", raw)


def test_validate_output_refuses_the_export_root_itself(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {})
    with pytest.raises(ppt.ConversionError, match="read-only export"):
        ppt.validate_output(raw, raw)


def test_validate_output_refuses_an_output_that_contains_the_export(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {})
    with pytest.raises(ppt.ConversionError, match="ancestor"):
        ppt.validate_output(tmp_path, raw)


def test_provenance_signals_reports_the_partial_state(tmp_path):
    out = tmp_path / "out"
    make_previous_run(out)
    (out / "conversion_report.md").unlink()
    assert ppt.provenance_signals(out) == {"names"}
    assert not ppt.has_provenance(out)


def test_validate_output_accepts_an_interrupted_run(tmp_path):
    """A partial run must be replaceable, or every interrupt needs manual cleanup."""
    out = tmp_path / "out"
    make_previous_run(out)
    (out / "conversion_report.md").unlink()
    ppt.validate_output(out, build_fake_export(tmp_path / "raw", {}))


def test_validate_output_refuses_an_output_under_a_regular_file(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {})
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(ppt.ConversionError, match="not a directory"):
        ppt.validate_output(blocker / "out", raw)


def test_probe_writable_refuses_a_read_only_output_root(tmp_path):
    if os.name == "nt":
        pytest.skip("os.access does not report directory write permission on Windows")
    raw = build_fake_export(tmp_path / "raw", {})
    out = tmp_path / "out"
    make_previous_run(out)
    out.chmod(0o555)
    try:
        ppt.validate_output(out, raw)
        with pytest.raises(ppt.ConversionError, match="cannot write to"):
            ppt.probe_writable(out)
    finally:
        out.chmod(0o755)


def test_validate_output_refuses_a_foreign_report_with_our_class_names(tmp_path):
    """A contradicting file is not 'our partial run': it is someone else's output."""
    raw = build_fake_export(tmp_path / "raw", {})
    out = tmp_path / "out"
    (out / "images").mkdir(parents=True)
    ppt.write_data_yaml(out, "windows")
    (out / "conversion_report.md").write_text("# Some other dataset\n", encoding="utf-8")
    with pytest.raises(ppt.ConversionError, match="does not belong to this converter"):
        ppt.validate_output(out, raw)


def test_validate_output_is_pure(tmp_path):
    out = tmp_path / "out"
    make_previous_run(out)
    snapshot = sorted(p.name for p in (out / "labels" / "train").iterdir())
    ppt.validate_output(out, build_fake_export(tmp_path / "raw", {}))
    assert sorted(p.name for p in (out / "labels" / "train").iterdir()) == snapshot


def test_check_mode_refuses_a_previous_run_without_force(tmp_path, capsys, caplog):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    out = tmp_path / "out"
    make_previous_run(out)
    rc = ppt.main(["--raw", str(raw), "--output", str(out), "--check"])
    assert rc == 1
    assert "already holds a dataset" in caplog.text
    assert "nothing written" not in capsys.readouterr().out


def test_check_mode_honours_force_on_a_populated_output(tmp_path, capsys):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    out = tmp_path / "out"
    make_previous_run(out)
    rc = ppt.main(["--raw", str(raw), "--output", str(out), "--check", "--force"])
    assert rc == 0
    assert "nothing written" in capsys.readouterr().out
    assert (out / "data.yaml").is_file(), "--check must not delete anything"


def test_check_mode_reports_a_file_as_the_output(tmp_path, capsys, caplog):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    out = tmp_path / "out"
    out.write_text("x", encoding="utf-8")
    rc = ppt.main(["--raw", str(raw), "--output", str(out), "--check"])
    assert rc == 1
    assert "not a directory" in caplog.text
    assert "nothing written" not in capsys.readouterr().out


def test_documented_force_rerun_is_accepted_by_check_mode():
    """The documented re-run is `--force`; --check must agree with the real run."""
    if not ppt.DEFAULT_RAW.is_dir():
        pytest.skip("TIP Merged Trash export not downloaded")
    assert ppt.main(["--check", "--force"]) == 0


def test_check_mode_exits_zero_when_a_real_run_would_be_accepted(tmp_path, capsys):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    write_source_yaml(raw, ppt.SOURCE_NAMES)
    rc = ppt.main(["--raw", str(raw), "--output", str(tmp_path / "out"), "--check"])
    assert rc == 0
    assert "nothing written" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


# ============================================================
# DATASET PATH
# ============================================================


def test_translate_from_wsl_converts_a_mnt_path():
    assert ppt.translate_from_wsl("/mnt/c/Users/x/dataset") == "C:/Users/x/dataset"


def test_translate_to_wsl_converts_a_drive_letter_path():
    assert ppt.translate_to_wsl("C:/Users/x/datasets/processed/philippine_trash") == (
        "/mnt/c/Users/x/datasets/processed/philippine_trash"
    )


def test_translate_to_wsl_lowercases_the_drive():
    assert ppt.translate_to_wsl("D:/data") == "/mnt/d/data"


def test_translate_to_wsl_leaves_a_posix_path_alone():
    assert ppt.translate_to_wsl("/tmp/pytest-0/out") == "/tmp/pytest-0/out"


def test_resolve_dataset_path_windows_keeps_the_runtime_notation(tmp_path):
    path = ppt.resolve_dataset_path(tmp_path, "windows")
    assert path == tmp_path.resolve().as_posix()


def test_resolve_dataset_path_windows_converts_back_from_mnt():
    """Under WSL the resolved path is /mnt/c/..., so windows must translate back."""
    resolved = ppt.resolve_dataset_path(ppt.DEFAULT_OUTPUT, "windows")
    assert not resolved.startswith("/mnt/")
    assert resolved[1:3] == ":/"


def test_resolve_dataset_path_wsl_is_absolute_on_every_platform(tmp_path):
    path = ppt.resolve_dataset_path(tmp_path, "wsl")
    assert path.startswith("/")


def test_resolve_dataset_path_rejects_unknown_style(tmp_path):
    with pytest.raises(ppt.ConversionError):
        ppt.resolve_dataset_path(tmp_path, "linux")


# ============================================================
# REPORT CONTENT
# ============================================================


def test_report_declares_domain_mismatch_and_crop_scale(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    samples = ppt.collect_samples(raw)
    out = tmp_path / "out"
    out.mkdir()
    ppt.write_report(samples, out, raw)
    report = (out / "conversion_report.md").read_text(encoding="utf-8")
    assert "Domain mismatch" in report
    assert "no water" in report
    assert "Crop scale" in report


def test_write_tree_copies_bytes_verbatim(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    samples = ppt.collect_samples(raw)
    out = tmp_path / "out"
    out.mkdir()
    ppt.write_tree(samples, out)
    written = out / "images" / "train" / "train_frame.jpg"
    assert written.read_bytes() == (raw / "train" / "images" / "train_frame.jpg").read_bytes()
    assert (out / "labels" / "train" / "train_frame.txt").read_text(encoding="utf-8").strip() == (
        "0 0.500000 0.500000 0.200000 0.200000"
    )


def test_write_manifest_records_the_source_digest(tmp_path):
    import csv as csv_module

    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    samples = ppt.collect_samples(raw)
    out = tmp_path / "out"
    out.mkdir()
    ppt.write_manifest(samples, out)
    with (out / "manifest.csv").open(encoding="utf-8") as handle:
        rows = list(csv_module.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["sha256"] == samples[0].sha256
    assert rows[0]["split"] == "train"
    assert rows[0]["box_count"] == "1"


def test_median_handles_odd_even_and_single_values():
    assert ppt._median([3.0]) == 3.0
    assert ppt._median([1.0, 3.0, 2.0]) == 2.0
    assert ppt._median([1.0, 2.0, 3.0, 4.0]) == 2.5


def test_describe_sizes_uses_the_longest_box_side(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.1 0.4"]})
    samples = ppt.collect_samples(raw)
    rows, too_small = ppt._describe_sizes(samples)
    # 0.4 * 640 = 256 px on the longest side, so this class is not small
    assert any("256 px" in row for row in rows)
    assert too_small == []


def test_report_does_not_count_background_images_as_scenes(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    from PIL import Image

    Image.new("RGB", (640, 640), (40, 40, 40)).save(raw / "train" / "images" / "empty_frame.jpg")
    (raw / "train" / "labels" / "empty_frame.txt").write_text("", encoding="utf-8")
    samples = ppt.collect_samples(raw)
    out = tmp_path / "out"
    out.mkdir()
    ppt.write_report(samples, out, raw)
    report = (out / "conversion_report.md").read_text(encoding="utf-8")
    assert "1 wide scenes" not in report
    assert "0 wide scenes" in report
    assert "background-only" in report


def test_data_yaml_records_the_target_root_not_the_staging_dir(tmp_path):
    staging = tmp_path / ".out.staging-x"
    final = tmp_path / "out"
    staging.mkdir()
    ppt.write_data_yaml(staging, "wsl", target_root=final)
    cfg = yaml.safe_load((staging / "data.yaml").read_text(encoding="utf-8"))
    assert cfg["path"].endswith("/out")
    assert "staging" not in cfg["path"]


def test_report_records_the_target_root_not_the_staging_dir(tmp_path):
    raw = build_fake_export(tmp_path / "raw", {"train": ["0 0.5 0.5 0.2 0.2"]})
    samples = ppt.collect_samples(raw)
    staging = tmp_path / ".out.staging-x"
    staging.mkdir()
    ppt.write_report(samples, staging, raw, target_root=tmp_path / "out")
    report = (staging / "conversion_report.md").read_text(encoding="utf-8")
    assert "staging" not in report
    assert "- Output: `" in report


def test_data_yaml_declares_nc_8_with_lowercase_names(tmp_path):
    ppt.write_data_yaml(tmp_path, "wsl")
    cfg = yaml.safe_load((tmp_path / "data.yaml").read_text(encoding="utf-8"))
    assert cfg["nc"] == 8
    assert cfg["names"][7] == "tetra_pak"
    assert cfg["path"].startswith("/mnt/") or cfg["path"].startswith("/")


# ============================================================
# REAL EXPORT (integration, skipped when the download is absent)
# ============================================================


needs_raw = pytest.mark.skipif(not RAW_EXPORT.is_dir(), reason="TIP Merged Trash export not downloaded")


@pytest.fixture(scope="module")
def real_samples():
    """Parse the real export once: it hashes 712 images, so do not repeat it per test."""
    return ppt.collect_samples(RAW_EXPORT)


@needs_raw
def test_real_export_has_712_images_and_2217_boxes(real_samples):
    assert len(real_samples) == 712
    assert sum(sample.box_count for sample in real_samples) == 2217


@needs_raw
def test_real_export_merges_487_tetra_boxes(real_samples):
    tetra = sum(sample.output_classes[7] for sample in real_samples)
    assert tetra == 487


@needs_raw
def test_real_export_has_no_orphan_class_8_after_remap(real_samples):
    assert 8 not in {int(line.split()[0]) for sample in real_samples for line in sample.lines}


@needs_raw
def test_processed_copy_matches_raw_box_count(real_samples):
    if not (PROCESSED / "data.yaml").is_file():
        pytest.skip("processed dataset not materialised")
    raw_total = sum(sample.box_count for sample in real_samples)
    processed_total = 0
    for split in ("train", "val", "test"):
        for label in (PROCESSED / "labels" / split).glob("*.txt"):
            processed_total += len([line for line in label.read_text(encoding="utf-8").splitlines() if line.strip()])
    assert processed_total == raw_total
