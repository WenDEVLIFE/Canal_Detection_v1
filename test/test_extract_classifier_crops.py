"""Tests for the classifier crop extractor."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pytest
import yaml
from PIL import Image

from src.preprocessing import extract_classifier_crops as crops


def make_dataset(root: Path, boxes: dict[str, list[tuple[int, float, float, float, float]]],
                 names: list[str] | None = None, size: tuple[int, int] = (640, 480)) -> Path:
    """Build a tiny YOLO dataset in the Ultralytics layout: {split: [(cls, cx, cy, w, h)]}."""
    names = names or ["paper_bag", "tetra_pak"]
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        entries = boxes.get(split, [])
        if not entries:
            continue
        for index, row in enumerate(entries):
            name = f"{split}_photo{index}_JPG.rf.{index:08x}"
            Image.new("RGB", size, (120, 120, 120)).save(root / "images" / split / f"{name}.jpg")
            (root / "labels" / split / f"{name}.txt").write_text(
                f"{row[0]} {row[1]} {row[2]} {row[3]} {row[4]}\n", encoding="utf-8"
            )
    config = root / "data.yaml"
    config.write_text(
        yaml.safe_dump({"path": root.as_posix(), "nc": len(names), "names": names}),
        encoding="utf-8",
    )
    return config


# ============================================================
# PATHS AND CONFIG
# ============================================================


def test_resolve_root_translates_mnt_for_windows():
    assert crops._resolve_root("/mnt/c/data/x", platform="nt").as_posix() == "C:/data/x"


def test_resolve_root_translates_drive_for_posix():
    assert crops._resolve_root("C:/data/x", platform="posix").as_posix() == "/mnt/c/data/x"


def test_resolve_root_leaves_plain_paths(tmp_path):
    assert crops._resolve_root(tmp_path.as_posix(), platform="posix") == tmp_path


def test_read_dataset_returns_root_and_names(tmp_path):
    config = make_dataset(tmp_path / "ds", {})
    root, names = crops.read_dataset(config)
    assert root == (tmp_path / "ds").resolve() or root.as_posix().endswith("/ds")
    assert names == {0: "paper_bag", 1: "tetra_pak"}


def test_read_dataset_accepts_a_name_list(tmp_path):
    config = make_dataset(tmp_path / "ds", {}, names=["a", "b", "c"])
    assert crops.read_dataset(config)[1] == {0: "a", 1: "b", 2: "c"}


def test_read_dataset_requires_path_and_names(tmp_path):
    config = tmp_path / "data.yaml"
    config.write_text(yaml.safe_dump({"nc": 1}), encoding="utf-8")
    with pytest.raises(crops.ExtractionError, match="needs 'path' and 'names'"):
        crops.read_dataset(config)


def test_read_dataset_rejects_a_missing_root(tmp_path):
    config = tmp_path / "data.yaml"
    config.write_text(yaml.safe_dump({"path": (tmp_path / "absent").as_posix(), "names": ["a"]}), encoding="utf-8")
    with pytest.raises(crops.ExtractionError, match="does not exist"):
        crops.read_dataset(config)


def test_read_dataset_rejects_a_relative_path(tmp_path):
    config = tmp_path / "data.yaml"
    config.write_text(yaml.safe_dump({"path": "datasets/x", "names": ["a"]}), encoding="utf-8")
    with pytest.raises(crops.ExtractionError, match="must be absolute"):
        crops.read_dataset(config)


# ============================================================
# BOXES
# ============================================================


def test_read_boxes_parses_pixel_ready_values(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("1 0.5 0.5 0.25 0.125\n", encoding="utf-8")
    [box] = crops.read_boxes(label, 2)
    assert (box.class_id, box.x, box.y) == (1, 0.5, 0.5)
    assert box.longest_side == pytest.approx(0.25)


@pytest.mark.parametrize(
    "line, message",
    [
        ("0 0.5 0.5 0.2", "expected 5 fields"),
        ("0 0.5 0.5 0.2 0.2 0.2", "expected 5 fields"),
        ("5 0.5 0.5 0.2 0.2", "out of range"),
        ("0 0.5 0.5 0.0 0.2", "outside"),
        ("0 0.5 0.5 0.2 1.5", "outside"),
        ("0 abc 0.5 0.2 0.2", "could not convert"),
    ],
)
def test_read_boxes_rejects_malformed_lines(tmp_path, line, message):
    label = tmp_path / "a.txt"
    label.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(crops.ExtractionError, match=message):
        crops.read_boxes(label, 2)


def test_read_boxes_skips_blank_lines(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("\n0 0.5 0.5 0.2 0.2\n\n", encoding="utf-8")
    assert len(crops.read_boxes(label, 2)) == 1


# ============================================================
# WINDOW GEOMETRY
# ============================================================


def test_square_window_is_square():
    box = crops.Box(0, 0.5, 0.5, 0.2, 0.1)
    left, top, right, bottom = crops.square_window(box, 640, 480, 0.0)
    assert right - left == pytest.approx(bottom - top, abs=1)


def test_square_window_uses_the_longer_side():
    box = crops.Box(0, 0.5, 0.5, 0.1, 0.4)
    left, top, right, bottom = crops.square_window(box, 640, 640, 0.0)
    assert right - left >= 0.4 * 640 * 0.99


def test_square_window_applies_margin():
    box = crops.Box(0, 0.5, 0.5, 0.2, 0.2)
    plain = crops.square_window(box, 640, 640, 0.0)
    padded = crops.square_window(box, 640, 640, 0.5)
    assert (padded[2] - padded[0]) > (plain[2] - plain[0])


def test_square_window_stays_inside_the_image():
    for cx, cy in ((0.02, 0.02), (0.98, 0.98), (0.5, 0.01), (0.99, 0.5)):
        left, top, right, bottom = crops.square_window(crops.Box(0, cx, cy, 0.3, 0.3), 640, 480, 0.2)
        assert 0 <= left < right <= 640
        assert 0 <= top < bottom <= 480


def test_square_window_never_returns_an_empty_box():
    left, top, right, bottom = crops.square_window(crops.Box(0, 0.5, 0.5, 0.001, 0.001), 640, 640, 0.0)
    assert right > left and bottom > top


# ============================================================
# SOURCE GROUPING
# ============================================================


def test_source_photo_strips_the_roboflow_suffix():
    assert crops.source_photo_of("IMG_6380_JPG.rf.709ef34d") == "IMG_6380_JPG"


def test_source_photo_leaves_a_plain_stem_alone():
    assert crops.source_photo_of("IMG_6380") == "IMG_6380"


# ============================================================
# EXTRACTION
# ============================================================


def test_extract_keeps_boxes_at_or_above_the_floor(tmp_path):
    big = (0, 0.5, 0.5, 0.4, 0.4)  # 0.4 * 640 = 256 px
    config = make_dataset(tmp_path / "ds", {"train": [big]})
    found, rejected = crops.extract(config, tmp_path / "out", {"paper_bag"}, 128, 224, 0.15)
    assert len(found) == 1
    assert rejected == {}


def test_extract_counts_rejected_small_boxes(tmp_path):
    small = (0, 0.5, 0.5, 0.05, 0.05)  # 32 px at 640
    config = make_dataset(tmp_path / "ds", {"train": [small]})
    found, rejected = crops.extract(config, tmp_path / "out", {"paper_bag"}, 128, 224, 0.15)
    assert found == []
    assert rejected["paper_bag"] == 1


def test_extract_filters_by_requested_class(tmp_path):
    entries = [(0, 0.5, 0.5, 0.4, 0.4), (1, 0.5, 0.5, 0.4, 0.4)]
    config = make_dataset(tmp_path / "ds", {"train": entries})
    found, _ = crops.extract(config, tmp_path / "out", {"tetra_pak"}, 128, 224, 0.0)
    assert [crop.class_name for crop in found] == ["tetra_pak"]


def test_extract_rejects_an_unknown_class(tmp_path):
    config = make_dataset(tmp_path / "ds", {})
    with pytest.raises(crops.ExtractionError, match="unknown class"):
        crops.extract(config, tmp_path / "out", {"unicorn"}, 128, 224, 0.0)


def test_extract_records_provenance_and_split(tmp_path):
    config = make_dataset(tmp_path / "ds", {"val": [(0, 0.5, 0.5, 0.4, 0.4)]})
    [only] = crops.extract(config, tmp_path / "out", {"paper_bag"}, 128, 224, 0.0)[0]
    assert only.split == "val"
    assert only.source_photo.startswith("val_photo0_JPG")
    assert only.image.size == (224, 224)


def test_extract_raises_when_a_label_has_no_image(tmp_path):
    config = make_dataset(tmp_path / "ds", {})
    (tmp_path / "ds" / "labels" / "train" / "ghost.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    with pytest.raises(crops.ExtractionError, match="has no image"):
        crops.extract(config, tmp_path / "out", {"paper_bag"}, 128, 224, 0.0)


# ============================================================
# WRITERS
# ============================================================


def test_write_crops_creates_a_folder_per_class(tmp_path):
    config = make_dataset(
        tmp_path / "ds",
        {"train": [(0, 0.5, 0.5, 0.4, 0.4), (1, 0.5, 0.5, 0.4, 0.4)]},
    )
    out = tmp_path / "out"
    found, _ = crops.extract(config, out, {"paper_bag", "tetra_pak"}, 128, 224, 0.0)
    crops.write_crops(found, out)
    assert (out / "crops" / "paper_bag").is_dir()
    assert (out / "crops" / "tetra_pak").is_dir()
    assert len(list((out / "crops").glob("*/*.jpg"))) == 2


def test_write_manifest_records_every_crop(tmp_path):
    config = make_dataset(tmp_path / "ds", {"train": [(0, 0.5, 0.5, 0.4, 0.4)]})
    out = tmp_path / "out"
    found, _ = crops.extract(config, out, {"paper_bag"}, 128, 224, 0.0)
    out.mkdir(exist_ok=True)
    crops.write_manifest(found, out)
    rows = list(csv.DictReader((out / "manifest.csv").open(encoding="utf-8")))
    assert len(rows) == 1
    assert rows[0]["class"] == "paper_bag"
    assert rows[0]["split"] == "train"
    assert rows[0]["box_side_px"]
    assert rows[0]["crop"].endswith(".jpg")


def test_write_report_flags_a_class_below_the_floor(tmp_path):
    config = make_dataset(
        tmp_path / "ds",
        {"train": [(0, 0.5, 0.5, 0.4, 0.4), (0, 0.4, 0.4, 0.4, 0.4)]},
    )
    out = tmp_path / "out"
    found, rejected = crops.extract(config, out, {"paper_bag"}, 128, 224, 0.0)
    rejected["plastic_bottle"] = 232
    out.mkdir(exist_ok=True)
    unusable = crops.write_report(found, rejected, out, 128, 2)
    assert unusable == ["plastic_bottle"]
    report = (out / "extraction_report.md").read_text(encoding="utf-8")
    assert "NOT ENOUGH" in report
    assert "Read the source-photo column, not the crop count" in report


def test_write_report_accepts_a_class_that_clears_the_floor(tmp_path):
    config = make_dataset(tmp_path / "ds", {"train": [(0, 0.5, 0.5, 0.4, 0.4)]})
    out = tmp_path / "out"
    found, rejected = crops.extract(config, out, {"paper_bag"}, 128, 224, 0.0)
    out.mkdir(exist_ok=True)
    assert crops.write_report(found, rejected, out, 128, 1) == []


def test_write_contact_sheet_one_file_per_class(tmp_path):
    config = make_dataset(
        tmp_path / "ds",
        {"train": [(0, 0.5, 0.5, 0.4, 0.4), (1, 0.5, 0.5, 0.4, 0.4)]},
    )
    out = tmp_path / "out"
    found, _ = crops.extract(config, out, {"paper_bag", "tetra_pak"}, 128, 224, 0.0)
    out.mkdir(exist_ok=True)
    crops.write_contact_sheet(found, out)
    assert (out / "contact_sheet_paper_bag.jpg").is_file()
    assert (out / "contact_sheet_tetra_pak.jpg").is_file()


# ============================================================
# CLI
# ============================================================


def test_main_lists_classes(tmp_path, capsys):
    config = make_dataset(tmp_path / "ds", {})
    assert crops.main(["--data", str(config), "--list-classes"]) == 0
    assert "paper_bag" in capsys.readouterr().out


def test_main_writes_crops_and_report(tmp_path):
    config = make_dataset(tmp_path / "ds", {"train": [(0, 0.5, 0.5, 0.4, 0.4)]})
    out = tmp_path / "out"
    assert crops.main(["--data", str(config), "--output", str(out), "--min-side", "128"]) == 0
    assert (out / "manifest.csv").is_file()
    assert (out / "extraction_report.md").is_file()


def test_main_returns_one_when_nothing_is_usable(tmp_path, capsys):
    config = make_dataset(tmp_path / "ds", {"train": [(0, 0.5, 0.5, 0.02, 0.02)]})
    rc = crops.main(["--data", str(config), "--output", str(tmp_path / "out"), "--min-side", "128"])
    assert rc == 1
    assert "no usable boxes" in capsys.readouterr().err


def test_main_force_replaces_a_previous_extraction(tmp_path):
    config = make_dataset(tmp_path / "ds", {"train": [(0, 0.5, 0.5, 0.4, 0.4)]})
    out = tmp_path / "out"
    assert crops.main(["--data", str(config), "--output", str(out), "--min-side", "128"]) == 0
    stale = out / "crops" / "paper_bag" / "old_crop.jpg"
    stale.write_bytes(b"jpeg")
    assert crops.main(["--data", str(config), "--output", str(out), "--min-side", "128", "--force"]) == 0
    assert not stale.exists()


def test_prepare_output_refuses_the_dataset_root(tmp_path):
    root = tmp_path / "ds"
    make_dataset(root, {})
    with pytest.raises(crops.ExtractionError, match="overlaps the dataset"):
        crops.prepare_output(root, root, force=True)


def test_a_failed_extraction_leaves_the_previous_output_alone(tmp_path, capsys):
    """Deleting the old crops before the new run is validated would destroy both."""
    config = make_dataset(tmp_path / "ds", {"train": [(0, 0.5, 0.5, 0.4, 0.4)]})
    out = tmp_path / "out"
    assert crops.main(["--data", str(config), "--output", str(out), "--min-side", "128"]) == 0
    kept = next((out / "crops").glob("*/*.jpg"))
    rc = crops.main(
        ["--data", str(config), "--output", str(out), "--min-side", "128", "--force", "--classes", "nope"]
    )
    assert rc == 1
    assert kept.is_file(), "a rejected run must not have removed the previous crops"


def test_prepare_output_refuses_a_path_inside_the_dataset(tmp_path):
    root = tmp_path / "ds"
    make_dataset(root, {})
    with pytest.raises(crops.ExtractionError, match="overlaps the dataset"):
        crops.prepare_output(root / "crops_out", root, force=True)



def test_prepare_output_refuses_the_repository_root(tmp_path):
    other = make_dataset(tmp_path / "ds", {})
    del other
    with pytest.raises(crops.ExtractionError, match="repository root"):
        crops.prepare_output(crops.ROOT, tmp_path / "elsewhere", force=True)



def test_prepare_output_refuses_a_previous_extraction_without_force(tmp_path):
    out = tmp_path / "out"
    (out / "crops" / "paper_bag").mkdir(parents=True)
    with pytest.raises(crops.ExtractionError, match="already holds an extraction"):
        crops.prepare_output(out, tmp_path / "ds", force=False)



def test_manifest_records_the_pixel_window(tmp_path):
    config = make_dataset(tmp_path / "ds", {"train": [(0, 0.5, 0.5, 0.4, 0.4)]})
    out = tmp_path / "out"
    found, _ = crops.extract(config, out, {"paper_bag"}, 128, 224, 0.0)
    out.mkdir(exist_ok=True)
    crops.write_manifest(found, out)
    row = next(csv.DictReader((out / "manifest.csv").open(encoding="utf-8")))
    assert int(row["width"]) > 0 and int(row["height"]) > 0
    assert int(row["x"]) >= 0 and int(row["y"]) >= 0



def test_report_measures_the_verdict_on_source_photos(tmp_path):
    """60 crops from 12 photographs is not 60 samples."""
    config = make_dataset(
        tmp_path / "ds",
        {"train": [(0, 0.5, 0.5, 0.4, 0.4), (0, 0.4, 0.4, 0.4, 0.4)]},
    )
    out = tmp_path / "out"
    found, rejected = crops.extract(config, out, {"paper_bag"}, 128, 224, 0.0)
    out.mkdir(exist_ok=True)
    unusable = crops.write_report(found, rejected, out, 128, 5)
    assert unusable == ["paper_bag"]



def test_report_flags_a_source_photo_that_crosses_splits(tmp_path):
    root = tmp_path / "ds"
    config = make_dataset(root, {"train": [(0, 0.5, 0.5, 0.4, 0.4)]})
    Image.new("RGB", (640, 480), (10, 10, 10)).save(root / "images" / "val" / "train_photo0_JPG.rf.00000001.jpg")
    (root / "labels" / "val" / "train_photo0_JPG.rf.00000001.txt").write_text(
        "0 0.5 0.5 0.4 0.4\n", encoding="utf-8"
    )
    out = tmp_path / "out"
    found, rejected = crops.extract(config, out, {"paper_bag"}, 128, 224, 0.0)
    out.mkdir(exist_ok=True)
    crops.write_report(found, rejected, out, 128, 1)
    report = (out / "extraction_report.md").read_text(encoding="utf-8")
    assert "appear in more than one split" in report



def test_main_refuses_to_touch_output_that_holds_foreign_files(tmp_path, capsys):
    config = make_dataset(tmp_path / "ds", {"train": [(0, 0.5, 0.5, 0.4, 0.4)]})
    out = tmp_path / "out"
    (out / "notes").mkdir(parents=True)
    keep = out / "notes" / "mine.txt"
    keep.write_text("mine", encoding="utf-8")
    rc = crops.main(["--data", str(config), "--output", str(out), "--min-side", "128", "--force"])
    assert rc == 1
    assert "does not own" in capsys.readouterr().err
    assert keep.is_file()


def test_write_crops_places_files_under_the_given_root(tmp_path):
    config = make_dataset(tmp_path / "ds", {"train": [(0, 0.5, 0.5, 0.4, 0.4)]})
    out = tmp_path / "out"
    found, _ = crops.extract(config, out, {"paper_bag"}, 128, 224, 0.0)
    crops.write_crops(found, out)
    assert (out / "crops" / "paper_bag").is_dir()


def test_a_class_name_with_a_path_separator_is_refused(tmp_path):
    for bad in ("a/b", "..\\x", "a\\b"):
        config = make_dataset(tmp_path / f"ds_{abs(hash(bad))}", {"train": []}, names=[bad])
        with pytest.raises(crops.ExtractionError, match="not a safe folder name"):
            crops.read_dataset(config)


def test_box_side_is_measured_per_axis_on_a_non_square_image(tmp_path):
    """Using the image's larger dimension would report 0.3*800 = 240 px here."""
    config = make_dataset(
        tmp_path / "ds", {"train": [(0, 0.5, 0.5, 0.2, 0.3)]}, size=(800, 400)
    )
    found, rejected = crops.extract(config, tmp_path / "out", {"paper_bag"}, 100, 224, 0.0)
    assert found, "a 160 px box must be accepted at a 100 px floor"
    assert found[0].box_side_px == 160


def test_box_side_rejects_a_box_that_is_small_on_both_axes(tmp_path):
    config = make_dataset(
        tmp_path / "ds", {"train": [(0, 0.5, 0.5, 0.1, 0.1)]}, size=(800, 400)
    )
    found, rejected = crops.extract(config, tmp_path / "out", {"paper_bag"}, 100, 224, 0.0)
    assert not found
    assert rejected["paper_bag"] == 1


def test_verdict_counts_training_photographs_not_crops(tmp_path):
    """Crops in val only must never call a class trainable."""
    root = tmp_path / "ds"
    config = make_dataset(root, {"train": [(0, 0.5, 0.5, 0.4, 0.4)], "val": [(0, 0.4, 0.4, 0.4, 0.4)]})
    out = tmp_path / "out"
    found, rejected = crops.extract(config, out, {"paper_bag"}, 128, 224, 0.0)
    out.mkdir(exist_ok=True)
    unusable = crops.write_report(found, rejected, out, 128, 2)
    assert unusable == ["paper_bag"], "one train photo cannot clear a floor of two"


def test_class_name_that_escapes_the_output_is_refused(tmp_path):
    config = make_dataset(tmp_path / "ds", {"train": [(0, 0.5, 0.5, 0.4, 0.4)]}, names=["../evil"])
    with pytest.raises(crops.ExtractionError, match="not a safe folder name"):
        crops.read_dataset(config)


def test_empty_classes_flag_is_refused(tmp_path, capsys):
    config = make_dataset(tmp_path / "ds", {"train": [(0, 0.5, 0.5, 0.4, 0.4)]})
    rc = crops.main(["--data", str(config), "--output", str(tmp_path / "out"), "--classes"])
    assert rc == 1
    assert "no names" in capsys.readouterr().err


def test_a_failure_while_writing_keeps_the_previous_extraction(tmp_path, monkeypatch):
    """The old set is removed only after a complete replacement exists."""
    config = make_dataset(tmp_path / "ds", {"train": [(0, 0.5, 0.5, 0.4, 0.4)]})
    out = tmp_path / "out"
    assert crops.main(["--data", str(config), "--output", str(out), "--min-side", "128"]) == 0
    kept = next((out / "crops").glob("*/*.jpg"))

    def explode(*args, **kwargs):
        raise OSError("simulated write failure")

    monkeypatch.setattr(crops, "write_manifest", explode)
    rc = crops.main(["--data", str(config), "--output", str(out), "--min-side", "128", "--force"])
    assert rc == 1
    assert kept.is_file(), "a failed write must not have removed the previous crops"
