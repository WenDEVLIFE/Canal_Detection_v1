"""Audit raw datasets and materialize leakage-aware processed splits.

The raw archives are never modified. The command writes audit reports, manifests,
and copied YOLO datasets under ``reports/`` and ``datasets/processed/``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "datasets" / "raw"
PROCESSED = ROOT / "datasets" / "processed"
REPORTS = ROOT / "reports"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash(path: Path) -> int:
    with Image.open(path) as image:
        image = image.convert("L").resize((9, 8))
        pixels = list(image.getdata())
    value = 0
    for row in range(8):
        for column in range(8):
            value = (value << 1) | int(pixels[row * 9 + column] > pixels[row * 9 + column + 1])
    return value


def hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def validate_yolo(label_path: Path, class_ids: set[int]) -> tuple[Counter, list[str]]:
    classes: Counter = Counter()
    errors: list[str] = []
    text = label_path.read_text(errors="replace").strip()
    if not text:
        return classes, errors
    for line_number, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{label_path}: line {line_number}: expected 5 fields")
            continue
        try:
            class_id = int(parts[0])
            values = [float(value) for value in parts[1:]]
        except ValueError:
            errors.append(f"{label_path}: line {line_number}: non-numeric value")
            continue
        if class_id not in class_ids:
            errors.append(f"{label_path}: line {line_number}: unknown class {class_id}")
        if any(value < 0 or value > 1 for value in values):
            errors.append(f"{label_path}: line {line_number}: coordinate outside [0, 1]")
        if values[2] <= 0 or values[3] <= 0:
            errors.append(f"{label_path}: line {line_number}: non-positive box size")
        classes[class_id] += 1
    return classes, errors


def image_records(paths: Iterable[Path], base: Path) -> tuple[list[dict], list[str]]:
    records: list[dict] = []
    errors: list[str] = []
    for path in sorted(paths):
        relative = path.relative_to(base).as_posix()
        record = {"source_path": relative, "file_name": path.name, "sha256": sha256(path)}
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                record.update({"width": image.width, "height": image.height, "format": image.format})
            record["dhash"] = f"{dhash(path):016x}"
        except Exception as error:  # pragma: no cover - depends on corrupt input
            errors.append(f"{relative}: {error}")
            record["error"] = str(error)
        records.append(record)
    return records, errors


def duplicate_groups(records: list[dict]) -> tuple[list[list[str]], list[list[str]]]:
    exact: dict[str, list[str]] = defaultdict(list)
    perceptual: list[list[str]] = []
    for record in records:
        if "error" not in record:
            exact[record["sha256"]].append(record["source_path"])
    exact_groups = [paths for paths in exact.values() if len(paths) > 1]
    # Exact hashes are authoritative. A full pairwise perceptual comparison is
    # intentionally deferred because it is expensive and can over-group similar
    # but distinct scenes. The dHash is retained in each manifest for later review.
    return exact_groups, perceptual


def materialize(dataset: str, records: list[dict], split_by_source: dict[str, str], label_for: dict[str, Path], class_ids: set[int]) -> dict:
    output_root = PROCESSED / dataset
    split_counts = Counter()
    class_counts: Counter = Counter()
    annotation_errors: list[str] = []
    for record in records:
        source = record["source_path"]
        split = split_by_source[source]
        image_out = output_root / "images" / split / record["file_name"]
        label_out = output_root / "labels" / split / f"{Path(record['file_name']).stem}.txt"
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        source_path = RAW / source
        shutil.copy2(source_path, image_out)
        classes, errors = validate_yolo(label_for[source], class_ids)
        annotation_errors.extend(errors)
        class_counts.update(classes)
        shutil.copy2(label_for[source], label_out)
        split_counts[split] += 1
        record["split"] = split
    return {"split_counts": dict(split_counts), "class_counts": dict(class_counts), "annotation_errors": annotation_errors}


def write_manifest(name: str, records: list[dict]) -> None:
    path = REPORTS / f"{name}_manifest.csv"
    fields = ["source_path", "file_name", "sha256", "dhash", "width", "height", "format", "split"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def audit_bajarmasin() -> dict:
    base = RAW / "bajarmasin" / "Floating Waste and River Vegetation Dataset"
    image_paths = [path for path in base.rglob("*.jpg")]
    records, image_errors = image_records(image_paths, RAW)
    labels = {path.stem: path for path in base.rglob("*.txt")}
    split_by_source: dict[str, str] = {}
    label_for: dict[str, Path] = {}
    errors = list(image_errors)
    for record in records:
        image = Path(record["source_path"])
        split = image.parts[-3]
        split_by_source[record["source_path"]] = split
        label = labels.get(image.stem)
        if label is None:
            errors.append(f"missing label for {record['source_path']}")
        else:
            label_for[record["source_path"]] = label
    exact, perceptual = duplicate_groups(records)
    result = materialize("waste", records, split_by_source, label_for, {0, 1})
    result.update({"image_errors": errors, "exact_duplicate_groups": exact, "perceptual_duplicate_groups": perceptual, "split_source": "provided by source archive; group provenance unavailable locally"})
    write_manifest("waste", records)
    return result


def audit_damsegment() -> dict:
    base = RAW / "damsegment" / "Damage Detection"
    image_dir = base / "Images"
    label_dir = base / "Labels" / "Yolo"
    image_paths = list(image_dir.glob("*.jpg"))
    records, image_errors = image_records(image_paths, RAW)
    labels = {path.stem: path for path in label_dir.glob("*.txt")}
    errors = list(image_errors)
    label_for: dict[str, Path] = {}
    for record in records:
        image = Path(record["source_path"])
        label = labels.get(image.stem)
        if label is None:
            errors.append(f"missing label for {record['source_path']}")
        else:
            label_for[record["source_path"]] = label
    valid = [record for record in records if record["source_path"] in label_for and "error" not in record]
    valid.sort(key=lambda record: (record["sha256"], record["source_path"]))
    split_by_source = {}
    total = len(valid)
    for index, record in enumerate(valid):
        fraction = (index + 0.5) / total
        split_by_source[record["source_path"]] = "train" if fraction < 0.70 else "val" if fraction < 0.85 else "test"
    exact, perceptual = duplicate_groups(records)
    result = materialize("damage", records, split_by_source, label_for, {0, 1})
    result.update({"image_errors": errors, "exact_duplicate_groups": exact, "perceptual_duplicate_groups": perceptual, "split_source": "deterministic SHA-256 ordering; no source-group metadata was present"})
    write_manifest("damage", records)
    return result


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    result = {"damage": audit_damsegment(), "waste": audit_bajarmasin()}
    (REPORTS / "dataset_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name, data in result.items():
        print(name, json.dumps({key: value for key, value in data.items() if key not in {"perceptual_duplicate_groups"}}, indent=2))


if __name__ == "__main__":
    main()

