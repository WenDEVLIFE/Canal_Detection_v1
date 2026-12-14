"""Extract classifier crops from a labelled YOLO dataset.

The stage-2 classifier does not see a photo, it sees a crop. This turns the boxes
of an existing detection dataset into per-class crop folders plus a contact sheet,
so a class can be trained without hand-cropping anything.

It is deliberately label-driven, not detector-driven: the boxes already exist, and
running a detector to guess them back would only add its own errors. Proposing
crops from unlabelled field photos is a separate job for when those photos exist.

Two rules decide whether a box becomes a crop, and both are recorded rather than
applied silently:

- **size.** A crop is upscaled to the classifier's input, so a 32 px object becomes
  a smear. Boxes below ``--min-side`` are rejected and counted, because a class with
  232 boxes and 2 usable ones is a class you cannot train, and the report has to say
  so rather than hand back 232 unusable files.
- **aspect.** Boxes are square-ified around the object before resizing, so the
  object is not stretched. Padding is clipped to the image.

Splits are inherited from the source dataset, and the source photo behind each crop
is recorded: augmented variants of one photo must not straddle train and eval.

Usage:

    python -m src.preprocessing.extract_classifier_crops --list-classes
    python -m src.preprocessing.extract_classifier_crops --classes paper_bag tetra_pak
    python -m src.preprocessing.extract_classifier_crops --min-side 128
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "datasets" / "processed" / "philippine_trash" / "data.yaml"
DEFAULT_OUTPUT = ROOT / "datasets" / "processed" / "trash_crops"

#: A crop this small, upscaled to the classifier input, teaches detail that is not
#: there. Below it the box is rejected.
DEFAULT_MIN_SIDE = 96
#: Classifier input. 224 is the MobileNet/EfficientNet convention.
DEFAULT_SIZE = 224
#: Extra context around the object, as a fraction of the box's longer side.
DEFAULT_MARGIN = 0.15
CONTACT_SHEET_LIMIT = 60
MANIFEST_FIELDS = [
    "crop",
    "class",
    "split",
    "source_image",
    "source_photo",
    "box_side_px",
    "x",
    "y",
    "width",
    "height",
]


class ExtractionError(RuntimeError):
    """Raised when the dataset cannot be turned into crops as configured."""


@dataclass
class Box:
    """One labelled box, normalised to the image (YOLO convention)."""

    class_id: int
    x: float
    y: float
    width: float
    height: float

    @property
    def longest_side(self) -> float:
        return max(self.width, self.height)


@dataclass
class Crop:
    """One extracted crop: an output-relative path plus the provenance the manifest needs."""

    path: Path
    class_name: str
    split: str
    source_image: str
    source_photo: str
    box_side_px: float
    window: tuple[int, int, int, int]
    image: Image.Image = field(repr=False)


def _resolve_root(raw: str, platform: str | None = None) -> Path:
    """Resolve the dataset root across the two path notations this repo uses.

    ``data.yaml`` is machine-local and written in the training runtime's notation,
    which is WSL (``/mnt/c/...``). Opening it from native Windows would treat that
    as a relative path and silently look in the wrong place.

    ``platform`` exists so the translation can be tested without patching
    ``os.name``, which changes how ``pathlib.Path`` itself behaves.
    """
    platform = os.name if platform is None else platform
    text = str(raw)
    match = re.match(r"^/mnt/([A-Za-z])/(.*)$", text)
    if match and platform == "nt":
        return Path(f"{match.group(1).upper()}:/{match.group(2)}")
    match = re.match(r"^([A-Za-z]):/(.*)$", text)
    if match and platform != "nt":
        return Path(f"/mnt/{match.group(1).lower()}/{match.group(2)}")
    return Path(text)


SAFE_CLASS_NAME = re.compile(r"[A-Za-z0-9_-]+")


def read_dataset(data_yaml: Path) -> tuple[Path, dict[int, str]]:
    """Return the dataset root and the class-name map declared by ``data.yaml``."""
    if not data_yaml.is_file():
        raise ExtractionError(f"missing dataset config: {data_yaml}")
    declared = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(declared, dict) or "path" not in declared or "names" not in declared:
        raise ExtractionError(f"{data_yaml}: needs 'path' and 'names'")
    names = declared["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    for class_name in names.values():
        if not SAFE_CLASS_NAME.fullmatch(str(class_name)):
            raise ExtractionError(
                f"{data_yaml}: class name {class_name!r} is not a safe folder name; "
                "it becomes a directory under the output root"
            )
    root = _resolve_root(declared["path"])
    if not root.is_absolute():
        raise ExtractionError(f"{data_yaml}: 'path' must be absolute, got {root}")
    if not root.is_dir():
        raise ExtractionError(f"{data_yaml}: 'path' does not exist: {root}")
    return root, {int(key): str(value) for key, value in names.items()}


def read_boxes(label_path: Path, class_count: int) -> list[Box]:
    """Parse a YOLO label file into pixel boxes, refusing anything malformed."""
    boxes: list[Box] = []
    for lineno, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ExtractionError(f"{label_path.name}:{lineno}: expected 5 fields, got {len(parts)}")
        try:
            class_id = int(parts[0])
            cx, cy, width, height = (float(value) for value in parts[1:])
        except ValueError as exc:
            raise ExtractionError(f"{label_path.name}:{lineno}: {exc}") from exc
        if not 0 <= class_id < class_count:
            raise ExtractionError(f"{label_path.name}:{lineno}: class id {class_id} out of range")
        if not (0 < width <= 1 and 0 < height <= 1):
            raise ExtractionError(f"{label_path.name}:{lineno}: box size outside (0,1]")
        boxes.append(Box(class_id, cx, cy, width, height))
    return boxes


def square_window(box: Box, width: int, height: int, margin: float) -> tuple[int, int, int, int]:
    """Turn a normalised box into a square pixel window, clipped to the image.

    Square rather than rectangular: a classifier resizes its input to a square, so
    a stretched crop would teach distorted shapes.
    """
    cx = box.x * width
    cy = box.y * height
    side = max(box.width * width, box.height * height) * (1.0 + 2 * margin)
    # Never exceed the shorter image side: a larger window cannot fit, would be
    # clipped to a rectangle, and then stretched by the square resize.
    side = min(side, float(min(width, height)))
    side = max(side, 1.0)
    left = cx - side / 2
    top = cy - side / 2
    # Slide a window that overhangs the edge back inside rather than shrinking it.
    left = min(max(left, 0.0), max(width - side, 0.0))
    top = min(max(top, 0.0), max(height - side, 0.0))
    right = min(left + side, width)
    bottom = min(top + side, height)
    # floor/ceil rather than round: a sub-pixel box must not collapse to nothing.
    return (
        int(math.floor(left)),
        int(math.floor(top)),
        int(math.ceil(right)),
        int(math.ceil(bottom)),
    )


def source_photo_of(stem: str) -> str:
    """Strip Roboflow's ``.rf.<hash>`` suffix so variants of one photo group together."""
    marker = ".rf."
    index = stem.find(marker)
    return stem[:index] if index > 0 else stem


def extract(
    data_yaml: Path,
    output: Path,
    wanted: set[str],
    min_side: float,
    size: int,
    margin: float,
) -> tuple[list[Crop], Counter]:
    """Cut every usable box out of the dataset. Returns the crops and a reject tally."""
    root, names = read_dataset(data_yaml)
    unknown = wanted - set(names.values())
    if unknown:
        raise ExtractionError(f"unknown class(es) {sorted(unknown)}; available: {sorted(names.values())}")

    crops: list[Crop] = []
    rejected: Counter = Counter()
    for split_dir in ("train", "val", "test"):
        image_dir = root / "images" / split_dir
        label_dir = root / "labels" / split_dir
        if not image_dir.is_dir():
            continue
        for label_path in sorted(label_dir.glob("*.txt")):
            stem = label_path.stem
            matching = [path for path in image_dir.glob(f"{stem}.*") if path.is_file()]
            if not matching:
                raise ExtractionError(f"{split_dir}: label {stem!r} has no image")
            try:
                with Image.open(matching[0]) as handle:
                    image = handle.convert("RGB")
            except (UnidentifiedImageError, OSError) as exc:
                raise ExtractionError(f"{split_dir}: unreadable image {matching[0].name}: {exc}") from exc
            width, height = image.size
            for index, box in enumerate(read_boxes(label_path, len(names))):
                class_name = names[box.class_id]
                if class_name not in wanted:
                    continue
                if max(box.width * width, box.height * height) < min_side:
                    rejected[class_name] += 1
                    continue
                window = square_window(box, width, height, margin)
                if window[2] - window[0] < 8 or window[3] - window[1] < 8:
                    rejected[class_name] += 1
                    continue
                crop = image.crop(window).resize((size, size), Image.LANCZOS)
                name = f"{split_dir}__{stem}__{index:02d}.jpg"
                crops.append(
                    Crop(
                        path=Path("crops") / class_name / name,
                        class_name=class_name,
                        split=split_dir,
                        source_image=matching[0].name,
                        source_photo=source_photo_of(stem),
                        box_side_px=round(max(box.width * width, box.height * height), 1),
                        window=window,
                        image=crop,
                    )
                )
    return crops, rejected


def write_crops(crops: list[Crop], output: Path) -> None:
    """Write every crop under ``output``; ``crop.path`` is relative to it."""
    for crop in crops:
        target = output / crop.path
        target.parent.mkdir(parents=True, exist_ok=True)
        crop.image.save(target, quality=92)


def write_manifest(crops: list[Crop], output: Path) -> None:
    """Record where every crop came from, so a split can be re-derived or audited."""
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for crop in crops:
            writer.writerow(
                {
                    "crop": crop.path.as_posix(),
                    "class": crop.class_name,
                    "split": crop.split,
                    "source_image": crop.source_image,
                    "source_photo": crop.source_photo,
                    "box_side_px": crop.box_side_px,
                    "x": crop.window[0],
                    "y": crop.window[1],
                    "width": crop.window[2] - crop.window[0],
                    "height": crop.window[3] - crop.window[1],
                }
            )


def write_contact_sheet(crops: list[Crop], output: Path, cell: int = 112, columns: int = 10) -> None:
    """One sheet per class, so a human can see whether the crops are actually usable."""
    by_class: dict[str, list[Crop]] = defaultdict(list)
    for crop in crops:
        by_class[crop.class_name].append(crop)
    for class_name, items in sorted(by_class.items()):
        # Spread the sample across splits: taking the first N would show only
        # training crops, which is the one thing this sheet exists to disprove.
        buckets: dict[str, list[Crop]] = defaultdict(list)
        for crop in items:
            buckets[crop.split].append(crop)
        shown: list[Crop] = []
        depth = max((len(bucket) for bucket in buckets.values()), default=0)
        for index in range(depth):
            for split in ("train", "val", "test"):
                if index < len(buckets[split]) and len(shown) < CONTACT_SHEET_LIMIT:
                    shown.append(buckets[split][index])
        rows = (len(shown) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * cell, max(rows, 1) * cell), (20, 20, 20))
        for position, crop in enumerate(shown):
            x = (position % columns) * cell
            y = (position // columns) * cell
            sheet.paste(crop.image.resize((cell, cell), Image.LANCZOS), (x, y))
        sheet.save(output / f"contact_sheet_{class_name}.jpg", quality=90)


def write_report(
    crops: list[Crop],
    rejected: Counter,
    output: Path,
    min_side: float,
    usable_floor: int,
) -> list[str]:
    """Write the extraction report and return the classes declared unusable."""
    per_class: dict[str, Counter] = defaultdict(Counter)
    sides: dict[str, list[float]] = defaultdict(list)
    photos: dict[str, set[str]] = defaultdict(set)
    train_photos: dict[str, set[str]] = defaultdict(set)
    for crop in crops:
        per_class[crop.class_name][crop.split] += 1
        sides[crop.class_name].append(crop.box_side_px)
        photos[crop.class_name].add(crop.source_photo)
        if crop.split == "train":
            train_photos[crop.class_name].add(crop.source_photo)

    straddling = defaultdict(set)
    for crop in crops:
        straddling[crop.source_photo].add(crop.split)
    leaked = sorted(name for name, splits in straddling.items() if len(splits) > 1)

    lines = [
        "# Classifier crop extraction",
        "",
        f"- Minimum box side: {min_side:.0f} px. Smaller boxes are rejected rather than",
        "  upscaled, because a crop cannot teach detail that the source never captured.",
        f"- Usable class floor: {usable_floor} training source photographs. The verdict is a count,",
        "  not a measure of separability or balance.",
        "",
        "| class | crops | train | val | test | source photos | train photos | median box "
        "| rejected | verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    unusable = []
    for class_name in sorted(per_class | dict.fromkeys(rejected, Counter())):
        counts = per_class[class_name]
        total = sum(counts.values())
        ordered = sorted(sides[class_name])
        median = ordered[len(ordered) // 2] if ordered else 0.0
        # Measured on TRAIN photographs: a class whose photographs all landed in val
        # cannot train anything, however many crops exist.
        trainable = len(train_photos[class_name]) >= usable_floor
        verdict = "trainable" if trainable else "NOT ENOUGH"
        if verdict != "trainable":
            unusable.append(class_name)
        lines.append(
            f"| `{class_name}` | {total} | {counts['train']} | {counts['val']} | {counts['test']} "
            f"| {len(photos[class_name])} | {len(train_photos[class_name])} | {median:.0f} px "
            f"| {rejected[class_name]} | {verdict} |"
        )
    if unusable:
        lines += [
            "",
            "Classes below the floor cannot train a classifier from this dataset. They need",
            "photographs of their own; extracting them anyway would produce folders whose",
            "sample count looks larger than the evidence behind it.",
        ]
    lines += [
        "",
        "## Read the source-photo column, not the crop count",
        "",
        "The crop count overstates the evidence. Roboflow exported two augmented variants of",
        "many source photographs, so several crops can show the same physical object from",
        "slightly different angles. Treat **source photos** as the sample size, and inspect",
        "`contact_sheet_<class>.jpg` before training: if every crop shows the same brand or",
        "the same object, the classifier will learn that object rather than the class, and a",
        "validation split drawn from the same photographs will report success.",
        "",
        f"Contact sheets hold up to {CONTACT_SHEET_LIMIT} crops per class, taken round-robin",
        "from train, val and test rather than the first N, so a sheet is not all training",
        "crops. A sheet showing one split means the other splits are empty.",
        "",
        "## Splits",
        "",
        "Splits are inherited from the source dataset. `source_photo` groups augmented",
        "variants of one photograph, so it is the unit that must not straddle a split.",
        "",
    ]
    if leaked:
        lines += [
            f"**{len(leaked)} source photograph(s) appear in more than one split** — this is",
            "leakage, and any validation score from these crops is inflated:",
            "",
            *[f"- `{name}`" for name in leaked[:10]],
            "",
        ]
    else:
        lines += [
            f"Checked: {len(straddling)} source photographs, none of them in more than one",
            "split. No crop in the training folder shares a photograph with the val or",
            "test folders.",
            "",
        ]
    (output / "extraction_report.md").write_text("\n".join(lines), encoding="utf-8")
    return unusable


#: Entries this tool writes. A replace may remove these and nothing else.
OWNED_ENTRIES = ("crops", "manifest.csv", "extraction_report.md")


def prepare_output(output: Path, data_root: Path, force: bool) -> None:
    """Refuse an unsafe destination, and clear a previous run when asked.

    Deleting a directory is the dangerous part of this tool, so the guards run
    before anything is read or written, and they compare against both the dataset
    and the repository: ``--output <dataset> --force`` must not be able to delete
    the thing it is reading from.
    """
    resolved = output.resolve()
    source = data_root.resolve()
    if resolved == source or source in resolved.parents or resolved in source.parents:
        raise ExtractionError(
            f"refusing to use {resolved} as an output directory: it overlaps the dataset "
            f"at {source}"
        )
    repo = ROOT.resolve()
    if resolved == repo or resolved in repo.parents:
        raise ExtractionError(
            f"refusing to use {resolved}: it is the repository root or above it"
        )
    if not output.exists():
        return
    if not output.is_dir():
        raise ExtractionError(f"output path exists and is not a directory: {output}")

    foreign = sorted(
        entry.name
        for entry in output.iterdir()
        if entry.name not in OWNED_ENTRIES and not entry.name.startswith("contact_sheet_")
    )
    if foreign:
        raise ExtractionError(
            f"refusing to use {output}: it contains {len(foreign)} entr"
            f"{'y' if len(foreign) == 1 else 'ies'} this tool does not own "
            f"({', '.join(foreign[:5])}{', ...' if len(foreign) > 5 else ''}). "
            "Pick an empty directory."
        )
    present = [
        entry
        for entry in output.iterdir()
        if entry.name in OWNED_ENTRIES or entry.name.startswith("contact_sheet_")
    ]
    if not present:
        return
    if not force:
        raise ExtractionError(
            f"{output} already holds an extraction; pass --force to replace it, or the new "
            "run would overwrite manifest.csv while leaving the old crops in place"
        )
    # Nothing is removed here: `publish` deletes only after a complete replacement
    # has been written, so a failure during writing cannot destroy the old set.


def clear_owned(output: Path) -> None:
    """Remove this tool's own entries, after a complete replacement exists."""
    if not output.is_dir():
        return
    for entry in list(output.iterdir()):
        if entry.name in OWNED_ENTRIES or entry.name.startswith("contact_sheet_"):
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()


def publish(staging: Path, output: Path) -> None:
    """Move a complete staged extraction into place, replacing the previous one."""
    output.mkdir(parents=True, exist_ok=True)
    clear_owned(output)
    for entry in sorted(staging.iterdir()):
        shutil.move(str(entry), str(output / entry.name))


def write_outputs(
    crops: list[Crop],
    rejected: Counter,
    output: Path,
    min_side: float,
    usable_floor: int,
) -> list[str]:
    """Write everything into ``output``, which is a staging directory."""
    output.mkdir(parents=True, exist_ok=True)
    write_crops(crops, output)
    write_manifest(crops, output)
    write_contact_sheet(crops, output)
    return write_report(crops, rejected, output, min_side, usable_floor)


def summarise(crops: list[Crop], rejected: Counter) -> str:
    """Short console summary."""
    counts = Counter(crop.class_name for crop in crops)
    rows = [f"  {'class':<16}{'crops':>7}{'rejected':>10}"]
    for class_name in sorted(set(counts) | set(rejected)):
        rows.append(f"  {class_name:<16}{counts[class_name]:>7}{rejected[class_name]:>10}")
    rows.append(f"  {'TOTAL':<16}{sum(counts.values()):>7}{sum(rejected.values()):>10}")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract classifier crops from a labelled YOLO dataset."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--classes", nargs="*", default=None, help="class names to extract")
    parser.add_argument("--min-side", type=float, default=DEFAULT_MIN_SIDE)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    parser.add_argument("--usable-floor", type=int, default=50, help="source photographs needed to call a class trainable")
    parser.add_argument("--list-classes", action="store_true", help="print the dataset classes and exit")
    parser.add_argument("--force", action="store_true", help="replace an existing output directory")
    args = parser.parse_args(argv)

    try:
        _, names = read_dataset(args.data)
        if args.list_classes:
            for class_id, class_name in sorted(names.items()):
                print(f"{class_id}: {class_name}")
            return 0

        if args.classes is not None and not args.classes:
            raise ExtractionError("--classes was given with no names")
        wanted = set(args.classes) if args.classes else set(names.values())
        root, _ = read_dataset(args.data)
        # Read and validate everything first: an extraction that fails must not have
        # already deleted the previous output, nor the dataset it reads from.
        crops, rejected = extract(args.data, args.output, wanted, args.min_side, args.size, args.margin)
        if not crops:
            print("error: no usable boxes; lower --min-side or pick other classes", file=sys.stderr)
            return 1
        prepare_output(args.output, root, args.force)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{args.output.name}.staging-", dir=args.output.parent))
        try:
            unusable = write_outputs(crops, rejected, staging, args.min_side, args.usable_floor)
            publish(staging, args.output)
        finally:
            if staging.exists():
                if any(staging.iterdir()):
                    print(f"error: kept the staged extraction for recovery: {staging}", file=sys.stderr)
                else:
                    shutil.rmtree(staging, ignore_errors=True)
    except ExtractionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: write failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(summarise(crops, rejected))
    if unusable:
        print(f"\nbelow the {args.usable_floor}-photo floor: {', '.join(unusable)}")
    print(f"\nwrote {len(crops)} crops -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
