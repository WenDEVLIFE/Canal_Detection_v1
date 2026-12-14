"""Parse a Roboflow YOLO export and remap its duplicate classes.

The TIP *Merged Trash* export ships **nine** class names for **eight** real
objects. ``Tetra Pak`` (id 7) and ``Tetra-Pak`` (id 8) are the same object,
labelled differently by the two source datasets the project was built from.
Training on the raw export teaches the model a distinction that does not exist,
so id 7 is folded into id 8 and the output carries ``nc: 8``.

The class names are read from the export's own ``data.yaml`` and compared with
:data:`SOURCE_NAMES`, so a reordered re-export fails loudly instead of remapping
every box to the wrong class. Every label line is checked for field count, class
range and geometry, and coordinates are normalised to six decimal places.

This commit adds the destination guards. ``--force`` may only remove
entries this converter created, inside a directory that carries its
provenance signature, so a mistyped ``--output`` cannot delete a sibling
dataset or the repository.
"""

from __future__ import annotations
import csv
import hashlib
import logging
import os
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from PIL import Image, UnidentifiedImageError

LOGGER = logging.getLogger("prepare_philippine_trash")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "datasets" / "raw" / "philippine_trash" / "Merged Trash.v1-mergedtrash.yolov8"
DEFAULT_OUTPUT = ROOT / "datasets" / "processed" / "philippine_trash"

#: Source class names, in the order the export's ``data.yaml`` declares them.
#: This table is NOT trusted: ``read_source_names`` reads the export's own
#: ``data.yaml`` and fails when the two disagree, because a reordered re-export
#: would otherwise remap every box to the wrong class without any error.
SOURCE_NAMES = [
    "Cardboard",
    "FaceMask",
    "Metal",
    "Paper Bag",
    "PlasticBag",
    "PlasticBottle",
    "PlasticCup",
    "Tetra Pak",
    "Tetra-Pak",
]

#: The eight classes that survive the merge, in output order.
OUTPUT_NAMES = [
    "cardboard",
    "face_mask",
    "metal",
    "paper_bag",
    "plastic_bag",
    "plastic_bottle",
    "plastic_cup",
    "tetra_pak",
]

#: Source class id -> output class id. ``Tetra Pak`` (7) and ``Tetra-Pak`` (8)
#: both land on ``tetra_pak`` (7).
CLASS_REMAP = {
    0: 0,  # Cardboard        -> cardboard
    1: 1,  # FaceMask         -> face_mask
    2: 2,  # Metal            -> metal
    3: 3,  # Paper Bag        -> paper_bag
    4: 4,  # PlasticBag       -> plastic_bag
    5: 5,  # PlasticBottle    -> plastic_bottle
    6: 6,  # PlasticCup       -> plastic_cup
    7: 7,  # Tetra Pak        -> tetra_pak   (merged)
    8: 7,  # Tetra-Pak        -> tetra_pak   (merged)
}

#: Roboflow marks every exported file ``<original>.<ext>.rf.<hash>.<ext>``. The
#: prefix identifies the one source photo a set of augmented variants came from.
ROBORFLOW_SUFFIX = re.compile(r"\.rf\.[0-9a-zA-Z]+$")


class ConversionError(RuntimeError):
    """Raised when the export does not match the shape this converter expects."""


@dataclass
class Sample:
    """One image/label pair with its derived metadata and rewritten label lines."""

    stem: str
    source_split: str
    split: str
    image_path: Path
    width: int
    height: int
    sha256: str
    lines: list[str] = field(default_factory=list)
    source_classes: Counter[int] = field(default_factory=Counter)
    output_classes: Counter[int] = field(default_factory=Counter)
    #: Longest side of every box, in source-image pixels.
    sides: list[float] = field(default_factory=list)

    @property
    def box_count(self) -> int:
        return len(self.lines)

    @property
    def source_id(self) -> str:
        """The pre-augmentation photo name, i.e. the stem without Roboflow's ``.rf.<hash>``."""
        return ROBORFLOW_SUFFIX.sub("", self.stem)


def parse_label_file(path: Path) -> list[list[str]]:
    """Return the whitespace-split fields of every non-blank label line."""
    rows: list[list[str]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ConversionError(f"{path.name}:{lineno}: expected 5 fields, got {len(parts)}: {line!r}")
        rows.append(parts)
    return rows


def read_source_names(raw_root: Path) -> list[str]:
    """Read the class names the export's own ``data.yaml`` declares.

    Fails loudly on any drift from :data:`SOURCE_NAMES`, because the remap table
    is positional: a reordered re-export would relabel every box silently.
    """
    yaml_path = raw_root / "data.yaml"
    if not yaml_path.is_file():
        raise ConversionError(f"missing export config: {yaml_path}")
    declared = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(declared, dict):
        raise ConversionError(f"{yaml_path} does not contain a YAML mapping")
    names = declared.get("names")
    if isinstance(names, dict):
        # A mapping must be keyed 0..n-1. Sorting the keys alone would accept a
        # file keyed 1..9, which silently shifts every class against the
        # positional CLASS_REMAP that consumes the label ids.
        expected = list(range(len(names)))
        if sorted(names) != expected:
            raise ConversionError(
                f"{yaml_path}: `names` keys must be exactly {expected}, got {sorted(names)}"
            )
        names = [names[index] for index in expected]
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ConversionError(f"{yaml_path}: `names` is not a list of strings")
    if names != SOURCE_NAMES:
        raise ConversionError(
            f"{yaml_path} declares classes that do not match SOURCE_NAMES. "
            f"The class remap is positional, so this must be resolved by hand.\n"
            f"  declared: {names}\n  expected: {SOURCE_NAMES}"
        )
    nc = declared.get("nc")
    if nc is not None and nc != len(SOURCE_NAMES):
        raise ConversionError(f"{yaml_path}: nc={nc} but {len(SOURCE_NAMES)} names are declared")
    return names


def remap_label_rows(path: Path) -> tuple[list[str], Counter[int], Counter[int]]:
    """Rewrite one label file's class ids. Returns (lines, source_counts, output_counts)."""
    lines: list[str] = []
    source_counts: Counter[int] = Counter()
    output_counts: Counter[int] = Counter()
    for lineno, parts in enumerate(parse_label_file(path), start=1):
        try:
            source_id = int(parts[0])
            cx, cy, bw, bh = (float(value) for value in parts[1:])
        except ValueError as exc:
            raise ConversionError(f"{path.name}:{lineno}: non-numeric field in {parts!r}") from exc
        if source_id not in CLASS_REMAP:
            raise ConversionError(f"{path.name}:{lineno}: class id {source_id} not in 0..8")
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            raise ConversionError(f"{path.name}:{lineno}: centre outside [0,1]: {parts[1:3]!r}")
        if not (0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            raise ConversionError(f"{path.name}:{lineno}: non-positive size: {parts[3:5]!r}")
        output_id = CLASS_REMAP[source_id]
        source_counts[source_id] += 1
        output_counts[output_id] += 1
        formatted = f"{output_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
        if float(formatted.split()[3]) <= 0.0 or float(formatted.split()[4]) <= 0.0:
            # The written label must remain valid: a size that rounds to zero
            # would make this converter's own output unreadable on a re-run.
            raise ConversionError(
                f"{path.name}:{lineno}: box {parts[3:5]!r} rounds to zero at six decimal "
                "places; the annotation is degenerate"
            )
        lines.append(formatted)
    return lines, source_counts, output_counts


def _box_sides(lines: list[str], width: int, height: int) -> list[float]:
    """Return the longest side of each remapped box, in source-image pixels."""
    sides: list[float] = []
    for line in lines:
        _, _, _, box_w, box_h = line.split()
        sides.append(round(max(float(box_w) * width, float(box_h) * height), 1))
    return sides


SPLITS = ("train", "valid", "test")
#: Source split folder -> output split folder. The split membership is copied
#: unchanged so any grouping Roboflow already applied is preserved; only the
#: folder name ``valid`` is renamed to ``val``, the key Ultralytics expects.
SPLIT_MAP = {"train": "train", "valid": "val", "test": "test"}

def _index_by_stem(paths, source_split: str, kind: str) -> dict[str, Path]:
    """Index files by stem, failing on a collision instead of silently keeping one."""
    indexed: dict[str, Path] = {}
    folded: dict[str, str] = {}
    for path in paths:
        if not path.is_file():
            continue
        if path.stem in indexed:
            raise ConversionError(
                f"{source_split}: two {kind} files share the stem {path.stem!r} "
                f"({indexed[path.stem].name!r} and {path.name!r}); "
                "one would be silently dropped"
            )
        key = path.stem.casefold()
        if key in folded:
            raise ConversionError(
                f"{source_split}: two {kind} files differ only by letter case "
                f"({folded[key]!r} and {path.name!r}); they collide on a case-insensitive "
                "filesystem"
            )
        folded[key] = path.name
        indexed[path.stem] = path
    return indexed


def collect_samples(raw_root: Path) -> list[Sample]:
    """Walk every split, validate the pairing, and rewrite each label file."""
    read_source_names(raw_root)
    samples: list[Sample] = []
    seen_stems: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}
    for source_split in SPLITS:
        image_dir = raw_root / source_split / "images"
        label_dir = raw_root / source_split / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise ConversionError(f"missing split directory under {raw_root}: {source_split}")

        images = _index_by_stem(
            (path for path in image_dir.iterdir() if path.is_file()), source_split, "image"
        )
        labels = _index_by_stem(
            (
                path
                for path in label_dir.iterdir()
                if path.is_file() and path.suffix.lower() == ".txt"
            ),
            source_split,
            "label",
        )

        orphan_images = sorted(set(images) - set(labels))
        orphan_labels = sorted(set(labels) - set(images))
        if orphan_images or orphan_labels:
            raise ConversionError(
                f"{source_split}: {len(orphan_images)} image(s) without label "
                f"(e.g. {orphan_images[:3]}), {len(orphan_labels)} label(s) without image "
                f"(e.g. {orphan_labels[:3]})"
            )

        for stem in sorted(images):
            image_path = images[stem]
            if stem in seen_stems:
                raise ConversionError(
                    f"stem {stem!r} appears in both {seen_stems[stem]} and {source_split}. "
                    "The split directories keep the files apart, but the same file in two "
                    "splits would leak that scene into evaluation"
                )
            seen_stems[stem] = source_split

            try:
                with Image.open(image_path) as handle:
                    width, height = handle.size
                    handle.load()  # decode: a truncated file passes .size but fails here
            except (UnidentifiedImageError, OSError) as exc:
                raise ConversionError(f"unreadable image: {image_path} ({exc})") from exc

            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if digest in seen_hashes:
                LOGGER.warning("duplicate image bytes: %s == %s", image_path.name, seen_hashes[digest])
            seen_hashes.setdefault(digest, image_path.name)

            lines, source_counts, output_counts = remap_label_rows(labels[stem])
            if not lines:
                LOGGER.warning("%s has an empty label file (a background-only image)", stem)

            samples.append(
                Sample(
                    stem=stem,
                    source_split=source_split,
                    split=SPLIT_MAP[source_split],
                    image_path=image_path,
                    width=width,
                    height=height,
                    sha256=digest,
                    lines=lines,
                    source_classes=source_counts,
                    output_classes=output_counts,
                    sides=_box_sides(lines, width, height),
                )
            )
    return samples


DEFAULT_OUTPUT = ROOT / "datasets" / "processed" / "philippine_trash"

MANIFEST_FIELDS = [
    "filename",
    "split",
    "source_split",
    "width",
    "height",
    "sha256",
    "box_count",
    "source_classes",
    "output_classes",
]

def write_tree(samples: list[Sample], output_root: Path) -> None:
    """Copy images verbatim and write the rewritten label files."""
    for split in SPLIT_MAP.values():
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    for sample in samples:
        shutil.copyfile(sample.image_path, output_root / "images" / sample.split / sample.image_path.name)
        label_path = output_root / "labels" / sample.split / f"{sample.stem}.txt"
        label_path.write_text("\n".join(sample.lines) + ("\n" if sample.lines else ""), encoding="utf-8")


def translate_from_wsl(posix_path: str) -> str:
    """Translate ``/mnt/c/x`` into ``C:/x``; leave other POSIX paths alone."""
    match = re.match(r"^/mnt/([A-Za-z])/(.*)$", posix_path)
    if not match:
        return posix_path
    return f"{match.group(1).upper()}:/{match.group(2)}"


def translate_to_wsl(posix_path: str) -> str:
    """Translate ``C:/Users/x`` into ``/mnt/c/Users/x``; leave POSIX paths alone."""
    match = re.match(r"^([A-Za-z]):(/.*)?$", posix_path)
    if not match:
        return posix_path
    return f"/mnt/{match.group(1).lower()}{match.group(2) or '/'}"


def resolve_dataset_path(output_root: Path, path_style: str) -> str:
    """Return an absolute dataset path in the form Ultralytics can resolve.

    Ultralytics resolves a relative ``path`` against its own ``datasets_dir``
    setting, not against the YAML's location, so the value must be absolute in
    the *runtime's* own notation. This project trains inside WSL, where the
    other three datasets are declared as ``/mnt/c/...``; on Linux
    ``Path("C:/...").is_absolute()`` is False and the path silently becomes
    ``datasets_dir/C:/...``. Hence the explicit translation.
    """
    posix = output_root.resolve().as_posix()
    if path_style == "windows":
        # Under WSL the resolved path is already /mnt/c/..., so the windows style
        # has to convert back or the flag is a silent no-op.
        return translate_from_wsl(posix)
    if path_style == "wsl":
        return translate_to_wsl(posix)
    raise ConversionError(f"unknown path style: {path_style}")


def write_data_yaml(output_root: Path, path_style: str = "wsl", target_root: Path | None = None) -> None:
    """Write a data.yaml whose ``path`` is absolute, as Ultralytics requires here.

    ``target_root`` is the directory the dataset will finally live in. It differs
    from ``output_root`` while a run is staged, and the recorded ``path`` must
    name the final location, not the staging directory.
    """
    dataset_path = resolve_dataset_path(target_root or output_root, path_style)
    lines = [
        "# YOLO dataset configuration for TIP *Merged Trash* (CC BY 4.0),",
        "# Technological Institute of the Philippines, exported via Roboflow.",
        "#",
        "# NOT a canal dataset. Every image is a dry pavement/road scene of litter",
        "# after a cleanup event: there is no water, so this cannot train or",
        "# fine-tune the CanalGuard floater detector. It is land-litter data,",
        "# intended for composition/class work only.",
        "#",
        "# The export is augmented, not raw: its README.roboflow.txt records a",
        "# stretch resize to 640x640 plus random rotation +/-21 deg, shear +/-15 deg,",
        "# brightness +/-25%, Gaussian blur 0-2 px and salt-and-pepper noise on 1% of",
        "# pixels, yielding up to two versions of each source photo.",
        "#",
        "# The source export declared 9 names for 8 objects: `Tetra Pak` (id 7) and",
        "# `Tetra-Pak` (id 8) are the same object from two different source",
        "# datasets. They are merged here, so nc is 8, not 9.",
        "#",
        "# `path` MUST be absolute: Ultralytics resolves a relative `path` against",
        "# its own datasets_dir setting, not against this file's location.",
        "# The value below uses the WSL notation this project trains in; regenerate",
        "# with --path-style windows for a native Windows run.",
        "# This file lives under datasets/ (gitignored), so it is machine-local.",
        "",
        f'path: "{dataset_path}"',
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"nc: {len(OUTPUT_NAMES)}",
        "names:",
    ]
    lines += [f"  {index}: {name}" for index, name in enumerate(OUTPUT_NAMES)]
    (output_root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_manifest(samples: list[Sample], output_root: Path) -> None:
    """Record provenance and per-image box counts for later auditing."""
    with (output_root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for sample in samples:
            writer.writerow(
                {
                    "filename": sample.image_path.name,
                    "split": sample.split,
                    "source_split": sample.source_split,
                    "width": sample.width,
                    "height": sample.height,
                    "sha256": sample.sha256,
                    "box_count": sample.box_count,
                    "source_classes": "|".join(
                        f"{SOURCE_NAMES[k]}:{v}" for k, v in sorted(sample.source_classes.items())
                    ),
                    "output_classes": "|".join(
                        f"{OUTPUT_NAMES[k]}:{v}" for k, v in sorted(sample.output_classes.items())
                    ),
                }
            )


def _median(values: list[float]) -> float:
    """Median of a non-empty list."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _describe_sizes(samples: list[Sample]) -> tuple[list[str], list[str]]:
    """Return (per-class median box side rows, the class names that are too small).

    Sizes are computed from the labels, never transcribed by hand, so the report
    cannot drift from the data it describes.
    """
    by_class: dict[int, list[float]] = defaultdict(list)
    for sample in samples:
        for line, side in zip(sample.lines, sample.sides):
            by_class[int(line.split()[0])].append(side)

    rows = []
    too_small = []
    for index, name in enumerate(OUTPUT_NAMES):
        sides = by_class[index]
        if not sides:
            continue
        median_side = _median(sides)
        under = sum(1 for side in sides if side < 48) / len(sides) * 100
        rows.append(f"| `{name}` | {len(sides)} | {median_side:.0f} px | {under:.0f}% |")
        if median_side < 48:
            too_small.append(f"`{name}` ({median_side:.0f} px)")
    return rows, too_small


def write_report(
    samples: list[Sample], output_root: Path, raw_root: Path, target_root: Path | None = None
) -> None:
    """Write the human-readable conversion report.

    ``target_root`` is the final dataset location, which differs from
    ``output_root`` while a run is staged.
    """
    final_root = target_root or output_root
    per_split: dict[str, Counter[int]] = defaultdict(Counter)
    merged: Counter[int] = Counter()
    isolated: Counter[int] = Counter()
    crowded: Counter[int] = Counter()
    isolated_images = crowded_images = background_images = 0
    for sample in samples:
        per_split[sample.split].update(sample.output_classes)
        merged.update(sample.output_classes)
        if sample.box_count == 1:
            isolated.update(sample.output_classes)
            isolated_images += 1
        elif sample.box_count > 1:
            crowded.update(sample.output_classes)
            crowded_images += 1
        else:
            # A label file with no boxes is a background-only image, which the
            # collector warns about. It is neither a single-box sample nor a wide
            # scene, and counting it as one would falsify the layout paragraph.
            background_images += 1

    total_boxes = sum(merged.values())
    single_classes = [OUTPUT_NAMES[index] for index in sorted(isolated)]
    size_rows, too_small = _describe_sizes(samples)
    source_ids = {sample.source_id for sample in samples}
    split_by_source: dict[str, set[str]] = defaultdict(set)
    for sample in samples:
        split_by_source[sample.source_id].add(sample.split)
    straddling = sum(1 for splits in split_by_source.values() if len(splits) > 1)
    variants = Counter(sample.source_id for sample in samples)
    multi_variant = sum(1 for count in variants.values() if count > 1)
    crowded_share = sum(crowded.values()) / total_boxes * 100 if total_boxes else 0

    lines = [
        "# TIP Merged Trash → 8-class YOLO conversion",
        "",
        f"- Source: `{raw_root.as_posix()}`",
        f"- Output: `{final_root.as_posix()}`",
        f"- Images: {len(samples)}, boxes: {total_boxes}",
        f"- Distinct source photos: {len(source_ids)} "
        f"({len(samples) - len(source_ids)} additional augmented variants)",
        f"- Classes: {len(SOURCE_NAMES)} in source, {len(OUTPUT_NAMES)} after merge",
        "",
        "## Class merge",
        "",
        "`Tetra Pak` (id 7) and `Tetra-Pak` (id 8) are the same object labelled by two",
        "different source datasets. Both now map to `tetra_pak` (id 7).",
        "",
        "## Boxes per class",
        "",
        "| id | class | train | val | test | total | in 1-box images | in multi-box images |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for index, name in enumerate(OUTPUT_NAMES):
        lines.append(
            f"| {index} | `{name}` | {per_split['train'][index]} | {per_split['val'][index]} "
            f"| {per_split['test'][index]} | {merged[index]} "
            f"| {isolated[index]} | {crowded[index]} |"
        )
    lines += [
        f"| | **total** | {sum(per_split['train'].values())} | {sum(per_split['val'].values())} "
        f"| {sum(per_split['test'].values())} | **{total_boxes}** "
        f"| {sum(isolated.values())} | {sum(crowded.values())} |",
        "",
        "## Box scale",
        "",
        "Longest box side, measured on the 640 px export frame. A crop below roughly",
        "48 px cannot be upscaled into a usable classifier input, so `% < 48 px` is the",
        "column that decides whether a class can supply stage-2 crops at all.",
        "",
        "| class | boxes | median side | % < 48 px |",
        "|---|---:|---:|---:|",
    ]
    lines += size_rows
    lines += [
        "",
        "## Split integrity",
        "",
        f"- {len(samples)} images from {len(source_ids)} source photos "
        f"({max(variants.values(), default=0)} variants at most per photo)",
        f"- {multi_variant} source photos have more than one variant; "
        f"{straddling} of them straddle more than one split",
        "",
        (
            "No source photo contributes to two splits, so the Roboflow augmentation "
            "does not leak near-duplicate frames from train into val or test."
            if straddling == 0
            else f"**WARNING: {straddling} source photos straddle splits — this dataset leaks "
            "near-duplicate frames between train and evaluation and must not be trusted "
            "as an unbiased benchmark.**"
        ),
        "",
        "## Known limitations",
        "",
        "1. **Domain mismatch.** Source images are dry pavement after a litter-picking",
        "   event. There is no water in the set, so this dataset cannot train or",
        "   fine-tune the CanalGuard floater detector.",
        "2. **Crop scale.** "
        + (
            f"{len(too_small)} of {len(size_rows)} classes have a median box side under 48 px: "
            + ", ".join(too_small)
            + ". Those crops are too small to classify and would only teach a classifier noise."
            if too_small
            else "Every class has a median box side of at least 48 px."
        ),
        f"3. **Bimodal layout.** {isolated_images} images carry exactly one box and cover "
        f"{len(single_classes)} classes ({', '.join(single_classes)}); "
        f"{crowded_images} wide scenes carry the remaining "
        f"{sum(crowded.values())} boxes ({crowded_share:.0f}% of all boxes) with objects of a few "
        "dozen pixels. Box counts therefore overstate how much usable data exists."
        + (
            f" {background_images} further image(s) carry no boxes at all and are background-only."
            if background_images
            else ""
        ),
        "4. **Preprocessed and augmented at source.** No larger original exists in this",
        "   export. The exporter's own manifest is reproduced below.",
        "5. **Missing planned classes.** No sachet wrapper, no styrofoam, no aquatic",
        "   vegetation. The planned six-class Philippine canal taxonomy cannot be",
        "   built from this dataset alone.",
        "",
    ]

    exporter_manifest = raw_root / "README.roboflow.txt"
    if exporter_manifest.is_file():
        lines += [
            "## Exporter manifest",
            "",
            "Verbatim from `README.roboflow.txt`, so the preprocessing and augmentation",
            "claims above are traceable rather than restated from memory.",
            "",
            "```",
            exporter_manifest.read_text(encoding="utf-8").strip(),
            "```",
            "",
        ]

    (output_root / "conversion_report.md").write_text("\n".join(lines), encoding="utf-8")


#: Everything this converter creates inside the output root. Nothing else may be
#: removed, so a misplaced ``--output`` cannot take unrelated files with it.
OWNED_ENTRIES = ("images", "labels", "data.yaml", "manifest.csv", "conversion_report.md")

#: First heading of the generated report. Used as the provenance signature of a
#: directory this converter produced, so a replace cannot delete a sibling
#: dataset that merely happens to use the same ``images/`` + ``labels/`` layout
#: (``datasets/processed/waste_iwhr`` matches every name in OWNED_ENTRIES).
REPORT_TITLE = "# TIP Merged Trash → 8-class YOLO conversion"


def has_provenance(output_root: Path) -> bool:
    """Return True when ``output_root`` was produced by this converter.

    Two independent signals must agree: the generated report carries our exact
    title, and ``data.yaml`` declares exactly our eight class names. Sharing
    entry *names* is not enough.
    """
    try:
        report = (output_root / "conversion_report.md").read_text(encoding="utf-8")
        declared = yaml.safe_load((output_root / "data.yaml").read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    if not report.lstrip().startswith(REPORT_TITLE):
        return False
    names = declared.get("names") if isinstance(declared, dict) else None
    if isinstance(names, dict):
        names = [names[index] for index in sorted(names)]
    return names == OUTPUT_NAMES


def validate_output(output_root: Path, raw_root: Path) -> None:
    """Raise unless ``output_root`` is a safe destination. Never mutates anything."""
    resolved_output = output_root.resolve()
    resolved_raw = raw_root.resolve()

    if resolved_output == resolved_raw or resolved_raw in resolved_output.parents:
        raise ConversionError(
            f"refusing to write inside the read-only export: output {resolved_output} "
            f"is {resolved_raw} or below it"
        )
    if resolved_output in resolved_raw.parents:
        raise ConversionError(
            f"refusing to replace a directory that contains the read-only export: output "
            f"{resolved_output} is an ancestor of {resolved_raw}, so a replace would delete it"
        )
    if output_root.exists() and not output_root.is_dir():
        raise ConversionError(f"output path exists and is not a directory: {output_root}")
    if not output_root.is_dir():
        return

    foreign = sorted(entry.name for entry in output_root.iterdir() if entry.name not in OWNED_ENTRIES)
    if foreign:
        raise ConversionError(
            f"refusing to use {output_root} as an output directory: it also contains "
            f"{len(foreign)} entr{'y' if len(foreign) == 1 else 'ies'} this converter does not own "
            f"({', '.join(foreign[:5])}{', ...' if len(foreign) > 5 else ''}). "
            "Pick an empty directory or one produced by a previous run."
        )
    if any((output_root / name).exists() for name in OWNED_ENTRIES) and not has_provenance(output_root):
        raise ConversionError(
            f"refusing to replace {output_root}: it holds entries named like this converter's "
            "output but carries no provenance signature (report title and class names do not "
            "match). It may belong to another dataset. Delete it yourself if it is stale."
        )


def probe_writable(output_root: Path) -> None:
    """Raise unless the nearest existing ancestor can be written to.

    The previous dataset is removed only after a complete replacement has been
    staged beside it, and staging needs the parent. Checking this in ``--check``
    keeps its verdict equal to what a real run would find.
    """
    probe = output_root.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if not os.access(probe, os.W_OK):
        raise ConversionError(f"cannot create the output directory: {probe} is not writable")


def clear_owned(output_root: Path) -> None:
    """Remove this converter's own entries from ``output_root``.

    Runs only after a complete replacement has been staged, so an interrupt can
    never trade a good dataset for a partial one.
    """
    if not output_root.is_dir():
        return
    present = [name for name in OWNED_ENTRIES if (output_root / name).exists()]
    if not present:
        return
    if not has_provenance(output_root):
        raise ConversionError(f"refusing to remove {output_root}: provenance signature is missing")
    LOGGER.info("replacing %s in %s", ", ".join(present), output_root)
    for name in present:
        target = output_root / name
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()


