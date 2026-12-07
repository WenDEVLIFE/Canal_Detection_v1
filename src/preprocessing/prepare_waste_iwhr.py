"""Convert the IWHR floater packages (Pascal VOC) into a leakage-aware YOLO dataset.

The two IWHR packages ship independent ``0001 … 1500`` sequences, so their file
names collide. Every output file is therefore prefixed with its package tag
(``p1_0001.jpg`` / ``p2_0001.jpg``). Frames were sampled roughly every 20 video
frames, so perceptually similar frames are grouped with a dHash and whole groups
are assigned to a split atomically; no group crosses a split boundary.

Only the standard library and Pillow are used: no OpenCV, no Ultralytics, so the
conversion can run before any training dependency is installed. Raw archives are
read-only. Output goes to ``datasets/processed/waste_iwhr/``.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, UnidentifiedImageError

LOGGER = logging.getLogger("prepare_waste_iwhr")

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "datasets" / "processed" / "waste_iwhr"

#: Package tag -> package root. Each root must contain JPEGImages/ and Annotations/.
PACKAGES: dict[str, Path] = {
    "p1": Path("/home/administrator/iwr_dl/extracted/IWHR_AI_Lable_Floater_V1-package1"),
    "p2": Path("/home/administrator/iwr_dl/extracted2/IWHR_AI_Lable_Floater_V1-package2"),
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAME = "floater"
CLASS_ID = 0
#: dHash Hamming distance at or below which two frames are considered related.
DHASH_THRESHOLD = 6
SPLIT_FRACTIONS = {"train": 0.80, "val": 0.10, "test": 0.10}
SPLIT_ORDER = ("train", "val", "test")
SPLIT_SEED = 42
MANIFEST_FIELDS = [
    "filename",
    "source_package",
    "original_stem",
    "width",
    "height",
    "sha256",
    "dhash",
    "group_id",
    "split",
    "box_count",
]


@dataclass
class Sample:
    """One image/XML pair with its derived metadata and YOLO label lines."""

    name: str
    source_package: str
    original_stem: str
    image_path: Path
    width: int
    height: int
    sha256: str
    dhash: int
    lines: list[str] = field(default_factory=list)
    boxes: int = 0
    group_id: str = ""
    split: str = ""


@dataclass
class ConversionStats:
    """Mutable counters so nothing is dropped silently."""

    missing_boxes: int = 0
    clipped_boxes: int = 0
    degenerate_boxes: int = 0
    unknown_class_boxes: int = 0
    unparsable_boxes: int = 0
    excluded_empty: list[str] = field(default_factory=list)
    corrupt_images: list[str] = field(default_factory=list)
    size_mismatches: list[str] = field(default_factory=list)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash_of(image: Image.Image) -> int:
    """64-bit difference hash: 8x8 comparisons of horizontally adjacent pixels."""

    small = image.convert("L").resize((9, 8))
    # tobytes() is the raw "L" pixel buffer: width*height bytes, indexable as ints.
    pixels = small.tobytes()
    value = 0
    for row in range(8):
        for column in range(8):
            left = pixels[row * 9 + column]
            right = pixels[row * 9 + column + 1]
            value = (value << 1) | int(right > left)
    return value


def hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def as_int(text: str | None, field_name: str, source: Path) -> int:
    if text is None:
        raise ValueError(f"{source}: missing <{field_name}>")
    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(f"{source}: non-numeric <{field_name}>={text!r}") from error
    if not value.is_integer():
        raise ValueError(f"{source}: non-integer <{field_name}>={text!r}")
    return int(value)


def index_package(tag: str, base: Path) -> dict[str, tuple[Path, Path]]:
    """Return stem -> (image, XML) for one package and fail on any pairing gap."""

    image_dir = base / "JPEGImages"
    annotation_dir = base / "Annotations"
    if not image_dir.is_dir() or not annotation_dir.is_dir():
        raise RuntimeError(f"{tag}: expected JPEGImages/ and Annotations/ under {base}")

    images: dict[str, Path] = {}
    for path in sorted(image_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.stem in images:
            raise RuntimeError(f"{tag}: duplicate image stem {path.stem!r} ({path.name})")
        images[path.stem] = path

    annotations: dict[str, Path] = {}
    for path in sorted(annotation_dir.glob("*.xml")):
        if path.stem in annotations:
            raise RuntimeError(f"{tag}: duplicate annotation stem {path.stem!r} ({path.name})")
        annotations[path.stem] = path

    missing_annotation = sorted(set(images) - set(annotations))
    missing_image = sorted(set(annotations) - set(images))
    if missing_annotation or missing_image:
        raise RuntimeError(
            f"{tag}: {len(missing_annotation)} image(s) without XML "
            f"{missing_annotation[:5]}, {len(missing_image)} XML without image "
            f"{missing_image[:5]}"
        )
    return {stem: (images[stem], annotations[stem]) for stem in sorted(annotations)}


def count_source_objects(stats: ConversionStats) -> int:
    """Count <object> elements in the raw XML, tolerating unparsable files."""

    total = 0
    for tag, base in PACKAGES.items():
        directory = base / "Annotations"
        if not directory.is_dir():
            continue
        for xml_path in sorted(directory.glob("*.xml")):
            try:
                total += len(ET.parse(xml_path).getroot().findall("object"))
            except ET.ParseError as error:
                stats.corrupt_images.append(f"{tag}:{xml_path.name}: {error}")
    return total


def parse_voc(xml_path: Path, width: int, height: int, stats: ConversionStats) -> list[str]:
    """Convert one VOC file to YOLO lines, clipping boxes to the image bounds."""

    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"{xml_path}: missing <size>")
    xml_width = as_int(size.findtext("width"), "width", xml_path)
    xml_height = as_int(size.findtext("height"), "height", xml_path)
    if (xml_width, xml_height) != (width, height):
        stats.size_mismatches.append(
            f"{xml_path.name}: XML {xml_width}x{xml_height} vs image {width}x{height}"
        )
        raise ValueError(
            f"{xml_path}: XML size {xml_width}x{xml_height} disagrees with image {width}x{height}"
        )

    lines: list[str] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name != CLASS_NAME:
            stats.unknown_class_boxes += 1
            continue
        box = obj.find("bndbox")
        if box is None:
            stats.unparsable_boxes += 1
            continue
        raw = [box.findtext(key) for key in ("xmin", "ymin", "xmax", "ymax")]
        if any(value is None for value in raw):
            stats.unparsable_boxes += 1
            continue
        try:
            x_min, y_min, x_max, y_max = (float(value) for value in raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            stats.unparsable_boxes += 1
            continue

        clipped = (
            min(max(x_min, 0.0), float(width)),
            min(max(y_min, 0.0), float(height)),
            min(max(x_max, 0.0), float(width)),
            min(max(y_max, 0.0), float(height)),
        )
        if clipped != (x_min, y_min, x_max, y_max):
            stats.clipped_boxes += 1
        x1, y1, x2, y2 = clipped
        box_width = x2 - x1
        box_height = y2 - y1
        if box_width <= 0.0 or box_height <= 0.0:
            stats.degenerate_boxes += 1
            continue

        center_x = (x1 + x2) / 2.0 / width
        center_y = (y1 + y2) / 2.0 / height
        norm_width = box_width / width
        norm_height = box_height / height
        lines.append(
            f"{CLASS_ID} {center_x:.6f} {center_y:.6f} {norm_width:.6f} {norm_height:.6f}"
        )
    return lines


def collect_samples(stats: ConversionStats) -> list[Sample]:
    """Build every sample, counting corrupt images instead of dropping them quietly."""

    samples: list[Sample] = []
    for tag, base in PACKAGES.items():
        pairs = index_package(tag, base)
        for stem in sorted(pairs):
            image_path, xml_path = pairs[stem]
            name = f"{tag}_{image_path.stem}{image_path.suffix.lower()}"
            try:
                with Image.open(image_path) as image:
                    image.load()
                    width, height = image.size
                    perceptual_hash = dhash_of(image)
            except (UnidentifiedImageError, OSError) as error:
                stats.corrupt_images.append(f"{tag}:{image_path.name}: {error}")
                continue
            try:
                lines = parse_voc(xml_path, width, height, stats)
            except (ET.ParseError, ValueError) as error:
                stats.corrupt_images.append(f"{tag}:{xml_path.name}: {error}")
                continue
            if not lines:
                stats.excluded_empty.append(name)
                continue
            samples.append(
                Sample(
                    name=name,
                    source_package=tag,
                    original_stem=image_path.stem,
                    image_path=image_path,
                    width=width,
                    height=height,
                    sha256=sha256_of(image_path),
                    dhash=perceptual_hash,
                    lines=lines,
                    boxes=len(lines),
                )
            )
    samples.sort(key=lambda sample: sample.name)
    return samples


def group_samples(samples: list[Sample], threshold: int = DHASH_THRESHOLD) -> list[list[Sample]]:
    """Union-find perceptual groups over a deterministic sample ordering."""

    parent = list(range(len(samples)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            # Keep the lowest index as the root so group ids stay stable.
            if left_root < right_root:
                parent[right_root] = left_root
            else:
                parent[left_root] = right_root

    for left_index in range(len(samples)):
        left_hash = samples[left_index].dhash
        for right_index in range(left_index + 1, len(samples)):
            if hamming(left_hash, samples[right_index].dhash) <= threshold:
                union(left_index, right_index)

    buckets: dict[int, list[Sample]] = defaultdict(list)
    for index, sample in enumerate(samples):
        buckets[find(index)].append(sample)
    groups = [buckets[root] for root in sorted(buckets)]
    for group_id, members in enumerate(groups, start=1):
        for member in members:
            member.group_id = f"g{group_id:04d}"
    return groups


def assign_splits(groups: list[list[Sample]], total: int) -> dict[str, int]:
    """Seeded shuffle of whole groups, then cumulative 80/10/10 image boundaries.

    Groups are never split. A plain size-descending order would fill train with
    every multi-image group first and leave val/test with singletons only, which
    makes the evaluation splits unrepresentative of the training distribution.
    """

    rng = random.Random(SPLIT_SEED)
    ordered = list(groups)
    rng.shuffle(ordered)

    assigned = Counter()
    cumulative = 0
    for group in ordered:
        midpoint = (cumulative + len(group) / 2) / total
        if midpoint < SPLIT_FRACTIONS["train"]:
            split = "train"
        elif midpoint < SPLIT_FRACTIONS["train"] + SPLIT_FRACTIONS["val"]:
            split = "val"
        else:
            split = "test"
        for member in group:
            member.split = split
        assigned[split] += len(group)
        cumulative += len(group)
    return dict(assigned)


def reset_directories() -> None:
    """Remove stale images/labels from a previous run so counts stay truthful."""

    for sub in ("images", "labels"):
        path = OUTPUT_ROOT / sub
        if path.exists():
            LOGGER.warning("removing stale output directory %s", path)
            shutil.rmtree(path)
    for split in SPLIT_ORDER:
        (OUTPUT_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)


def write_dataset(samples: list[Sample]) -> None:
    for sample in samples:
        image_out = OUTPUT_ROOT / "images" / sample.split / sample.name
        label_out = OUTPUT_ROOT / "labels" / sample.split / f"{Path(sample.name).stem}.txt"
        shutil.copy2(sample.image_path, image_out)
        label_out.write_text("\n".join(sample.lines) + "\n", encoding="utf-8")


def write_data_yaml() -> Path:
    dataset_path = OUTPUT_ROOT.resolve().as_posix()
    if not dataset_path.startswith("/mnt/c/"):
        LOGGER.warning(
            "expected a WSL /mnt/c dataset path, got %s; writing it anyway", dataset_path
        )
    text = f"""# YOLO dataset configuration for the CanalGuard floater detector (IWHR packages 1+2).
#
# Single class: `floater`. Frames were sampled every ~20 video frames, so splits
# are grouped by 8x8 dHash similarity (Hamming <= {DHASH_THRESHOLD}) and a group is
# never spread across train/val/test.
#
# `path` MUST be absolute: Ultralytics resolves a relative `path` against its own
# datasets_dir setting, not against this file's location, so a relative value
# silently points at the wrong directory.
#
# This file lives under datasets/ (gitignored), so it is machine-local.

path: {dataset_path}
train: images/train
val: images/val
test: images/test

nc: 1
names:
  0: {CLASS_NAME}
"""
    path = OUTPUT_ROOT / "data.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def write_manifest(samples: list[Sample]) -> Path:
    path = OUTPUT_ROOT / "manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for sample in samples:
            writer.writerow(
                {
                    "filename": sample.name,
                    "source_package": sample.source_package,
                    "original_stem": sample.original_stem,
                    "width": sample.width,
                    "height": sample.height,
                    "sha256": sample.sha256,
                    "dhash": f"{sample.dhash:016x}",
                    "group_id": sample.group_id,
                    "split": sample.split,
                    "box_count": sample.boxes,
                }
            )
    return path


def summarize(
    samples: list[Sample], groups: list[list[Sample]], stats: ConversionStats, original_boxes: int
) -> dict:
    split_images = Counter(sample.split for sample in samples)
    split_boxes = Counter()
    for sample in samples:
        split_boxes[sample.split] += sample.boxes
    sizes = Counter(f"{sample.width}x{sample.height}" for sample in samples)
    duplicates = Counter(sample.sha256 for sample in samples)
    kept_boxes = sum(sample.boxes for sample in samples)
    multi = [group for group in groups if len(group) > 1]
    group_sizes = {group[0].group_id: len(group) for group in groups}
    groups_per_split: dict[str, set[str]] = defaultdict(set)
    multi_images_per_split: Counter = Counter()
    for sample in samples:
        groups_per_split[sample.split].add(sample.group_id)
        if group_sizes[sample.group_id] > 1:
            multi_images_per_split[sample.split] += 1
    return {
        "images": len(samples),
        "boxes_original": original_boxes,
        "boxes_kept": kept_boxes,
        "boxes_dropped": original_boxes - kept_boxes,
        "split_images": dict(split_images),
        "split_boxes": dict(split_boxes),
        "split_groups": {split: len(ids) for split, ids in groups_per_split.items()},
        "split_multi_images": dict(multi_images_per_split),
        "groups": len(groups),
        "largest_group": max((len(group) for group in groups), default=0),
        "multi_image_groups": len(multi),
        "images_in_multi_groups": sum(len(group) for group in multi),
        "size_distribution": dict(sorted(sizes.items())),
        "exact_duplicate_images": sum(count - 1 for count in duplicates.values() if count > 1),
        "clipped_boxes": stats.clipped_boxes,
        "degenerate_boxes": stats.degenerate_boxes,
        "unknown_class_boxes": stats.unknown_class_boxes,
        "unparsable_boxes": stats.unparsable_boxes,
        "excluded_empty_images": len(stats.excluded_empty),
        "corrupt_images": len(stats.corrupt_images),
        "size_mismatches": len(stats.size_mismatches),
    }


def write_report(summary: dict, stats: ConversionStats, groups: list[list[Sample]]) -> Path:
    multi = [group for group in groups if len(group) > 1]
    largest = max(groups, key=len, default=[])
    lines = [
        "# IWHR floater -> YOLO conversion report",
        "",
        f"- Packages: `{PACKAGES['p1']}`, `{PACKAGES['p2']}`",
        f"- Output: `{OUTPUT_ROOT.as_posix()}`",
        f"- Class: `{CLASS_ID}: {CLASS_NAME}` (single class)",
        f"- dHash grouping: 8x8, Hamming <= {DHASH_THRESHOLD}, union-find, atomic group split",
        f"- Split seed: {SPLIT_SEED} (seeded group shuffle, cumulative 80/10/10 image boundaries)",
        "",
        "## Images and boxes",
        "",
        "| split | images | boxes | groups | images in multi-image groups |",
        "|---|---:|---:|---:|---:|",
    ]
    for split in SPLIT_ORDER:
        lines.append(
            f"| {split} | {summary['split_images'].get(split, 0)} "
            f"| {summary['split_boxes'].get(split, 0)} "
            f"| {summary['split_groups'].get(split, 0)} "
            f"| {summary['split_multi_images'].get(split, 0)} |"
        )
    lines += [
        f"| **total** | **{summary['images']}** | **{summary['boxes_kept']}** "
        f"| **{summary['groups']}** | **{summary['images_in_multi_groups']}** |",
        "",
        f"- Boxes in the source XML: {summary['boxes_original']}",
        f"- Boxes kept: {summary['boxes_kept']}",
        f"- Boxes dropped (zero area after clipping): {summary['degenerate_boxes']}",
        f"- Boxes clipped to the image bounds: {summary['clipped_boxes']}",
        f"- Boxes dropped for an unknown class name: {summary['unknown_class_boxes']}",
        f"- Boxes dropped as unparsable: {summary['unparsable_boxes']}",
        f"- Images excluded for having zero valid boxes: {summary['excluded_empty_images']}",
        f"- Corrupt or unreadable files: {summary['corrupt_images']}",
        f"- XML/image size mismatches: {summary['size_mismatches']}",
        f"- Exact duplicate images (sha256, not removed): {summary['exact_duplicate_images']}",
        "",
        "## Perceptual groups",
        "",
        f"- Groups: {summary['groups']}",
        f"- Multi-image groups: {summary['multi_image_groups']}",
        f"- Images inside multi-image groups: {summary['images_in_multi_groups']}",
        f"- Largest group: {len(largest)} images ({largest[0].group_id if largest else 'n/a'})",
        f"- Singletons: {summary['groups'] - summary['multi_image_groups']}",
        "",
        "## Group size distribution",
        "",
        "| group size | groups |",
        "|---:|---:|",
    ]
    for size, count in sorted(Counter(len(group) for group in groups).items()):
        lines.append(f"| {size} | {count} |")
    lines += [
        "",
        "## Image sizes",
        "",
        "| width x height | images |",
        "|---|---:|",
    ]
    for size, count in summary["size_distribution"].items():
        lines.append(f"| {size} | {count} |")
    if stats.excluded_empty:
        lines += ["", "## Images excluded (zero valid boxes)", ""]
        lines += [f"- `{name}`" for name in stats.excluded_empty[:50]]
    if stats.corrupt_images:
        lines += ["", "## Corrupt or unreadable files", ""]
        lines += [f"- `{entry}`" for entry in stats.corrupt_images[:50]]
    lines += [
        "",
        "## Split integrity",
        "",
        "Every `group_id` occurs in exactly one split; verification re-reads the written",
        "labels and the manifest rather than trusting the conversion pass.",
        "",
    ]
    path = OUTPUT_ROOT / "conversion_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    stats = ConversionStats()
    original_boxes = count_source_objects(stats)

    samples = collect_samples(stats)
    groups = group_samples(samples)
    assigned = assign_splits(groups, len(samples))

    reset_directories()
    write_dataset(samples)
    write_data_yaml()
    write_manifest(samples)
    summary = summarize(samples, groups, stats, original_boxes)
    report = write_report(summary, stats, groups)

    LOGGER.info("images=%d boxes=%d/%d", summary["images"], summary["boxes_kept"], original_boxes)
    LOGGER.info("splits=%s", assigned)
    LOGGER.info("groups=%d largest=%d", summary["groups"], summary["largest_group"])
    LOGGER.info("report=%s", report)


if __name__ == "__main__":
    main()
