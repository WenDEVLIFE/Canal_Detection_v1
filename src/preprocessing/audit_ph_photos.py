"""Audit phone photos collected for the Philippine canal dataset.

Checks naming, resolution, blur, near-duplicates and EXIF, then writes a manifest and a
short report. Intended to run before annotation, so no time is wasted labelling unusable
images.

Usage:
    python -m src.preprocessing.audit_ph_photos
    python -m src.preprocessing.audit_ph_photos --root datasets/raw/ph_canals
"""

import argparse
import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parents[2]

DEFAULT_ROOT = ROOT_DIR / "datasets/raw/ph_canals"

REPORT_DIR = ROOT_DIR / "reports/ph_canals_audit"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

NAME_PATTERN = re.compile(r"^(?P<canal>[a-z0-9\-]+)_(?P<date>\d{8})_(?P<seq>\d{3})$")

BLUR_THRESHOLD = 60.0

MIN_SHORT_SIDE = 640

HASH_SIZE = 8

HAMMING_LINK = 6


def dhash(image, size=HASH_SIZE):
    """Return a 64-bit difference hash for an image."""

    grey = image.convert("L").resize((size + 1, size), Image.LANCZOS)

    array = np.asarray(grey, dtype=np.int16)

    bits = (array[:, 1:] > array[:, :-1]).flatten()

    value = 0

    for bit in bits:

        value = (value << 1) | int(bit)

    return value


def laplacian_variance(image):
    """Approximate focus measure without OpenCV."""

    grey = np.asarray(image.convert("L").resize((320, 320)), dtype=np.float32)

    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)

    padded = np.pad(grey, 1, mode="edge")

    response = np.zeros_like(grey)

    for dy in range(3):

        for dx in range(3):

            weight = kernel[dy, dx]

            if weight == 0:

                continue

            response += weight * padded[dy:dy + grey.shape[0], dx:dx + grey.shape[1]]

    return float(response.var())


def find_groups(hashes):
    """Union-find over near-identical hashes."""

    parent = list(range(len(hashes)))

    def find(index):

        while parent[index] != index:

            parent[index] = parent[parent[index]]

            index = parent[index]

        return index

    def union(first, second):

        root_first, root_second = find(first), find(second)

        if root_first != root_second:

            parent[root_second] = root_first

    for i in range(len(hashes)):

        for j in range(i + 1, len(hashes)):

            if bin(hashes[i] ^ hashes[j]).count("1") <= HAMMING_LINK:

                union(i, j)

    groups = defaultdict(list)

    for index in range(len(hashes)):

        groups[find(index)].append(index)

    return groups


def audit(root):
    """Collect one record per image under the dataset root."""

    images = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:

        raise SystemExit(f"No images found under {root}")

    records = []

    for path in images:

        relative = path.relative_to(root)

        folder = relative.parts[0] if len(relative.parts) > 1 else ""

        match = NAME_PATTERN.match(path.stem)

        canal = match.group("canal") if match else ""

        capture_date = match.group("date") if match else ""

        with Image.open(path) as image:

            width, height = image.size

            exif = image.getexif()

            has_gps = bool(exif and (exif.get(34853) or exif.get(0x8825)))

            hash_value = dhash(image)

            focus = laplacian_variance(image)

        records.append({
            "file": str(relative).replace("\\", "/"),
            "folder": folder,
            "canal": canal,
            "date": capture_date,
            "width": width,
            "height": height,
            "short_side": min(width, height),
            "focus": round(focus, 1),
            "name_ok": bool(match),
            "has_exif": bool(exif),
            "has_gps": has_gps,
            "hash": hash_value,
        })

    return records


def summarise(records):
    """Return the human-readable findings."""

    groups = find_groups([record["hash"] for record in records])

    group_of = {}

    for group_id, indexes in enumerate(groups.values()):

        for index in indexes:

            group_of[index] = group_id

    for index, record in enumerate(records):

        record["duplicate_group"] = group_of[index]

    duplicates = [indexes for indexes in groups.values() if len(indexes) > 1]

    leaky_groups = 0

    for indexes in duplicates:

        canals = {records[index]["canal"] for index in indexes if records[index]["canal"]}

        if len(canals) > 1:

            leaky_groups += 1

    canals = Counter(record["canal"] for record in records if record["canal"])

    return {
        "images": len(records),
        "folders": dict(Counter(record["folder"] for record in records)),
        "canals": dict(canals),
        "canal_count": len(canals),
        "bad_names": [record["file"] for record in records if not record["name_ok"]],
        "low_resolution": [record["file"] for record in records if record["short_side"] < MIN_SHORT_SIDE],
        "blurry": [record["file"] for record in records if record["focus"] < BLUR_THRESHOLD],
        "duplicate_groups": len(duplicates),
        "images_in_duplicate_groups": sum(len(indexes) for indexes in duplicates),
        "groups_spanning_canals": leaky_groups,
        "with_gps": [record["file"] for record in records if record["has_gps"]],
    }


def write_outputs(records, summary, output_dir):
    """Persist the manifest and the report."""

    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "manifest.csv"

    fieldnames = [
        "file", "folder", "canal", "date", "width", "height", "short_side",
        "focus", "name_ok", "has_exif", "has_gps", "duplicate_group",
    ]

    with manifest_path.open("w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")

        writer.writeheader()

        writer.writerows(records)

    report_path = output_dir / "audit.md"

    lines = ["# Philippine canal photo audit", ""]

    lines.append(f"Total images: {summary['images']}")

    lines.append(f"Distinct canals: {summary['canal_count']}")

    lines.append("")

    lines.append("## By folder")

    for folder, count in sorted(summary["folders"].items()):

        lines.append(f"- `{folder or '(root)'}`: {count}")

    lines.append("")

    lines.append("## By canal")

    for canal, count in sorted(summary["canals"].items()):

        lines.append(f"- `{canal}`: {count}")

    lines.append("")

    def block(title, items):

        lines.append(f"## {title}: {len(items)}")

        for item in items[:20]:

            lines.append(f"- {item}")

        if len(items) > 20:

            lines.append(f"- ... and {len(items) - 20} more")

        lines.append("")

    block("Bad file names", summary["bad_names"])

    block("Low resolution (short side < 640)", summary["low_resolution"])

    block("Probably blurry", summary["blurry"])

    block("Containing GPS", summary["with_gps"])

    lines.append(f"## Duplicate groups: {summary['duplicate_groups']}")

    lines.append("")

    lines.append(f"Images inside duplicate groups: {summary['images_in_duplicate_groups']}")

    lines.append("")

    lines.append(f"Duplicate groups spanning different canals: {summary['groups_spanning_canals']}")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return manifest_path, report_path


def main():
    """Run the audit and print the summary."""

    parser = argparse.ArgumentParser(description="Audit collected canal photos")

    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)

    parser.add_argument("--output", type=Path, default=REPORT_DIR)

    arguments = parser.parse_args()

    if not arguments.root.is_dir():

        raise SystemExit(f"Photo root not found: {arguments.root}")

    records = audit(arguments.root)

    summary = summarise(records)

    manifest_path, report_path = write_outputs(records, summary, arguments.output)

    print("PHOTO AUDIT")

    print(f"  images            {summary['images']}")

    print(f"  folders           {summary['folders']}")

    print(f"  distinct canals   {summary['canal_count']}")

    print(f"  bad names         {len(summary['bad_names'])}")

    print(f"  low resolution    {len(summary['low_resolution'])}")

    print(f"  probably blurry   {len(summary['blurry'])}")

    print(f"  duplicate groups  {summary['duplicate_groups']} (spanning canals: {summary['groups_spanning_canals']})")

    print(f"  with GPS          {len(summary['with_gps'])}")

    print(f"\nmanifest: {manifest_path}")

    print(f"report:   {report_path}")


if __name__ == "__main__":

    main()
