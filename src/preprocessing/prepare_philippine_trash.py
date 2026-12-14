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

Collection, writing and the command line come in later commits.
"""

from __future__ import annotations
import logging
import re
from collections import Counter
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


