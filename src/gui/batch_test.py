"""Batch-test a detector over a folder of photos and build a contact sheet.

Purpose: judge many phone photos at a glance instead of opening them one by one.

Usage:
    python -m src.gui.batch_test --mode waste --source datasets/raw/ph_canals/incoming
    python -m src.gui.batch_test --mode damage --source test/test_images/damage
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from src.assessment.condition_assessment import ConditionAssessment
from src.assessment.coverage import calculate_damage_coverage

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

CELL = 420

PAD = 8

CAPTION = 22


def load_detector(mode):
    """Return the detector for the requested mode."""

    if mode == "damage":

        from src.inference.damage_detector import DamageDetector

        return DamageDetector()

    from src.inference.waste_detector import WasteDetector

    return WasteDetector()


def annotate(frame, detections):
    """Draw boxes and confidence labels onto a copy of the frame."""

    canvas = frame.copy()

    for detection in detections:

        box = detection["bounding_box"]

        colour = (0, 200, 255) if detection["class_name"].endswith("1") else (255, 120, 0)

        if detection["class_name"] == "floater":
            colour = (0, 200, 255)

        x1, y1 = int(box["x1"]), int(box["y1"])

        x2, y2 = int(box["x2"]), int(box["y2"])

        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 3)

        cv2.putText(
            canvas,
            f"{detection['class_name']} {detection['confidence']:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            colour,
            2,
        )

    return canvas


def fit(image, size):
    """Resize keeping aspect ratio and pad to a square cell."""

    height, width = image.shape[:2]

    scale = size / max(height, width)

    resized = cv2.resize(image, (int(width * scale), int(height * scale)))

    canvas = np.full((size, size, 3), 24, dtype=np.uint8)

    top = (size - resized.shape[0]) // 2

    left = (size - resized.shape[1]) // 2

    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized

    return canvas


def build_contact_sheet(rows, output_path, columns=3):
    """Compose the annotated thumbnails into one PNG."""

    if not rows:

        return None

    count = len(rows)

    columns = min(columns, count)

    rows_count = (count + columns - 1) // columns

    cell_height = CELL + CAPTION

    sheet = Image.new("RGB", (columns * CELL, rows_count * cell_height), (24, 24, 24))

    draw = ImageDraw.Draw(sheet)

    font = ImageFont.load_default()

    for index, row in enumerate(rows):

        column = index % columns

        line = index // columns

        x = column * CELL

        y = line * cell_height

        rgb = cv2.cvtColor(row["thumb"], cv2.COLOR_BGR2RGB)

        sheet.paste(Image.fromarray(rgb), (x, y + CAPTION))

        draw.text(
            (x + PAD, y + 4),
            row["caption"],
            fill=(235, 235, 235),
            font=font,
        )

    sheet.save(output_path)

    return output_path


def main():
    """Run the batch test."""

    parser = argparse.ArgumentParser(description="Batch-test a detector over a folder")

    parser.add_argument("--mode", choices=["damage", "waste"], required=True)

    parser.add_argument("--source", type=Path, required=True)

    parser.add_argument("--out", type=Path, default=None)

    parser.add_argument("--conf", type=float, default=None)

    parser.add_argument("--columns", type=int, default=3)

    arguments = parser.parse_args()

    if not arguments.source.is_dir():

        raise SystemExit(f"Source folder not found: {arguments.source}")

    images = sorted(
        path
        for path in arguments.source.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:

        raise SystemExit(f"No images found in {arguments.source}")

    output_dir = arguments.out or (ROOT_DIR / "reports/batch_test" / arguments.mode)

    output_dir.mkdir(parents=True, exist_ok=True)

    detector = load_detector(arguments.mode)

    engine = ConditionAssessment()

    rows = []

    records = []

    for path in images:

        frame = cv2.imread(str(path))

        if frame is None:

            print(f"skip (unreadable): {path.name}")

            continue

        response, _ = detector.detect_frame(frame, annotate=False)

        detections = response["detections"]

        coverage = calculate_damage_coverage(
            detections, response["image_width"], response["image_height"]
        )

        assessment = engine.assess(
            mode=arguments.mode, detections=detections, coverage=coverage
        )

        annotated = annotate(frame, detections)

        cv2.imwrite(str(output_dir / f"annotated_{path.stem}.jpg"), annotated)

        top = max((d["confidence"] for d in detections), default=0.0)

        caption = f"{path.name[:34]} | {len(detections)} det | {top:.2f}"

        rows.append({"thumb": fit(annotated, CELL), "caption": caption})

        records.append({
            "file": path.name,
            "detections": len(detections),
            "top_confidence": round(top, 3),
            "coverage_ratio": round(coverage["total_coverage_ratio"], 4),
            "status": assessment["status"],
            "severity": assessment["severity"] or "",
        })

        print(f"  {path.name[:48]:48s} det={len(detections):3d} top={top:.3f} "
              f"cov={coverage['total_coverage_ratio']:.4f} {assessment['status']}")

    sheet = build_contact_sheet(rows, output_dir / "contact_sheet.png", arguments.columns)

    csv_path = output_dir / "summary.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=list(records[0].keys()))

        writer.writeheader()

        writer.writerows(records)

    total = len(records)

    with_detection = sum(1 for record in records if record["detections"] > 0)

    print("\nBATCH SUMMARY")

    print(f"  images            {total}")

    print(f"  with detections   {with_detection}")

    print(f"  without           {total - with_detection}")

    print(f"  contact sheet     {sheet}")

    print(f"  csv               {csv_path}")


if __name__ == "__main__":

    main()
