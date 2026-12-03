
"""Pixel-accurate damage coverage aggregation for CanalGuard AI.

Detectors emit many overlapping boxes for the same physical defect.  Summing
their areas over-counts every shared pixel and inflates severity, so this
module rasterises the accepted boxes and counts each pixel at most once.

Design notes:

1. A single ``(image_height, image_width)`` label buffer of ``np.int16`` holds
   every class at once.  Class ``id`` is stored as ``id + 1`` and ``0`` means
   background.  One buffer keeps the memory cost flat as the number of classes
   grows, instead of allocating and keeping one mask per class.
2. Pixel totals come from a single ``np.bincount`` over the flattened buffer,
   so counting is O(pixels) and independent of the class count.
3. Boxes are clipped to the frame before stamping.  Detectors work on
   letterboxed images, so unletterboxed coordinates can land slightly outside
   the frame.  A box entirely outside the frame is skipped, never counted.
4. Cross-class overlaps are resolved deterministically: accepted detections
   are stamped in ascending ``class_id`` order, so in a shared region the
   higher ``class_id`` wins.  This makes the classes a partition of the covered
   pixels, which means ``sum(per_class[*].coverage_pixels)`` is exactly
   ``total_coverage_pixels``.
"""

import math

import numpy as np


# ============================================================
# VALIDATION HELPERS
# ============================================================

def validate_dimension(value, name):
    """Return a dimension as an int, or raise ValueError if unusable."""

    if isinstance(value, bool):

        raise ValueError(
            f"{name} must be a positive integer."
        )

    if isinstance(value, int):

        dimension = value

    elif isinstance(value, float) and value.is_integer():

        dimension = int(value)

    else:

        raise ValueError(
            f"{name} must be a positive integer."
        )

    if dimension <= 0:

        raise ValueError(
            f"{name} must be a positive integer."
        )

    return dimension


def coerce_detection(detection):
    """Return a validated copy of a detection, or None if unusable."""

    if not isinstance(detection, dict):

        return None

    bounding_box = detection.get("bounding_box")

    if not isinstance(bounding_box, dict):

        return None

    try:

        x1 = float(bounding_box["x1"])
        y1 = float(bounding_box["y1"])
        x2 = float(bounding_box["x2"])
        y2 = float(bounding_box["y2"])

        class_id = int(detection["class_id"])

        confidence = float(detection["confidence"])

    except (KeyError, TypeError, ValueError):

        return None

    if not all(math.isfinite(value) for value in (x1, y1, x2, y2, confidence)):

        return None

    return {
        "class_id": class_id,
        "class_name": str(detection.get("class_name", "")),
        "confidence": confidence,
        "bounding_box": {
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
        },
    }


def clip_box_to_frame(bounding_box, image_width, image_height):
    """Clip a box to the frame and return integer pixel edges, or None."""

    x1 = min(max(bounding_box["x1"], 0.0), float(image_width))
    y1 = min(max(bounding_box["y1"], 0.0), float(image_height))
    x2 = min(max(bounding_box["x2"], 0.0), float(image_width))
    y2 = min(max(bounding_box["y2"], 0.0), float(image_height))

    pixel_x1 = min(max(int(round(x1)), 0), image_width)
    pixel_y1 = min(max(int(round(y1)), 0), image_height)
    pixel_x2 = min(max(int(round(x2)), 0), image_width)
    pixel_y2 = min(max(int(round(y2)), 0), image_height)

    if pixel_x2 <= pixel_x1 or pixel_y2 <= pixel_y1:

        return None

    return {
        "x1": pixel_x1,
        "y1": pixel_y1,
        "x2": pixel_x2,
        "y2": pixel_y2,
    }


# ============================================================
# COVERAGE AGGREGATION
# ============================================================

def calculate_damage_coverage(detections, image_width, image_height):
    """Count damage pixels per class, each pixel at most once.

    Detections are validated, clipped to the frame, then stamped into a single
    integer label buffer in ascending ``class_id`` order.  In overlapping
    regions the higher ``class_id`` therefore owns the shared pixels, and
    ``sum(per_class[*].coverage_pixels) == total_coverage_pixels``.

    Args:
        detections: Iterable of detection dicts with ``class_id``,
            ``class_name``, ``confidence`` and a pixel-space ``bounding_box``.
        image_width: Frame width in pixels; must be a positive integer.
        image_height: Frame height in pixels; must be a positive integer.

    Returns:
        A dict with the frame size, total coverage pixels / ratio / percentage
        and an ordered ``per_class`` mapping.  ``per_class`` is keyed by
        ``class_id`` (not by name): two distinct class ids can legitimately
        share a display name, and keying by name would silently drop one of
        them, making the per-class pixels disagree with the total.

    Raises:
        ValueError: If a dimension is not a positive integer.
    """

    width = validate_dimension(image_width, "image_width")

    height = validate_dimension(image_height, "image_height")

    prepared = []

    for detection in detections or []:

        coerced = coerce_detection(detection)

        if coerced is None:

            continue

        clipped = clip_box_to_frame(
            coerced["bounding_box"],
            width,
            height,
        )

        if clipped is None:

            continue

        prepared.append({
            "class_id": coerced["class_id"],
            "class_name": coerced["class_name"],
            "confidence": coerced["confidence"],
            "pixel_box": clipped,
        })

    image_area = float(width) * float(height)

    labels = np.zeros((height, width), dtype=np.int16)

    class_stats = {}

    for detection in sorted(prepared, key=lambda item: item["class_id"]):

        label = detection["class_id"] + 1

        box = detection["pixel_box"]

        labels[box["y1"]:box["y2"], box["x1"]:box["x2"]] = label

        stats = class_stats.setdefault(
            detection["class_id"],
            {
                "class_name": detection["class_name"],
                "box_count": 0,
                "confidences": [],
            },
        )

        stats["box_count"] += 1

        stats["confidences"].append(detection["confidence"])

    max_label = max(class_stats, default=-1) + 1

    counts = np.bincount(
        labels.ravel(),
        minlength=max_label + 1,
    )

    per_class = {}

    for class_id in sorted(class_stats):

        stats = class_stats[class_id]

        coverage_pixels = int(counts[class_id + 1])

        coverage_ratio = coverage_pixels / image_area

        per_class[class_id] = {
            "class_id": class_id,
            "class_name": stats["class_name"],
            "coverage_pixels": coverage_pixels,
            "coverage_ratio": coverage_ratio,
            "coverage_percentage": coverage_ratio * 100.0,
            "box_count": stats["box_count"],
            "max_confidence": max(stats["confidences"]),
            "mean_confidence": (
                sum(stats["confidences"]) / stats["box_count"]
            ),
        }

    total_coverage_pixels = int(sum(
        entry["coverage_pixels"] for entry in per_class.values()
    ))

    total_coverage_ratio = total_coverage_pixels / image_area

    return {
        "image_width": width,
        "image_height": height,
        "total_coverage_pixels": total_coverage_pixels,
        "total_coverage_ratio": total_coverage_ratio,
        "total_coverage_percentage": total_coverage_ratio * 100.0,
        "per_class": per_class,
    }
