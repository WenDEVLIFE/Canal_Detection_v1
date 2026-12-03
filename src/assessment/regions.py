
"""Pure-geometry merging of detections into per-class damage regions.

Detectors in this project emit many small, overlapping boxes for the same
physical defect.  Downstream condition assessment works better with one
region per defect, so this module groups boxes by ``class_id`` and links
them through union-find.

Two deliberate simplifications are worth stating explicitly:

1. Expanded boxes are only used for LINKING.  The reported box is the tight
   union rectangle of the raw child boxes.
2. ``union_area_pixels`` is the area of that union RECTANGLE, not the sum
   of the child box areas.  Overlapping children would double-count their
   shared pixels, and the bounding rectangle is what consumers need for
   spatial reasoning.  Do not replace it with a summed area.

Different classes are never merged, no matter how heavily they overlap.

Each region also carries ``confidence`` equal to ``max_confidence`` so the
region can be passed to ``condition_assessment.assess`` unchanged, which
validates a ``confidence`` key on every detection.
"""

import math


# ============================================================
# GEOMETRY HELPERS
# ============================================================

def expand_box(bounding_box, expand_ratio):
    """Grow a box by a ratio of its own width and height."""

    width = bounding_box["x2"] - bounding_box["x1"]

    height = bounding_box["y2"] - bounding_box["y1"]

    padding_x = width * expand_ratio

    padding_y = height * expand_ratio

    return {
        "x1": bounding_box["x1"] - padding_x,
        "y1": bounding_box["y1"] - padding_y,
        "x2": bounding_box["x2"] + padding_x,
        "y2": bounding_box["y2"] + padding_y,
    }


def calculate_iou(box_a, box_b):
    """Return the intersection over union of two boxes."""

    intersection_x1 = max(box_a["x1"], box_b["x1"])

    intersection_y1 = max(box_a["y1"], box_b["y1"])

    intersection_x2 = min(box_a["x2"], box_b["x2"])

    intersection_y2 = min(box_a["y2"], box_b["y2"])

    intersection_width = max(
        0.0,
        intersection_x2 - intersection_x1,
    )

    intersection_height = max(
        0.0,
        intersection_y2 - intersection_y1,
    )

    intersection_area = intersection_width * intersection_height

    area_a = max(
        0.0,
        box_a["x2"] - box_a["x1"],
    ) * max(
        0.0,
        box_a["y2"] - box_a["y1"],
    )

    area_b = max(
        0.0,
        box_b["x2"] - box_b["x1"],
    ) * max(
        0.0,
        box_b["y2"] - box_b["y1"],
    )

    union_area = area_a + area_b - intersection_area

    if union_area <= 0:

        return 0.0

    return intersection_area / union_area


def calculate_union_box(bounding_boxes):
    """Return the tight bounding rectangle enclosing all boxes."""

    return {
        "x1": min(box["x1"] for box in bounding_boxes),
        "y1": min(box["y1"] for box in bounding_boxes),
        "x2": max(box["x2"] for box in bounding_boxes),
        "y2": max(box["y2"] for box in bounding_boxes),
    }


# ============================================================
# UNION-FIND
# ============================================================

def find_root(parents, index):
    """Find a set representative with path compression."""

    root = index

    while parents[root] != root:

        root = parents[root]

    while parents[index] != root:

        parents[index], index = root, parents[index]

    return root


def union_sets(parents, ranks, index_a, index_b):
    """Join two sets, keeping the shallower tree as the root."""

    root_a = find_root(parents, index_a)

    root_b = find_root(parents, index_b)

    if root_a == root_b:

        return

    if ranks[root_a] < ranks[root_b]:

        root_a, root_b = root_b, root_a

    parents[root_b] = root_a

    if ranks[root_a] == ranks[root_b]:

        ranks[root_a] += 1


# ============================================================
# DETECTION COERCION
# ============================================================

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


# ============================================================
# REGION MERGING
# ============================================================

def merge_regions(
    detections,
    image_width,
    image_height,
    expand_ratio=0.15,
    link_iou=0.10,
):
    """Merge same-class detections into spatially linked regions."""

    if image_width <= 0 or image_height <= 0:

        raise ValueError(
            "Image dimensions must be positive."
        )

    if expand_ratio < 0:

        raise ValueError(
            "Expansion ratio cannot be negative."
        )

    prepared = []

    for detection in detections or []:

        coerced = coerce_detection(detection)

        if coerced is not None:

            prepared.append(coerced)

    if not prepared:

        return []

    box_count = len(prepared)

    parents = list(range(box_count))

    ranks = [0] * box_count

    expanded_boxes = [
        expand_box(detection["bounding_box"], expand_ratio)
        for detection in prepared
    ]

    indices_by_class = {}

    for index, detection in enumerate(prepared):

        indices_by_class.setdefault(
            detection["class_id"],
            [],
        ).append(index)

    for indices in indices_by_class.values():

        for position, index_a in enumerate(indices):

            for index_b in indices[position + 1:]:

                overlap = calculate_iou(
                    expanded_boxes[index_a],
                    expanded_boxes[index_b],
                )

                if overlap >= link_iou:

                    union_sets(parents, ranks, index_a, index_b)

    groups = {}

    for index in range(box_count):

        root = find_root(parents, index)

        groups.setdefault(root, []).append(index)

    image_area = float(image_width) * float(image_height)

    regions = []

    for indices in groups.values():

        members = [prepared[index] for index in indices]

        union_box = calculate_union_box([
            member["bounding_box"] for member in members
        ])

        union_area_pixels = (
            union_box["x2"] - union_box["x1"]
        ) * (
            union_box["y2"] - union_box["y1"]
        )

        max_confidence = max(
            member["confidence"] for member in members
        )

        regions.append({
            "class_id": members[0]["class_id"],
            "class_name": members[0]["class_name"],
            "confidence": max_confidence,
            "max_confidence": max_confidence,
            "bounding_box": union_box,
            "box_count": len(members),
            "union_area_pixels": union_area_pixels,
            "union_area_ratio": union_area_pixels / image_area,
        })

    regions.sort(key=lambda region: (
        -region["max_confidence"],
        region["class_id"],
        region["bounding_box"]["x1"],
    ))

    return regions
