
"""Geometry-only region merging tests for CanalGuard AI."""

import copy

import pytest

from src.assessment.regions import merge_regions


IMAGE_WIDTH = 800

IMAGE_HEIGHT = 600


def build_detection(
    x1,
    y1,
    x2,
    y2,
    class_id=0,
    class_name="crack",
    confidence=0.80,
):
    """Build a detection dictionary in pixel coordinates."""

    return {
        "class_id": class_id,
        "class_name": class_name,
        "confidence": confidence,
        "bounding_box": {
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
        },
        "width": x2 - x1,
        "height": y2 - y1,
        "area": (x2 - x1) * (y2 - y1),
    }


# ============================================================
# MERGING BEHAVIOUR
# ============================================================

def test_overlapping_same_class_boxes_merge():
    detections = [
        build_detection(100, 100, 200, 200, confidence=0.70),
        build_detection(120, 120, 220, 220, confidence=0.90),
    ]

    regions = merge_regions(detections, IMAGE_WIDTH, IMAGE_HEIGHT)

    assert len(regions) == 1

    assert regions[0]["box_count"] == 2

    assert regions[0]["bounding_box"] == {
        "x1": 100.0,
        "y1": 100.0,
        "x2": 220.0,
        "y2": 220.0,
    }


def test_adjacent_boxes_link_through_expansion():
    detections = [
        build_detection(100, 100, 200, 200),
        build_detection(202, 100, 302, 200),
    ]

    regions = merge_regions(detections, IMAGE_WIDTH, IMAGE_HEIGHT)

    assert len(regions) == 1

    assert regions[0]["box_count"] == 2


def test_different_classes_never_merge():
    detections = [
        build_detection(
            100,
            100,
            300,
            300,
            class_id=0,
            class_name="crack",
        ),
        build_detection(
            110,
            110,
            290,
            290,
            class_id=1,
            class_name="spalling",
        ),
    ]

    regions = merge_regions(detections, IMAGE_WIDTH, IMAGE_HEIGHT)

    assert len(regions) == 2

    assert {region["class_id"] for region in regions} == {0, 1}

    assert all(region["box_count"] == 1 for region in regions)


def test_tightly_packed_detections_collapse():
    detections = []

    for index in range(109):

        row = index // 10

        column = index % 10

        x1 = 20 + column * 20

        y1 = 20 + row * 20

        detections.append(
            build_detection(
                x1,
                y1,
                x1 + 20,
                y1 + 20,
                confidence=0.50 + row * 0.01,
            )
        )

    assert len(detections) == 109

    regions = merge_regions(detections, IMAGE_WIDTH, IMAGE_HEIGHT)

    assert len(regions) < 10

    assert sum(region["box_count"] for region in regions) == 109


def test_union_area_ratio_for_single_box():
    detection = build_detection(100, 50, 300, 150)

    regions = merge_regions([detection], IMAGE_WIDTH, IMAGE_HEIGHT)

    assert len(regions) == 1

    expected_area = (300 - 100) * (150 - 50)

    expected_ratio = expected_area / (IMAGE_WIDTH * IMAGE_HEIGHT)

    assert regions[0]["union_area_pixels"] == pytest.approx(
        expected_area
    )

    assert regions[0]["union_area_ratio"] == pytest.approx(
        expected_ratio
    )


def test_union_area_uses_bounding_rectangle():
    detections = [
        build_detection(100, 100, 200, 200),
        build_detection(202, 100, 302, 200),
    ]

    regions = merge_regions(detections, IMAGE_WIDTH, IMAGE_HEIGHT)

    assert len(regions) == 1

    assert regions[0]["union_area_pixels"] == pytest.approx(202 * 100)


def test_input_is_not_mutated():
    detections = [
        build_detection(100, 100, 200, 200, confidence=0.60),
        build_detection(150, 150, 250, 250, confidence=0.80),
        build_detection(500, 400, 600, 500, confidence=0.70),
    ]

    snapshot = copy.deepcopy(detections)

    merge_regions(detections, IMAGE_WIDTH, IMAGE_HEIGHT)

    assert len(detections) == len(snapshot)

    assert detections == snapshot


def test_distant_clusters_stay_separate():
    detections = [
        build_detection(10, 10, 110, 110),
        build_detection(112, 10, 212, 110),
        build_detection(500, 400, 600, 500),
        build_detection(602, 400, 702, 500),
    ]

    regions = merge_regions(detections, IMAGE_WIDTH, IMAGE_HEIGHT)

    assert len(regions) == 2

    assert sum(region["box_count"] for region in regions) == 4


# ============================================================
# CONFIDENCE AND EDGE CASES
# ============================================================

def test_max_confidence_matches_children():
    detections = [
        build_detection(100, 100, 200, 200, confidence=0.55),
        build_detection(150, 150, 250, 250, confidence=0.91),
        build_detection(180, 180, 260, 260, confidence=0.73),
    ]

    regions = merge_regions(detections, IMAGE_WIDTH, IMAGE_HEIGHT)

    assert len(regions) == 1

    assert regions[0]["max_confidence"] == pytest.approx(0.91)


def test_empty_input_returns_empty_list():
    assert merge_regions([], IMAGE_WIDTH, IMAGE_HEIGHT) == []


def test_non_positive_dimensions_raise():
    detection = build_detection(100, 100, 200, 200)

    with pytest.raises(ValueError):

        merge_regions([detection], 0, IMAGE_HEIGHT)

    with pytest.raises(ValueError):

        merge_regions([detection], IMAGE_WIDTH, 0)

    with pytest.raises(ValueError):

        merge_regions([detection], -10, IMAGE_HEIGHT)


def test_malformed_detections_are_skipped():
    detections = [
        build_detection(100, 100, 200, 200),
        {"class_id": 0, "class_name": "crack", "confidence": 0.5},
        {"class_id": 0, "class_name": "crack", "confidence": 0.5,
         "bounding_box": "not-a-box"},
        None,
    ]

    regions = merge_regions(detections, IMAGE_WIDTH, IMAGE_HEIGHT)

    assert len(regions) == 1

    assert regions[0]["box_count"] == 1


def test_regions_expose_confidence_for_assessment():
    detections = [
        build_detection(100, 100, 200, 200, confidence=0.55),
        build_detection(150, 150, 250, 250, confidence=0.88),
    ]

    regions = merge_regions(detections, IMAGE_WIDTH, IMAGE_HEIGHT)

    assert len(regions) == 1

    assert regions[0]["confidence"] == pytest.approx(0.88)

    assert regions[0]["confidence"] == regions[0]["max_confidence"]


def test_assessment_accepts_merged_regions():
    from src.assessment.condition_assessment import ConditionAssessment

    detections = [
        build_detection(10, 10, 60, 30, class_id=0, class_name="crack",
                        confidence=0.40),
        build_detection(55, 12, 110, 32, class_id=0, class_name="crack",
                        confidence=0.70),
        build_detection(200, 200, 260, 250, class_id=1,
                        class_name="spalling", confidence=0.80),
    ]

    regions = merge_regions(detections, 640, 640)

    assert len(regions) == 2

    engine = ConditionAssessment()

    result = engine.assess(mode="damage", detections=regions)

    assert result is not None

    assert result.get("status")
