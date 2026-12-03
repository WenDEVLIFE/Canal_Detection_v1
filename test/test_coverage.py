
"""Pixel-accurate coverage tests for CanalGuard AI."""

import pytest

from src.assessment.coverage import calculate_damage_coverage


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
    }


def class_coverage(result, class_name):
    """Return the per-class entry by display name, failing loudly if absent."""

    for entry in result["per_class"].values():

        if entry["class_name"] == class_name:

            return entry

    raise AssertionError(
        f"No per-class entry named {class_name!r} in "
        f"{list(result['per_class'])}"
    )


# ============================================================
# SINGLE BOX COVERAGE
# ============================================================

def test_single_box_counts_its_exact_area():
    detections = [
        build_detection(100, 100, 300, 400),
    ]

    result = calculate_damage_coverage(
        detections,
        IMAGE_WIDTH,
        IMAGE_HEIGHT,
    )

    # 200 wide x 300 tall.
    expected_pixels = 60000

    entry = class_coverage(result, "crack")

    assert entry["coverage_pixels"] == expected_pixels

    assert entry["coverage_ratio"] == pytest.approx(
        expected_pixels / (800 * 600),
    )


# ============================================================
# OVERLAP RESOLUTION
# ============================================================

def test_heavily_overlapping_boxes_count_their_union_once():
    detections = [
        build_detection(100, 100, 200, 200),
        build_detection(150, 150, 250, 250),
    ]

    result = calculate_damage_coverage(
        detections,
        IMAGE_WIDTH,
        IMAGE_HEIGHT,
    )

    # Each box is 100x100.  The intersection is 50x50, so by hand:
    # 10000 + 10000 - 2500 = 17500.
    expected_union = 17500

    stated_sum = 10000 + 10000

    entry = class_coverage(result, "crack")

    assert entry["coverage_pixels"] == expected_union

    assert entry["coverage_pixels"] < stated_sum

    assert entry["box_count"] == 2


def test_disjoint_same_class_boxes_add_up():
    detections = [
        build_detection(10, 10, 20, 20),
        build_detection(50, 50, 60, 60),
    ]

    result = calculate_damage_coverage(
        detections,
        IMAGE_WIDTH,
        IMAGE_HEIGHT,
    )

    # Two independent 10x10 squares.
    assert class_coverage(result, "crack")["coverage_pixels"] == 200


# ============================================================
# FRAME CLIPPING
# ============================================================

def test_box_past_right_and_bottom_edges_is_clipped():
    detections = [
        build_detection(80, 80, 150, 150),
    ]

    result = calculate_damage_coverage(detections, 100, 100)

    # Only the 20x20 region inside the 100x100 frame counts.
    assert class_coverage(result, "crack")["coverage_pixels"] == 400

    assert result["total_coverage_pixels"] == 400


def test_box_entirely_outside_frame_is_skipped():
    detections = [
        build_detection(200, 200, 300, 300),
    ]

    result = calculate_damage_coverage(detections, 100, 100)

    assert result["per_class"] == {}

    assert result["total_coverage_pixels"] == 0

    assert result["total_coverage_ratio"] == pytest.approx(0.0)


def test_negative_coordinates_are_clipped_without_raising():
    detections = [
        build_detection(-20, -20, 30, 30),
    ]

    result = calculate_damage_coverage(detections, 100, 100)

    # Clipped to (0, 0) - (30, 30).
    assert class_coverage(result, "crack")["coverage_pixels"] == 900


# ============================================================
# MULTI-CLASS COVERAGE
# ============================================================

def test_disjoint_classes_get_independent_ratios():
    detections = [
        build_detection(0, 0, 10, 20, class_id=0, class_name="crack"),
        build_detection(50, 50, 60, 60, class_id=1, class_name="spalling"),
    ]

    result = calculate_damage_coverage(detections, 100, 100)

    crack = class_coverage(result, "crack")
    spalling = class_coverage(result, "spalling")

    # 10x20 = 200 pixels, 10x10 = 100 pixels, on a 10000 pixel frame.
    assert crack["coverage_pixels"] == 200
    assert spalling["coverage_pixels"] == 100

    assert crack["coverage_ratio"] == pytest.approx(0.02)
    assert spalling["coverage_ratio"] == pytest.approx(0.01)

    assert result["total_coverage_pixels"] == 300

    assert result["total_coverage_pixels"] == (
        crack["coverage_pixels"] + spalling["coverage_pixels"]
    )


def test_overlapping_classes_partition_pixels_and_higher_id_wins():
    detections = [
        build_detection(0, 0, 20, 20, class_id=0, class_name="crack"),
        build_detection(10, 10, 30, 30, class_id=1, class_name="spalling"),
    ]

    result = calculate_damage_coverage(detections, 100, 100)

    crack = class_coverage(result, "crack")
    spalling = class_coverage(result, "spalling")

    # Crack owns its 400 pixels minus the 10x10 shared corner.
    assert crack["coverage_pixels"] == 300

    # Spalling has the higher class_id, so it keeps all 400 of its pixels.
    assert spalling["coverage_pixels"] == 400

    assert sum(
        entry["coverage_pixels"]
        for entry in result["per_class"].values()
    ) == result["total_coverage_pixels"]

    assert result["total_coverage_pixels"] == 700


def test_percentage_matches_ratio():
    detections = [
        build_detection(0, 0, 40, 50),
    ]

    result = calculate_damage_coverage(detections, 100, 100)

    assert result["total_coverage_percentage"] == pytest.approx(
        result["total_coverage_ratio"] * 100.0,
    )

    assert class_coverage(result, "crack")["coverage_percentage"] == (
        pytest.approx(
            class_coverage(result, "crack")["coverage_ratio"] * 100.0,
        )
    )


# ============================================================
# EMPTY AND INVALID INPUT
# ============================================================

def test_empty_detections_return_zero_coverage():
    result = calculate_damage_coverage([], IMAGE_WIDTH, IMAGE_HEIGHT)

    assert result["image_width"] == IMAGE_WIDTH
    assert result["image_height"] == IMAGE_HEIGHT
    assert result["total_coverage_pixels"] == 0
    assert result["total_coverage_ratio"] == pytest.approx(0.0)
    assert result["total_coverage_percentage"] == pytest.approx(0.0)
    assert result["per_class"] == {}


def test_non_positive_dimensions_raise():
    with pytest.raises(ValueError):

        calculate_damage_coverage([], 0, 100)

    with pytest.raises(ValueError):

        calculate_damage_coverage([], 100, -5)


def test_degenerate_and_malformed_detections_are_skipped():
    detections = [
        build_detection(10, 10, 10, 20),
        build_detection(10, 10, 20, 10),
        {"class_id": 0, "confidence": 0.5, "class_name": "crack"},
        None,
        build_detection("bad", 10, 20, 20),
        build_detection(0, 0, 10, 10),
    ]

    result = calculate_damage_coverage(detections, 100, 100)

    entry = class_coverage(result, "crack")

    assert entry["box_count"] == 1

    assert entry["coverage_pixels"] == 100

    assert result["total_coverage_pixels"] == 100


# ============================================================
# DETERMINISTIC ORDERING
# ============================================================

def test_per_class_keys_follow_ascending_class_id():
    detections = [
        build_detection(0, 0, 5, 5, class_id=3, class_name="holes"),
        build_detection(10, 0, 15, 5, class_id=1, class_name="crack"),
        build_detection(20, 0, 25, 5, class_id=2, class_name="spalling"),
    ]

    result = calculate_damage_coverage(detections, 100, 100)

    assert list(result["per_class"].keys()) == [
        1,
        2,
        3,
    ]

    assert [
        entry["class_name"] for entry in result["per_class"].values()
    ] == ["crack", "spalling", "holes"]


def test_confidence_summary_uses_accepted_boxes_only():
    detections = [
        build_detection(0, 0, 10, 10, confidence=0.60),
        build_detection(20, 0, 30, 10, confidence=0.90),
        build_detection(0, 0, 0, 0, confidence=0.20),
    ]

    result = calculate_damage_coverage(detections, 100, 100)

    entry = class_coverage(result, "crack")

    assert entry["box_count"] == 2

    assert entry["max_confidence"] == pytest.approx(0.90)

    assert entry["mean_confidence"] == pytest.approx(0.75)
