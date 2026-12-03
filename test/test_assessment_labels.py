
"""Label-mapping and honest-detection-count tests for the assessment layer."""

import pytest

from src.assessment.condition_assessment import (
    ConditionAssessment,
    AssessmentStatus,
    MaintenanceAction,
)


@pytest.fixture
def engine():

    return ConditionAssessment()


def damage_detection(class_name, confidence=0.90):

    return {
        "class_name": class_name,
        "confidence": confidence,
    }


# ============================================================
# 1. PLACEHOLDER LABELS ARE CLASSIFIED, NOT UNRECOGNIZED
# ============================================================

def test_damage_0_is_not_unrecognized(engine):

    result = engine.assess_damage(
        [damage_detection("damage_0")]
    )

    assert "damage_0" not in result["unrecognized_classes"]

    assert result["unrecognized_detections"] == 0

    assert result["recognized_detections"] == 1

    assert result["class_counts"] == {"unclassified_damage": 1}


# ============================================================
# 2. UNVERIFIED TYPE ROUTING WITHOUT FABRICATING A CLASS
# ============================================================

def test_damage_0_only_reports_unverified_type(engine):

    result = engine.assess_damage(
        [damage_detection("damage_0")]
    )

    assert result["status"] == (
        AssessmentStatus.DAMAGE_TYPE_UNVERIFIED.value
    )

    assert MaintenanceAction.MANUAL_REVIEW.value in (
        result["recommended_actions"]
    )

    combined_text = (
        result["message"] + " " + result["recommendation"]
    ).lower()

    assert "damage" in combined_text
    assert "type" in combined_text
    assert "verif" in combined_text

    # The unverified path must not assert a specific damage type.
    assert "crack" not in combined_text
    assert "spalling" not in combined_text


# ============================================================
# 3. KNOWN TYPE TAKES PRECEDENCE OVER THE PLACEHOLDER
# ============================================================

def test_known_type_wins_over_unclassified(engine):

    result = engine.assess_damage([
        damage_detection("crack"),
        damage_detection("damage_0"),
    ])

    assert result["status"] == (
        AssessmentStatus.POSSIBLE_DAMAGE_DETECTED.value
    )

    assert result["status"] != (
        AssessmentStatus.DAMAGE_TYPE_UNVERIFIED.value
    )

    assert MaintenanceAction.STRUCTURAL_INSPECTION.value in (
        result["recommended_actions"]
    )


# ============================================================
# 4. CLASS COUNTS SURFACE THE UNCLASSIFIED CATEGORY
# ============================================================

def test_class_counts_includes_unclassified_damage(engine):

    result = engine.assess_damage([
        damage_detection("damage_0"),
        damage_detection("damage_1"),
    ])

    assert result["class_counts"]["unclassified_damage"] == 2


# ============================================================
# 5. HONEST DETECTION COUNTS
# ============================================================

def test_detection_counts_are_honest(engine):

    detections = [
        damage_detection("damage_0"),
        damage_detection("crack"),
        damage_detection("banana"),
    ]

    result = engine.assess_damage(detections)

    assert result["total_detections"] == len(detections)

    assert result["recognized_detections"] == 2

    assert result["unrecognized_detections"] == 1

    assert (
        result["recognized_detections"]
        + result["unrecognized_detections"]
        == result["total_detections"]
    )


# ============================================================
# 6. GENUINELY UNKNOWN CLASSES STILL FAIL LOUDLY
# ============================================================

def test_unknown_class_still_unrecognized(engine):

    result = engine.assess_damage(
        [damage_detection("banana")]
    )

    assert result["status"] == (
        AssessmentStatus.UNRECOGNIZED_DETECTIONS.value
    )

    assert result["unrecognized_classes"] == ["banana"]

    assert result["total_detections"] == 1

    assert result["recognized_detections"] == 0

    assert result["unrecognized_detections"] == 1


# ============================================================
# 7. SEVERITY STILL ATTACHES (REGRESSION GUARD)
# ============================================================

def test_severity_still_attaches_to_unclassified_damage(engine):

    result = engine.assess(
        mode="damage",
        detections=[damage_detection("damage_0")],
        coverage={"total_coverage_ratio": 0.05},
    )

    assert result["severity"] is not None

    assert result["severity_detail"] is not None
