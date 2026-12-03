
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


# ============================================================
# 8. COMBINED STATUS HONOURS UNVERIFIED DAMAGE
# ============================================================

def test_combined_all_unverified_is_not_unrecognized(engine):

    result = engine.assess_damage(
        [damage_detection("damage_0")]
    )

    assert result["status"] == (
        AssessmentStatus.DAMAGE_TYPE_UNVERIFIED.value
    )

    combined = engine.combine_assessments(
        damage_result=result,
        waste_result=None,
    )

    assert combined["status"] == (
        AssessmentStatus.DAMAGE_TYPE_UNVERIFIED.value
    )

    assert combined["status"] != (
        AssessmentStatus.UNRECOGNIZED_DETECTIONS.value
    )

    assert combined["damage_detected"]


def test_combined_verified_damage_wins_over_unverified(engine):

    # combine_assessments takes one aggregated result per mode, so a
    # mixed frame is the representable form of "verified + unverified".
    result = engine.assess_damage([
        damage_detection("crack"),
        damage_detection("damage_0"),
    ])

    assert result["status"] == (
        AssessmentStatus.POSSIBLE_DAMAGE_DETECTED.value
    )

    combined = engine.combine_assessments(
        damage_result=result,
        waste_result=None,
    )

    assert combined["status"] == (
        AssessmentStatus.POSSIBLE_DAMAGE_DETECTED.value
    )

    assert combined["damage_detected"]


def test_combined_unrecognized_only_unchanged(engine):

    result = engine.assess_damage(
        [damage_detection("banana")]
    )

    combined = engine.combine_assessments(
        damage_result=result,
        waste_result=None,
    )

    assert combined["status"] == (
        AssessmentStatus.UNRECOGNIZED_DETECTIONS.value
    )

    assert not combined["damage_detected"]


# ============================================================
# 9. inspection_recommended SAFETY FLAG
# ============================================================

def test_unverified_damage_recommends_inspection(engine):

    result = engine.assess_damage(
        [damage_detection("damage_0")]
    )

    assert MaintenanceAction.MANUAL_REVIEW.value in (
        result["recommended_actions"]
    )

    assert result["inspection_recommended"] is True


def test_verified_crack_still_recommends_inspection(engine):

    result = engine.assess_damage(
        [damage_detection("crack")]
    )

    assert result["inspection_recommended"] is True


def test_no_damage_does_not_recommend_inspection(engine):

    result = engine.assess_damage([])

    assert result["status"] == (
        AssessmentStatus.NO_DAMAGE_DETECTED.value
    )

    assert result["inspection_recommended"] is False


def test_unrecognized_only_recommends_inspection(engine):

    # Unrecognized-only already carries MANUAL_REVIEW. The safety flag
    # now follows that action, so it flips from False to True. The
    # combined status semantics are unchanged (see test above).
    result = engine.assess_damage(
        [damage_detection("banana")]
    )

    assert MaintenanceAction.MANUAL_REVIEW.value in (
        result["recommended_actions"]
    )

    assert result["inspection_recommended"] is True


def test_pure_waste_inspection_flag_unchanged(engine):

    result = engine.assess_waste([
        damage_detection("garbage"),
    ])

    assert result["status"] == (
        AssessmentStatus.POSSIBLE_WASTE_DETECTED.value
    )

    assert MaintenanceAction.MANUAL_REVIEW.value not in (
        result["recommended_actions"]
    )

    assert result["inspection_recommended"] is False
