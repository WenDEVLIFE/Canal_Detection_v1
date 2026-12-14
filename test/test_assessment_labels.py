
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
# 1. DAMSEGMENT CLASS IDS ARE CLASSIFIED, NOT UNRECOGNIZED
# ============================================================

def test_damage_0_maps_to_crack(engine):

    result = engine.assess_damage(
        [damage_detection("damage_0")]
    )

    assert "damage_0" not in result["unrecognized_classes"]

    assert result["unrecognized_detections"] == 0

    assert result["recognized_detections"] == 1

    assert result["class_counts"] == {"crack": 1}


def test_damage_1_maps_to_spalling(engine):

    result = engine.assess_damage(
        [damage_detection("damage_1")]
    )

    assert "damage_1" not in result["unrecognized_classes"]

    assert result["unrecognized_detections"] == 0

    assert result["recognized_detections"] == 1

    assert result["class_counts"] == {"spalling": 1}


# ============================================================
# 2. RESOLVED CLASS IDS PRODUCE A REAL RECOMMENDATION
# ============================================================

def test_damage_0_only_reports_possible_damage(engine):

    result = engine.assess_damage(
        [damage_detection("damage_0")]
    )

    assert result["status"] == (
        AssessmentStatus.POSSIBLE_DAMAGE_DETECTED.value
    )

    assert result["status"] != (
        AssessmentStatus.DAMAGE_TYPE_UNVERIFIED.value
    )

    assert MaintenanceAction.STRUCTURAL_INSPECTION.value in (
        result["recommended_actions"]
    )

    assert result["inspection_recommended"] is True

    combined_text = (
        result["message"] + " " + result["recommendation"]
    ).lower()

    assert "crack" in combined_text
    assert "spalling" not in combined_text
    assert "could not be verified" not in combined_text


def test_damage_1_only_recommendation_names_spalling(engine):

    result = engine.assess_damage(
        [damage_detection("damage_1")]
    )

    assert result["status"] == (
        AssessmentStatus.POSSIBLE_DAMAGE_DETECTED.value
    )

    assert MaintenanceAction.REPAIR_INSPECTION.value in (
        result["recommended_actions"]
    )

    assert result["inspection_recommended"] is True

    assert "spalling" in result["recommendation"].lower()


# ============================================================
# 3. BOTH RESOLVED TYPES IN ONE FRAME
# ============================================================

def test_crack_and_spalling_both_recommend_inspection(engine):

    result = engine.assess_damage([
        damage_detection("crack"),
        damage_detection("damage_1"),
    ])

    assert result["status"] == (
        AssessmentStatus.POSSIBLE_DAMAGE_DETECTED.value
    )

    assert MaintenanceAction.STRUCTURAL_INSPECTION.value in (
        result["recommended_actions"]
    )

    assert MaintenanceAction.REPAIR_INSPECTION.value in (
        result["recommended_actions"]
    )


# ============================================================
# 4. CLASS COUNTS SURFACE CRACK / SPALLING, NOT A PLACEHOLDER
# ============================================================

def test_class_counts_use_resolved_labels(engine):

    result = engine.assess_damage([
        damage_detection("damage_0"),
        damage_detection("damage_1"),
    ])

    assert result["class_counts"] == {
        "crack": 1,
        "spalling": 1,
    }

    assert "unclassified_damage" not in result["class_counts"]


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

def test_severity_still_attaches_to_resolved_damage(engine):

    result = engine.assess(
        mode="damage",
        detections=[damage_detection("damage_0")],
        coverage={"total_coverage_ratio": 0.05},
    )

    assert result["severity"] is not None

    assert result["severity_detail"] is not None


def test_no_detections_means_no_severity_even_with_coverage(engine):
    """Coverage can disagree with the detection list; the detections win.

    Without this guard a frame with nothing in it still carried ``minor``, and a UI
    rendering severity unconditionally called a clean canal a minor problem.
    """

    result = engine.assess(
        mode="waste",
        detections=[],
        coverage={"total_coverage_ratio": 0.5},
    )

    assert result["total_detections"] == 0

    assert result["severity"] is None

    assert result["severity_detail"] is None


def test_zero_coverage_on_a_resolved_detection_still_reports_no_severity(engine):
    """A detection whose mask covers nothing has nothing to grade either."""

    result = engine.assess(
        mode="damage",
        detections=[damage_detection("damage_0")],
        coverage={"total_coverage_ratio": 0.0},
    )

    assert result["severity"] is None


# ============================================================
# 8. COMBINED STATUS HONOURS UNVERIFIED DAMAGE
# ============================================================

def test_combined_all_unverified_is_not_unrecognized(engine):

    # No dataset label maps to "unclassified_damage" any more, but a
    # detector can still emit the canonical name directly. The
    # unverified-type path must survive for such future models.
    result = engine.assess_damage(
        [damage_detection("unclassified_damage")]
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
        damage_detection("unclassified_damage"),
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
# 9. UNVERIFIED FALLBACK PATH SURVIVES FOR FUTURE MODELS
# ============================================================

def test_unclassified_damage_routes_to_unverified(engine):

    result = engine.assess_damage(
        [damage_detection("unclassified_damage")]
    )

    assert result["status"] == (
        AssessmentStatus.DAMAGE_TYPE_UNVERIFIED.value
    )

    assert result["class_counts"] == {
        "unclassified_damage": 1
    }

    assert MaintenanceAction.MANUAL_REVIEW.value in (
        result["recommended_actions"]
    )

    combined_text = (
        result["message"] + " " + result["recommendation"]
    ).lower()

    assert "type" in combined_text
    assert "verif" in combined_text

    # The unverified path must not assert a specific damage type.
    assert "crack" not in combined_text
    assert "spalling" not in combined_text


def test_unclassified_damage_can_be_mixed_with_known_type(engine):

    result = engine.assess_damage([
        damage_detection("crack"),
        damage_detection("unclassified_damage"),
    ])

    # A confident crack must win over the unverified placeholder.
    assert result["status"] == (
        AssessmentStatus.POSSIBLE_DAMAGE_DETECTED.value
    )

    assert result["class_counts"] == {
        "crack": 1,
        "unclassified_damage": 1,
    }


# ============================================================
# 10. inspection_recommended SAFETY FLAG
# ============================================================

def test_unverified_damage_recommends_inspection(engine):

    result = engine.assess_damage(
        [damage_detection("unclassified_damage")]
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

# ============================================================
# 10. IWHR "floater" MAPPING
# ============================================================

def test_iwhr_floater_maps_to_floating_debris(engine):

    result = engine.assess(
        mode="waste",
        detections=[damage_detection("floater")],
    )

    assert result["status"] == (
        AssessmentStatus.POSSIBLE_WASTE_DETECTED.value
    )

    assert result["class_counts"] == {"floating_debris": 1}

    assert result["unrecognized_classes"] == []


def test_iwhr_floater_recommends_cleaning_without_claiming_garbage(engine):

    result = engine.assess(
        mode="waste",
        detections=[damage_detection("floater")],
    )

    assert MaintenanceAction.CLEANING_ASSESSMENT.value in (
        result["recommended_actions"]
    )

    assert result["cleaning_assessment_recommended"] is True

    recommendation = result["recommendation"].lower()

    assert "floating debris" in recommendation

    assert "garbage" not in recommendation


def test_floater_and_garbage_do_not_duplicate_cleaning_action(engine):

    result = engine.assess(
        mode="waste",
        detections=[
            damage_detection("garbage"),
            damage_detection("floater"),
        ],
    )

    actions = result["recommended_actions"]

    assert actions.count(MaintenanceAction.CLEANING_ASSESSMENT.value) == 1


def test_floater_and_vegetation_keep_both_actions(engine):

    result = engine.assess(
        mode="waste",
        detections=[
            damage_detection("floater"),
            damage_detection("vegetation"),
        ],
    )

    actions = result["recommended_actions"]

    assert MaintenanceAction.CLEANING_ASSESSMENT.value in actions

    assert MaintenanceAction.VEGETATION_CLEARING.value in actions


def test_unknown_waste_class_is_still_unrecognized(engine):

    result = engine.assess(
        mode="waste",
        detections=[damage_detection("banana")],
    )

    assert result["status"] == (
        AssessmentStatus.UNRECOGNIZED_DETECTIONS.value
    )

    assert result["unrecognized_classes"] == ["banana"]
