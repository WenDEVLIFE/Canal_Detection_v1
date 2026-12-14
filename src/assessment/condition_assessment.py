
"""Rule-based maintenance assessment engine for CanalGuard AI."""

import math
from datetime import datetime
from enum import Enum
from collections import Counter

from src.assessment.severity import classify_severity


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

DEFAULT_CONFIDENCE_THRESHOLD = 0.25

ASSESSMENT_VERSION = "1.0.0"

DISCLAIMER = (
    "This assessment is based on visible AI detections only. "
    "It does not certify structural safety or determine "
    "the actual severity of damage or drainage obstruction."
)


# ============================================================
# ASSESSMENT STATUS
# ============================================================

class AssessmentStatus(str, Enum):

    NOT_ASSESSED = "NOT_ASSESSED"

    INSUFFICIENT_VISIBILITY = "INSUFFICIENT_VISIBILITY"

    NO_DAMAGE_DETECTED = "NO_DAMAGE_DETECTED"

    NO_WASTE_DETECTED = "NO_WASTE_DETECTED"

    NO_TARGET_DEFECTS_DETECTED = "NO_TARGET_DEFECTS_DETECTED"

    POSSIBLE_DAMAGE_DETECTED = "POSSIBLE_DAMAGE_DETECTED"

    POSSIBLE_WASTE_DETECTED = "POSSIBLE_WASTE_DETECTED"

    MULTIPLE_MAINTENANCE_CONCERNS = (
        "MULTIPLE_MAINTENANCE_CONCERNS"
    )

    UNRECOGNIZED_DETECTIONS = "UNRECOGNIZED_DETECTIONS"

    # Damage was detected but its specific type could not be verified.
    # This is distinct from a confident crack/spalling classification.
    DAMAGE_TYPE_UNVERIFIED = "DAMAGE_TYPE_UNVERIFIED"


# ============================================================
# MAINTENANCE ACTIONS
# ============================================================

class MaintenanceAction(str, Enum):

    ROUTINE_MONITORING = "ROUTINE_MONITORING"

    STRUCTURAL_INSPECTION = "STRUCTURAL_INSPECTION"

    REPAIR_INSPECTION = "REPAIR_INSPECTION"

    CLEANING_ASSESSMENT = "CLEANING_ASSESSMENT"

    VEGETATION_CLEARING = "VEGETATION_CLEARING"

    RESCAN_REQUIRED = "RESCAN_REQUIRED"

    MANUAL_REVIEW = "MANUAL_REVIEW"


# ============================================================
# CONDITION ASSESSMENT ENGINE
# ============================================================

class ConditionAssessment:
    """Generate preliminary canal maintenance recommendations."""

    DAMAGE_LABELS = {
        "crack": "crack",
        "cracks": "crack",
        "concrete_crack": "crack",
        "spalling": "spalling",
        "spall": "spalling",
        "concrete_spalling": "spalling",

        # DamSegment ships integer class IDs only. Mapping corroborated from
        # the dataset's published figures (Data in Brief 2026;66:112671,
        # PMC13247583): Fig. 5 shows class 0 annotations are elongated crack
        # boxes, and Fig. 8 colour-codes the Roboflow crack class separately
        # from the spalling polygon. The authors do not state the mapping in
        # prose, so treat it as figure-corroborated rather than
        # author-confirmed. Verify before any safety-relevant claim.
        "damage_0": "crack",
        "damage_1": "spalling",

        # No source label currently maps to "unclassified_damage". The
        # canonical label and its DAMAGE_TYPE_UNVERIFIED routing are kept
        # so a future model can still declare damage of unknown type; the
        # self-mapping lets a detector emit that name directly.
        "unclassified_damage": "unclassified_damage",
    }

    WASTE_LABELS = {
        "garbage": "garbage",
        "trash": "garbage",
        "waste": "garbage",
        "floating_waste": "garbage",
        "floating_garbage": "garbage",
        "vegetation": "vegetation",
        "aquatic_vegetation": "vegetation",

        # IWHR_AI_Lable_Floater_V1 annotates a single class, "floater", which
        # covers household waste AND floating water plants or algae. Mapping it
        # to "garbage" would overstate what was seen, so it gets a neutral
        # canonical label that still routes to a cleaning action.
        "floater": "floating_debris",
        "floating_debris": "floating_debris",
    }

    def __init__(
        self,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        damage_labels=None,
        waste_labels=None,
    ):

        if not 0 <= confidence_threshold <= 1:

            raise ValueError(
                "Confidence threshold must be between 0 and 1."
            )

        self.confidence_threshold = confidence_threshold

        self.damage_labels = (
            dict(damage_labels)
            if damage_labels is not None
            else self.DAMAGE_LABELS.copy()
        )

        self.waste_labels = (
            dict(waste_labels)
            if waste_labels is not None
            else self.WASTE_LABELS.copy()
        )


    # ========================================================
    # LABEL NORMALIZATION
    # ========================================================

    @staticmethod
    def normalize_label(label):
        """Normalize dataset class names."""

        return (
            str(label)
            .strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )


    # ========================================================
    # DETECTION VALIDATION
    # ========================================================

    def validate_detection(self, detection):
        """Validate an individual detection dictionary."""

        if not isinstance(detection, dict):

            raise TypeError(
                "Each detection must be a dictionary."
            )

        required_fields = {
            "class_name",
            "confidence",
        }

        missing_fields = (
            required_fields - detection.keys()
        )

        if missing_fields:

            raise ValueError(
                f"Missing detection fields: {missing_fields}"
            )

        confidence = float(
            detection["confidence"]
        )

        if (
            not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):

            raise ValueError(
                "Detection confidence must be "
                "a finite value between 0 and 1."
            )

        if not str(detection["class_name"]).strip():

            raise ValueError(
                "Detection class name cannot be empty."
            )

        return True


    # ========================================================
    # CONFIDENCE FILTERING
    # ========================================================

    def filter_detections(self, detections):
        """Retain detections meeting the confidence threshold."""

        filtered = []

        for detection in detections:

            self.validate_detection(detection)

            confidence = float(
                detection["confidence"]
            )

            if confidence >= self.confidence_threshold:

                filtered.append(detection)

        return filtered


    # ========================================================
    # DETECTION CLASSIFICATION
    # ========================================================

    def classify_detections(
        self,
        detections,
        mode,
    ):
        """Group detections by recognized maintenance category."""

        if mode not in ("damage", "waste"):

            raise ValueError(
                f"Unsupported assessment mode: {mode}"
            )

        label_mapping = (
            self.damage_labels
            if mode == "damage"
            else self.waste_labels
        )

        recognized = []

        unrecognized = []

        for detection in detections:

            label = self.normalize_label(
                detection["class_name"]
            )

            canonical_label = label_mapping.get(label)

            if canonical_label is None:

                unrecognized.append(label)

                continue

            recognized.append({
                **detection,

                "normalized_class": canonical_label,
            })

        return recognized, unrecognized


    # ========================================================
    # CONFIDENCE STATISTICS
    # ========================================================

    @staticmethod
    def calculate_confidence_statistics(detections):
        """Summarize accepted detection confidence scores."""

        if not detections:

            return {
                "mean_confidence": None,
                "min_confidence": None,
                "max_confidence": None,
            }

        confidences = [
            float(detection["confidence"])
            for detection in detections
        ]

        return {
            "mean_confidence": (
                sum(confidences) / len(confidences)
            ),

            "min_confidence": min(confidences),

            "max_confidence": max(confidences),
        }


    # ========================================================
    # RESULT TEMPLATE
    # ========================================================

    def create_result(
        self,
        mode,
        status,
        message,
        recommendation,
        actions,
        detections,
        unrecognized=None,
    ):
        """Create a standardized assessment response."""

        class_counts = dict(
            Counter(
                detection["normalized_class"]
                for detection in detections
            )
        )

        action_values = [
            action.value
            for action in actions
        ]

        # Honest detection counts. ``detections`` holds only detections
        # that mapped to a canonical label; ``unrecognized`` holds the
        # normalized names that did not. Both were derived from the same
        # confidence-filtered input, so their sum is the number of
        # detections that actually reached classification.
        unrecognized_classes = sorted(
            set(unrecognized or [])
        )

        recognized_detection_count = len(detections)

        unrecognized_detection_count = len(unrecognized or [])

        return {
            "assessment_version": ASSESSMENT_VERSION,

            "timestamp": (
                datetime.now().astimezone().isoformat()
            ),

            "mode": mode,

            "status": status.value,

            "message": message,

            "recommendation": recommendation,

            "recommended_actions": action_values,

            "total_detections": (
                recognized_detection_count
                + unrecognized_detection_count
            ),

            "recognized_detections": recognized_detection_count,

            "unrecognized_detections": unrecognized_detection_count,

            "class_counts": class_counts,

            "confidence_threshold": (
                self.confidence_threshold
            ),

            "confidence_statistics": (
                self.calculate_confidence_statistics(
                    detections
                )
            ),

            "unrecognized_classes": unrecognized_classes,

            "inspection_recommended": any(
                action in actions
                for action in (
                    MaintenanceAction.STRUCTURAL_INSPECTION,
                    MaintenanceAction.REPAIR_INSPECTION,
                    MaintenanceAction.MANUAL_REVIEW,
                )
            ),

            "cleaning_assessment_recommended": any(
                action in actions
                for action in (
                    MaintenanceAction.CLEANING_ASSESSMENT,
                    MaintenanceAction.VEGETATION_CLEARING,
                )
            ),

            "disclaimer": DISCLAIMER,
        }


    # ========================================================
    # EMPTY OR INCONCLUSIVE ASSESSMENT
    # ========================================================

    def assess_empty(
        self,
        mode,
        unrecognized,
    ):
        """Handle cases without recognized detections."""

        if unrecognized:

            return self.create_result(
                mode=mode,

                status=(
                    AssessmentStatus.UNRECOGNIZED_DETECTIONS
                ),

                message=(
                    "Unrecognized detection classes found."
                ),

                recommendation=(
                    "Review the model class mapping "
                    "and inspect the canal manually."
                ),

                actions=[
                    MaintenanceAction.MANUAL_REVIEW
                ],

                detections=[],

                unrecognized=unrecognized,
            )

        status = (
            AssessmentStatus.NO_DAMAGE_DETECTED
            if mode == "damage"
            else AssessmentStatus.NO_WASTE_DETECTED
        )

        return self.create_result(
            mode=mode,

            status=status,

            message=(
                "No recognized target defects were "
                "detected above the confidence threshold."
            ),

            recommendation=(
                "Continue routine visual monitoring. "
                "Undetected or hidden conditions "
                "cannot be ruled out."
            ),

            actions=[
                MaintenanceAction.ROUTINE_MONITORING
            ],

            detections=[],
        )


    # ========================================================
    # STRUCTURAL DAMAGE ASSESSMENT
    # ========================================================

    def assess_damage(
        self,
        detections,
        visibility_adequate=True,
    ):
        """Assess visible cracks and concrete deterioration."""

        if not visibility_adequate:

            return self.assess_visibility("damage")

        filtered = self.filter_detections(
            detections
        )

        recognized, unrecognized = (
            self.classify_detections(
                filtered,
                mode="damage",
            )
        )

        if not recognized:

            return self.assess_empty(
                "damage",
                unrecognized,
            )

        detected_classes = {
            detection["normalized_class"]
            for detection in recognized
        }

        actions = []

        recommendations = []

        # Precedence: a verified damage type always wins over the
        # unverified placeholder. We must not downgrade a confident
        # crack/spalling classification just because a placeholder
        # class also appears in the same frame.
        has_known_damage_type = bool(
            detected_classes & {"crack", "spalling"}
        )

        has_unclassified_damage = (
            "unclassified_damage" in detected_classes
        )

        if "crack" in detected_classes:

            actions.append(
                MaintenanceAction.STRUCTURAL_INSPECTION
            )

            recommendations.append(
                "Inspect visible concrete cracks."
            )

        if "spalling" in detected_classes:

            actions.append(
                MaintenanceAction.REPAIR_INSPECTION
            )

            recommendations.append(
                "Inspect possible concrete spalling."
            )

        # Only route to the unverified-type path when no known type is
        # present. The wording below must never imply crack or spalling.
        if has_unclassified_damage and not has_known_damage_type:

            if MaintenanceAction.MANUAL_REVIEW not in actions:

                actions.append(
                    MaintenanceAction.MANUAL_REVIEW
                )

            recommendations.append(
                "Damage was detected, but the damage type could "
                "not be verified. A human should confirm which "
                "damage class is present."
            )

        if unrecognized or not actions:

            if MaintenanceAction.MANUAL_REVIEW not in actions:

                actions.append(
                    MaintenanceAction.MANUAL_REVIEW
                )

            recommendations.append(
                "Review unrecognized or unsupported detections."
            )

        recommendations.append(
            "Consult a qualified infrastructure "
            "maintenance professional."
        )

        if has_unclassified_damage and not has_known_damage_type:

            status = (
                AssessmentStatus.DAMAGE_TYPE_UNVERIFIED
            )

            message = (
                "Damage was detected, but the damage type "
                "could not be verified."
            )

        else:

            status = (
                AssessmentStatus.POSSIBLE_DAMAGE_DETECTED
            )

            message = (
                "Possible visible structural damage detected."
            )

        return self.create_result(
            mode="damage",

            status=status,

            message=message,

            recommendation=" ".join(recommendations),

            actions=actions,

            detections=recognized,

            unrecognized=unrecognized,
        )


    # ========================================================
    # WASTE AND VEGETATION ASSESSMENT
    # ========================================================

    def assess_waste(
        self,
        detections,
        visibility_adequate=True,
    ):
        """Assess visible waste and vegetation accumulation."""

        if not visibility_adequate:

            return self.assess_visibility("waste")

        filtered = self.filter_detections(
            detections
        )

        recognized, unrecognized = (
            self.classify_detections(
                filtered,
                mode="waste",
            )
        )

        if not recognized:

            return self.assess_empty(
                "waste",
                unrecognized,
            )

        detected_classes = {
            detection["normalized_class"]
            for detection in recognized
        }

        actions = []

        recommendations = []

        if "garbage" in detected_classes:

            actions.append(
                MaintenanceAction.CLEANING_ASSESSMENT
            )

            recommendations.append(
                "Inspect and assess visible waste accumulation."
            )

        if "floating_debris" in detected_classes:

            # A single "floater" class can contain both litter and water
            # plants, so the action is removal; the wording stays neutral
            # about what the debris is.
            if MaintenanceAction.CLEANING_ASSESSMENT not in actions:

                actions.append(
                    MaintenanceAction.CLEANING_ASSESSMENT
                )

            recommendations.append(
                "Inspect and assess floating debris accumulation."
            )

        if "vegetation" in detected_classes:

            actions.append(
                MaintenanceAction.VEGETATION_CLEARING
            )

            recommendations.append(
                "Assess whether vegetation obstructs water flow."
            )

        if unrecognized or not actions:

            actions.append(
                MaintenanceAction.MANUAL_REVIEW
            )

            recommendations.append(
                "Review unrecognized or unsupported detections."
            )

        return self.create_result(
            mode="waste",

            status=(
                AssessmentStatus.POSSIBLE_WASTE_DETECTED
            ),

            message=(
                "Possible waste or vegetation detected."
            ),

            recommendation=" ".join(recommendations),

            actions=actions,

            detections=recognized,

            unrecognized=unrecognized,
        )


    # ========================================================
    # VISIBILITY ASSESSMENT
    # ========================================================

    def assess_visibility(self, mode):
        """Handle insufficient visual inspection conditions."""

        return self.create_result(
            mode=mode,

            status=(
                AssessmentStatus.INSUFFICIENT_VISIBILITY
            ),

            message=(
                "The available visual information "
                "is insufficient for assessment."
            ),

            recommendation=(
                "Rescan the visible canal surfaces "
                "from a safe position when conditions improve."
            ),

            actions=[
                MaintenanceAction.RESCAN_REQUIRED
            ],

            detections=[],
        )


    # ========================================================
    # INDEPENDENT SCANNING MODE
    # ========================================================

    def assess(
        self,
        mode,
        detections,
        visibility_adequate=True,
        coverage=None,
    ):
        """Execute the assessment for the selected scanning mode.

        ``coverage`` is optional and additive only.  When it is a dict with a
        ``total_coverage_ratio`` the result gains a ``"severity"`` label and a
        ``"severity_detail"`` dict; otherwise both keys are present but
        ``None``.  Malformed coverage input is treated as absent and never
        raises.  ``status``, ``recommendation``, ``recommended_actions`` and
        ``total_detections`` are unaffected.
        """

        if mode == "damage":

            result = self.assess_damage(
                detections,
                visibility_adequate,
            )

        elif mode == "waste":

            result = self.assess_waste(
                detections,
                visibility_adequate,
            )

        else:

            raise ValueError(
                f"Unsupported assessment mode: {mode}"
            )

        severity_detail = None

        if (
            isinstance(coverage, dict)
            and "total_coverage_ratio" in coverage
        ):

            try:

                severity_detail = classify_severity(
                    coverage["total_coverage_ratio"]
                )

            except (TypeError, ValueError):

                severity_detail = None

        # A frame with no detections has nothing to grade. classify_severity already
        # declines a zero ratio, but coverage can disagree with the detection list, and
        # the detection list is the authority on whether anything was found.
        if result.get("total_detections") == 0:

            severity_detail = None

        result["severity"] = (
            severity_detail["severity"]
            if severity_detail is not None
            else None
        )

        result["severity_detail"] = severity_detail

        return result


    # ========================================================
    # COMBINED INSPECTION REPORT
    # ========================================================

    def combine_assessments(
        self,
        damage_result=None,
        waste_result=None,
    ):
        """Combine previously completed independent scans."""

        results = {
            "damage": damage_result,

            "waste": waste_result,
        }

        completed_modes = []

        incomplete_modes = []

        actions = []

        recommendations = []

        for mode, result in results.items():

            if result is None:

                incomplete_modes.append(mode)

                continue

            if result.get("mode") != mode:

                raise ValueError(
                    f"Invalid assessment for {mode} mode."
                )

            completed_modes.append(mode)

            actions.extend(
                result["recommended_actions"]
            )

            recommendations.append(
                result["recommendation"]
            )

        actions = list(
            dict.fromkeys(actions)
        )

        damage_verified = (
            damage_result is not None

            and damage_result["status"] ==
            AssessmentStatus.POSSIBLE_DAMAGE_DETECTED.value
        )

        damage_unverified = (
            damage_result is not None

            and damage_result["status"] ==
            AssessmentStatus.DAMAGE_TYPE_UNVERIFIED.value
        )

        # An unverified damage type is still damage. Treating it as
        # "not detected" used to let MANUAL_REVIEW degrade the combined
        # status to UNRECOGNIZED_DETECTIONS, hiding a real detection.
        damage_detected = damage_verified or damage_unverified

        waste_detected = (
            waste_result is not None

            and waste_result["status"] ==
            AssessmentStatus.POSSIBLE_WASTE_DETECTED.value
        )

        requires_rescan = (
            MaintenanceAction.RESCAN_REQUIRED.value
            in actions
        )

        requires_manual_review = (
            MaintenanceAction.MANUAL_REVIEW.value
            in actions
        )

        if damage_detected and waste_detected:

            status = (
                AssessmentStatus.MULTIPLE_MAINTENANCE_CONCERNS
            )

        elif damage_verified:

            status = (
                AssessmentStatus.POSSIBLE_DAMAGE_DETECTED
            )

        elif damage_unverified:

            status = (
                AssessmentStatus.DAMAGE_TYPE_UNVERIFIED
            )

        elif waste_detected:

            status = (
                AssessmentStatus.POSSIBLE_WASTE_DETECTED
            )

        elif requires_rescan:

            status = (
                AssessmentStatus.INSUFFICIENT_VISIBILITY
            )

        elif requires_manual_review:

            status = (
                AssessmentStatus.UNRECOGNIZED_DETECTIONS
            )

        elif incomplete_modes:

            status = AssessmentStatus.NOT_ASSESSED

        else:

            status = (
                AssessmentStatus.NO_TARGET_DEFECTS_DETECTED
            )

        # Routine monitoring must not override
        # other maintenance recommendations.
        if len(actions) > 1:

            routine_action = (
                MaintenanceAction.ROUTINE_MONITORING.value
            )

            if routine_action in actions:

                actions.remove(routine_action)

        if incomplete_modes:

            recommendations.append(
                "Pending scanning modes: "
                + ", ".join(incomplete_modes)
                + "."
            )

        return {
            "assessment_version": ASSESSMENT_VERSION,

            "timestamp": (
                datetime.now().astimezone().isoformat()
            ),

            "mode": "combined",

            "status": status.value,

            "completed_modes": completed_modes,

            "incomplete_modes": incomplete_modes,

            "all_scans_completed": (
                len(incomplete_modes) == 0
            ),

            "requires_rescan": requires_rescan,

            "requires_manual_review": (
                requires_manual_review
            ),

            "damage_detected": damage_detected,

            "waste_detected": waste_detected,

            "recommended_actions": actions,

            "recommendation": (
                " ".join(recommendations)
                or "Perform an inspection first."
            ),

            "damage_assessment": damage_result,

            "waste_assessment": waste_result,

            "disclaimer": DISCLAIMER,
        }


# ============================================================
# DEMONSTRATION
# ============================================================

def main():

    import json

    engine = ConditionAssessment()

    # Simulated detections for demonstration only.
    damage_detections = [
        {
            "class_name": "crack",
            "confidence": 0.92,
        },

        {
            "class_name": "spalling",
            "confidence": 0.86,
        },
    ]

    waste_detections = [
        {
            "class_name": "garbage",
            "confidence": 0.95,
        },

        {
            "class_name": "vegetation",
            "confidence": 0.88,
        },
    ]

    damage_result = engine.assess(
        mode="damage",

        detections=damage_detections,
    )

    waste_result = engine.assess(
        mode="waste",

        detections=waste_detections,
    )

    combined_result = engine.combine_assessments(
        damage_result=damage_result,

        waste_result=waste_result,
    )

    print(
        json.dumps(
            combined_result,
            indent=4,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
