
"""Automated inference tests for CanalGuard AI."""

import math
import os

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from src.inference.damage_detector import DamageDetector
from src.inference.waste_detector import WasteDetector

from src.assessment.condition_assessment import (
    ConditionAssessment,
    AssessmentStatus,
    MaintenanceAction,
)


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DAMAGE_MODEL = (
    ROOT_DIR / "models/trained/damage/best.pt"
)

WASTE_MODEL = (
    ROOT_DIR / "models/trained/waste/best.pt"
)

TEST_IMAGES_DIR = (
    ROOT_DIR / "tests/test_images/local_canals"
)

IMAGE_SIZE = 640

TARGET_FPS = 30

TARGET_LATENCY_MS = 1000 / TARGET_FPS

CONFIDENCE_THRESHOLD = 0.25

RUN_INTEGRATION = (
    os.getenv("RUN_INTEGRATION_TESTS", "0") == "1"
)

TEST_DEVICE = os.getenv("TEST_DEVICE", "cpu")

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# TEST FIXTURES
# ============================================================

@pytest.fixture
def sample_frame():
    """Create a valid synthetic BGR image."""

    return np.zeros(
        (480, 640, 3),
        dtype=np.uint8,
    )


@pytest.fixture
def damage_detections():
    """Create simulated structural damage detections."""

    return [
        {
            "class_id": 0,

            "class_name": "crack",

            "confidence": 0.95,

            "bounding_box": {
                "x1": 10.0,
                "y1": 20.0,
                "x2": 110.0,
                "y2": 120.0,
            },
        },

        {
            "class_id": 1,

            "class_name": "spalling",

            "confidence": 0.85,

            "bounding_box": {
                "x1": 200.0,
                "y1": 100.0,
                "x2": 300.0,
                "y2": 200.0,
            },
        },
    ]


@pytest.fixture
def waste_detections():
    """Create simulated waste detections."""

    return [
        {
            "class_id": 0,

            "class_name": "garbage",

            "confidence": 0.90,

            "bounding_box": {
                "x1": 0.0,
                "y1": 0.0,
                "x2": 50.0,
                "y2": 50.0,
            },
        },

        {
            "class_id": 1,

            "class_name": "vegetation",

            "confidence": 0.80,

            "bounding_box": {
                "x1": 25.0,
                "y1": 25.0,
                "x2": 75.0,
                "y2": 75.0,
            },
        },
    ]


@pytest.fixture
def assessment_engine():
    """Initialize the condition assessment engine."""

    return ConditionAssessment(
        confidence_threshold=CONFIDENCE_THRESHOLD,
    )


# ============================================================
# MOCK YOLO RESULT
# ============================================================

def create_mock_result(
    frame,
    class_names,
    detections,
):
    """Simulate an Ultralytics detection result."""

    coordinates = []
    confidences = []
    class_ids = []

    for detection in detections:

        box = detection["bounding_box"]

        coordinates.append([
            box["x1"],
            box["y1"],
            box["x2"],
            box["y2"],
        ])

        confidences.append(
            detection["confidence"]
        )

        class_ids.append(
            detection["class_id"]
        )

    boxes = SimpleNamespace(
        xyxy=torch.tensor(
            coordinates,
            dtype=torch.float32,
        ).reshape(-1, 4),

        conf=torch.tensor(
            confidences,
            dtype=torch.float32,
        ),

        cls=torch.tensor(
            class_ids,
            dtype=torch.float32,
        ),
    )

    return SimpleNamespace(
        boxes=boxes,

        names=class_names,

        orig_shape=frame.shape[:2],

        speed={
            "preprocess": 2.0,
            "inference": 15.0,
            "postprocess": 3.0,
        },

        plot=lambda: frame.copy(),
    )


# ============================================================
# MOCK DETECTOR FIXTURE
# ============================================================

@pytest.fixture(params=["damage", "waste"])
def mock_detector(
    request,
    monkeypatch,
    sample_frame,
    damage_detections,
    waste_detections,
):
    """Initialize a detector without loading real weights."""

    mode = request.param

    if mode == "damage":

        detector_class = DamageDetector

        class_names = {
            0: "crack",
            1: "spalling",
        }

        detections = damage_detections

    else:

        detector_class = WasteDetector

        class_names = {
            0: "garbage",
            1: "vegetation",
        }

        detections = waste_detections

    mock_model = MagicMock()

    mock_model.task = "detect"

    mock_model.names = class_names

    mock_model.predict.return_value = [
        create_mock_result(
            sample_frame,
            class_names,
            detections,
        )
    ]

    def mock_load_model(self):

        self.model = mock_model

        self.class_names = class_names.copy()

        self.loading_time_ms = 1.0

    # Replace real model loading with simulated loading.
    monkeypatch.setattr(
        detector_class,
        "load_model",
        mock_load_model,
    )

    detector = detector_class(
        device="cpu",
    )

    yield detector

    detector.release()


# ============================================================
# MODEL CONFIGURATION TESTS
# ============================================================

class TestModelConfiguration:

    @pytest.mark.parametrize(
        "detector_class",
        [DamageDetector, WasteDetector],
    )
    def test_invalid_image_size(
        self,
        detector_class,
    ):

        with pytest.raises(ValueError):

            detector_class(
                image_size=641,
                device="cpu",
            )


    @pytest.mark.parametrize(
        "detector_class",
        [DamageDetector, WasteDetector],
    )
    @pytest.mark.parametrize(
        "confidence",
        [-0.1, 1.1],
    )
    def test_invalid_confidence(
        self,
        detector_class,
        confidence,
    ):

        with pytest.raises(ValueError):

            detector_class(
                confidence=confidence,
                device="cpu",
            )


    @pytest.mark.parametrize(
        "detector_class",
        [DamageDetector, WasteDetector],
    )
    @pytest.mark.parametrize(
        "iou",
        [-0.1, 1.1],
    )
    def test_invalid_iou(
        self,
        detector_class,
        iou,
    ):

        with pytest.raises(ValueError):

            detector_class(
                iou=iou,
                device="cpu",
            )


    @pytest.mark.parametrize(
        "detector_class",
        [DamageDetector, WasteDetector],
    )
    def test_invalid_device(
        self,
        detector_class,
    ):

        with pytest.raises(ValueError):

            detector_class(
                device="invalid_device",
            )


    @pytest.mark.parametrize(
        "detector_class",
        [DamageDetector, WasteDetector],
    )
    def test_missing_model(
        self,
        detector_class,
        tmp_path,
    ):

        missing_path = (
            tmp_path / "missing_model.pt"
        )

        with pytest.raises(FileNotFoundError):

            detector_class(
                model_path=missing_path,
                device="cpu",
            )


# ============================================================
# INPUT VALIDATION TESTS
# ============================================================

class TestInputValidation:

    def test_none_input(self, mock_detector):

        with pytest.raises(TypeError):

            mock_detector.predict(None)


    def test_string_input(self, mock_detector):

        with pytest.raises(TypeError):

            mock_detector.predict("canal.jpg")


    def test_empty_image(self, mock_detector):

        image = np.empty(
            (0, 0, 3),
            dtype=np.uint8,
        )

        with pytest.raises(ValueError):

            mock_detector.predict(image)


    def test_grayscale_image(self, mock_detector):

        image = np.zeros(
            (640, 640),
            dtype=np.uint8,
        )

        with pytest.raises(ValueError):

            mock_detector.predict(image)


    def test_four_channel_image(self, mock_detector):

        image = np.zeros(
            (640, 640, 4),
            dtype=np.uint8,
        )

        with pytest.raises(ValueError):

            mock_detector.predict(image)


    def test_invalid_dtype(self, mock_detector):

        image = np.zeros(
            (640, 640, 3),
            dtype=np.float32,
        )

        with pytest.raises(ValueError):

            mock_detector.predict(image)


    def test_valid_image(
        self,
        mock_detector,
        sample_frame,
    ):

        result, latency = mock_detector.predict(
            sample_frame
        )

        assert result is not None

        assert math.isfinite(latency)

        assert latency >= 0


# ============================================================
# DETECTION EXTRACTION TESTS
# ============================================================

class TestDetectionExtraction:

    def test_detection_count(
        self,
        mock_detector,
        sample_frame,
    ):

        result, _ = mock_detector.predict(
            sample_frame
        )

        detections = (
            mock_detector.extract_detections(result)
        )

        assert len(detections) == 2


    def test_detection_structure(
        self,
        mock_detector,
        sample_frame,
    ):

        result, _ = mock_detector.predict(
            sample_frame
        )

        detections = (
            mock_detector.extract_detections(result)
        )

        required_fields = {
            "class_id",
            "class_name",
            "confidence",
            "bounding_box",
            "bounding_box_width",
            "bounding_box_height",
            "bounding_box_area_pixels",
            "bounding_box_area_ratio",
        }

        for detection in detections:

            assert required_fields.issubset(
                detection.keys()
            )


    def test_confidence_range(
        self,
        mock_detector,
        sample_frame,
    ):

        result, _ = mock_detector.predict(
            sample_frame
        )

        detections = (
            mock_detector.extract_detections(result)
        )

        for detection in detections:

            confidence = detection["confidence"]

            assert math.isfinite(confidence)

            assert 0 <= confidence <= 1


    def test_bounding_box_coordinates(
        self,
        mock_detector,
        sample_frame,
    ):

        result, _ = mock_detector.predict(
            sample_frame
        )

        detections = (
            mock_detector.extract_detections(result)
        )

        height, width = sample_frame.shape[:2]

        for detection in detections:

            box = detection["bounding_box"]

            assert 0 <= box["x1"] <= box["x2"] <= width

            assert 0 <= box["y1"] <= box["y2"] <= height


    def test_bounding_box_area(
        self,
        mock_detector,
        sample_frame,
    ):

        result, _ = mock_detector.predict(
            sample_frame
        )

        detections = (
            mock_detector.extract_detections(result)
        )

        height, width = sample_frame.shape[:2]

        image_area = height * width

        for detection in detections:

            box = detection["bounding_box"]

            expected_width = (
                box["x2"] - box["x1"]
            )

            expected_height = (
                box["y2"] - box["y1"]
            )

            expected_area = (
                expected_width * expected_height
            )

            assert detection[
                "bounding_box_width"
            ] == pytest.approx(expected_width)

            assert detection[
                "bounding_box_height"
            ] == pytest.approx(expected_height)

            assert detection[
                "bounding_box_area_pixels"
            ] == pytest.approx(expected_area)

            assert detection[
                "bounding_box_area_ratio"
            ] == pytest.approx(
                expected_area / image_area
            )


    def test_empty_detections(
        self,
        mock_detector,
        sample_frame,
    ):

        result = create_mock_result(
            frame=sample_frame,

            class_names=mock_detector.class_names,

            detections=[],
        )

        detections = (
            mock_detector.extract_detections(result)
        )

        assert detections == []


    def test_missing_boxes(self, mock_detector):

        result = SimpleNamespace(
            boxes=None,
        )

        assert (
            mock_detector.extract_detections(result)
            == []
        )


# ============================================================
# CLASS DISTRIBUTION TESTS
# ============================================================

class TestClassDistribution:

    def test_count_detections(
        self,
        mock_detector,
        sample_frame,
    ):

        result, _ = mock_detector.predict(
            sample_frame
        )

        detections = (
            mock_detector.extract_detections(result)
        )

        counts = (
            mock_detector.count_detections(detections)
        )

        assert sum(counts.values()) == len(detections)


    def test_empty_class_counts(
        self,
        mock_detector,
    ):

        counts = (
            mock_detector.count_detections([])
        )

        assert all(
            count == 0
            for count in counts.values()
        )


# ============================================================
# CONFIDENCE STATISTICS TESTS
# ============================================================

class TestConfidenceStatistics:

    def test_mean_confidence(
        self,
        mock_detector,
    ):

        detections = [
            {"confidence": 0.90},
            {"confidence": 0.80},
            {"confidence": 0.70},
        ]

        statistics = (
            mock_detector.calculate_confidence_statistics(
                detections
            )
        )

        assert statistics[
            "mean_confidence"
        ] == pytest.approx(0.80)


    def test_minimum_and_maximum(
        self,
        mock_detector,
    ):

        detections = [
            {"confidence": 0.95},
            {"confidence": 0.70},
            {"confidence": 0.85},
        ]

        statistics = (
            mock_detector.calculate_confidence_statistics(
                detections
            )
        )

        assert statistics[
            "min_confidence"
        ] == pytest.approx(0.70)

        assert statistics[
            "max_confidence"
        ] == pytest.approx(0.95)


    def test_standard_deviation(
        self,
        mock_detector,
    ):

        detections = [
            {"confidence": 0.80},
            {"confidence": 0.80},
            {"confidence": 0.80},
        ]

        statistics = (
            mock_detector.calculate_confidence_statistics(
                detections
            )
        )

        assert statistics[
            "std_confidence"
        ] == pytest.approx(0.0)


    def test_empty_confidence_statistics(
        self,
        mock_detector,
    ):

        statistics = (
            mock_detector.calculate_confidence_statistics(
                []
            )
        )

        assert statistics["mean_confidence"] is None

        assert statistics["min_confidence"] is None

        assert statistics["max_confidence"] is None

        assert statistics["std_confidence"] is None


# ============================================================
# WASTE COVERAGE TESTS
# ============================================================

class TestWasteCoverage:

    @pytest.fixture
    def detector(self, monkeypatch):

        def mock_load_model(self):

            self.model = MagicMock()

            self.class_names = {
                0: "garbage",
                1: "vegetation",
            }

        monkeypatch.setattr(
            WasteDetector,
            "load_model",
            mock_load_model,
        )

        detector = WasteDetector(
            device="cpu"
        )

        yield detector

        detector.release()


    def test_empty_coverage(self, detector):

        coverage = detector.calculate_box_coverage(
            detections=[],

            image_width=100,

            image_height=100,
        )

        assert coverage == pytest.approx(0.0)


    def test_single_box_coverage(self, detector):

        detections = [
            {
                "bounding_box": {
                    "x1": 0,
                    "y1": 0,
                    "x2": 50,
                    "y2": 50,
                },
            }
        ]

        coverage = detector.calculate_box_coverage(
            detections=detections,

            image_width=100,

            image_height=100,
        )

        assert coverage == pytest.approx(0.25)


    def test_overlapping_box_coverage(
        self,
        detector,
        waste_detections,
    ):

        coverage = detector.calculate_box_coverage(
            detections=waste_detections,

            image_width=100,

            image_height=100,
        )

        # Box A = 2500 pixels
        # Box B = 2500 pixels
        # Overlap = 625 pixels
        # Union = 4375 pixels

        expected_coverage = (
            4375 / 10000
        )

        assert coverage == pytest.approx(
            expected_coverage
        )


    def test_full_image_coverage(self, detector):

        detections = [
            {
                "bounding_box": {
                    "x1": 0,
                    "y1": 0,
                    "x2": 100,
                    "y2": 100,
                },
            }
        ]

        coverage = detector.calculate_box_coverage(
            detections=detections,

            image_width=100,

            image_height=100,
        )

        assert coverage == pytest.approx(1.0)


    def test_out_of_bounds_coverage(self, detector):

        detections = [
            {
                "bounding_box": {
                    "x1": -50,
                    "y1": -50,
                    "x2": 150,
                    "y2": 150,
                },
            }
        ]

        coverage = detector.calculate_box_coverage(
            detections=detections,

            image_width=100,

            image_height=100,
        )

        assert coverage == pytest.approx(1.0)


# ============================================================
# CONDITION ASSESSMENT TESTS
# ============================================================

class TestConditionAssessment:

    def test_no_damage(self, assessment_engine):

        result = assessment_engine.assess_damage([])

        assert result["status"] == (
            AssessmentStatus.NO_DAMAGE_DETECTED.value
        )

        assert not result["inspection_recommended"]


    def test_no_waste(self, assessment_engine):

        result = assessment_engine.assess_waste([])

        assert result["status"] == (
            AssessmentStatus.NO_WASTE_DETECTED.value
        )

        assert not result[
            "cleaning_assessment_recommended"
        ]


    def test_damage_detected(
        self,
        assessment_engine,
        damage_detections,
    ):

        result = assessment_engine.assess_damage(
            damage_detections
        )

        assert result["status"] == (
            AssessmentStatus.POSSIBLE_DAMAGE_DETECTED.value
        )

        assert result["inspection_recommended"]

        assert (
            MaintenanceAction.STRUCTURAL_INSPECTION.value
            in result["recommended_actions"]
        )


    def test_spalling_recommendation(
        self,
        assessment_engine,
        damage_detections,
    ):

        result = assessment_engine.assess_damage(
            damage_detections
        )

        assert (
            MaintenanceAction.REPAIR_INSPECTION.value
            in result["recommended_actions"]
        )


    def test_waste_detected(
        self,
        assessment_engine,
        waste_detections,
    ):

        result = assessment_engine.assess_waste(
            waste_detections
        )

        assert result["status"] == (
            AssessmentStatus.POSSIBLE_WASTE_DETECTED.value
        )

        assert result[
            "cleaning_assessment_recommended"
        ]


    def test_vegetation_recommendation(
        self,
        assessment_engine,
        waste_detections,
    ):

        result = assessment_engine.assess_waste(
            waste_detections
        )

        assert (
            MaintenanceAction.VEGETATION_CLEARING.value
            in result["recommended_actions"]
        )


    def test_low_confidence_filtering(
        self,
        assessment_engine,
    ):

        detections = [
            {
                "class_name": "crack",
                "confidence": 0.10,
            }
        ]

        result = assessment_engine.assess_damage(
            detections
        )

        assert result["total_detections"] == 0

        assert result["status"] == (
            AssessmentStatus.NO_DAMAGE_DETECTED.value
        )


    def test_confidence_threshold_boundary(
        self,
        assessment_engine,
    ):

        detections = [
            {
                "class_name": "crack",

                "confidence": CONFIDENCE_THRESHOLD,
            }
        ]

        result = assessment_engine.assess_damage(
            detections
        )

        assert result["total_detections"] == 1


    def test_unknown_class(
        self,
        assessment_engine,
    ):

        detections = [
            {
                "class_name": "unknown_object",

                "confidence": 0.90,
            }
        ]

        result = assessment_engine.assess_damage(
            detections
        )

        assert result["status"] == (
            AssessmentStatus.UNRECOGNIZED_DETECTIONS.value
        )

        assert (
            MaintenanceAction.MANUAL_REVIEW.value
            in result["recommended_actions"]
        )


    def test_insufficient_visibility(
        self,
        assessment_engine,
    ):

        result = assessment_engine.assess_damage(
            detections=[],

            visibility_adequate=False,
        )

        assert result["status"] == (
            AssessmentStatus.INSUFFICIENT_VISIBILITY.value
        )

        assert (
            MaintenanceAction.RESCAN_REQUIRED.value
            in result["recommended_actions"]
        )


    def test_label_normalization(
        self,
        assessment_engine,
    ):

        normalized = (
            assessment_engine.normalize_label(
                "Concrete Crack"
            )
        )

        assert normalized == "concrete_crack"


    @pytest.mark.parametrize(
        "confidence",
        [-0.5, 1.5, float("nan"), float("inf")],
    )
    def test_invalid_confidence(
        self,
        assessment_engine,
        confidence,
    ):

        detections = [
            {
                "class_name": "crack",

                "confidence": confidence,
            }
        ]

        with pytest.raises(ValueError):

            assessment_engine.assess_damage(
                detections
            )


    def test_combined_assessment(
        self,
        assessment_engine,
        damage_detections,
        waste_detections,
    ):

        damage_result = (
            assessment_engine.assess_damage(
                damage_detections
            )
        )

        waste_result = (
            assessment_engine.assess_waste(
                waste_detections
            )
        )

        combined = (
            assessment_engine.combine_assessments(
                damage_result=damage_result,

                waste_result=waste_result,
            )
        )

        assert combined["status"] == (
            AssessmentStatus
            .MULTIPLE_MAINTENANCE_CONCERNS.value
        )

        assert combined["damage_detected"]

        assert combined["waste_detected"]

        assert combined["all_scans_completed"]


    def test_incomplete_scan(
        self,
        assessment_engine,
    ):

        damage_result = (
            assessment_engine.assess_damage([])
        )

        combined = (
            assessment_engine.combine_assessments(
                damage_result=damage_result,

                waste_result=None,
            )
        )

        assert not combined["all_scans_completed"]

        assert "waste" in combined["incomplete_modes"]

        assert combined["status"] == (
            AssessmentStatus.NOT_ASSESSED.value
        )


# ============================================================
# INFERENCE RESPONSE TESTS
# ============================================================

class TestInferenceResponse:

    def test_response_structure(
        self,
        mock_detector,
        sample_frame,
    ):

        response, annotated_frame = (
            mock_detector.detect_frame(sample_frame)
        )

        required_fields = {
            "mode",
            "timestamp",
            "total_detections",
            "class_counts",
            "confidence_statistics",
            "detections",
            "assessment",
            "performance",
        }

        assert required_fields.issubset(
            response.keys()
        )

        assert response["total_detections"] == len(
            response["detections"]
        )

        assert annotated_frame is not None


    def test_annotation_shape(
        self,
        mock_detector,
        sample_frame,
    ):

        _, annotated_frame = (
            mock_detector.detect_frame(sample_frame)
        )

        assert (
            annotated_frame.shape
            == sample_frame.shape
        )

        assert annotated_frame.dtype == np.uint8


    def test_annotation_disabled(
        self,
        mock_detector,
        sample_frame,
    ):

        response, annotated_frame = (
            mock_detector.detect_frame(
                sample_frame,

                annotate=False,
            )
        )

        assert response is not None

        assert annotated_frame is None


    def test_no_detection_response(
        self,
        mock_detector,
        sample_frame,
    ):

        mock_detector.model.predict.return_value = [
            create_mock_result(
                sample_frame,
                mock_detector.class_names,
                [],
            )
        ]

        response, _ = mock_detector.detect_frame(
            sample_frame
        )

        assert response["total_detections"] == 0

        assert response["detections"] == []

        assert sum(
            response["class_counts"].values()
        ) == 0


# ============================================================
# PERFORMANCE TESTS
# ============================================================

class TestPerformance:

    def test_performance_structure(
        self,
        mock_detector,
        sample_frame,
    ):

        response, _ = (
            mock_detector.detect_frame(sample_frame)
        )

        performance = response["performance"]

        required_fields = {
            "prediction_latency_ms",
            "total_latency_ms",
            "preprocessing_ms",
            "inference_ms",
            "postprocessing_ms",
            "estimated_fps",
            "target_fps",
            "target_latency_ms",
            "meets_fps_target",
        }

        assert required_fields.issubset(
            performance.keys()
        )


    def test_latency_values(
        self,
        mock_detector,
        sample_frame,
    ):

        response, _ = (
            mock_detector.detect_frame(sample_frame)
        )

        performance = response["performance"]

        assert math.isfinite(
            performance["prediction_latency_ms"]
        )

        assert performance[
            "prediction_latency_ms"
        ] >= 0

        assert performance[
            "total_latency_ms"
        ] >= performance[
            "prediction_latency_ms"
        ]


    def test_fps_calculation(
        self,
        mock_detector,
        sample_frame,
    ):

        response, _ = (
            mock_detector.detect_frame(sample_frame)
        )

        performance = response["performance"]

        total_latency = performance[
            "total_latency_ms"
        ]

        assert total_latency > 0

        expected_fps = 1000 / total_latency

        assert performance[
            "estimated_fps"
        ] == pytest.approx(expected_fps)


    def test_target_fps(
        self,
        mock_detector,
        sample_frame,
    ):

        response, _ = (
            mock_detector.detect_frame(sample_frame)
        )

        performance = response["performance"]

        assert performance["target_fps"] == TARGET_FPS

        assert performance[
            "target_latency_ms"
        ] == pytest.approx(TARGET_LATENCY_MS)


    def test_fps_target_status(
        self,
        mock_detector,
        sample_frame,
    ):

        response, _ = (
            mock_detector.detect_frame(sample_frame)
        )

        performance = response["performance"]

        expected_status = (
            performance["estimated_fps"] >= TARGET_FPS
        )

        assert (
            performance["meets_fps_target"]
            == expected_status
        )


# ============================================================
# RESOURCE MANAGEMENT TESTS
# ============================================================

class TestResourceManagement:

    def test_release_model(self, mock_detector):

        assert mock_detector.model is not None

        mock_detector.release()

        assert mock_detector.model is None


    def test_predict_after_release(
        self,
        mock_detector,
        sample_frame,
    ):

        mock_detector.release()

        with pytest.raises(RuntimeError):

            mock_detector.predict(sample_frame)


    def test_context_manager(self, mock_detector):

        with mock_detector as detector:

            assert detector.model is not None

        assert mock_detector.model is None


    def test_model_warmup(self, mock_detector):

        warmup_time = mock_detector.warmup(
            iterations=2
        )

        assert math.isfinite(warmup_time)

        assert warmup_time >= 0

        assert mock_detector.model.predict.call_count == 2


# ============================================================
# REAL MODEL INTEGRATION TESTS
# ============================================================

@pytest.mark.skipif(
    not RUN_INTEGRATION,

    reason=(
        "Enable with RUN_INTEGRATION_TESTS=1"
    ),
)
class TestRealModelInference:

    @pytest.fixture(
        params=["damage", "waste"]
    )
    def real_detector(self, request):

        mode = request.param

        if mode == "damage":

            detector_class = DamageDetector

            model_path = DAMAGE_MODEL

        else:

            detector_class = WasteDetector

            model_path = WASTE_MODEL

        if not model_path.is_file():

            pytest.fail(
                f"Requested integration model is missing: "
                f"{model_path}"
            )

        with detector_class(
            model_path=model_path,

            image_size=IMAGE_SIZE,

            device=TEST_DEVICE,
        ) as detector:

            detector.warmup(iterations=3)

            yield detector


    @pytest.fixture
    def real_test_image(self):

        import cv2

        if not TEST_IMAGES_DIR.is_dir():

            pytest.fail(
                "Local canal test image directory missing."
            )

        images = sorted([
            path

            for path in TEST_IMAGES_DIR.rglob("*")

            if path.is_file()

            and path.suffix.lower()
            in IMAGE_EXTENSIONS
        ])

        if not images:

            pytest.fail(
                "No local canal test images found."
            )

        frame = cv2.imread(
            str(images[0])
        )

        if frame is None:

            pytest.fail(
                f"Unable to read test image: {images[0]}"
            )

        return frame


    def test_real_model_loading(
        self,
        real_detector,
    ):

        assert real_detector.model is not None

        assert len(real_detector.class_names) > 0


    def test_real_frame_inference(
        self,
        real_detector,
        real_test_image,
    ):

        response, annotated_frame = (
            real_detector.detect_frame(
                real_test_image
            )
        )

        assert isinstance(response, dict)

        assert annotated_frame is not None

        assert (
            annotated_frame.shape
            == real_test_image.shape
        )

        assert response["total_detections"] == len(
            response["detections"]
        )

        assert sum(
            response["class_counts"].values()
        ) == response["total_detections"]

        height, width = real_test_image.shape[:2]

        for detection in response["detections"]:

            confidence = detection["confidence"]

            box = detection["bounding_box"]

            assert math.isfinite(confidence)

            assert 0 <= confidence <= 1

            assert detection[
                "class_id"
            ] in real_detector.class_names

            assert 0 <= box["x1"] <= box["x2"] <= width

            assert 0 <= box["y1"] <= box["y2"] <= height


    def test_real_inference_performance(
        self,
        real_detector,
        real_test_image,
        record_property,
    ):

        latencies = []

        for _ in range(10):

            response, _ = real_detector.detect_frame(
                real_test_image,

                annotate=False,
            )

            latency = response["performance"][
                "total_latency_ms"
            ]

            assert math.isfinite(latency)

            assert latency > 0

            latencies.append(latency)

        mean_latency = float(
            np.mean(latencies)
        )

        p95_latency = float(
            np.percentile(latencies, 95)
        )

        estimated_fps = 1000 / mean_latency

        meets_fps_target = (
            estimated_fps >= TARGET_FPS
        )

        record_property(
            "mean_latency_ms",
            mean_latency,
        )

        record_property(
            "p95_latency_ms",
            p95_latency,
        )

        record_property(
            "estimated_fps",
            estimated_fps,
        )

        record_property(
            "meets_fps_target",
            meets_fps_target,
        )

        print("\nREAL MODEL PERFORMANCE")

        print(
            f"Mean latency: {mean_latency:.2f} ms"
        )

        print(
            f"P95 latency: {p95_latency:.2f} ms"
        )

        print(
            f"Estimated FPS: {estimated_fps:.2f}"
        )

        print(
            f"30 FPS target: "
            f"{'MET' if meets_fps_target else 'NOT MET'}"
        )

        # Performance targets are reported rather than
        # enforced as hardware-independent unit tests.

        assert estimated_fps > 0
