
"""Waste and vegetation detection module for CanalGuard AI."""

import gc
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT_DIR / "models/trained/waste/best.pt"
OUTPUT_DIR = ROOT_DIR / "reports/waste_predictions"

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.7

TARGET_FPS = 30
TARGET_LATENCY_MS = 1000 / TARGET_FPS


# ============================================================
# WASTE DETECTOR CLASS
# ============================================================

class WasteDetector:
    """Detect visible waste and vegetation in drainage canals."""

    def __init__(
        self,
        model_path=MODEL_PATH,
        image_size=IMAGE_SIZE,
        confidence=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        device=None,
    ):

        self.model_path = Path(model_path)
        self.image_size = image_size
        self.confidence = confidence
        self.iou = iou

        self.device = self.get_device(device)

        self.model = None
        self.class_names = {}
        self.loading_time_ms = 0.0

        if image_size < 32 or image_size % 32 != 0:
            raise ValueError(
                "Image size must be a positive multiple of 32."
            )

        if not 0 <= confidence <= 1:
            raise ValueError(
                "Confidence must be between 0 and 1."
            )

        if not 0 <= iou <= 1:
            raise ValueError(
                "IoU must be between 0 and 1."
            )

        self.load_model()


    # ========================================================
    # DEVICE MANAGEMENT
    # ========================================================

    @staticmethod
    def get_device(requested_device=None):

        if requested_device == "cpu":
            return "cpu"

        if requested_device == "0":

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable.")

            return "0"

        if requested_device is not None:
            raise ValueError(
                f"Unsupported device: {requested_device}"
            )

        return "0" if torch.cuda.is_available() else "cpu"


    def synchronize(self):

        if self.device != "cpu":
            torch.cuda.synchronize(int(self.device))


    # ========================================================
    # MODEL LOADING
    # ========================================================

    def load_model(self):

        if self.model is not None:
            return

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Waste model not found: {self.model_path}"
            )

        self.synchronize()

        start_time = time.perf_counter()

        model = YOLO(str(self.model_path))

        if model.task != "detect":
            raise ValueError(
                "Expected an object detection model."
            )

        model.to(
            "cpu"
            if self.device == "cpu"
            else f"cuda:{self.device}"
        )

        self.synchronize()

        self.loading_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        self.model = model
        self.class_names = dict(model.names)

        print("Waste model loaded successfully.")
        print(f"Device: {self.device}")
        print(f"Classes: {self.class_names}")
        print(f"Loading time: {self.loading_time_ms:.2f} ms")


    # ========================================================
    # MODEL WARM-UP
    # ========================================================

    def warmup(self, iterations=5):

        if iterations < 1:
            raise ValueError(
                "Warm-up iterations must be positive."
            )

        dummy_frame = np.zeros(
            (
                self.image_size,
                self.image_size,
                3,
            ),
            dtype=np.uint8,
        )

        start_time = time.perf_counter()

        for _ in range(iterations):
            self.predict(dummy_frame)

        return (
            time.perf_counter() - start_time
        ) * 1000


    # ========================================================
    # MODEL INFERENCE
    # ========================================================

    def predict(self, image):

        if self.model is None:
            raise RuntimeError("Waste model is not loaded.")

        if not isinstance(image, np.ndarray):
            raise TypeError(
                "Input must be a NumPy array."
            )

        if (
            image.size == 0
            or image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
        ):
            raise ValueError(
                "Expected a nonempty uint8 BGR image."
            )

        self.synchronize()

        start_time = time.perf_counter()

        results = self.model.predict(
            source=image,
            imgsz=self.image_size,
            conf=self.confidence,
            iou=self.iou,
            device=self.device,
            half=False,
            rect=False,
            verbose=False,
            save=False,
            stream=False,
        )

        self.synchronize()

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return results[0], latency_ms


    # ========================================================
    # DETECTION EXTRACTION
    # ========================================================

    def extract_detections(self, result):

        detections = []

        if result.boxes is None:
            return detections

        boxes = result.boxes

        coordinates = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy()

        image_height, image_width = result.orig_shape

        image_area = image_width * image_height

        for coordinate, confidence, class_id in zip(
            coordinates,
            confidences,
            class_ids,
        ):

            class_id = int(class_id)

            x1, y1, x2, y2 = map(float, coordinate)

            box_width = max(0.0, x2 - x1)
            box_height = max(0.0, y2 - y1)

            box_area = box_width * box_height

            detections.append({
                "class_id": class_id,

                "class_name": result.names[class_id],

                "confidence": float(confidence),

                "bounding_box": {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                },

                "bounding_box_width": box_width,

                "bounding_box_height": box_height,

                "bounding_box_area_pixels": box_area,

                "bounding_box_area_ratio": (
                    box_area / image_area
                ),
            })

        return detections


    # ========================================================
    # CLASS DISTRIBUTION
    # ========================================================

    def count_detections(self, detections):

        counts = {
            name: 0
            for name in self.class_names.values()
        }

        for detection in detections:

            name = detection["class_name"]

            counts[name] = counts.get(name, 0) + 1

        return counts


    # ========================================================
    # CONFIDENCE STATISTICS
    # ========================================================

    @staticmethod
    def calculate_confidence_statistics(detections):

        if not detections:

            return {
                "mean_confidence": None,
                "min_confidence": None,
                "max_confidence": None,
                "std_confidence": None,
            }

        confidences = np.asarray(
            [
                detection["confidence"]
                for detection in detections
            ],
            dtype=np.float64,
        )

        return {
            "mean_confidence": float(np.mean(confidences)),
            "min_confidence": float(np.min(confidences)),
            "max_confidence": float(np.max(confidences)),
            "std_confidence": float(np.std(confidences)),
        }


    # ========================================================
    # BOUNDING BOX COVERAGE
    # ========================================================

    @staticmethod
    def calculate_box_coverage(
        detections,
        image_width,
        image_height,
    ):

        if (
            not detections
            or image_width <= 0
            or image_height <= 0
        ):
            return 0.0

        mask = np.zeros(
            (image_height, image_width),
            dtype=np.uint8,
        )

        for detection in detections:

            box = detection["bounding_box"]

            x1 = int(np.clip(
                np.floor(box["x1"]), 0, image_width
            ))

            y1 = int(np.clip(
                np.floor(box["y1"]), 0, image_height
            ))

            x2 = int(np.clip(
                np.ceil(box["x2"]), 0, image_width
            ))

            y2 = int(np.clip(
                np.ceil(box["y2"]), 0, image_height
            ))

            if x2 > x1 and y2 > y1:

                mask[y1:y2, x1:x2] = 1

        return float(
            np.count_nonzero(mask) / mask.size
        )


    # ========================================================
    # PRELIMINARY WASTE ASSESSMENT
    # ========================================================

    @staticmethod
    def assess_waste(detections):

        if not detections:

            return {
                "status": "NO_WASTE_DETECTED",

                "message": (
                    "No target waste or vegetation detected."
                ),

                "recommendation": (
                    "Continue visual monitoring. "
                    "Hidden waste cannot be ruled out."
                ),

                "cleaning_assessment_recommended": False,
            }

        return {
            "status": "POSSIBLE_WASTE_DETECTED",

            "message": (
                "Possible waste or vegetation detected."
            ),

            "recommendation": (
                "Manual cleaning and obstruction "
                "assessment recommended."
            ),

            "cleaning_assessment_recommended": True,
        }


    # ========================================================
    # SINGLE FRAME DETECTION
    # ========================================================

    def detect_frame(
        self,
        frame,
        annotate=True,
        calculate_coverage=False,
    ):

        start_time = time.perf_counter()

        result, prediction_latency = self.predict(frame)

        detections = self.extract_detections(result)

        class_counts = self.count_detections(detections)

        confidence_statistics = (
            self.calculate_confidence_statistics(detections)
        )

        image_height, image_width = result.orig_shape

        coverage = (
            self.calculate_box_coverage(
                detections,
                image_width,
                image_height,
            )
            if calculate_coverage
            else None
        )

        assessment = self.assess_waste(detections)

        annotated_frame = (
            result.plot()
            if annotate
            else None
        )

        self.synchronize()

        total_latency = (
            time.perf_counter() - start_time
        ) * 1000

        estimated_fps = (
            1000 / total_latency
            if total_latency > 0
            else 0.0
        )

        speed = result.speed or {}

        response = {
            "mode": "waste",

            "timestamp": (
                datetime.now().astimezone().isoformat()
            ),

            "image_width": image_width,
            "image_height": image_height,

            "total_detections": len(detections),

            "class_counts": class_counts,

            "confidence_statistics": confidence_statistics,

            "bounding_box_coverage_ratio": coverage,

            "bounding_box_coverage_percentage": (
                coverage * 100
                if coverage is not None
                else None
            ),

            "detections": detections,

            "assessment": assessment,

            "performance": {
                "prediction_latency_ms": prediction_latency,

                "total_latency_ms": total_latency,

                "preprocessing_ms": float(
                    speed.get("preprocess") or 0
                ),

                "inference_ms": float(
                    speed.get("inference") or 0
                ),

                "postprocessing_ms": float(
                    speed.get("postprocess") or 0
                ),

                "estimated_fps": estimated_fps,

                "target_fps": TARGET_FPS,

                "target_latency_ms": TARGET_LATENCY_MS,

                "meets_fps_target": (
                    estimated_fps >= TARGET_FPS
                ),
            },
        }

        return response, annotated_frame


    # ========================================================
    # RESOURCE MANAGEMENT
    # ========================================================

    def release(self):

        self.model = None

        gc.collect()

        if self.device != "cpu":
            torch.cuda.empty_cache()


    def __enter__(self):

        return self


    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.release()
