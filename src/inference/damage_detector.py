
"""Structural damage detection module for CanalGuard AI."""

import argparse
import gc
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.assessment.coverage import calculate_damage_coverage


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT_DIR / "models/trained/damage/best.pt"

OUTPUT_DIR = ROOT_DIR / "reports/damage_predictions"

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.7

TARGET_FPS = 30
TARGET_LATENCY_MS = 1000 / TARGET_FPS

MIB = 1024 ** 2


# ============================================================
# DAMAGE DETECTOR CLASS
# ============================================================

class DamageDetector:
    """Detect visible structural damage in concrete canals."""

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
        """Select GPU or CPU for inference."""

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
        """Synchronize asynchronous CUDA operations."""

        if self.device != "cpu":
            torch.cuda.synchronize(int(self.device))


    # ========================================================
    # MODEL LOADING
    # ========================================================

    def load_model(self):
        """Load trained damage detection weights."""

        if self.model is not None:
            return

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Damage model not found: {self.model_path}"
            )

        print("\nLoading structural damage model...")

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

        print("Damage model loaded successfully.")
        print(f"Device: {self.device}")
        print(f"Classes: {self.class_names}")
        print(f"Loading time: {self.loading_time_ms:.2f} ms")


    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    def get_model_info(self):
        """Return model metadata and configuration."""

        return {
            "model_name": self.model_path.name,
            "model_path": str(self.model_path),

            "model_size_mib": (
                self.model_path.stat().st_size / MIB
            ),

            "device": self.device,

            "device_name": (
                torch.cuda.get_device_name(int(self.device))
                if self.device != "cpu"
                else "CPU"
            ),

            "image_size": self.image_size,
            "confidence_threshold": self.confidence,
            "iou_threshold": self.iou,
            "classes": self.class_names,
            "number_of_classes": len(self.class_names),
            "loading_time_ms": self.loading_time_ms,
            "target_fps": TARGET_FPS,
            "target_latency_ms": TARGET_LATENCY_MS,
        }


    # ========================================================
    # MODEL WARM-UP
    # ========================================================

    def warmup(self, iterations=5):
        """Initialize the inference pipeline."""

        if iterations < 1:
            raise ValueError(
                "Warm-up iterations must be positive."
            )

        print("\nWarming up damage detection model...")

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

            result, _ = self.predict(dummy_frame)

            del result

        self.synchronize()

        warmup_time = (
            time.perf_counter() - start_time
        ) * 1000

        print(f"Warm-up completed: {warmup_time:.2f} ms")

        return warmup_time


    # ========================================================
    # MODEL INFERENCE
    # ========================================================

    def predict(self, image):
        """Execute structural damage detection."""

        if self.model is None:
            raise RuntimeError("Damage model is not loaded.")

        if not isinstance(image, np.ndarray):
            raise TypeError(
                "Input must be a NumPy image array."
            )

        if image.size == 0:
            raise ValueError("Input image is empty.")

        if (
            image.ndim != 3
            or image.shape[2] != 3
            or image.dtype != np.uint8
        ):
            raise ValueError(
                "Expected a uint8 BGR image with 3 channels."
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
        """Convert YOLO predictions into structured data."""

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

            area_ratio = (
                box_area / image_area
                if image_area > 0
                else 0.0
            )

            detection = {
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

                "bounding_box_area_ratio": area_ratio,
            }

            detections.append(detection)

        return detections


    # ========================================================
    # CLASS DISTRIBUTION
    # ========================================================

    def count_detections(self, detections):
        """Count detected structural defects by class."""

        counts = {
            name: 0
            for name in self.class_names.values()
        }

        for detection in detections:

            class_name = detection["class_name"]

            counts[class_name] = (
                counts.get(class_name, 0) + 1
            )

        return counts


    # ========================================================
    # CONFIDENCE STATISTICS
    # ========================================================

    def calculate_confidence_statistics(self, detections):
        """Summarize confidence scores of detected objects."""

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
            "mean_confidence": float(
                np.mean(confidences)
            ),

            "min_confidence": float(
                np.min(confidences)
            ),

            "max_confidence": float(
                np.max(confidences)
            ),

            "std_confidence": float(
                np.std(confidences)
            ),
        }


    # ========================================================
    # PRELIMINARY DAMAGE ASSESSMENT
    # ========================================================

    def assess_damage(self, detections):
        """Generate preliminary structural inspection guidance."""

        if not detections:

            return {
                "status": "NO_DAMAGE_DETECTED",

                "message": (
                    "No target structural defects detected."
                ),

                "recommendation": (
                    "Continue visual monitoring. "
                    "Hidden damage cannot be ruled out."
                ),

                "inspection_recommended": False,
            }

        return {
            "status": "POSSIBLE_DAMAGE_DETECTED",

            "message": (
                "Possible visible structural damage detected."
            ),

            "recommendation": (
                "Professional structural inspection advised."
            ),

            "inspection_recommended": True,
        }


    # ========================================================
    # SINGLE FRAME DETECTION
    # ========================================================

    def detect_frame(
        self,
        frame,
        annotate=True,
    ):
        """Process an individual image or camera frame."""

        start_time = time.perf_counter()

        result, prediction_latency = self.predict(frame)

        detections = self.extract_detections(result)

        class_counts = self.count_detections(detections)

        confidence_statistics = (
            self.calculate_confidence_statistics(detections)
        )

        assessment = self.assess_damage(detections)

        image_height, image_width = result.orig_shape

        damage_coverage = calculate_damage_coverage(
            detections,
            image_width,
            image_height,
        )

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
            "mode": "damage",

            "timestamp": (
                datetime.now().astimezone().isoformat()
            ),

            "image_width": image_width,
            "image_height": image_height,

            "total_detections": len(detections),

            "class_counts": class_counts,

            "confidence_statistics": (
                confidence_statistics
            ),

            "detections": detections,

            "assessment": assessment,

            "damage_coverage": damage_coverage,

            "performance": {
                "prediction_latency_ms": (
                    prediction_latency
                ),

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
    # IMAGE DETECTION
    # ========================================================

    def detect_image(
        self,
        image_path,
        save=True,
    ):
        """Analyze a canal photograph."""

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Unable to read image: {image_path}"
            )

        response, annotated_image = self.detect_frame(image)

        response["source_image"] = str(image_path)

        if save:

            self.save_results(
                response=response,
                annotated_image=annotated_image,
                image_name=image_path.stem,
            )

        return response, annotated_image


    # ========================================================
    # SAVE DETECTION RESULTS
    # ========================================================

    def save_results(
        self,
        response,
        annotated_image,
        image_name,
    ):
        """Save annotated image and structured JSON report."""

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        output_dir = OUTPUT_DIR / timestamp

        output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        image_output = (
            output_dir / f"{image_name}_detected.jpg"
        )

        report_output = (
            output_dir / "detection_report.json"
        )

        if annotated_image is not None:

            success = cv2.imwrite(
                str(image_output),
                annotated_image,
            )

            if not success:
                raise IOError(
                    "Unable to save annotated image."
                )

        with report_output.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                response,
                file,
                indent=4,
                allow_nan=False,
            )

        print(f"\nResults saved to: {output_dir}")

        return output_dir


    # ========================================================
    # RESOURCE MANAGEMENT
    # ========================================================

    def release(self):
        """Release model resources."""

        self.model = None

        gc.collect()

        if self.device != "cpu":
            torch.cuda.empty_cache()

        print("Damage detector resources released.")


    def __enter__(self):
        return self


    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        self.release()


# ============================================================
# DISPLAY DETECTION RESULTS
# ============================================================

def display_results(response):
    """Display structural detection results in the terminal."""

    print("\n" + "=" * 65)
    print("CANALGUARD AI - STRUCTURAL DAMAGE DETECTION")
    print("=" * 65)

    print(f"Total detections: {response['total_detections']}")

    print("\nCLASS COUNTS")

    for class_name, count in response["class_counts"].items():

        print(f"{class_name}: {count}")

    print("\nDETECTED OBJECTS")

    for index, detection in enumerate(
        response["detections"],
        start=1,
    ):

        print(
            f"{index}. "
            f"{detection['class_name']} "
            f"- {detection['confidence']:.2%}"
        )

    confidence = response["confidence_statistics"]

    if confidence["mean_confidence"] is not None:

        print("\nCONFIDENCE STATISTICS")

        print(
            f"Mean confidence: "
            f"{confidence['mean_confidence']:.2%}"
        )

        print(
            f"Minimum confidence: "
            f"{confidence['min_confidence']:.2%}"
        )

        print(
            f"Maximum confidence: "
            f"{confidence['max_confidence']:.2%}"
        )

    performance = response["performance"]

    print("\nPERFORMANCE")

    print(
        f"Prediction latency: "
        f"{performance['prediction_latency_ms']:.2f} ms"
    )

    print(
        f"Total latency: "
        f"{performance['total_latency_ms']:.2f} ms"
    )

    print(
        f"Estimated FPS: "
        f"{performance['estimated_fps']:.2f}"
    )

    print(
        f"Target FPS: {TARGET_FPS}"
    )

    print(
        f"30 FPS target: "
        f"{'PASSED' if performance['meets_fps_target'] else 'FAILED'}"
    )

    assessment = response["assessment"]

    print("\nPRELIMINARY ASSESSMENT")

    print(assessment["message"])
    print(assessment["recommendation"])

    print("=" * 65)


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="CanalGuard AI structural damage detector"
    )

    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to canal image.",
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "0"],
        default=None,
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=IMAGE_SIZE,
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=CONFIDENCE_THRESHOLD,
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=IOU_THRESHOLD,
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display annotated image.",
    )

    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Disable saving detection reports.",
    )

    args = parser.parse_args()

    with DamageDetector(
        model_path=args.model,
        image_size=args.imgsz,
        confidence=args.conf,
        iou=args.iou,
        device=args.device,
    ) as detector:

        detector.warmup()

        response, annotated_image = detector.detect_image(
            image_path=args.source,
            save=not args.no_save,
        )

        display_results(response)

        if args.show:

            try:

                cv2.imshow(
                    "CanalGuard AI - Damage Detection",
                    annotated_image,
                )

                cv2.waitKey(0)

            finally:

                cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
