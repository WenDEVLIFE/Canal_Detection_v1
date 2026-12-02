
"""Real-time camera inference for CanalGuard AI."""

import argparse
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DAMAGE_MODEL = (
    ROOT_DIR / "models/trained/damage/best.pt"
)

WASTE_MODEL = (
    ROOT_DIR / "models/trained/waste/best.pt"
)

CAPTURE_DIR = (
    ROOT_DIR / "reports/camera_captures"
)

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

TARGET_FPS = 30
TARGET_LATENCY_MS = 1000 / TARGET_FPS

IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.7

FPS_WINDOW_SIZE = 30

WINDOW_NAME = "CanalGuard AI"


# ============================================================
# DEVICE MANAGEMENT
# ============================================================

def get_device(requested_device=None):
    """Select CUDA GPU or CPU."""

    if requested_device == "cpu":
        return "cpu"

    if requested_device == "0":

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")

        return "0"

    return "0" if torch.cuda.is_available() else "cpu"


def synchronize_device(device):
    """Wait for CUDA operations to complete."""

    if device != "cpu":
        torch.cuda.synchronize(int(device))


# ============================================================
# MODEL MANAGEMENT
# ============================================================

def load_model(mode, device, model_path=None):
    """Load only the selected scanning model."""

    if model_path is None:

        if mode == "damage":
            model_path = DAMAGE_MODEL

        elif mode == "waste":
            model_path = WASTE_MODEL

        else:
            raise ValueError(f"Invalid scanning mode: {mode}")

    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    print(f"Loading {mode} detection model...")
    print(f"Model path: {model_path}")

    model = YOLO(str(model_path))

    if model.task != "detect":
        raise ValueError(
            "Expected an object detection model."
        )

    model.to(
        "cpu" if device == "cpu"
        else f"cuda:{device}"
    )

    print(f"Model classes: {model.names}")
    print("Model loaded successfully.")

    return model


# ============================================================
# CAMERA MANAGEMENT
# ============================================================

def initialize_camera(
    source=0,
    width=CAMERA_WIDTH,
    height=CAMERA_HEIGHT,
    fps=TARGET_FPS,
):
    """Initialize the camera or video source."""

    capture = cv2.VideoCapture(source)

    if not capture.isOpened():

        capture.release()

        raise RuntimeError(
            f"Unable to open camera or video: {source}"
        )

    # Apply camera settings only to physical camera sources.
    if isinstance(source, int):

        capture.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            width,
        )

        capture.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            height,
        )

        capture.set(
            cv2.CAP_PROP_FPS,
            fps,
        )

        capture.set(
            cv2.CAP_PROP_BUFFERSIZE,
            1,
        )

    actual_width = int(
        capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    actual_height = int(
        capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    actual_fps = capture.get(
        cv2.CAP_PROP_FPS
    )

    print("\nCamera initialized.")
    print(
        f"Resolution: {actual_width} x {actual_height}"
    )
    print(f"Reported source FPS: {actual_fps:.2f}")
    print(f"Target FPS: {fps}")

    return capture


# ============================================================
# MODEL INFERENCE
# ============================================================

def predict_frame(
    model,
    frame,
    device,
    image_size=IMAGE_SIZE,
    confidence=CONFIDENCE_THRESHOLD,
):
    """Perform object detection on a camera frame."""

    synchronize_device(device)

    start_time = time.perf_counter()

    results = model.predict(
        source=frame,
        imgsz=image_size,
        conf=confidence,
        iou=IOU_THRESHOLD,
        device=device,
        half=False,
        rect=False,
        verbose=False,
        save=False,
        stream=False,
    )

    synchronize_device(device)

    end_time = time.perf_counter()

    latency_ms = (
        end_time - start_time
    ) * 1000

    return results[0], latency_ms


def warmup_model(
    model,
    device,
    image_size=IMAGE_SIZE,
    confidence=CONFIDENCE_THRESHOLD,
    iterations=5,
):
    """Warm up the model before real-time inference."""

    print("Warming up model...")

    dummy_frame = np.zeros(
        (image_size, image_size, 3),
        dtype=np.uint8,
    )

    for _ in range(iterations):

        prediction, _ = predict_frame(
            model=model,
            frame=dummy_frame,
            device=device,
            image_size=image_size,
            confidence=confidence,
        )

        del prediction

    print("Model warm-up completed.")


# ============================================================
# PERFORMANCE MONITORING
# ============================================================

def calculate_fps(frame_times):
    """Calculate rolling average processing FPS."""

    if not frame_times:
        return 0.0

    average_frame_time = float(
        np.mean(frame_times)
    )

    if average_frame_time <= 0:
        return 0.0

    return 1.0 / average_frame_time


def get_performance_color(fps):
    """Return a color based on the target FPS."""

    if fps >= TARGET_FPS:
        return (0, 255, 0)       # Green

    if fps >= 20:
        return (0, 255, 255)     # Yellow

    return (0, 0, 255)           # Red


# ============================================================
# DETECTION PROCESSING
# ============================================================

def extract_detections(result):
    """Convert YOLO detection results into dictionaries."""

    detections = []

    if result.boxes is None:
        return detections

    boxes = result.boxes

    coordinates = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    class_ids = boxes.cls.cpu().numpy()

    for coordinate, confidence, class_id in zip(
        coordinates,
        confidences,
        class_ids,
    ):

        class_id = int(class_id)

        detection = {
            "class_id": class_id,

            "class_name": result.names[class_id],

            "confidence": float(confidence),

            "bounding_box": {
                "x1": float(coordinate[0]),
                "y1": float(coordinate[1]),
                "x2": float(coordinate[2]),
                "y2": float(coordinate[3]),
            },
        }

        detections.append(detection)

    return detections


# ============================================================
# PRELIMINARY CONDITION ASSESSMENT
# ============================================================

def get_assessment(mode, detections):
    """Generate preliminary inspection guidance."""

    if not detections:

        return {
            "status": "No target objects detected",
            "recommendation": "Continue visual monitoring",
            "color": (200, 200, 200),
        }

    if mode == "damage":

        return {
            "status": "Possible structural damage",
            "recommendation": "Professional inspection advised",
            "color": (0, 165, 255),
        }

    return {
        "status": "Possible waste or vegetation",
        "recommendation": "Cleaning assessment advised",
        "color": (0, 165, 255),
    }


# ============================================================
# VISUALIZATION
# ============================================================

def draw_overlay(
    frame,
    mode,
    fps,
    latency_ms,
    detections,
    assessment,
    device,
):
    """Display inspection information on the camera frame."""

    performance_color = get_performance_color(fps)

    overlay = frame.copy()

    # Transparent information panel
    cv2.rectangle(
        overlay,
        (0, 0),
        (frame.shape[1], 235),
        (20, 20, 20),
        -1,
    )

    cv2.addWeighted(
        overlay,
        0.75,
        frame,
        0.25,
        0,
        frame,
    )

    mode_name = (
        "STRUCTURAL DAMAGE SCAN"
        if mode == "damage"
        else "WASTE SCAN"
    )

    lines = [
        ("CANALGUARD AI", (255, 255, 255)),

        (mode_name, (100, 255, 200)),

        (
            f"Processing FPS: {fps:.1f} / {TARGET_FPS}",
            performance_color,
        ),

        (
            f"Prediction latency: {latency_ms:.2f} ms",
            (255, 255, 255),
        ),

        (
            f"Detections: {len(detections)}",
            (255, 255, 255),
        ),

        (
            f"Device: {'CUDA GPU' if device != 'cpu' else 'CPU'}",
            (255, 255, 255),
        ),

        (
            assessment["status"],
            assessment["color"],
        ),

        (
            assessment["recommendation"],
            (255, 255, 255),
        ),
    ]

    y_position = 25

    for text, color in lines:

        cv2.putText(
            frame,
            text,
            (15, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

        y_position += 27

    # Keyboard controls
    cv2.putText(
        frame,
        "Q: Quit | S: Save | P: Pause",
        (15, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return frame


# ============================================================
# CAPTURE MANAGEMENT
# ============================================================

def save_capture(
    original_frame,
    annotated_frame,
    mode,
):
    """Save original and annotated inspection photographs."""

    output_dir = CAPTURE_DIR / mode

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    original_path = (
        output_dir / f"{timestamp}_original.jpg"
    )

    annotated_path = (
        output_dir / f"{timestamp}_detected.jpg"
    )

    original_saved = cv2.imwrite(
        str(original_path),
        original_frame,
    )

    annotated_saved = cv2.imwrite(
        str(annotated_path),
        annotated_frame,
    )

    if not original_saved or not annotated_saved:
        raise IOError("Unable to save inspection capture.")

    print("\nInspection capture saved:")
    print(f"Original: {original_path}")
    print(f"Annotated: {annotated_path}")


# ============================================================
# REAL-TIME CAMERA PIPELINE
# ============================================================

def run_camera(
    mode,
    source=0,
    model_path=None,
    requested_device=None,
    image_size=IMAGE_SIZE,
    confidence=CONFIDENCE_THRESHOLD,
):
    """Run an independent real-time scanning session."""

    device = get_device(requested_device)

    model = load_model(
        mode=mode,
        device=device,
        model_path=model_path,
    )

    warmup_model(
        model=model,
        device=device,
        image_size=image_size,
        confidence=confidence,
    )

    capture = initialize_camera(source)

    frame_times = deque(
        maxlen=FPS_WINDOW_SIZE
    )

    total_frames = 0
    paused = False

    original_frame = None
    annotated_frame = None

    try:

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL,
        )

        print("\nScanning started.")
        print("Q: Quit")
        print("S: Save inspection capture")
        print("P: Pause or resume")

        while True:

            loop_start = time.perf_counter()

            if not paused:

                success, frame = capture.read()

                if not success:

                    print(
                        "Camera frame unavailable or video ended."
                    )

                    break

                original_frame = frame.copy()

                # Execute the selected model.
                result, latency_ms = predict_frame(
                    model=model,
                    frame=frame,
                    device=device,
                    image_size=image_size,
                    confidence=confidence,
                )

                # Extract structured detection results.
                detections = extract_detections(
                    result
                )

                # Generate preliminary assessment.
                assessment = get_assessment(
                    mode,
                    detections,
                )

                # Draw YOLO bounding boxes.
                annotated_frame = result.plot()

                fps = calculate_fps(frame_times)

                # Display inspection information.
                annotated_frame = draw_overlay(
                    frame=annotated_frame,
                    mode=mode,
                    fps=fps,
                    latency_ms=latency_ms,
                    detections=detections,
                    assessment=assessment,
                    device=device,
                )

                total_frames += 1

                del result

            # Display latest processed frame.
            if annotated_frame is not None:

                cv2.imshow(
                    WINDOW_NAME,
                    annotated_frame,
                )

            key = cv2.waitKey(1) & 0xFF

            # Quit
            if key == ord("q") or key == 27:
                break

            # Save inspection capture
            if key == ord("s"):

                if (
                    original_frame is not None
                    and annotated_frame is not None
                ):

                    save_capture(
                        original_frame,
                        annotated_frame,
                        mode,
                    )

            # Pause or resume
            if key == ord("p"):

                paused = not paused

                frame_times.clear()

                print(
                    "Scanning paused."
                    if paused
                    else "Scanning resumed."
                )

                continue

            # Record complete processing time.
            if not paused:

                elapsed = (
                    time.perf_counter() - loop_start
                )

                frame_times.append(elapsed)

    except KeyboardInterrupt:

        print("\nScanning interrupted.")

    finally:

        capture.release()

        cv2.destroyAllWindows()

        del model

        if device != "cpu":
            torch.cuda.empty_cache()

        print("\n" + "=" * 50)
        print("CANALGUARD AI SCAN COMPLETED")
        print("=" * 50)

        print(f"Scanning mode: {mode}")
        print(f"Processed frames: {total_frames}")

        print(
            f"Recent processing FPS: "
            f"{calculate_fps(frame_times):.2f}"
        )

        print("Camera resources released.")


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "CanalGuard AI real-time camera scanner"
        )
    )

    parser.add_argument(
        "--mode",
        choices=["damage", "waste"],
        required=True,
        help="Select the scanning model.",
    )

    parser.add_argument(
        "--source",
        default="0",
        help="Camera index or video file path.",
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Override the default model weights.",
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

    args = parser.parse_args()

    if args.imgsz < 32 or args.imgsz % 32 != 0:

        parser.error(
            "--imgsz must be a positive multiple of 32."
        )

    if not 0 <= args.conf <= 1:

        parser.error(
            "--conf must be between 0 and 1."
        )

    # Convert numeric sources to camera indexes.
    source = (
        int(args.source)
        if args.source.isdigit()
        else args.source
    )

    run_camera(
        mode=args.mode,
        source=source,
        model_path=args.model,
        requested_device=args.device,
        image_size=args.imgsz,
        confidence=args.conf,
    )


if __name__ == "__main__":
    main()
