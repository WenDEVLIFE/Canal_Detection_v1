"""Desktop test harness for the CanalGuard AI detection models.

The file is split in two layers:

* Pure helpers (``run_inference``, ``format_results``, image discovery) that
  need no GUI at all, so the inference path can be exercised headlessly.
* ``CanalGuardHarness``, a thin Tkinter window over those helpers.

Run the GUI:
    python -m src.gui.test_harness

Headless check (no window opened):
    python -m src.gui.test_harness --headless --mode damage \
        --image "datasets/processed/damage/images/test/E (100).jpg"

Window smoke test (renders, then closes itself after 1.5 s):
    python -m src.gui.test_harness --self-test
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import textwrap
import threading
import time
import traceback
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# Never let ultralytics try to pip-install packages at import time.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

MODES = ("damage", "waste")

MODE_TITLES = {
    "damage": "Damage",
    "waste": "Waste",
}

MODEL_PATHS = {
    "damage": ROOT_DIR / "models/trained/damage/best.pt",
    "waste": ROOT_DIR / "models/trained/waste/best.pt",
}

TEST_IMAGE_DIRS = {
    "damage": ROOT_DIR / "datasets/processed/damage/images/test",
    "waste": ROOT_DIR / "datasets/processed/waste_iwhr/images/test",
}

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}

CANVAS_BACKGROUND = (28, 28, 30)

# A drag smaller than this on either axis is treated as a click, not a crop.
MIN_CROP_SIZE = 32

CROP_OUTLINE = "#ffd400"

# Deterministic, high-contrast palette. A class name always maps to the same
# colour through a CRC, so the legend stays stable across runs and sessions.
CLASS_COLORS = (
    (230, 25, 75),
    (60, 180, 75),
    (46, 204, 240),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (0, 160, 160),
    (250, 190, 90),
    (128, 0, 0),
    (170, 110, 240),
)

PANEL_BG = "#141416"
PANEL_FG = "#e8e8e8"
CANVAS_BG_HEX = "#1c1c1e"


# ============================================================
# IMAGE DISCOVERY AND LOADING
# ============================================================

def list_test_images(mode):
    """Return the sorted test-split images for a scanning mode."""

    directory = TEST_IMAGE_DIRS[mode]

    if not directory.is_dir():
        return []

    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def first_test_image(mode):
    """Return the first test-split image for a mode, or None."""

    images = list_test_images(mode)

    return images[0] if images else None


def load_bgr_image(image_path):
    """Read an image from disk as a uint8 BGR array.

    Both detectors require a NumPy array, never a path, so every caller goes
    through here.
    """

    import cv2

    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(f"Unable to decode image: {path}")

    return image


# ============================================================
# CROP REGION (ORIGINAL-IMAGE PIXELS)
# ============================================================

def order_corners(values):
    """Return ``(x1, y1, x2, y2)`` in pixel ints with the top-left first.

    A drag can start at any corner, so the corners are sorted here once
    instead of every caller remembering which way the mouse moved.
    """

    x1, y1, x2, y2 = values

    if x1 > x2:

        x1, x2 = x2, x1

    if y1 > y2:

        y1, y2 = y2, y1

    return (
        int(round(float(x1))),
        int(round(float(y1))),
        int(round(float(x2))),
        int(round(float(y2))),
    )


def parse_crop_spec(text):
    """Parse a ``x1,y1,x2,y2`` command-line crop into a corner tuple."""

    if text is None:

        return None

    parts = str(text).strip().replace(" ", "").split(",")

    if len(parts) != 4:

        raise ValueError(
            "Crop must be four comma-separated integers: x1,y1,x2,y2"
        )

    try:

        values = [float(part) for part in parts]

    except (TypeError, ValueError):

        raise ValueError(
            f"Crop must be four integers in image pixels, got: {text}"
        )

    return order_corners(values)


def clamp_crop(crop, image_width, image_height):
    """Clip a crop to the frame; return None if it is smaller than 32x32.

    Both axes use half-open pixel edges, so ``(0, 0, 32, 32)`` keeps exactly
    32x32 pixels. A rectangle that collapses to nothing (a click) is dropped.
    """

    if crop is None:

        return None

    x1, y1, x2, y2 = order_corners(crop)

    width = int(image_width)
    height = int(image_height)

    x1 = min(max(x1, 0), width)
    y1 = min(max(y1, 0), height)
    x2 = min(max(x2, 0), width)
    y2 = min(max(y2, 0), height)

    if x2 - x1 < MIN_CROP_SIZE or y2 - y1 < MIN_CROP_SIZE:

        return None

    return (x1, y1, x2, y2)


def crop_frame(bgr_image, crop):
    """Cut the selected region out of a BGR frame.

    Returns ``(image, info)``. ``info`` is None when there is no usable crop,
    so callers fall back to the untouched frame. The crop is always expressed
    in original-image pixels and applied before detection.
    """

    height, width = bgr_image.shape[:2]

    clamped = clamp_crop(crop, width, height)

    if clamped is None:

        return bgr_image, None

    x1, y1, x2, y2 = clamped

    # Column slicing breaks contiguity; the detector copies the buffer, so
    # hand it a compact array instead of a strided view.
    cropped = np.ascontiguousarray(bgr_image[y1:y2, x1:x2])

    info = {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "width": x2 - x1,
        "height": y2 - y1,
        "image_width": width,
        "image_height": height,
    }

    return cropped, info


def rebase_detections(detections, crop_info):
    """Shift crop-local boxes back into original-image pixels.

    The detector reports coordinates relative to the cropped frame it was
    given. Canvas overlays and the report both speak original-image pixels,
    so the crop origin is added back here. Detections without a usable box are
    passed through untouched.
    """

    if not crop_info:

        return list(detections or [])

    offset_x = crop_info["x1"]
    offset_y = crop_info["y1"]

    rebased = []

    for detection in detections or []:

        box = detection.get("bounding_box") or {}

        try:

            shifted = {
                "x1": float(box["x1"]) + offset_x,
                "y1": float(box["y1"]) + offset_y,
                "x2": float(box["x2"]) + offset_x,
                "y2": float(box["y2"]) + offset_y,
            }

        except (KeyError, TypeError, ValueError):

            rebased.append(detection)

            continue

        copy = dict(detection)
        copy["bounding_box"] = shifted

        rebased.append(copy)

    return rebased


def run_cropped_inference(mode, bgr_image, crop=None, detector_cache=None):
    """Crop first, then run the unchanged pipeline on the selected region.

    Returns ``(result, crop_info)``. Detections are rebased to original-image
    pixels and the reported frame size stays the source photo's, so the canvas
    and the report share one coordinate space. The assessment itself still
    sees exactly what the detector saw: the cropped frame.
    """

    cropped, crop_info = crop_frame(bgr_image, crop)

    result = run_inference(mode, cropped, detector_cache)

    if crop_info is None:

        return result, None

    response = result["response"]

    response["detections"] = rebase_detections(
        response.get("detections") or [],
        crop_info,
    )

    response["image_width"] = crop_info["image_width"]
    response["image_height"] = crop_info["image_height"]

    return result, crop_info


# ============================================================
# PURE INFERENCE PATH
# ============================================================

def run_inference(mode, bgr_image, detector_cache=None):
    """Run detection, coverage and assessment for one frame.

    Returns a dict with ``response``, ``coverage``, ``assessment`` and
    ``latency_ms``. ``detector_cache`` is an optional dict keyed by mode; when
    supplied, loaded detectors are stored there so switching modes does not
    reload weights.

    Nothing here imports or touches Tkinter, so it can be tested headlessly.
    """

    if mode not in MODES:
        raise ValueError(f"Unsupported mode: {mode}")

    if not isinstance(bgr_image, np.ndarray):
        raise TypeError(
            "run_inference expects a NumPy BGR image, not a file path."
        )

    from src.assessment.condition_assessment import ConditionAssessment
    from src.assessment.coverage import calculate_damage_coverage
    from src.inference.damage_detector import DamageDetector
    from src.inference.waste_detector import WasteDetector

    cache = {} if detector_cache is None else detector_cache

    detector = cache.get(mode)

    if detector is None:

        detector = (
            DamageDetector()
            if mode == "damage"
            else WasteDetector()
        )

        cache[mode] = detector

    start_time = time.perf_counter()

    response, _ = detector.detect_frame(bgr_image, annotate=False)

    latency_ms = (time.perf_counter() - start_time) * 1000.0

    detections = response.get("detections") or []

    width = int(response["image_width"])
    height = int(response["image_height"])

    # The detectors do not expose a uniform coverage payload: damage always
    # embeds ``damage_coverage`` while waste only fills a single bounding-box
    # ratio when asked. Rasterising the emitted boxes here gives the same
    # pixel-accurate, per-class result for both modes.
    coverage = calculate_damage_coverage(detections, width, height)

    assessment = ConditionAssessment().assess(
        mode,
        detections,
        coverage=coverage,
    )

    return {
        "response": response,
        "coverage": coverage,
        "assessment": assessment,
        "latency_ms": latency_ms,
    }


# ============================================================
# RESULT FORMATTING
# ============================================================

def _format_ratio(ratio):
    """Render a coverage ratio as both a percentage and a raw fraction."""

    if ratio is None:
        return "n/a"

    value = float(ratio)

    return f"{value * 100:.2f}%  ({value:.4f})"


def format_results(result, image_name, crop_info=None):
    """Build the read-only report shown in the panel and printed headlessly."""

    response = result["response"]
    coverage = result["coverage"]
    assessment = result["assessment"]

    detections = response.get("detections") or []

    lines = []

    lines.append("CANALGUARD AI \u2014 MODEL TEST HARNESS")
    lines.append("=" * 62)

    lines.append(f"{'MODE':<22}{str(response.get('mode', 'n/a')).upper()}")
    lines.append(f"{'IMAGE':<22}{image_name}")
    lines.append(
        f"{'PIXEL SIZE':<22}"
        f"{response.get('image_width')} x {response.get('image_height')}"
    )

    if crop_info:

        frame_area = (
            float(crop_info["image_width"])
            * float(crop_info["image_height"])
        )

        crop_area = float(crop_info["width"]) * float(crop_info["height"])

        share = (crop_area / frame_area) if frame_area else 0.0

        lines.append(
            f"{'CROP':<22}"
            f"{crop_info['width']} x {crop_info['height']} from "
            f"({crop_info['x1']}, {crop_info['y1']})  "
            f"{share * 100:.2f}% of frame"
        )

    lines.append(
        f"{'TOTAL DETECTIONS':<22}"
        f"{response.get('total_detections', len(detections))}"
    )

    lines.append("")
    lines.append("CLASS COUNTS")

    class_counts = response.get("class_counts") or {}

    if class_counts:

        for class_name in sorted(class_counts):

            lines.append(f"  {class_name:<26}{class_counts[class_name]}")

    else:

        lines.append("  (none)")

    lines.append("")
    lines.append("DETECTIONS")

    if detections:

        for index, detection in enumerate(detections, start=1):

            box = detection.get("bounding_box") or {}

            lines.append(
                f"  {index:>2}. {str(detection.get('class_name', '?')):<16}"
                f"{float(detection.get('confidence', 0.0)):.3f}  "
                f"({box.get('x1', 0.0):.1f}, {box.get('y1', 0.0):.1f}) - "
                f"({box.get('x2', 0.0):.1f}, {box.get('y2', 0.0):.1f})"
            )

    else:

        lines.append("  (none)")

    lines.append("")
    lines.append("COVERAGE")
    lines.append(
        f"  {'total':<26}"
        f"{_format_ratio(coverage.get('total_coverage_ratio'))}"
    )

    per_class = coverage.get("per_class") or {}

    if per_class:

        for class_id in sorted(per_class):

            entry = per_class[class_id]

            lines.append(
                f"  {str(entry.get('class_name', class_id)):<26}"
                f"{_format_ratio(entry.get('coverage_ratio'))}"
            )

    else:

        lines.append("  (no covered pixels)")

    lines.append("")
    lines.append("ASSESSMENT")
    lines.append(f"  {'status':<26}{assessment.get('status', 'n/a')}")
    lines.append(
        f"  {'severity':<26}{assessment.get('severity') or 'n/a'}"
    )

    actions = assessment.get("recommended_actions") or []

    lines.append(
        f"  {'recommended actions':<26}"
        f"{', '.join(actions) if actions else 'n/a'}"
    )

    lines.append("")
    lines.append("RECOMMENDATION")

    recommendation = assessment.get("recommendation") or "n/a"

    for chunk in textwrap.wrap(recommendation, width=56) or ["n/a"]:

        lines.append(f"  {chunk}")

    lines.append("")
    lines.append("PERFORMANCE")
    lines.append(f"  {'harness latency':<26}{result['latency_ms']:.2f} ms")

    performance = response.get("performance") or {}

    for label, key in (
        ("detector total", "total_latency_ms"),
        ("model inference", "inference_ms"),
    ):

        value = performance.get(key)

        if value is not None:

            lines.append(f"  {label:<26}{float(value):.2f} ms")

    mean_confidence = (
        (response.get("confidence_statistics") or {}).get("mean_confidence")
    )

    if mean_confidence is not None:

        lines.append(
            f"  {'mean confidence':<26}{float(mean_confidence):.3f}"
        )

    return "\n".join(lines)


# ============================================================
# CANVAS RENDERING
# ============================================================

def color_for_class(class_name):
    """Return a stable colour for a class name."""

    if not class_name:

        return CLASS_COLORS[0]

    index = zlib.crc32(str(class_name).encode("utf-8")) % len(CLASS_COLORS)

    return CLASS_COLORS[index]


def fit_image_to_canvas(
    image_width,
    image_height,
    canvas_width,
    canvas_height,
):
    """Return the letterbox geometry used for both drawing and hit-testing.

    ``scale_x`` and ``scale_y`` differ only inside rounding, matching the
    exact resize the annotated frame goes through, so a canvas point maps back
    to the pixel the user actually sees under the cursor.
    """

    canvas_width = max(int(canvas_width), 1)
    canvas_height = max(int(canvas_height), 1)

    scale = min(
        canvas_width / image_width,
        canvas_height / image_height,
    )

    draw_width = max(1, int(round(image_width * scale)))
    draw_height = max(1, int(round(image_height * scale)))

    return {
        "canvas_width": canvas_width,
        "canvas_height": canvas_height,
        "image_width": image_width,
        "image_height": image_height,
        "draw_width": draw_width,
        "draw_height": draw_height,
        "offset_x": (canvas_width - draw_width) // 2,
        "offset_y": (canvas_height - draw_height) // 2,
        "scale_x": draw_width / image_width,
        "scale_y": draw_height / image_height,
    }


def canvas_to_image(canvas_x, canvas_y, geometry):
    """Map a canvas point to original-image pixels, clamped to the photo."""

    image_x = (canvas_x - geometry["offset_x"]) / geometry["scale_x"]
    image_y = (canvas_y - geometry["offset_y"]) / geometry["scale_y"]

    image_x = min(max(image_x, 0.0), float(geometry["image_width"]))
    image_y = min(max(image_y, 0.0), float(geometry["image_height"]))

    return image_x, image_y


def image_to_canvas(image_x, image_y, geometry):
    """Map original-image pixels to canvas points."""

    canvas_x = geometry["offset_x"] + image_x * geometry["scale_x"]
    canvas_y = geometry["offset_y"] + image_y * geometry["scale_y"]

    return canvas_x, canvas_y


def render_annotated_image(
    bgr_image,
    detections,
    canvas_width,
    canvas_height,
    gui,
):
    """Letterbox the photo onto the canvas and draw boxes with PIL.

    Boxes arrive in ORIGINAL image pixels. They are mapped through the same
    scale factors used to resize the photo, then offset by the letterbox
    padding, so a box always lands on the pixels it actually covers. Images
    larger than the canvas are scaled down by ``min(w_ratio, h_ratio)``;
    smaller ones are scaled up to fit, and the unused axis is padded.
    """

    Image = gui.Image
    ImageDraw = gui.ImageDraw
    ImageFont = gui.ImageFont

    # BGR -> RGB without pulling in cv2 just for a channel swap.
    rgb = np.ascontiguousarray(bgr_image[:, :, ::-1])

    source = Image.fromarray(rgb)

    image_width, image_height = source.size

    geometry = fit_image_to_canvas(
        image_width,
        image_height,
        canvas_width,
        canvas_height,
    )

    canvas_width = geometry["canvas_width"]
    canvas_height = geometry["canvas_height"]
    draw_width = geometry["draw_width"]
    draw_height = geometry["draw_height"]
    offset_x = geometry["offset_x"]
    offset_y = geometry["offset_y"]
    scale_x = geometry["scale_x"]
    scale_y = geometry["scale_y"]

    resized = source.resize(
        (draw_width, draw_height),
        Image.Resampling.LANCZOS,
    )

    frame = Image.new("RGB", (canvas_width, canvas_height), CANVAS_BACKGROUND)
    frame.paste(resized, (offset_x, offset_y))

    draw = ImageDraw.Draw(frame)
    font = ImageFont.load_default()

    for detection in detections:

        box = detection.get("bounding_box") or {}

        try:

            x1 = offset_x + float(box["x1"]) * scale_x
            y1 = offset_y + float(box["y1"]) * scale_y
            x2 = offset_x + float(box["x2"]) * scale_x
            y2 = offset_y + float(box["y2"]) * scale_y

        except (KeyError, TypeError, ValueError):

            continue

        x1 = min(max(x1, offset_x), offset_x + draw_width - 1)
        y1 = min(max(y1, offset_y), offset_y + draw_height - 1)
        x2 = min(max(x2, offset_x), offset_x + draw_width - 1)
        y2 = min(max(y2, offset_y), offset_y + draw_height - 1)

        if x2 <= x1 or y2 <= y1:

            continue

        class_name = str(detection.get("class_name", "?"))
        confidence = float(detection.get("confidence", 0.0))
        color = color_for_class(class_name)

        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        label = f"{class_name} {confidence:.2f}"

        text_box = draw.textbbox((0, 0), label, font=font)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]

        label_x = min(max(x1, 0), max(canvas_width - text_width - 2, 0))
        label_y = y1 - text_height - 4

        if label_y < 0:

            label_y = min(y1 + 2, max(canvas_height - text_height - 2, 0))

        draw.rectangle(
            [
                label_x,
                label_y,
                label_x + text_width + 2,
                label_y + text_height + 2,
            ],
            fill=color,
        )

        text_color = (0, 0, 0) if sum(color) > 380 else (255, 255, 255)

        draw.text(
            (label_x + 1, label_y + 1),
            label,
            fill=text_color,
            font=font,
        )

    return frame


# ============================================================
# GUI DEPENDENCIES
# ============================================================

def _import_gui():
    """Import Tkinter and Pillow lazily so headless runs never need them."""

    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from PIL import Image, ImageDraw, ImageFont, ImageTk

    return SimpleNamespace(
        tk=tk,
        ttk=ttk,
        filedialog=filedialog,
        messagebox=messagebox,
        Image=Image,
        ImageDraw=ImageDraw,
        ImageFont=ImageFont,
        ImageTk=ImageTk,
    )


# ============================================================
# TKINTER WINDOW
# ============================================================

class CanalGuardHarness:
    """Thin Tkinter layer over :func:`run_inference`."""

    def __init__(self, root, gui):
        self.root = root
        self.gui = gui

        self.detector_cache = {}
        self.image_cache = {}

        self.current_image_path = None
        self.current_bgr = None
        self.current_detections = []

        self.running = False
        self.loading_mode = None

        self.last_canvas_size = (0, 0)
        self.resize_job = None
        self.render_pending = False

        self.canvas_photo = None

        # Crop selection lives in ORIGINAL-image pixels, never canvas pixels.
        self.crop_rect = None
        self.drag_start = None
        self.drag_rect_id = None
        self.crop_rect_id = None

        self.mode_buttons = []

        self._build_window()

    # --------------------------------------------------------
    # WIDGET CONSTRUCTION
    # --------------------------------------------------------

    def _build_window(self):

        tk = self.gui.tk
        ttk = self.gui.ttk

        self.root.title("CanalGuard AI \u2014 Model Test Harness")
        self.root.minsize(1100, 720)
        self.root.geometry("1280x820")

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        # ---------------- toolbar ----------------

        toolbar = ttk.Frame(self.root, padding=(10, 8))
        toolbar.grid(row=0, column=0, sticky="ew")

        ttk.Label(toolbar, text="Mode:").grid(
            row=0,
            column=0,
            padx=(0, 6),
        )

        self.mode_var = tk.StringVar(value="damage")

        for index, mode in enumerate(MODES):

            button = ttk.Radiobutton(
                toolbar,
                text=MODE_TITLES[mode],
                variable=self.mode_var,
                value=mode,
                command=self._on_mode_change,
            )

            button.grid(row=0, column=index + 1, padx=(0, 10))

            self.mode_buttons.append(button)

        self.open_button = ttk.Button(
            toolbar,
            text="Open image\u2026",
            command=self.open_image,
        )

        self.open_button.grid(row=0, column=3, padx=(12, 6))

        self.random_button = ttk.Button(
            toolbar,
            text="Random test image",
            command=self.random_image,
        )

        self.random_button.grid(row=0, column=4, padx=(0, 6))

        self.clear_crop_button = ttk.Button(
            toolbar,
            text="Clear crop",
            command=self.clear_crop,
        )

        self.clear_crop_button.grid(row=0, column=5, padx=(0, 6))

        self.run_button = ttk.Button(
            toolbar,
            text="Run",
            command=self.run_inference_clicked,
        )

        self.run_button.grid(row=0, column=6, padx=(6, 0))

        # ---------------- main area ----------------

        main = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        main.grid(row=1, column=0, sticky="nsew")

        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=0, minsize=440)
        main.rowconfigure(0, weight=1)

        canvas_frame = ttk.Frame(main)
        canvas_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        canvas_frame.columnconfigure(0, weight=1)
        canvas_frame.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            canvas_frame,
            bg=CANVAS_BG_HEX,
            highlightthickness=0,
        )

        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<ButtonPress-1>", self._on_crop_start)
        self.canvas.bind("<B1-Motion>", self._on_crop_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_crop_end)
        self.canvas.bind("<ButtonPress-3>", self._on_crop_clear_event)
        self.canvas.bind("<Button-2>", self._on_crop_clear_event)

        self.root.bind("<Escape>", self._on_crop_clear_event)

        panel_frame = ttk.Frame(main)
        panel_frame.grid(row=0, column=1, sticky="nsew")
        panel_frame.columnconfigure(0, weight=1)
        panel_frame.rowconfigure(0, weight=1)

        self.results = tk.Text(
            panel_frame,
            wrap="word",
            font=("DejaVu Sans Mono", 10),
            bg=PANEL_BG,
            fg=PANEL_FG,
            insertbackground=PANEL_FG,
            relief="flat",
            padx=10,
            pady=10,
            state="disabled",
        )

        self.results.grid(row=0, column=0, sticky="nsew")

        scrollbar = ttk.Scrollbar(
            panel_frame,
            orient="vertical",
            command=self.results.yview,
        )

        scrollbar.grid(row=0, column=1, sticky="ns")
        self.results.configure(yscrollcommand=scrollbar.set)

        # ---------------- status bar ----------------

        status = ttk.Frame(self.root, padding=(10, 4))
        status.grid(row=2, column=0, sticky="ew")
        status.columnconfigure(1, weight=1)

        self.model_status_var = tk.StringVar()
        self.message_var = tk.StringVar(
            value="Choose a mode, open an image, then press Run."
        )

        ttk.Label(
            status,
            textvariable=self.model_status_var,
        ).grid(row=0, column=0, sticky="w")

        ttk.Label(
            status,
            textvariable=self.message_var,
            anchor="e",
        ).grid(row=0, column=1, sticky="e", padx=(12, 0))

        self._set_results(
            "No image loaded.\n\n"
            "Open an image or pick a random test image, then press Run."
        )

        self._update_random_state()
        self._refresh_model_status()

    # --------------------------------------------------------
    # SMALL UI HELPERS
    # --------------------------------------------------------

    def _images_for(self, mode):

        if mode not in self.image_cache:

            self.image_cache[mode] = list_test_images(mode)

        return self.image_cache[mode]

    def _set_results(self, text):

        self.results.configure(state="normal")
        self.results.delete("1.0", "end")
        self.results.insert("1.0", text)
        self.results.configure(state="disabled")

    def _refresh_model_status(self):

        parts = []

        for mode in MODES:

            if mode in self.detector_cache:

                state = "loaded"

            elif self.loading_mode == mode:

                state = "loading\u2026"

            elif not MODEL_PATHS[mode].is_file():

                state = "weights missing"

            else:

                state = "not loaded"

            parts.append(f"{mode} model: {state}")

        self.model_status_var.set("   |   ".join(parts))

    def _update_random_state(self, enabled=True):

        mode = self.mode_var.get()

        directory = TEST_IMAGE_DIRS[mode]

        has_images = bool(self._images_for(mode))

        if enabled and has_images:

            self.random_button.state(["!disabled"])

        else:

            self.random_button.state(["disabled"])

        if not directory.is_dir():

            self.message_var.set(
                f"{MODE_TITLES[mode]} test split not found: {directory}"
            )

        elif not has_images:

            self.message_var.set(
                f"No images in {MODE_TITLES[mode]} test split: {directory}"
            )

        else:

            self.message_var.set(
                f"{MODE_TITLES[mode]} test split: {len(self._images_for(mode))} images."
            )

    def _set_controls_enabled(self, enabled):

        state = ["!disabled"] if enabled else ["disabled"]

        for widget in (
            self.open_button,
            self.run_button,
            self.clear_crop_button,
            *self.mode_buttons,
        ):

            widget.state(state)

        if enabled:

            self._update_random_state()

        else:

            self.random_button.state(["disabled"])

    def _on_mode_change(self):

        self._update_random_state()

    # --------------------------------------------------------
    # IMAGE PREVIEW
    # --------------------------------------------------------

    def _preview(self, image_path, quiet=False):
        """Load and display a photo without running inference."""

        try:

            image = load_bgr_image(image_path)

        except Exception as exc:

            if not quiet:

                self.gui.messagebox.showerror(
                    "CanalGuard AI \u2014 cannot open image",
                    str(exc),
                )

            return False

        self.current_image_path = Path(image_path)
        self.current_bgr = image
        self.current_detections = []

        # A new photo means a new coordinate space: never carry a crop over.
        self.crop_rect = None
        self.drag_start = None

        self._render_canvas()

        height, width = image.shape[:2]

        self._set_results(
            f"IMAGE PREVIEW\n{'=' * 62}\n"
            f"{'mode':<22}{MODE_TITLES[self.mode_var.get()]}\n"
            f"{'image':<22}{Path(image_path).name}\n"
            f"{'pixel size':<22}{width} x {height}\n\n"
            "No inference has run yet. Press Run to analyse this image."
        )

        self.message_var.set(
            f"Loaded {Path(image_path).name}. Press Run to analyse."
        )

        return True

    def open_image(self):

        initial = (
            str(self.current_image_path.parent)
            if self.current_image_path is not None
            else str(TEST_IMAGE_DIRS[self.mode_var.get()])
        )

        filename = self.gui.filedialog.askopenfilename(
            title="Open canal image",
            initialdir=initial,
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )

        if not filename:

            return

        self._preview(filename)

    def random_image(self):

        mode = self.mode_var.get()

        images = self._images_for(mode)

        if not images:

            self.gui.messagebox.showinfo(
                "CanalGuard AI",
                f"No test images found for {mode} in {TEST_IMAGE_DIRS[mode]}",
            )

            return

        self._preview(random.choice(images))

    # --------------------------------------------------------
    # CANVAS RENDERING
    # --------------------------------------------------------

    def _render_canvas(self):

        if self.current_bgr is None:

            self.canvas.delete("all")
            self.canvas_photo = None
            self.crop_rect_id = None
            self.drag_rect_id = None

            return

        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()

        if width <= 1 or height <= 1:

            # The canvas has not been mapped yet; retry shortly.
            if not self.render_pending:

                self.render_pending = True
                self.root.after(50, self._render_after_pending)

            return

        rendered = render_annotated_image(
            self.current_bgr,
            self.current_detections,
            width,
            height,
            self.gui,
        )

        self.canvas_photo = self.gui.ImageTk.PhotoImage(rendered)

        self.canvas.delete("all")

        self.crop_rect_id = None
        self.drag_rect_id = None

        self.canvas.create_image(
            width // 2,
            height // 2,
            image=self.canvas_photo,
            anchor="center",
        )

        self._draw_crop_overlay()

    def _render_after_pending(self):

        self.render_pending = False

        self._render_canvas()

    def _on_canvas_configure(self, event):

        if self.current_bgr is None:

            return

        size = (event.width, event.height)

        if size == self.last_canvas_size:

            return

        self.last_canvas_size = size

        if self.resize_job is not None:

            self.root.after_cancel(self.resize_job)

        self.resize_job = self.root.after(120, self._render_after_resize)

    def _render_after_resize(self):

        self.resize_job = None

        self._render_canvas()

    # --------------------------------------------------------
    # CROP SELECTION
    # --------------------------------------------------------

    def _canvas_geometry(self):
        """Return the current letterbox geometry, or None before first paint."""

        if self.current_bgr is None:

            return None

        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()

        if width <= 1 or height <= 1:

            return None

        image_height, image_width = self.current_bgr.shape[:2]

        return fit_image_to_canvas(
            image_width,
            image_height,
            width,
            height,
        )

    def _point_on_image(self, x, y, geometry):
        """True when a canvas point falls inside the photo, not the letterbox."""

        left = geometry["offset_x"]
        top = geometry["offset_y"]
        right = left + geometry["draw_width"]
        bottom = top + geometry["draw_height"]

        return left <= x <= right and top <= y <= bottom

    def _clamp_canvas_point(self, point, geometry):
        """Keep a drag point on the photo so the crop cannot leave the frame."""

        x = min(
            max(point[0], geometry["offset_x"]),
            geometry["offset_x"] + geometry["draw_width"],
        )
        y = min(
            max(point[1], geometry["offset_y"]),
            geometry["offset_y"] + geometry["draw_height"],
        )

        return x, y

    def _on_crop_start(self, event):
        """Begin a rubber-band selection with the left button."""

        if self.running:

            return

        if self.crop_rect is not None:

            self._delete_item(self.crop_rect_id)
            self.crop_rect_id = None

        geometry = self._canvas_geometry()

        if geometry is None or not self._point_on_image(event.x, event.y, geometry):

            return

        self.drag_start = (event.x, event.y)

    def _on_crop_drag(self, event):
        """Update the dashed outline while the mouse is still down."""

        if self.drag_start is None:

            return

        geometry = self._canvas_geometry()

        if geometry is None:

            return

        x1, y1 = self._clamp_canvas_point(self.drag_start, geometry)
        x2, y2 = self._clamp_canvas_point((event.x, event.y), geometry)

        if self.drag_rect_id is None:

            self.drag_rect_id = self.canvas.create_rectangle(
                x1,
                y1,
                x2,
                y2,
                outline=CROP_OUTLINE,
                width=2,
                dash=(4, 3),
            )

        else:

            self.canvas.coords(self.drag_rect_id, x1, y1, x2, y2)

    def _on_crop_end(self, event):
        """Commit the drag as a crop, or ignore it when it is just a click."""

        if self.drag_start is None:

            return

        start = self.drag_start
        self.drag_start = None

        self._delete_item(self.drag_rect_id)
        self.drag_rect_id = None

        geometry = self._canvas_geometry()

        if geometry is None:

            return

        start = self._clamp_canvas_point(start, geometry)
        end = self._clamp_canvas_point((event.x, event.y), geometry)

        x1, y1 = canvas_to_image(start[0], start[1], geometry)
        x2, y2 = canvas_to_image(end[0], end[1], geometry)

        selected = clamp_crop(
            (x1, y1, x2, y2),
            geometry["image_width"],
            geometry["image_height"],
        )

        if selected is None:

            self.message_var.set(
                f"Selection too small (minimum {MIN_CROP_SIZE} x "
                f"{MIN_CROP_SIZE} px); crop unchanged."
            )

            # The press hid the old outline; put it back because the crop is
            # still active for the next Run.
            self._draw_crop_overlay()

            return

        self.crop_rect = selected

        self._draw_crop_overlay()

        self.message_var.set(
            f"Crop {selected[2] - selected[0]} x {selected[3] - selected[1]} "
            f"at ({selected[0]}, {selected[1]}). Press Run to analyse it."
        )

    def _on_crop_clear_event(self, event=None):
        """Right-click, middle-click or Escape clears the selection."""

        self.clear_crop()

    def clear_crop(self):
        """Remove the selection and go back to full-frame analysis."""

        self.crop_rect = None
        self.drag_start = None

        self._delete_item(self.drag_rect_id)
        self.drag_rect_id = None

        self._delete_item(self.crop_rect_id)
        self.crop_rect_id = None

        if self.current_bgr is not None:

            self.message_var.set(
                "Crop cleared; Run analyses the full frame."
            )

    def _delete_item(self, item_id):
        """Delete a canvas item if it still exists (resize wipes them)."""

        if item_id is None:

            return

        try:

            self.canvas.delete(item_id)

        except Exception:

            pass

    def _draw_crop_overlay(self):
        """Redraw the committed crop rectangle in canvas space."""

        self._delete_item(self.crop_rect_id)
        self.crop_rect_id = None

        if self.crop_rect is None:

            return

        geometry = self._canvas_geometry()

        if geometry is None:

            return

        x1, y1 = image_to_canvas(self.crop_rect[0], self.crop_rect[1], geometry)
        x2, y2 = image_to_canvas(self.crop_rect[2], self.crop_rect[3], geometry)

        self.crop_rect_id = self.canvas.create_rectangle(
            x1,
            y1,
            x2,
            y2,
            outline=CROP_OUTLINE,
            width=2,
            dash=(6, 4),
        )

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    def run_inference_clicked(self):

        if self.running:

            return

        if self.current_image_path is None:

            self.gui.messagebox.showinfo(
                "CanalGuard AI",
                "Open an image first, or pick a random test image.",
            )

            return

        mode = self.mode_var.get()

        self.running = True
        self.loading_mode = None if mode in self.detector_cache else mode

        self._set_controls_enabled(False)

        self.run_button.configure(text="Running\u2026")

        self.message_var.set(
            f"Running {MODE_TITLES[mode].lower()} inference on "
            f"{self.current_image_path.name}\u2026"
        )

        self._refresh_model_status()

        worker = threading.Thread(
            target=self._worker,
            args=(mode, str(self.current_image_path), self.crop_rect),
            daemon=True,
        )

        worker.start()

    def _worker(self, mode, image_path, crop=None):
        """Runs OFF the Tk thread. Results are marshalled back via ``after``."""

        try:

            image = load_bgr_image(image_path)

            result, crop_info = run_cropped_inference(
                mode,
                image,
                crop,
                self.detector_cache,
            )

        except Exception:

            tb = traceback.format_exc()

            self.root.after(0, self._on_error, mode, tb)

            return

        self.root.after(
            0,
            self._on_success,
            mode,
            image_path,
            image,
            result,
            crop_info,
        )

    def _on_success(self, mode, image_path, image, result, crop_info=None):

        self.running = False
        self.loading_mode = None

        self.current_image_path = Path(image_path)
        self.current_bgr = image
        self.current_detections = result["response"].get("detections") or []

        self._render_canvas()

        self._set_results(
            format_results(result, Path(image_path).name, crop_info)
        )

        self.run_button.configure(text="Run")

        self._set_controls_enabled(True)

        self._refresh_model_status()

        self.message_var.set(
            f"{MODE_TITLES[mode]} inference complete \u2014 "
            f"{len(self.current_detections)} detection(s)."
        )

    def _on_error(self, mode, tb):

        self.running = False
        self.loading_mode = None

        self.run_button.configure(text="Run")

        self._set_controls_enabled(True)

        self._refresh_model_status()

        last_line = tb.strip().splitlines()[-1] if tb.strip() else "Unknown error"

        self._set_results(
            "INFERENCE ERROR\n"
            f"{'=' * 62}\n"
            f"mode: {mode}\n\n"
            f"{tb}"
        )

        self.message_var.set(f"{MODE_TITLES[mode]} inference failed.")

        self.gui.messagebox.showerror(
            "CanalGuard AI \u2014 inference failed",
            f"{MODE_TITLES[mode]} inference failed:\n\n{last_line}",
        )

    # --------------------------------------------------------
    # SELF-TEST SUPPORT
    # --------------------------------------------------------

    def set_mode(self, mode):

        if mode not in MODES:

            return

        self.mode_var.set(mode)

        self._update_random_state()

        self._refresh_model_status()

    def preview_sample_for_self_test(self):
        """Show a real test image so the self-test proves pixels render."""

        for mode in MODES:

            images = self._images_for(mode)

            if images:

                self.set_mode(mode)

                return self._preview(images[0], quiet=True)

        return False


# ============================================================
# ENTRY POINTS
# ============================================================

def launch_gui(mode="damage", auto_close_ms=None):
    """Create the window and run the Tk event loop."""

    try:

        gui = _import_gui()

    except Exception:

        print(
            "Unable to load Tkinter/Pillow. The GUI needs a display; "
            "use --headless instead.",
            file=sys.stderr,
        )

        traceback.print_exc()

        return 1

    try:

        root = gui.tk.Tk()

    except Exception:

        print(
            "Unable to create a Tk window (no display?). "
            "Use --headless instead.",
            file=sys.stderr,
        )

        traceback.print_exc()

        return 1

    app = CanalGuardHarness(root, gui)

    app.set_mode(mode)

    if auto_close_ms is not None:

        try:

            app.preview_sample_for_self_test()

        except Exception:

            # The self-test still proves the window renders without a photo.
            traceback.print_exc()

        print(
            f"[self-test] window shown; closing in {auto_close_ms} ms",
            flush=True,
        )

        root.after(auto_close_ms, root.destroy)

    root.mainloop()

    if auto_close_ms is not None:

        print("[self-test] window destroyed; exit 0", flush=True)

    return 0


def headless_main(mode, image_path=None, crop=None):
    """Run the full pipeline without a window and print the report."""

    if image_path is None:

        image_path = first_test_image(mode)

        if image_path is None:

            print(
                f"No test images found for mode '{mode}' in "
                f"{TEST_IMAGE_DIRS[mode]}",
                file=sys.stderr,
            )

            return 1

    path = Path(image_path)

    try:

        image = load_bgr_image(path)

    except Exception:

        traceback.print_exc()

        return 1

    crop_rect = None

    if crop is not None:

        height, width = image.shape[:2]

        crop_rect = clamp_crop(crop, width, height)

        if crop_rect is None:

            print(
                f"Crop {tuple(int(value) for value in crop)} is smaller than "
                f"{MIN_CROP_SIZE}x{MIN_CROP_SIZE} or outside the "
                f"{width}x{height} frame; analysing the full image.",
                file=sys.stderr,
            )

    try:

        result, crop_info = run_cropped_inference(
            mode,
            image,
            crop_rect,
        )

    except Exception:

        traceback.print_exc()

        return 1

    print(format_results(result, path.name, crop_info))

    return 0


def main(argv=None):

    parser = argparse.ArgumentParser(
        description="CanalGuard AI desktop model test harness."
    )

    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run inference without a window and print the report.",
    )

    parser.add_argument(
        "--mode",
        choices=MODES,
        default="damage",
        help="Scanning mode (default: damage).",
    )

    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help=(
            "Image to analyse in headless mode. Defaults to the first "
            "image of the selected mode's test split."
        ),
    )

    parser.add_argument(
        "--self-test",
        dest="self_test",
        action="store_true",
        help="Open the window, render a sample image, close after 1.5 s.",
    )

    parser.add_argument(
        "--crop",
        default=None,
        metavar="X1,Y1,X2,Y2",
        help=(
            "Crop rectangle in ORIGINAL image pixels, applied before "
            "detection. Smallest accepted selection is "
            f"{MIN_CROP_SIZE}x{MIN_CROP_SIZE} px."
        ),
    )

    args = parser.parse_args(argv)

    crop = None

    if args.crop:

        try:

            crop = parse_crop_spec(args.crop)

        except ValueError as exc:

            parser.error(str(exc))

    if args.headless:

        return headless_main(args.mode, args.image, crop)

    if args.self_test:

        return launch_gui(mode=args.mode, auto_close_ms=1500)

    return launch_gui(mode=args.mode)


if __name__ == "__main__":

    sys.exit(main())
