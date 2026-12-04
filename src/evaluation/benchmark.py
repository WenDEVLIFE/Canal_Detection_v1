
"""Benchmark CanalGuard AI's damage and waste detection models."""

import argparse
import gc
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import psutil
import torch
import ultralytics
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

REPORT_DIR = (
    ROOT_DIR / "reports/benchmarks"
)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

MIB = 1024 ** 2

# FPS TARGET FOR TRAINING
TARGET_FPS = 30
TARGET_LATENCY_MS = 1000 / TARGET_FPS

# ============================================================
# DEVICE MANAGEMENT
# ============================================================

def get_device(requested_device=None):
    """Select CPU or CUDA device."""

    if requested_device == "cpu":
        return "cpu"

    if requested_device == "0":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")

        return "0"

    return "0" if torch.cuda.is_available() else "cpu"


def synchronize_device(device):
    """Wait for asynchronous CUDA operations to finish."""

    if device != "cpu":
        torch.cuda.synchronize(int(device))


def clear_memory(device):
    """Release unused Python objects and CUDA cache."""

    gc.collect()

    if device != "cpu":
        torch.cuda.empty_cache()


def get_ram_usage():
    """Return current process resident RAM usage in MiB."""

    process = psutil.Process()

    return process.memory_info().rss / MIB


def get_vram_usage(device):
    """Return current PyTorch-allocated GPU memory in MiB."""

    if device == "cpu":
        return None

    return torch.cuda.memory_allocated(int(device)) / MIB


def reset_peak_memory(device):
    """Reset CUDA peak-memory counters, ignoring unsupported device indices."""

    if device == "cpu":
        return

    try:
        torch.cuda.reset_peak_memory_stats(int(device))
    except RuntimeError:
        # Some CUDA builds reject an explicit device index for this
        # counter reset. Peak-memory stats are diagnostic only, so a
        # failed reset must not abort the benchmark.
        pass


# ============================================================
# IMAGE PREPARATION
# ============================================================

def load_test_images(source, max_images=20):
    """Load benchmark images into memory before timing."""

    source = Path(source)

    if source.is_file():
        image_paths = [source]

    elif source.is_dir():
        image_paths = sorted([
            path
            for path in source.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ])

    else:
        raise FileNotFoundError(
            f"Image source not found: {source}"
        )

    images = []

    for image_path in image_paths[:max_images]:

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Skipping unreadable image: {image_path}")
            continue

        images.append({
            "path": str(image_path),
            "image": image,
        })

    if not images:
        raise ValueError(
            f"No valid benchmark images found in: {source}"
        )

    print(f"Loaded {len(images)} benchmark images.")

    return images


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(model_path, device):
    """Load model and measure checkpoint loading time."""

    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    synchronize_device(device)

    start_time = time.perf_counter()

    model = YOLO(str(model_path))

    if model.task != "detect":
        raise ValueError("Expected an object detection model.")

    model.to("cpu" if device == "cpu" else f"cuda:{device}")

    synchronize_device(device)

    loading_time = (
        time.perf_counter() - start_time
    ) * 1000

    return model, loading_time


# ============================================================
# INFERENCE
# ============================================================

def predict(model, image, device, image_size, confidence):
    """Execute a single-image prediction."""

    return model.predict(
        source=image,
        imgsz=image_size,
        conf=confidence,
        iou=0.7,
        device=device,
        half=False,
        rect=False,
        verbose=False,
        save=False,
        stream=False,
    )


def warmup_model(
    model,
    images,
    device,
    image_size,
    confidence,
    iterations=10,
):
    """Warm up the inference pipeline before benchmarking."""

    print(f"Running {iterations} warm-up iterations...")

    start_time = time.perf_counter()

    for index in range(iterations):

        image = images[index % len(images)]["image"]

        results = predict(
            model,
            image,
            device,
            image_size,
            confidence,
        )

        synchronize_device(device)

        del results

    warmup_time = (
        time.perf_counter() - start_time
    ) * 1000

    print("Warm-up completed.")

    return warmup_time


# ============================================================
# LATENCY STATISTICS
# ============================================================


def calculate_statistics(latencies):
    """Calculate descriptive inference latency statistics."""

    latencies = np.asarray(
        latencies,
        dtype=np.float64,
    )

    mean_latency = float(np.mean(latencies))

    statistics = {"mean_latency_ms": mean_latency, "median_latency_ms": float(
        np.median(latencies)
    ), "min_latency_ms": float(
        np.min(latencies)
    ), "max_latency_ms": float(
        np.max(latencies)
    ), "p95_latency_ms": float(
        np.percentile(latencies, 95)
    ), "p99_latency_ms": float(
        np.percentile(latencies, 99)
    ), "std_latency_ms": float(
        np.std(latencies)
    ), "estimated_fps": (
        1000 / mean_latency
        if mean_latency > 0
        else 0
    ), "target_fps": TARGET_FPS, "target_latency_ms": TARGET_LATENCY_MS}

    # Target performance metrics

    statistics["meets_fps_target"] = (
        statistics["mean_latency_ms"] <= TARGET_LATENCY_MS
    )

    statistics["meets_p95_latency_target"] = (
        statistics["p95_latency_ms"] <= TARGET_LATENCY_MS
    )

    statistics["meets_p99_latency_target"] = (
        statistics["p99_latency_ms"] <= TARGET_LATENCY_MS
    )

    return statistics



# ============================================================
# MODEL BENCHMARK
# ============================================================

def benchmark_model(
    model_name,
    model_path,
    images,
    device,
    image_size=640,
    iterations=100,
    warmup_iterations=10,
    confidence=0.25,
):
    """Benchmark one model independently."""

    print("\n" + "=" * 65)
    print(f"BENCHMARKING: {model_name.upper()}")
    print("=" * 65)

    model_path = Path(model_path)

    clear_memory(device)

    ram_before = get_ram_usage()

    vram_before = get_vram_usage(device)

    reset_peak_memory(device)

    model = None

    try:
        # Load model
        model, loading_time = load_model(
            model_path,
            device,
        )

        ram_after_loading = get_ram_usage()

        vram_after_loading = get_vram_usage(device)

        print(f"Model loading: {loading_time:.2f} ms")

        # Warm up model
        warmup_time = warmup_model(
            model=model,
            images=images,
            device=device,
            image_size=image_size,
            confidence=confidence,
            iterations=warmup_iterations,
        )

        latency_records = []

        ram_samples = [
            ram_before,
            ram_after_loading,
            get_ram_usage(),
        ]

        if device != "cpu":
            initialization_peak_vram = (
                torch.cuda.max_memory_allocated(
                    int(device)
                ) / MIB
            )

            reset_peak_memory(device)

        else:
            initialization_peak_vram = None

        print(f"Running {iterations} benchmark iterations...")

        # Benchmark loop
        for index in range(iterations):

            sample = images[index % len(images)]

            image = sample["image"]

            synchronize_device(device)

            start_time = time.perf_counter()

            results = predict(
                model=model,
                image=image,
                device=device,
                image_size=image_size,
                confidence=confidence,
            )

            synchronize_device(device)

            end_time = time.perf_counter()

            latency = (
                end_time - start_time
            ) * 1000

            prediction = results[0]

            speed = prediction.speed

            detection_count = (
                len(prediction.boxes)
                if prediction.boxes is not None
                else 0
            )

            latency_records.append({
                "iteration": index + 1,

                "image": sample["path"],

                "latency_ms": latency,

                "preprocess_ms": float(
                    speed.get("preprocess") or 0
                ),

                "inference_ms": float(
                    speed.get("inference") or 0
                ),

                "postprocess_ms": float(
                    speed.get("postprocess") or 0
                ),

                "detections": detection_count,
            })

            ram_samples.append(get_ram_usage())

            del prediction
            del results

            if (index + 1) % 20 == 0:
                print(
                    f"Completed {index + 1}/{iterations}"
                )

        # Calculate latency statistics
        latencies = [
            record["latency_ms"]
            for record in latency_records
        ]

        statistics = calculate_statistics(latencies)

        # Collect final GPU memory statistics
        if device != "cpu":

            peak_vram = (
                torch.cuda.max_memory_allocated(
                    int(device)
                ) / MIB
            )

            peak_reserved_vram = (
                torch.cuda.max_memory_reserved(
                    int(device)
                ) / MIB
            )

        else:
            peak_vram = None
            peak_reserved_vram = None

        # Prepare summary
        summary = {
            "model_name": model_name,

            "model_path": str(model_path),

            "model_size_mib": (
                model_path.stat().st_size / MIB
            ),

            "device": device,

            "device_name": (
                torch.cuda.get_device_name(int(device))
                if device != "cpu"
                else "CPU"
            ),

            "image_size": image_size,

            "precision": "FP32 requested",

            "confidence_threshold": confidence,

            "iterations": iterations,

            "warmup_iterations": warmup_iterations,

            "number_of_test_images": len(images),

            "model_loading_ms": loading_time,

            "warmup_total_ms": warmup_time,

            **statistics,

            "mean_preprocessing_ms": float(
                np.mean([
                    record["preprocess_ms"]
                    for record in latency_records
                ])
            ),

            "mean_inference_ms": float(
                np.mean([
                    record["inference_ms"]
                    for record in latency_records
                ])
            ),

            "mean_postprocessing_ms": float(
                np.mean([
                    record["postprocess_ms"]
                    for record in latency_records
                ])
            ),

            "ram_before_mib": ram_before,

            "ram_after_loading_mib": ram_after_loading,

            "sampled_peak_ram_mib": max(ram_samples),

            "sampled_ram_increase_mib": (
                max(ram_samples) - ram_before
            ),

            "vram_before_mib": vram_before,

            "vram_after_loading_mib": vram_after_loading,

            "initialization_peak_vram_mib": (
                initialization_peak_vram
            ),

            "peak_allocated_vram_mib": peak_vram,

            "peak_reserved_vram_mib": peak_reserved_vram,

            "torch_version": str(torch.__version__),

            "ultralytics_version": ultralytics.__version__,
        }

        return summary, latency_records

    finally:
        # Unload the model before benchmarking another model.
        del model

        clear_memory(device)

        print(f"{model_name} benchmark finished.")


# ============================================================
# REPORT GENERATION
# ============================================================

def save_reports(
    summaries,
    all_latency_records,
    output_dir,
):
    """Save benchmark summaries and raw measurements."""

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_df = pd.DataFrame(summaries)

    summary_df.to_csv(
        output_dir / "benchmark_summary.csv",
        index=False,
    )

    with (
        output_dir / "benchmark_summary.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            summaries,
            file,
            indent=4,
            allow_nan=False,
        )

    for model_name, records in all_latency_records.items():

        pd.DataFrame(records).to_csv(
            output_dir / f"{model_name}_latencies.csv",
            index=False,
        )

    print(f"\nReports saved to: {output_dir}")


# ============================================================
# VISUALIZATION
# ============================================================

def generate_plots(
    summaries,
    all_latency_records,
    output_dir,
):
    """Generate benchmark comparison charts."""

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    model_names = [
        summary["model_name"]
        for summary in summaries
    ]

    # Average latency comparison
    plt.figure(figsize=(8, 5))

    plt.bar(
        model_names,
        [
            summary["mean_latency_ms"]
            for summary in summaries
        ],
    )

    plt.title("Average Processing Latency")
    plt.ylabel("Latency (ms)")
    plt.xlabel("Model")
    plt.tight_layout()

    plt.savefig(
        output_dir / "latency_comparison.png",
        dpi=150,
    )

    plt.close()

    # FPS comparison
    plt.figure(figsize=(8, 5))

    plt.bar(
        model_names,
        [
            summary["estimated_fps"]
            for summary in summaries
        ],
    )

    # Add the target FPS reference line
    plt.axhline(
        y=TARGET_FPS,
        color="red",
        linestyle="--",
        label=f"Target: {TARGET_FPS} FPS",
    )

    plt.title("Estimated Image Processing FPS")
    plt.ylabel("Images per second")
    plt.xlabel("Model")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "fps_comparison.png",
        dpi=150,
    )

    plt.close()

    # Model size comparison
    plt.figure(figsize=(8, 5))

    plt.bar(
        model_names,
        [
            summary["model_size_mib"]
            for summary in summaries
        ],
    )

    plt.title("Model File Size")
    plt.ylabel("Size (MiB)")
    plt.xlabel("Model")
    plt.tight_layout()

    plt.savefig(
        output_dir / "model_size_comparison.png",
        dpi=150,
    )

    plt.close()

    # Latency distribution
    plt.figure(figsize=(10, 6))

    for model_name, records in all_latency_records.items():

        plt.hist(
            [
                record["latency_ms"]
                for record in records
            ],
            bins=20,
            alpha=0.6,
            label=model_name,
        )

    plt.title("Processing Latency Distribution")
    plt.xlabel("Latency (ms)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_dir / "latency_distribution.png",
        dpi=150,
    )

    plt.close()



    print("Benchmark charts generated.")


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_results(summaries):
    """Display benchmark comparison in the terminal."""

    dataframe = pd.DataFrame(summaries)

    columns = [
        "model_name",
        "model_size_mib",
        "model_loading_ms",
        "mean_latency_ms",
        "p95_latency_ms",
        "p99_latency_ms",
        "estimated_fps",
        "target_fps",
        "target_latency_ms",
        "meets_fps_target",
        "meets_p95_latency_target",
        "meets_p99_latency_target",
        "sampled_peak_ram_mib",
        "peak_allocated_vram_mib",
    ]

    print("\n" + "=" * 80)
    print("CANALGUARD AI - BENCHMARK SUMMARY")
    print("=" * 80)

    print(
        dataframe[columns]
        .round(3)
        .to_string(index=False)
    )

    print("=" * 80)


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Benchmark CanalGuard AI models"
    )

    parser.add_argument(
        "--model",
        choices=["damage", "waste", "all"],
        default="all",
    )

    parser.add_argument(
        "--damage-model",
        type=Path,
        default=DAMAGE_MODEL,
    )

    parser.add_argument(
        "--waste-model",
        type=Path,
        default=WASTE_MODEL,
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help=(
            "Directory or image file to benchmark. Required; "
            "for example datasets/processed/damage/images/test"
        ),
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "0"],
        default=None,
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
    )

    args = parser.parse_args()

    if args.source is None:
        parser.error(
            "No --source given. Provide a directory of images, "
            "for example datasets/processed/damage/images/test"
        )

    if args.iterations < 1:
        parser.error("--iterations must be positive.")

    if args.warmup < 1:
        parser.error("--warmup must be positive.")

    if args.max_images < 1:
        parser.error("--max-images must be positive.")

    if args.imgsz < 32 or args.imgsz % 32 != 0:
        parser.error("--imgsz must be a positive multiple of 32.")

    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1.")

    device = get_device(args.device)

    print(f"Selected device: {device}")

    images = load_test_images(
        source=args.source,
        max_images=args.max_images,
    )

    models = {}

    if args.model in ("damage", "all"):
        models["damage"] = args.damage_model

    if args.model in ("waste", "all"):
        models["waste"] = args.waste_model

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = REPORT_DIR / f"benchmark_{timestamp}"

    summaries = []

    all_latency_records = {}

    for model_name, model_path in models.items():

        summary, records = benchmark_model(
            model_name=model_name,
            model_path=model_path,
            images=images,
            device=device,
            image_size=args.imgsz,
            iterations=args.iterations,
            warmup_iterations=args.warmup,
            confidence=args.conf,
        )

        summaries.append(summary)

        all_latency_records[model_name] = records

    save_reports(
        summaries,
        all_latency_records,
        output_dir,
    )

    generate_plots(
        summaries,
        all_latency_records,
        output_dir,
    )

    display_results(summaries)


if __name__ == "__main__":
    main()
