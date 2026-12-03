
"""Post-training model quantization for CanalGuard AI."""

import argparse
import json
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import ultralytics
import yaml
from ultralytics import YOLO

from src.optimization.export_tflite import TFLiteExporter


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

DAMAGE_DATASET = (
    ROOT_DIR / "datasets/processed/damage/data.yaml"
)

WASTE_DATASET = (
    ROOT_DIR / "datasets/processed/waste/data.yaml"
)

OUTPUT_DIR = (
    ROOT_DIR / "models/exported/tflite"
)

REPORT_DIR = (
    ROOT_DIR / "reports/quantization"
)

IMAGE_SIZE = 640
BATCH_SIZE = 1

TARGET_FPS = 30
TARGET_LATENCY_MS = 1000 / TARGET_FPS

CALIBRATION_FRACTION = 1.0

WARMUP_ITERATIONS = 10
BENCHMARK_ITERATIONS = 100

NUM_THREADS = 4

MAX_MAP_DROP = 0.02

MIB = 1024 ** 2


# ============================================================
# MODEL QUANTIZER CLASS
# ============================================================

class ModelQuantizer:
    """Quantize trained CanalGuard AI detection models."""

    def __init__(
        self,
        image_size=IMAGE_SIZE,
        calibration_fraction=CALIBRATION_FRACTION,
        num_threads=NUM_THREADS,
        max_map_drop=MAX_MAP_DROP,
    ):

        if image_size < 32 or image_size % 32 != 0:
            raise ValueError(
                "Image size must be a positive multiple of 32."
            )

        if not 0 < calibration_fraction <= 1:
            raise ValueError(
                "Calibration fraction must be between 0 and 1."
            )

        if num_threads < 1:
            raise ValueError(
                "Number of threads must be positive."
            )

        if not 0 <= max_map_drop <= 1:
            raise ValueError(
                "Maximum mAP drop must be between 0 and 1."
            )

        self.image_size = image_size

        self.calibration_fraction = calibration_fraction

        self.num_threads = num_threads

        self.max_map_drop = max_map_drop

        # Reuse the existing TFLite utilities.
        self.exporter = TFLiteExporter(
            image_size=image_size,
            precision="fp32",
            backend="litert",
            num_threads=num_threads,
        )

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )


    # ========================================================
    # FILE VALIDATION
    # ========================================================

    @staticmethod
    def validate_paths(model_path, dataset_path):
        """Validate model and dataset configuration paths."""

        model_path = Path(model_path).resolve()

        dataset_path = Path(dataset_path).resolve()

        if not model_path.is_file():

            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        if model_path.suffix.lower() != ".pt":

            raise ValueError(
                "Expected a PyTorch .pt checkpoint."
            )

        if not dataset_path.is_file():

            raise FileNotFoundError(
                f"Dataset not found: {dataset_path}"
            )

        return model_path, dataset_path


    # ========================================================
    # CALIBRATION DATASET PREPARATION
    # ========================================================

    @staticmethod
    def prepare_calibration_dataset(
        dataset_path,
        output_path,
    ):
        """Create a calibration YAML using training images only."""

        dataset_path = Path(dataset_path).resolve()

        with dataset_path.open(
            encoding="utf-8"
        ) as file:

            config = yaml.safe_load(file)

        if not config.get("train"):

            raise ValueError(
                "Dataset YAML has no training split."
            )

        if not config.get("names"):

            raise ValueError(
                "Dataset YAML has no class names."
            )

        dataset_root = Path(
            config.get("path") or dataset_path.parent
        )

        if not dataset_root.is_absolute():

            dataset_root = (
                dataset_path.parent / dataset_root
            ).resolve()

        def resolve_source(source):

            path = Path(source)

            if not path.is_absolute():

                path = dataset_root / path

            path = path.resolve()

            if not path.exists():

                raise FileNotFoundError(
                    f"Calibration source not found: {path}"
                )

            return str(path)

        train_source = config["train"]

        if isinstance(train_source, list):

            train_source = [
                resolve_source(source)
                for source in train_source
            ]

        else:

            train_source = resolve_source(
                train_source
            )

        # Some exporter versions use the validation split
        # for calibration. Point both entries to training
        # data to preserve independent evaluation splits.
        calibration_config = {
            "path": str(dataset_root),

            "train": train_source,

            "val": train_source,

            "names": config["names"],
        }

        output_path = Path(output_path)

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            yaml.safe_dump(
                calibration_config,
                file,
                sort_keys=False,
            )

        return output_path


    # ========================================================
    # LOCATE QUANTIZED MODEL
    # ========================================================

    @staticmethod
    def find_quantized_model(
        exported_path,
        temporary_directory,
        precision,
    ):
        """Locate the requested quantized TFLite artifact."""

        exported_path = Path(exported_path)

        candidates = sorted(
            Path(temporary_directory).rglob("*.tflite")
        )

        suffix = (
            "_int8.tflite"
            if precision == "int8"
            else "_float16.tflite"
        )

        matching = [
            path
            for path in candidates
            if path.name.endswith(suffix)
        ]

        if len(matching) == 1:

            return matching[0]

        if len(matching) > 1:

            raise RuntimeError(
                "Multiple matching quantized models found."
            )

        if (
            exported_path.is_file()
            and exported_path.name.endswith(suffix)
        ):

            return exported_path

        raise FileNotFoundError(
            f"Requested {precision} model not found. "
            f"Available models: {candidates}"
        )


    # ========================================================
    # MODEL QUANTIZATION
    # ========================================================

    def quantize_model(
        self,
        model_name,
        model_path,
        dataset_path,
        precision="int8",
        overwrite=False,
    ):
        """Perform post-training model quantization."""

        if precision not in ("fp16", "int8"):

            raise ValueError(
                "Supported precisions: fp16 and int8."
            )

        model_path, dataset_path = self.validate_paths(
            model_path,
            dataset_path,
        )

        output_path = (
            OUTPUT_DIR
            / f"{model_name}_{precision}.tflite"
        )

        if output_path.exists() and not overwrite:

            raise FileExistsError(
                f"Model already exists: {output_path}. "
                "Use --overwrite to replace it."
            )

        print("\n" + "=" * 65)

        print(f"QUANTIZING: {model_name.upper()}")

        print("=" * 65)

        print(f"Precision: {precision}")

        print(f"Source model: {model_path}")

        start_time = time.perf_counter()

        with tempfile.TemporaryDirectory(
            dir=OUTPUT_DIR
        ) as temp_dir:

            temp_dir = Path(temp_dir)

            temporary_model = (
                temp_dir / f"{model_name}.pt"
            )

            shutil.copy2(
                model_path,
                temporary_model,
            )

            model = YOLO(str(temporary_model))

            if model.task != "detect":

                raise ValueError(
                    "Expected an object detection model."
                )

            if precision == "int8":

                calibration_yaml = (
                    self.prepare_calibration_dataset(
                        dataset_path=dataset_path,

                        output_path=(
                            temp_dir / "calibration.yaml"
                        ),
                    )
                )

                exported_path = model.export(
                    format="litert",

                    quantize=8,

                    data=str(calibration_yaml),

                    fraction=self.calibration_fraction,

                    imgsz=self.image_size,

                    batch=BATCH_SIZE,

                    device="cpu",
                )

            else:

                # Requires an Ultralytics version supporting
                # the legacy FP16 TFLite exporter.
                exported_path = model.export(
                    format="tflite",

                    half=True,

                    int8=False,

                    imgsz=self.image_size,

                    batch=BATCH_SIZE,

                    nms=False,

                    device="cpu",
                )

            quantized_path = self.find_quantized_model(
                exported_path=exported_path,

                temporary_directory=temp_dir,

                precision=precision,
            )

            interpreter = (
                self.exporter.create_interpreter(
                    quantized_path
                )
            )

            input_tensor = (
                self.exporter.prepare_input(
                    interpreter
                )
            )

            # Check execution before publishing the artifact.
            smoke_test = (
                self.exporter.test_inference(
                    interpreter,
                    input_tensor,
                )
            )

            quantization_info = (
                self.inspect_quantization(
                    interpreter
                )
            )

            del interpreter

            quantized_path.replace(output_path)

        quantization_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        original_size = (
            model_path.stat().st_size / MIB
        )

        quantized_size = (
            output_path.stat().st_size / MIB
        )

        print("\nQuantization completed.")

        print(f"Output: {output_path}")

        return {
            "model_name": model_name,

            "requested_precision": precision,

            "source_model": str(model_path),

            "quantized_model": str(output_path),

            "dataset": str(dataset_path),

            "calibration_fraction": (
                self.calibration_fraction
                if precision == "int8"
                else None
            ),

            "quantization_time_ms": (
                quantization_time_ms
            ),

            "original_size_mib": original_size,

            "quantized_size_mib": quantized_size,

            "size_reduction_percentage": (
                (1 - quantized_size / original_size) * 100
            ),

            "compression_ratio": (
                original_size / quantized_size
            ),

            "smoke_test": smoke_test,

            "tensor_quantization": (
                quantization_info
            ),
        }


    # ========================================================
    # QUANTIZATION INSPECTION
    # ========================================================

    @staticmethod
    def inspect_quantization(interpreter):
        """Inspect tensor types and quantization parameters."""

        tensor_details = (
            interpreter.get_tensor_details()
        )

        dtype_counts = {}

        for detail in tensor_details:

            dtype = np.dtype(
                detail["dtype"]
            ).name

            dtype_counts[dtype] = (
                dtype_counts.get(dtype, 0) + 1
            )

        def serialize(details):

            result = []

            for detail in details:

                parameters = detail.get(
                    "quantization_parameters",
                    {},
                )

                result.append({
                    "name": detail["name"],

                    "shape": (
                        detail["shape"].tolist()
                    ),

                    "dtype": np.dtype(
                        detail["dtype"]
                    ).name,

                    "scales": np.asarray(
                        parameters.get("scales", [])
                    ).tolist(),

                    "zero_points": np.asarray(
                        parameters.get("zero_points", [])
                    ).tolist(),
                })

            return result

        return {
            "tensor_dtype_counts": dtype_counts,

            "input_tensors": serialize(
                interpreter.get_input_details()
            ),

            "output_tensors": serialize(
                interpreter.get_output_details()
            ),

            "contains_int8_tensors": (
                dtype_counts.get("int8", 0) > 0
            ),

            "contains_fp16_tensors": (
                dtype_counts.get("float16", 0) > 0
            ),
        }


    # ========================================================
    # ACCURACY EVALUATION
    # ========================================================

    def evaluate_accuracy(
        self,
        model_path,
        dataset_path,
    ):
        """Evaluate original or quantized model accuracy."""

        model = YOLO(
            str(model_path),
            task="detect",
        )

        metrics = model.val(
            data=str(dataset_path),

            split="val",

            imgsz=self.image_size,

            batch=1,

            device="cpu",

            conf=0.001,

            iou=0.7,

            plots=False,

            verbose=False,

            project=str(REPORT_DIR),

            name="accuracy_validation",

            exist_ok=False,
        )

        if len(metrics.box.ap_class_index) == 0:

            raise RuntimeError(
                "No evaluated classes found."
            )

        precision = float(metrics.box.mp)

        recall = float(metrics.box.mr)

        mean_f1 = float(
            np.mean(metrics.box.f1)
        )

        class_metrics = {}

        for index, class_id in enumerate(
            metrics.box.ap_class_index
        ):

            class_id = int(class_id)

            p, r, ap50, ap = map(
                float,
                metrics.box.class_result(index),
            )

            class_metrics[str(class_id)] = {
                "class_name": model.names[class_id],

                "precision": p,

                "recall": r,

                "AP50": ap50,

                "AP50_95": ap,
            }

        return {
            "precision": precision,

            "recall": recall,

            "mean_class_f1": mean_f1,

            "mAP50": float(metrics.box.map50),

            "mAP50_95": float(metrics.box.map),

            "class_metrics": class_metrics,
        }


    # ========================================================
    # ACCURACY DEGRADATION ANALYSIS
    # ========================================================

    def compare_accuracy(
        self,
        baseline,
        quantized,
    ):
        """Calculate performance changes after quantization."""

        map50_drop = (
            baseline["mAP50"]
            - quantized["mAP50"]
        )

        map_drop = (
            baseline["mAP50_95"]
            - quantized["mAP50_95"]
        )

        recall_drop = (
            baseline["recall"]
            - quantized["recall"]
        )

        precision_drop = (
            baseline["precision"]
            - quantized["precision"]
        )

        per_class_comparison = {}

        same_classes = (
            baseline["class_metrics"].keys()
            == quantized["class_metrics"].keys()
        )

        for class_id, baseline_class in (
            baseline["class_metrics"].items()
        ):

            if class_id not in quantized["class_metrics"]:

                continue

            quantized_class = (
                quantized["class_metrics"][class_id]
            )

            if (
                baseline_class["class_name"]
                != quantized_class["class_name"]
            ):

                raise ValueError(
                    "Class mappings differ between models."
                )

            per_class_comparison[class_id] = {
                "class_name": (
                    baseline_class["class_name"]
                ),

                "AP50_drop": (
                    baseline_class["AP50"]
                    - quantized_class["AP50"]
                ),

                "AP50_95_drop": (
                    baseline_class["AP50_95"]
                    - quantized_class["AP50_95"]
                ),

                "recall_drop": (
                    baseline_class["recall"]
                    - quantized_class["recall"]
                ),
            }

        return {
            "mAP50_drop": map50_drop,

            "mAP50_95_drop": map_drop,

            "precision_drop": precision_drop,

            "recall_drop": recall_drop,

            "mAP50_95_drop_percentage_points": (
                map_drop * 100
            ),

            "maximum_allowed_map_drop": (
                self.max_map_drop
            ),

            "evaluated_classes_match": same_classes,

            "meets_accuracy_target": (
                same_classes
                and map_drop <= self.max_map_drop
            ),

            "per_class_comparison": (
                per_class_comparison
            ),
        }


    # ========================================================
    # MODEL BENCHMARK
    # ========================================================

    def benchmark_model(
        self,
        model_path,
        image_path=None,
        iterations=BENCHMARK_ITERATIONS,
        warmup=WARMUP_ITERATIONS,
    ):
        """Benchmark a quantized TFLite model."""

        start_time = time.perf_counter()

        interpreter = (
            self.exporter.create_interpreter(
                model_path
            )
        )

        initialization_ms = (
            time.perf_counter() - start_time
        ) * 1000

        input_tensor = (
            self.exporter.prepare_input(
                interpreter,
                image_path=image_path,
            )
        )

        results = self.exporter.benchmark(
            interpreter=interpreter,

            input_tensor=input_tensor,

            iterations=iterations,

            warmup=warmup,
        )

        results["initialization_ms"] = (
            initialization_ms
        )

        del interpreter

        return results


    # ========================================================
    # FP32 BASELINE COMPARISON
    # ========================================================

    def compare_fp32(
        self,
        model_name,
        quantized_size,
        quantized_benchmark,
        image_path=None,
        iterations=BENCHMARK_ITERATIONS,
        warmup=WARMUP_ITERATIONS,
    ):
        """Compare a quantized model against an FP32 export."""

        baseline_path = (
            OUTPUT_DIR / f"{model_name}_fp32.tflite"
        )

        if not baseline_path.is_file():

            print(
                "\nFP32 export unavailable. "
                "Skipping runtime comparison."
            )

            return None

        baseline_size = (
            baseline_path.stat().st_size / MIB
        )

        baseline_benchmark = self.benchmark_model(
            model_path=baseline_path,

            image_path=image_path,

            iterations=iterations,

            warmup=warmup,
        )

        baseline_latency = (
            baseline_benchmark["mean_latency_ms"]
        )

        quantized_latency = (
            quantized_benchmark["mean_latency_ms"]
        )

        return {
            "baseline_model": str(baseline_path),

            "baseline_size_mib": baseline_size,

            "quantized_size_mib": quantized_size,

            "size_reduction_percentage": (
                (1 - quantized_size / baseline_size) * 100
            ),

            "baseline_latency_ms": baseline_latency,

            "quantized_latency_ms": quantized_latency,

            "speedup_ratio": (
                baseline_latency / quantized_latency
            ),

            "latency_reduction_percentage": (
                (1 - quantized_latency / baseline_latency)
                * 100
            ),

            "baseline_benchmark": baseline_benchmark,
        }


    # ========================================================
    # COMPLETE QUANTIZATION PIPELINE
    # ========================================================

    def run(
        self,
        model_name,
        model_path,
        dataset_path,
        precision="int8",
        image_path=None,
        iterations=BENCHMARK_ITERATIONS,
        warmup=WARMUP_ITERATIONS,
        validate_accuracy=True,
        overwrite=False,
    ):
        """Execute quantization, benchmarking and validation."""

        quantization = self.quantize_model(
            model_name=model_name,

            model_path=model_path,

            dataset_path=dataset_path,

            precision=precision,

            overwrite=overwrite,
        )

        quantized_path = Path(
            quantization["quantized_model"]
        )

        benchmark = self.benchmark_model(
            model_path=quantized_path,

            image_path=image_path,

            iterations=iterations,

            warmup=warmup,
        )

        fp32_comparison = self.compare_fp32(
            model_name=model_name,

            quantized_size=(
                quantization["quantized_size_mib"]
            ),

            quantized_benchmark=benchmark,

            image_path=image_path,

            iterations=iterations,

            warmup=warmup,
        )

        baseline_accuracy = None

        quantized_accuracy = None

        accuracy_comparison = None

        if validate_accuracy:

            print("\nEvaluating original PyTorch model...")

            baseline_accuracy = self.evaluate_accuracy(
                model_path,

                dataset_path,
            )

            print("\nEvaluating quantized model...")

            quantized_accuracy = self.evaluate_accuracy(
                quantized_path,

                dataset_path,
            )

            accuracy_comparison = self.compare_accuracy(
                baseline_accuracy,

                quantized_accuracy,
            )

        report = {
            "timestamp": (
                datetime.now().astimezone().isoformat()
            ),

            "model_name": model_name,

            "precision": precision,

            "quantization": quantization,

            "benchmark": benchmark,

            "fp32_comparison": fp32_comparison,

            "baseline_accuracy": baseline_accuracy,

            "quantized_accuracy": quantized_accuracy,

            "accuracy_comparison": accuracy_comparison,

            "dependencies": {
                "torch": str(torch.__version__),

                "ultralytics": ultralytics.__version__,

                "numpy": np.__version__,
            },

            "validation_status": (
                "NOT_EVALUATED"
                if accuracy_comparison is None
                else (
                    "PASSED"
                    if accuracy_comparison[
                        "meets_accuracy_target"
                    ]
                    else "FAILED"
                )
            ),
        }

        self.save_report(report)

        self.display_results(report)

        return report


    # ========================================================
    # REPORT GENERATION
    # ========================================================

    @staticmethod
    def save_report(report):
        """Save a complete quantization report."""

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        report_path = (
            REPORT_DIR
            / (
                f"{report['model_name']}_"
                f"{report['precision']}_"
                f"{timestamp}.json"
            )
        )

        with report_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                allow_nan=False,
            )

        print(f"\nReport saved: {report_path}")

        return report_path


    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    @staticmethod
    def display_results(report):
        """Display quantization and performance results."""

        quantization = report["quantization"]

        benchmark = report["benchmark"]

        comparison = report["accuracy_comparison"]

        print("\n" + "=" * 65)

        print("CANALGUARD AI - QUANTIZATION SUMMARY")

        print("=" * 65)

        print(f"Model: {report['model_name']}")

        print(f"Precision: {report['precision'].upper()}")

        print(
            f"Original size: "
            f"{quantization['original_size_mib']:.2f} MiB"
        )

        print(
            f"Quantized size: "
            f"{quantization['quantized_size_mib']:.2f} MiB"
        )

        print(
            f"Size reduction: "
            f"{quantization['size_reduction_percentage']:.2f}%"
        )

        print(
            f"Compression ratio: "
            f"{quantization['compression_ratio']:.2f}x"
        )

        print("\nPERFORMANCE")

        print(
            f"Mean latency: "
            f"{benchmark['mean_latency_ms']:.2f} ms"
        )

        print(
            f"P95 latency: "
            f"{benchmark['p95_latency_ms']:.2f} ms"
        )

        print(
            f"Estimated FPS: "
            f"{benchmark['estimated_fps']:.2f}"
        )

        print(f"Target FPS: {TARGET_FPS}")

        print(
            "FPS target: "
            f"{'PASSED' if benchmark['meets_fps_target'] else 'FAILED'}"
        )

        print(
            "P95 target: "
            f"{'PASSED' if benchmark['meets_p95_latency_target'] else 'FAILED'}"
        )

        if comparison is not None:

            baseline = report["baseline_accuracy"]

            quantized = report["quantized_accuracy"]

            print("\nACCURACY COMPARISON")

            print(
                f"Original mAP50-95: "
                f"{baseline['mAP50_95']:.4f}"
            )

            print(
                f"Quantized mAP50-95: "
                f"{quantized['mAP50_95']:.4f}"
            )

            print(
                f"mAP drop: "
                f"{comparison['mAP50_95_drop_percentage_points']:.2f} "
                "percentage points"
            )

            print(
                f"Recall drop: "
                f"{comparison['recall_drop'] * 100:.2f} "
                "percentage points"
            )

        print(
            f"Accuracy validation: "
            f"{report['validation_status']}"
        )

        print("=" * 65)


# ============================================================
# COMPARISON REPORT
# ============================================================

def generate_comparison_report(reports):
    """Generate summary CSV and comparison charts."""

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        REPORT_DIR / f"comparison_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    records = []

    for report in reports:

        quantization = report["quantization"]

        benchmark = report["benchmark"]

        accuracy = report["quantized_accuracy"]

        records.append({
            "model": report["model_name"],

            "precision": report["precision"],

            "size_mib": (
                quantization["quantized_size_mib"]
            ),

            "size_reduction_percentage": (
                quantization["size_reduction_percentage"]
            ),

            "mean_latency_ms": (
                benchmark["mean_latency_ms"]
            ),

            "p95_latency_ms": (
                benchmark["p95_latency_ms"]
            ),

            "estimated_fps": (
                benchmark["estimated_fps"]
            ),

            "meets_fps_target": (
                benchmark["meets_fps_target"]
            ),

            "mAP50": (
                accuracy["mAP50"]
                if accuracy is not None
                else None
            ),

            "mAP50_95": (
                accuracy["mAP50_95"]
                if accuracy is not None
                else None
            ),

            "recall": (
                accuracy["recall"]
                if accuracy is not None
                else None
            ),

            "accuracy_validation": (
                report["validation_status"]
            ),
        })

    dataframe = pd.DataFrame(records)

    dataframe.to_csv(
        output_dir / "quantization_summary.csv",
        index=False,
    )

    labels = [
        f"{record['model']}_{record['precision']}"
        for record in records
    ]

    # ========================================================
    # MODEL SIZE COMPARISON
    # ========================================================

    plt.figure(figsize=(9, 5))

    plt.bar(
        labels,

        [
            record["size_mib"]
            for record in records
        ],
    )

    plt.title("Quantized Model Size")

    plt.ylabel("Model Size (MiB)")

    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        output_dir / "model_size_comparison.png",
        dpi=150,
    )

    plt.close()

    # ========================================================
    # FPS COMPARISON
    # ========================================================

    plt.figure(figsize=(9, 5))

    plt.bar(
        labels,

        [
            record["estimated_fps"]
            for record in records
        ],
    )

    plt.axhline(
        y=TARGET_FPS,

        color="red",

        linestyle="--",

        label=f"Target: {TARGET_FPS} FPS",
    )

    plt.title("Quantized Model Inference FPS")

    plt.ylabel("Estimated FPS")

    plt.legend()

    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        output_dir / "fps_comparison.png",
        dpi=150,
    )

    plt.close()

    # ========================================================
    # LATENCY COMPARISON
    # ========================================================

    plt.figure(figsize=(9, 5))

    plt.bar(
        labels,

        [
            record["mean_latency_ms"]
            for record in records
        ],
    )

    plt.axhline(
        y=TARGET_LATENCY_MS,

        color="red",

        linestyle="--",

        label=f"Target: {TARGET_LATENCY_MS:.2f} ms",
    )

    plt.title("Quantized Model Latency")

    plt.ylabel("Latency (ms)")

    plt.legend()

    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        output_dir / "latency_comparison.png",
        dpi=150,
    )

    plt.close()

    # ========================================================
    # ACCURACY COMPARISON
    # ========================================================

    evaluated = [
        report
        for report in reports
        if report["accuracy_comparison"] is not None
    ]

    if evaluated:

        accuracy_labels = [
            f"{report['model_name']}_{report['precision']}"
            for report in evaluated
        ]

        positions = np.arange(
            len(evaluated)
        )

        width = 0.35

        plt.figure(figsize=(10, 6))

        plt.bar(
            positions - width / 2,

            [
                report["baseline_accuracy"]["mAP50_95"]
                for report in evaluated
            ],

            width,

            label="Original PyTorch",
        )

        plt.bar(
            positions + width / 2,

            [
                report["quantized_accuracy"]["mAP50_95"]
                for report in evaluated
            ],

            width,

            label="Quantized TFLite",
        )

        plt.title("Accuracy Before and After Quantization")

        plt.ylabel("mAP50-95")

        plt.xticks(
            positions,
            accuracy_labels,
            rotation=15,
        )

        plt.ylim(0, 1)

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            output_dir / "accuracy_comparison.png",
            dpi=150,
        )

        plt.close()

    print("\nQUANTIZATION COMPARISON")

    print(
        dataframe.round(4).to_string(
            index=False
        )
    )

    print(f"\nComparison reports: {output_dir}")


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Quantize CanalGuard AI models"
    )

    parser.add_argument(
        "--model",

        choices=["damage", "waste", "all"],

        default="all",
    )

    parser.add_argument(
        "--precision",

        choices=["fp16", "int8", "all"],

        default="int8",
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
        "--damage-data",

        type=Path,

        default=DAMAGE_DATASET,
    )

    parser.add_argument(
        "--waste-data",

        type=Path,

        default=WASTE_DATASET,
    )

    parser.add_argument(
        "--imgsz",

        type=int,

        default=IMAGE_SIZE,
    )

    parser.add_argument(
        "--fraction",

        type=float,

        default=CALIBRATION_FRACTION,
    )

    parser.add_argument(
        "--threads",

        type=int,

        default=NUM_THREADS,
    )

    parser.add_argument(
        "--iterations",

        type=int,

        default=BENCHMARK_ITERATIONS,
    )

    parser.add_argument(
        "--warmup",

        type=int,

        default=WARMUP_ITERATIONS,
    )

    parser.add_argument(
        "--max-map-drop",

        type=float,

        default=MAX_MAP_DROP,
    )

    parser.add_argument(
        "--source",

        type=Path,

        default=None,
    )

    parser.add_argument(
        "--skip-accuracy",

        action="store_true",
    )

    parser.add_argument(
        "--overwrite",

        action="store_true",
    )

    args = parser.parse_args()

    if args.iterations < 1:

        parser.error(
            "--iterations must be positive."
        )

    if args.warmup < 0:

        parser.error(
            "--warmup cannot be negative."
        )

    quantizer = ModelQuantizer(
        image_size=args.imgsz,

        calibration_fraction=args.fraction,

        num_threads=args.threads,

        max_map_drop=args.max_map_drop,
    )

    models = {}

    if args.model in ("damage", "all"):

        models["damage"] = {
            "model_path": args.damage_model,

            "dataset_path": args.damage_data,
        }

    if args.model in ("waste", "all"):

        models["waste"] = {
            "model_path": args.waste_model,

            "dataset_path": args.waste_data,
        }

    precisions = (
        ["int8", "fp16"]
        if args.precision == "all"
        else [args.precision]
    )

    reports = []

    for model_name, config in models.items():

        for precision in precisions:

            report = quantizer.run(
                model_name=model_name,

                model_path=config["model_path"],

                dataset_path=config["dataset_path"],

                precision=precision,

                image_path=args.source,

                iterations=args.iterations,

                warmup=args.warmup,

                validate_accuracy=(
                    not args.skip_accuracy
                ),

                overwrite=args.overwrite,
            )

            reports.append(report)

    generate_comparison_report(reports)

    failed = any(
        report["validation_status"] == "FAILED"
        for report in reports
    )

    if failed:

        print(
            "\nWARNING: One or more models exceeded "
            "the allowed accuracy degradation."
        )

        raise SystemExit(1)

    print("\nRequested quantization experiments completed.")


if __name__ == "__main__":
    main()
