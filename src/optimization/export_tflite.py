
"""Export CanalGuard AI's trained YOLO models to TFLite."""

import argparse
import json
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

try:
    from ai_edge_litert.interpreter import Interpreter

except ImportError:
    from tensorflow.lite import Interpreter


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

OUTPUT_DIR = (
    ROOT_DIR / "models/exported/tflite"
)

REPORT_DIR = (
    ROOT_DIR / "reports/tflite_export"
)

IMAGE_SIZE = 640

BATCH_SIZE = 1

TARGET_FPS = 30

TARGET_LATENCY_MS = 1000 / TARGET_FPS

WARMUP_ITERATIONS = 10

BENCHMARK_ITERATIONS = 100

NUM_THREADS = 4

MIB = 1024 ** 2


# ============================================================
# TFLITE EXPORTER CLASS
# ============================================================

class TFLiteExporter:
    """Export and validate CanalGuard AI mobile models."""

    def __init__(
        self,
        image_size=IMAGE_SIZE,
        precision="fp32",
        backend="litert",
        num_threads=NUM_THREADS,
    ):

        if image_size < 32 or image_size % 32 != 0:
            raise ValueError(
                "Image size must be a positive multiple of 32."
            )

        if precision not in ("fp32", "fp16"):
            raise ValueError(
                "Supported precisions are fp32 and fp16."
            )

        if backend not in ("litert", "tflite"):
            raise ValueError(
                "Unsupported export backend."
            )

        if backend == "litert" and precision == "fp16":
            raise ValueError(
                "The newer LiteRT exporter does not support "
                "explicit FP16 export. Use the legacy backend "
                "if supported by your Ultralytics version."
            )

        if num_threads < 1:
            raise ValueError(
                "Number of threads must be positive."
            )

        self.image_size = image_size
        self.precision = precision
        self.backend = backend
        self.num_threads = num_threads

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )


    # ========================================================
    # MODEL PATH VALIDATION
    # ========================================================

    @staticmethod
    def validate_model_path(model_path):
        """Verify the original PyTorch checkpoint."""

        model_path = Path(model_path).resolve()

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        if model_path.suffix.lower() != ".pt":
            raise ValueError(
                "Expected a PyTorch .pt checkpoint."
            )

        return model_path


    # ========================================================
    # LOCATE EXPORTED MODEL
    # ========================================================

    def find_exported_model(
        self,
        exported_path,
        temporary_directory,
    ):
        """Locate the correct TFLite export."""

        exported_path = Path(exported_path)

        expected_suffix = (
            "_float16.tflite"
            if self.precision == "fp16"
            else "_float32.tflite"
        )

        candidates = sorted(
            Path(temporary_directory).rglob("*.tflite")
        )

        matching_models = [
            path
            for path in candidates
            if path.name.endswith(expected_suffix)
        ]

        if len(matching_models) == 1:
            return matching_models[0]

        if len(matching_models) > 1:
            raise RuntimeError(
                "Multiple matching TFLite exports found."
            )

        if (
            exported_path.is_file()
            and exported_path.suffix == ".tflite"
        ):

            # Newer FP32 LiteRT exports may not include
            # a precision suffix in their filenames.
            if self.precision == "fp32":
                return exported_path

            if "float16" in exported_path.name.lower():
                return exported_path

        raise FileNotFoundError(
            f"Unable to locate the requested "
            f"{self.precision} TFLite export. "
            f"Available files: {candidates}"
        )


    # ========================================================
    # MODEL EXPORT
    # ========================================================

    def export_model(
        self,
        model_name,
        model_path,
        overwrite=False,
    ):
        """Convert a trained YOLO model to TFLite."""

        model_path = self.validate_model_path(model_path)

        output_path = (
            OUTPUT_DIR
            / f"{model_name}_{self.precision}.tflite"
        )

        if output_path.exists() and not overwrite:
            raise FileExistsError(
                f"Export already exists: {output_path}. "
                "Use --overwrite to replace it."
            )

        print("\n" + "=" * 65)
        print(f"EXPORTING: {model_name.upper()}")
        print("=" * 65)

        print(f"Source model: {model_path}")
        print(f"Precision: {self.precision}")
        print(f"Backend: {self.backend}")
        print(f"Image size: {self.image_size}")

        start_time = time.perf_counter()

        # Preserve the original training checkpoint.
        with tempfile.TemporaryDirectory(
            dir=OUTPUT_DIR
        ) as temp_dir:

            temporary_model = (
                Path(temp_dir) / f"{model_name}.pt"
            )

            shutil.copy2(
                model_path,
                temporary_model,
            )

            model = YOLO(
                str(temporary_model)
            )

            if model.task != "detect":
                raise ValueError(
                    "Expected an object detection model."
                )

            class_names = {
                int(key): str(value)
                for key, value in model.names.items()
            }

            export_arguments = {
                "format": self.backend,
                "imgsz": self.image_size,
                "batch": BATCH_SIZE,
                "device": "cpu",
            }

            if self.backend == "litert":

                export_arguments.update({
                    "quantize": 32,
                })

            else:

                export_arguments.update({
                    "half": self.precision == "fp16",
                    "int8": False,
                    "nms": False,
                })

            exported_path = model.export(
                **export_arguments
            )

            tflite_path = self.find_exported_model(
                exported_path,
                temp_dir,
            )

            # Validate the temporary model before
            # replacing any existing exported model.
            interpreter = self.create_interpreter(
                tflite_path
            )

            input_tensor = self.prepare_input(
                interpreter
            )

            self.test_inference(
                interpreter,
                input_tensor,
            )

            del interpreter

            tflite_path.replace(output_path)

        export_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        original_size = (
            model_path.stat().st_size / MIB
        )

        exported_size = (
            output_path.stat().st_size / MIB
        )

        size_reduction = (
            (1 - exported_size / original_size) * 100
        )

        print("\nTFLite export completed.")
        print(f"Output: {output_path}")

        return {
            "model_name": model_name,

            "source_model": str(model_path),

            "exported_model": str(output_path),

            "classes": class_names,

            "requested_precision": self.precision,

            "export_backend": self.backend,

            "image_size": self.image_size,

            "batch_size": BATCH_SIZE,

            "export_time_ms": export_time_ms,

            "original_size_mib": original_size,

            "tflite_size_mib": exported_size,

            "size_reduction_percentage": size_reduction,
        }


    # ========================================================
    # TFLITE INTERPRETER
    # ========================================================

    def create_interpreter(self, model_path):
        """Load a TFLite model and allocate its tensors."""

        print("\nInitializing TFLite interpreter...")

        interpreter = Interpreter(
            model_path=str(model_path),

            num_threads=self.num_threads,
        )

        interpreter.allocate_tensors()

        print("TFLite tensors allocated successfully.")

        return interpreter


    # ========================================================
    # TENSOR INFORMATION
    # ========================================================

    @staticmethod
    def serialize_tensor_details(details):
        """Convert tensor metadata into JSON-compatible data."""

        quantization = details.get(
            "quantization_parameters", {}
        )

        return {
            "name": details["name"],

            "index": int(details["index"]),

            "shape": [
                int(value)
                for value in details["shape"]
            ],

            "shape_signature": [
                int(value)
                for value in details.get(
                    "shape_signature",
                    details["shape"],
                )
            ],

            "dtype": np.dtype(
                details["dtype"]
            ).name,

            "quantization": {
                "scales": np.asarray(
                    quantization.get("scales", [])
                ).tolist(),

                "zero_points": np.asarray(
                    quantization.get("zero_points", [])
                ).tolist(),

                "quantized_dimension": int(
                    quantization.get(
                        "quantized_dimension", 0
                    )
                ),
            },
        }


    def inspect_model(self, interpreter):
        """Inspect model input and output tensor information."""

        input_details = (
            interpreter.get_input_details()
        )

        output_details = (
            interpreter.get_output_details()
        )

        inputs = [
            self.serialize_tensor_details(detail)
            for detail in input_details
        ]

        outputs = [
            self.serialize_tensor_details(detail)
            for detail in output_details
        ]

        print("\nINPUT TENSORS")

        for tensor in inputs:

            print(
                f"{tensor['name']} | "
                f"{tensor['shape']} | "
                f"{tensor['dtype']}"
            )

        print("\nOUTPUT TENSORS")

        for tensor in outputs:

            print(
                f"{tensor['name']} | "
                f"{tensor['shape']} | "
                f"{tensor['dtype']}"
            )

        return {
            "inputs": inputs,
            "outputs": outputs,
        }


    # ========================================================
    # IMAGE PREPROCESSING
    # ========================================================

    @staticmethod
    def letterbox_image(
        image,
        target_width,
        target_height,
    ):
        """Resize an image while preserving its aspect ratio."""

        height, width = image.shape[:2]

        scale = min(
            target_width / width,
            target_height / height,
        )

        resized_width = max(
            1, round(width * scale)
        )

        resized_height = max(
            1, round(height * scale)
        )

        image = cv2.resize(
            image,

            (
                resized_width,
                resized_height,
            ),

            interpolation=cv2.INTER_LINEAR,
        )

        horizontal_padding = (
            target_width - resized_width
        )

        vertical_padding = (
            target_height - resized_height
        )

        left = horizontal_padding // 2

        right = horizontal_padding - left

        top = vertical_padding // 2

        bottom = vertical_padding - top

        return cv2.copyMakeBorder(
            image,

            top,
            bottom,
            left,
            right,

            cv2.BORDER_CONSTANT,

            value=(114, 114, 114),
        )


    # ========================================================
    # INPUT TENSOR PREPARATION
    # ========================================================

    def prepare_input(
        self,
        interpreter,
        image_path=None,
    ):
        """Prepare an input tensor matching the exported model."""

        input_details = (
            interpreter.get_input_details()
        )

        if len(input_details) != 1:
            raise ValueError(
                "Expected a single-input detection model."
            )

        details = input_details[0]

        shape = [
            int(value)
            for value in details["shape"]
        ]

        dtype = details["dtype"]

        if len(shape) != 4 or shape[0] != 1:
            raise ValueError(
                f"Unsupported input shape: {shape}"
            )

        # Determine whether the model uses NHWC or NCHW.
        if shape[-1] == 3:

            layout = "NHWC"

            height = shape[1]

            width = shape[2]

        elif shape[1] == 3:

            layout = "NCHW"

            height = shape[2]

            width = shape[3]

        else:

            raise ValueError(
                f"Unsupported input layout: {shape}"
            )

        if height <= 0 or width <= 0:
            raise ValueError(
                "Expected positive fixed input dimensions."
            )

        if image_path is None:

            rng = np.random.default_rng(42)

            image = rng.integers(
                0,
                256,
                size=(height, width, 3),
                dtype=np.uint8,
            )

        else:

            image_path = Path(image_path)

            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image not found: {image_path}"
                )

            image = cv2.imread(
                str(image_path)
            )

            if image is None:
                raise ValueError(
                    f"Unable to read image: {image_path}"
                )

            image = self.letterbox_image(
                image,
                target_width=width,
                target_height=height,
            )

        # Convert OpenCV BGR into RGB.
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

        # Normalize pixel values to [0, 1].
        image = (
            image.astype(np.float32) / 255.0
        )

        if layout == "NCHW":

            image = image.transpose(2, 0, 1)

        # Add batch dimension.
        tensor = np.expand_dims(
            image,
            axis=0,
        )

        if np.issubdtype(dtype, np.floating):

            tensor = tensor.astype(dtype)

        elif np.issubdtype(dtype, np.integer):

            # Support per-tensor quantized inputs.
            scale, zero_point = details["quantization"]

            if scale <= 0:
                raise ValueError(
                    "Invalid input quantization scale."
                )

            tensor = np.round(
                tensor / scale + zero_point
            )

            limits = np.iinfo(dtype)

            tensor = np.clip(
                tensor,
                limits.min,
                limits.max,
            ).astype(dtype)

        else:

            raise TypeError(
                f"Unsupported tensor dtype: {dtype}"
            )

        tensor = np.ascontiguousarray(tensor)

        if list(tensor.shape) != shape:
            raise ValueError(
                "Prepared input tensor shape does not "
                "match model input shape."
            )

        print(f"\nInput layout: {layout}")
        print(f"Input tensor shape: {tensor.shape}")
        print(f"Input tensor dtype: {tensor.dtype}")

        return tensor


    # ========================================================
    # OUTPUT DEQUANTIZATION
    # ========================================================

    @staticmethod
    def dequantize_output(
        output,
        details,
    ):
        """Convert quantized output into floating-point values."""

        if not np.issubdtype(
            output.dtype,
            np.integer,
        ):

            return output.astype(np.float32)

        parameters = details.get(
            "quantization_parameters", {}
        )

        scales = np.asarray(
            parameters.get("scales", []),
            dtype=np.float32,
        )

        zero_points = np.asarray(
            parameters.get("zero_points", []),
            dtype=np.float32,
        )

        if scales.size != 1 or zero_points.size != 1:

            raise ValueError(
                "Expected per-tensor output quantization."
            )

        if scales[0] <= 0:
            raise ValueError(
                "Invalid output quantization scale."
            )

        return (
            output.astype(np.float32)
            - zero_points[0]
        ) * scales[0]


    # ========================================================
    # INFERENCE SMOKE TEST
    # ========================================================

    def test_inference(
        self,
        interpreter,
        input_tensor,
    ):
        """Verify that the exported model executes correctly."""

        input_details = (
            interpreter.get_input_details()
        )

        output_details = (
            interpreter.get_output_details()
        )

        interpreter.set_tensor(
            input_details[0]["index"],
            input_tensor,
        )

        interpreter.invoke()

        if not output_details:
            raise RuntimeError(
                "Model returned no output tensors."
            )

        outputs = []

        for details in output_details:

            output = interpreter.get_tensor(
                details["index"]
            )

            if output.size == 0:
                raise RuntimeError(
                    "Model produced an empty output tensor."
                )

            values = self.dequantize_output(
                output,
                details,
            )

            if not np.all(np.isfinite(values)):
                raise RuntimeError(
                    "Model produced invalid numerical values."
                )

            outputs.append({
                "name": details["name"],

                "shape": list(output.shape),

                "dtype": str(output.dtype),

                "minimum": float(np.min(values)),

                "maximum": float(np.max(values)),

                "mean": float(np.mean(values)),
            })

        print("TFLite inference smoke test passed.")

        return {
            "passed": True,
            "outputs": outputs,
        }


    # ========================================================
    # PERFORMANCE BENCHMARK
    # ========================================================

    def benchmark(
        self,
        interpreter,
        input_tensor,
        iterations=BENCHMARK_ITERATIONS,
        warmup=WARMUP_ITERATIONS,
    ):
        """Benchmark TFLite interpreter execution."""

        if iterations < 1:
            raise ValueError(
                "Benchmark iterations must be positive."
            )

        if warmup < 0:
            raise ValueError(
                "Warm-up iterations cannot be negative."
            )

        input_index = (
            interpreter.get_input_details()[0]["index"]
        )

        output_details = (
            interpreter.get_output_details()
        )

        print(f"\nRunning {warmup} warm-up iterations...")

        for _ in range(warmup):

            interpreter.set_tensor(
                input_index,
                input_tensor,
            )

            interpreter.invoke()

        latencies = []

        print(
            f"Running {iterations} benchmark iterations..."
        )

        for index in range(iterations):

            start_time = time.perf_counter()

            interpreter.set_tensor(
                input_index,
                input_tensor,
            )

            interpreter.invoke()

            for details in output_details:

                interpreter.get_tensor(
                    details["index"]
                )

            latency_ms = (
                time.perf_counter() - start_time
            ) * 1000

            latencies.append(latency_ms)

            if (index + 1) % 20 == 0:

                print(
                    f"Completed {index + 1}/{iterations}"
                )

        latencies = np.asarray(
            latencies,
            dtype=np.float64,
        )

        mean_latency = float(
            np.mean(latencies)
        )

        p95_latency = float(
            np.percentile(latencies, 95)
        )

        estimated_fps = (
            1000 / mean_latency
            if mean_latency > 0
            else 0.0
        )

        return {
            "runtime": "TFLite / LiteRT interpreter",

            "num_threads": self.num_threads,

            "iterations": iterations,

            "warmup_iterations": warmup,

            "mean_latency_ms": mean_latency,

            "median_latency_ms": float(
                np.median(latencies)
            ),

            "min_latency_ms": float(
                np.min(latencies)
            ),

            "max_latency_ms": float(
                np.max(latencies)
            ),

            "p95_latency_ms": p95_latency,

            "p99_latency_ms": float(
                np.percentile(latencies, 99)
            ),

            "std_latency_ms": float(
                np.std(latencies)
            ),

            "estimated_fps": estimated_fps,

            "target_fps": TARGET_FPS,

            "target_latency_ms": TARGET_LATENCY_MS,

            "meets_fps_target": (
                estimated_fps >= TARGET_FPS
            ),

            "meets_p95_latency_target": (
                p95_latency <= TARGET_LATENCY_MS
            ),

            "latency_scope": (
                "Input tensor copy, interpreter invocation "
                "and output tensor retrieval"
            ),
        }


    # ========================================================
    # DATASET ACCURACY VALIDATION
    # ========================================================

    def validate_accuracy(
        self,
        model_path,
        dataset_path,
        split="val",
    ):
        """Evaluate an exported TFLite model on labeled data."""

        dataset_path = Path(dataset_path).resolve()

        if not dataset_path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {dataset_path}"
            )

        print("\nEvaluating exported model accuracy...")

        model = YOLO(
            str(model_path),
            task="detect",
        )

        metrics = model.val(
            data=str(dataset_path),

            split=split,

            imgsz=self.image_size,

            batch=1,

            device="cpu",

            conf=0.001,

            iou=0.7,

            plots=False,

            project=str(REPORT_DIR),

            name="accuracy_validation",

            exist_ok=False,
        )

        evaluated_classes = (
            metrics.box.ap_class_index
        )

        if len(evaluated_classes) == 0:

            raise RuntimeError(
                "No evaluated classes found."
            )

        precision = float(metrics.box.mp)

        recall = float(metrics.box.mr)

        f1_score = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        return {
            "dataset": str(dataset_path),

            "split": split,

            "precision": precision,

            "recall": recall,

            "f1_from_mean_precision_recall": f1_score,

            "mean_class_f1": float(
                np.mean(metrics.box.f1)
            ),

            "mAP50": float(metrics.box.map50),

            "mAP50_95": float(metrics.box.map),

            "evaluated_class_ids": [
                int(value)
                for value in evaluated_classes
            ],
        }


    # ========================================================
    # COMPLETE EXPORT PIPELINE
    # ========================================================

    def run(
        self,
        model_name,
        model_path,
        image_path=None,
        dataset_path=None,
        validate_accuracy=False,
        iterations=BENCHMARK_ITERATIONS,
        warmup=WARMUP_ITERATIONS,
        overwrite=False,
    ):
        """Execute export, validation and benchmarking."""

        export_results = self.export_model(
            model_name=model_name,

            model_path=model_path,

            overwrite=overwrite,
        )

        tflite_path = Path(
            export_results["exported_model"]
        )

        start_time = time.perf_counter()

        interpreter = self.create_interpreter(
            tflite_path
        )

        initialization_ms = (
            time.perf_counter() - start_time
        ) * 1000

        tensor_information = self.inspect_model(
            interpreter
        )

        input_tensor = self.prepare_input(
            interpreter,

            image_path=image_path,
        )

        smoke_test = self.test_inference(
            interpreter,

            input_tensor,
        )

        benchmark_results = self.benchmark(
            interpreter=interpreter,

            input_tensor=input_tensor,

            iterations=iterations,

            warmup=warmup,
        )

        del interpreter

        accuracy_results = None

        if validate_accuracy:

            if dataset_path is None:
                raise ValueError(
                    "Dataset path is required "
                    "for accuracy validation."
                )

            accuracy_results = self.validate_accuracy(
                model_path=tflite_path,

                dataset_path=dataset_path,
            )

        report = {
            "timestamp": (
                datetime.now().astimezone().isoformat()
            ),

            "model_name": model_name,

            "test_input": (
                str(image_path)
                if image_path is not None
                else "Seeded synthetic input"
            ),

            "export": export_results,

            "interpreter_initialization_ms": (
                initialization_ms
            ),

            "tensor_information": tensor_information,

            "smoke_test": smoke_test,

            "benchmark": benchmark_results,

            "accuracy_validation": accuracy_results,

            "dependencies": {
                "torch": str(torch.__version__),

                "ultralytics": ultralytics.__version__,

                "numpy": np.__version__,

                "interpreter": Interpreter.__module__,
            },
        }

        self.save_report(
            model_name,
            report,
        )

        self.display_results(report)

        return report


    # ========================================================
    # SAVE EXPORT REPORT
    # ========================================================

    def save_report(
        self,
        model_name,
        report,
    ):
        """Save conversion and benchmark results."""

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        report_path = (
            REPORT_DIR
            / (
                f"{model_name}_"
                f"{self.precision}_"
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
        """Display export and performance results."""

        export = report["export"]

        benchmark = report["benchmark"]

        print("\n" + "=" * 65)

        print("CANALGUARD AI - TFLITE EXPORT SUMMARY")

        print("=" * 65)

        print(f"Model: {report['model_name']}")

        print(
            f"Requested precision: "
            f"{export['requested_precision'].upper()}"
        )

        print(
            f"PyTorch size: "
            f"{export['original_size_mib']:.2f} MiB"
        )

        print(
            f"TFLite size: "
            f"{export['tflite_size_mib']:.2f} MiB"
        )

        print(
            f"Size reduction: "
            f"{export['size_reduction_percentage']:.2f}%"
        )

        print(
            f"Export time: "
            f"{export['export_time_ms']:.2f} ms"
        )

        print(
            f"Interpreter initialization: "
            f"{report['interpreter_initialization_ms']:.2f} ms"
        )

        print(
            f"Inference smoke test: "
            f"{'PASSED' if report['smoke_test']['passed'] else 'FAILED'}"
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

        print(
            f"Target FPS: {TARGET_FPS}"
        )

        print(
            f"FPS target: "
            f"{'PASSED' if benchmark['meets_fps_target'] else 'FAILED'}"
        )

        print(
            f"P95 latency target: "
            f"{'PASSED' if benchmark['meets_p95_latency_target'] else 'FAILED'}"
        )

        accuracy = report["accuracy_validation"]

        if accuracy is not None:

            print("\nACCURACY VALIDATION")

            print(
                f"Precision: "
                f"{accuracy['precision']:.4f}"
            )

            print(
                f"Recall: "
                f"{accuracy['recall']:.4f}"
            )

            print(
                f"Mean F1: "
                f"{accuracy['mean_class_f1']:.4f}"
            )

            print(
                f"mAP50: "
                f"{accuracy['mAP50']:.4f}"
            )

            print(
                f"mAP50-95: "
                f"{accuracy['mAP50_95']:.4f}"
            )

        else:

            print(
                "\nAccuracy validation: NOT EXECUTED"
            )

        print("=" * 65)


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Export CanalGuard AI models to TFLite"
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
        "--precision",
        choices=["fp32", "fp16"],
        default="fp32",
    )

    parser.add_argument(
        "--backend",
        choices=["litert", "tflite"],
        default="litert",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=IMAGE_SIZE,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=NUM_THREADS,
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Optional canal photograph.",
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
        "--validate-accuracy",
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

    exporter = TFLiteExporter(
        image_size=args.imgsz,

        precision=args.precision,

        backend=args.backend,

        num_threads=args.threads,
    )

    models = {}

    if args.model in ("damage", "all"):

        models["damage"] = {
            "model_path": args.damage_model,

            "dataset_path": (
                ROOT_DIR
                / "datasets/processed/damage/data.yaml"
            ),
        }

    if args.model in ("waste", "all"):

        models["waste"] = {
            "model_path": args.waste_model,

            "dataset_path": (
                ROOT_DIR
                / "datasets/processed/waste/data.yaml"
            ),
        }

    for model_name, configuration in models.items():

        exporter.run(
            model_name=model_name,

            model_path=configuration["model_path"],

            image_path=args.source,

            dataset_path=configuration["dataset_path"],

            validate_accuracy=args.validate_accuracy,

            iterations=args.iterations,

            warmup=args.warmup,

            overwrite=args.overwrite,
        )

    print("\nAll requested TFLite exports completed.")


if __name__ == "__main__":
    main()
