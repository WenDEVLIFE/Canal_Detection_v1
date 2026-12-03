
"""Export CanalGuard AI's trained YOLO models to ONNX."""

import argparse
import json
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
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

OUTPUT_DIR = (
    ROOT_DIR / "models/exported/onnx"
)

REPORT_DIR = (
    ROOT_DIR / "reports/onnx_export"
)

IMAGE_SIZE = 640

BATCH_SIZE = 1

OPSET_VERSION = 17

TARGET_FPS = 30

TARGET_LATENCY_MS = 1000 / TARGET_FPS

WARMUP_ITERATIONS = 10

BENCHMARK_ITERATIONS = 100

MIB = 1024 ** 2


# ============================================================
# ONNX EXPORTER CLASS
# ============================================================

class ONNXExporter:
    """Convert and validate trained YOLO detection models."""

    def __init__(
        self,
        image_size=IMAGE_SIZE,
        opset=OPSET_VERSION,
        simplify=True,
    ):

        if image_size < 32 or image_size % 32 != 0:
            raise ValueError(
                "Image size must be a positive multiple of 32."
            )

        if opset < 1:
            raise ValueError(
                "ONNX opset must be positive."
            )

        self.image_size = image_size
        self.opset = opset
        self.simplify = simplify

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )


    # ========================================================
    # MODEL VALIDATION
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
                "Expected a PyTorch .pt model."
            )

        return model_path


    # ========================================================
    # MODEL EXPORT
    # ========================================================

    def export_model(
        self,
        model_name,
        model_path,
        overwrite=False,
    ):
        """Export a trained PyTorch model to ONNX."""

        model_path = self.validate_model_path(
            model_path
        )

        output_path = (
            OUTPUT_DIR / f"{model_name}.onnx"
        )

        if output_path.exists() and not overwrite:

            raise FileExistsError(
                f"ONNX model already exists: {output_path}. "
                "Use --overwrite to replace it."
            )

        print("\n" + "=" * 65)
        print(f"EXPORTING: {model_name.upper()}")
        print("=" * 65)

        print(f"Source: {model_path}")
        print(f"Image size: {self.image_size}")
        print(f"ONNX opset: {self.opset}")

        start_time = time.perf_counter()

        # Export from a temporary checkpoint copy
        # to preserve the original training directory.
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

            exported_path = model.export(
                format="onnx",
                imgsz=self.image_size,
                batch=BATCH_SIZE,
                opset=self.opset,
                simplify=self.simplify,
                dynamic=False,
                half=False,
                nms=False,
                device="cpu",
            )

            exported_path = Path(exported_path)

            if not exported_path.is_file():

                raise RuntimeError(
                    "ONNX export did not produce a file."
                )

            # Validate before replacing the destination.
            self.validate_onnx(exported_path)

            exported_path.replace(output_path)

        export_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        print("\nExport completed successfully.")
        print(f"Output: {output_path}")

        return {
            "model_name": model_name,

            "source_model": str(model_path),

            "exported_model": str(output_path),

            "classes": class_names,

            "export_time_ms": export_time_ms,

            "source_size_mib": (
                model_path.stat().st_size / MIB
            ),

            "onnx_size_mib": (
                output_path.stat().st_size / MIB
            ),

            "image_size": self.image_size,

            "batch_size": BATCH_SIZE,

            "opset": self.opset,

            "simplified": self.simplify,

            "dynamic_input": False,

            "precision": "FP32",

            "embedded_nms": False,
        }


    # ========================================================
    # ONNX GRAPH VALIDATION
    # ========================================================

    @staticmethod
    def validate_onnx(model_path):
        """Check ONNX graph structure and consistency."""

        print("\nValidating ONNX model...")

        model = onnx.load(str(model_path))

        onnx.checker.check_model(
            model,
            full_check=True,
        )

        print("ONNX graph validation passed.")

        return {
            "valid": True,

            "ir_version": model.ir_version,

            "producer_name": model.producer_name,

            "producer_version": model.producer_version,

            "number_of_nodes": len(
                model.graph.node
            ),

            "number_of_initializers": len(
                model.graph.initializer
            ),

            "opset_imports": [
                {
                    "domain": item.domain,
                    "version": item.version,
                }
                for item in model.opset_import
            ],
        }


    # ========================================================
    # ONNX RUNTIME SESSION
    # ========================================================

    @staticmethod
    def create_session(model_path):
        """Initialize an ONNX Runtime CPU session."""

        session_options = ort.SessionOptions()

        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        session = ort.InferenceSession(
            str(model_path),

            sess_options=session_options,

            providers=[
                "CPUExecutionProvider"
            ],
        )

        return session


    # ========================================================
    # INPUT AND OUTPUT INFORMATION
    # ========================================================

    @staticmethod
    def inspect_model(session):
        """Extract input and output tensor metadata."""

        inputs = []

        outputs = []

        for item in session.get_inputs():

            inputs.append({
                "name": item.name,
                "shape": item.shape,
                "type": item.type,
            })

        for item in session.get_outputs():

            outputs.append({
                "name": item.name,
                "shape": item.shape,
                "type": item.type,
            })

        return {
            "inputs": inputs,

            "outputs": outputs,

            "providers": session.get_providers(),
        }


    # ========================================================
    # TEST INPUT PREPARATION
    # ========================================================

    def prepare_input(self, image_path=None):
        """Prepare a normalized BCHW float32 tensor."""

        if image_path is None:

            # Reproducible synthetic input.
            rng = np.random.default_rng(42)

            tensor = rng.random(
                (
                    1,
                    3,
                    self.image_size,
                    self.image_size,
                ),
                dtype=np.float32,
            )

            return tensor

        image_path = Path(image_path)

        if not image_path.is_file():

            raise FileNotFoundError(
                f"Test image not found: {image_path}"
            )

        image = cv2.imread(str(image_path))

        if image is None:

            raise ValueError(
                f"Unable to read image: {image_path}"
            )

        # Preserve the aspect ratio through letterboxing.
        height, width = image.shape[:2]

        scale = min(
            self.image_size / width,
            self.image_size / height,
        )

        new_width = max(
            1, round(width * scale)
        )

        new_height = max(
            1, round(height * scale)
        )

        image = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_LINEAR,
        )

        pad_width = self.image_size - new_width
        pad_height = self.image_size - new_height

        left = pad_width // 2
        right = pad_width - left

        top = pad_height // 2
        bottom = pad_height - top

        image = cv2.copyMakeBorder(
            image,

            top,
            bottom,
            left,
            right,

            cv2.BORDER_CONSTANT,

            value=(114, 114, 114),
        )

        # OpenCV BGR to RGB.
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

        # HWC to CHW.
        image = image.transpose(2, 0, 1)

        # Add batch dimension.
        image = np.expand_dims(
            image,
            axis=0,
        )

        # Normalize pixels to [0, 1].
        image = (
            image.astype(np.float32) / 255.0
        )

        return np.ascontiguousarray(image)


    # ========================================================
    # INFERENCE SMOKE TEST
    # ========================================================

    @staticmethod
    def test_inference(session, input_tensor):
        """Verify that ONNX Runtime produces valid outputs."""

        input_name = (
            session.get_inputs()[0].name
        )

        outputs = session.run(
            None,
            {
                input_name: input_tensor
            },
        )

        if not outputs:

            raise RuntimeError(
                "ONNX inference returned no outputs."
            )

        output_information = []

        for index, output in enumerate(outputs):

            if output.size == 0:

                raise RuntimeError(
                    f"Empty output tensor: {index}"
                )

            if not np.all(np.isfinite(output)):

                raise RuntimeError(
                    f"Invalid numerical values in output {index}."
                )

            output_information.append({
                "index": index,

                "shape": list(output.shape),

                "dtype": str(output.dtype),

                "minimum": float(
                    np.min(output)
                ),

                "maximum": float(
                    np.max(output)
                ),
            })

        print("ONNX inference smoke test passed.")

        return {
            "passed": True,
            "outputs": output_information,
        }


    # ========================================================
    # PYTORCH AND ONNX OUTPUT COMPARISON
    # ========================================================

    @staticmethod
    def compare_outputs(
        model_path,
        session,
        input_tensor,
        atol=1e-3,
        rtol=1e-3,
    ):
        """Compare raw PyTorch and ONNX predictions."""

        print("\nComparing PyTorch and ONNX outputs...")

        pytorch_model = YOLO(
            str(model_path)
        ).model

        pytorch_model = (
            pytorch_model.cpu().float().eval()
        )

        tensor = torch.from_numpy(
            input_tensor
        )

        with torch.inference_mode():

            pytorch_output = pytorch_model(
                tensor
            )

        # YOLO11 detection models may return a tuple
        # containing predictions and auxiliary outputs.
        if isinstance(
            pytorch_output,
            (tuple, list),
        ):

            pytorch_output = pytorch_output[0]

        if not isinstance(
            pytorch_output,
            torch.Tensor,
        ):

            raise TypeError(
                "Unexpected PyTorch output structure."
            )

        pytorch_output = (
            pytorch_output.detach().cpu().numpy()
        )

        input_name = (
            session.get_inputs()[0].name
        )

        onnx_output = session.run(
            None,

            {
                input_name: input_tensor
            },

        )[0]

        if pytorch_output.shape != onnx_output.shape:

            return {
                "passed": False,

                "reason": "Output shape mismatch",

                "pytorch_shape": list(
                    pytorch_output.shape
                ),

                "onnx_shape": list(
                    onnx_output.shape
                ),
            }

        difference = np.abs(
            pytorch_output - onnx_output
        )

        equivalent = np.allclose(
            pytorch_output,

            onnx_output,

            atol=atol,

            rtol=rtol,
        )

        results = {
            "passed": bool(equivalent),

            "pytorch_shape": list(
                pytorch_output.shape
            ),

            "onnx_shape": list(
                onnx_output.shape
            ),

            "mean_absolute_error": float(
                np.mean(difference)
            ),

            "maximum_absolute_error": float(
                np.max(difference)
            ),

            "root_mean_squared_error": float(
                np.sqrt(
                    np.mean(difference ** 2)
                )
            ),

            "absolute_tolerance": atol,

            "relative_tolerance": rtol,
        }

        print(
            "Output comparison: "
            f"{'PASSED' if equivalent else 'FAILED'}"
        )

        print(
            f"Mean absolute error: "
            f"{results['mean_absolute_error']:.8f}"
        )

        return results


    # ========================================================
    # ONNX INFERENCE BENCHMARK
    # ========================================================

    @staticmethod
    def benchmark(
        session,
        input_tensor,
        iterations=BENCHMARK_ITERATIONS,
        warmup=WARMUP_ITERATIONS,
    ):
        """Measure ONNX Runtime processing performance."""

        if iterations < 1 or warmup < 0:

            raise ValueError(
                "Invalid benchmark iteration count."
            )

        input_name = (
            session.get_inputs()[0].name
        )

        input_feed = {
            input_name: input_tensor
        }

        print(
            f"\nRunning {warmup} warm-up iterations..."
        )

        for _ in range(warmup):

            session.run(
                None,
                input_feed,
            )

        latencies = []

        print(
            f"Running {iterations} benchmark iterations..."
        )

        for _ in range(iterations):

            start_time = time.perf_counter()

            session.run(
                None,
                input_feed,
            )

            latency_ms = (
                time.perf_counter() - start_time
            ) * 1000

            latencies.append(
                latency_ms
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
            "execution_provider": (
                session.get_providers()[0]
            ),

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

            "target_latency_ms": (
                TARGET_LATENCY_MS
            ),

            "meets_fps_target": (
                estimated_fps >= TARGET_FPS
            ),

            "meets_p95_latency_target": (
                p95_latency <= TARGET_LATENCY_MS
            ),

            "latency_scope": (
                "ONNX Runtime execution only"
            ),
        }


    # ========================================================
    # COMPLETE EXPORT PIPELINE
    # ========================================================

    def run(
        self,
        model_name,
        model_path,
        image_path=None,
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

        onnx_path = Path(
            export_results["exported_model"]
        )

        validation = self.validate_onnx(
            onnx_path
        )

        session = self.create_session(
            onnx_path
        )

        model_information = self.inspect_model(
            session
        )

        input_tensor = self.prepare_input(
            image_path
        )

        smoke_test = self.test_inference(
            session,
            input_tensor,
        )

        output_comparison = self.compare_outputs(
            model_path=model_path,
            session=session,
            input_tensor=input_tensor,
        )

        benchmark_results = self.benchmark(
            session=session,
            input_tensor=input_tensor,
            iterations=iterations,
            warmup=warmup,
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

            "validation": validation,

            "model_information": model_information,

            "smoke_test": smoke_test,

            "output_comparison": output_comparison,

            "benchmark": benchmark_results,

            "dependencies": {
                "torch": str(torch.__version__),

                "ultralytics": ultralytics.__version__,

                "onnx": onnx.__version__,

                "onnxruntime": ort.__version__,
            },
        }

        self.save_report(
            model_name,
            report,
        )

        self.display_results(report)

        if not output_comparison["passed"]:

            print(
                "\nWARNING: Output parity check failed. "
                "Review the exported model before deployment."
            )

        return report


    # ========================================================
    # REPORT GENERATION
    # ========================================================

    @staticmethod
    def save_report(model_name, report):
        """Save the export and validation report."""

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        report_path = (
            REPORT_DIR
            / f"{model_name}_{timestamp}.json"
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
        """Display model export results."""

        export = report["export"]

        benchmark = report["benchmark"]

        comparison = report["output_comparison"]

        print("\n" + "=" * 65)
        print("CANALGUARD AI - ONNX EXPORT SUMMARY")
        print("=" * 65)

        print(
            f"Model: {report['model_name']}"
        )

        print(
            f"PyTorch size: "
            f"{export['source_size_mib']:.2f} MiB"
        )

        print(
            f"ONNX size: "
            f"{export['onnx_size_mib']:.2f} MiB"
        )

        print(
            f"Export time: "
            f"{export['export_time_ms']:.2f} ms"
        )

        print(
            f"Graph validation: "
            f"{report['validation']['valid']}"
        )

        print(
            f"Output parity: "
            f"{'PASSED' if comparison['passed'] else 'FAILED'}"
        )

        print("\nPERFORMANCE")

        print(
            f"Execution provider: "
            f"{benchmark['execution_provider']}"
        )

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

        print("=" * 65)


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Export CanalGuard AI models to ONNX"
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
        "--imgsz",
        type=int,
        default=IMAGE_SIZE,
    )

    parser.add_argument(
        "--opset",
        type=int,
        default=OPSET_VERSION,
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Optional canal image for validation.",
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
        "--no-simplify",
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

    exporter = ONNXExporter(
        image_size=args.imgsz,
        opset=args.opset,
        simplify=not args.no_simplify,
    )

    models = {}

    if args.model in ("damage", "all"):

        models["damage"] = args.damage_model

    if args.model in ("waste", "all"):

        models["waste"] = args.waste_model

    all_passed = True

    for model_name, model_path in models.items():

        report = exporter.run(
            model_name=model_name,
            model_path=model_path,
            image_path=args.source,
            iterations=args.iterations,
            warmup=args.warmup,
            overwrite=args.overwrite,
        )

        all_passed = (
            all_passed
            and report["output_comparison"]["passed"]
        )

    if not all_passed:
        raise SystemExit(1)

    print("\nAll requested exports passed validation.")


if __name__ == "__main__":
    main()
