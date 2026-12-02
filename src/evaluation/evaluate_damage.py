
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT_DIR / "models" / "trained" / "damage" / "best.pt"
)

DATASET_PATH = (
    ROOT_DIR / "datasets" / "processed" / "damage" / "data.yaml"
)

REPORT_DIR = (
    ROOT_DIR / "reports" / "damage_evaluation"
)


def calculate_f1(precision, recall):
    """Calculate the harmonic mean of precision and recall."""

    denominator = precision + recall

    if denominator == 0:
        return 0.0

    return (2 * precision * recall) / denominator


def validate_paths(model_path, dataset_path):
    """Verify that the model and dataset configuration exist."""

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset configuration not found: {dataset_path}"
        )


def get_device():
    """Select GPU when available, otherwise use CPU."""

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        return 0

    print("CUDA unavailable. Using CPU.")
    return "cpu"


def evaluate_model(
    model_path,
    dataset_path,
    split="test",
    image_size=640,
    batch_size=8,
):
    """Evaluate the trained structural damage detection model."""

    validate_paths(model_path, dataset_path)

    device = get_device()

    model = YOLO(str(model_path))

    if model.task != "detect":
        raise ValueError(
            "The selected model must be an object detection model."
        )

    metrics = model.val(
        data=str(dataset_path),
        split=split,
        imgsz=image_size,
        batch=batch_size,
        device=device,
        conf=0.001,
        iou=0.7,
        plots=True,
        verbose=True,
        project=str(REPORT_DIR),
        name=f"damage_{split}",
        exist_ok=False,
    )

    return model, metrics


def extract_metrics(model, metrics, model_path, split):
    """Extract overall object detection performance metrics."""

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    f1_values = np.asarray(metrics.box.f1)

    mean_f1 = (
        float(f1_values.mean())
        if f1_values.size > 0
        else 0.0
    )

    speed = metrics.speed

    preprocess_time = float(speed.get("preprocess", 0))
    inference_time = float(speed.get("inference", 0))
    postprocess_time = float(speed.get("postprocess", 0))

    total_latency = (
        preprocess_time
        + inference_time
        + postprocess_time
    )

    model_size = model_path.stat().st_size / (1024 ** 2)

    results = {
        "model": model_path.name,
        "task": model.task,
        "dataset_split": split,
        "precision": precision,
        "recall": recall,
        "mean_class_f1": mean_f1,
        "f1_from_mean_precision_recall": calculate_f1(
            precision, recall
        ),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "preprocessing_ms": preprocess_time,
        "inference_ms": inference_time,
        "postprocessing_ms": postprocess_time,
        "total_latency_ms": total_latency,
        "model_size_mib": model_size,
    }

    return results


def extract_class_metrics(model, metrics):
    """Extract performance metrics for each detection class."""

    class_results = []

    evaluated_classes = {
        int(class_id): index
        for index, class_id in enumerate(
            metrics.box.ap_class_index
        )
    }

    for class_id, class_name in model.names.items():

        class_id = int(class_id)

        if class_id not in evaluated_classes:
            class_results.append({
                "class_id": class_id,
                "class_name": class_name,
                "evaluated": False,
                "precision": None,
                "recall": None,
                "f1_score": None,
                "AP50": None,
                "AP50_95": None,
            })

            continue

        metric_index = evaluated_classes[class_id]

        precision, recall, ap50, ap5095 = (
            metrics.box.class_result(metric_index)
        )

        class_results.append({
            "class_id": class_id,
            "class_name": class_name,
            "evaluated": True,
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": calculate_f1(
                float(precision),
                float(recall),
            ),
            "AP50": float(ap50),
            "AP50_95": float(ap5095),
        })

    return class_results


def save_reports(results, class_results, output_dir):
    """Save evaluation results as JSON and CSV files."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "evaluation_metrics.json"
    csv_path = output_dir / "evaluation_metrics.csv"
    class_csv_path = output_dir / "class_metrics.csv"

    report = {
        "overall_metrics": results,
        "class_metrics": class_results,
    }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    pd.DataFrame([results]).to_csv(
        csv_path,
        index=False,
    )

    pd.DataFrame(class_results).to_csv(
        class_csv_path,
        index=False,
    )

    print(f"\nReports saved to: {output_dir}")


def display_results(results, class_results):
    """Display evaluation results in the terminal."""

    print("\n" + "=" * 60)
    print("CANALGUARD AI - DAMAGE MODEL EVALUATION")
    print("=" * 60)

    print(f"Model       : {results['model']}")
    print(f"Split       : {results['dataset_split']}")
    print(f"Precision   : {results['precision']:.4f}")
    print(f"Recall      : {results['recall']:.4f}")
    print(f"Mean F1     : {results['mean_class_f1']:.4f}")
    print(f"mAP50       : {results['mAP50']:.4f}")
    print(f"mAP50-95    : {results['mAP50_95']:.4f}")

    print(
        f"Inference   : "
        f"{results['inference_ms']:.2f} ms/image"
    )

    print(
        f"Latency     : "
        f"{results['total_latency_ms']:.2f} ms/image"
    )

    print(
        f"Model size  : "
        f"{results['model_size_mib']:.2f} MiB"
    )

    print("\nPER-CLASS PERFORMANCE")
    print("-" * 60)

    print(
        pd.DataFrame(class_results).to_string(index=False)
    )

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate CanalGuard AI's damage model"
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=DATASET_PATH,
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    model, metrics = evaluate_model(
        model_path=args.model,
        dataset_path=args.data,
        split=args.split,
        image_size=args.imgsz,
        batch_size=args.batch,
    )

    results = extract_metrics(
        model,
        metrics,
        args.model,
        args.split,
    )

    class_results = extract_class_metrics(
        model,
        metrics,
    )

    save_reports(
        results,
        class_results,
        metrics.save_dir,
    )

    display_results(
        results,
        class_results,
    )


if __name__ == "__main__":
    main()
