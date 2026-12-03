
"""Train CanalGuard AI's waste and vegetation detection model."""

import argparse
import csv
import gc
import json
import random
import shutil
import time

from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import ultralytics
import yaml

from ultralytics import YOLO


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    ROOT_DIR / "datasets/processed/waste/data.yaml"
)

PRETRAINED_DIR = (
    ROOT_DIR / "models/pretrained"
)

MODEL_DIR = (
    ROOT_DIR / "models/trained/waste"
)

EXPERIMENT_DIR = (
    ROOT_DIR / "experiments/waste"
)

REPORT_DIR = (
    ROOT_DIR / "reports/waste_training"
)

DEFAULT_MODEL = "yolo11n.pt"

IMAGE_SIZE = 640
EPOCHS = 100
BATCH_SIZE = 16
WORKERS = 4

OPTIMIZER = "AdamW"

LEARNING_RATE = 0.001
FINAL_LR_FACTOR = 0.01

WEIGHT_DECAY = 0.0005

PATIENCE = 20
WARMUP_EPOCHS = 3

RANDOM_SEED = 42

TARGET_FPS = 30
TARGET_LATENCY_MS = 1000 / TARGET_FPS

MIB = 1024 ** 2


# ============================================================
# WASTE TRAINER CLASS
# ============================================================

class WasteTrainer:
    """Fine-tune YOLO for waste and vegetation detection."""

    def __init__(
        self,
        dataset_path=DATASET_PATH,
        model_name=DEFAULT_MODEL,
        image_size=IMAGE_SIZE,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        workers=WORKERS,
        learning_rate=LEARNING_RATE,
        patience=PATIENCE,
        seed=RANDOM_SEED,
        device=None,
        amp=True,
    ):

        self.dataset_path = Path(
            dataset_path
        ).resolve()

        self.model_name = str(model_name)

        self.image_size = image_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.workers = workers
        self.learning_rate = learning_rate
        self.patience = patience
        self.seed = seed

        self.device = self.get_device(device)

        self.amp = amp and self.device != "cpu"

        self.model = None

        self.validate_configuration()

        self.create_directories()

        self.set_random_seed()


    # ========================================================
    # CONFIGURATION VALIDATION
    # ========================================================

    def validate_configuration(self):
        """Validate training hyperparameters."""

        if (
            self.image_size < 32
            or self.image_size % 32 != 0
        ):

            raise ValueError(
                "Image size must be a positive multiple of 32."
            )

        if self.epochs < 1:

            raise ValueError(
                "Epochs must be positive."
            )

        if (
            self.batch_size != -1
            and self.batch_size < 1
        ):

            raise ValueError(
                "Batch size must be positive or -1."
            )

        if self.batch_size == -1 and self.device == "cpu":

            raise ValueError(
                "Automatic batch sizing requires a GPU."
            )

        if self.workers < 0:

            raise ValueError(
                "Workers cannot be negative."
            )

        if (
            not np.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):

            raise ValueError(
                "Learning rate must be finite and positive."
            )

        if self.patience < 0:

            raise ValueError(
                "Patience cannot be negative."
            )

        if not 0 <= self.seed < 2 ** 32:

            raise ValueError(
                "Invalid random seed."
            )


    # ========================================================
    # DIRECTORY MANAGEMENT
    # ========================================================

    @staticmethod
    def create_directories():
        """Create required training directories."""

        directories = [
            PRETRAINED_DIR,
            MODEL_DIR,
            EXPERIMENT_DIR,
            REPORT_DIR,
        ]

        for directory in directories:

            directory.mkdir(
                parents=True,
                exist_ok=True,
            )


    # ========================================================
    # DEVICE MANAGEMENT
    # ========================================================

    @staticmethod
    def get_device(requested_device=None):
        """Select CUDA or CPU training."""

        if requested_device == "cpu":

            return "cpu"

        if requested_device not in (None, "0"):

            raise ValueError(
                f"Unsupported device: {requested_device}"
            )

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA is unavailable. "
                "Check your PyTorch CUDA installation "
                "or explicitly use --device cpu."
            )

        return "0"


    def get_device_information(self):
        """Retrieve training hardware information."""

        information = {
            "device": self.device,

            "cuda_available": (
                torch.cuda.is_available()
            ),

            "torch_version": str(
                torch.__version__
            ),

            "cuda_version": torch.version.cuda,
        }

        if self.device != "cpu":

            properties = (
                torch.cuda.get_device_properties(
                    int(self.device)
                )
            )

            information.update({
                "gpu_name": properties.name,

                "gpu_memory_mib": (
                    properties.total_memory / MIB
                ),

                "compute_capability": (
                    f"{properties.major}.{properties.minor}"
                ),
            })

        return information


    # ========================================================
    # REPRODUCIBILITY
    # ========================================================

    def set_random_seed(self):
        """Initialize random seeds."""

        random.seed(self.seed)

        np.random.seed(self.seed)

        torch.manual_seed(self.seed)

        if self.device != "cpu":

            torch.cuda.manual_seed_all(
                self.seed
            )


    # ========================================================
    # DATASET VALIDATION
    # ========================================================

    def validate_dataset(self, dataset_path=None):
        """Validate the YOLO waste dataset configuration."""

        dataset_path = Path(
            dataset_path or self.dataset_path
        ).resolve()

        if not dataset_path.is_file():

            raise FileNotFoundError(
                f"Dataset YAML not found: {dataset_path}"
            )

        with dataset_path.open(
            encoding="utf-8"
        ) as file:

            configuration = yaml.safe_load(file)

        if not isinstance(configuration, dict):

            raise ValueError(
                "Invalid dataset YAML configuration."
            )

        required_fields = {
            "train",
            "val",
            "names",
        }

        missing_fields = (
            required_fields - configuration.keys()
        )

        if missing_fields:

            raise ValueError(
                f"Missing dataset fields: {missing_fields}"
            )

        dataset_root = Path(
            configuration.get("path")
            or dataset_path.parent
        )

        if not dataset_root.is_absolute():

            dataset_root = (
                dataset_path.parent / dataset_root
            ).resolve()

        class_names = configuration["names"]

        if isinstance(class_names, list):

            class_names = {
                index: str(name)
                for index, name in enumerate(class_names)
            }

        elif isinstance(class_names, dict):

            class_names = {
                int(key): str(value)
                for key, value in class_names.items()
            }

        else:

            raise ValueError(
                "Dataset names must be a list or dictionary."
            )

        number_of_classes = len(class_names)

        if number_of_classes == 0:

            raise ValueError(
                "Dataset has no classes."
            )

        if sorted(class_names) != list(
            range(number_of_classes)
        ):

            raise ValueError(
                "Class IDs must start at zero "
                "and be contiguous."
            )

        if len(set(class_names.values())) != number_of_classes:

            raise ValueError(
                "Duplicate class names found."
            )

        if (
            "nc" in configuration
            and int(configuration["nc"]) != number_of_classes
        ):

            raise ValueError(
                "The nc field does not match class names."
            )

        resolved_splits = {}

        for split in ("train", "val", "test"):

            sources = configuration.get(split)

            if not sources:

                if split == "test":
                    continue

                raise ValueError(
                    f"Missing required split: {split}"
                )

            if isinstance(sources, str):

                sources = [sources]

            if not isinstance(sources, list):

                raise ValueError(
                    f"Invalid sources for split: {split}"
                )

            resolved_paths = []

            for source in sources:

                source_path = Path(source)

                if not source_path.is_absolute():

                    source_path = (
                        dataset_root / source_path
                    )

                source_path = source_path.resolve()

                if not source_path.exists():

                    raise FileNotFoundError(
                        f"{split} source not found: "
                        f"{source_path}"
                    )

                resolved_paths.append(
                    str(source_path)
                )

            resolved_splits[split] = resolved_paths

        # Detect identical split source paths.
        split_names = list(resolved_splits)

        for index, first in enumerate(split_names):

            for second in split_names[index + 1:]:

                overlap = (
                    set(resolved_splits[first])
                    & set(resolved_splits[second])
                )

                if overlap:

                    raise ValueError(
                        f"Identical sources found between "
                        f"{first} and {second}: {overlap}"
                    )

        information = {
            "dataset_path": str(dataset_path),

            "dataset_root": str(dataset_root),

            "number_of_classes": number_of_classes,

            "class_names": class_names,

            "splits": resolved_splits,
        }

        print("\nDATASET CONFIGURATION")

        print(f"Dataset: {dataset_path}")

        print(f"Classes: {class_names}")

        for split, paths in resolved_splits.items():

            print(f"{split}: {paths}")

        return information


    # ========================================================
    # RESOLVED DATASET CONFIGURATION
    # ========================================================

    @staticmethod
    def save_resolved_dataset(
        dataset_information,
        output_path,
    ):
        """Create a YAML configuration with absolute paths."""

        configuration = {
            "path": dataset_information["dataset_root"],

            "names": dataset_information["class_names"],

            "nc": dataset_information["number_of_classes"],
        }

        for split, sources in (
            dataset_information["splits"].items()
        ):

            configuration[split] = (
                sources[0]
                if len(sources) == 1
                else sources
            )

        output_path = Path(output_path)

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            yaml.safe_dump(
                configuration,
                file,
                sort_keys=False,
            )

        return output_path


    # ========================================================
    # PRETRAINED MODEL LOADING
    # ========================================================

    def load_model(self):
        """Load pretrained YOLO weights."""

        supplied_path = Path(
            self.model_name
        ).expanduser()

        local_path = (
            PRETRAINED_DIR / supplied_path.name
        )

        if supplied_path.is_file():

            model_source = str(
                supplied_path.resolve()
            )

        elif local_path.is_file():

            model_source = str(local_path)

        elif self.model_name in (
            "yolo11n.pt",
            "yolo11s.pt",
        ):

            # Download pretrained weights if unavailable.
            model_source = str(local_path)

        else:

            raise FileNotFoundError(
                f"Pretrained model not found: "
                f"{self.model_name}"
            )

        print("\nLoading pretrained YOLO model...")

        print(f"Model source: {model_source}")

        self.model = YOLO(model_source)

        if self.model.task != "detect":

            raise ValueError(
                "Expected an object detection model."
            )

        print("Pretrained model loaded successfully.")

        return self.model


    # ========================================================
    # TRAINING ARGUMENTS
    # ========================================================

    def get_training_arguments(
        self,
        run_name,
        dataset_path,
    ):
        """Configure optimization and waste augmentation."""

        return {

            # Dataset
            "data": str(dataset_path),

            # Training duration
            "epochs": self.epochs,

            "patience": self.patience,

            # Image configuration
            "imgsz": self.image_size,

            "batch": self.batch_size,

            # Hardware
            "device": self.device,

            "workers": self.workers,

            "amp": self.amp,

            "cache": False,

            # Transfer learning
            "pretrained": True,

            # Optimization
            "optimizer": OPTIMIZER,

            "lr0": self.learning_rate,

            "lrf": FINAL_LR_FACTOR,

            "momentum": 0.9,

            "weight_decay": WEIGHT_DECAY,

            "warmup_epochs": min(
                WARMUP_EPOCHS,
                self.epochs,
            ),

            "warmup_momentum": 0.8,

            "warmup_bias_lr": 0.1,

            "cos_lr": True,

            # Reproducibility
            "seed": self.seed,

            "deterministic": True,

            # Waste-specific augmentation
            "hsv_h": 0.02,

            "hsv_s": 0.6,

            "hsv_v": 0.4,

            "degrees": 10.0,

            "translate": 0.1,

            "scale": 0.5,

            "shear": 0.0,

            "perspective": 0.0,

            "flipud": 0.0,

            "fliplr": 0.5,

            "mosaic": 0.75,

            "mixup": 0.0,

            "close_mosaic": min(
                10,
                self.epochs // 5,
            ),

            # Fixed training resolution
            "rect": False,

            "multi_scale": False,

            # Validation
            "val": True,

            "plots": True,

            # Checkpoints
            "save": True,

            "save_period": 10,

            # Experiment management
            "project": str(EXPERIMENT_DIR),

            "name": run_name,

            "exist_ok": False,

            "verbose": True,
        }


    # ========================================================
    # CONFIGURATION DISPLAY
    # ========================================================

    def display_configuration(
        self,
        arguments,
        device_information,
    ):
        """Display the training experiment settings."""

        print("\n" + "=" * 65)

        print("CANALGUARD AI - WASTE MODEL TRAINING")

        print("=" * 65)

        print(f"Model: {self.model_name}")

        print(f"Epochs: {arguments['epochs']}")

        print(f"Batch size: {arguments['batch']}")

        print(f"Image size: {arguments['imgsz']}")

        print(f"Optimizer: {arguments['optimizer']}")

        print(f"Learning rate: {arguments['lr0']}")

        print(f"Weight decay: {arguments['weight_decay']}")

        print(f"Patience: {arguments['patience']}")

        print(f"Workers: {arguments['workers']}")

        print(f"AMP: {arguments['amp']}")

        print(f"Random seed: {arguments['seed']}")

        print("\nHARDWARE INFORMATION")

        for key, value in device_information.items():

            print(f"{key}: {value}")

        print("=" * 65)


    # ========================================================
    # MODEL TRAINING
    # ========================================================

    def train(
        self,
        promote=False,
        overwrite=False,
    ):
        """Start a new waste detection training experiment."""

        if (
            promote
            and not overwrite
            and (MODEL_DIR / "best.pt").exists()
        ):

            raise FileExistsError(
                "Promoted waste model already exists. "
                "Use --overwrite to replace it."
            )

        dataset_information = (
            self.validate_dataset()
        )

        device_information = (
            self.get_device_information()
        )

        self.load_model()

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        model_stem = Path(
            self.model_name
        ).stem

        run_name = (
            f"{model_stem}_"
            f"{self.image_size}_"
            f"{timestamp}"
        )

        resolved_dataset = (
            self.save_resolved_dataset(
                dataset_information,

                REPORT_DIR / f"{run_name}_dataset.yaml",
            )
        )

        training_arguments = (
            self.get_training_arguments(
                run_name=run_name,

                dataset_path=resolved_dataset,
            )
        )

        self.display_configuration(
            training_arguments,
            device_information,
        )

        start_time = time.perf_counter()

        print("\nStarting waste model training...")

        self.model.train(
            **training_arguments
        )

        training_time_seconds = (
            time.perf_counter() - start_time
        )

        save_dir = Path(
            self.model.trainer.save_dir
        )

        actual_arguments = dict(
            vars(self.model.trainer.args)
        )

        report = self.collect_training_results(
            save_dir=save_dir,

            training_time_seconds=training_time_seconds,

            dataset_information=dataset_information,

            device_information=device_information,

            training_arguments=actual_arguments,

            validation_dataset=resolved_dataset,
        )

        if promote:

            report["promoted_weights"] = (
                self.promote_weights(
                    save_dir,
                    overwrite=overwrite,
                )
            )

        self.save_report(report)

        self.display_results(report)

        return report


    # ========================================================
    # RESUME INTERRUPTED TRAINING
    # ========================================================

    def resume_training(
        self,
        checkpoint_path,
        promote=False,
        overwrite=False,
    ):
        """Resume a previously interrupted training run."""

        checkpoint_path = Path(
            checkpoint_path
        ).resolve()

        if not checkpoint_path.is_file():

            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        if checkpoint_path.suffix.lower() != ".pt":

            raise ValueError(
                "Expected a PyTorch checkpoint."
            )

        print("\nLoading interrupted checkpoint...")

        print(f"Checkpoint: {checkpoint_path}")

        self.model = YOLO(
            str(checkpoint_path)
        )

        if self.model.task != "detect":

            raise ValueError(
                "Expected an object detection checkpoint."
            )

        checkpoint = getattr(
            self.model,
            "ckpt",
            None,
        ) or {}

        if (
            checkpoint.get("optimizer") is None
            or checkpoint.get("epoch", -1) < 0
        ):

            raise ValueError(
                "Checkpoint is not resumable. "
                "For completed training runs, start a "
                "new experiment using --model best.pt."
            )

        original_arguments = checkpoint.get(
            "train_args",
            {},
        )

        original_data = original_arguments.get(
            "data"
        )

        if not original_data:

            raise ValueError(
                "Checkpoint does not contain dataset settings."
            )

        self.validate_dataset(original_data)

        device_information = (
            self.get_device_information()
        )

        start_time = time.perf_counter()

        self.model.train(
            resume=True,

            device=self.device,
        )

        training_time_seconds = (
            time.perf_counter() - start_time
        )

        save_dir = Path(
            self.model.trainer.save_dir
        )

        training_arguments = dict(
            vars(self.model.trainer.args)
        )

        actual_dataset = Path(
            training_arguments["data"]
        ).resolve()

        dataset_information = self.validate_dataset(
            actual_dataset
        )

        report = self.collect_training_results(
            save_dir=save_dir,

            training_time_seconds=training_time_seconds,

            dataset_information=dataset_information,

            device_information=device_information,

            training_arguments=training_arguments,

            validation_dataset=actual_dataset,
        )

        report["resumed_training"] = True

        report["resumed_from"] = str(
            checkpoint_path
        )

        if promote:

            report["promoted_weights"] = (
                self.promote_weights(
                    save_dir,
                    overwrite=overwrite,
                )
            )

        self.save_report(report)

        self.display_results(report)

        return report


    # ========================================================
    # BEST MODEL VALIDATION
    # ========================================================

    def validate_best_model(
        self,
        best_path,
        dataset_path,
        image_size,
        save_dir,
    ):
        """Evaluate the best checkpoint using validation data."""

        print("\nValidating best waste checkpoint...")

        model = YOLO(
            str(best_path)
        )

        metrics = model.val(
            data=str(dataset_path),

            split="val",

            imgsz=image_size,

            batch=1,

            device=self.device,

            workers=self.workers,

            conf=0.001,

            iou=0.7,

            half=False,

            plots=True,

            project=str(save_dir),

            name="best_validation",

            exist_ok=False,
        )

        box = metrics.box

        class_metrics = {}

        for index, class_id in enumerate(
            box.ap_class_index
        ):

            class_id = int(class_id)

            precision, recall, ap50, ap = map(
                float,

                box.class_result(index),
            )

            f1_score = (
                2 * precision * recall
                / (precision + recall)

                if precision + recall > 0

                else 0.0
            )

            class_metrics[str(class_id)] = {
                "class_name": model.names[class_id],

                "precision": precision,

                "recall": recall,

                "f1_score": f1_score,

                "AP50": ap50,

                "AP50_95": ap,
            }

        evaluated_classes = len(
            box.ap_class_index
        )

        mean_f1 = (
            float(np.mean(box.f1))

            if evaluated_classes > 0

            else None
        )

        return {
            "split": "val",

            "precision": float(box.mp),

            "recall": float(box.mr),

            "mean_class_f1": mean_f1,

            "mAP50": float(box.map50),

            "mAP50_95": float(box.map),

            "evaluated_classes": evaluated_classes,

            "class_metrics": class_metrics,

            "speed_ms": {
                key: float(value)

                for key, value in metrics.speed.items()

                if value is not None
            },
        }


    # ========================================================
    # TRAINING RESULT COLLECTION
    # ========================================================

    def collect_training_results(
        self,
        save_dir,
        training_time_seconds,
        dataset_information,
        device_information,
        training_arguments,
        validation_dataset,
    ):
        """Collect trained weights and validation statistics."""

        save_dir = Path(save_dir)

        best_path = (
            save_dir / "weights/best.pt"
        )

        last_path = (
            save_dir / "weights/last.pt"
        )

        results_csv = (
            save_dir / "results.csv"
        )

        if not best_path.is_file():

            raise FileNotFoundError(
                f"Best checkpoint was not generated: "
                f"{best_path}"
            )

        epochs_completed = None

        if results_csv.is_file():

            with results_csv.open(
                encoding="utf-8",
                newline="",
            ) as file:

                epochs_completed = sum(
                    1 for _ in csv.DictReader(file)
                )

        actual_image_size = int(
            training_arguments.get(
                "imgsz",
                self.image_size,
            )
        )

        # Release training model resources.
        self.model = None

        gc.collect()

        if self.device != "cpu":

            torch.cuda.empty_cache()

        validation = self.validate_best_model(
            best_path=best_path,

            dataset_path=validation_dataset,

            image_size=actual_image_size,

            save_dir=save_dir,
        )

        return {
            "timestamp": (
                datetime.now().astimezone().isoformat()
            ),

            "experiment_name": save_dir.name,

            "experiment_directory": str(save_dir),

            "task": "waste_and_vegetation_detection",

            "model": str(
                training_arguments.get(
                    "model",
                    self.model_name,
                )
            ),

            "dataset": dataset_information,

            "validation_dataset": str(
                validation_dataset
            ),

            "hardware": device_information,

            "training_configuration": training_arguments,

            "epochs_completed": epochs_completed,

            "training_time_seconds": (
                training_time_seconds
            ),

            "training_time_minutes": (
                training_time_seconds / 60
            ),

            "training_time_hours": (
                training_time_seconds / 3600
            ),

            "artifacts": {
                "best_weights": str(best_path),

                "last_weights": (
                    str(last_path)

                    if last_path.is_file()

                    else None
                ),

                "results_csv": (
                    str(results_csv)

                    if results_csv.is_file()

                    else None
                ),

                "best_model_size_mib": (
                    best_path.stat().st_size / MIB
                ),
            },

            "validation_metrics": validation,

            "deployment_targets": {
                "target_fps": TARGET_FPS,

                "target_latency_ms": TARGET_LATENCY_MS,

                "mobile_performance_verified": False,
            },

            "dependencies": {
                "torch": str(torch.__version__),

                "ultralytics": ultralytics.__version__,

                "numpy": np.__version__,
            },

            "promoted_weights": None,

            "resumed_training": False,
        }


    # ========================================================
    # MODEL PROMOTION
    # ========================================================

    @staticmethod
    def promote_weights(
        save_dir,
        overwrite=False,
    ):
        """Promote selected weights into the deployment directory."""

        save_dir = Path(save_dir)

        source_best = (
            save_dir / "weights/best.pt"
        )

        source_last = (
            save_dir / "weights/last.pt"
        )

        destination_best = (
            MODEL_DIR / "best.pt"
        )

        destination_last = (
            MODEL_DIR / "last.pt"
        )

        copies = [
            (
                source_best,
                destination_best,
            )
        ]

        if source_last.is_file():

            copies.append((
                source_last,
                destination_last,
            ))

        for source, destination in copies:

            if not source.is_file():

                raise FileNotFoundError(source)

            if destination.exists() and not overwrite:

                raise FileExistsError(
                    f"Promoted model already exists: "
                    f"{destination}. Use --overwrite."
                )

        promoted = {}

        for source, destination in copies:

            temporary_path = destination.with_suffix(
                ".pt.tmp"
            )

            shutil.copy2(
                source,
                temporary_path,
            )

            temporary_path.replace(
                destination
            )

            promoted[source.stem] = str(
                destination
            )

        print("\nSelected waste model promoted:")

        for name, path in promoted.items():

            print(f"{name}: {path}")

        return promoted


    # ========================================================
    # TRAINING REPORT
    # ========================================================

    @staticmethod
    def save_report(report):
        """Save the training experiment report."""

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        report_path = (
            REPORT_DIR
            / f"waste_training_{timestamp}.json"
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

                default=str,
            )

        print(
            f"\nTraining report saved: {report_path}"
        )

        return report_path


    # ========================================================
    # TRAINING SUMMARY
    # ========================================================

    @staticmethod
    def display_results(report):
        """Display completed waste training results."""

        metrics = report["validation_metrics"]

        artifacts = report["artifacts"]

        print("\n" + "=" * 65)

        print("CANALGUARD AI - WASTE TRAINING SUMMARY")

        print("=" * 65)

        print(
            f"Experiment: "
            f"{report['experiment_name']}"
        )

        print(
            f"Epochs completed: "
            f"{report['epochs_completed']}"
        )

        print(
            f"Training duration: "
            f"{report['training_time_hours']:.2f} hours"
        )

        print("\nVALIDATION METRICS")

        print(
            f"Precision: "
            f"{metrics['precision']:.4f}"
        )

        print(
            f"Recall: "
            f"{metrics['recall']:.4f}"
        )

        if metrics["mean_class_f1"] is not None:

            print(
                f"Mean F1-score: "
                f"{metrics['mean_class_f1']:.4f}"
            )

        print(
            f"mAP50: "
            f"{metrics['mAP50']:.4f}"
        )

        print(
            f"mAP50-95: "
            f"{metrics['mAP50_95']:.4f}"
        )

        if metrics["evaluated_classes"] == 0:

            print(
                "WARNING: No usable per-class AP results. "
                "Review the validation dataset and model."
            )

        print("\nPER-CLASS METRICS")

        for class_metrics in (
            metrics["class_metrics"].values()
        ):

            print(
                f"{class_metrics['class_name']}: "

                f"Precision="
                f"{class_metrics['precision']:.4f}, "

                f"Recall="
                f"{class_metrics['recall']:.4f}, "

                f"F1="
                f"{class_metrics['f1_score']:.4f}, "

                f"AP50="
                f"{class_metrics['AP50']:.4f}"
            )

        print("\nMODEL ARTIFACTS")

        print(
            f"Best weights: "
            f"{artifacts['best_weights']}"
        )

        print(
            f"Last weights: "
            f"{artifacts['last_weights']}"
        )

        print(
            f"Best model size: "
            f"{artifacts['best_model_size_mib']:.2f} MiB"
        )

        print(
            f"Experiment directory: "
            f"{report['experiment_directory']}"
        )

        print("\nDEPLOYMENT TARGETS")

        print(f"Target FPS: {TARGET_FPS}")

        print(
            f"Target latency: "
            f"{TARGET_LATENCY_MS:.2f} ms"
        )

        print("Mobile performance: NOT VERIFIED")

        print("=" * 65)


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Train CanalGuard AI's waste model"
    )

    parser.add_argument(
        "--data",

        type=Path,

        default=DATASET_PATH,
    )

    parser.add_argument(
        "--model",

        default=DEFAULT_MODEL,

        help="Pretrained YOLO weights or checkpoint path.",
    )

    parser.add_argument(
        "--epochs",

        type=int,

        default=EPOCHS,
    )

    parser.add_argument(
        "--batch",

        type=int,

        default=BATCH_SIZE,
    )

    parser.add_argument(
        "--imgsz",

        type=int,

        default=IMAGE_SIZE,
    )

    parser.add_argument(
        "--workers",

        type=int,

        default=WORKERS,
    )

    parser.add_argument(
        "--lr",

        type=float,

        default=LEARNING_RATE,
    )

    parser.add_argument(
        "--patience",

        type=int,

        default=PATIENCE,
    )

    parser.add_argument(
        "--seed",

        type=int,

        default=RANDOM_SEED,
    )

    parser.add_argument(
        "--device",

        choices=["cpu", "0"],

        default=None,
    )

    parser.add_argument(
        "--no-amp",

        action="store_true",
    )

    parser.add_argument(
        "--resume",

        type=Path,

        default=None,

        help="Resume an interrupted checkpoint.",
    )

    parser.add_argument(
        "--promote",

        action="store_true",

        help="Copy weights to models/trained/waste.",
    )

    parser.add_argument(
        "--overwrite",

        action="store_true",

        help="Replace previously promoted weights.",
    )

    args = parser.parse_args()

    trainer = WasteTrainer(
        dataset_path=args.data,

        model_name=args.model,

        image_size=args.imgsz,

        epochs=args.epochs,

        batch_size=args.batch,

        workers=args.workers,

        learning_rate=args.lr,

        patience=args.patience,

        seed=args.seed,

        device=args.device,

        amp=not args.no_amp,
    )

    if args.resume is not None:

        trainer.resume_training(
            checkpoint_path=args.resume,

            promote=args.promote,

            overwrite=args.overwrite,
        )

    else:

        trainer.train(
            promote=args.promote,

            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
