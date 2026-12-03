
"""Automated dataset preprocessing tests for CanalGuard AI."""

import hashlib
import json
import math
import os

from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DAMAGE_DATASET = (
    ROOT_DIR / "datasets/processed/damage"
)

WASTE_DATASET = (
    ROOT_DIR / "datasets/processed/waste"
)

REPORT_DIR = (
    ROOT_DIR / "reports/dataset_validation"
)

SPLITS = ("train", "val", "test")

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

BOUNDING_BOX_TOLERANCE = 1e-6

RUN_DATASET_TESTS = (
    os.getenv("RUN_DATASET_TESTS", "0") == "1"
)


# ============================================================
# DATASET VALIDATION UTILITIES
# ============================================================

def load_dataset_yaml(yaml_path):
    """Load and validate a YOLO dataset configuration."""

    yaml_path = Path(yaml_path).resolve()

    if not yaml_path.is_file():

        raise FileNotFoundError(
            f"Dataset YAML not found: {yaml_path}"
        )

    with yaml_path.open(
        encoding="utf-8"
    ) as file:

        configuration = yaml.safe_load(file)

    if not isinstance(configuration, dict):

        raise ValueError(
            "Dataset YAML must contain a dictionary."
        )

    required_fields = {
        "train",
        "val",
        "test",
        "names",
    }

    missing_fields = (
        required_fields - configuration.keys()
    )

    if missing_fields:

        raise ValueError(
            f"Missing YAML fields: {missing_fields}"
        )

    return configuration


# ============================================================
# CLASS MAPPING VALIDATION
# ============================================================

def get_class_names(configuration):
    """Normalize and validate dataset class mappings."""

    names = configuration["names"]

    if isinstance(names, list):

        names = {
            index: name
            for index, name in enumerate(names)
        }

    elif isinstance(names, dict):

        normalized = {}

        for key, value in names.items():

            if isinstance(key, bool):

                raise ValueError(
                    "Boolean class IDs are invalid."
                )

            try:

                class_id = int(str(key))

            except (ValueError, TypeError):

                raise ValueError(
                    f"Invalid class ID: {key}"
                )

            if class_id in normalized:

                raise ValueError(
                    f"Duplicate class ID: {class_id}"
                )

            normalized[class_id] = value

        names = normalized

    else:

        raise ValueError(
            "Class names must be a list or dictionary."
        )

    if not names:

        raise ValueError(
            "Dataset contains no classes."
        )

    if sorted(names) != list(range(len(names))):

        raise ValueError(
            "Class IDs must start at zero and be contiguous."
        )

    if any(
        not isinstance(name, str)
        or not name.strip()
        for name in names.values()
    ):

        raise ValueError(
            "Class names must be nonempty strings."
        )

    if len({
        name.strip().lower()
        for name in names.values()
    }) != len(names):

        raise ValueError(
            "Duplicate class names detected."
        )

    if (
        "nc" in configuration
        and int(configuration["nc"]) != len(names)
    ):

        raise ValueError(
            "The nc field does not match the class mapping."
        )

    return names


# ============================================================
# DATASET PATH RESOLUTION
# ============================================================

def resolve_dataset_root(
    yaml_path,
    configuration,
):
    """Resolve the dataset root directory."""

    yaml_path = Path(yaml_path).resolve()

    dataset_root = Path(
        configuration.get("path")
        or yaml_path.parent
    )

    if not dataset_root.is_absolute():

        dataset_root = (
            yaml_path.parent / dataset_root
        ).resolve()

    return dataset_root


def resolve_split_directory(
    yaml_path,
    configuration,
    split,
):
    """Resolve a directory-based YOLO dataset split."""

    if split not in SPLITS:

        raise ValueError(
            f"Unsupported dataset split: {split}"
        )

    dataset_root = resolve_dataset_root(
        yaml_path,
        configuration,
    )

    source = configuration[split]

    if not isinstance(source, str) or not source.strip():

        raise ValueError(
            f"{split} must reference an image directory."
        )

    source_path = Path(source)

    if not source_path.is_absolute():

        source_path = dataset_root / source_path

    source_path = source_path.resolve()

    if not source_path.is_dir():

        raise FileNotFoundError(
            f"Split directory not found: {source_path}"
        )

    return source_path


# ============================================================
# IMAGE DISCOVERY
# ============================================================

def collect_images(directory):
    """Collect supported image files recursively."""

    directory = Path(directory)

    if not directory.is_dir():

        raise FileNotFoundError(
            f"Image directory not found: {directory}"
        )

    return sorted(
        path

        for path in directory.rglob("*")

        if path.is_file()

        and path.suffix.lower()
        in IMAGE_EXTENSIONS
    )


# ============================================================
# IMAGE INTEGRITY
# ============================================================

def validate_image(image_path):
    """Validate image readability and dimensions."""

    image_path = Path(image_path)

    if not image_path.is_file():

        raise FileNotFoundError(image_path)

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR,
    )

    if image is None:

        raise ValueError(
            f"Corrupted or unreadable image: {image_path}"
        )

    if image.size == 0:

        raise ValueError(
            f"Empty image: {image_path}"
        )

    height, width = image.shape[:2]

    if height <= 0 or width <= 0:

        raise ValueError(
            f"Invalid image dimensions: {image_path}"
        )

    return {
        "path": str(image_path),

        "width": width,

        "height": height,

        "channels": image.shape[2],

        "file_size_bytes": image_path.stat().st_size,
    }


# ============================================================
# IMAGE-LABEL PATH MAPPING
# ============================================================

def get_label_path(
    image_path,
    image_directory,
    label_directory,
):
    """Map an image to its corresponding YOLO label."""

    image_path = Path(image_path)

    image_directory = Path(image_directory)

    label_directory = Path(label_directory)

    relative_path = image_path.relative_to(
        image_directory
    )

    return (
        label_directory
        / relative_path.with_suffix(".txt")
    )


# ============================================================
# YOLO ANNOTATION VALIDATION
# ============================================================

def parse_yolo_annotation(
    annotation,
    number_of_classes,
):
    """Parse one YOLO detection annotation."""

    fields = annotation.strip().split()

    if len(fields) != 5:

        raise ValueError(
            "YOLO detection annotations must contain "
            "exactly five values."
        )

    try:

        class_id = int(fields[0])

    except ValueError:

        raise ValueError(
            f"Invalid class ID: {fields[0]}"
        )

    if not 0 <= class_id < number_of_classes:

        raise ValueError(
            f"Class ID out of range: {class_id}"
        )

    try:

        x_center, y_center, width, height = map(
            float,
            fields[1:],
        )

    except ValueError:

        raise ValueError(
            "Bounding box values must be numeric."
        )

    coordinates = [
        x_center,
        y_center,
        width,
        height,
    ]

    if not all(
        math.isfinite(value)
        for value in coordinates
    ):

        raise ValueError(
            "Bounding box contains NaN or infinity."
        )

    if not all(
        0 <= value <= 1
        for value in coordinates
    ):

        raise ValueError(
            "Bounding box coordinates must be normalized."
        )

    if width <= 0 or height <= 0:

        raise ValueError(
            "Bounding box dimensions must be positive."
        )

    x_min = x_center - width / 2

    y_min = y_center - height / 2

    x_max = x_center + width / 2

    y_max = y_center + height / 2

    tolerance = BOUNDING_BOX_TOLERANCE

    if (
        x_min < -tolerance

        or y_min < -tolerance

        or x_max > 1 + tolerance

        or y_max > 1 + tolerance
    ):

        raise ValueError(
            "Bounding box extends outside the image."
        )

    return {
        "class_id": class_id,

        "x_center": x_center,

        "y_center": y_center,

        "width": width,

        "height": height,

        "x_min": x_min,

        "y_min": y_min,

        "x_max": x_max,

        "y_max": y_max,
    }


# ============================================================
# LABEL FILE VALIDATION
# ============================================================

def validate_label_file(
    label_path,
    number_of_classes,
):
    """Validate all detection annotations in a label file."""

    label_path = Path(label_path)

    if not label_path.is_file():

        raise FileNotFoundError(
            f"Missing label file: {label_path}"
        )

    annotations = []

    seen_annotations = set()

    with label_path.open(
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1,
        ):

            line = line.strip()

            if not line:

                continue

            try:

                annotation = parse_yolo_annotation(
                    line,
                    number_of_classes,
                )

            except ValueError as error:

                raise ValueError(
                    f"{label_path}:{line_number}: {error}"
                ) from error

            signature = (
                annotation["class_id"],

                annotation["x_center"],

                annotation["y_center"],

                annotation["width"],

                annotation["height"],
            )

            if signature in seen_annotations:

                raise ValueError(
                    f"Duplicate annotation in "
                    f"{label_path}:{line_number}"
                )

            seen_annotations.add(signature)

            annotations.append(annotation)

    # Empty labels represent valid negative images.
    return annotations


# ============================================================
# DUPLICATE IMAGE DETECTION
# ============================================================

def calculate_file_hash(file_path):
    """Calculate a SHA-256 fingerprint of file contents."""

    hasher = hashlib.sha256()

    with Path(file_path).open("rb") as file:

        while True:

            chunk = file.read(1024 * 1024)

            if not chunk:

                break

            hasher.update(chunk)

    return hasher.hexdigest()


def calculate_pixel_hash(image_path):
    """Hash decoded image pixels to detect identical images."""

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR,
    )

    if image is None:

        raise ValueError(
            f"Cannot hash unreadable image: {image_path}"
        )

    hasher = hashlib.sha256()

    hasher.update(
        str(image.shape).encode("utf-8")
    )

    hasher.update(
        image.tobytes()
    )

    return hasher.hexdigest()


def find_duplicate_images(image_paths):
    """Find groups of images with identical decoded pixels."""

    groups = defaultdict(list)

    for image_path in image_paths:

        fingerprint = calculate_pixel_hash(
            image_path
        )

        groups[fingerprint].append(
            str(image_path)
        )

    return {
        fingerprint: paths

        for fingerprint, paths in groups.items()

        if len(paths) > 1
    }


# ============================================================
# DATA LEAKAGE DETECTION
# ============================================================

def detect_data_leakage(split_images):
    """Detect identical images across dataset splits."""

    fingerprints = defaultdict(list)

    for split, images in split_images.items():

        for image_path in images:

            fingerprint = calculate_pixel_hash(
                image_path
            )

            fingerprints[fingerprint].append({
                "split": split,

                "path": str(image_path),
            })

    leakage = []

    for fingerprint, records in (
        fingerprints.items()
    ):

        affected_splits = {
            record["split"]
            for record in records
        }

        if len(affected_splits) > 1:

            leakage.append({
                "hash": fingerprint,

                "splits": sorted(affected_splits),

                "images": records,
            })

    return leakage


# ============================================================
# DATASET STATISTICS
# ============================================================

def calculate_dataset_statistics(
    image_directory,
    label_directory,
    number_of_classes,
):
    """Calculate image and annotation statistics."""

    images = collect_images(
        image_directory
    )

    class_counts = Counter({
        class_id: 0

        for class_id in range(number_of_classes)
    })

    total_annotations = 0

    positive_images = 0

    negative_images = 0

    image_widths = []

    image_heights = []

    bounding_box_areas = []

    for image_path in images:

        information = validate_image(
            image_path
        )

        image_widths.append(
            information["width"]
        )

        image_heights.append(
            information["height"]
        )

        label_path = get_label_path(
            image_path,

            image_directory,

            label_directory,
        )

        annotations = validate_label_file(
            label_path,

            number_of_classes,
        )

        if annotations:

            positive_images += 1

        else:

            negative_images += 1

        total_annotations += len(
            annotations
        )

        for annotation in annotations:

            class_counts[
                annotation["class_id"]
            ] += 1

            bounding_box_areas.append(
                annotation["width"]
                * annotation["height"]
            )

    return {
        "total_images": len(images),

        "positive_images": positive_images,

        "negative_images": negative_images,

        "total_annotations": total_annotations,

        "class_counts": dict(class_counts),

        "average_annotations_per_image": (
            total_annotations / len(images)

            if images

            else 0.0
        ),

        "mean_image_width": (
            float(np.mean(image_widths))

            if image_widths

            else None
        ),

        "mean_image_height": (
            float(np.mean(image_heights))

            if image_heights

            else None
        ),

        "mean_bounding_box_area_ratio": (
            float(np.mean(bounding_box_areas))

            if bounding_box_areas

            else None
        ),

        "minimum_bounding_box_area_ratio": (
            float(np.min(bounding_box_areas))

            if bounding_box_areas

            else None
        ),

        "maximum_bounding_box_area_ratio": (
            float(np.max(bounding_box_areas))

            if bounding_box_areas

            else None
        ),
    }


# ============================================================
# SYNTHETIC DATASET FIXTURES
# ============================================================

@pytest.fixture
def synthetic_dataset(tmp_path):
    """Create a temporary valid YOLO detection dataset."""

    dataset_root = tmp_path / "dataset"

    for split_index, split in enumerate(SPLITS):

        image_directory = (
            dataset_root / "images" / split
        )

        label_directory = (
            dataset_root / "labels" / split
        )

        image_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        label_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        for index in range(2):

            image = np.full(
                (100, 100, 3),

                fill_value=(
                    30 + split_index * 50 + index * 10
                ),

                dtype=np.uint8,
            )

            image_path = (
                image_directory
                / f"image_{index}.png"
            )

            label_path = (
                label_directory
                / f"image_{index}.txt"
            )

            assert cv2.imwrite(
                str(image_path),
                image,
            )

            label_path.write_text(
                f"{index} 0.5 0.5 0.4 0.4\n",

                encoding="utf-8",
            )

    configuration = {
        "path": str(dataset_root),

        "train": "images/train",

        "val": "images/val",

        "test": "images/test",

        "nc": 2,

        "names": {
            0: "class_a",

            1: "class_b",
        },
    }

    yaml_path = dataset_root / "data.yaml"

    with yaml_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        yaml.safe_dump(
            configuration,

            file,

            sort_keys=False,
        )

    return dataset_root


# ============================================================
# DATASET CONFIGURATION TESTS
# ============================================================

class TestDatasetConfiguration:

    def test_valid_yaml(
        self,
        synthetic_dataset,
    ):

        configuration = load_dataset_yaml(
            synthetic_dataset / "data.yaml"
        )

        assert configuration["nc"] == 2

        assert "train" in configuration

        assert "val" in configuration

        assert "test" in configuration


    def test_missing_yaml(self, tmp_path):

        with pytest.raises(FileNotFoundError):

            load_dataset_yaml(
                tmp_path / "missing.yaml"
            )


    def test_missing_yaml_fields(
        self,
        tmp_path,
    ):

        yaml_path = tmp_path / "invalid.yaml"

        yaml_path.write_text(
            "names: [crack, spalling]",

            encoding="utf-8",
        )

        with pytest.raises(ValueError):

            load_dataset_yaml(yaml_path)


    def test_valid_class_mapping(
        self,
        synthetic_dataset,
    ):

        configuration = load_dataset_yaml(
            synthetic_dataset / "data.yaml"
        )

        names = get_class_names(
            configuration
        )

        assert names == {
            0: "class_a",

            1: "class_b",
        }


    def test_list_class_mapping(self):

        names = get_class_names({
            "names": ["crack", "spalling"],

            "nc": 2,
        })

        assert names[0] == "crack"

        assert names[1] == "spalling"


    def test_noncontiguous_class_ids(self):

        configuration = {
            "names": {
                0: "crack",

                2: "spalling",
            }
        }

        with pytest.raises(ValueError):

            get_class_names(configuration)


    def test_class_count_mismatch(self):

        configuration = {
            "nc": 3,

            "names": ["crack", "spalling"],
        }

        with pytest.raises(ValueError):

            get_class_names(configuration)


    def test_duplicate_class_names(self):

        configuration = {
            "names": ["crack", "crack"]
        }

        with pytest.raises(ValueError):

            get_class_names(configuration)


    def test_empty_class_mapping(self):

        with pytest.raises(ValueError):

            get_class_names({
                "names": []
            })


# ============================================================
# DATASET STRUCTURE TESTS
# ============================================================

class TestDatasetStructure:

    @pytest.mark.parametrize(
        "split",
        SPLITS,
    )
    def test_split_directory_exists(
        self,
        synthetic_dataset,
        split,
    ):

        assert (
            synthetic_dataset
            / "images"
            / split
        ).is_dir()

        assert (
            synthetic_dataset
            / "labels"
            / split
        ).is_dir()


    @pytest.mark.parametrize(
        "split",
        SPLITS,
    )
    def test_split_contains_images(
        self,
        synthetic_dataset,
        split,
    ):

        images = collect_images(
            synthetic_dataset / "images" / split
        )

        assert len(images) == 2


    @pytest.mark.parametrize(
        "split",
        SPLITS,
    )
    def test_split_path_resolution(
        self,
        synthetic_dataset,
        split,
    ):

        yaml_path = (
            synthetic_dataset / "data.yaml"
        )

        configuration = load_dataset_yaml(
            yaml_path
        )

        directory = resolve_split_directory(
            yaml_path,

            configuration,

            split,
        )

        assert directory.is_dir()

        assert directory.name == split


# ============================================================
# IMAGE VALIDATION TESTS
# ============================================================

class TestImageValidation:

    def test_valid_image(
        self,
        synthetic_dataset,
    ):

        image_path = (
            synthetic_dataset
            / "images/train/image_0.png"
        )

        information = validate_image(
            image_path
        )

        assert information["width"] == 100

        assert information["height"] == 100

        assert information["channels"] == 3

        assert information["file_size_bytes"] > 0


    def test_corrupted_image(
        self,
        tmp_path,
    ):

        corrupted_image = (
            tmp_path / "corrupted.jpg"
        )

        corrupted_image.write_bytes(
            b"Invalid image contents"
        )

        with pytest.raises(ValueError):

            validate_image(corrupted_image)


    def test_missing_image(
        self,
        tmp_path,
    ):

        with pytest.raises(FileNotFoundError):

            validate_image(
                tmp_path / "missing.jpg"
            )


# ============================================================
# ANNOTATION VALIDATION TESTS
# ============================================================

class TestAnnotationValidation:

    def test_valid_annotation(self):

        annotation = parse_yolo_annotation(
            "0 0.5 0.5 0.4 0.4",

            number_of_classes=2,
        )

        assert annotation["class_id"] == 0

        assert annotation["x_center"] == 0.5

        assert annotation["y_center"] == 0.5

        assert annotation["width"] == 0.4

        assert annotation["height"] == 0.4


    @pytest.mark.parametrize(
        "annotation",
        [
            "",
            "0 0.5 0.5",
            "0 0.5 0.5 0.4 0.4 0.2",
        ],
    )
    def test_invalid_annotation_length(
        self,
        annotation,
    ):

        with pytest.raises(ValueError):

            parse_yolo_annotation(
                annotation,

                number_of_classes=2,
            )


    @pytest.mark.parametrize(
        "annotation",
        [
            "-1 0.5 0.5 0.4 0.4",
            "2 0.5 0.5 0.4 0.4",
            "abc 0.5 0.5 0.4 0.4",
            "0.5 0.5 0.5 0.4 0.4",
        ],
    )
    def test_invalid_class_id(
        self,
        annotation,
    ):

        with pytest.raises(ValueError):

            parse_yolo_annotation(
                annotation,

                number_of_classes=2,
            )


    @pytest.mark.parametrize(
        "annotation",
        [
            "0 -0.1 0.5 0.4 0.4",
            "0 1.1 0.5 0.4 0.4",
            "0 0.5 0.5 1.5 0.4",
            "0 0.5 0.5 0.4 -0.1",
        ],
    )
    def test_invalid_normalized_coordinates(
        self,
        annotation,
    ):

        with pytest.raises(ValueError):

            parse_yolo_annotation(
                annotation,

                number_of_classes=2,
            )


    @pytest.mark.parametrize(
        "annotation",
        [
            "0 0.5 0.5 0.0 0.4",
            "0 0.5 0.5 0.4 0.0",
        ],
    )
    def test_zero_area_box(
        self,
        annotation,
    ):

        with pytest.raises(ValueError):

            parse_yolo_annotation(
                annotation,

                number_of_classes=2,
            )


    @pytest.mark.parametrize(
        "annotation",
        [
            "0 nan 0.5 0.4 0.4",
            "0 0.5 inf 0.4 0.4",
            "0 0.5 0.5 abc 0.4",
        ],
    )
    def test_invalid_numeric_values(
        self,
        annotation,
    ):

        with pytest.raises(ValueError):

            parse_yolo_annotation(
                annotation,

                number_of_classes=2,
            )


    @pytest.mark.parametrize(
        "annotation",
        [
            "0 0.1 0.5 0.5 0.4",
            "0 0.9 0.5 0.5 0.4",
            "0 0.5 0.1 0.4 0.5",
            "0 0.5 0.9 0.4 0.5",
        ],
    )
    def test_out_of_bounds_box(
        self,
        annotation,
    ):

        with pytest.raises(ValueError):

            parse_yolo_annotation(
                annotation,

                number_of_classes=2,
            )


    def test_full_image_box(self):

        annotation = parse_yolo_annotation(
            "0 0.5 0.5 1.0 1.0",

            number_of_classes=2,
        )

        assert annotation["x_min"] == 0

        assert annotation["y_min"] == 0

        assert annotation["x_max"] == 1

        assert annotation["y_max"] == 1


    def test_small_valid_box(self):

        annotation = parse_yolo_annotation(
            "0 0.5 0.5 0.001 0.002",

            number_of_classes=2,
        )

        assert annotation["width"] > 0

        assert annotation["height"] > 0


# ============================================================
# LABEL FILE TESTS
# ============================================================

class TestLabelValidation:

    def test_valid_label_file(
        self,
        synthetic_dataset,
    ):

        label_path = (
            synthetic_dataset
            / "labels/train/image_0.txt"
        )

        annotations = validate_label_file(
            label_path,

            number_of_classes=2,
        )

        assert len(annotations) == 1

        assert annotations[0]["class_id"] == 0


    def test_empty_label_file(
        self,
        tmp_path,
    ):

        label_path = (
            tmp_path / "negative.txt"
        )

        label_path.write_text(
            "",

            encoding="utf-8",
        )

        annotations = validate_label_file(
            label_path,

            number_of_classes=2,
        )

        assert annotations == []


    def test_missing_label_file(
        self,
        tmp_path,
    ):

        with pytest.raises(FileNotFoundError):

            validate_label_file(
                tmp_path / "missing.txt",

                number_of_classes=2,
            )


    def test_duplicate_annotations(
        self,
        tmp_path,
    ):

        label_path = tmp_path / "duplicate.txt"

        label_path.write_text(
            "0 0.5 0.5 0.4 0.4\n"
            "0 0.5 0.5 0.4 0.4\n",

            encoding="utf-8",
        )

        with pytest.raises(ValueError):

            validate_label_file(
                label_path,

                number_of_classes=2,
            )


    def test_multiple_annotations(
        self,
        tmp_path,
    ):

        label_path = tmp_path / "multiple.txt"

        label_path.write_text(
            "0 0.3 0.3 0.2 0.2\n"
            "1 0.7 0.7 0.2 0.2\n",

            encoding="utf-8",
        )

        annotations = validate_label_file(
            label_path,

            number_of_classes=2,
        )

        assert len(annotations) == 2


# ============================================================
# IMAGE-LABEL PAIRING TESTS
# ============================================================

class TestImageLabelPairing:

    def test_correct_label_path(
        self,
        synthetic_dataset,
    ):

        image_directory = (
            synthetic_dataset / "images/train"
        )

        label_directory = (
            synthetic_dataset / "labels/train"
        )

        image_path = (
            image_directory / "image_0.png"
        )

        label_path = get_label_path(
            image_path,

            image_directory,

            label_directory,
        )

        assert label_path == (
            label_directory / "image_0.txt"
        )

        assert label_path.is_file()


    def test_nested_image_path(
        self,
        tmp_path,
    ):

        image_directory = tmp_path / "images"

        label_directory = tmp_path / "labels"

        image_path = (
            image_directory / "canal_a/frame_01.jpg"
        )

        label_path = get_label_path(
            image_path,

            image_directory,

            label_directory,
        )

        assert label_path == (
            label_directory
            / "canal_a/frame_01.txt"
        )


    @pytest.mark.parametrize(
        "split",
        SPLITS,
    )
    def test_all_images_have_labels(
        self,
        synthetic_dataset,
        split,
    ):

        image_directory = (
            synthetic_dataset / "images" / split
        )

        label_directory = (
            synthetic_dataset / "labels" / split
        )

        images = collect_images(
            image_directory
        )

        for image_path in images:

            label_path = get_label_path(
                image_path,

                image_directory,

                label_directory,
            )

            assert label_path.is_file()


# ============================================================
# DUPLICATE IMAGE TESTS
# ============================================================

class TestDuplicateDetection:

    def test_identical_file_hashes(
        self,
        tmp_path,
    ):

        first = tmp_path / "first.txt"

        second = tmp_path / "second.txt"

        first.write_bytes(b"same contents")

        second.write_bytes(b"same contents")

        assert (
            calculate_file_hash(first)
            == calculate_file_hash(second)
        )


    def test_unique_file_hashes(
        self,
        tmp_path,
    ):

        first = tmp_path / "first.txt"

        second = tmp_path / "second.txt"

        first.write_bytes(b"first contents")

        second.write_bytes(b"second contents")

        assert (
            calculate_file_hash(first)
            != calculate_file_hash(second)
        )


    def test_detect_duplicate_images(
        self,
        tmp_path,
    ):

        image = np.full(
            (100, 100, 3),

            fill_value=120,

            dtype=np.uint8,
        )

        first = tmp_path / "first.png"

        second = tmp_path / "second.png"

        assert cv2.imwrite(
            str(first),
            image,
        )

        assert cv2.imwrite(
            str(second),
            image,
        )

        duplicates = find_duplicate_images([
            first,
            second,
        ])

        assert len(duplicates) == 1

        assert len(
            next(iter(duplicates.values()))
        ) == 2


    def test_no_duplicate_images(
        self,
        synthetic_dataset,
    ):

        images = collect_images(
            synthetic_dataset / "images/train"
        )

        assert find_duplicate_images(images) == {}


# ============================================================
# DATA LEAKAGE TESTS
# ============================================================

class TestDataLeakage:

    def test_no_data_leakage(
        self,
        synthetic_dataset,
    ):

        split_images = {
            split: collect_images(
                synthetic_dataset
                / "images"
                / split
            )

            for split in SPLITS
        }

        leakage = detect_data_leakage(
            split_images
        )

        assert leakage == []


    def test_train_validation_leakage(
        self,
        synthetic_dataset,
    ):

        train_image = (
            synthetic_dataset
            / "images/train/image_0.png"
        )

        leaked_image = (
            synthetic_dataset
            / "images/val/leaked.png"
        )

        leaked_image.write_bytes(
            train_image.read_bytes()
        )

        split_images = {
            split: collect_images(
                synthetic_dataset
                / "images"
                / split
            )

            for split in SPLITS
        }

        leakage = detect_data_leakage(
            split_images
        )

        assert len(leakage) == 1

        assert set(
            leakage[0]["splits"]
        ) == {"train", "val"}


    def test_train_test_leakage(
        self,
        synthetic_dataset,
    ):

        train_image = (
            synthetic_dataset
            / "images/train/image_0.png"
        )

        leaked_image = (
            synthetic_dataset
            / "images/test/leaked.png"
        )

        leaked_image.write_bytes(
            train_image.read_bytes()
        )

        split_images = {
            split: collect_images(
                synthetic_dataset
                / "images"
                / split
            )

            for split in SPLITS
        }

        leakage = detect_data_leakage(
            split_images
        )

        assert len(leakage) == 1

        assert set(
            leakage[0]["splits"]
        ) == {"train", "test"}


    def test_validation_test_leakage(
        self,
        synthetic_dataset,
    ):

        validation_image = (
            synthetic_dataset
            / "images/val/image_0.png"
        )

        leaked_image = (
            synthetic_dataset
            / "images/test/leaked.png"
        )

        leaked_image.write_bytes(
            validation_image.read_bytes()
        )

        split_images = {
            split: collect_images(
                synthetic_dataset
                / "images"
                / split
            )

            for split in SPLITS
        }

        leakage = detect_data_leakage(
            split_images
        )

        assert len(leakage) == 1

        assert set(
            leakage[0]["splits"]
        ) == {"val", "test"}


# ============================================================
# DATASET STATISTICS TESTS
# ============================================================

class TestDatasetStatistics:

    def test_total_images(
        self,
        synthetic_dataset,
    ):

        statistics = calculate_dataset_statistics(
            image_directory=(
                synthetic_dataset / "images/train"
            ),

            label_directory=(
                synthetic_dataset / "labels/train"
            ),

            number_of_classes=2,
        )

        assert statistics["total_images"] == 2

        assert statistics["total_annotations"] == 2

        assert statistics["positive_images"] == 2

        assert statistics["negative_images"] == 0


    def test_class_distribution(
        self,
        synthetic_dataset,
    ):

        statistics = calculate_dataset_statistics(
            image_directory=(
                synthetic_dataset / "images/train"
            ),

            label_directory=(
                synthetic_dataset / "labels/train"
            ),

            number_of_classes=2,
        )

        assert statistics["class_counts"] == {
            0: 1,

            1: 1,
        }


    def test_negative_image_statistics(
        self,
        synthetic_dataset,
    ):

        label_path = (
            synthetic_dataset
            / "labels/train/image_0.txt"
        )

        label_path.write_text(
            "",

            encoding="utf-8",
        )

        statistics = calculate_dataset_statistics(
            image_directory=(
                synthetic_dataset / "images/train"
            ),

            label_directory=(
                synthetic_dataset / "labels/train"
            ),

            number_of_classes=2,
        )

        assert statistics["positive_images"] == 1

        assert statistics["negative_images"] == 1

        assert statistics["total_annotations"] == 1


    def test_bounding_box_area_statistics(
        self,
        synthetic_dataset,
    ):

        statistics = calculate_dataset_statistics(
            image_directory=(
                synthetic_dataset / "images/train"
            ),

            label_directory=(
                synthetic_dataset / "labels/train"
            ),

            number_of_classes=2,
        )

        assert statistics[
            "mean_bounding_box_area_ratio"
        ] == pytest.approx(0.16)


# ============================================================
# ACTUAL DATASET INTEGRATION TESTS
# ============================================================

@pytest.mark.skipif(
    not RUN_DATASET_TESTS,

    reason=(
        "Enable with RUN_DATASET_TESTS=1"
    ),
)
class TestProcessedDatasets:

    @pytest.fixture(
        params=["damage", "waste"],
        scope="class",
    )
    def dataset(self, request):

        mode = request.param

        root = (
            DAMAGE_DATASET

            if mode == "damage"

            else WASTE_DATASET
        )

        if not root.is_dir():

            pytest.fail(
                f"Dataset directory not found: {root}"
            )

        yaml_path = root / "data.yaml"

        configuration = load_dataset_yaml(
            yaml_path
        )

        class_names = get_class_names(
            configuration
        )

        splits = {}

        for split in SPLITS:

            image_directory = (
                resolve_split_directory(
                    yaml_path,

                    configuration,

                    split,
                )
            )

            expected_directory = (
                root / "images" / split
            ).resolve()

            assert image_directory == expected_directory, (
                f"Unexpected image directory for {split}"
            )

            label_directory = (
                root / "labels" / split
            )

            assert label_directory.is_dir(), (
                f"Missing labels directory: {label_directory}"
            )

            splits[split] = {
                "images": image_directory,

                "labels": label_directory,

                "image_files": collect_images(
                    image_directory
                ),
            }

        return {
            "mode": mode,

            "root": root,

            "class_names": class_names,

            "number_of_classes": len(class_names),

            "splits": splits,
        }


    # --------------------------------------------------------
    # Verify actual dataset configuration
    # --------------------------------------------------------

    def test_dataset_configuration(
        self,
        dataset,
    ):

        assert dataset["number_of_classes"] > 0

        assert len(dataset["splits"]) == 3


    # --------------------------------------------------------
    # Verify nonempty dataset splits
    # --------------------------------------------------------

    @pytest.mark.parametrize(
        "split",
        SPLITS,
    )
    def test_nonempty_split(
        self,
        dataset,
        split,
    ):

        images = dataset["splits"][split][
            "image_files"
        ]

        assert len(images) > 0, (
            f"{dataset['mode']} {split} is empty."
        )


    # --------------------------------------------------------
    # Verify all images
    # --------------------------------------------------------

    @pytest.mark.parametrize(
        "split",
        SPLITS,
    )
    def test_image_integrity(
        self,
        dataset,
        split,
    ):

        invalid_images = []

        for image_path in dataset["splits"][split][
            "image_files"
        ]:

            try:

                validate_image(image_path)

            except (
                ValueError,
                FileNotFoundError,
                cv2.error,
            ) as error:

                invalid_images.append(str(error))

        assert not invalid_images, (
            "\nInvalid images:\n"
            + "\n".join(invalid_images[:20])
        )


    # --------------------------------------------------------
    # Verify image-label pairing
    # --------------------------------------------------------

    @pytest.mark.parametrize(
        "split",
        SPLITS,
    )
    def test_image_label_pairs(
        self,
        dataset,
        split,
    ):

        information = dataset["splits"][split]

        missing_labels = []

        expected_labels = []

        for image_path in information["image_files"]:

            label_path = get_label_path(
                image_path,

                information["images"],

                information["labels"],
            )

            expected_labels.append(
                label_path.resolve()
            )

            if not label_path.is_file():

                missing_labels.append(
                    str(label_path)
                )

        assert len(expected_labels) == len(
            set(expected_labels)
        ), "Multiple images map to the same label file."

        assert not missing_labels, (
            "\nMissing labels:\n"
            + "\n".join(missing_labels[:20])
        )


    # --------------------------------------------------------
    # Detect orphaned labels
    # --------------------------------------------------------

    @pytest.mark.parametrize(
        "split",
        SPLITS,
    )
    def test_no_orphan_labels(
        self,
        dataset,
        split,
    ):

        information = dataset["splits"][split]

        expected_labels = {
            get_label_path(
                image_path,

                information["images"],

                information["labels"],
            ).resolve()

            for image_path in information["image_files"]
        }

        actual_labels = {
            path.resolve()

            for path in information["labels"].rglob("*.txt")

            if path.is_file()
        }

        orphan_labels = (
            actual_labels - expected_labels
        )

        assert not orphan_labels, (
            "\nOrphan labels:\n"
            + "\n".join(
                sorted(map(str, orphan_labels))[:20]
            )
        )


    # --------------------------------------------------------
    # Verify annotation correctness
    # --------------------------------------------------------

    @pytest.mark.parametrize(
        "split",
        SPLITS,
    )
    def test_annotation_integrity(
        self,
        dataset,
        split,
    ):

        information = dataset["splits"][split]

        errors = []

        for image_path in information["image_files"]:

            label_path = get_label_path(
                image_path,

                information["images"],

                information["labels"],
            )

            try:

                validate_label_file(
                    label_path,

                    dataset["number_of_classes"],
                )

            except (
                ValueError,
                FileNotFoundError,
                UnicodeError,
            ) as error:

                errors.append(str(error))

        assert not errors, (
            "\nInvalid annotations:\n"
            + "\n".join(errors[:20])
        )


    # --------------------------------------------------------
    # Check duplicate images within splits
    # --------------------------------------------------------

    @pytest.mark.parametrize(
        "split",
        SPLITS,
    )
    def test_no_duplicate_images(
        self,
        dataset,
        split,
    ):

        images = dataset["splits"][split][
            "image_files"
        ]

        duplicates = find_duplicate_images(
            images
        )

        assert not duplicates, (
            "\nDuplicate image groups:\n"
            + json.dumps(
                list(duplicates.values())[:10],

                indent=4,
            )
        )


    # --------------------------------------------------------
    # Check data leakage across splits
    # --------------------------------------------------------

    def test_no_cross_split_leakage(
        self,
        dataset,
    ):

        split_images = {
            split: information["image_files"]

            for split, information
            in dataset["splits"].items()
        }

        leakage = detect_data_leakage(
            split_images
        )

        assert not leakage, (
            "\nData leakage detected:\n"
            + json.dumps(
                leakage[:10],

                indent=4,
            )
        )


    # --------------------------------------------------------
    # Verify all classes appear in training
    # --------------------------------------------------------

    def test_training_class_distribution(
        self,
        dataset,
    ):

        information = dataset["splits"]["train"]

        statistics = calculate_dataset_statistics(
            image_directory=information["images"],

            label_directory=information["labels"],

            number_of_classes=(
                dataset["number_of_classes"]
            ),
        )

        missing_classes = [
            dataset["class_names"][class_id]

            for class_id, count
            in statistics["class_counts"].items()

            if count == 0
        ]

        assert not missing_classes, (
            f"Missing training classes: {missing_classes}"
        )


    # --------------------------------------------------------
    # Verify evaluation class coverage
    # --------------------------------------------------------

    @pytest.mark.parametrize(
        "split",
        ["val", "test"],
    )
    def test_evaluation_class_distribution(
        self,
        dataset,
        split,
    ):

        information = dataset["splits"][split]

        statistics = calculate_dataset_statistics(
            image_directory=information["images"],

            label_directory=information["labels"],

            number_of_classes=(
                dataset["number_of_classes"]
            ),
        )

        missing_classes = [
            dataset["class_names"][class_id]

            for class_id, count
            in statistics["class_counts"].items()

            if count == 0
        ]

        assert not missing_classes, (
            f"Missing classes in {split}: {missing_classes}"
        )


    # --------------------------------------------------------
    # Generate dataset statistics report
    # --------------------------------------------------------

    def test_generate_dataset_report(
        self,
        dataset,
    ):

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        report = {
            "dataset": dataset["mode"],

            "dataset_root": str(
                dataset["root"]
            ),

            "number_of_classes": (
                dataset["number_of_classes"]
            ),

            "class_names": (
                dataset["class_names"]
            ),

            "splits": {},
        }

        total_images = 0

        total_annotations = 0

        for split, information in (
            dataset["splits"].items()
        ):

            statistics = calculate_dataset_statistics(
                image_directory=information["images"],

                label_directory=information["labels"],

                number_of_classes=(
                    dataset["number_of_classes"]
                ),
            )

            statistics["named_class_counts"] = {
                dataset["class_names"][class_id]: count

                for class_id, count
                in statistics["class_counts"].items()
            }

            total_images += statistics[
                "total_images"
            ]

            total_annotations += statistics[
                "total_annotations"
            ]

            report["splits"][split] = statistics

        report["total_images"] = total_images

        report["total_annotations"] = (
            total_annotations
        )

        assert total_images > 0

        report["split_percentages"] = {
            split: (
                statistics["total_images"]
                / total_images
                * 100
            )

            for split, statistics
            in report["splits"].items()
        }

        report_path = (
            REPORT_DIR
            / f"{dataset['mode']}_dataset_report.json"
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

        assert report_path.is_file()

        print("\nDATASET QUALITY REPORT")

        print(
            json.dumps(
                report,

                indent=4,

                allow_nan=False,
            )
        )

        print(f"\nReport saved: {report_path}")
