"""Train the stage-2 trash classifier on the crops extracted from labelled data.

Input is `datasets/processed/trash_crops/` as written by
`src/preprocessing/extract_classifier_crops.py`: a `manifest.csv` naming each crop's
class, split and source photograph, plus the crop files themselves.

Two parts of the evaluation are deliberately built in, because the data is small
and the honest reading is not the headline number:

- **per-class** precision, recall and F1 plus the confusion matrix, never a single
  accuracy. A two-class model at 95% can hide a class at 60%, and a class that is
  only ever confused with its sibling is exactly what this pilot is looking for.
- **source photographs per split**, printed with the results. Several crops come
  from one photograph, so the effective sample size is photographs, not crops. When
  every split shares the same few products, the score measures whether the model
  recognises *that product*, not the class, and the report says so.

Usage:

    python -m src.training.train_trash_classifier
    python -m src.training.train_trash_classifier --epochs 30 --no-pretrained
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

ROOT = Path(__file__).resolve().parents[2]
CROPS_ROOT = ROOT / "datasets" / "processed" / "trash_crops"
MANIFEST = CROPS_ROOT / "manifest.csv"
EXPERIMENTS = ROOT / "experiments" / "trash_classifier"
MODEL_DIR = ROOT / "models" / "trained" / "trash_classifier"
SPLITS = ("train", "val", "test")
IMAGE_SIZE = 224
CLASSES = None  # filled from the manifest


class CropDataset(Dataset):
    """Crops for one split, read from the manifest."""

    def __init__(self, rows: list[dict], classes: list[str], root: Path, transform):
        self.rows = rows
        self.classes = classes
        self.root = root
        self.transform = transform
        self.index = {name: position for position, name in enumerate(classes)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, position: int):
        row = self.rows[position]
        with Image.open(self.root / row["crop"]) as handle:
            image = handle.convert("RGB")
        return self.transform(image), self.index[row["class"]]


def read_manifest(path: Path) -> list[dict]:
    """Read the crop manifest, refusing anything the trainer would misread."""
    if not path.is_file():
        raise SystemExit(f"error: missing manifest {path}. Run extract_classifier_crops first.")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"error: {path} has no rows")
    for name in ("crop", "class", "split", "source_photo"):
        if name not in rows[0]:
            raise SystemExit(f"error: {path} is missing the {name!r} column")
    wanted = [row for row in rows if row["split"] in SPLITS]
    if not wanted:
        raise SystemExit(f"error: {path} has no rows in splits {SPLITS}")
    return wanted


def build_transforms() -> tuple:
    """Deliberately mild augmentation: crops are already tight, and heavy warping
    invents texture the classifier would learn instead of the object."""
    train = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(12),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    evaluate = transforms.Compose(
        [
            transforms.Resize(int(IMAGE_SIZE * 1.14)),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return train, evaluate


def make_model(class_count: int, pretrained: bool) -> tuple[nn.Module, bool]:
    """MobileNetV3-Small: the size class that can ship as an INT8 mobile model."""
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    loaded = pretrained
    try:
        model = mobilenet_v3_small(weights=weights)
    except Exception as exc:  # download unavailable
        print(f"warning: pretrained weights unavailable ({type(exc).__name__}); training from scratch")
        model = mobilenet_v3_small(weights=None)
        loaded = False
    features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(features, class_count)
    return model, loaded


def class_weights(rows: list[dict], classes: list[str]) -> torch.Tensor:
    """Inverse-frequency weights so a small class is not drowned by a large one."""
    counts = Counter(row["class"] for row in rows)
    total = sum(counts.values())
    return torch.tensor([total / (len(classes) * counts.get(name, 1)) for name in classes], dtype=torch.float32)


def evaluate(model: nn.Module, loader: DataLoader, classes: list[str], device) -> dict:
    """Per-class precision/recall/F1 and the full confusion matrix."""
    model.eval()
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu()
            for truth, predicted in zip(labels.tolist(), predictions.tolist()):
                matrix[truth][predicted] += 1

    per_class = {}
    for index, name in enumerate(classes):
        true_positive = int(matrix[index][index])
        predicted = int(matrix[:, index].sum())
        actual = int(matrix[index, :].sum())
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "support": actual,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
    correct = int(np.trace(matrix))
    total = int(matrix.sum())
    return {
        "images": total,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "macro_f1": round(sum(value["f1"] for value in per_class.values()) / len(classes), 4),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "classes": classes,
    }


def write_confusion_png(matrix: list[list[int]], classes: list[str], target: Path) -> None:
    """Render the confusion matrix as a figure, since a table hides asymmetry."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(4.2, 3.6), dpi=140)
    data = np.array(matrix)
    image = axes.imshow(data, cmap="Blues")
    axes.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    axes.set_yticks(range(len(classes)), classes)
    axes.set_xlabel("predicted")
    axes.set_ylabel("actual")
    for row in range(len(classes)):
        for column in range(len(classes)):
            axes.text(column, row, str(data[row][column]), ha="center", va="center",
                      color="white" if data[row][column] > data.max() / 2 else "black")
    figure.colorbar(image, ax=axes, fraction=0.046)
    figure.tight_layout()
    figure.savefig(target)
    plt.close(figure)


def write_report(
    metrics: dict[str, dict],
    counts: dict[str, Counter],
    photos: dict[str, Counter],
    target: Path,
    args,
) -> None:
    """Write the evaluation report, with the caveat the numbers need."""
    lines = [
        "# Trash classifier — two-class pilot",
        "",
        f"- Run: `{args.run_name}`",
        f"- Backbone: MobileNetV3-Small, "
        f"{'pretrained' if getattr(args, 'pretrained_loaded', args.pretrained) else 'from scratch'}, "
        f"{IMAGE_SIZE}px, {args.epochs} epochs",
        "- Classes: " + ", ".join(f"`{name}`" for name in metrics["test"]["classes"]),
        "",
        "## Read this before the numbers",
        "",
        "Crops were cut from a few hundred source photographs, and several crops share a",
        "photograph. The effective sample size is **photographs**, printed below, not crops.",
        "If the same few products appear in every split, a high score means the model",
        "recognises those products, not the class. Check the source-photo counts and the",
        "confusion matrix together; a clean matrix over a handful of products is not evidence",
        "of a working classifier.",
        "",
        "| split | crops | source photographs | class counts |",
        "|---|---:|---:|---|",
    ]
    for split in SPLITS:
        if split in metrics:
            class_counts = ", ".join(f"{name} {count}" for name, count in sorted(counts[split].items()))
            lines.append(
                f"| {split} | {metrics[split]['images']} | {len(photos[split])} | {class_counts} |"
            )
    for split in ("val", "test"):
        if split not in metrics:
            continue
        block = metrics[split]
        lines += [
            "",
            f"## {split.capitalize()}",
            "",
            f"- Accuracy: {block['accuracy']:.3f}   macro F1: {block['macro_f1']:.3f}"
            f"   ({block['images']} crops)",
            "",
            "| class | support | precision | recall | F1 |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, values in block["per_class"].items():
            lines.append(
                f"| `{name}` | {values['support']} | {values['precision']:.3f} "
                f"| {values['recall']:.3f} | {values['f1']:.3f} |"
            )
        lines += ["", "Confusion matrix (rows actual, columns predicted):", ""]
        lines.append("| actual \\ predicted | " + " | ".join(block["classes"]) + " |")
        lines.append("|---" * (len(block["classes"]) + 1) + "|")
        for index, name in enumerate(block["classes"]):
            cells = " | ".join(str(value) for value in block["confusion_matrix"][index])
            lines.append(f"| `{name}` | {cells} |")
    lines += [
        "",
        "## What this pilot does and does not show",
        "",
        "**Shows:** the pipeline works end to end — crops, training, per-class evaluation —",
        "and how the model behaves on held-out photographs of the same objects.",
        "",
        "**Does not show:** that the classifier generalises to trash it has never seen. The",
        "class photographs come from a public dataset of a small number of physical items;",
        "treat the score as an upper bound until crops of different items exist.",
        "",
        "**And a classifier with N classes has no reject option.** It must choose one of them",
        "for every input, so a crop of a class it was never trained on still receives a",
        "confident answer. Before this is wired into the app, measure it: hold out crops of a",
        "class the model has not seen and count how many are still labelled with high",
        "confidence. If most are, the model needs an explicit `other` class trained on",
        "negatives, or a confidence threshold that returns `unknown`.",
        "",
    ]
    target.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the stage-2 trash classifier.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--crops-root", type=Path, default=CROPS_ROOT)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--promote",
        action="store_true",
        help="copy the checkpoint to models/trained/trash_classifier/best.pt "
        "(never automatic: a scratch run must not replace a promoted model)",
    )
    args = parser.parse_args(argv)

    rows = read_manifest(args.manifest)
    classes = sorted({row["class"] for row in rows})
    if len(classes) < 2:
        raise SystemExit(f"error: need at least two classes, found {classes}")

    args.run_name = args.run_name or f"mobilenetv3s_224_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = EXPERIMENTS / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(
        json.dumps({key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()}, indent=2),
        encoding="utf-8",
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.device = str(device)
    print(f"run {args.run_name} on {device}; classes {classes}")

    train_transform, evaluate_transform = build_transforms()
    straddling = defaultdict(set)
    for row in rows:
        straddling[row["source_photo"]].add(row["split"])
    leaked = sorted(name for name, splits in straddling.items() if len(splits) > 1)
    if leaked:
        raise SystemExit(
            f"error: {len(leaked)} source photograph(s) appear in more than one split "
            f"({leaked[:5]}). Training on these and testing on them measures memorisation."
        )

    by_split = {split: [row for row in rows if row["split"] == split] for split in SPLITS}
    if not by_split["train"]:
        raise SystemExit("error: no training crops")
    for split in ("val", "test"):
        absent = sorted(set(classes) - {row["class"] for row in by_split[split]})
        if absent:
            raise SystemExit(
                f"error: {split} has no crops for {absent}; that class would score F1 0 "
                "without being evaluated at all"
            )
    for split in ("val", "test"):
        if not by_split[split]:
            raise SystemExit(f"error: no {split} crops; the split cannot be evaluated")

    datasets = {
        "train": CropDataset(by_split["train"], classes, args.crops_root, train_transform),
        "val": CropDataset(by_split["val"], classes, args.crops_root, evaluate_transform),
        "test": CropDataset(by_split["test"], classes, args.crops_root, evaluate_transform),
    }
    weights = class_weights(by_split["train"], classes)
    sample_weights = [weights[datasets["train"].index[row["class"]]].item() for row in by_split["train"]]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=args.batch_size, sampler=sampler,
                            num_workers=args.workers, drop_last=len(datasets["train"]) > args.batch_size),
        "val": DataLoader(datasets["val"], batch_size=args.batch_size, shuffle=False,
                          num_workers=args.workers),
        "test": DataLoader(datasets["test"], batch_size=args.batch_size, shuffle=False,
                           num_workers=args.workers),
    }

    model, pretrained_loaded = make_model(len(classes), args.pretrained)
    model = model.to(device)
    args.pretrained_loaded = pretrained_loaded
    print(f"pretrained weights loaded: {pretrained_loaded}")
    # Rewrite the run record now that the device and the real pretrained state are
    # known: the first write cannot know whether the download succeeded.
    (run_dir / "args.json").write_text(
        json.dumps({key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()}, indent=2),
        encoding="utf-8",
    )
    # The sampler already draws with inverse-frequency probability; weighting the loss
    # by the same frequencies would square the correction and over-sample the small class.
    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)

    best_f1, best_epoch, stale = -1.0, 0, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for images, labels in loaders["train"]:
            images, labels = images.to(device), labels.to(device)
            optimiser.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimiser.step()
            running += loss.item() * images.size(0)
        scheduler.step()
        val = evaluate(model, loaders["val"], classes, device)
        history.append({"epoch": epoch, "train_loss": round(running / len(datasets["train"]), 4),
                        "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        print(f"epoch {epoch:02d} loss {history[-1]['train_loss']:.4f} "
              f"val acc {val['accuracy']:.3f} macroF1 {val['macro_f1']:.3f}")
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, stale = val["macro_f1"], epoch, 0
            torch.save({"state_dict": model.state_dict(), "classes": classes,
                        "image_size": IMAGE_SIZE, "epoch": epoch}, run_dir / "best.pt")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stop at epoch {epoch}; best epoch {best_epoch}")
                break

    checkpoint = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    metrics = {
        split: evaluate(model, loaders[split], classes, device) for split in ("val", "test")
    }
    metrics["history"] = history
    metrics["best_epoch"] = best_epoch
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_confusion_png(metrics["test"]["confusion_matrix"], classes, run_dir / "confusion_matrix_test.png")

    counts = {split: Counter(row["class"] for row in by_split[split]) for split in SPLITS}
    photos = {split: Counter(row["source_photo"] for row in by_split[split]) for split in SPLITS}
    write_report(metrics, counts, photos, run_dir / "report.md", args)

    if args.promote:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, MODEL_DIR / "best.pt")
        print(f"promoted {MODEL_DIR / 'best.pt'}")
    else:
        print("not promoted; pass --promote to replace the deployed checkpoint")

    print()
    print(f"test accuracy {metrics['test']['accuracy']:.3f}  macro F1 {metrics['test']['macro_f1']:.3f}")
    for name, values in metrics["test"]["per_class"].items():
        print(f"  {name:<14} support {values['support']:>3}  P {values['precision']:.3f}  "
              f"R {values['recall']:.3f}  F1 {values['f1']:.3f}")
    print(f"\nsource photographs: " + ", ".join(f"{split} {len(photos[split])}" for split in SPLITS))
    print(f"wrote {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
