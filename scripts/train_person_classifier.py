"""Train a person-cropped Standing/Walking classifier with official data splits."""

import argparse
from collections import Counter
from pathlib import Path
from typing import Optional

import timm
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from person_classifier_common import (
    BACKBONES,
    PersonBox,
    build_model,
    crop_box,
    get_device,
    largest_person_box,
    load_person_detector,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "dataset_voc_filtered"
MODEL_DIR = ROOT / "model"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXPECTED_CLASSES = ["standing", "walking"]

Example = tuple[Path, int, Optional[PersonBox]]


class ActivityDataset(Dataset):
    def __init__(self, examples: list[Example], transform):
        self.examples = examples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int):
        path, label, box = self.examples[index]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if box is not None:
            image = crop_box(image, box)
        return self.transform(image), label


def load_split(data_dir: Path, split: str) -> tuple[list[str], list[Example]]:
    split_dir = data_dir / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing dataset split: {split_dir}")

    classes = sorted(path.name for path in split_dir.iterdir() if path.is_dir())
    if classes != EXPECTED_CLASSES:
        raise ValueError(
            f"{split_dir} must contain exactly {EXPECTED_CLASSES}; found {classes}"
        )

    examples: list[Example] = []
    for label, class_name in enumerate(classes):
        paths = sorted(
            path
            for path in (split_dir / class_name).rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not paths:
            raise ValueError(f"No images found in {split_dir / class_name}")
        examples.extend((path, label, None) for path in paths)
    return classes, examples


def find_person_boxes(
    examples: list[Example], detector
) -> tuple[list[Example], int]:
    prepared: list[Example] = []
    misses = 0
    for index, (path, label, _) in enumerate(examples, start=1):
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        box = largest_person_box(detector, image)
        misses += box is None
        prepared.append((path, label, box))
        if index % 50 == 0 or index == len(examples):
            print(f"Person detection: {index}/{len(examples)} images")
    return prepared, misses


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_total = 0.0
    correct = 0
    confusion = torch.zeros((2, 2), dtype=torch.int64)
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            labels_device = labels.to(device)
            loss_total += criterion(logits, labels_device).item() * len(labels)
            predictions = logits.argmax(dim=1).cpu()
            correct += int((predictions == labels).sum().item())
            for actual, predicted in zip(labels.tolist(), predictions.tolist()):
                confusion[actual, predicted] += 1

    count = len(loader.dataset)
    return loss_total / count, correct / count, confusion


def print_metrics(name, metrics, classes: list[str]) -> None:
    loss, accuracy, confusion = metrics
    print(f"{name}: accuracy={accuracy:.3f}, loss={loss:.4f}")
    print("Confusion matrix (rows=actual, columns=predicted):")
    print(f"             {classes[0]:>9} {classes[1]:>9}")
    for index, class_name in enumerate(classes):
        print(
            f"{class_name:>12} {confusion[index, 0].item():9d}"
            f" {confusion[index, 1].item():9d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--backbone", choices=BACKBONES, default="dinov3")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-crop", action="store_true", help="Skip YOLO person detection/cropping"
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        parser.error("epochs, batch-size, and patience must be positive")

    torch.manual_seed(args.seed)
    classes, train_examples = load_split(args.data, "train")
    valid_classes, valid_examples = load_split(args.data, "valid")
    test_classes, test_examples = load_split(args.data, "test")
    if valid_classes != classes or test_classes != classes:
        raise ValueError("Train, valid, and test splits must use matching classes")

    crop = not args.no_crop
    if crop:
        detector = load_person_detector()
        all_examples, missed = find_person_boxes(
            train_examples + valid_examples + test_examples, detector
        )
        train_end = len(train_examples)
        valid_end = train_end + len(valid_examples)
        train_examples = all_examples[:train_end]
        valid_examples = all_examples[train_end:valid_end]
        test_examples = all_examples[valid_end:]
        if missed:
            print(f"No person detected in {missed} images; using those full images")

    device = get_device()
    model = build_model(args.backbone, len(classes), pretrained=True).to(device)
    config = timm.data.resolve_model_data_config(model)
    train_transform = timm.data.create_transform(
        **config,
        is_training=True,
        scale=(0.8, 1.0),
        ratio=(0.85, 1.18),
        color_jitter=0.3,
    )
    eval_config = {**config, "crop_pct": 1.0, "crop_mode": "squash"}
    eval_transform = timm.data.create_transform(**eval_config, is_training=False)

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        ActivityDataset(train_examples, train_transform),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=pin_memory,
    )
    valid_loader = DataLoader(
        ActivityDataset(valid_examples, eval_transform),
        batch_size=args.batch_size,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        ActivityDataset(test_examples, eval_transform),
        batch_size=args.batch_size,
        pin_memory=pin_memory,
    )

    class_counts = Counter(label for _, label, _ in train_examples)
    class_weights = torch.tensor(
        [
            len(train_examples) / (len(classes) * class_counts[label])
            for label in range(len(classes))
        ],
        dtype=torch.float32,
        device=device,
    )
    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=0.05
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = MODEL_DIR / f"person_activity_{args.backbone}.pt"
    best_valid_loss = float("inf")
    epochs_without_improvement = 0

    print(
        f"Classes: {classes}; train={len(train_examples)}, "
        f"valid={len(valid_examples)}, test={len(test_examples)}; device={device}"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()

        loss_total = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(labels)

        scheduler.step()
        valid_metrics = evaluate(model, valid_loader, criterion, device)
        print(
            f"epoch {epoch:02d}: train_loss={loss_total / len(train_examples):.4f}, "
            f"valid_accuracy={valid_metrics[1]:.3f}, "
            f"valid_loss={valid_metrics[0]:.4f}"
        )

        if valid_metrics[0] < best_valid_loss:
            best_valid_loss = valid_metrics[0]
            epochs_without_improvement = 0
            torch.save(
                {
                    "backbone": args.backbone,
                    "classes": classes,
                    "crop": crop,
                    "state_dict": model.state_dict(),
                },
                weights_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping: validation loss stopped improving")
                break

    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    print_metrics(
        "Best validation",
        evaluate(model, valid_loader, criterion, device),
        classes,
    )
    print_metrics("Held-out test", evaluate(model, test_loader, criterion, device), classes)
    print(f"Saved model: {weights_path}")


if __name__ == "__main__":
    main()
