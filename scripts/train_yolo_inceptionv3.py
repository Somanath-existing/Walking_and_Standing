"""Train an ImageNet-pretrained InceptionV3 classifier on YOLO person crops."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from inceptionv3_common import build_model, make_transform
from person_classifier_common import get_device, load_person_detector
from train_person_classifier import (
    EXPECTED_CLASSES,
    ActivityDataset,
    evaluate,
    find_person_boxes,
    load_split,
    print_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "dataset_voc_filtered"
MODEL_DIR = ROOT / "model"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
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
    if classes != EXPECTED_CLASSES:
        raise ValueError(f"Expected classes {EXPECTED_CLASSES}; found {classes}")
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
    model = build_model(len(classes), pretrained=True).to(device)
    train_loader = DataLoader(
        ActivityDataset(train_examples, make_transform(training=True)),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    valid_loader = DataLoader(
        ActivityDataset(valid_examples, make_transform()),
        batch_size=args.batch_size,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        ActivityDataset(test_examples, make_transform()),
        batch_size=args.batch_size,
        pin_memory=device.type == "cuda",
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
        model.fc.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = MODEL_DIR / "person_activity_inceptionv3.pt"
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
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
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
                    "architecture": "inception_v3",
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
