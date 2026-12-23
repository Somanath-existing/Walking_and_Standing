"""Train a separate Keras MobileNetV2 on YOLO-detected person crops."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import Image, ImageOps

from person_classifier_common import crop_box, largest_person_box, load_person_detector
from train_person_classifier import EXPECTED_CLASSES, load_split

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "dataset_voc_filtered"
CROP_DATA = ROOT / "dataset_voc_yolo_crops"
MODEL_DIR = ROOT / "model"
IMAGE_SIZE = (160, 160)


class BestValidationWeights(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.best_loss = float("inf")
        self.best_weights = None

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        val_loss = logs.get("val_loss")
        if val_loss is not None and val_loss < self.best_loss:
            self.best_loss = float(val_loss)
            self.best_weights = self.model.get_weights()


def prepare_crops(data_dir: Path, crop_dir: Path) -> None:
    if crop_dir.exists():
        raise FileExistsError(
            f"Crop dataset already exists: {crop_dir}. "
            "Choose a new --crop-dir; existing data is never overwritten."
        )

    splits = {}
    for split in ("train", "valid", "test"):
        classes, examples = load_split(data_dir, split)
        if classes != EXPECTED_CLASSES:
            raise ValueError(f"Expected {EXPECTED_CLASSES}; found {classes}")
        splits[split] = (classes, examples)

    crop_dir.mkdir(parents=True)
    detector = load_person_detector()
    total = 0
    missed = 0
    for split in ("train", "valid", "test"):
        classes, examples = splits[split]

        for index, (source_path, label, _) in enumerate(examples, start=1):
            with Image.open(source_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            box = largest_person_box(detector, image)
            if box is None:
                cropped = image
                missed += 1
            else:
                cropped = crop_box(image, box)

            class_name = classes[label]
            output_dir = crop_dir / split / class_name
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"{source_path.stem}.jpg"
            cropped.save(output_path, quality=95)
            total += 1
            if index % 50 == 0 or index == len(examples):
                print(f"{split}: prepared {index}/{len(examples)} images")

    print(f"Prepared {total} images with YOLO crops in {crop_dir}")
    if missed:
        print(f"No person detected in {missed} images; saved those full images")


def validate_crop_dataset(crop_dir: Path) -> None:
    for split in ("train", "valid", "test"):
        split_dir = crop_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing prepared crop split: {split_dir}")
        for class_name in EXPECTED_CLASSES:
            class_dir = split_dir / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing prepared crop class: {class_dir}")
            if not any(path.is_file() for path in class_dir.rglob("*")):
                raise ValueError(f"No prepared images found in {class_dir}")


def load_split_dataset(directory: Path, class_names: list[str], batch_size: int):
    dataset = tf.keras.utils.image_dataset_from_directory(
        directory,
        class_names=class_names,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="binary",
    )
    return dataset.cache().prefetch(tf.data.AUTOTUNE)


def build_model():
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.15),
            tf.keras.layers.RandomBrightness(0.15),
        ],
        name="augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=IMAGE_SIZE + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=IMAGE_SIZE + (3,))
    x = augmentation(inputs)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    return tf.keras.Model(inputs, outputs), base_model


def combine_histories(*histories):
    combined = {}
    for key in ("accuracy", "val_accuracy", "loss", "val_loss"):
        combined[key] = [
            value
            for history in histories
            for value in history.history.get(key, [])
        ]
    return combined


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--crop-dir", type=Path, default=CROP_DATA)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs-head", type=int, default=15)
    parser.add_argument("--epochs-fine-tune", type=int, default=10)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument(
        "--head-only",
        action="store_true",
        help="Keep the pretrained MobileNetV2 base frozen and train only its head",
    )
    parser.add_argument(
        "--reuse-crops",
        action="store_true",
        help="Reuse an existing YOLO-cropped dataset instead of creating it",
    )
    args = parser.parse_args()
    if min(args.batch_size, args.epochs_head, args.epochs_fine_tune, args.patience) < 1:
        parser.error("batch-size, epoch counts, and patience must be positive")

    if args.reuse_crops:
        validate_crop_dataset(args.crop_dir)
        print(f"Reusing prepared YOLO crops from {args.crop_dir}")
    else:
        prepare_crops(args.data, args.crop_dir)

    train_ds = load_split_dataset(args.crop_dir / "train", EXPECTED_CLASSES, args.batch_size)
    val_ds = load_split_dataset(args.crop_dir / "valid", EXPECTED_CLASSES, args.batch_size)
    test_ds = load_split_dataset(args.crop_dir / "test", EXPECTED_CLASSES, args.batch_size)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "yolo_crops_head_only" if args.head_only else "yolo_crops"
    labels_path = MODEL_DIR / f"labels_{suffix}.txt"
    labels_path.write_text("\n".join(EXPECTED_CLASSES), encoding="utf-8")

    model, base_model = build_model()
    model.summary()
    best_weights = BestValidationWeights()
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=args.patience,
        restore_best_weights=False,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    print("\n=== Phase 1: train classifier head ===")
    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_head,
        callbacks=[best_weights, early_stopping],
    )

    history_fine_tune = None
    if not args.head_only:
        print("\n=== Phase 2: fine-tune MobileNetV2 ===")
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=False,
        )
        history_fine_tune = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs_fine_tune,
            callbacks=[best_weights, early_stopping],
        )

    if best_weights.best_weights is None:
        raise RuntimeError("Training completed without a validation checkpoint")
    model.set_weights(best_weights.best_weights)

    final_model_path = MODEL_DIR / f"activity_classifier_{suffix}.keras"
    model.save(final_model_path)
    print(f"Saved separate YOLO-cropped model to {final_model_path}")
    print(f"Saved separate class labels to {labels_path}")

    val_loss, val_accuracy = model.evaluate(val_ds, verbose=0)
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    print(
        f"Best validation accuracy: {val_accuracy * 100:.2f}% "
        f"| loss: {val_loss:.4f}"
    )
    print(f"Held-out test accuracy: {test_accuracy * 100:.2f}% | loss: {test_loss:.4f}")

    histories = [history_head]
    if history_fine_tune is not None:
        histories.append(history_fine_tune)
    history = combine_histories(*histories)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history["accuracy"], label="train acc")
    plt.plot(history["val_accuracy"], label="validation acc")
    plt.legend()
    plt.title(f"YOLO-cropped MobileNetV2 ({'head only' if args.head_only else 'fine-tuned'}) accuracy")
    plt.xlabel("epoch")
    plt.subplot(1, 2, 2)
    plt.plot(history["loss"], label="train loss")
    plt.plot(history["val_loss"], label="validation loss")
    plt.legend()
    plt.title(f"YOLO-cropped MobileNetV2 ({'head only' if args.head_only else 'fine-tuned'}) loss")
    plt.xlabel("epoch")
    plt.tight_layout()
    curves_path = MODEL_DIR / f"training_curves_{suffix}.png"
    plt.savefig(curves_path)
    print(f"Saved training curves to {curves_path}")


if __name__ == "__main__":
    main()
