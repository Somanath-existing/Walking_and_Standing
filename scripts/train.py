"""
train.py
--------
Trains a binary image classifier: Standing vs Walking.

Why this approach, given ~100 images/class (small data) and a tight deadline:
  - Transfer learning on MobileNetV2 (pretrained on ImageNet). We freeze the
    convolutional base and train only a small classification head. This needs
    far fewer images and far less time than training from scratch, and still
    gets strong accuracy on a simple 2-class task.
  - Heavy data augmentation (flip, rotate, zoom, brightness) compensates for
    the small dataset and reduces overfitting.

Expected folder structure:
    dataset_voc_filtered/
        train/{standing,walking}/
        valid/{standing,walking}/
        test/{standing,walking}/

Run:
    python scripts/train.py

Outputs:
    model/activity_classifier.keras        (final Keras model)
    model/labels.txt                     (class index -> name mapping)
    model/training_curves.png            (accuracy/loss plots)
"""
import os
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
IMG_SIZE = (160, 160)   # MobileNetV2 default-friendly size, light & fast
BATCH_SIZE = 8          # small batch size suits a small dataset
EPOCHS_HEAD = 15        # phase 1: train classifier head only
EPOCHS_FINE_TUNE = 10   # phase 2: unfreeze top layers, fine-tune at low LR
DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset_voc_filtered")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "valid")
TEST_DIR = os.path.join(DATASET_DIR, "test")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load the provided train, validation, and test splits
# ---------------------------------------------------------------------------
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
)
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
)

class_names = train_ds.class_names  # e.g. ['standing', 'walking']
if val_ds.class_names != class_names or test_ds.class_names != class_names:
    raise ValueError("Train, validation, and test folders must have matching class names")
print("Classes (0/1):", class_names)
with open(os.path.join(MODEL_DIR, "labels.txt"), "w") as f:
    f.write("\n".join(class_names))

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ---------------------------------------------------------------------------
# 2. Data augmentation for the small training set
# ---------------------------------------------------------------------------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.15),
    layers.RandomBrightness(0.15),
], name="augmentation")

# ---------------------------------------------------------------------------
# 3. Build model: MobileNetV2 base (frozen) + small custom head
# ---------------------------------------------------------------------------

base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False  # freeze for phase 1

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)  # [0, 255] -> [-1, 1]
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(64, activation="relu")(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)  # binary: standing vs walking

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
model.summary()

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint(
        os.path.join(MODEL_DIR, "best_model.keras"), monitor="val_accuracy", save_best_only=True
    ),
]

# ---------------------------------------------------------------------------
# 4. Phase 1: train the head only
# ---------------------------------------------------------------------------
print("\n=== Phase 1: training classifier head (base frozen) ===")
history1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD, callbacks=callbacks)

# ---------------------------------------------------------------------------
# 5. Phase 2: fine-tune the top layers of the base model at a low LR
# ---------------------------------------------------------------------------
print("\n=== Phase 2: fine-tuning top layers of MobileNetV2 ===")
base_model.trainable = True
# Freeze all but the last ~30 layers to avoid overfitting on a tiny dataset
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),  # much lower LR for fine-tuning
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

history2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE_TUNE, callbacks=callbacks)

# ---------------------------------------------------------------------------
# 6. Save final model
# ---------------------------------------------------------------------------
final_path = os.path.join(MODEL_DIR, "activity_classifier.keras")
model.save(final_path)
print(f"\nSaved final model to {final_path}")

# ---------------------------------------------------------------------------
# 7. Plot training curves (useful for your report/demo)
# ---------------------------------------------------------------------------
def combine(hist_a, hist_b, key):
    return hist_a.history.get(key, []) + hist_b.history.get(key, [])

acc = combine(history1, history2, "accuracy")
val_acc = combine(history1, history2, "val_accuracy")
loss = combine(history1, history2, "loss")
val_loss = combine(history1, history2, "val_loss")

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(acc, label="train acc")
plt.plot(val_acc, label="val acc")
plt.axvline(x=len(history1.history["accuracy"]) - 1, color="gray", linestyle="--", label="fine-tune start")
plt.legend(); plt.title("Accuracy"); plt.xlabel("epoch")

plt.subplot(1, 2, 2)
plt.plot(loss, label="train loss")
plt.plot(val_loss, label="val loss")
plt.axvline(x=len(history1.history["loss"]) - 1, color="gray", linestyle="--")
plt.legend(); plt.title("Loss"); plt.xlabel("epoch")

plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "training_curves.png"))
print("Saved training curves plot.")

# Final validation summary
val_loss_final, val_acc_final = model.evaluate(val_ds)
print(f"\nFinal validation accuracy: {val_acc_final*100:.2f}%  |  loss: {val_loss_final:.4f}")

# Final test summary
test_loss, test_acc = model.evaluate(test_ds)
print(f"Final test accuracy: {test_acc*100:.2f}%  |  loss: {test_loss:.4f}")
