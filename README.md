# Standing vs. Walking Activity Classifier

A binary image classification system that distinguishes **standing** from **walking**, comparing a full-image baseline against several person-crop pipelines. The project includes a TensorFlow/Keras MobileNetV2 baseline that classifies entire frames, and multiple YOLO-based pipelines that first detect people in a frame and then classify each detected person individually.

YOLO11n is used purely for **person detection** — it locates people in a frame but is not itself an activity classifier. All classifiers make **per-frame, per-image predictions**. The full-frame video script uses majority voting over recent frame labels; person-crop scripts average recent prediction probabilities for each tracked person. This smoothing reduces display flicker, but none of the models are trained on video sequences — they are not temporal action-recognition models.

---

## Table of Contents

- [Reproduction Workflow](#reproduction-workflow)
- [Environment Setup](#environment-setup)
- [Datasets](#datasets)
- [Baseline: TensorFlow/Keras MobileNetV2](#baseline-tensorflowkeras-mobilenetv2)
- [YOLO Person-Detection Pipelines](#yolo-person-detection-pipelines)
- [Results](#results)
- [Creating Additional Training Data](#creating-additional-training-data)

---

## Reproduction Workflow

1. Set up Python and install dependencies — see [Environment Setup](#environment-setup).
2. Download and extract the Roboflow VOC dataset — see [Datasets](#datasets).
3. Generate `dataset_voc_filtered/` using [`prepare_voc_dataset.py`](scripts/prepare_voc_dataset.py).
4. Run one or more training commands below. Each script writes its model to `model/`.
5. Run the matching inference script on a video file or webcam.

All commands below are written for Windows PowerShell and assume execution from the project root.

---

## Environment Setup

Python 3.10 is the tested environment (confirm `py -3.10` resolves in PowerShell).

```powershell
py -3.10 -m venv .venv310
.\.venv310\Scripts\python.exe -m pip install --upgrade pip
.\.venv310\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` includes TensorFlow 2.16.x, CUDA-enabled PyTorch/torchvision, OpenCV, `timm`, and `ultralytics`. An NVIDIA GPU is optional — PyTorch uses CUDA when a compatible driver is available and falls back to CPU otherwise; TensorFlow may also run on CPU. Internet access is required to download the dataset and any pretrained backbone weights not already cached.

This is not a fully locked environment: some dependencies use version ranges
rather than exact pins. Package updates, hardware, and training randomness can
affect the resulting metrics.

---

## Datasets

### Source and attribution

This project builds on the **4-activities-detection** dataset by **occupants-activity-detection**, published on [Roboflow Universe](https://universe.roboflow.com/occupants-activity-detection/4-activities-detection) and licensed under **CC BY 4.0**. The downloaded Pascal VOC archive contains 1,275 images with VOC XML annotations, originally intended for an object-detection task.

The VOC XML labels are used only to select and filter images for classification; bounding boxes from the original annotations are **not** used as classifier inputs. Person crops for the YOLO pipelines are generated separately using the pretrained YOLO11n detector. The filtered derivative retains the source attribution while restructuring labels and data layout for binary image classification.

### Dataset preparation

Download the dataset from the Roboflow page above in **Pascal VOC** format and extract the archive, preserving its original train/validation/test organization. The preprocessing script operates on an already-extracted folder — it does not download data or read a ZIP file directly.

```powershell
Expand-Archive -LiteralPath "C:\path\to\4-activities-detection-voc.zip" -DestinationPath ".\data\roboflow-voc"
```

### Filtered classification dataset

`dataset_voc_filtered/` is derived from the raw VOC archive as follows:

1. Keep only images whose annotated objects are exclusively labeled `Standing` or exclusively labeled `Walking`.
2. Exclude images labeled `Sitting`, `Exercising`, or containing a mixture of activity classes.
3. Preserve the archive's original train/validation/test split assignments.
4. Copy the retained full images into class folders named `standing` and `walking`.

This filtering is reproducible via `scripts/prepare_voc_dataset.py`, which parses the VOC XML annotations, copies matching images, and preserves split information from split-named directories or `ImageSets/Main` lists. YOLO is **not** involved in producing this dataset.

```powershell
.\.venv310\Scripts\python.exe .\scripts\prepare_voc_dataset.py --source-dir "C:\path\to\extracted-voc"
```

Set `--source-dir` to the extracted folder containing either split-named directories (`train`, `valid`/`val`, `test`) or the VOC `Annotations`, `JPEGImages`, and `ImageSets` directories. Note that some archives add an extra top-level folder after extraction.

By default, output is written to `dataset_voc_filtered/` in the project root. The script will not overwrite an existing output directory — pass `--output-dir` to choose a different destination, or back up and move the existing folder first.

**Resulting class distribution (518 images):**

| Split | Standing | Walking | Total |
|---|---:|---:|---:|
| Train | 202 | 163 | 365 |
| Validation | 62 | 40 | 102 |
| Test | 25 | 26 | 51 |
| **Total** | **289** | **229** | **518** |

> These counts correspond to the specific dataset export used for the recorded experiments. Roboflow dataset revisions may change the archive contents and, consequently, these counts.

### YOLO-cropped dataset

`dataset_voc_yolo_crops/` is generated from `dataset_voc_filtered/` using the pretrained YOLO11n person detector:

1. Run YOLO11n on each full image, requesting COCO `person` detections at a confidence threshold of 0.35.
2. Select the largest detected person and expand the bounding box by 10% on each side (bounded by image edges).
3. If no person is detected, retain the original full image rather than discarding it.
4. Save results into matching train/validation/test and class folders.

All 518 source images are represented in the crop dataset; 38 of these had no detected person and were kept as full images. PyTorch training scripts generate crops on the fly while loading images; the Keras crop-training script consumes the pre-saved crop dataset. During video inference, YOLO detects and tracks people frame-by-frame, and the classifier predicts an activity label for each detected person.

---

## Baseline: TensorFlow/Keras MobileNetV2

The original full-image classifier. It uses ImageNet-pretrained MobileNetV2 at 160×160 RGB resolution with data augmentation and a binary classification head, trained in two phases: the base is first frozen, then its last 30 layers are fine-tuned at a reduced learning rate.

**Train:**

```powershell
.\.venv310\Scripts\python.exe .\scripts\train.py
```

Reads from `dataset_voc_filtered/`, trains on the train/validation splits, evaluates on the held-out test split, and produces:

| Output | Description |
|---|---|
| `model/activity_classifier.keras` | Final model used by default for inference |
| `model/best_model.keras` | Best validation checkpoint |
| `model/labels.txt` | Class names, in model output order |
| `model/training_curves.png` | Training/validation accuracy and loss curves |

**Run inference (video file or webcam):**

```powershell
.\.venv310\Scripts\python.exe .\scripts\infer_video.py --source "C:\path\to\video.mp4"
.\.venv310\Scripts\python.exe .\scripts\infer_video.py --source 0
```

Displays a live preview; no output video is saved unless `--save` is specified. Press `q` to close the preview. This classifier labels the entire frame — it does not localize or separately label multiple people.

---

## YOLO Person-Detection Pipelines

These pipelines use `yolo11n.pt`, a pretrained YOLO11n detector for the COCO `person` class. It detects people; it is **not** the standing/walking classifier.

No separate download step is normally needed — Ultralytics automatically downloads the official weights file if it's missing when a YOLO training or inference script runs (this requires internet access). To fetch it ahead of time instead, run from the project root:

```powershell
.\.venv310\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
```

The file should then be available as `yolo11n.pt` in the project root. If automatic download fails, download the `yolo11n.pt` asset directly from the [Ultralytics assets releases](https://github.com/ultralytics/assets/releases) page and place it there manually.

These pipelines use the detector to find and track people, then classify person crops, enabling multiple independently-labeled people per frame. When no person is detected, inference displays `No person detected`. Tracking and temporal smoothing improve display stability only — the underlying classifiers remain per-frame image models.

### PyTorch/timm classifier

`train_person_classifier.py` is a shared training program for two distinct classifier architectures (it does not combine them into a single model); `--backbone` selects which one to train:

- `dinov3` (default): ConvNeXt-Tiny with DINOv3-pretrained weights
- `mobilenetv2`: timm MobileNetV2 with ImageNet-pretrained weights

Both options share the same person-cropping, data-loading, and training procedure, training only the selected model's classifier head. YOLO crops are detected on the fly while each dataset is loaded — this pipeline does not create `dataset_voc_yolo_crops/`.

```powershell
# Default: DINOv3-pretrained ConvNeXt-Tiny
.\.venv310\Scripts\python.exe .\scripts\train_person_classifier.py

# Alternative: timm MobileNetV2
.\.venv310\Scripts\python.exe .\scripts\train_person_classifier.py --backbone mobilenetv2
```

Each run saves a separate checkpoint — `model/person_activity_dinov3.pt` or `model/person_activity_mobilenetv2.pt`. Each checkpoint records which backbone it contains, so the shared inference script automatically reconstructs the matching architecture:

```powershell
.\.venv310\Scripts\python.exe .\scripts\infer_person_video.py --weights .\model\person_activity_dinov3.pt --source "C:\path\to\video.mp4"
```

Substitute `person_activity_mobilenetv2.pt` to run the MobileNetV2 checkpoint instead; use `--source 0` for the default webcam. The default smoothing window is 12 frames, adjustable with `--smooth`.

### InceptionV3 classifier

`train_yolo_inceptionv3.py` trains the final layer of an ImageNet-pretrained torchvision InceptionV3 on YOLO-cropped person images, detecting crops during data loading rather than using the saved Keras crop dataset.

```powershell
.\.venv310\Scripts\python.exe .\scripts\train_yolo_inceptionv3.py
.\.venv310\Scripts\python.exe .\scripts\infer_yolo_inceptionv3.py --source "C:\path\to\video.mp4"
```

Checkpoint: `model/person_activity_inceptionv3.pt`

### TensorFlow/Keras MobileNetV2 on YOLO crops

A second, independent instance of the Keras MobileNetV2 architecture, trained on YOLO-cropped person images rather than full frames. This does not replace the full-image baseline.

On its first run, the trainer creates `dataset_voc_yolo_crops/` using YOLO11n before training the fine-tuned model; the output crop directory must not already exist for this initial run. Image preparation retains the full image whenever YOLO finds no person.

**Create crops and train the fine-tuned model (two-stage: head training, then fine-tuning):**

```powershell
.\.venv310\Scripts\python.exe .\scripts\train_yolo_cropped_keras.py
```

**Retrain the fine-tuned model from existing crops:**

```powershell
.\.venv310\Scripts\python.exe .\scripts\train_yolo_cropped_keras.py --reuse-crops
```

**Train a separate head-only version (frozen base):**

```powershell
.\.venv310\Scripts\python.exe .\scripts\train_yolo_cropped_keras.py --head-only --reuse-crops
```

> If `dataset_voc_yolo_crops/` already exists before the first run, use either command with `--reuse-crops` to train from it rather than regenerating it.

| Variant | Model file | Labels file |
|---|---|---|
| Fine-tuned | `model/activity_classifier_yolo_crops.keras` | `model/labels_yolo_crops.txt` |
| Head-only | `model/activity_classifier_yolo_crops_head_only.keras` | `model/labels_yolo_crops_head_only.txt` |

**Run inference (fine-tuned model):**

```powershell
.\.venv310\Scripts\python.exe .\scripts\infer_yolo_cropped_keras.py --source "C:\path\to\video.mp4"
```

**Select the head-only model explicitly:**

```powershell
.\.venv310\Scripts\python.exe .\scripts\infer_yolo_cropped_keras.py --model .\model\activity_classifier_yolo_crops_head_only.keras --labels .\model\labels_yolo_crops_head_only.txt --source "C:\path\to\video.mp4"
```

Both commands display a live preview without saving output unless `--save "C:\path\to\annotated.mp4"` is specified. Press `q` to close the preview.

---

## Results

All results are evaluated on the same 51-image held-out test split. The full-image baseline classifies entire images; YOLO variants classify detected person crops, so input preprocessing differs across rows. The baseline entry reflects its latest rerun; the remaining values are recorded results from earlier experiments. Retraining may produce different scores.

| Classifier | Approach | Test Accuracy |
|---|---|---:|
| TensorFlow/Keras MobileNetV2 (baseline) | Full images; frozen base → fine-tuned | 80.39% (41/51) |
| ConvNeXt-Tiny (DINOv3-pretrained) | YOLO crops; head-only | 86.3% (44/51) |
| PyTorch/timm MobileNetV2 | YOLO crops; head-only | 51.0% (26/51) |
| PyTorch InceptionV3 | YOLO crops; final layer only | 84.3% (43/51) |
| TensorFlow/Keras MobileNetV2 (fine-tuned) | YOLO crops; head → fine-tune | **88.24%** (45/51) |
| TensorFlow/Keras MobileNetV2 (head-only) | YOLO crops; frozen base | 78.43% (40/51) |

**Notes on interpreting these results:**

- In informal video testing, the DINOv3-pretrained ConvNeXt-Tiny model was observed to produce visually better predictions than the other variants, while both Keras YOLO-crop models performed poorly on the same videos. These are qualitative observations from video review, not measured video benchmarks.
- With only 51 test images, each misclassification shifts accuracy by roughly 1.96 percentage points — these figures should be read as indicative rather than statistically precise, and retraining may produce different results.
- All reported scores measure still-image classification accuracy; they do not reflect video performance, which is additionally affected by camera angle, lighting, distance, occlusion, and motion blur not well represented in the training data.
- The classifiers predict per frame — smoothing predictions across frames improves display stability but does not make these temporal action-recognition models.

---

## Creating Additional Training Data

Two utilities support expanding the dataset with new labeled images:

```powershell
# Extract evenly spaced frames from a labeled video
.\.venv310\Scripts\python.exe .\scripts\extract_frames.py --video "C:\path\to\walking.mp4" --label walking --count 100 --dataset_dir .\dataset

# Capture labeled images directly from a webcam
.\.venv310\Scripts\python.exe .\scripts\capture_webcam.py --label standing --count 100
```

> **Note:** Both utilities write to `dataset/`, which is separate from `dataset_voc_filtered/`. Since `train.py` and the YOLO training scripts read from `dataset_voc_filtered/` by default, newly captured images will not affect training runs unless incorporated into that filtered dataset.