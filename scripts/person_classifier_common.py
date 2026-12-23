"""Shared model and person-cropping helpers for the PyTorch video pipeline."""

from typing import Optional

import timm
import torch
from PIL import Image

BACKBONES = {
    "dinov3": "convnext_tiny.dinov3_lvd1689m",
    "mobilenetv2": "mobilenetv2_100.ra_in1k",
}

PersonBox = tuple[float, float, float, float]


def build_model(backbone: str, num_classes: int, pretrained: bool = True):
    """Create a pretrained timm backbone with only its classifier trainable."""
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}; choose from {sorted(BACKBONES)}")

    model = timm.create_model(
        BACKBONES[backbone], pretrained=pretrained, num_classes=num_classes
    )
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.get_classifier().parameters():
        parameter.requires_grad = True
    return model


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_person_detector():
    """Load Ultralytics' COCO model, which detects people as class 0."""
    from ultralytics import YOLO

    return YOLO("yolo11n.pt")


def largest_person_box(detector, image: Image.Image) -> Optional[PersonBox]:
    result = detector.predict(
        source=image, classes=[0], conf=0.35, verbose=False
    )[0]
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None

    coordinates = boxes.xyxy.detach().cpu()
    areas = (coordinates[:, 2] - coordinates[:, 0]) * (
        coordinates[:, 3] - coordinates[:, 1]
    )
    index = int(areas.argmax().item())
    return tuple(float(value) for value in coordinates[index].tolist())


def crop_box(
    image: Image.Image, box: PersonBox, padding: float = 0.10
) -> Image.Image:
    """Crop a person box with a small margin, clamped to image bounds."""
    x1, y1, x2, y2 = box
    pad_x = max(0.0, x2 - x1) * padding
    pad_y = max(0.0, y2 - y1) * padding
    left = max(0, int(x1 - pad_x))
    top = max(0, int(y1 - pad_y))
    right = min(image.width, int(x2 + pad_x))
    bottom = min(image.height, int(y2 + pad_y))

    if right <= left or bottom <= top:
        return image
    return image.crop((left, top, right, bottom))
