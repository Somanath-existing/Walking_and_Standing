"""InceptionV3 model and transforms for the independent YOLO pipeline."""

import torch
from torchvision import models, transforms
from torchvision.models import Inception_V3_Weights

IMAGE_SIZE = 299
WEIGHTS = Inception_V3_Weights.IMAGENET1K_V1


def build_model(
    num_classes: int, pretrained: bool = True
) -> models.Inception3:
    if pretrained:
        model = models.inception_v3(weights=WEIGHTS)
        model.AuxLogits = None
        model.aux_logits = False
    else:
        model = models.inception_v3(
            weights=None,
            aux_logits=False,
            num_classes=num_classes,
            transform_input=True,
            init_weights=False,
        )

    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    return model


def make_transform(training: bool = False):
    preset = WEIGHTS.transforms()
    operations = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if training:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(
                    brightness=0.15, contrast=0.15, saturation=0.15
                ),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=preset.mean, std=preset.std),
        ]
    )
    return transforms.Compose(operations)
