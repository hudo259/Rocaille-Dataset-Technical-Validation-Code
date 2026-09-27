from __future__ import annotations

import torch
from torchvision import tv_tensors
from torchvision.transforms import InterpolationMode
from torchvision.transforms import v2

from .custom import ForegroundAwareRandomCrop, RandomRelativeScale

# We use ImageNet mean and std to normalize images because
# (i) We use ImageNet-initialized weights for our models as one of the 
# initial conditions and
# (ii) they are commonly used throughout segmentation datasets, and
# (iii) using the values for every condition (random, ddpm, imagenet) makes
# the results more comparable
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SEGMENTATION_AUGMENTATION_DEFAULTS = {
    "scale_range": (0.8, 1.25),
    "foreground_probability": 0.75,
    "horizontal_flip_probability": 0.5,
    "rotation_degrees": 7.5,
    "rotation_probability": 0.5,
    "brightness_contrast_probability": 0.25,
    "brightness": 0.10,
    "contrast": 0.10,
}

DDPM_AUGMENTATION_DEFAULTS = {
    "scale_range": (0.8, 1.25),
    "horizontal_flip_probability": 0.5,
}


def _normalization() -> list[torch.nn.Module]:
    # ToDtype scales Image uint8 -> float32 [0,1], while tv_tensors.Mask is left
    # untouched. Normalize also dispatches only to the image.
    return [
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]


def build_segmentation_train_transform(
    *,
    patch_size: int = 1024,
    scale_range: tuple[float, float] = (0.8, 1.25),
    foreground_probability: float = 0.75,
    horizontal_flip_probability: float = 0.5,
    rotation_degrees: float = 7.5,
    rotation_probability: float = 0.5,
    brightness_contrast_probability: float = 0.25,
    brightness: float = 0.10,
    contrast: float = 0.10,
) -> v2.Compose:
    """
    Training transform for the exhaustively annotated 3-class task.
    
    NOTE: that the augmentations are by no means optimized to provide
    optimal training results. They should be interpreted as a sensible baseline
    instead.
    """

    image_mask_fill = {tv_tensors.Image: 255, tv_tensors.Mask: 0}
    return v2.Compose(
        [
            # Deterministic preprocessing, not augmentation. Three channels are
            # retained for compatibility with standard RGB-pretrained backbones.
            v2.Grayscale(num_output_channels=3),
            RandomRelativeScale(scale=scale_range),
            ForegroundAwareRandomCrop(
                patch_size,
                foreground_probability=foreground_probability,
                foreground_classes=(1, 2),
                image_fill=255,
                mask_fill=0,
            ),
            v2.RandomHorizontalFlip(p=horizontal_flip_probability),
            v2.RandomApply(
                [
                    v2.RandomRotation(
                        degrees=rotation_degrees,
                        interpolation=InterpolationMode.BILINEAR,
                        fill=image_mask_fill,
                    )
                ],
                p=rotation_probability,
            ),
            v2.RandomApply(
                [v2.ColorJitter(brightness=brightness, contrast=contrast)],
                p=brightness_contrast_probability,
            ),
            *_normalization(),
        ]
    )


def build_ddpm_train_transform(
    *,
    patch_size: int = 1024,
    scale_range: tuple[float, float] = (0.8, 1.25),
    horizontal_flip_probability: float = 0.5,
) -> v2.Compose:
    """Image-only augmentation for DDPM encoder pre-training.

    The deterministic grayscale/RGB/ImageNet-normalization preprocessing is the
    same as for downstream segmentation. No CutMix, grid distortion, CLAHE,
    extra noise, rotation, or photometric jitter is used.

    NOTE: that the augmentations are by no means optimized to provide
    optimal training results. They should be interpreted as a sensible baseline
    instead.
    """

    return v2.Compose(
        [
            v2.Grayscale(num_output_channels=3),
            RandomRelativeScale(scale=scale_range),
            v2.RandomCrop(patch_size, pad_if_needed=True, fill=255),
            v2.RandomHorizontalFlip(p=horizontal_flip_probability),
            *_normalization(),
        ]
    )


def build_eval_transform() -> v2.Compose:
    """Deterministic preprocessing for full-sheet validation/test inference."""

    return v2.Compose(
        [
            v2.Grayscale(num_output_channels=3),
            *_normalization(),
        ]
    )
