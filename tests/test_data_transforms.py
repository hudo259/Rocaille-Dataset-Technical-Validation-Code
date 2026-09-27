"""
NOTE: This was written with the help of Claude Opus 5
"""
from __future__ import annotations

import torch
from torchvision import tv_tensors

from augmentations.custom import ForegroundAwareRandomCrop
from augmentations.rocaille import (
    build_ddpm_train_transform,
    build_eval_transform,
    build_segmentation_train_transform,
)


def synthetic_pair(height: int = 1600, width: int = 1800):
    image = tv_tensors.Image(
        torch.randint(0, 256, (3, height, width), dtype=torch.uint8)
    )
    mask = torch.zeros((height, width), dtype=torch.uint8)
    mask[height // 3 : height // 3 + 180, width // 3 : width // 3 + 220] = 1
    mask[2 * height // 3 : 2 * height // 3 + 90,
         2 * width // 3 : 2 * width // 3 + 120] = 2
    return image, tv_tensors.Mask(mask)


def main():
    torch.manual_seed(123)
    image, mask = synthetic_pair()

    # The project-specific crop must actually retain foreground when forced.
    fg_crop = ForegroundAwareRandomCrop(1024, foreground_probability=1.0)
    for _ in range(10):
        _, cropped_mask = fg_crop(image, mask)
        assert cropped_mask.shape == (1024, 1024)
        assert bool((cropped_mask > 0).any())

    seg = build_segmentation_train_transform(patch_size=1024)
    x, y = seg(image, mask)
    assert x.shape == (3, 1024, 1024)
    assert x.dtype == torch.float32
    assert y.shape == (1024, 1024)
    assert y.dtype == torch.uint8
    assert set(torch.unique(y).tolist()).issubset({0, 1, 2})
    assert torch.isfinite(x).all()

    ddpm = build_ddpm_train_transform(patch_size=512)
    xd = ddpm(image)
    assert xd.shape == (3, 512, 512)
    assert xd.dtype == torch.float32
    assert torch.isfinite(xd).all()

    evaluation = build_eval_transform()
    xe, ye = evaluation(image, mask)
    assert xe.shape == image.shape
    assert xe.dtype == torch.float32
    assert ye.shape == mask.shape
    assert ye.dtype == torch.uint8
    assert set(torch.unique(ye).tolist()) == {0, 1, 2}

    print("torchvision v2 Rocaille transform contracts: OK")


if __name__ == "__main__":
    main()
