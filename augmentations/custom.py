from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torchvision import tv_tensors
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import functional as F


def _pack(outputs: list[object]):
    return outputs[0] if len(outputs) == 1 else tuple(outputs)


def _spatial_size(inputs: Sequence[object]) -> tuple[int, int]:
    """Return the spatial size of a tv_tensor."""
    for value in inputs:
        if isinstance(value, (tv_tensors.Image, tv_tensors.Mask)):
            return int(value.shape[-2]), int(value.shape[-1])
    raise TypeError("expected at least one tv_tensors.Image or tv_tensors.Mask input")


class RandomRelativeScale(nn.Module):
    """Isotropically resize an image and any paired mask by a sampled factor.

    This intentionally uses relative scale rather than torchvision's
    target-size ScaleJitter:

        H' = round(scale * H), W' = round(scale * W)

    Images use bilinear interpolation. Categorical masks use nearest-neighbour
    interpolation. The same sampled scale is applied to every spatial input.
    """

    def __init__(self, scale: tuple[float, float] = (0.8, 1.25)):
        super().__init__()
        lo, hi = float(scale[0]), float(scale[1])
        if not (0 < lo <= hi):
            raise ValueError(f"invalid scale range {scale}")
        self.scale = (lo, hi)

    def forward(self, *inputs):
        h, w = _spatial_size(inputs)
        lo, hi = self.scale
        factor = lo + (hi - lo) * float(torch.rand(()))
        new_size = [max(1, round(h * factor)), max(1, round(w * factor))]

        outputs: list[object] = []
        for value in inputs:
            if isinstance(value, tv_tensors.Mask):
                outputs.append(
                    F.resize(
                        value,
                        new_size,
                        interpolation=InterpolationMode.NEAREST_EXACT,
                        antialias=False,
                    )
                )
            elif isinstance(value, tv_tensors.Image):
                outputs.append(
                    F.resize(
                        value,
                        new_size,
                        interpolation=InterpolationMode.BILINEAR,
                        antialias=True,
                    )
                )
            else:
                outputs.append(value)
        return _pack(outputs)


class ForegroundAwareRandomCrop(nn.Module):
    """Random crop that usually contains a labelled foreground pixel.

    With foreground_probability probability, one pixel from the union of
    foreground_classes is selected and a uniformly random valid crop that
    contains that pixel is sampled. Otherwise the crop origin is sampled
    uniformly over the complete image. Fallback to uniform sampling, if no
    foreground exists

    Inputs smaller than the requested crop are padded symmetrically first.
    Images receive white padding and masks receive class-0 padding.
    """

    def __init__(
        self,
        size: int | tuple[int, int],
        *,
        foreground_probability: float = 0.75,
        foreground_classes: tuple[int, ...] = (1, 2),
        image_fill: int = 255,
        mask_fill: int = 0,
    ):
        super().__init__()
        if isinstance(size, int):
            size = (size, size)

        self.size = (int(size[0]), int(size[1]))
        if self.size[0] <= 0 or self.size[1] <= 0:
            raise ValueError(f"invalid crop size {self.size}")
        if not (0.0 <= foreground_probability <= 1.0):
            raise ValueError("foreground_probability must be in [0,1]")
        if not foreground_classes:
            raise ValueError("foreground_classes must not be empty")

        self.foreground_probability = float(foreground_probability)
        self.foreground_classes = tuple(int(c) for c in foreground_classes)
        self.image_fill = int(image_fill)
        self.mask_fill = int(mask_fill)

    def _pad_to_minimum(self, inputs: Sequence[object]) -> list[object]:
        h, w = _spatial_size(inputs)
        crop_h, crop_w = self.size
        pad_h = max(0, crop_h - h)
        pad_w = max(0, crop_w - w)
        if pad_h == 0 and pad_w == 0:
            return list(inputs)

        left = pad_w // 2
        right = pad_w - left
        top = pad_h // 2
        bottom = pad_h - top
        padding = [left, top, right, bottom]

        outputs: list[object] = []
        for value in inputs:
            if isinstance(value, tv_tensors.Mask):
                outputs.append(F.pad(value, padding, fill=self.mask_fill))
            elif isinstance(value, tv_tensors.Image):
                outputs.append(F.pad(value, padding, fill=self.image_fill))
            else:
                outputs.append(value)
        return outputs

    @staticmethod
    def _randint_inclusive(low: int, high: int) -> int:
        """Returns a random int but is inclusive, i.e. rand in {low, ..., high}"""
        if high < low:
            raise ValueError(f"invalid integer range [{low}, {high}]")
        if high == low:
            return low
        return int(torch.randint(low, high + 1, ()).item())

    def _uniform_origin(self, h: int, w: int) -> tuple[int, int]:
        """Returns a tuple with top left pixel coords of a random crop position, sampled uniformly""" 
        crop_h, crop_w = self.size
        top = self._randint_inclusive(0, h - crop_h)
        left = self._randint_inclusive(0, w - crop_w)
        return top, left

    def _foreground_origin(self, mask: tv_tensors.Mask, h: int, w: int) -> tuple[int, int] | None:
        """
        Returns a tuple with top left pixel coords of a randomly sampled crop, that is guaranteed to have
        foreground classes in it, if they exist in the image. If there are no foreground classes present in
        the image, it returns None
        """
        # Get the foreground classes from the mask
        foreground = torch.zeros_like(mask, dtype=torch.bool)
        for _cls in self.foreground_classes:
            foreground |= mask == _cls

        coords = torch.nonzero(foreground, as_tuple=False)
        if coords.numel() == 0:
            return None

        pick = int(torch.randint(0, coords.shape[0], ()).item())
        y, x = (int(v) for v in coords[pick, -2:].tolist())
        crop_h, crop_w = self.size

        top_lo = max(0, y - crop_h + 1)
        top_hi = min(y, h - crop_h)
        left_lo = max(0, x - crop_w + 1)
        left_hi = min(x, w - crop_w)

        top = self._randint_inclusive(top_lo, top_hi)
        left = self._randint_inclusive(left_lo, left_hi)
        return top, left

    def forward(self, *inputs):
        padded = self._pad_to_minimum(inputs)
        h, w = _spatial_size(padded)
        mask = next((v for v in padded if isinstance(v, tv_tensors.Mask)), None)

        # If _foreground_origin returns None (which is the case if the mask either doesn't exist or
        # if the mask doesn't contain any foreground classes, we fall back to just randomly cropping the
        # image
        origin = None
        if mask is not None and float(torch.rand(())) < self.foreground_probability:
            origin = self._foreground_origin(mask, h, w)
        if origin is None:
            origin = self._uniform_origin(h, w)
        top, left = origin
        crop_h, crop_w = self.size

        outputs: list[object] = []
        for value in padded:
            if isinstance(value, (tv_tensors.Image, tv_tensors.Mask)):
                outputs.append(F.crop(value, top, left, crop_h, crop_w))
            else:
                outputs.append(value)

        return _pack(outputs)
