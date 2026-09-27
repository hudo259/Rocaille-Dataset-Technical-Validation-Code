from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as F


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def read_split(path: str | Path) -> list[str]:
    """
    Reads the split file containing a line-by-line list of image names belonging to the split.
    Returns the names as list of strings

    NOTE: Lines in the split files that begin with '#' are interpreted as comments and ignored here.
    """
    entries = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            entries.append(line)

    if not entries:
        raise ValueError(f"split is empty: {path}")
    if len(entries) != len(set(entries)):
        raise ValueError(f"split contains duplicate entries: {path}")
    return entries


def _index_directory(directory: str | Path) -> dict[str, Path]:
    """
    Scans the image directory and returns a dict of image name-path mappings
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(directory)

    index: dict[str, Path] = {}
    for p in directory.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            if p.stem in index:
                raise RuntimeError(
                    f"duplicate stem {p.stem!r} in {directory}: {index[p.stem]} and {p}"
                )
            index[p.stem] = p

    return index


def resolve_entries(split: str | Path, directory: str | Path, *, suffix: str = "") -> list[Path]:
    """
    Returns a list of image paths present in the given directory that belong to the given split
    """
    directory = Path(directory)
    index = _index_directory(directory)
    result = []

    for entry in read_split(split):
        candidate = directory / entry
        if candidate.is_file():
            result.append(candidate)
            continue

        stem = Path(entry).stem + suffix
        if stem not in index:
            raise FileNotFoundError(
                f"could not resolve split entry {entry!r} (stem {stem!r}) in {directory}"
            )
        result.append(index[stem])

    return result


def pair_segmentation_paths(
    split: str | Path,
    image_dir: str | Path,
    mask_dir: str | Path,
    *,
    mask_suffix: str = "",
) -> list[tuple[Path, Path, str]]:
    """
        returns a 3-tuple of (image path, mask path, image name)
    """

    entries = read_split(split)
    images = resolve_entries(split, image_dir)
    mask_index = _index_directory(mask_dir)

    pairs = []
    for entry, image in zip(entries, images):
        stem = Path(entry).stem + mask_suffix
        if stem not in mask_index:
            raise FileNotFoundError(f"mask for {entry!r} not found in {mask_dir}")

        pairs.append((image, mask_index[stem], entry))

    return pairs


def _load_image(path: Path) -> tv_tensors.Image:
    # Decoding/canonical channel handling belongs to I/O. All grayscale,
    # geometry, photometric augmentation, float conversion and normalization are
    # deliberately delegated to the transform pipeline.
    with Image.open(path) as im:
        image = F.to_image(im.convert("RGB"))
    return image


def _load_mask(path: Path) -> tv_tensors.Mask:
    with Image.open(path) as im:
        array = np.array(im.convert("L"), dtype=np.uint8, copy=True)

    mask = tv_tensors.Mask(torch.from_numpy(array))
    unique = set(torch.unique(mask).tolist())
    if not unique.issubset({0, 1, 2}):
        raise ValueError(f"mask {path} contains values {sorted(unique)}; expected subset of {{0,1,2}}")

    return mask


class RocailleSegmentationDataset(Dataset):
    """File-I/O wrapper for the exhaustive three-class masks.

    Augmentation and preprocessing are injected through transform. The
    dataset itself contains no random crop, flip, rotation, scale, color, or
    normalization stuff.
    """

    def __init__(
        self,
        *,
        image_dir: str | Path,
        mask_dir: str | Path,
        split: str | Path,
        mask_suffix: str = "",
        transform: Callable | None = None):
        self.pairs = pair_segmentation_paths(
            split, image_dir, mask_dir, mask_suffix=mask_suffix
        )

        # check if each pair has same image dimensions
        print("Sanity check if image-mask pairs have same spatial dimensionality... ", end = '')
        for image_path, mask_path in self.pairs:
            image = _load_image(image_path)
            mask = _load_mask(mask_path)

            if image.shape[1] != mask.shape[0] or image.shape[2] != mask.shape[1]:
                raise ValueError(
                    "mismatch of image and corresponding mask resolutions: "
                    f"image {image_path} has HxW={tuple(image.shape[-2:])}, "
                    f"mask {mask_path} has HxW={tuple(mask.shape[-2:])}"
                )
        print("OK")

        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index: int):
        image_path, mask_path = self.pairs[index]
        image = _load_image(image_path)
        mask = _load_mask(mask_path)

        if self.transform is not None:
            image, mask = self.transform(image, mask)

        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError(f"expected transformed 3-channel image, got {tuple(image.shape)}")
        if image.dtype != torch.float32:
            raise TypeError(
                f"expected transformed image dtype float32, got {image.dtype}. "
                "Did you forget ToDtype/normalization in the transform?"
            )

        # CrossEntropyLoss requires int64 class-index targets. Keep masks uint8
        # through the transform pipeline, then convert only at the dataset edge.
        y = mask.to(dtype=torch.int64).as_subclass(torch.Tensor)
        unique = set(torch.unique(y).tolist())
        if not unique.issubset({0, 1, 2}):
            raise ValueError(f"mask {mask_path} contains values {sorted(unique)} after transform")

        x = image.as_subclass(torch.Tensor)
        return x, y, image_path.stem


class RocailleDDPMDataset(Dataset):
    """Image-only DDPM pre-training dataset.

    All stochastic augmentation and deterministic normalization are supplied by
    transform so the DDPM and segmentation pipelines can share the same
    downstream input representation.
    """

    def __init__(
        self,
        *,
        image_dir: str | Path,
        split: str | Path,
        transform: Callable | None = None):

        self.paths = resolve_entries(split, image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        image = _load_image(path)

        if self.transform is not None:
            image = self.transform(image)
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError(f"expected transformed 3-channel image, got {tuple(image.shape)}")
        if image.dtype != torch.float32:
            raise TypeError(
                f"expected transformed image dtype float32, got {image.dtype}. "
                "Have you applied ToDtype/normalization in the transform?")

        return image.as_subclass(torch.Tensor), path.stem


def load_full_sheet(
    image_path: Path,
    mask_path: Path,
    *,
    transform: Callable | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Load one exhaustive sheet-mask pair for deterministic evaluation.

    The full mask remains uint8 on CPU to avoid the 8x memory overhead of an
    int64 full-resolution target. ConfusionMatrix.update casts only when it
    actually aggregates the prediction.
    """

    image = _load_image(image_path)
    mask = _load_mask(mask_path)
    if transform is not None:
        image, mask = transform(image, mask)

    if image.dtype != torch.float32:
        raise TypeError("evaluation transform must return a float32 image")

    return image.as_subclass(torch.Tensor), mask.as_subclass(torch.Tensor)
