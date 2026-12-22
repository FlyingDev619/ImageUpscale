from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageFile
from torch.utils.data import Dataset
import torch


ImageFile.LOAD_TRUNCATED_IMAGES = True
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


class RandomPatchDataset(Dataset):
    """Make aligned low-/high-resolution patches from high-resolution images."""

    def __init__(
        self,
        root: str | Path,
        patch_size: int = 256,
        scale: int = 4,
        patches_per_image: int = 16,
        num_images: int | None = None,
        seed: int = 42,
    ) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Training image folder does not exist: {self.root}")
        if scale <= 0 or patch_size <= 0 or patch_size % scale:
            raise ValueError("patch_size and scale must be positive, with patch_size divisible by scale")
        if patches_per_image <= 0:
            raise ValueError("patches_per_image must be positive")
        if num_images is not None and num_images < 1:
            raise ValueError("num_images must be positive")

        self.patch_size = patch_size
        self.scale = scale
        self.patches_per_image = patches_per_image
        self.paths: list[Path] = []
        for path in sorted(self.root.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                try:
                    with Image.open(path) as image:
                        if image.width >= patch_size and image.height >= patch_size:
                            self.paths.append(path)
                except (OSError, ValueError):
                    continue
        if not self.paths:
            raise ValueError(
                f"No readable images at least {patch_size}x{patch_size} found in {self.root}"
            )
        self.available_image_count = len(self.paths)
        if num_images is not None:
            if num_images > self.available_image_count:
                raise ValueError(
                    f"Requested {num_images} images, but only {self.available_image_count} "
                    f"readable images are at least {patch_size}x{patch_size}"
                )
            self.paths = sorted(random.Random(seed).sample(self.paths, num_images))

    def __len__(self) -> int:
        return len(self.paths) * self.patches_per_image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.paths[index // self.patches_per_image]
        with Image.open(path) as image:
            image = image.convert("RGB")
            left = random.randint(0, image.width - self.patch_size)
            top = random.randint(0, image.height - self.patch_size)
            high = image.crop((left, top, left + self.patch_size, top + self.patch_size))

        if random.random() < 0.5:
            high = high.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            high = high.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if random.random() < 0.5:
            high = high.transpose(Image.Transpose.ROTATE_90)

        low_size = self.patch_size // self.scale
        low = high.resize(
            (low_size, low_size),
            resample=Image.Resampling.BICUBIC,
        )
        high_tensor = torch.from_numpy(np.array(high, dtype=np.float32, copy=True))
        low_tensor = torch.from_numpy(np.array(low, dtype=np.float32, copy=True))
        high_tensor = high_tensor.permute(2, 0, 1).div_(255.0)
        low_tensor = low_tensor.permute(2, 0, 1).div_(255.0)
        return low_tensor, high_tensor
