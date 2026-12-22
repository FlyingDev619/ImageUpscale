from pathlib import Path

import numpy as np
from PIL import Image
import torch

if __package__:
    from .model import Generator
else:
    from model import Generator


SCALE = 4
TILE_SIZE = 256
TILE_OVERLAP = 32


def load_generator(checkpoint_path: str | Path, device: torch.device) -> Generator:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("scale") != SCALE or "generator" not in checkpoint:
        raise ValueError(f"Checkpoint is not a compatible {SCALE}x generator checkpoint")

    generator = Generator().to(device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()
    return generator


def upscale_image_tiled(
    image: Image.Image,
    generator: Generator,
    device: torch.device,
    tile_size: int = TILE_SIZE,
    overlap: int = TILE_OVERLAP,
) -> Image.Image:
    if tile_size <= 0 or overlap < 0:
        raise ValueError("tile_size must be positive and overlap cannot be negative")

    image = image.convert("RGB")
    input_tensor = torch.from_numpy(np.array(image, dtype=np.float32, copy=True))
    input_tensor = input_tensor.permute(2, 0, 1).div_(255.0)
    height, width = input_tensor.shape[-2:]
    output = torch.empty(
        (3, height * SCALE, width * SCALE),
        dtype=torch.uint8,
        device="cpu",
    )

    was_training = generator.training
    generator.eval()
    try:
        with torch.inference_mode():
            for top in range(0, height, tile_size):
                bottom = min(top + tile_size, height)
                tile_top = max(0, top - overlap)
                tile_bottom = min(height, bottom + overlap)
                for left in range(0, width, tile_size):
                    right = min(left + tile_size, width)
                    tile_left = max(0, left - overlap)
                    tile_right = min(width, right + overlap)

                    low_tile = input_tensor[
                        :, tile_top:tile_bottom, tile_left:tile_right
                    ].unsqueeze(0).to(device)
                    high_tile = generator(low_tile).squeeze(0).clamp_(0, 1)

                    crop_top = (top - tile_top) * SCALE
                    crop_bottom = crop_top + (bottom - top) * SCALE
                    crop_left = (left - tile_left) * SCALE
                    crop_right = crop_left + (right - left) * SCALE
                    high_tile = (
                        high_tile[:, crop_top:crop_bottom, crop_left:crop_right]
                        .mul(255)
                        .round()
                        .byte()
                        .cpu()
                    )
                    output[
                        :,
                        top * SCALE:bottom * SCALE,
                        left * SCALE:right * SCALE,
                    ] = high_tile
    finally:
        generator.train(was_training)

    pixels = output.permute(1, 2, 0).numpy()
    return Image.fromarray(pixels)
