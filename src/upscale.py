import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch

if __package__:
    from .data import IMAGE_EXTENSIONS
    from .model import Generator
else:
    from data import IMAGE_EXTENSIONS
    from model import Generator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upscale an image by 4x.")
    parser.add_argument("--input", type=Path, required=True, help="Input image file or folder")
    parser.add_argument("--output", type=Path, required=True, help="Output image file or folder")
    parser.add_argument("--checkpoint", type=Path, required=True, help="generator.pt from training")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def upscale_image(
    image_path: Path,
    output_path: Path,
    generator: Generator,
    device: torch.device,
) -> None:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        input_tensor = torch.from_numpy(np.array(image, dtype=np.float32, copy=True))
    input_tensor = input_tensor.permute(2, 0, 1).unsqueeze(0).div_(255.0).to(device)
    with torch.inference_mode():
        output = generator(input_tensor).squeeze(0).clamp_(0, 1).cpu()
    result = output.permute(1, 2, 0).mul(255).round().byte().numpy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result, mode="RGB").save(output_path)
    print(f"{image_path} -> {output_path}")


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Input does not exist: {args.input}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but it is not available in this PyTorch installation")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("scale") != 4 or "generator" not in checkpoint:
        raise ValueError("Checkpoint is not a compatible 4x generator checkpoint")
    generator = Generator().to(device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()

    if args.input.is_file():
        output_path = args.output
        if args.output.is_dir() or not args.output.suffix:
            output_path = args.output / f"{args.input.stem}_4x.png"
        upscale_image(args.input, output_path, generator, device)
        return

    images = sorted(
        path for path in args.input.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No supported images found in {args.input}")
    for image_path in images:
        relative = image_path.relative_to(args.input).with_suffix(".png")
        output_path = args.output / relative
        upscale_image(image_path, output_path, generator, device)


if __name__ == "__main__":
    main()
