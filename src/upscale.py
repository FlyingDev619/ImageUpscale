import argparse
from pathlib import Path

from PIL import Image
import torch

if __package__:
    from .data import IMAGE_EXTENSIONS
    from .inference import load_generator, upscale_image_tiled
    from .model import Generator
else:
    from data import IMAGE_EXTENSIONS
    from inference import load_generator, upscale_image_tiled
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
        result = upscale_image_tiled(image.convert("RGB"), generator, device)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path)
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

    generator = load_generator(args.checkpoint, device)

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
