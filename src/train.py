import argparse
import random
from pathlib import Path
import sys
import time

from PIL import Image, ImageDraw, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader

if __package__:
    from .data import RandomPatchDataset
    from .model import Discriminator, Generator
else:
    from data import RandomPatchDataset
    from model import Discriminator, Generator


def report_progress(
    epoch: int,
    epochs: int,
    batch: int,
    total_batches: int,
    generator_loss: float,
    discriminator_loss: float,
    started_at: float,
) -> None:
    if not sys.stdout.isatty() and batch != total_batches and batch % max(1, total_batches // 20):
        return

    fraction = batch / total_batches
    bar_width = 24
    filled = int(bar_width * fraction)
    bar = "#" * filled + "-" * (bar_width - filled)
    elapsed = time.monotonic() - started_at
    remaining = elapsed / batch * (total_batches - batch)
    progress = (
        f"Epoch {epoch:03d}/{epochs:03d} [{bar}] {fraction:6.1%} "
        f"{batch}/{total_batches} | G {generator_loss:.4f} | "
        f"D {discriminator_loss:.4f} | ETA {remaining:.0f}s"
    )

    if sys.stdout.isatty():
        sys.stdout.write("\r" + progress)
        if batch == total_batches:
            sys.stdout.write("\n")
        sys.stdout.flush()
    else:
        print(progress, flush=True)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    pixels = tensor.detach().cpu().clamp(0, 1).mul(255).round().byte()
    pixels = pixels.permute(1, 2, 0).numpy()
    return Image.fromarray(pixels)


def create_preview_samples(
    dataset: RandomPatchDataset,
    epoch: int,
    seed: int,
    count: int = 5,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    random_state = random.getstate()
    try:
        image_rng = random.Random(seed + epoch)
        image_indices = image_rng.sample(
            range(len(dataset.paths)),
            k=min(count, len(dataset.paths)),
        )
        return [
            dataset[image_index * dataset.patches_per_image]
            for image_index in image_indices
        ]
    finally:
        random.setstate(random_state)


def save_epoch_preview(
    samples: list[tuple[torch.Tensor, torch.Tensor]],
    generator: Generator,
    device: torch.device,
    output_path: Path,
) -> None:
    preview_size = 256
    gap = 8
    label_height = 20
    canvas = Image.new(
        "RGB",
        (
            preview_size * 3 + gap * 4,
            (preview_size + label_height) * len(samples) + gap * (len(samples) + 1),
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    labels = ("Original", "Simple 4x resize", "SRGAN")
    was_training = generator.training
    generator.eval()
    try:
        with torch.inference_mode():
            for row, (low, high) in enumerate(samples):
                low_image = tensor_to_image(low)
                high_image = tensor_to_image(high)
                generated = generator(low.unsqueeze(0).to(device)).squeeze(0)
                images = (
                    high_image,
                    low_image.resize(high_image.size, Image.Resampling.NEAREST),
                    tensor_to_image(generated),
                )
                top = gap + row * (preview_size + label_height + gap)
                for column, (label, image) in enumerate(zip(labels, images)):
                    left = gap + column * (preview_size + gap)
                    thumbnail = ImageOps.contain(
                        image,
                        (preview_size, preview_size),
                        method=Image.Resampling.LANCZOS,
                    )
                    draw.text((left, top), label, fill="black")
                    image_left = left + (preview_size - thumbnail.width) // 2
                    image_top = top + label_height + (preview_size - thumbnail.height) // 2
                    canvas.paste(thumbnail, (image_left, image_top))
    finally:
        generator.train(was_training)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a 4x SRGAN-style upscaler.")
    parser.add_argument("--data", type=Path, required=True, help="Folder containing HR training images")
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--patches-per-image", type=int, default=16)
    parser.add_argument(
        "--num-images",
        type=int,
        default=None,
        help="Randomly select this many eligible training images; default uses all",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed used to select the image subset")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--adversarial-weight", type=float, default=1e-3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--fresh-start",
        action="store_true",
        help="Ignore checkpoints\\latest.pt and start training from new weights",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("epochs and batch-size must be positive; workers cannot be negative")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but it is not available in this PyTorch installation")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    dataset = RandomPatchDataset(
        args.data,
        patch_size=args.patch_size,
        patches_per_image=args.patches_per_image,
        num_images=args.num_images,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    g_optimizer = torch.optim.Adam(generator.parameters(), lr=args.learning_rate, betas=(0.9, 0.999))
    d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=args.learning_rate, betas=(0.9, 0.999))
    pixel_loss = nn.L1Loss()
    adversarial_loss = nn.BCEWithLogitsLoss()
    args.output.mkdir(parents=True, exist_ok=True)
    preview_dir = args.output / "previews"
    latest_checkpoint = args.output / "latest.pt"
    start_epoch = 1
    if latest_checkpoint.is_file() and not args.fresh_start:
        checkpoint = torch.load(latest_checkpoint, map_location="cpu", weights_only=True)
        required_keys = {
            "epoch",
            "generator",
            "discriminator",
            "generator_optimizer",
            "discriminator_optimizer",
        }
        missing_keys = required_keys.difference(checkpoint)
        if missing_keys:
            missing = ", ".join(sorted(missing_keys))
            raise ValueError(f"Training checkpoint is missing required fields: {missing}")
        if not isinstance(checkpoint["epoch"], int) or checkpoint["epoch"] < 1:
            raise ValueError("Training checkpoint has an invalid completed epoch")

        generator.load_state_dict(checkpoint["generator"])
        discriminator.load_state_dict(checkpoint["discriminator"])
        g_optimizer.load_state_dict(checkpoint["generator_optimizer"])
        d_optimizer.load_state_dict(checkpoint["discriminator_optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        if start_epoch > args.epochs:
            raise ValueError(
                f"Checkpoint is already at epoch {checkpoint['epoch']}, but --epochs is "
                f"{args.epochs}. Increase --epochs to continue, or use --fresh-start."
            )
        print(
            f"Resuming from epoch {start_epoch}/{args.epochs} "
            f"using {latest_checkpoint.resolve()}",
            flush=True,
        )
    elif args.fresh_start:
        print("Starting with new model weights (--fresh-start).", flush=True)

    selected_count = len(dataset.paths)
    selected_label = "image" if selected_count == 1 else "images"
    eligible_label = "image" if dataset.available_image_count == 1 else "images"
    patch_label = "patch" if len(dataset) == 1 else "patches"

    print(
        f"Training on {device}; {len(dataset)} random {args.patch_size}x{args.patch_size} "
        f"{patch_label} per epoch from {selected_count} selected {selected_label} "
        f"({dataset.available_image_count} eligible {eligible_label})",
        flush=True,
    )
    for epoch in range(start_epoch, args.epochs + 1):
        generator.train()
        discriminator.train()
        g_total = 0.0
        d_total = 0.0
        epoch_started = time.monotonic()
        for batch, (low, high) in enumerate(loader, start=1):
            low = low.to(device, non_blocking=True)
            high = high.to(device, non_blocking=True)

            with torch.no_grad():
                fake = generator(low)
            d_optimizer.zero_grad(set_to_none=True)
            real_logits = discriminator(high)
            fake_logits = discriminator(fake)
            d_loss = (
                adversarial_loss(real_logits, torch.ones_like(real_logits))
                + adversarial_loss(fake_logits, torch.zeros_like(fake_logits))
            ) * 0.5
            d_loss.backward()
            d_optimizer.step()

            generator.requires_grad_(True)
            discriminator.requires_grad_(False)
            g_optimizer.zero_grad(set_to_none=True)
            generated = generator(low)
            generated_logits = discriminator(generated)
            content = pixel_loss(generated, high)
            g_loss = content + args.adversarial_weight * adversarial_loss(
                generated_logits, torch.ones_like(generated_logits)
            )
            g_loss.backward()
            
            g_optimizer.step()
            discriminator.requires_grad_(True)

            generator_loss = g_loss.item()
            discriminator_loss = d_loss.item()
            g_total += generator_loss
            d_total += discriminator_loss
            report_progress(
                epoch,
                args.epochs,
                batch,
                len(loader),
                generator_loss,
                discriminator_loss,
                epoch_started,
            )

        mean_g = g_total / len(loader)
        mean_d = d_total / len(loader)
        training_state = {
            "epoch": epoch,
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "generator_optimizer": g_optimizer.state_dict(),
            "discriminator_optimizer": d_optimizer.state_dict(),
        }
        generator_checkpoint = {"scale": 4, "generator": generator.state_dict()}
        torch.save(training_state, args.output / "latest.pt")
        torch.save(generator_checkpoint, args.output / "generator.pt")
        torch.save(
            generator_checkpoint,
            args.output / f"generator_epoch_{epoch:03d}.pt",
        )
        preview_samples = create_preview_samples(dataset, epoch, args.seed)
        preview_path = preview_dir / f"epoch_{epoch:03d}.png"
        save_epoch_preview(preview_samples, generator, device, preview_path)
        model_path = args.output / f"generator_epoch_{epoch:03d}.pt"
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} complete | "
            f"mean G loss: {mean_g:.4f} | mean D loss: {mean_d:.4f}",
            flush=True,
        )
        print(f"Model: {model_path.resolve()}", flush=True)
        print(
            f"{len(preview_samples)} random-image result: {preview_path.resolve()}",
            flush=True,
        )


if __name__ == "__main__":
    main()
