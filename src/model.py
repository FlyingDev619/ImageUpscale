"""Generator and discriminator networks for 4x super-resolution."""

import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.layers(inputs)


class Generator(nn.Module):
    def __init__(self, channels: int = 64, residual_blocks: int = 8) -> None:
        super().__init__()
        self.entry = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=9, padding=4),
            nn.PReLU(),
        )
        self.residual = nn.Sequential(
            *(ResidualBlock(channels) for _ in range(residual_blocks))
        )
        self.residual_bridge = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )
        self.upsample = nn.Sequential(
            nn.Conv2d(channels, channels * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.PReLU(),
            nn.Conv2d(channels, channels * 4, kernel_size=3, padding=1),
            nn.PixelShuffle(2),
            nn.PReLU(),
        )
        self.output = nn.Conv2d(channels, 3, kernel_size=9, padding=4)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.entry(inputs)
        features = features + self.residual_bridge(self.residual(features))
        return torch.sigmoid(self.output(self.upsample(features)))


class Discriminator(nn.Module):
    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        layers = []
        in_channels = 3
        for index, (out_channels, stride) in enumerate(
            (
                (channels, 1),
                (channels, 2),
                (channels * 2, 1),
                (channels * 2, 2),
                (channels * 4, 1),
                (channels * 4, 2),
                (channels * 8, 1),
                (channels * 8, 2),
            )
        ):
            layers.append(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
            )
            if index:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_channels = out_channels
        layers.append(nn.Conv2d(in_channels, 1, kernel_size=3, padding=1))
        self.layers = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)
