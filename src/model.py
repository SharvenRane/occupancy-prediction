"""A small voxel based occupancy prediction model.

The model takes a 2D sensor view of shape (C, H, W) and predicts a 3D
occupancy grid of shape (D, H, W). It does this with a 2D convolutional
encoder that keeps the H and W resolution, followed by a head that lifts the
per pixel features into a depth column of D logits. So every (h, w) location
predicts a full column of occupancy along the depth axis.

This is deliberately compact so it trains in seconds on CPU, but the structure
is the real thing you would use for an occupancy head: encode the observation,
then decode a voxel volume.
"""

from __future__ import annotations

import torch
from torch import nn


class OccupancyNet(nn.Module):
    """Predict a (D, H, W) occupancy volume from a (C, H, W) sensor view."""

    def __init__(self, in_channels: int = 4, depth: int = 8, width: int = 32):
        super().__init__()
        self.in_channels = in_channels
        self.depth = depth

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, width, kernel_size=3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, kernel_size=3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, kernel_size=3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        # Lift each pixel's feature vector into D depth logits.
        self.head = nn.Conv2d(width, depth, kernel_size=1)

    def forward(self, sensor: torch.Tensor) -> torch.Tensor:
        """Args:
            sensor: (N, C, H, W) float tensor.

        Returns:
            logits: (N, D, H, W) float tensor of occupancy logits.
        """
        if sensor.dim() != 4:
            raise ValueError(f"expected 4D (N, C, H, W) input, got {sensor.dim()}D")
        if sensor.shape[1] != self.in_channels:
            raise ValueError(
                f"expected {self.in_channels} input channels, got {sensor.shape[1]}"
            )
        feats = self.encoder(sensor)  # (N, width, H, W)
        logits = self.head(feats)  # (N, D, H, W)
        return logits

    @torch.no_grad()
    def predict_occupancy(self, sensor: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Return a binary (N, D, H, W) occupancy grid."""
        self.eval()
        probs = torch.sigmoid(self.forward(sensor))
        return (probs >= threshold).float()
