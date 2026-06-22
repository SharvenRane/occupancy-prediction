"""Occupancy metrics."""

from __future__ import annotations

import torch


def iou(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    """Intersection over union for binary occupancy grids.

    Args:
        pred: binary tensor, any shape.
        target: binary tensor, same shape as pred.
        eps: small constant to avoid division by zero on empty grids.

    Returns:
        IoU as a python float in [0, 1].
    """
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
    p = (pred > 0.5).float()
    t = (target > 0.5).float()
    intersection = (p * t).sum().item()
    union = ((p + t) >= 1).float().sum().item()
    return float((intersection + eps) / (union + eps))
