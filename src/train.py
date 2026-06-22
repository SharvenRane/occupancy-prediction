"""Short training loop for the occupancy model."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .metrics import iou
from .model import OccupancyNet
from .scene import make_dataset


def train_model(
    grid_shape: tuple[int, int, int] = (8, 16, 16),
    n_train: int = 96,
    n_val: int = 32,
    n_primitives: int = 3,
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[OccupancyNet, dict]:
    """Train the occupancy net on synthetic scenes.

    Returns:
        model: the trained OccupancyNet.
        history: dict with 'val_iou' (final) and 'train_loss' (last epoch).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    d, h, w = grid_shape
    train_x, train_y = make_dataset(n_train, grid_shape, n_primitives, seed=seed)
    val_x, val_y = make_dataset(n_val, grid_shape, n_primitives, seed=seed + 10_000)

    train_x = torch.from_numpy(train_x).to(device)
    train_y = torch.from_numpy(train_y).to(device)
    val_x = torch.from_numpy(val_x).to(device)
    val_y = torch.from_numpy(val_y).to(device)

    in_channels = train_x.shape[1]
    model = OccupancyNet(in_channels=in_channels, depth=d).to(device)

    # Class imbalance: occupied voxels are a minority, so weight positives up.
    pos_frac = float(train_y.mean().clamp_min(1e-4))
    pos_weight = torch.tensor((1.0 - pos_frac) / pos_frac, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    n = train_x.shape[0]
    last_loss = float("nan")
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = train_x[idx], train_y[idx]
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            last_loss = float(loss.item())

    pred = model.predict_occupancy(val_x)
    val_iou = iou(pred, val_y)

    history = {"val_iou": val_iou, "train_loss": last_loss}
    return model, history


if __name__ == "__main__":
    model, history = train_model()
    print(f"final val IoU: {history['val_iou']:.4f}  last train loss: {history['train_loss']:.4f}")
