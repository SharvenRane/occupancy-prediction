"""Behaviour test: a short training run must beat chance on occupancy IoU."""

import numpy as np
import torch

from src.metrics import iou
from src.scene import make_dataset
from src.train import train_model


def _chance_iou(grid_shape, n_primitives, seed, trials=200):
    """IoU of a random predictor matched to the true positive rate.

    This is the honest "chance" baseline: a predictor that knows the global
    occupancy rate and flips voxels on independently at that rate, scored
    against fresh ground truth. The trained model has to clearly beat this.
    """
    _, occ = make_dataset(64, grid_shape, n_primitives, seed=seed)
    occ_t = torch.from_numpy(occ)
    pos_rate = float(occ_t.mean())

    rng = np.random.default_rng(seed + 999)
    vals = []
    flat = occ_t.reshape(-1)
    for _ in range(trials):
        rand_pred = torch.from_numpy(
            (rng.random(flat.shape[0]) < pos_rate).astype(np.float32)
        )
        vals.append(iou(rand_pred, flat))
    return float(np.mean(vals)), pos_rate


def test_trained_model_beats_chance():
    grid_shape = (8, 16, 16)
    n_primitives = 3
    seed = 0

    model, history = train_model(
        grid_shape=grid_shape,
        n_train=96,
        n_val=32,
        n_primitives=n_primitives,
        epochs=12,
        seed=seed,
    )

    chance, pos_rate = _chance_iou(grid_shape, n_primitives, seed)

    # Sanity: the task is non trivial (not almost all occupied or empty).
    assert 0.02 < pos_rate < 0.98

    val_iou = history["val_iou"]
    # The model must beat the random baseline by a clear margin, not a hair.
    assert val_iou > chance + 0.10, (
        f"val IoU {val_iou:.3f} did not beat chance {chance:.3f} by margin"
    )


def test_output_grid_shape_after_training():
    grid_shape = (6, 12, 12)
    model, _ = train_model(
        grid_shape=grid_shape,
        n_train=32,
        n_val=8,
        epochs=2,
        seed=1,
    )
    sensors, _ = make_dataset(4, grid_shape, seed=123)
    pred = model.predict_occupancy(torch.from_numpy(sensors))
    assert pred.shape == (4, *grid_shape)
