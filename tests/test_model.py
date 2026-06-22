import torch

from src.model import OccupancyNet


def test_output_shape_matches_grid():
    model = OccupancyNet(in_channels=4, depth=8)
    sensor = torch.randn(3, 4, 16, 16)
    logits = model(sensor)
    assert logits.shape == (3, 8, 16, 16)


def test_predict_occupancy_is_binary():
    model = OccupancyNet(in_channels=4, depth=6)
    sensor = torch.randn(2, 4, 12, 12)
    occ = model.predict_occupancy(sensor)
    assert occ.shape == (2, 6, 12, 12)
    assert set(torch.unique(occ).tolist()).issubset({0.0, 1.0})


def test_rejects_wrong_channel_count():
    model = OccupancyNet(in_channels=4, depth=8)
    try:
        model(torch.randn(1, 3, 16, 16))
    except ValueError:
        return
    raise AssertionError("expected ValueError on wrong channel count")


def test_rejects_non_4d_input():
    model = OccupancyNet(in_channels=4, depth=8)
    try:
        model(torch.randn(4, 16, 16))
    except ValueError:
        return
    raise AssertionError("expected ValueError on non 4D input")


def test_depth_is_configurable():
    model = OccupancyNet(in_channels=4, depth=12)
    out = model(torch.randn(1, 4, 8, 8))
    assert out.shape[1] == 12
