import torch

from src.metrics import iou


def test_iou_identical_is_one():
    g = (torch.rand(4, 8, 8) > 0.5).float()
    assert iou(g, g) > 0.999


def test_iou_disjoint_is_low():
    a = torch.zeros(2, 4, 4)
    b = torch.ones(2, 4, 4)
    assert iou(a, b) < 1e-3


def test_iou_partial_overlap():
    a = torch.zeros(10)
    b = torch.zeros(10)
    a[:6] = 1  # 6 positives
    b[4:] = 1  # 6 positives, overlap on indices 4,5 -> intersection 2, union 10
    val = iou(a, b)
    assert abs(val - 0.2) < 1e-3


def test_iou_shape_mismatch_raises():
    try:
        iou(torch.zeros(2, 2), torch.zeros(3, 3))
    except ValueError:
        return
    raise AssertionError("expected ValueError on shape mismatch")
