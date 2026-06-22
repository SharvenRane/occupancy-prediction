import numpy as np

from src.scene import make_dataset, make_scene


def test_scene_shapes_and_binary_occupancy():
    grid_shape = (8, 16, 16)
    scene = make_scene(grid_shape=grid_shape, seed=1)

    assert scene.occupancy.shape == grid_shape
    assert scene.sensor.shape[1:] == grid_shape[1:]  # (C, H, W) shares H, W
    assert scene.sensor.shape[0] == 4

    vals = np.unique(scene.occupancy)
    assert set(vals.tolist()).issubset({0.0, 1.0})


def test_scene_has_some_occupancy_but_not_full():
    scene = make_scene(grid_shape=(8, 16, 16), n_primitives=3, seed=2)
    frac = scene.occupancy.mean()
    assert frac > 0.0
    assert frac < 1.0


def test_sensor_matches_occupancy_projection():
    # The hit mask channel must equal "any occupied voxel along depth".
    scene = make_scene(grid_shape=(6, 12, 12), n_primitives=4, seed=3)
    occ = scene.occupancy > 0.5
    any_hit = occ.any(axis=0).astype(np.float32)
    np.testing.assert_array_equal(scene.sensor[1], any_hit)

    density = occ.mean(axis=0).astype(np.float32)
    np.testing.assert_allclose(scene.sensor[2], density, atol=1e-6)


def test_make_scene_is_reproducible():
    a = make_scene(grid_shape=(8, 16, 16), seed=7)
    b = make_scene(grid_shape=(8, 16, 16), seed=7)
    np.testing.assert_array_equal(a.occupancy, b.occupancy)
    np.testing.assert_array_equal(a.sensor, b.sensor)


def test_dataset_batch_shapes():
    sensors, occ = make_dataset(5, grid_shape=(4, 8, 8), seed=0)
    assert sensors.shape == (5, 4, 8, 8)
    assert occ.shape == (5, 4, 8, 8)
