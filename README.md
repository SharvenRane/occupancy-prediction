# occupancy-prediction

Predict a 3D occupancy grid from a single sensor view, using a small voxel
based model trained on synthetic scenes. Every part of the pipeline runs on CPU
in a couple of seconds, so the whole thing is easy to read, run, and test.

## The idea

A scene is a voxel grid of shape `(D, H, W)`. Each voxel is either occupied or
empty. Real occupancy prediction work (the kind that shows up in autonomous
driving and robotics) takes a partial observation from a camera or lidar and
asks the network to fill in the full 3D volume, including the parts the sensor
cannot see directly. This repo captures that shape of problem with synthetic
data so there is nothing to download and the ground truth is exact.

Scenes are built by dropping a few solid primitives (boxes and spheres) into an
empty grid at random sizes and positions. The model never sees the grid. It
only sees a projected sensor view of shape `(C, H, W)` that looks at the scene
from the front. The channels are a front depth map, a hit mask, a column
density, and a small noise channel. Depth tells you where the first surface is,
density tells you how much of the column is filled, and the model has to learn
to turn those partial cues back into a full occupancy column along the depth
axis.

## The model

`OccupancyNet` is a 2D convolutional encoder that keeps the H and W resolution,
followed by a 1x1 head that lifts each pixel's feature vector into `D`
occupancy logits. So every `(h, w)` location predicts a whole column of voxels
along depth. The encoder is real and the decode into a voxel volume is the same
structure you would reach for on a larger occupancy head, just sized down so it
trains fast on a laptop.

## Layout

```
src/
  scene.py     synthetic scenes and the sensor projection
  model.py     OccupancyNet, the voxel occupancy model
  metrics.py   occupancy IoU
  train.py     short training loop
tests/         pytest behaviour and property tests
```

## Running it

Train once and print the numbers:

```
python -m src.train
```

Run the tests:

```
python -m pytest tests/ -q
```

## What a run produces

These are numbers from an actual run on this machine, not targets. With the
default config (grid `(8, 16, 16)`, 96 training scenes, 12 epochs) a fresh model
reached a validation occupancy IoU of about 0.37. The honest chance baseline,
a random predictor that flips voxels on at the true global occupancy rate of
about 3.4 percent, scores about 0.017 IoU on the same grids. So the model beats
chance by a wide margin, which is exactly what the training test asserts. Your
exact numbers will move a little with the seed and your hardware.

## How the tests check real behaviour

The tests are property and behaviour checks, not snapshots of magic numbers.

- Scene tests confirm the occupancy grid is binary, partly filled, and that the
  sensor channels really are projections of the ground truth (the hit mask
  equals "any occupied voxel along depth", density equals the mean along depth).
- Model tests confirm the output volume has the right `(N, D, H, W)` shape, that
  thresholded predictions are binary, and that bad input shapes raise.
- Metric tests pin down IoU on cases where the answer is known by hand
  (identical grids, disjoint grids, a partial overlap that works out to 0.2).
- The training test runs a short training loop and asserts the validation IoU
  beats the matched random baseline by a clear margin, with a guard that the
  task is genuinely non trivial (the positive rate sits well inside `[0, 1]`).
