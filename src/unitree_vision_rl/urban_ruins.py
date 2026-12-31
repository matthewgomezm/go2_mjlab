"""A bombed-out street for military-style training, built from converted assets."""

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import (
  SubTerrainCfg,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)
from scipy.ndimage import zoom

from unitree_vision_rl.scene_assets import add_asset, add_ground, bumps

CELL = 0.1  # Size of a ground cell, in meters.
START = (1.5, 7.5)
SAND = (0.60, 0.52, 0.39)

# x, y, radius, depth
CRATERS = [
  (9.2, 8.8, 0.8, 0.20),
  (11.0, 6.2, 1.1, 0.26),
  (16.2, 8.2, 1.0, 0.26),
  (4.0, 1.4, 0.8, 0.18),
]
# x, y, radius, height
HEAPS = [
  (6.5, 2.3, 1.5, 0.75),  # Under the high end of the fallen slab.
  (12.9, 9.3, 1.0, 0.55),  # In the breach in the north wall.
  (16.2, 4.9, 0.9, 0.30),
  (8.2, 4.9, 0.9, 0.35),
]
# x, half width, depth. It runs across the lower lane.
TRENCH = (15.2, 0.45, 0.30)

# name of the asset, (x, y, height above the ground), yaw, pitch and roll in degrees
PLACEMENTS = [
  # checkpoint
  ("rusty_barrier", (3.6, 8.6, 0.0), 90),
  ("broken_barrier", (5.3, 6.9, 0.0), 86),
  ("old_barrier", (0.35, 8.2, 0.0), 90),
  ("armored_truck", (3.3, 4.8, 0.0), 90),
  ("concrete_block", (0.8, 5.6, 0.0), 10),
  ("field_radio", (0.8, 5.6, 0.92), 55),
  ("drum", (6.4, 9.0, 0.0), 40),
  ("drum", (6.3, 5.3, 0.0), 200),
  ("portal", (7.4, 7.2, 0.0), 90),
  # cratered street
  ("concrete_block", (8.5, 9.0, -0.1), 25, 4),
  ("broken_concrete", (9.0, 5.9, -0.10), 35),
  ("column", (14.6, 9.6, -0.14), 0, 0, 90),
  ("drum", (13.9, 8.9, 0.40), 20, 0, 90),
  ("compound_wall", (12.8, 7.7, 0.08), 4, 0, -80),  # Fallen, with its wire in the heap.
  ("wrecked_truck", (18.4, 6.8, 0.0), 6),
  # collapsed building down the middle, with one floor slab leaning on its wall. keep
  # the exact center (10, 5) free, because mjlab first loads the robot there
  ("column", (7.5, 4.5, -2.6), 0, 5),
  ("column", (13.2, 4.5, -4.05), 90),
  ("slab", (10.2, 4.4, 0.6), 90, 90),
  ("slab", (13.2, 2.9, 0.71), 0, 0, 16.8),
  ("broken_concrete", (8.5, 3.8, 0.0), 160, -8),
  ("broken_concrete", (14.6, 5.0, -0.05), 100, 10),
  # lower lane: a pallet over the trench, and a fallen slab leading up onto a heap
  ("pallet", (15.2, 2.5, TRENCH[2]), 90),
  ("slab", (9.4, 2.3, 0.22), 90, 0, 8.5),
  ("broken_concrete", (6.0, 3.4, -0.12), 20, 8, 5),
  ("broken_concrete", (5.6, 1.2, -0.12), 75, -6),
  ("wood_crate", (18.9, 1.0, 0.0), 15),
  ("wood_crate", (18.7, 1.9, 0.0), 70),
  ("drum", (18.8, 3.0, 0.0), 0),
  ("old_barrier", (0.35, 2.4, 0.0), 90),
  ("rusty_barrier", (3.0, 0.4, 0.0), 4),
]
# Compound walls: along the north side, except for a breach, then the east and south.
PLACEMENTS += [
  ("compound_wall", (1.0 + 1.98 * i, 9.75, 0.0), 0) for i in range(10) if i != 6
]
PLACEMENTS += [("compound_wall", (19.75, 1.0 + 1.98 * i, 0.0), -90) for i in range(5)]
PLACEMENTS += [("compound_wall", (18.8 - 1.98 * i, 0.25, 0.0), 180) for i in range(7)]

# name, how many, x range, y range
DEBRIS = [
  ("rubble", 15, (8.0, 15.5), (5.6, 9.4)),
  ("small_rubble", 22, (8.0, 17.5), (5.6, 9.4)),
  ("stone", 6, (8.5, 14.0), (5.8, 9.2)),
  ("rubble", 18, (3.6, 7.6), (0.8, 3.8)),
  ("small_rubble", 14, (2.6, 8.0), (0.8, 3.8)),
  ("stone", 7, (3.4, 6.8), (0.9, 3.8)),
  ("small_rubble", 10, (12.4, 18.0), (0.8, 4.4)),
]


def ground_heights(size, rng: np.random.Generator) -> np.ndarray:
  """Height of the ground in meters, indexed [y, x]."""
  x = np.arange(0, size[0] + CELL / 2, CELL)[None, :]
  y = np.arange(0, size[1] + CELL / 2, CELL)[:, None]
  shape = (y.size, x.size)
  heights = 0.05 * bumps(shape, 2.5, rng) + 0.02 * bumps(shape, 0.8, rng)

  for cx, cy, radius, depth in CRATERS:
    r = np.hypot(x - cx, y - cy) / radius
    heights -= depth * np.clip(1 - r**2, 0, None)
    heights += 0.35 * depth * np.exp(-(((r - 1.1) / 0.25) ** 2))  # The rim.
  for cx, cy, radius, height in HEAPS:
    heap = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / radius**2)
    heights += heap * (height + 0.10 * bumps(shape, 1.0, rng))
  cx, half_width, depth = TRENCH
  across = np.clip((half_width - np.abs(x - cx)) / 0.25, 0, 1)
  along = np.clip(np.minimum(y - 0.6, 4.4 - y) / 0.5, 0, 1)
  heights -= depth * across * along

  # Level at the outside edges and where the robot starts.
  edge = np.minimum(np.minimum(x, size[0] - x), np.minimum(y, size[1] - y))
  start = np.hypot(x - START[0], y - START[1]) - 0.8
  return heights * np.clip(np.minimum(edge, start) / 0.6, 0, 1)


def ground_colors(heights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  """A picture of the ground: dusty, darker in the hollows and lighter on the heaps."""
  fine = zoom(heights, 6, order=1)
  shade = 1 + 0.9 * np.clip(fine, -0.4, 0.3)
  shade += 0.16 * bumps(fine.shape, 12, rng) + 0.30 * bumps(fine.shape, 0.8, rng)
  return np.clip(np.array([134, 124, 109]) * shade[..., None], 0, 255)


def add_sandbags(
  spec: mujoco.MjSpec, start, yaw: float, count: int, layers: int, rng
) -> list[TerrainGeometry]:
  """Stack a wall of sandbags, `count` bags long."""
  if spec.mesh("sandbag") is None:
    bag = spec.add_mesh(name="sandbag", scale=(0.25, 0.15, 0.075))
    bag.make_supersphere(resolution=12, e=0.6, n=0.7)
  geometries = []
  direction = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0])
  for layer in range(layers):
    for i in range(count - layer % 2):
      half = np.radians(yaw + rng.uniform(-7, 7)) / 2
      shade = rng.uniform(0.85, 1.1)
      geom = spec.body("terrain").add_geom(
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="sandbag",
        pos=np.array(start)
        + direction * 0.46 * (i + layer % 2 / 2)
        + [0, 0, 0.07 + 0.125 * layer],
        quat=(np.cos(half), 0, 0, np.sin(half)),
        rgba=(*np.clip(np.array(SAND) * shade, 0, 1), 1),
      )
      geometries.append(TerrainGeometry(geom=geom))
  return geometries


@dataclass(kw_only=True)
class UrbanRuinsCfg(SubTerrainCfg):
  """The buildings stay the same, but every patch gets its own bumps and debris."""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del difficulty
    heights = ground_heights(self.size, rng)
    geometries = [
      add_ground(spec, (0, 0), self.size, heights, ground_colors(heights, rng))
    ]

    def on_ground(x, y, z):
      return x, y, z + heights[round(y / CELL), round(x / CELL)]

    for name, pos, *angles in PLACEMENTS:
      geometries += add_asset(spec, name, on_ground(*pos), *angles)
    for name, count, x_range, y_range in DEBRIS:
      for _ in range(count):
        pos = on_ground(rng.uniform(*x_range), rng.uniform(*y_range), -0.02)
        yaw, pitch, roll = rng.uniform((0, -12, -12), (360, 12, 12))
        geometries += add_asset(spec, name, pos, yaw, pitch, roll)

    # A firing position at the checkpoint, and low walls beside the trench.
    geometries += add_sandbags(spec, on_ground(1.7, 9.1, 0), 0, 3, 4, rng)
    geometries += add_sandbags(spec, on_ground(14.4, 0.8, 0), 90, 3, 3, rng)
    geometries += add_sandbags(spec, on_ground(16.0, 0.8, 0), 90, 3, 3, rng)
    geometries += add_sandbags(spec, on_ground(16.0, 3.3, 0), 90, 3, 2, rng)
    return TerrainOutput(origin=np.array([*START, 0.0]), geometries=geometries)


def urban_ruins_terrain_cfg() -> TerrainEntityCfg:
  size = (20.0, 10.0)
  return TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
      size=size,
      num_rows=1,
      num_cols=1,
      border_width=5.0,
      seed=0,  # The same debris every time.
      sub_terrains={"urban_ruins": UrbanRuinsCfg(size=size)},
    ),
  )
