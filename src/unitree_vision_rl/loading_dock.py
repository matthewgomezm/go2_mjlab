"""A loading dock terrain, built from assets converted by scripts/convert_assets.py."""

import math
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

from unitree_vision_rl.scene_assets import add_asset, add_box, add_ground, bumps

DOCK_HEIGHT = 1.30  # The stairs' landing is at 1.31 m.
CURB_HEIGHT = 0.14  # The curb stones are 0.30 m tall, so they are partly buried.
CONCRETE = (0.55, 0.55, 0.53, 1.0)
ASPHALT = (0.32, 0.33, 0.35, 1.0)

# name of the asset, (x, y, z), rotation about z in degrees
PLACEMENTS = [
  ("guard_rail", (3.6, 8.7, 0.0), 90),
  ("guard_rail", (5.4, 6.9, 0.0), 90),
  ("pallet", (7.2, 7.5, 0.0), 90),
  ("tall_pallet", (8.2, 7.5, 0.0), 90),
  ("pallet", (9.2, 7.5, 0.0), 90),
  ("stairs", (12.0, 7.5, 0.0), 0),
  ("guard_rail", (14.8, 5.9, DOCK_HEIGHT), 90),
  ("guard_rail", (13.7, 3.2, DOCK_HEIGHT), 0),
  # sidewalk
  ("curb", (4.4, 0.5, CURB_HEIGHT - 0.3), 90),
  ("curb", (4.4, 1.5, CURB_HEIGHT - 0.3), 90),
  ("curb", (4.4, 2.5, CURB_HEIGHT - 0.3), 90),
  ("curb", (6.6, 0.5, CURB_HEIGHT - 0.3), 90),
  ("curb", (6.6, 1.5, CURB_HEIGHT - 0.3), 90),
  ("curb", (6.6, 2.5, CURB_HEIGHT - 0.3), 90),
  # rubble on gravel
  ("stone", (7.9, 0.9, 0.0), 20),
  ("rubble", (8.2, 2.1, 0.02), 70),
  ("small_rubble", (8.8, 1.4, 0.03), 10),
  ("stone", (9.2, 0.6, 0.0), 100),
  ("broken_concrete", (9.8, 2.2, -0.17), 15),
  ("rubble", (10.0, 1.1, 0.02), 140),
  ("small_rubble", (10.6, 2.7, 0.03), 80),
  ("stone", (10.7, 1.6, -0.05), 60),
  # an easy line on the left and a hard one on the right: first solid or slatted
  # pallets, then stepping stones or a beam
  ("pallet", (12.4, 2.3, 0.0), 90),
  ("pallet", (13.6, 2.3, 0.0), 90),
  ("slatted_pallet", (13.0, 0.9, 0.0), 90),
  ("balance_beam", (15.6, 1.5, 0.0), 90),
  *[("fence", (4.4 + 2.4 * i, 0.1, 0.0), 0) for i in range(7)],
]


@dataclass(kw_only=True)
class LoadingDockCfg(SubTerrainCfg):
  """One loading dock. The layout is fixed, so `difficulty` has no effect."""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del difficulty

    # Ground, dock and sidewalk.
    geometries = [
      add_box(spec, (0, 0, -1), (self.size[0], self.size[1], 0), ASPHALT),
      add_box(spec, (10.5, 3, 0), (15, 7.08, DOCK_HEIGHT), CONCRETE),
      add_box(spec, (4.4, 0, 0), (6.6, 3, CURB_HEIGHT), CONCRETE),
    ]

    # Ramp from the dock down to the ground: a tilted box whose top surface runs
    # from (5.0, 0) up to (10.5, DOCK_HEIGHT).
    run, thickness = 5.5, 0.2
    angle = math.atan2(DOCK_HEIGHT, run)
    middle = np.array([5.0 + run / 2, 4.2, DOCK_HEIGHT / 2])
    down = np.array([math.sin(angle), 0, -math.cos(angle)])
    ramp = spec.body("terrain").add_geom(
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=middle + down * thickness / 2,
      size=(math.hypot(run, DOCK_HEIGHT) / 2, 1.0, thickness / 2),
      quat=(math.cos(angle / 2), 0, -math.sin(angle / 2), 0),
      rgba=CONCRETE,
    )
    geometries.append(TerrainGeometry(geom=ramp, color=CONCRETE))

    # Gravel, up to 6 cm deep and level with the asphalt at its edges.
    shape = (28, 38)
    y, x = np.ogrid[: shape[0], : shape[1]]
    edge = np.minimum(np.minimum(y, shape[0] - 1 - y), np.minimum(x, shape[1] - 1 - x))
    gravel = 0.03 * (1 + bumps(shape, 1.0, rng)) * np.clip(edge / 4, 0, 1)
    speckle = bumps((shape[0] * 8, shape[1] * 8), 0.8, rng)[..., None]
    colors = np.array([125, 120, 112]) * (1 + 0.45 * speckle)
    geometries.append(
      add_ground(spec, (7.2, 0.2, 0), (3.8, 2.8), gravel + 0.002, colors)
    )

    for name, pos, yaw in PLACEMENTS:
      geometries += add_asset(spec, name, pos, yaw)
    return TerrainOutput(origin=np.array([1.5, 7.5, 0.0]), geometries=geometries)


def loading_dock_terrain_cfg() -> TerrainEntityCfg:
  size = (20.0, 10.0)
  return TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=TerrainGeneratorCfg(
      size=size,
      num_rows=1,
      num_cols=1,
      border_width=5.0,
      seed=0,  # The same gravel every time.
      sub_terrains={"loading_dock": LoadingDockCfg(size=size)},
    ),
  )
