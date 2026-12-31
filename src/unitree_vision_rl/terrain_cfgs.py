from mjlab.terrains import TerrainGeneratorCfg
from mjlab.terrains.config import *

from unitree_vision_rl.unitree_go2.terrains.loading_dock import LoadingDockCfg
from unitree_vision_rl.unitree_go2.terrains.urban_ruins import UrbanRuinsCfg

# custom configs when adding new envs. can scale to any type and any difficulty.


def medium_terrains_cfg() -> TerrainGeneratorCfg:
  return TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=12,  # difficulty resolution
    num_cols=20,  # ignored when curriculum=True
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    add_lights=True,
    sub_terrains={
      "pyramid_stairs": pyramid_stairs(
        proportion=0.25, step_height_range=(0.0, 0.18), step_width=0.32
      ),
      "pyramid_stairs_inv": pyramid_stairs_inv(
        proportion=0.25, step_height_range=(0.0, 0.18), step_width=0.32
      ),
      "random_spread_boxes": random_spread_boxes(
        proportion=0.10,
        num_boxes=80,
        box_width_range=(0.1, 0.84),
        box_length_range=(0.05, 1.0),
        box_yaw_range=(0.0, 360.0),
        add_floor=True,
        platform_width=1,
        border_width=0.25,
      ),
    },
  )


# general traversal set for teachers
def teacher_terrains_cfg() -> TerrainGeneratorCfg:
  return TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=15,  # difficulty resolution
    num_cols=20,  # ignored when curriculum=True
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    add_lights=True,
    sub_terrains={
      "flat": flat(proportion=0.05),
      "pyramid_stairs": pyramid_stairs(
        proportion=0.15, step_height_range=(0.0, 0.20), step_width=0.32
      ),
      "pyramid_stairs_inv": pyramid_stairs_inv(
        proportion=0.15, step_height_range=(0.0, 0.20), step_width=0.32
      ),
      "hf_pyramid_slope": hf_pyramid_slope(proportion=0.10, slope_range=(0.0, 0.5)),
      "hf_pyramid_slope_inv": hf_pyramid_slope_inv(
        proportion=0.10, slope_range=(0.0, 0.5)
      ),
      # flat at difficulty 0, up to 8 cm bumps at 1
      "random_rough": random_rough(
        proportion=0.20, noise_range=(0.02, 0.08), scale_with_difficulty=True
      ),
      "wave_terrain": wave_terrain(proportion=0.05, amplitude_range=(0.0, 0.15)),
      "random_spread_boxes": random_spread_boxes(
        proportion=0.15,
        num_boxes=80,
        box_width_range=(0.1, 0.84),
        box_length_range=(0.05, 1.0),
        box_height_range=(0.05, 0.2),
        box_yaw_range=(0.0, 360.0),
        add_floor=True,
        platform_width=1,
        border_width=0.25,
      ),
      "tilted_grid": tilted_grid(
        proportion=0.05,
        grid_width=1,
        tilt_range_deg=12,
        height_range=0.15,
        floor_depth=2,
      ),
    },
  )


def stairs_terrains_cfg() -> TerrainGeneratorCfg:
  return TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=15,  # difficulty resolution
    num_cols=20,  # ignored when curriculum=True
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    add_lights=True,
    sub_terrains={
      "flat": flat(proportion=0.05),
      "pyramid_stairs": pyramid_stairs(
        proportion=0.10, step_height_range=(0.0, 0.22), step_width=0.30
      ),
      "pyramid_stairs_inv": pyramid_stairs_inv(
        proportion=0.20, step_height_range=(0.05, 0.23), step_width=0.30
      ),
      # shallow treads, closer to indoor stairs; hind feet land a step below the front
      "pyramid_stairs_inv_narrow": pyramid_stairs_inv(
        proportion=0.10, step_height_range=(0.05, 0.20), step_width=0.26
      ),
      "hf_pyramid_slope": hf_pyramid_slope(proportion=0.05, slope_range=(0.0, 0.5)),
      "hf_pyramid_slope_inv": hf_pyramid_slope_inv(
        proportion=0.05, slope_range=(0.0, 0.5)
      ),
      "random_rough": random_rough(
        proportion=0.15, noise_range=(0.02, 0.08), scale_with_difficulty=True
      ),
      "wave_terrain": wave_terrain(proportion=0.05, amplitude_range=(0.0, 0.15)),
      "random_spread_boxes": random_spread_boxes(
        proportion=0.20,
        num_boxes=80,
        box_width_range=(0.1, 0.84),
        box_length_range=(0.05, 1.0),
        box_height_range=(0.05, 0.2),
        box_yaw_range=(0.0, 360.0),
        add_floor=True,
        platform_width=1,
        border_width=0.25,
      ),
      "tilted_grid": tilted_grid(
        proportion=0.05,
        grid_width=1,
        tilt_range_deg=12,
        height_range=0.15,
        floor_depth=2,
      ),
    },
  )


def hf_terrains_cfg() -> TerrainGeneratorCfg:
  return TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=15,  # difficulty resolution
    num_cols=20,  # ignored when curriculum=True
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    add_lights=True,
    sub_terrains={
      "perlin_noise": perlin_noise(),
      "discrete_obstacles": discrete_obstacles(),
      "random_rough": random_rough(),
    },
  )


def walter_terrains_cfg() -> TerrainGeneratorCfg:
  return TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=15,  # difficulty resolution
    num_cols=20,  # ignored when curriculum=True
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    add_lights=True,
    sub_terrains={
      "discrete_obstacles": discrete_obstacles(
        proportion=0.20,
        obstacle_width_range=(0.2, 0.8),
        obstacle_height_range=(0.03, 0.15),
        num_obstacles=60,
        platform_width=1.0,
        border_width=0.25,
      ),
      "random_spread_boxes": random_spread_boxes(
        proportion=0.20,
        num_boxes=100,
        box_width_range=(0.1, 0.6),
        box_length_range=(0.1, 1.2),
        box_height_range=(0.05, 0.28),
        box_yaw_range=(0.0, 360.0),
        add_floor=True,
        platform_width=1.0,
        border_width=0.25,
      ),
      "tilted_grid": tilted_grid(
        proportion=0.15,
        grid_width=0.5,
        tilt_range_deg=15.0,
        height_range=0.18,
        platform_width=1.5,  # must cover every skipped 0.5 m tile, else a moat
        border_width=0.25,
        floor_depth=2.0,
      ),
      "random_stairs": random_stairs(
        proportion=0.15,
        step_width=0.30,
        step_height_range=(0.08, 0.22),
        platform_width=1.0,
        border_width=0.25,
      ),
      "random_ledges": random_stairs(
        proportion=0.10,
        step_width=0.80,
        step_height_range=(0.12, 0.28),
        platform_width=1.0,
        border_width=0.25,
      ),
      "pyramid_stairs_inv": pyramid_stairs_inv(
        proportion=0.15,
        step_height_range=(0.05, 0.23),
        step_width=0.30,
      ),
      "random_rough": random_rough(
        proportion=0.05, noise_range=(0.02, 0.08), scale_with_difficulty=True
      ),
    },
  )


# scenes built from converted USD assets. one fixed layout each, so no curriculum
def loading_dock_terrains_cfg() -> TerrainGeneratorCfg:
  return TerrainGeneratorCfg(
    size=(20.0, 10.0),
    border_width=5.0,
    num_rows=1,
    num_cols=1,
    seed=0,  # same gravel every time
    sub_terrains={"loading_dock": LoadingDockCfg()},
  )


def urban_ruins_terrains_cfg() -> TerrainGeneratorCfg:
  return TerrainGeneratorCfg(
    size=(20.0, 10.0),
    border_width=5.0,
    num_rows=1,
    num_cols=1,
    seed=0,  # same debris every time
    sub_terrains={"urban_ruins": UrbanRuinsCfg()},
  )
