"""Helpers for building terrains out of the converted assets in sim_assets/."""

from pathlib import Path

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import TerrainGeometry
from scipy.ndimage import gaussian_filter

SIM_ASSETS = Path(__file__).parent / "sim_assets"

# geom groups a height scanner should see: ground (0) and the assets' contact shapes (4)
SCAN_GROUPS = (0, 4)

RGB = mujoco.mjtTextureRole.mjTEXROLE_RGB


def add_asset(
  spec: mujoco.MjSpec, name: str, pos, yaw: float = 0, pitch: float = 0, roll: float = 0
) -> list[TerrainGeometry]:
  """Add a converted asset to the terrain. Angles are in degrees."""
  folder = SIM_ASSETS / name
  asset = mujoco.MjSpec.from_file(str(folder / f"{name}.xml"))

  # load the meshes and textures once, however many copies are placed
  if spec.mesh(f"{name}/{asset.meshes[0].name}") is None:
    for texture in asset.textures:
      file = str(folder / texture.file)
      spec.add_texture(name=f"{name}/{texture.name}", type=texture.type, file=file)
    for old in asset.materials:
      material = spec.add_material(name=f"{name}/{old.name}", rgba=old.rgba)
      if old.textures[RGB]:
        material.textures[RGB] = f"{name}/{old.textures[RGB]}"
    for old in asset.meshes:
      mesh = spec.add_mesh(name=f"{name}/{old.name}", inertia=old.inertia)
      mesh.maxhullvert = old.maxhullvert
      if old.file:
        mesh.file = str(folder / old.file)
      else:
        mesh.uservert = old.uservert

  rotation = np.zeros(4)
  mujoco.mju_euler2Quat(rotation, np.radians([yaw, pitch, roll]), "zyx")

  # foot contact sensors only look at the body named "terrain", so everything goes there
  body = spec.body("terrain")
  geometries = []
  for old in asset.geoms:
    offset, quat = np.zeros(3), np.zeros(4)
    mujoco.mju_rotVecQuat(offset, old.pos, rotation)
    mujoco.mju_mulQuat(quat, rotation, old.quat)
    geom = body.add_geom(
      name=f"{name}/{len(body.geoms)}",
      type=old.type,
      size=old.size,
      pos=np.array(pos) + offset,
      quat=quat,
      group=old.group,
      contype=old.contype,
      conaffinity=old.conaffinity,
      rgba=old.rgba,
    )
    if old.meshname:
      geom.meshname = f"{name}/{old.meshname}"
    if old.material:
      geom.material = f"{name}/{old.material}"
    geometries.append(TerrainGeometry(geom=geom))
  return geometries


def add_box(spec: mujoco.MjSpec, low, high, color) -> TerrainGeometry:
  """Add a solid box between two corners."""
  low, high = np.array(low), np.array(high)
  geom = spec.body("terrain").add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=(low + high) / 2,
    size=(high - low) / 2,
    rgba=color,
  )
  return TerrainGeometry(geom=geom, color=color)


def add_ground(
  spec: mujoco.MjSpec, corner, size, heights: np.ndarray, colors: np.ndarray
) -> TerrainGeometry:
  """Add uneven ground. Heights are in meters, and both arrays are indexed [y, x]."""
  name = f"ground_{len(spec.hfields)}"
  low, high = heights.min(), heights.max()
  spec.add_hfield(
    name=name,
    size=(size[0] / 2, size[1] / 2, high - low, 1.0),
    nrow=heights.shape[0],
    ncol=heights.shape[1],
    userdata=((heights - low) / (high - low)).flatten(),
  )
  texture = spec.add_texture(
    name=name,
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    height=colors.shape[0],
    width=colors.shape[1],
    nchannel=3,
  )
  texture.data = np.flipud(colors).astype(np.uint8).tobytes()
  spec.add_material(name=name).textures[RGB] = name
  geom = spec.body("terrain").add_geom(
    type=mujoco.mjtGeom.mjGEOM_HFIELD,
    hfieldname=name,
    material=name,
    pos=(corner[0] + size[0] / 2, corner[1] + size[1] / 2, low),
  )
  return TerrainGeometry(geom=geom)


def bumps(shape, smoothness: float, rng: np.random.Generator) -> np.ndarray:
  """Smooth random bumps between -1 and 1. Smoothness is their size, in cells."""
  noise = gaussian_filter(rng.standard_normal(shape), smoothness)
  return noise / np.abs(noise).max()
