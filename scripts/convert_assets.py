"""Convert USD assets into MJCF files that mjlab can load.

    uv run python scripts/convert_assets.py            # convert everything in ASSETS
    uv run python scripts/convert_assets.py pallet     # convert one asset

For each asset this downloads the USD file, then writes to
src/unitree_vision_rl/sim_assets/<name>/:

    <name>.xml      the MJCF to load, including the contact shapes
    <name>_0.obj    what you see (never collides), one file per material
    <texture>.png   how it looks, if it has textures

To add an asset, add an entry to ASSETS and run the script.

Contact shapes are built separately from the visible mesh. MuJoCo wraps each colliding
mesh in its convex hull, which would turn a staircase into one solid wedge.
"""

import re
import sys
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin

import mujoco
import numpy as np
import trimesh
from PIL import Image
from pxr import Sdf, Usd, UsdGeom

OUT_DIR = Path(__file__).parents[1] / "src/unitree_vision_rl/sim_assets"
CACHE_DIR = Path.home() / ".cache/unitree_vision_rl/usd"

HUGGING_FACE = "https://huggingface.co/datasets"
WAREHOUSE = f"{HUGGING_FACE}/nvidia/PhysicalAI-SimReady-Warehouse-01/resolve/main/Props"
SIMREADY = f"{HUGGING_FACE}/nvidia/simready-assets/resolve/main"
PHYSICL = f"{HUGGING_FACE}/physicl/simready-assets/resolve/main"
FORGECAD = f"{HUGGING_FACE}/ForgeCAD/simready-assets/resolve/main"
URBANVERSE = f"{HUGGING_FACE}/UCLA-VAIL/UrbanVerse-SimReady-Validated/resolve/main"

VISUAL_GROUP = 2
COLLISION_GROUP = 4  # Not used by the robot, and hidden by default in the viewer.
MIN_PART = 0.05  # Contact ignores parts smaller than this, in meters, such as bolts.
MIN_THICKNESS = 0.001  # Contact also ignores parts thinner than this, such as labels.


@dataclass
class Asset:
  url: str
  """USD file to download."""
  meshes: dict[str, tuple[float, float, float] | str]
  """Which meshes to keep: {regex on the mesh name: its color, or its texture file next to
  the USD file}. A mesh with several materials counts as one mesh per material."""
  collision: str
  """"box": one box around the asset.
  "parts": a fitted box around each separate part.
  "hulls": a tight convex wrap around each separate part.
  "pieces": like "hulls", but hollow or bent parts are split up first."""
  added_boxes: list[tuple] = field(default_factory=list)
  """Boxes the USD file doesn't have, as (low corner, high corner) in the converted asset's
  coordinates. Each one is both visible and solid."""
  added_color: tuple[float, float, float] = (0.5, 0.5, 0.5)
  tolerance: float = 0.04
  """How far "pieces" may stray from the mesh, in meters. Smaller means more pieces."""
  detail: float = 0.0
  """Merge points closer than this, in meters. For meshes with far too many triangles."""
  texture_size: int = 512
  """Shrink textures to this many pixels, to keep the files small."""


# The warehouse stairs have open steps, which legs slip through. These panels close the
# front of each of the 8 steps and the landing: (x of the panel, bottom, top).
STEP_FRONTS = [
  (-1.73 + 0.22 * i, max(0.0, 0.15 * i - 0.04), 0.06 + 0.15 * i if i < 8 else 1.30)
  for i in range(9)
]

ASSETS = {
  # Loading dock. The outside stairs are one part of a whole building module, so this
  # picks out their meshes.
  "stairs": Asset(
    url=f"{WAREHOUSE}/modular/Modular_Warehouse/Props/Source/sm_warehouse_a01_h10m_straight90_01.usd",
    meshes={"_steps_01$": (0.35, 0.36, 0.38), "_ladder_01$": (0.75, 0.75, 0.72)},
    collision="parts",
    added_boxes=[
      ((x, -0.334, low), (x + 0.02, 1.056, high)) for x, low, high in STEP_FRONTS
    ],
    added_color=(0.35, 0.36, 0.38),
  ),
  "pallet": Asset(
    url=f"{WAREHOUSE}/general/SM_BlockPallet_A03_WoodNewA_01/SM_BlockPallet_A03_WoodNewA_01.usd",
    meshes={"_Body$": "materials/textures/Wood_New_A/T_Wood_New_A1_Albedo.png"},
    collision="parts",
  ),
  "tall_pallet": Asset(
    url=f"{WAREHOUSE}/general/Pallet_A1/Pallet_A1.usd",
    meshes={"Pallet_A1": "materials/textures/T_Pallet_A1_Albedo.png"},
    collision="parts",
    # The gaps between the top boards are just wide enough to trap a foot, so close them.
    added_boxes=[
      ((-0.6, low, 0.172), (0.6, high, 0.206))
      for low, high in [(-0.248, -0.175), (-0.035, 0.031), (0.171, 0.247)]
    ],
    added_color=(0.40, 0.31, 0.23),
  ),
  "slatted_pallet": Asset(
    url=f"{SIMREADY}/pallet_drum_wood_recycled_a06/simready_usd/sm_pallet_drum_wood_recycled_a06_01.usd",
    meshes={"wood": "Textures/T_Wood_Recycled_A1_Albedo.png"},
    collision="hulls",
  ),
  "guard_rail": Asset(
    url=f"{WAREHOUSE}/general/RampLong_A1/RampLong_A1.usd",
    meshes={"RampLong_A1": "materials/textures/T_RampLong_A1_Albedo.png"},
    collision="pieces",
  ),
  "fence": Asset(
    url=f"{PHYSICL}/fence_d54e9441/usd/fence_d54e9441.usda",
    meshes={"^A_": "layers/textures/a_d.png"},
    collision="pieces",
  ),
  "curb": Asset(
    url=f"{PHYSICL}/concrete_paver_79371423/usd/concrete_paver_79371423.usda",
    meshes={"^A_": "layers/textures/a_d.png"},
    collision="hulls",
  ),
  "balance_beam": Asset(
    url=f"{FORGECAD}/balance_beam_set/simready_usd/balance_beam_set.usda",
    meshes={
      "^(Beam|LeftFoot|RightFoot)_mesh": "textures/wood.png",
      "^StoneAmber": "textures/amber.png",
      "^StoneTeal": "textures/teal.png",
      "^StoneCoral": "textures/coral.png",
    },
    collision="hulls",
    detail=0.008,
  ),
  # Rubble, used by both scenes.
  "stone": Asset(
    url=f"{PHYSICL}/concrete_paver_d72a406a/usd/concrete_paver_d72a406a.usda",
    meshes={"^A_": "layers/textures/a_d.png"},
    collision="pieces",
  ),
  "rubble": Asset(
    url=f"{PHYSICL}/rubble_69ad2afd/usd/rubble_69ad2afd.usda",
    meshes={"^A_": "layers/textures/a_d.png"},
    collision="pieces",
  ),
  "small_rubble": Asset(
    url=f"{PHYSICL}/rubble_fbd981bb/usd/rubble_fbd981bb.usda",
    meshes={"^A_": "layers/textures/a_d.png"},
    collision="pieces",
    tolerance=0.015,
  ),
  "broken_concrete": Asset(
    url=f"{PHYSICL}/rubble_b56c505f/usd/rubble_b56c505f.usda",
    meshes={"^A_": "layers/textures/a_d.png"},
    collision="pieces",
  ),
  # Urban ruins.
  "slab": Asset(  # One floor slab out of a stack.
    url=f"{PHYSICL}/hollow_core_slab_stack_9150768b/usd/hollow_core_slab_stack_9150768b.usda",
    meshes={"^A_01": "layers/textures/a_d.png"},
    collision="pieces",
  ),
  "column": Asset(
    url=f"{PHYSICL}/concrete_column_fc06df39/usd/concrete_column_fc06df39.usda",
    meshes={"^A_": "layers/textures/a_d.png", "^B_": "layers/textures/b_d.png"},
    collision="pieces",
  ),
  "compound_wall": Asset(
    url=f"{URBANVERSE}/urbanverse_fence_05d4120e/usd/urbanverse_fence_05d4120e.usd",
    meshes={
      "concrete_bot": "textures/Image_3.jpg",
      "concrete_mid": "textures/Image_6.jpg",
      "concrete_top": "textures/Image_9.jpg",
      "supports": "textures/Image_0.jpg",
      "barb_wire": (0.35, 0.32, 0.29),
    },
    collision="parts",
    detail=0.01,
  ),
  "portal": Asset(
    url=f"{URBANVERSE}/urbanverse_gate_4d899788/usd/urbanverse_gate_4d899788.usd",
    meshes={"^Arch$": "textures/Image_0.png", "^Arch_Lights$": (0.45, 0.06, 0.05)},
    collision="pieces",
  ),
  "broken_barrier": Asset(
    url=f"{URBANVERSE}/urbanverse_jersey_barrier_08a95af0/usd/urbanverse_jersey_barrier_08a95af0.usd",
    meshes={"mesh": "textures/Image_0.jpg"},
    collision="pieces",
    detail=0.02,
    texture_size=1024,
  ),
  "old_barrier": Asset(
    url=f"{URBANVERSE}/urbanverse_jersey_barrier_97417263/usd/urbanverse_jersey_barrier_97417263.usd",
    meshes={"mesh": "textures/Image_0.png"},
    collision="pieces",
  ),
  "rusty_barrier": Asset(
    url=f"{URBANVERSE}/urbanverse_jersey_barrier_b3e3d306/usd/urbanverse_jersey_barrier_b3e3d306.usd",
    meshes={"Concrete": "textures/Image_3.png", "Rust": (0.36, 0.20, 0.12)},
    collision="pieces",
  ),
  "concrete_block": Asset(
    url=f"{URBANVERSE}/urbanverse_jersey_barrier_72b6c1b0/usd/urbanverse_jersey_barrier_72b6c1b0.usd",
    meshes={"mesh": "textures/Image_0.png"},
    collision="parts",
  ),
  "drum": Asset(
    url=f"{URBANVERSE}/urbanverse_barrel_or_bucket_c43874da/usd/urbanverse_barrel_or_bucket_c43874da.usd",
    meshes={"mesh": "textures/Image_0.png"},
    collision="pieces",
  ),
  "wood_crate": Asset(
    url=f"{URBANVERSE}/urbanverse_barrel_or_bucket_c9c50046/usd/urbanverse_barrel_or_bucket_c9c50046.usd",
    meshes={"mesh": "textures/Image_0.png"},
    collision="pieces",
  ),
  "field_radio": Asset(
    url=f"{URBANVERSE}/urbanverse_control_cabinets_6ab04bbd/usd/urbanverse_control_cabinets_6ab04bbd.usd",
    meshes={
      "subset_1": "textures/Image_3.jpg",
      "subset_2": "textures/Image_6.jpg",
      "subset_3": "textures/Image_0.jpg",
    },
    collision="hulls",
  ),
  "armored_truck": Asset(
    url=f"{URBANVERSE}/urbanverse_suv_1cb03f6e/usd/urbanverse_suv_1cb03f6e.usd",
    meshes={"mesh": "textures/Image_0.png"},
    collision="hulls",
    detail=0.03,
    texture_size=1024,
  ),
  "wrecked_truck": Asset(
    url=f"{URBANVERSE}/urbanverse_pickup_truck_aa1ff58f/usd/urbanverse_pickup_truck_aa1ff58f.usd",
    meshes={
      "^Main$": "textures/Image_4.jpg",
      "^Weels$": "textures/Image_14.jpg",
      "^headlight$": "textures/Image_18.jpg",
      "^(Main1|material)$": "textures/Image_8.jpg",
      "^(Glass|Mirror|panel)$": (0.07, 0.07, 0.07),
    },
    collision="hulls",
  ),
}


def download(url: str) -> Path:
  path = CACHE_DIR / url.split("/datasets/")[-1].replace("/resolve/main", "")
  if not path.exists():
    print(f"  downloading {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    urllib.request.urlretrieve(url, partial)
    partial.rename(path)
  return path


def download_usd(url: str) -> Path:
  """Download a USD file and the other USD files it is made of."""
  path = download(url)
  for other in Sdf.Layer.FindOrOpen(str(path)).GetCompositionAssetDependencies():
    if re.search(r"\.usd[ac]?$", other):
      download_usd(urljoin(url, other))
  return path


def read_mesh(prim, meters_per_unit: float, looks: dict):
  """Yield (color or texture, points, UVs) for each material of a mesh that is in `looks`.

  Points are in meters, with shape (triangles, 3 corners, xyz). UVs are None, or have shape
  (triangles, 3 corners, 2).
  """
  mesh = UsdGeom.Mesh(prim)
  subsets = UsdGeom.Subset.GetAllGeomSubsets(mesh)
  materials = [
    (look, material)
    for material in subsets or [mesh]
    for pattern, look in looks.items()
    if re.search(pattern, material.GetPrim().GetName())
  ]
  if not materials:
    return

  points = np.array(mesh.GetPointsAttr().Get(), dtype=float)
  transform = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
  points = (np.c_[points, np.ones(len(points))] @ transform)[:, :3] * meters_per_unit

  corners = np.array(mesh.GetFaceVertexIndicesAttr().Get())
  counts = np.array(mesh.GetFaceVertexCountsAttr().Get())

  # Split each polygon into a fan of triangles. These index into `corners`.
  triangles, polygon, start = [], [], 0
  for i, count in enumerate(counts):
    triangles += [(start, start + k, start + k + 1) for k in range(1, count - 1)]
    polygon += [i] * (count - 2)
    start += count
  triangles = np.array(triangles)

  uv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
  uv = np.array(uv.ComputeFlattened()) if uv and uv.HasValue() else None
  if uv is not None and len(uv) != len(corners):
    uv = uv[corners] if len(uv) == len(points) else None

  for look, material in materials:
    corner = triangles
    if subsets:
      corner = triangles[np.isin(polygon, material.GetIndicesAttr().Get())]
    yield look, points[corners[corner]], None if uv is None else uv[corner]


def simplify(points: np.ndarray, uv: np.ndarray | None, cell: float):
  """Merge points that are closer than `cell`, and drop the triangles that collapse."""
  flat = points.reshape(-1, 3)
  _, group = np.unique((flat / cell).round(), axis=0, return_inverse=True)
  group = group.reshape(-1)
  total = np.stack([np.bincount(group, flat[:, axis]) for axis in range(3)], axis=1)
  merged = (total / np.bincount(group)[:, None])[group].reshape(-1, 3, 3)

  corners = np.sort(group.reshape(-1, 3), axis=1)
  _, first = np.unique(corners, axis=0, return_index=True)
  keep = first[(np.diff(corners[first], axis=1) > 0).all(axis=1)]
  return merged[keep], None if uv is None else uv[keep]


def write_obj(path: Path, points: np.ndarray, uv: np.ndarray | None) -> None:
  def shared(rows):  # Store repeated rows once, to keep files small.
    rows = rows.reshape(-1, rows.shape[-1]).round(4)
    unique, index = np.unique(rows, axis=0, return_inverse=True)
    return unique, index.reshape(-1, 3) + 1  # OBJ counts from 1.

  verts, v = shared(points)
  lines = [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in verts]
  if uv is None:
    lines += [f"f {a} {b} {c}" for a, b, c in v]
  else:
    coords, t = shared(uv)
    lines += [f"vt {a:.4f} {b:.4f}" for a, b in coords]
    lines += [
      f"f {a}/{d} {b}/{e} {c}/{f}" for (a, b, c), (d, e, f) in zip(v, t, strict=True)
    ]
  path.write_text("\n".join(lines) + "\n")


def split_parts(points: np.ndarray) -> list[trimesh.Trimesh]:
  """The separate parts of a mesh, without tiny or paper-thin ones."""
  corners = np.arange(len(points) * 3).reshape(-1, 3)
  mesh = trimesh.Trimesh(points.reshape(-1, 3), corners)  # Joins shared corners.
  parts = mesh.split(only_watertight=False)
  return [p for p in parts if is_solid(p.vertices)]


def is_solid(points: np.ndarray) -> bool:
  """Whether these points are big enough, and not all on one plane or line."""
  if len(points) < 4 or np.ptp(points, axis=0).max() < MIN_PART:
    return False
  spread = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
  return spread[2] / len(points) ** 0.5 > MIN_THICKNESS / 2


def part_boxes(points: np.ndarray) -> list[dict]:
  """One box per separate part of the mesh, so the gaps between parts stay open."""
  boxes = []
  for part in split_parts(points):
    size = np.ptp(part.vertices, axis=0)

    # A flat plate that isn't a rectangle, like the landing: one box per rectangle.
    plates = flat_rectangles(part.triangles)
    bottom = part.vertices[:, 2].min()
    plates = plates[plates[:, 4] > bottom + MIN_THICKNESS]
    if len(plates) > 1:
      for x0, y0, x1, y1, top in plates:
        low, high = np.array([x0, y0, bottom]), np.array([x1, y1, top])
        boxes.append(dict(pos=(low + high) / 2, size=(high - low) / 2))
      continue

    # Anything else: a box around it, tilted if that fits much better.
    to_origin, tilted_size = trimesh.bounds.oriented_bounds(part)
    if np.prod(size) < 1.2 * np.prod(tilted_size):
      boxes.append(dict(pos=part.bounds.mean(axis=0), size=size / 2))
    else:
      pose = np.linalg.inv(to_origin)
      quat = np.zeros(4)
      mujoco.mju_mat2Quat(quat, pose[:3, :3].flatten())
      boxes.append(dict(pos=pose[:3, 3], size=tilted_size / 2, quat=quat))
  return boxes


def flat_rectangles(triangles: np.ndarray) -> np.ndarray:
  """The large upward-facing rectangles, as rows of (x0, y0, x1, y1, z)."""
  normal = np.cross(
    triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
  )
  area = np.linalg.norm(normal, axis=1) / 2
  corners = triangles[(area > 0.01) & (normal[:, 2] > 0.98 * 2 * area)]

  # The two triangles of a rectangle share their bounding box, so this merges them.
  low, high = corners.min(axis=1), corners.max(axis=1)
  return np.unique(np.c_[low[:, :2], high].round(2), axis=0)


def split_convex(points: np.ndarray, tolerance: float) -> list[np.ndarray]:
  """Split each part of a mesh into convex pieces that follow its shape."""
  import coacd  # Has to load after pxr. The other way around crashes Python.

  coacd.set_log_level("error")
  pieces, known = [], {}
  for part in split_parts(points):
    # Parts often repeat, like the posts of a fence, so only split each shape once.
    corner = part.bounds[0]
    shape = part.vertices - corner
    key = shape.round(3).tobytes()
    if key not in known:
      # Without "off", coacd rebuilds the surface first, which thickens it by a few cm.
      known[key] = coacd.run_coacd(
        coacd.Mesh(shape, part.faces),
        threshold=tolerance,
        real_metric=True,
        preprocess_mode="off",
      )
    pieces += [piece + corner for piece, _ in known[key] if is_solid(piece)]
  return pieces


def agreement(model: mujoco.MjModel, size: np.ndarray, rays: int = 500) -> float:
  """Look at the asset from six sides. How often do sight and touch meet it within 2 cm?"""
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  rng = np.random.default_rng(0)
  low = np.array([-size[0] / 2, -size[1] / 2, 0])
  matches = 0
  for axis in range(3):
    for direction in (1.0, -1.0):
      ray = np.zeros(3)
      ray[axis] = direction
      for start in rng.uniform(low, low + size, (rays, 3)):
        start[axis] -= 10 * direction
        seen, touched = (
          mujoco.mj_ray(
            model, data, start, ray, np.arange(6) == group, 1, -1, np.zeros(1, np.int32)
          )
          for group in (VISUAL_GROUP, COLLISION_GROUP)
        )
        matches += abs(seen - touched) < 0.02
  return matches / (6 * rays)


def convert(name: str, asset: Asset) -> None:
  print(name)
  out = OUT_DIR / name
  out.mkdir(parents=True, exist_ok=True)

  # 1. Read the USD.
  stage = Usd.Stage.Open(str(download_usd(asset.url)))
  if UsdGeom.GetStageUpAxis(stage) != "Z":
    raise ValueError(f"{name}: only Z-up USD files are supported")
  scale = UsdGeom.GetStageMetersPerUnit(stage)
  visible = defaultdict(list)
  for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
    if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputePurpose() != "guide":
      for look, points, uv in read_mesh(prim, scale, asset.meshes):
        visible[look].append((points, uv))
  if not visible:
    raise ValueError(f"{name}: no mesh matches {list(asset.meshes)}")

  # 2. Move it so it is centered on x and y, with its lowest point at z = 0.
  corners = np.concatenate([p.reshape(-1, 3) for m in visible.values() for p, _ in m])
  low, high = corners.min(axis=0), corners.max(axis=0)
  center = np.array([*(low + high)[:2] / 2, low[2]])
  size = high - low

  # 3. Build the MJCF: first everything you see, with one mesh per color or texture.
  spec = mujoco.MjSpec()
  spec.modelname = name
  boxes, hulls = [], []
  for i, (look, meshes) in enumerate(visible.items()):
    points = np.concatenate([points for points, _ in meshes]) - center
    uv = None
    material = spec.add_material(name=f"material_{i}")
    if isinstance(look, str):
      uv = np.concatenate([uv for _, uv in meshes])
      texture = Path(look).stem
      image = Image.open(download(urljoin(asset.url, look))).convert("RGB")
      image.thumbnail((asset.texture_size, asset.texture_size))
      image.quantize(256).save(out / f"{texture}.png", optimize=True)
      spec.add_texture(
        name=texture, type=mujoco.mjtTexture.mjTEXTURE_2D, file=f"{texture}.png"
      )
      material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture
    else:
      material.rgba = (*look, 1)

    seen = simplify(points, uv, asset.detail) if asset.detail else (points, uv)
    write_obj(out / f"{name}_{i}.obj", *seen)
    # Static scenery needs no mass, and "shell" accepts meshes that are not watertight.
    spec.add_mesh(
      name=f"{name}_{i}",
      file=f"{name}_{i}.obj",
      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
    )
    spec.worldbody.add_geom(
      name=f"visual_{i}",
      type=mujoco.mjtGeom.mjGEOM_MESH,
      meshname=f"{name}_{i}",
      material=material.name,
      group=VISUAL_GROUP,
      contype=0,
      conaffinity=0,
    )

    if asset.collision == "parts":
      boxes += part_boxes(points)
    elif asset.collision == "hulls":
      hulls += [part.vertices for part in split_parts(points)]
    elif asset.collision == "pieces":
      hulls += split_convex(points, asset.tolerance)

  for i, corners in enumerate(asset.added_boxes):
    low, high = np.array(corners)
    boxes.append(dict(pos=(low + high) / 2, size=(high - low) / 2))
    spec.worldbody.add_geom(
      name=f"added_{i}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      rgba=(*asset.added_color, 1),
      group=VISUAL_GROUP,
      contype=0,
      conaffinity=0,
      **boxes[-1],
    )

  # 4. Then everything you can touch. MuJoCo wraps each set of points in a convex hull.
  if asset.collision == "box":
    boxes = [dict(pos=(0, 0, size[2] / 2), size=size / 2)]
  contacts = [dict(type=mujoco.mjtGeom.mjGEOM_BOX, **box) for box in boxes]
  for i, points in enumerate(hulls):
    hull = trimesh.convex.convex_hull(points).vertices.round(4)
    spec.add_mesh(
      name=f"hull_{i}",
      uservert=hull.flatten(),
      maxhullvert=64,
      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
    )
    contacts.append(dict(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"hull_{i}"))
  for i, contact in enumerate(contacts):
    spec.worldbody.add_geom(
      name=f"collision_{i}",
      group=COLLISION_GROUP,
      rgba=(0.2, 0.6, 0.2, 0.4),
      **contact,
    )

  # 5. Save, then load it back to make sure it works.
  spec.assets = {
    f.name: f.read_bytes() for f in out.iterdir() if f.suffix in (".obj", ".png")
  }
  spec.compile()
  xml = out / f"{name}.xml"
  xml.write_text(spec.to_xml())
  model = mujoco.MjModel.from_xml_path(str(xml))
  print(
    f"  {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} m, {len(contacts)} contact shapes, "
    f"{agreement(model, size):.0%} match between sight and touch"
  )


if __name__ == "__main__":
  for asset_name in sys.argv[1:] or ASSETS:
    convert(asset_name, ASSETS[asset_name])
