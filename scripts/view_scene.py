"""Show a scene and the Go2 in a web browser.

uv run scripts/view_scene.py loading_dock
uv run scripts/view_scene.py urban_ruins
"""

import sys

import mujoco
import viser
from mjlab.scene import Scene, SceneCfg
from mjlab.terrains import TerrainEntityCfg
from mjviser import Viewer

from unitree_vision_rl.terrain_cfgs import (
  loading_dock_terrains_cfg,
  urban_ruins_terrains_cfg,
)
from unitree_vision_rl.unitree_go2.unitree_go2 import get_go2_robot_cfg

SCENES = {
  "loading_dock": loading_dock_terrains_cfg,
  "urban_ruins": urban_ruins_terrains_cfg,
}


def main() -> None:
  if len(sys.argv) != 2 or sys.argv[1] not in SCENES:
    sys.exit(f"Choose a scene: {', '.join(SCENES)}")

  terrain = TerrainEntityCfg(
    terrain_type="generator", terrain_generator=SCENES[sys.argv[1]]()
  )
  scene = Scene(
    SceneCfg(terrain=terrain, entities={"robot": get_go2_robot_cfg()}), device="cpu"
  )
  model = scene.compile()
  data = mujoco.MjData(model)
  start = scene.terrain.terrain_origins[0, 0].numpy()

  def reset(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_resetDataKeyframe(model, data, 0)  # The Go2's standing pose.
    data.qpos[:3] += start
    mujoco.mj_forward(model, data)

  def hold_still(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """No physics here. To see a policy move, use `uv run play`."""

  reset(model, data)
  server = viser.ViserServer()
  server.initial_camera.position = (-5, -7, 5)
  server.initial_camera.look_at = (3, 0, 0)
  Viewer(model, data, step_fn=hold_still, reset_fn=reset, server=server).run()


if __name__ == "__main__":
  main()
