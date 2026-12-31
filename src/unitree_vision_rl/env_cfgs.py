"""Unitree Go2 velocity environment configurations."""

import math
from copy import deepcopy
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
  CameraSensorCfg,
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  RayCastSensorCfg,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.manipulation.mdp.observations import camera_depth
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.config import *

from unitree_vision_rl.loading_dock import loading_dock_terrain_cfg
from unitree_vision_rl.scene_assets import SCAN_GROUPS
from unitree_vision_rl.terrain_cfgs import *
from unitree_vision_rl.unitree_go2.mdp import mdp as custom_mdp
from unitree_vision_rl.unitree_go2.tasks import create_velocity_env_cfg
from unitree_vision_rl.unitree_go2.unitree_go2 import *
from unitree_vision_rl.urban_ruins import urban_ruins_terrain_cfg

# Go2 naming
BASE_BODY = "base_link"
LEGS = ("front_right", "front_left", "hind_right", "hind_left")

SITE_NAMES = tuple(f"{leg}_foot" for leg in LEGS)
FOOT_GEOMS = tuple(f"{leg}_foot_collision" for leg in LEGS)


##################
# rough env config
##################
def unitree_go2_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = create_velocity_env_cfg()  # full config to track velo commands

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500

  # full collision
  robot_cfg = get_go2_robot_cfg()
  robot_cfg.collisions = (FULL_COLLISION,)
  cfg.scene.entities = {"robot": robot_cfg}

  # point the terrain raycast at the Go2 base
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      assert isinstance(sensor.frame, ObjRef)
      sensor.frame.name = BASE_BODY

  # wire the per-foot height scan to the Go2 foot sites
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "foot_height_scan":
      assert isinstance(sensor, TerrainHeightSensorCfg)
      sensor.frame = tuple(
        ObjRef(type="site", name=s, entity="robot") for s in SITE_NAMES
      )
      sensor.pattern = RingPatternCfg.single_ring(radius=0.04, num_samples=4)

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=FOOT_GEOMS, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )

  nonfoot_ground_cfg = ContactSensorCfg(
    name="nonfoot_ground_touch",
    primary=ContactMatch(
      mode="geom",
      entity="robot",
      # All collision geoms...
      # pattern=r".*_collision$",
      # ...except the feet.
      exclude=FOOT_GEOMS,
      pattern=r"^(.*_torso|.*_hip|.*_thigh)_collision$",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    nonfoot_ground_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = GO2_ACTION_SCALE

  cfg.viewer.body_name = BASE_BODY
  cfg.viewer.distance = 1.5
  cfg.viewer.elevation = -10.0

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
  cfg.events["base_com"].params["asset_cfg"].body_names = (BASE_BODY,)

  # rewards
  cfg.rewards["pose"].params["std_standing"] = {
    r".*_(hip|thigh)_joint": 0.05,
    r".*_calf_joint": 0.1,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    r".*_(hip|thigh)_joint": 0.3,
    r".*_calf_joint": 0.6,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*_(hip|thigh)_joint": 0.3,
    r".*_calf_joint": 0.6,
  }

  cfg.rewards["upright"].params["asset_cfg"].body_names = (BASE_BODY,)
  cfg.rewards["upright"].params["terrain_sensor_names"] = ("terrain_scan",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (BASE_BODY,)

  for reward_name in ("foot_clearance", "foot_slip"):
    # cfg.rewards["foot_clearance"].weight = -0.5
    # cfg.rewards["foot_clearance"].params["target_height"] = 0.12
    # cfg.rewards["foot_swing_height"].weight = -0.1
    # cfg.rewards["foot_swing_height"].params["target_height"] = 0.12

    cfg.rewards[reward_name].params["asset_cfg"].site_names = SITE_NAMES

  cfg.rewards["body_ang_vel"].weight = 0.0
  cfg.rewards["angular_momentum"].weight = 0.0
  cfg.rewards["air_time"].weight = 0.0

  # terminations
  cfg.terminations["fell_over"] = TerminationTermCfg(
    func=mdp.bad_orientation,
    params={"limit_angle": math.radians(70.0)},
  )
  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": nonfoot_ground_cfg.name},
  )

  # velocity commands
  cmd = cfg.commands["twist"]
  assert isinstance(cmd, UniformVelocityCommandCfg)
  cmd.viz.z_offset = 0.5

  # play back
  if play:
    # infinite episode length for playing back
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.curriculum = {}

    if (
      cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None
    ):
      cfg.scene.terrain.terrain_generator.curriculum = False
      cfg.scene.terrain.terrain_generator.num_cols = 5
      cfg.scene.terrain.terrain_generator.num_rows = 5
      cfg.scene.terrain.terrain_generator.border_width = 10.0

      # adding same seed when playing back to test perception vs blind
      # cfg.scene.terrain.terrain_generator.seed = 40

  return cfg


##################
# flat env config
##################
def unitree_go2_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree Go2 flat terrain velocity configuration."""
  cfg = unitree_go2_rough_env_cfg(play=play)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  # switch to flat terrain
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # No terrain to scan on flat ground.
  remove_sensors = {"terrain_scan", "nonfoot_ground_touch"}
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name not in remove_sensors
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]
  cfg.rewards["upright"].params.pop("terrain_sensor_names", None)

  cfg.terminations.pop("illegal_contact", None)
  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.terminations["fell_over"] = TerminationTermCfg(
    func=mdp.bad_orientation,
    params={"limit_angle": math.radians(70.0)},
  )

  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-1.5, 2.0)
    twist_cmd.ranges.ang_vel_z = (-0.7, 0.7)

  return cfg


#######################
# rough blind env config
#######################
def unitree_go2_rough_blind_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2_rough_env_cfg(play=play)

  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]

  if play:
    cfg.sim.nconmax = None

    # adding same seed when playing back to test perception vs blind
    # cfg.scene.terrain.terrain_generator.seed = 40

  return cfg


#######################
# medium rough env config
#######################
def unitree_go2_rough_medium_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2_rough_env_cfg(play=play)

  cfg.scene.terrain.terrain_generator = medium_terrains_cfg()

  if play:
    tg = cfg.scene.terrain.terrain_generator
    tg.curriculum = False
    tg.num_cols = 5
    tg.num_rows = 5
    tg.border_width = 10.0
    cfg.sim.nconmax = None

  return cfg


def unitree_go2_finetune_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2_rough_env_cfg(play=play)

  cfg.scene.terrain.terrain_generator = teacher_terrains_cfg()

  # cfg.rewards["air_time"].weight = 0.15
  # cfg.rewards["body_ang_vel"].weight = -0.5
  cfg.rewards["foot_clearance"].weight = -1.0
  cfg.rewards["foot_swing_height"].weight = -0.05

  # body domain randomization, sampled once per env at startup
  cfg.events["pd_gains"] = EventTermCfg(
    func=dr.pd_gains,
    mode="startup",
    params={
      "kp_range": (0.8, 1.2),
      "kd_range": (0.8, 1.2),
      "asset_cfg": SceneEntityCfg("robot"),
      "operation": "scale",
    },
  )

  cfg.events["joint_friction"] = EventTermCfg(
    func=dr.joint_friction,
    mode="startup",
    params={
      "ranges": (0.0, 0.4),
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "operation": "abs",
    },
  )

  cfg.events["body_inertia"] = EventTermCfg(
    func=dr.pseudo_inertia,
    mode="startup",
    params={
      "alpha_range": (-0.05, 0.05),
      "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
    },
  )

  # adding delay to the sensors
  cfg.observations["actor"].terms["base_ang_vel"] = replace(
    cfg.observations["actor"].terms["base_ang_vel"],
    delay_min_lag=1,
    delay_max_lag=2,
    delay_hold_prob=0.8,
    delay_update_period=0,
  )

  cfg.observations["actor"].terms["base_lin_vel"] = replace(
    cfg.observations["actor"].terms["base_lin_vel"],
    delay_min_lag=2,
    delay_max_lag=4,
    delay_hold_prob=0.8,
    delay_update_period=0,
  )

  cfg.observations["actor"].terms["projected_gravity"] = replace(
    cfg.observations["actor"].terms["projected_gravity"],
    delay_min_lag=1,
    delay_max_lag=2,
    delay_hold_prob=0.8,
    delay_update_period=0,
  )

  cfg.observations["actor"].terms["joint_pos"] = replace(
    cfg.observations["actor"].terms["joint_pos"],
    delay_min_lag=0,
    delay_max_lag=1,
    delay_hold_prob=0.8,
    delay_update_period=0,
  )

  cfg.observations["actor"].terms["joint_vel"] = replace(
    cfg.observations["actor"].terms["joint_vel"],
    delay_min_lag=0,
    delay_max_lag=1,
    delay_hold_prob=0.8,
    delay_update_period=0,
  )

  if play:
    tg = cfg.scene.terrain.terrain_generator
    tg.curriculum = False
    tg.num_cols = 5
    tg.num_rows = 5
    tg.border_width = 10.0
    cfg.sim.nconmax = None

  return cfg


#######################
# hard rough env config
#######################
def unitree_go2_rough_hard_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2_rough_env_cfg(play=play)

  cfg.scene.terrain.terrain_generator = teacher_terrains_cfg()

  if play:
    tg = cfg.scene.terrain.terrain_generator
    tg.curriculum = False
    tg.num_cols = 5
    tg.num_rows = 5
    tg.border_width = 10.0
    cfg.sim.nconmax = None

  return cfg


#######################
# all terrains testing
#######################
def unitree_go2_all_terrain_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2_rough_env_cfg(play=play)

  cfg.scene.terrain.terrain_generator = ALL_TERRAINS_CFG

  if play:
    tg = cfg.scene.terrain.terrain_generator
    tg.curriculum = False
    tg.num_cols = 5
    tg.num_rows = 5
    tg.border_width = 10.0
    cfg.sim.nconmax = None

  return cfg


# adding camera & setting up CNN and RNN
def unitree_go2_student_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2_rough_env_cfg(play=play)
  cfg.scene.terrain.terrain_generator = medium_terrains_cfg()
  return _add_student_camera(cfg, play)


# turns a teacher env into a student env; ZED Mini depth camera, teacher/student/camera
# obs groups, body + camera domain randomization
def _add_student_camera(
  cfg: ManagerBasedRlEnvCfg, play: bool = False
) -> ManagerBasedRlEnvCfg:
  # adding camera sensor to the tuple of sensors. wrapped existing from xml
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    CameraSensorCfg(
      name="zed_mini",
      camera_name="robot/zedm",
      data_types=("depth",),
      width=64,
      height=36,
      fovy=57.0,
    ),
  )

  actor_group = cfg.observations.pop("actor")
  cfg.observations.pop("critic")
  cfg.observations["teacher"] = actor_group
  cfg.observations["student"] = deepcopy(actor_group)
  cfg.observations["teacher"].enable_corruption = False

  # just teacher obs to make policy better. not implementable on student
  del cfg.observations["student"].terms["height_scan"]
  del cfg.observations["student"].terms["base_lin_vel"]

  # adding delay to the sensors
  cfg.observations["student"].terms["base_ang_vel"] = replace(
    cfg.observations["student"].terms["base_ang_vel"],
    delay_min_lag=1,
    delay_max_lag=2,
    delay_hold_prob=0.8,
    delay_update_period=0,
  )

  # cfg.observations["student"].terms["base_lin_vel"] = replace(
  #  cfg.observations["student"].terms["base_lin_vel"],
  #  delay_min_lag=2, delay_max_lag=4, delay_hold_prob=0.8, delay_update_period=0)

  cfg.observations["student"].terms["projected_gravity"] = replace(
    cfg.observations["student"].terms["projected_gravity"],
    delay_min_lag=1,
    delay_max_lag=2,
    delay_hold_prob=0.8,
    delay_update_period=0,
  )

  cfg.observations["student"].terms["joint_pos"] = replace(
    cfg.observations["student"].terms["joint_pos"],
    delay_min_lag=0,
    delay_max_lag=1,
    delay_hold_prob=0.8,
    delay_update_period=0,
  )

  cfg.observations["student"].terms["joint_vel"] = replace(
    cfg.observations["student"].terms["joint_vel"],
    delay_min_lag=0,
    delay_max_lag=1,
    delay_hold_prob=0.8,
    delay_update_period=0,
  )

  cfg.observations["camera"] = ObservationGroupCfg(
    terms={
      "depth": ObservationTermCfg(
        func=camera_depth,
        params={"sensor_name": "zed_mini", "cutoff_distance": 9.0, "min_depth": 0.1},
      ),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )

  # body domain randomization, sampled once per env at startup
  cfg.events["pd_gains"] = EventTermCfg(
    func=dr.pd_gains,
    mode="startup",
    params={
      "kp_range": (0.8, 1.2),
      "kd_range": (0.8, 1.2),
      "asset_cfg": SceneEntityCfg("robot"),
      "operation": "scale",
    },
  )

  cfg.events["joint_friction"] = EventTermCfg(
    func=dr.joint_friction,
    mode="startup",
    params={
      "ranges": (0.0, 0.4),
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "operation": "abs",
    },
  )

  cfg.events["body_inertia"] = EventTermCfg(
    func=dr.pseudo_inertia,
    mode="startup",
    params={
      "alpha_range": (-0.05, 0.05),
      "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
    },
  )

  # camera domain randomization
  cfg.events["cam_pose"] = EventTermCfg(
    func=dr.cam_pos,
    mode="startup",
    params={
      "ranges": {0: (-0.005, 0.005), 1: (-0.005, 0.005), 2: (-0.005, 0.005)},
      "asset_cfg": SceneEntityCfg("robot", camera_names="zedm"),
      "operation": "add",
    },
  )

  cfg.events["cam_orientation"] = EventTermCfg(
    func=dr.cam_quat,
    mode="startup",
    params={
      "roll_range": (-0.05, 0.05),
      "pitch_range": (-0.05, 0.05),
      "yaw_range": (-0.05, 0.05),
      "asset_cfg": SceneEntityCfg("robot", camera_names="zedm"),
    },
  )
  cfg.events["cam_fov"] = EventTermCfg(
    func=dr.cam_fovy,
    mode="startup",
    params={
      "ranges": (-2.0, 2.0),
      "asset_cfg": SceneEntityCfg("robot", camera_names="zedm"),
      "operation": "add",
    },
  )

  if not play:  # no depth noise when playing
    cfg.events["cam_depth"] = EventTermCfg(
      func=custom_mdp.cam_depth,
      mode="reset",
      params={
        "sensor_name": "zed_mini",
        "cutoff_distance": 9.0,
        "noise_k": (0.0, 0.01),
        "dropout_prob": (0.0, 0.03),
      },
    )

  if play:
    tg = cfg.scene.terrain.terrain_generator
    tg.curriculum = False
    tg.num_cols = 5
    tg.num_rows = 5
    tg.border_width = 10.0
    cfg.sim.nconmax = None

  return cfg


# student env with the depth camera fine tuned to the ZED Mini
def unitree_go2_student_zedm_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2_student_env_cfg(play=play)
  return _use_zedm_camera(cfg, play)


# tunes a student env's ZED Mini
def _use_zedm_camera(
  cfg: ManagerBasedRlEnvCfg, play: bool = False
) -> ManagerBasedRlEnvCfg:
  cfg.scene.sensors = tuple(
    replace(s, fovy=53.0) if s.name == "zed_mini" else s for s in cfg.scene.sensors
  )

  cfg.observations["camera"].terms["depth"] = ObservationTermCfg(
    func=custom_mdp.camera_depth_no_hit_far,
    params={"sensor_name": "zed_mini", "cutoff_distance": 2.0, "min_depth": 0.1},
    delay_min_lag=2,
    delay_max_lag=5,
    delay_hold_prob=0.8,
    delay_update_period=0,
  )

  if not play:
    cfg.events["cam_depth"].params["cutoff_distance"] = 2.0
    cfg.events["cam_depth"].params["noise_k"] = (0.002, 0.01)

  return cfg


# student env with the depth camera fine tuned to the d435
def unitree_go2_student_d435_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2_student_env_cfg(play=play)
  return _use_d435_camera(cfg, play)


# swaps a student env's ZED Mini for the D435
def _use_d435_camera(
  cfg: ManagerBasedRlEnvCfg, play: bool = False
) -> ManagerBasedRlEnvCfg:
  cfg.scene.sensors = tuple(
    CameraSensorCfg(
      name="d435",
      camera_name="robot/d435",
      data_types=("depth",),
      width=64,
      height=36,
      fovy=58.0,
    )
    if s.name == "zed_mini"
    else s
    for s in cfg.scene.sensors
  )

  cfg.observations["camera"].terms["depth"] = ObservationTermCfg(
    func=custom_mdp.camera_depth_no_hit_far,
    params={"sensor_name": "d435", "cutoff_distance": 2.0, "min_depth": 0.2},
    delay_min_lag=1,
    delay_max_lag=4,
    delay_hold_prob=0.8,
    delay_update_period=0,
  )

  # camera domain randomization retargeted to the D435
  for name in ("cam_pose", "cam_orientation", "cam_fov"):
    cfg.events[name].params["asset_cfg"] = SceneEntityCfg("robot", camera_names="d435")
  cfg.events["cam_fov"].params["ranges"] = (-3.0, 3.0)

  if not play:
    cfg.events["cam_depth"].params["sensor_name"] = "d435"
    cfg.events["cam_depth"].params["cutoff_distance"] = 2.0
    cfg.events["cam_depth"].params["noise_k"] = (0.003, 0.015)
    cfg.events["cam_depth"].params["dropout_prob"] = (0.0, 0.05)

  return cfg


#######################
# robust teacher env config
#######################
def unitree_go2_robust_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2_finetune_env_cfg(play=play)

  # actor only scans ahead, roughly what the camera sees
  # critic and upright reward keep the full terrain scan
  front_scan_cfg = RayCastSensorCfg(
    name="front_scan",
    frame=ObjRef(type="site", name="front_scan", entity="robot"),
    ray_alignment="base",
    pattern=GridPatternCfg(size=(1.2, 1.0), resolution=0.1),
    max_distance=5,
    exclude_parent_body=True,
    include_geom_groups=(0,),
    debug_vis=True,
  )

  cfg.scene.sensors = (cfg.scene.sensors or ()) + (front_scan_cfg,)
  cfg.observations["actor"].terms["height_scan"] = replace(
    cfg.observations["actor"].terms["height_scan"],
    params={"sensor_name": front_scan_cfg.name},
  )

  robot_cfg = cfg.scene.entities["robot"]
  robot_cfg.articulation = replace(
    robot_cfg.articulation,
    actuators=tuple(
      replace(a, delay_min_lag=0, delay_max_lag=3, delay_hold_prob=0.8)
      for a in robot_cfg.articulation.actuators
    ),
  )

  cfg.events["base_mass"] = EventTermCfg(
    func=dr.body_mass,
    mode="startup",
    params={
      "ranges": (-0.5, 1.5),
      "asset_cfg": SceneEntityCfg("robot", body_names=(BASE_BODY,)),
      "operation": "add",
    },
  )

  # motor strength
  cfg.events["effort_limits"] = EventTermCfg(
    func=dr.effort_limits,
    mode="startup",
    params={
      "effort_limit_range": (0.8, 1.2),
      "asset_cfg": SceneEntityCfg("robot"),
      "operation": "scale",
    },
  )

  # start episodes off nominal so recovery is trained too
  cfg.events["reset_base"].params["velocity_range"] = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.3, 0.3),
    "pitch": (-0.3, 0.3),
    "yaw": (-0.5, 0.5),
  }
  cfg.events["reset_robot_joints"].params["position_range"] = (-0.1, 0.1)
  cfg.events["reset_robot_joints"].params["velocity_range"] = (-0.5, 0.5)

  # hardware friendly gaits. kept small
  cfg.rewards["joint_torques"] = RewardTermCfg(func=mdp.joint_torques_l2, weight=-2e-5)
  cfg.rewards["joint_acc"] = RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-8)

  cmd = cfg.commands["twist"]
  assert isinstance(cmd, UniformVelocityCommandCfg)
  cmd.ranges.lin_vel_x = (-0.8, 1.0)
  cmd.ranges.lin_vel_y = (-0.5, 0.5)
  if "command_vel" in cfg.curriculum:
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {"step": 0, "lin_vel_x": (-0.8, 1.0), "ang_vel_z": (-0.5, 0.5)},
      {"step": 5000 * 24, "lin_vel_x": (-0.8, 1.5), "ang_vel_z": (-0.7, 0.7)},
    ]

  return cfg


# students distilled from the robust teacher
def unitree_go2_student_robust_zedm_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = _add_student_camera(unitree_go2_robust_env_cfg(play=play), play)
  cfg.observations["teacher"].enable_corruption = not play
  return _use_zedm_camera(cfg, play)


def unitree_go2_student_robust_d435_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = _add_student_camera(unitree_go2_robust_env_cfg(play=play), play)
  cfg.observations["teacher"].enable_corruption = not play
  return _use_d435_camera(cfg, play)


#######################
# stairs teacher env config
#######################
# robust teacher fine-tuned for stair flights
# actor scan has the same grid, so the checkpoint loads strict
def unitree_go2_stairs_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2_robust_env_cfg(play=play)

  cfg.scene.terrain.terrain_generator = stairs_terrains_cfg()

  # front_scan covered base x 0 to 1.2 m, never the hind feet (x ~ -0.19). same grid
  # moved back to -0.3 to 0.9 m. the RNN student recovers this from past frames
  cfg.scene.sensors = tuple(
    replace(s, frame=ObjRef(type="site", name="stairs_scan", entity="robot"))
    if s.name == "front_scan"
    else s
    for s in cfg.scene.sensors
  )

  # clearance penalized any swing above 10 cm, scaled by foot speed. stairs need ~15+
  cfg.rewards["foot_clearance"].weight = -0.5
  cfg.rewards["foot_clearance"].params["target_height"] = 0.13
  cfg.rewards["foot_swing_height"].params["target_height"] = 0.13

  # room to tuck the legs over a step edge
  cfg.rewards["pose"].params["std_walking"] = {
    r".*_hip_joint": 0.3,
    r".*_thigh_joint": 0.45,
    r".*_calf_joint": 0.8,
  }

  # mjlab pushes every 1-3 s, which favors a cautious gait
  if "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = (4.0, 8.0)

  if play:
    tg = cfg.scene.terrain.terrain_generator
    tg.curriculum = False
    tg.num_cols = 5
    tg.num_rows = 5
    tg.border_width = 10.0
    cfg.sim.nconmax = None

  return cfg


# students distilled from the stairs teacher. teacher labels come from clean obs
def unitree_go2_student_stairs_d435_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = _add_student_camera(unitree_go2_stairs_env_cfg(play=play), play)
  return _use_d435_camera(cfg, play)


def unitree_go2_walter_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2_robust_env_cfg(play=play)

  cfg.scene.terrain.terrain_generator = walter_terrains_cfg()

  if play:
    tg = cfg.scene.terrain.terrain_generator
    tg.curriculum = False
    tg.num_cols = 5
    tg.num_rows = 5
    tg.border_width = 10.0
    cfg.sim.nconmax = None

  return cfg


# RNN D435 student distilled from the walter teacher
def unitree_go2_student_walter_d435_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = _add_student_camera(unitree_go2_walter_env_cfg(play=play), play)
  return _use_d435_camera(cfg, play)


#######################
# scene env configs: terrains built from converted USD assets
#######################
def unitree_go2_loading_dock_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return _use_scene(unitree_go2_rough_env_cfg(play=play), loading_dock_terrain_cfg())


def unitree_go2_urban_ruins_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return _use_scene(unitree_go2_rough_env_cfg(play=play), urban_ruins_terrain_cfg())


# RNN D435 students in the scenes. same setup as the walter student, so its
# checkpoints load
def unitree_go2_student_loading_dock_d435_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2_student_walter_d435_env_cfg(play=play)
  return _use_scene(cfg, loading_dock_terrain_cfg())


def unitree_go2_student_urban_ruins_d435_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = unitree_go2_student_walter_d435_env_cfg(play=play)
  return _use_scene(cfg, urban_ruins_terrain_cfg())


# swaps an env's terrain for a scene
def _use_scene(
  cfg: ManagerBasedRlEnvCfg, terrain: TerrainEntityCfg
) -> ManagerBasedRlEnvCfg:
  cfg.scene.terrain = terrain

  # let the height scans see the assets' collision boxes, not just the ground
  for sensor in cfg.scene.sensors or ():
    if isinstance(sensor, (RayCastSensorCfg, TerrainHeightSensorCfg)):
      sensor.include_geom_groups = SCAN_GROUPS

  # one fixed layout, so there are no difficulty levels to move through
  cfg.curriculum.pop("terrain_levels", None)

  return cfg
