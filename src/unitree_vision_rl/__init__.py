from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .algorithm.distill_runner import Go2DistillationRunner
from .env_cfgs import *
from .rl_cfg import *


def main() -> None:
  print("Hello from unitree-vision-rl!")


### tasks that build entire scene and environment for training

register_mjlab_task(
  task_id="Velocity-Rough-Unitree-Go2",
  env_cfg=unitree_go2_rough_env_cfg(),
  play_env_cfg=unitree_go2_rough_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Velocity-Flat-Unitree-Go2",
  env_cfg=unitree_go2_flat_env_cfg(),
  play_env_cfg=unitree_go2_flat_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Velocity-Rough-Blind-Unitree-Go2",
  env_cfg=unitree_go2_rough_blind_env_cfg(),
  play_env_cfg=unitree_go2_rough_blind_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Velocity-Rough-Medium-Unitree-Go2",
  env_cfg=unitree_go2_rough_medium_env_cfg(),
  play_env_cfg=unitree_go2_rough_medium_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Velocity-Rough-Hard-Unitree-Go2",
  env_cfg=unitree_go2_rough_hard_env_cfg(),
  play_env_cfg=unitree_go2_rough_hard_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


register_mjlab_task(
  task_id="All-Terrains-Test-Unitree-Go2",
  env_cfg=unitree_go2_all_terrain_env_cfg(),
  play_env_cfg=unitree_go2_all_terrain_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


register_mjlab_task(
  task_id="Student-Phase",
  env_cfg=unitree_go2_student_env_cfg(),
  play_env_cfg=unitree_go2_student_env_cfg(play=True),
  rl_cfg=unitree_go2_student_runner_cfg(),
  runner_cls=Go2DistillationRunner,
)
register_mjlab_task(
  task_id="Student-RNN-Phase",
  env_cfg=unitree_go2_student_env_cfg(),
  play_env_cfg=unitree_go2_student_env_cfg(play=True),
  rl_cfg=unitree_go2_RNN_student_runner_cfg(),
  runner_cls=Go2DistillationRunner,
)

# same students, depth camera matched to the ZED Mini (FOV, 2 m clip, latency)
register_mjlab_task(
  task_id="Student-Zedm-Phase",
  env_cfg=unitree_go2_student_zedm_env_cfg(),
  play_env_cfg=unitree_go2_student_zedm_env_cfg(play=True),
  rl_cfg=unitree_go2_student_runner_cfg(),
  runner_cls=Go2DistillationRunner,
)
register_mjlab_task(
  task_id="Student-RNN-Zedm-Phase",
  env_cfg=unitree_go2_student_zedm_env_cfg(),
  play_env_cfg=unitree_go2_student_zedm_env_cfg(play=True),
  rl_cfg=unitree_go2_RNN_student_runner_cfg(),
  runner_cls=Go2DistillationRunner,
)

# same students, depth camera matched to the RealSense D435
register_mjlab_task(
  task_id="Student-D435-Phase",
  env_cfg=unitree_go2_student_d435_env_cfg(),
  play_env_cfg=unitree_go2_student_d435_env_cfg(play=True),
  rl_cfg=unitree_go2_student_runner_cfg(),
  runner_cls=Go2DistillationRunner,
)
register_mjlab_task(
  task_id="Student-RNN-D435-Phase",
  env_cfg=unitree_go2_student_d435_env_cfg(),
  play_env_cfg=unitree_go2_student_d435_env_cfg(play=True),
  rl_cfg=unitree_go2_RNN_student_runner_cfg(),
  runner_cls=Go2DistillationRunner,
)

# robust teacher
register_mjlab_task(
  task_id="Velocity-Robust-Unitree-Go2",
  env_cfg=unitree_go2_robust_env_cfg(),
  play_env_cfg=unitree_go2_robust_env_cfg(play=True),
  rl_cfg=unitree_go2_robust_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
register_mjlab_task(
  task_id="Student-Robust-Zedm-Phase",
  env_cfg=unitree_go2_student_robust_zedm_env_cfg(),
  play_env_cfg=unitree_go2_student_robust_zedm_env_cfg(play=True),
  rl_cfg=unitree_go2_student_runner_cfg(),
  runner_cls=Go2DistillationRunner,
)
register_mjlab_task(
  task_id="Student-RNN-Robust-Zedm-Phase",
  env_cfg=unitree_go2_student_robust_zedm_env_cfg(),
  play_env_cfg=unitree_go2_student_robust_zedm_env_cfg(play=True),
  rl_cfg=unitree_go2_RNN_student_runner_cfg(),
  runner_cls=Go2DistillationRunner,
)
register_mjlab_task(
  task_id="Student-Robust-D435-Phase",
  env_cfg=unitree_go2_student_robust_d435_env_cfg(),
  play_env_cfg=unitree_go2_student_robust_d435_env_cfg(play=True),
  rl_cfg=unitree_go2_student_runner_cfg(),
  runner_cls=Go2DistillationRunner,
)
register_mjlab_task(
  task_id="Student-RNN-Robust-D435-Phase",
  env_cfg=unitree_go2_student_robust_d435_env_cfg(),
  play_env_cfg=unitree_go2_student_robust_d435_env_cfg(play=True),
  rl_cfg=unitree_go2_RNN_student_runner_cfg(),
  runner_cls=Go2DistillationRunner,
)

# stairs teacher (resume robust-teacher) and its D435 students
register_mjlab_task(
  task_id="Velocity-Stairs-Unitree-Go2",
  env_cfg=unitree_go2_stairs_env_cfg(),
  play_env_cfg=unitree_go2_stairs_env_cfg(play=True),
  rl_cfg=unitree_go2_stairs_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
register_mjlab_task(
  task_id="Student-Stairs-D435-Phase",
  env_cfg=unitree_go2_student_stairs_d435_env_cfg(),
  play_env_cfg=unitree_go2_student_stairs_d435_env_cfg(play=True),
  rl_cfg=unitree_go2_stairs_student_runner_cfg(),
  runner_cls=Go2DistillationRunner,
)
register_mjlab_task(
  task_id="Student-RNN-Stairs-D435-Phase",
  env_cfg=unitree_go2_student_stairs_d435_env_cfg(),
  play_env_cfg=unitree_go2_student_stairs_d435_env_cfg(play=True),
  rl_cfg=unitree_go2_RNN_stairs_student_runner_cfg(),
  runner_cls=Go2DistillationRunner,
)

register_mjlab_task(
  task_id="Velocity-Walter-Unitree-Go2",
  env_cfg=unitree_go2_walter_env_cfg(),
  play_env_cfg=unitree_go2_walter_env_cfg(play=True),
  rl_cfg=unitree_go2_walter_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
register_mjlab_task(
  task_id="Student-RNN-Walter-D435-Phase",
  env_cfg=unitree_go2_student_walter_d435_env_cfg(),
  play_env_cfg=unitree_go2_student_walter_d435_env_cfg(play=True),
  rl_cfg=unitree_go2_RNN_walter_student_runner_cfg(),
  runner_cls=Go2DistillationRunner,
)

register_mjlab_task(
  task_id="Finetune",
  env_cfg=unitree_go2_finetune_env_cfg(),
  play_env_cfg=unitree_go2_finetune_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)


register_mjlab_task(
  task_id="Loading-Dock-Unitree-Go2",
  env_cfg=unitree_go2_loading_dock_env_cfg(),
  play_env_cfg=unitree_go2_loading_dock_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
register_mjlab_task(
  task_id="Student-RNN-Loading-Dock-D435-Phase",
  env_cfg=unitree_go2_student_loading_dock_d435_env_cfg(),
  play_env_cfg=unitree_go2_student_loading_dock_d435_env_cfg(play=True),
  rl_cfg=unitree_go2_RNN_walter_student_runner_cfg(),
  runner_cls=Go2DistillationRunner,
)

register_mjlab_task(
  task_id="Urban-Ruins-Unitree-Go2",
  env_cfg=unitree_go2_urban_ruins_env_cfg(),
  play_env_cfg=unitree_go2_urban_ruins_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
register_mjlab_task(
  task_id="Student-RNN-Urban-Ruins-D435-Phase",
  env_cfg=unitree_go2_student_urban_ruins_d435_env_cfg(),
  play_env_cfg=unitree_go2_student_urban_ruins_d435_env_cfg(play=True),
  rl_cfg=unitree_go2_RNN_walter_student_runner_cfg(),
  runner_cls=Go2DistillationRunner,
)
