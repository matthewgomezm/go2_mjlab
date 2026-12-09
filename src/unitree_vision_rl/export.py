from __future__ import annotations

import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

import wandb


@dataclass(frozen=True)
class ExportConfig:
  task_id: str
  wandb_run_path: str
  checkpoint_name: str
  output_dir: str
  device: str | None = None


# mjlab's get_base_metadata, for the obs groups the exported policy actually reads.
# mjlab's version hardcodes the "actor" group, which the student envs don't have
def _policy_metadata(
  env: ManagerBasedRlEnv, run_path: str, groups: tuple[str, ...]
) -> dict[str, list | str | float]:
  robot = env.scene["robot"]
  joint_action = env.action_manager.get_term("joint_pos")
  assert isinstance(joint_action, JointPositionAction)
  joint_name_to_ctrl_id = {a.target.split("/")[-1]: a.id for a in robot.spec.actuators}
  ctrl_ids = [
    joint_name_to_ctrl_id[j] for j in robot.joint_names if j in joint_name_to_ctrl_id
  ]

  om = env.observation_manager
  vector_groups = [g for g in groups if len(om.group_obs_dim[g]) == 1]
  image_groups = [g for g in groups if len(om.group_obs_dim[g]) > 1]

  # 1D groups are concatenated into the "obs" input, in this order
  names, scales, clips, history_dims, history_lengths = [], [], [], [], []
  for g in vector_groups:
    for term in om.active_terms[g]:
      term_cfg = om.get_term_cfg(g, term)
      names.append(term)
      scale = term_cfg.scale
      if isinstance(scale, torch.Tensor):
        scale = scale.cpu().tolist()
      scales.append(1.0 if scale is None else scale)
      clip = term_cfg.clip
      clips.append([float("-inf"), float("inf")] if clip is None else list(clip))
      history_dims.append(term_cfg.flatten_history_dim)
      history_lengths.append(term_cfg.history_length)

  metadata: dict[str, list | str | float] = {
    "run_path": run_path,
    "joint_names": list(robot.joint_names),
    "joint_stiffness": env.sim.mj_model.actuator_gainprm[ctrl_ids, 0].tolist(),
    "joint_damping": (-env.sim.mj_model.actuator_biasprm[ctrl_ids, 2]).tolist(),
    "default_joint_pos": robot.data.default_joint_pos[0].cpu().tolist(),
    "command_names": list(env.command_manager.active_terms),
    "observation_groups": list(groups),
    "observation_names": names,
    "observation_terms_scale": scales,
    "observation_terms_flatten_history_dim": history_dims,
    "observation_terms_history_length": history_lengths,
    "observation_terms_clip": clips,
    "action_scale": joint_action._scale[0].cpu().tolist()
    if isinstance(joint_action._scale, torch.Tensor)
    else joint_action._scale,
  }
  # image groups are separate ONNX inputs named after the group
  for g in image_groups:
    metadata[f"{g}_shape"] = list(om.group_obs_dim[g])
  return metadata


def export_policy(cfg: ExportConfig) -> Path:
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  configure_torch_backends()

  env_cfg = load_env_cfg(cfg.task_id, play=True)
  agent_cfg = load_rl_cfg(cfg.task_id)

  # env creation
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  # mjlab on policy runner
  runner_cls = load_runner_cls(cfg.task_id) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)

  api = wandb.Api()
  run = api.run(cfg.wandb_run_path)
  with tempfile.TemporaryDirectory() as tmp_dir:
    run.file(cfg.checkpoint_name).download(root=tmp_dir, replace=True, exist_ok=True)
    checkpoint_path = Path(tmp_dir) / cfg.checkpoint_name
    runner.load(
      str(checkpoint_path), load_cfg={"actor": True}, strict=True, map_location=device
    )

  output_dir = Path(cfg.output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)
  onnx_filename = f"{run.id}_policy.onnx"
  runner.export_policy_to_onnx(str(output_dir), filename=onnx_filename)

  onnx_path = output_dir / onnx_filename
  # students read e.g. ("student", "camera"); PPO policies read "actor"
  policy_groups = tuple((agent_cfg.obs_groups or {}).get("student", ("actor",)))
  if policy_groups == ("actor",):
    metadata = get_base_metadata(env.unwrapped, run_path=cfg.wandb_run_path)
  else:
    metadata = _policy_metadata(env.unwrapped, cfg.wandb_run_path, policy_groups)
  attach_metadata_to_onnx(str(onnx_path), metadata)

  env.close()
  return onnx_path


def main() -> None:
  cfg = tyro.cli(ExportConfig)
  onnx_path = export_policy(cfg)
  print(f"[INFO] Exported ONNX policy to: {onnx_path}")


if __name__ == "__main__":
  main()
