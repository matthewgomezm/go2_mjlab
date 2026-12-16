from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.terrains import TerrainGeneratorCfg
from mjlab.terrains.config import (
  flat,
  hf_pyramid_slope,
  hf_pyramid_slope_inv,
  pyramid_stairs,
)
from mjlab.utils.os import get_wandb_checkpoint_path
from mjlab.utils.torch import configure_torch_backends

import unitree_vision_rl  # noqa: F401  (registers the tasks)
from unitree_vision_rl.terrain_cfgs import walter_terrains_cfg

BENCHMARK_VERSION = 1


def benchmark_terrains_cfg(num_levels: int, seed: int) -> TerrainGeneratorCfg:
  sub_terrains = dict(walter_terrains_cfg().sub_terrains)
  sub_terrains["pyramid_stairs"] = pyramid_stairs(
    step_height_range=(0.05, 0.23), step_width=0.30
  )
  sub_terrains["hf_pyramid_slope"] = hf_pyramid_slope(slope_range=(0.0, 0.5))
  sub_terrains["hf_pyramid_slope_inv"] = hf_pyramid_slope_inv(slope_range=(0.0, 0.5))
  sub_terrains["flat"] = flat()
  for name, sub in sub_terrains.items():
    sub_terrains[name] = replace(sub, proportion=1.0)
  return TerrainGeneratorCfg(
    seed=seed,
    size=(8.0, 8.0),
    border_width=10.0,
    num_rows=num_levels,
    num_cols=len(sub_terrains),
    curriculum=True,
    difficulty_range=(0.0, 1.0),
    sub_terrains=sub_terrains,
  )


def describe(sub, d: float) -> str:
  """Physical size of a sub-terrain at difficulty d (mirrors mjlab's scaling)."""

  def lerp(r):
    return r[0] + d * (r[1] - r[0])

  name = type(sub).__name__
  if name in ("BoxPyramidStairsTerrainCfg", "BoxInvertedPyramidStairsTerrainCfg"):
    return f"step {lerp(sub.step_height_range):.3f} m"
  if name == "BoxRandomStairsTerrainCfg":
    s = 0.5 + 0.5 * d
    lo, hi = sub.step_height_range
    return f"step {lo * s:.3f}-{hi * s:.3f} m"
  if name == "HfDiscreteObstaclesTerrainCfg":
    h = lerp(sub.obstacle_height_range)
    return f"obstacle +/-{h:.3f} m (pit-to-bump {2 * h:.2f})"
  if name == "BoxRandomSpreadTerrainCfg":
    s = 0.2 + 0.8 * d
    return f"boxes up to {sub.box_height_range[1] * s:.3f} m"
  if name == "BoxTiltedGridTerrainCfg":
    return f"tilt {sub.tilt_range_deg * d:.1f} deg, offset {sub.height_range * d:.3f} m"
  if name == "HfPyramidSlopedTerrainCfg":
    return f"slope {lerp(sub.slope_range):.2f}"
  if name == "HfRandomUniformTerrainCfg":
    return f"noise up to {lerp(sub.noise_range):.3f} m"
  if name == "BoxFlatTerrainCfg":
    return "flat"
  return f"difficulty {d:.2f}"


@dataclass
class EvalConfig:
  task: str
  wandb_run_path: str
  levels: int = 10
  envs_per_cell: int = 30
  speed: float = 0.77
  goal_dist: float = 3.0
  episode_s: float = 15.0
  pushes: bool = False
  threshold: float = 0.95
  seed: int = 0
  out_dir: str | None = None
  log_root: str = "logs/rsl_rl"
  device: str = "cuda:0"


def main(cfg: EvalConfig) -> None:
  configure_torch_backends()
  torch.manual_seed(cfg.seed)
  env_cfg = load_env_cfg(cfg.task, play=False)
  agent_cfg = load_rl_cfg(cfg.task)
  log_root = (Path(cfg.log_root) / agent_cfg.experiment_name).resolve()
  ckpt, cached = get_wandb_checkpoint_path(
    log_root, Path(cfg.wandb_run_path), cfg.wandb_checkpoint_name
  )
  ckpt = Path(ckpt)
  run_id = cfg.wandb_run_path.rstrip("/").split("/")[-1]
  print(f"[eval] {run_id}/{ckpt.name} ({'cached' if cached else 'downloaded'})")

  tg = benchmark_terrains_cfg(cfg.levels, cfg.seed)
  terrain_names = list(tg.sub_terrains)
  n_cells = cfg.levels * len(terrain_names)
  env_cfg.scene.terrain.terrain_generator = tg
  env_cfg.scene.num_envs = n_cells * cfg.envs_per_cell
  env_cfg.seed = cfg.seed
  env_cfg.episode_length_s = cfg.episode_s
  env_cfg.curriculum = {}  # levels and command ranges stay fixed
  if not cfg.pushes:
    env_cfg.events.pop("push_robot", None)

  cmd = env_cfg.commands["twist"]
  cmd.ranges.lin_vel_x = (cfg.speed, cfg.speed)
  cmd.ranges.lin_vel_y = (0.0, 0.0)
  cmd.ranges.ang_vel_z = (0.0, 0.0)
  cmd.heading_command = False
  cmd.ranges.heading = None
  cmd.rel_standing_envs = 0.0
  cmd.resampling_time_range = (1e6, 1e6)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=cfg.device)
  terrain = env.scene.terrain
  assert terrain is not None and terrain.terrain_origins is not None
  n = env.num_envs
  cell = torch.arange(n, device=env.device) % n_cells
  levels = cell // len(terrain_names)
  types = cell % len(terrain_names)
  terrain.terrain_levels[:] = levels
  terrain.terrain_types[:] = types
  terrain.env_origins[:] = terrain.terrain_origins[levels, types]

  vec = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(cfg.task) or MjlabOnPolicyRunner
  runner = runner_cls(vec, asdict(agent_cfg), device=cfg.device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=cfg.device)
  policy = runner.get_inference_policy(device=cfg.device)
  reset_rnn = getattr(policy, "reset", None)

  vec.reset()  # respawn every env at its pinned cell
  if reset_rnn is not None:
    reset_rnn()

  robot = env.scene["robot"]
  term_names = env.termination_manager.active_terms
  finished = torch.zeros(n, dtype=torch.bool, device=env.device)
  outcome = torch.full((n,), -1, dtype=torch.long, device=env.device)
  # outcome codes: 0 success, 1 stuck (timed out), 2+k termination term k
  progress = torch.zeros(n, device=env.device)
  steps = int(cfg.episode_s / env.step_dt) + 2

  obs = vec.get_observations()
  with torch.inference_mode():
    for _ in range(steps):
      obs, _, dones, _ = vec.step(policy(obs))
      dones = dones.bool()
      if reset_rnn is not None and dones.any():
        try:
          reset_rnn(dones)
        except TypeError:
          pass
      alive = ~finished & ~dones
      dist = torch.norm(
        robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2], dim=1
      )
      progress = torch.where(alive, torch.maximum(progress, dist), progress)
      reached = alive & (dist >= cfg.goal_dist)
      outcome[reached] = 0
      finished |= reached
      ended = ~finished & dones
      if ended.any():
        code = torch.ones(n, dtype=torch.long, device=env.device)  # time out
        for k, name in enumerate(term_names):
          if name == "time_out":
            continue
          hit = env.termination_manager.get_term(name) & ended & (code == 1)
          code[hit] = 2 + k
        outcome[ended] = code[ended]
        finished |= ended
      if finished.all():
        break
  outcome[~finished] = 1

  # aggregate per cell
  fail_names = [t for t in term_names if t != "time_out"]
  rows = []
  for t, tname in enumerate(terrain_names):
    sub = tg.sub_terrains[tname]
    for lv in range(cfg.levels):
      d = lv / max(cfg.levels - 1, 1)
      m = (types == t) & (levels == lv)
      oc = outcome[m]
      k = oc.numel()
      row = {
        "terrain": tname,
        "level": lv,
        "difficulty": round(d, 3),
        "size": describe(sub, d),
        "episodes": k,
        "success": (oc == 0).float().mean().item(),
        "stuck": (oc == 1).float().mean().item(),
        "progress_m": progress[m].mean().item(),
      }
      for j, name in enumerate(term_names):
        if name in fail_names:
          row[name] = (oc == 2 + j).float().mean().item()
      rows.append(row)

  out = Path(cfg.out_dir) if cfg.out_dir else Path("logs/eval") / run_id
  out.mkdir(parents=True, exist_ok=True)
  stem = f"bench_v{BENCHMARK_VERSION}_{ckpt.stem}"
  with open(out / f"{stem}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

  # capability card: hardest level with success >= threshold, all easier levels too
  lines = [
    f"# Capability card: {cfg.wandb_run_path} {ckpt.name}",
    "",
    (
      f"benchmark v{BENCHMARK_VERSION}, task {cfg.task}, {cfg.envs_per_cell} "
      f"episodes/cell, {cfg.speed} m/s for {cfg.goal_dist} m within "
      f"{cfg.episode_s} s, pushes {'on' if cfg.pushes else 'off'}, seed {cfg.seed}"
    ),
    "",
    (
      f"| terrain | safe up to (success >= {cfg.threshold:.0%}) | success at hardest "
      "| mean success | fell over | illegal contact | stuck |"
    ),
    "|---|---|---|---|---|---|---|",
  ]
  summary = {}
  for tname in terrain_names:
    tr = [r for r in rows if r["terrain"] == tname]
    safe = None
    for r in tr:
      if r["success"] >= cfg.threshold:
        safe = r
      else:
        break
    falls = sum(r.get("fell_over", 0) for r in tr) / len(tr)
    contact = sum(r.get("illegal_contact", 0) for r in tr) / len(tr)
    mean_s = sum(r["success"] for r in tr) / len(tr)
    mean_stuck = sum(r["stuck"] for r in tr) / len(tr)
    summary[tname] = {
      "safe_level": safe["level"] if safe else -1,
      "safe_size": safe["size"] if safe else None,
      "mean_success": mean_s,
    }
    lines.append(
      f"| {tname} | {safe['size'] if safe else 'below easiest level'} "
      f"| {tr[-1]['success']:.0%} | {mean_s:.0%} | {falls:.0%} | {contact:.0%} "
      f"| {mean_stuck:.0%} |"
    )
  overall = sum(r["success"] for r in rows) / len(rows)
  lines += ["", f"Overall mean success: {overall:.1%}"]
  lines += ["", "## Per level", ""]
  hdr = ["terrain", "level", "size", "success", "stuck", *fail_names, "progress_m"]
  lines.append("| " + " | ".join(hdr) + " |")
  lines.append("|" + "---|" * len(hdr))
  for r in rows:
    vals = [
      r["terrain"],
      str(r["level"]),
      r["size"],
      f"{r['success']:.0%}",
      f"{r['stuck']:.0%}",
      *[f"{r.get(x, 0):.0%}" for x in fail_names],
      f"{r['progress_m']:.2f}",
    ]
    lines.append("| " + " | ".join(vals) + " |")
  (out / f"{stem}.md").write_text("\n".join(lines) + "\n")
  (out / f"{stem}.json").write_text(
    json.dumps({"overall": overall, "terrains": summary}, indent=2)
  )
  print("\n".join(lines[: 8 + len(terrain_names)]))
  print(f"\nwrote {out / stem}.{{md,csv,json}}")
  env.close()


if __name__ == "__main__":
  main(tyro.cli(EvalConfig))
