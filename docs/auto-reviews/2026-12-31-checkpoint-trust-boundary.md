# Auto-review: checkpoint trust boundary

Date: 2026-12-31. Read-only audit of `main` (`e109915`); no code/tests/training
run. Upstream APIs checked via Context7 (mjlab 1.6.x, rsl_rl, PyTorch, wandb).

## Sync summary

- Clean tree; fetched with `--all --prune --tags`. `main` was already current.
- `feature/docker` fast-forwarded `6ba6cf2..21406f9` (ancestor verified).
- `feature/experimental` (no upstream) and `feature/workflows` (upstream
  deleted) left untouched; no rebase/merge/force-push. Back on the new branch.
- `origin/feature/research` did not exist: created from `origin/main`; this
  branch was cut from it.

## Highest-value topic: untrusted checkpoints are deserialized unsafely

### P0 — `torch.load(..., weights_only=False)` on teacher/W&B checkpoints

Evidence: no `weights_only` or file verification anywhere first-party —
student training loads any `--agent.teacher-checkpoint` path
(`distill_runner.py:26-28`; `load` only rewrites `load_cfg`, lines 31-34),
and export downloads a user-named W&B file and loads it (`export.py:41-48`).
The installed runners then call `torch.load(..., weights_only=False)`
(`mjlab/rl/runner.py:97`, `rsl_rl/runners/on_policy_runner.py:157`),
overriding PyTorch 2.6+'s safe default (locked 2.13.0, `uv.lock:1969-1970`).
A malicious `.pt` from a shared W&B run is arbitrary code execution.

Suggested fix: verify an explicit SHA-256 digest before loading; prefer a
`weights_only=True` load path (confirm mjlab's migration fields in
`mjlab/rl/runner.py` survive it) or pin loads to operator-trusted paths only.

### P1 — No provenance check; `strict=True` is not semantic validation

Evidence: `teacher_checkpoint` is a bare string (`algorithm/config.py:27-28`)
and hidden dims are hard-coded identically for every task
(`rl_cfg.py:20-59, 62-106`). `strict=True` catches shape mismatches, but a
flat/blind checkpoint with the same dims loads silently, carrying its own
obs-normalizer statistics (`obs_normalization=True`, `rl_cfg.py:25,35,67,79`).
Suggested fix: record task ID + digest in run metadata and validate both first.

### P1 — Silent skip when `resume` is set

Evidence: `if teacher_checkpoint and not train_cfg.get("resume")`
(`distill_runner.py:27`) silently trains from resumed state, ignoring the
requested teacher. Suggested fix: raise on conflicting inputs.

### P1 — Export `load_cfg` mapping is implicit and checkpoint-dependent

Evidence: export passes `{"actor": True}` (`export.py:46-48`), mapped to
`None` (`distill_runner.py:32-34`). In rsl_rl's `Distillation.load`, `None`
means teacher-only for PPO checkpoints but student+teacher+optimizer+
iteration for distillation checkpoints — untested. Suggested fix: pass an
explicit load configuration per checkpoint kind; smoke-test both exports.

## Other verified findings (deprioritised)

- **Supply chain**: direct deps are lower-bound only, e.g. `mjlab>=1.6.0`
  (`pyproject.toml:10-14`). The lockfile pins hashes, but only if regenerated
  locks stay reviewed; add upper bounds and a CI lock-check.
- **Shared global mutation**: `ALL_TERRAINS_CFG` is assigned directly
  (`env_cfgs.py:421`, contrast `replace()` in `tasks.py:416`) then mutated
  in place by the play branch (`env_cfgs.py:423-430`). Re-registration
  inherits the mutated curriculum/grid. Suggested fix: copy before mutating.
- **No tests/CI on main**: no `tests/`, `.github/`, dev deps, or Ruff rule
  selection (`pyproject.toml:27-29` sets indent/length only); the documented
  smoke test (`CLAUDE.md:12`) is manual only.
- **Reproducibility**: no `seed` in any runner cfg (`rl_cfg.py:20-157`);
  mjlab defaults to 42 and CLI `--agent.seed` is undocumented, so single-seed
  runs are indistinguishable in `README.md`/`CLAUDE.md`.
- **Teacher/student separation**: checked OK — student drops `height_scan`
  and `base_lin_vel` (`env_cfgs.py:474-475`). Residual risk is distribution
  shift, not leakage: always medium terrain (`env_cfgs.py:453`) and curricula
  restart after teacher load (`distill_runner.py:29`).
- **Security negatives**: no hardcoded secrets in tree or `git log --all`
  pickaxe scan; no first-party `torch.load`/subprocess/`eval`/`exec`. W&B
  auth is ambient via `wandb.Api()` (`export.py:41`) — good. The author email
  at `pyproject.toml:7` is public, not a secret.
