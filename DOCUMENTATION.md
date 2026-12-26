# Worm RL Pipeline — Documentation

This document describes the reinforcement learning pipeline built for the Genesis soft worm robot: the environment, scripts, and how they fit together.

---

## Overview

The pipeline provides a gym-style RL environment (`WormEnv`) for training locomotion policies on a soft worm simulated with Genesis MPM (Material Point Method). It follows the structure of the Genesis Go2 locomotion example, adapted for soft-body robots with muscle actuation instead of joint control.

---

## 1. WormEnv — The Environment

**File:** `worm_env.py`

### Purpose

`WormEnv` is a vectorized gym-style environment wrapping a Genesis MPM soft-body worm with 4 muscle groups. It supports:

- direct 4D actuation policies, or 2D gait-parameter policies mapped to 4 muscle groups
- multiple reward formulations (progress-, velocity-, tip-, and smoothness-based)
- optional per-environment domain randomization (UDR) for material parameters
- automatic per-env reset with terminal statistics exported in `extras`

### Key simulation setup

- Gravity: `(0, 0, -9.8)`
- MPM bounds: `lower=(-1.0, -1.0, -0.2)`, `upper=(1.0, 1.0, 1.0)`
- Worm material: `gs.materials.MPM.Muscle(..., n_groups=4, model="neohooken")`
- Worm pose: `pos=(0.3, 0.3, 0.001)`, `scale=0.1`, `euler=(90, 0, 0)`
- Plane friction: `coup_friction=5.0`
- Forward direction convention: **negative Y** (`forward_axis=1`, `forward_sign=-1`)

### Constructor highlights

Important defaults from the actual implementation:

| Parameter | Default |
|-----------|---------|
| `num_envs` | `256` |
| `episode_length_s` | `10.0` |
| `episode_length_steps` | `None` (if set, overrides seconds) |
| `dt_control` | `0.02` |
| `mpm_dt` | `2e-4` |
| `substeps` | `20` |
| `action_repeat` | `None` (auto from `dt_control / (mpm_dt*substeps)`) |
| `reward_mode` | `"mixed"` |
| `use_gait_params` | `False` |
| `gait_actuation_mode` | `"wave4"` |
| `num_obs_override` | `None` |
| `clamp_actuation` | `False` |
| `timeout_terminal_bonus_only` | `True` |

Reward/penalty weights exposed in ctor include: `w_forward`, `w_forward_vel`, `w_forward_step`, `w_vert`, `w_height`, `w_lateral`, `w_ctrl`, `w_smooth`, `w_idle`, `w_wave`, `w_upward_vel`, `w_air`, `w_terminal_progress`.

### Action space and actuation meaning

#### Policy action dimensionality

- `use_gait_params=False` -> `num_actions=4`
- `use_gait_params=True` -> `num_actions=2`

#### Direct actuation mode (`use_gait_params=False`)

- Policy output shape: `(num_envs, 4)`
- Mapping: `act4 = clamp(0.5 * (tanh(a) + 1.0), 0, 1)`
- Meaning of `act4[:, i]`: activation of muscle group `i` (groups 0..3)

#### Gait-parameter mode (`use_gait_params=True`)

Policy still outputs `(num_envs, 2)` and environment internally maps to 4-group muscle actuation (`act4`). `phase_buf` is advanced every step by `gait_omega`.

- Shared preprocessing:
  - `raw = tanh(actions)`
  - `amp01 = 0.5 * (raw[:,0] + 1)` in `[0,1]`
  - `phase01 = 0.5 * (raw[:,1] + 1)` in `[0,1]`

Supported `gait_actuation_mode`:

1. `wave4`
   - `amp = interp(amp01, wave_amp_min, wave_amp_max)` (default range: `[0.10, 0.50]`)
   - `phi = interp(phase01, 0.25*pi, 0.90*pi)`
   - `act4[i] = 0.5 + amp * sin(base_phase + i*phi)`, `i=0..3`

2. `single3`
   - `amp = interp(amp01, single3_amp_min, single3_amp_max)` (default range: `[0.6, 1.2]`)
   - `phi = pi * raw[:,1]` (range `[-pi, pi]`)
   - Only group 3 is actuated:
     - `act4[:,3] = single3_offset + amp * sin(phase_buf + phi)` (default offset `0.5`)
     - `act4[:,0:3] = 0`

3. `onehot4`
   - `amp = interp(amp01, onehot_amp_min, onehot_amp_max)` (default range: `[0.10, 0.50]`)
   - `active_idx = floor(phase01 * 4)` clamped to `[0,3]`
   - `act_val = 0.5 + amp * sin(phase_buf)`
   - Only one muscle group (selected by `active_idx`) receives `act_val`

If `clamp_actuation=True`, gait-generated `act4` is clamped to `[0, 1]`.

### Muscle groups (physical grouping)

Muscle labels are assigned by worm geometry:

- upper/lower split by particle `z` threshold
- fore/hind split by particle `y` threshold
- indices:
  - `0`: upper-fore
  - `1`: upper-hind
  - `2`: lower-fore
  - `3`: lower-hind
- muscle fiber direction is fixed to `(0, 1, 0)`

### Observation space (actual implementation)

Base observation components are:

1. COM velocity in XY (`2`)
2. Body axis in XY, normalized (`2`)
3. COM height `z` (`1`)
4. Previous policy action representation (`_prev_action_obs_size`)
5. Optional gait phase features: `sin(phase_buf)`, `cos(phase_buf)` (`2`)

`_prev_action_obs_size` is:

- normally `num_actions`
- forced to `4` only when `num_obs==11` and `use_gait_params=True` (compatibility path)

Resulting common layouts:

- Direct mode default (`use_gait_params=False`, `num_obs=9`): `2+2+1+4 = 9`
- Gait mode default (`use_gait_params=True`, `num_obs=9`): `2+2+1+2+2 = 9`
- Gait compatibility mode (`use_gait_params=True`, `num_obs_override=11`): `2+2+1+4+2 = 11`

Notes:

- COM velocity uses simulator velocity if available, otherwise finite differences from `prev_com_pos`.
- Head/tail axis is estimated from quartiles along Y (frontmost and backmost particle quartiles).

### Reward function (all modes)

Intermediate quantities:

- `forward_step = - (com_y - prev_com_y)` (progress per control step)
- `forward_vel = - com_vel_y`
- `tip_forward_step = - (tip_y - prev_tip_y)`
- `cum_forward = - (com_y - init_com_y)` (episode-position progress)
- `cum_tip_forward = - (tip_y - init_tip_y)`
- `ctrl_cost = sum(act4^2)`
- `smooth_cost = sum((policy_action - prev_policy_action)^2)`
- `act_smooth_cost = sum((act4 - prev_act4)^2)`
- `idle_penalty = max(idle_threshold - mean(act4), 0)`
- `vert_pen = abs(com_vel_z)`
- `upward_vel_pen = max(com_vel_z, 0)`
- `height_pen = abs(com_z - nominal_height)`
- `air_pen = max(com_z - nominal_height, 0)`
- `lateral_pen = abs(com_x - spawn_com_x)`
- `lateral_drift = abs(com_x - 0.3)` (used by `rew_center`)

Supported `reward_mode` values:

1. `velocity`
   - `rew_forward = w_forward * forward_vel`

2. `positive_progress`
   - `rew_forward = w_forward * max(forward_step, 0)`

3. `signed_progress`
   - `rew_forward = w_forward * forward_step`

4. `tip_signed`
   - `rew_forward = w_forward * tip_forward_step`

5. `mixed` (default)
   - `rew_forward = w_forward_vel * forward_vel + w_forward_step * forward_step`

6. `worm_smooth`
   - `rew_forward = w_forward_step*max(forward_step,0) + w_forward_vel*forward_vel`
   - `rew = rew_forward - w_vert*vert_pen - w_height*height_pen - w_lateral*lateral_pen - w_ctrl*ctrl_cost - w_smooth*smooth_cost - 0.5*w_smooth*act_smooth_cost - w_upward_vel*upward_vel_pen - w_air*air_pen`

7. `worm_wave`
   - same as `worm_smooth` plus
   - `rew_wave = -w_wave * (|a1-prev_a0| + |a2-prev_a1| + |a3-prev_a2|)`
   - `rew` additionally includes `+ rew_wave`

Additional terms applied in final reward:

- `rew_ctrl = -w_ctrl*ctrl_cost`
- `rew_smooth = -w_smooth*smooth_cost`
- `rew_idle = -w_idle*idle_penalty`
- `rew_center = -0.1*lateral_drift`
- `rew_upward = -w_upward_vel*upward_vel_pen`
- `rew_air = -w_air*air_pen`
- `terminal_bonus`:
  - source = `cum_tip_forward` for `tip_signed`, else `cum_forward`
  - if `timeout_terminal_bonus_only=True`: applies only on timeouts
  - else applies on any terminal state
  - value = `w_terminal_progress * source`

Final reward assembly:

- For `worm_smooth` / `worm_wave`:
  - `rew_buf = rew + rew_idle + rew_center + terminal_bonus`
- For all other modes:
  - `rew_buf = rew_forward + rew_ctrl + rew_smooth + rew_idle + rew_center + rew_upward + rew_air + terminal_bonus`

### Termination and reset behavior

`done` is true if any condition holds:

- `body_height < 0.02`
- `body_height > 0.25`
- `abs(com_x - 0.3) > 0.40`
- `abs(com_y - 0.3) > 0.80`
- timeout: `episode_length_buf >= max_episode_length`
- any NaN in COM position or velocity

When done:

- terminal snapshots are stored before reset:
  - `last_terminal_com_pos`, `last_terminal_tip_y`
  - `last_terminal_cum_forward`, `last_terminal_cum_tip_forward`
  - `last_done_mask`, `last_timeout_mask`
- done envs are immediately reset via `reset_idx(done)` and their returned obs is replaced with reset obs (standard auto-reset vectorized behavior)

### Domain randomization (UDR) currently implemented

Task dimension = 2:

- index `0`: `YoungModulus` (`E`)
- index `1`: `PoissonRatio` (`nu`)

Search-space defaults (`--material_preset default`, used in the paper):

- nominal `E = 5e5`, `E in [2e5, 7e5]`
- nominal `nu = 0.45`, `nu in [0.4, 0.4999]`

`--material_preset soft` uses a softer material instead: nominal `E = 5000`, `E in [2000, 7000]`. `--material_E`, `--dr_E_min` and `--dr_E_max` override either preset (`WORM_MATERIAL_PRESETS` in `worm_env.py`).

Supported API:

- `set_dr_training(flag)` / `get_dr_training()`
- `set_dr_distribution("uniform", bounds)` (calls `set_udr_distribution`)
- `sample_task(env_ids)` for uniform sampling in current bounds
- `set_task(task, env_ids)` / `get_task(env_ids)`

Implementation notes:

- `strict_per_env` (default): every env has its own `E`/`nu`, resampled at its own reset. `PerEnvMuscle` makes the MPM solver read them from per-env fields; the stock Genesis 0.4.1 material compiles them in as constants.
- `global_per_reset`: all envs share one sample and reset together at the episode timeout.
- Partial resets go through `WormEnv._reset_scene`, because the Genesis 0.4.1 MPM solver ignores `envs_idx` and would reset every env.
- Tests (need a CUDA GPU): `python -m pytest tests` from the repository root.

### `step(...)` outputs and `extras` content

`step(actions)` returns:

- `obs_buf`: shape `(num_envs, num_obs)`
- `rew_buf`: shape `(num_envs,)`
- `done_ret`: shape `(num_envs,)` boolean mask (before auto-reset replacement of done observations)
- `extras`: dictionary containing logging/debug tensors and scalars

Common scalar summaries in `extras`:

- `step_rew_forward`, `step_rew_ctrl`, `step_rew_smooth`, `step_rew_idle`
- `step_rew_center`, `step_rew_terminal`, `step_rew_upward_vel`, `step_rew_air`
- `step_forward_step`, `step_forward_vel`, `step_cum_forward`, `step_cum_tip_forward`
- `step_body_height`, `step_mean_act`
- plus `step_rew_vert`, `step_rew_height`, `step_rew_lateral` for `worm_smooth`/`worm_wave`
- plus `step_rew_wave` for `worm_wave`

Episode/terminal fields in `extras`:

- `episode`: present only when at least one env terminated in current step; includes averaged metrics such as reward sums, episode length, terminal height, timeout fraction, and terminal cumulative progress
- `observations["critic"]`: current observation tensor
- `time_outs`: float tensor timeout mask
- `last_done_mask`, `last_timeout_mask`
- `terminal_cum_forward`, `terminal_cum_tip_forward`, `terminal_tip_y`, `terminal_com_pos`

### Main public methods

| Method | Description |
|--------|-------------|
| `reset()` | Full reset and initial observation; returns `(obs, None)` |
| `step(actions)` | Applies policy action, simulates, computes reward/termination, auto-resets done envs; returns `(obs, rew, done, extras)` |
| `get_obs()` | Computes observation into `obs_buf` |
| `reset_idx(envs_idx)` | Resets selected envs (indices or boolean mask) |
| `get_tip_y(env_idx=0)` | Front tip Y position (`min y`) for one env |
| `get_observations()` | rsl-rl interface; returns `(obs, extras)` |
| `get_privileged_observations()` | Returns `None` |

---

## 2. worm_train.py — PPO Training

**File:** `worm_train.py`

### Purpose

Trains a PPO policy on `WormEnv` using rsl-rl’s `OnPolicyRunner`.

### Dependencies

- `rsl-rl-lib==2.2.4`
- `tensorboard`
- Genesis (conda env `genesis`)

### Command-Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `-e`, `--exp_name` | worm-locomotion | Experiment name (prefix for log dir and WandB run) |
| `-B`, `--num_envs` | 64 | Number of parallel environments |
| `--max_iterations` | 101 | PPO training iterations |
| `--mesh_path` | meshes/worm/worm.obj | Path to worm mesh |
| `--logger` | tensorboard | Logger: `tensorboard` or `wandb` |
| `--wandb_project` | worm-locomotion | WandB project name (when `--logger wandb`) |
| `--save_final_video` | False | Record final evaluation video after training |
| `--w_forward` | 5.0 | Forward progress reward scale |
| `--w_ctrl` | 0 | Control cost penalty scale |
| `--w_idle` | 0.5 | Idle penalty (penalize low actuation) |
| `--use_gait_params` | False | Gait-parameter actions: policy outputs [amp,offset,shift,freq] → sinusoids |

### Usage

```bash
python worm_train.py -B 64 -e my_exp --max_iterations 500
```

### Output

Each run gets a unique ID (`YYYYMMDD_HHMMSS_xxxx`) used for both the log directory and WandB run name.

- Log dir: `logs/<exp_name>_<run_id>/` (e.g. `logs/worm-locomotion_20250306_134530_a1b2/`)
- Config: `logs/<exp_name>_<run_id>/cfgs.pkl`
- Checkpoints: `model_{it}.pt` periodically (see `save_interval` in config), `model_best.pt` when mean reward improves, and `model_{final_it}.pt` at end
- Reward curve: `reward_curve.png` (mean reward vs iteration)
- Final video: `final_eval.mp4` (when `--save_final_video` is set)

### PPO Configuration

- Actor/critic: [512, 256, 128] hidden layers, ELU
- 24 steps per env per update
- 5 learning epochs, 4 mini-batches
- Gamma 0.99, GAE lambda 0.95

---

## 3. Mesh Path Resolution

If `mesh_path` is `None`, `WormEnv` tries, in order:

1. `meshes/worm/worm.obj` (relative to cwd)
2. `genesis/assets/meshes/worm/worm.obj`
3. `<script_dir>/meshes/worm/worm.obj`

This repository ships `meshes/worm/` (from the Genesis assets), so option 3 always works.

---

## 4. Important Notes

### Memory

The worm has ~3747 particles per env. 256 envs can cause OOM on some GPUs; 64–128 envs are often safer.

### Training Tips

- **More envs and iterations:** Use at least 64 envs and 5000+ iterations. With 8 envs and 1000 iterations, the policy may collapse to zero actuation before discovering movement.
- **Policy collapse:** If rew_forward goes to zero, use `--w_idle 0.5` (default) to penalize zero actuation, or try `--use_gait_params` for gait-parameter actions (often easier for soft locomotion).

### Genesis Initialization

`gs.init()` must be called before creating `WormEnv`. The training and verification scripts do this; if you use `WormEnv` directly, call `gs.init()` first.

### Timestep Warning

Genesis warns when the rigid-body collision timestep is &lt; 2ms with `use_gjk_collision=False`. WormEnv sets `rigid_options=gs.options.RigidOptions(use_gjk_collision=True)` to allow the small MPM timestep (2e-4 s) without numerical instability.
