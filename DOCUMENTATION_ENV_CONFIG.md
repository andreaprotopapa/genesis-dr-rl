# Worm RL — Environment configuration (single3 + tip_signed)

This document describes **one concrete training setup**: gait mode `single3`, reward mode `tip_signed`, and the hyperparameters in the snapshot table. It adds detail on the **soft body**, **actuation**, **observations**, and **reward shaping**. Generic pipeline notes (scripts, mesh resolution, import path) remain in [DOCUMENTATION.md](./DOCUMENTATION.md).

**Implementation reference:** `worm_env.py`, `worm_train.py`.

---

## 1. Type of soft robot

The agent is a **single deformable “worm”** simulated with Genesis **MPM** (Material Point Method), not a rigid articulated robot.

- **Continuum body:** The worm is a triangle mesh (`worm.obj`) voxelized / sampled into **MPM particles** (on the order of **~3.7k particles per environment**; exact count depends on mesh resolution — see [DOCUMENTATION.md](./DOCUMENTATION.md) memory note).
- **Constitutive model:** `gs.materials.MPM.Muscle` with `model="neohooken"` (Neo-Hookean elasticity) and **`n_groups=4`** so each particle belongs to one of four muscle groups for **scalar contraction-style actuation** along a fixed fiber direction.
- **Material parameters (defaults unless you override in training):** Young’s modulus `E`, Poisson’s ratio `nu`, and density **`rho` = `material_rho`** (your config uses `10000`). Domain randomization, when enabled, perturbs `E` and `nu`, not `rho`, in the current code path.
- **World:** Gravity `(0, 0, -9.81)`, MPM domain bounds `lower=(-1,-1,-0.2)`, `upper=(1,1,1)`, ground plane with **coulomb friction** `coup_friction=5.0`.

---

## 2. How the body is composed and labeled

### Mesh placement

The worm entity uses:

- **Mesh file:** resolved like other scripts (e.g. `meshes/worm/worm.obj`); see [DOCUMENTATION.md §5](./DOCUMENTATION.md).
- **Pose:** `pos=(0.3, 0.3, 0.001)`, **`scale=0.1`**, **`euler=(90°, 0, 0)`** so the long axis lies in the horizontal plane (training uses motion mainly in **XY**, with **forward = negative Y**).

### Four muscle groups (spatial quadrants)

After the scene builds, `_setup_muscle()` assigns each **muscle unit** (here: each particle) an integer group `0..3` from its **rest-frame** position within the mesh bounds:

- **`mask_upper`:** particle `z` above a threshold: `z > z_min + 0.3 * (z_max - z_min)` → “upper” vs “lower” half.
- **`mask_fore`:** particle `y` below a threshold: `y < y_min + 0.6 * (y_max - y_min)` → “fore” vs “hind” along the worm.

Assignment:

| Group index | Region   | Name (informal) |
|-------------|----------|-----------------|
| 0           | upper + fore   | upper-fore   |
| 1           | upper + hind   | upper-hind   |
| 2           | lower + fore   | lower-fore   |
| 3           | lower + hind   | lower-hind   |

**Muscle fiber direction** is fixed for all groups: **`(0, 1, 0)`** in world coordinates — contraction/expansion acts along **world Y**, consistent with the worm’s elongated axis after the mesh euler rotation.

### “Tip” for rewards and logging

The **front tip** along the locomotion axis is **not** a labeled marker: it is **`tip_y = min_y over all particles`** in an environment. With **forward = −Y**, forward tip progress per step uses the change in this minimum.

---

## 3. Actuation space

There are **two layers**: what the **policy** outputs, and what **Genesis** receives.

### Policy action space (this configuration)

With **`use_gait_params=True`** (default in `worm_train.py`):

- **`num_actions = 2`**
- Each step the policy produces a vector **`a ∈ ℝ²`** (in practice from a Gaussian policy in PPO; mean is learned, std from `init_noise_std` early in training).

### From policy output to muscle activations

1. **`raw = tanh(a)`** (both components in **`(-1, 1)`**).

2. **Amplitude channel:** `amp01 = 0.5 * (raw₀ + 1)` ∈ **`[0, 1]`**.

3. **Phase-shift channel:** `raw₁` is used directly as **`phi = π * raw₁`** ∈ **`[-π, π]`** in `single3` mode.

4. **Open-loop phase:** `phase_buf += gait_omega` each control step (your **`gait_omega = 0.08`**). On reset, `phase_buf` is cleared to 0.

5. **`single3` mapping** (only group 3 driven):

   - `amp = single3_amp_min + (single3_amp_max - single3_amp_min) * amp01`  
     With your **`[0.9, 1.1]`** range, `amp` stays near **1.0** with little policy influence.
   - `act4 = [0, 0, 0, a₃]` with  
     **`a₃ = single3_offset + amp * sin(phase_buf + phi)`**  
     (`single3_offset = 0.5` in your config.)
   - Groups **0–2** remain **0**.

6. **`worm.set_actuation(act4)`** applies the **four** group activations. Unless **`clamp_actuation=True`**, values are **not** clamped to `[0, 1]` in code; large amplitudes can push `a₃` outside that interval (Genesis still receives the float tensor).

### Control vs simulation time

Each **environment step** advances the **internal phase** once and applies **`action_repeat`** MPM substeps: `worm.set_actuation(act4)` each substep, then `scene.step()`. **`dt_control`** (default **0.02 s**) and **`mpm_dt * substeps`** determine how many physics steps correspond to one policy decision.

---

## 4. Observation space

Default layout: **`num_obs = 9`** (unless `num_obs_override=11` for old checkpoints). Components are concatenated in this order (all on the simulator device, float):

| Index (conceptual) | Dim | Content |
|--------------------|-----|---------|
| COM velocity XY    | 2   | Mean particle velocity in X and Y: **`com_vel[:, 0:2]`**. |
| Body axis XY       | 2   | Unit vector in XY from **tail quartile** to **head quartile** along **Y** (front/back estimated by sorting particles by `y`, taking first/last quarter of indices, averaging positions). |
| Height             | 1   | **`com_z`** (mean particle height). |
| Previous “policy action” in gait space | 2 | Not raw `tanh(a)`: the internal pair **`[amp, gait_param_for_obs]`** from the **previous** step — for `single3`, `gait_param_for_obs = 0.5 * (phi/π + 1)` ∈ **[0, 1]**, and `amp` is the **interpolated** amplitude in **[single3_amp_min, single3_amp_max]**. |
| Gait phase         | 2   | **`sin(phase_buf)`**, **`cos(phase_buf)`** (same `phase_buf` as in actuation). |

**Total: 2 + 2 + 1 + 2 + 2 = 9.**

Notes:

- If simulator velocities are missing, COM velocity falls back to finite differences using **`prev_com_pos`** and step time **`dt`**.
- **`privileged_observations`** are **`None`** (no separate critic state).

---

## 5. Reward shaping (`tip_signed` + your weights)

Define (per env, per control step; `forward_sign = -1`, `forward_axis = y`):

- **`tip_forward_step = forward_sign * (tip_y - prev_tip_y)`** — signed forward displacement of the **tip** along **−Y**.
- **`ctrl_cost = Σᵢ act4ᵢ²`**
- **`smooth_cost = Σⱼ (policy_actionⱼ - prev_policy_actionⱼ)²`** where `policy_action` is the **2D gait vector** `[amp, gait_param_for_obs]` above, matched to the previous step’s stored vector.
- **`idle_penalty = max(idle_threshold - mean(act4), 0)`** with default **`idle_threshold = 0.10`** (your **`w_idle = 0`** multiplies this by zero).
- **`upward_vel_pen = max(v_z, 0)`** (COM vertical velocity).
- **`air_pen = max(com_z - nominal_height, 0)`** with **`nominal_height`** set from **COM height at last reset** for that env.
- **`lateral_drift = |com_x - 0.3|`** (fixed target strip in X).

**Forward term** for `tip_signed`:

- **`rew_forward = w_forward * tip_forward_step`** (your **`w_forward = 1`**).

**Additive terms** (same for all non-`worm_smooth` / non-`worm_wave` modes):

- **`rew_ctrl = -w_ctrl * ctrl_cost`**
- **`rew_smooth = -w_smooth * smooth_cost`**
- **`rew_idle = -w_idle * idle_penalty`** → **0** in your config
- **`rew_center = -0.1 * lateral_drift`** (hard-coded **0.1**, not a CLI weight)
- **`rew_upward = -w_upward_vel * upward_vel_pen`**
- **`rew_air = -w_air * air_pen`**
- **`terminal_bonus`:** with **`w_terminal_progress = 0`**, this is **zero** regardless of timeout (when `timeout_terminal_bonus_only=True`, the bonus would only apply on timeout if the weight were non-zero; for `tip_signed` the source would be cumulative **tip** progress).

**Total step reward:**

```text
r = rew_forward + rew_ctrl + rew_smooth + rew_idle + rew_center + rew_upward + rew_air + terminal_bonus
```

**Not used** for forward shaping in this mode: **`w_forward_vel`**, **`w_forward_step`** (those appear in `mixed` / `worm_smooth` / `worm_wave`). **`w_vert`**, **`w_height`**, **`w_lateral`**, **`w_wave`** only appear inside `worm_smooth` / `worm_wave`.

---

## Configuration snapshot

| Setting | Value | Role |
|--------|-------|------|
| `episode_length_steps` (max episode) | `1000` | Episode ends after this many **control** steps (overrides time-based horizon). |
| `gait_actuation_mode` | `single3` | Only muscle group **3** (lower-hind) is driven; groups 0–2 stay at 0. |
| `reward_mode` | `tip_signed` | Per-step forward signal uses **tip** displacement along forward axis, signed. |
| `material_rho` | `10000` | MPM muscle material density `rho` passed to Genesis. |
| `gait_omega` | `0.08` | Phase increment per control step: `phase_buf += gait_omega`. |
| `single3_offset` | `0.5` | DC offset in `act4[:,3] = offset + amp * sin(phase_buf + phi)`. |
| `single3_amp_min` / `single3_amp_max` | `0.9` / `1.1` | Amplitude range from policy’s first action dimension. **Narrow range** ⇒ oscillation amplitude stays large and barely varies with the policy. |
| `w_forward` | `1` | Scales `tip_forward_step` in the main forward reward term. |
| `w_terminal_progress` | `0` | **No** terminal bonus from cumulative tip/COM progress. |
| `w_upward_vel` | `2` | Penalty for upward COM velocity (`max(v_z, 0)`). |
| `w_air` | `6` | Penalty when COM rises above nominal height. |
| `w_ctrl` | `0.0002` | L2 penalty on muscle activations `act4`. |
| `w_smooth` | `0.1` | Penalty on squared change in **gait-parameter** vector step-to-step. |
| `w_idle` | `0` | **No** idle penalty. |
| `w_forward_vel` / `w_forward_step` | *(unused here)* | Only affect `mixed` / `worm_smooth` / `worm_wave`. |
| `learning_rate` | `3e-4` | PPO learning rate. |
| `entropy_coef` | `3e-4` | PPO entropy coefficient. |
| `init_noise_std` | `0.5` | Initial Gaussian policy std for exploration. |

---

## Reproducing the run (CLI sketch)

`python worm_train.py` with:

`--episode_length_steps 1000 --gait_actuation_mode single3 --reward_mode tip_signed --material_rho 10000 --gait_omega 0.08 --single3_offset 0.5 --single3_amp_min 0.9 --single3_amp_max 1.1 --w_forward 1 --w_terminal_progress 0 --w_upward_vel 2 --w_air 6 --w_ctrl 0.0002 --w_smooth 0.1 --w_idle 0 --learning_rate 3e-4 --entropy_coef 3e-4 --init_noise_std 0.5`

(Add `-e`, `-B`, `--max_iterations`, logger flags, etc.)

---

## Design notes (why this matters)

- **`tip_signed` + `w_forward=1`:** credit is tied to the **front** of the worm; backward tip motion hurts the reward directly.
- **`w_terminal_progress=0`:** no end-of-episode shaping from total distance; all signal is per-step (plus fixed centering and regularizers).
- **`w_air` / `w_upward_vel`:** discourage hopping and vertical pumping relative to forward crawling.
- **`w_idle=0`:** no explicit pressure to keep mean activation above `idle_threshold`; exploration relies on PPO noise / entropy and dynamics.
- **Tight `single3` amplitude range:** the policy mostly adjusts **phase** `phi`; **amplitude** stays ~1.0, similar to a fixed-strength oscillator with learned phase offset.
- **Higher `entropy_coef` and `init_noise_std`:** stronger early randomization of actions; monitor if learning becomes unstable or too slow.

This file documents **this recipe** and its mechanics; it does not replace reading `worm_env.py` for every edge case (termination, DR, NaN handling, etc.).
