"""
PPO training script for WormEnv.
Uses rsl-rl OnPolicyRunner, matching Go2 locomotion structure.
Adds: WandB support, best-checkpoint tracking, reward curve plot, final video rollout.
"""

import argparse
import datetime
import hashlib
import json
import os
import pickle
import secrets
import shutil
import statistics
import time
from importlib import metadata

import numpy as np

try:
    ver = metadata.version("rsl-rl-lib")
    if ver != "2.2.4":
        raise ImportError(
            f"Please install 'rsl-rl-lib==2.2.4'. Found: {ver}"
        )
except metadata.PackageNotFoundError as e:
    raise ImportError(
        "Please install 'rsl-rl-lib==2.2.4' for PPO training."
    ) from e

from rsl_rl.runners import OnPolicyRunner

import genesis as gs
import torch

from worm_env import WORM_MATERIAL_PRESETS, WormEnv

from rfdropo import RFDROPO

def make_run_id():
    """Unique run ID: timestamp + short random suffix (for concurrent runs)."""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = secrets.token_hex(2)  # 4 hex chars
    return f"{ts}_{suffix}"


def _file_sha256(path):
    """Return sha256 hex digest of file contents."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def save_code_version(log_dir, train_cfg):
    """Save worm_train.py and worm_env.py to log_dir/code/ and add hashes to train_cfg.
    Returns list of saved file paths for wandb upload.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    code_dir = os.path.join(log_dir, "code")
    os.makedirs(code_dir, exist_ok=True)
    files = ["worm_train.py", "worm_env.py"]
    code_version = {}
    saved_paths = []
    for name in files:
        src = os.path.join(script_dir, name)
        if not os.path.exists(src):
            continue
        dst = os.path.join(code_dir, name)
        shutil.copy2(src, dst)
        saved_paths.append(dst)
        code_version[name] = _file_sha256(src)
    train_cfg["code_version"] = code_version
    return saved_paths


def get_train_cfg(
    exp_name,
    max_iterations,
    logger="wandb",
    wandb_project=None,
    wandb_group=None,
    learning_rate=1e-4,
    entropy_coef=5e-5,
    init_noise_std=0.2,
):
    cfg = {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": entropy_coef,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": learning_rate, # "learning_rate": 0.001,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 8,
            "schedule": "fixed", # "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
        "init_member_classes": {},
        "policy": {
            "activation": "elu",
            "actor_hidden_dims": [256, 128, 128], #"actor_hidden_dims": [512, 256, 128],
            "critic_hidden_dims": [256, 128, 128], # "critic_hidden_dims": [512, 256, 128],
            "init_noise_std": init_noise_std, # "init_noise_std": 1.0,
            "class_name": "ActorCritic",
        },
        "runner": {
            "checkpoint": -1,
            "experiment_name": exp_name,
            "load_run": -1,
            "log_interval": 1,
            "max_iterations": max_iterations,
            "record_interval": -1,
            "resume": False,
            "resume_path": None,
            "run_name": "",
        },
        "runner_class_name": "OnPolicyRunner",
        "num_steps_per_env": 128,
        "save_interval": 100,
        "empirical_normalization": None,
        "seed": 0,
        "logger": logger,
        "best_metric": "cum_tip_forward_terminal",
    }
    if logger == "wandb" and wandb_project:
        cfg["wandb_project"] = wandb_project
    if logger == "wandb" and wandb_group:
        cfg["wandb_group"] = wandb_group
    return cfg


def plot_reward_curve(reward_history, save_path):
    """Save reward curve plot to save_path. Saves empty placeholder if no data."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not reward_history:
        plt.figure(figsize=(8, 5))
        plt.text(0.5, 0.5, "No reward data (rewbuffer empty)", ha="center", va="center")
        plt.savefig(save_path, dpi=150)
        plt.close()
        return
    iterations, rewards = zip(*reward_history)
    plt.figure(figsize=(8, 5))
    plt.plot(iterations, rewards, alpha=0.7)
    plt.xlabel("Iteration")
    plt.ylabel("Mean reward")
    plt.title("Training reward curve")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def run_final_video(env, policy, log_dir, num_steps=500):
    """Record a video rollout of the trained policy and print terminal metrics."""
    cam = env.record_cam
    if cam is None:
        raise RuntimeError(
            "WormEnv must be created with add_camera_for_recording=True for video recording"
        )
    import torch

    obs, _ = env.reset()
    obs = obs.to(env.device)
    cam.start_recording()

    last_extras = {}
    last_done = None
    for _ in range(num_steps):
        with torch.inference_mode():
            actions = policy(obs)
        obs, _, done, extras = env.step(actions)
        obs = obs.to(env.device)
        cam.render()
        last_extras = extras or {}
        last_done = done

    video_path = os.path.join(log_dir, "final_eval.mp4")
    cam.stop_recording(video_path, fps=60)

    if last_done is not None and bool(last_done.any().item()):
        done_idx = int(torch.nonzero(last_done, as_tuple=False)[0].item())
        print(f"[Final Eval] done env index: {done_idx}")
        for key in (
            "terminal_cum_forward",
            "terminal_cum_tip_forward",
            "terminal_tip_y",
            "terminal_com_pos",
        ):
            if key in last_extras:
                value = last_extras[key][done_idx]
                if hasattr(value, "detach"):
                    value = value.detach().cpu()
                print(f"[Final Eval] {key}: {value}")

    return video_path


def sample_udr_bounds_once(args):
    rng_seed = args.dr_seed if args.dr_seed is not None else args.seed
    rng = np.random.default_rng(rng_seed)

    min_space = np.array([args.dr_E_min, args.dr_nu_min], dtype=np.float64)
    max_space = np.array([args.dr_E_max, args.dr_nu_max], dtype=np.float64)
    if np.any(min_space >= max_space):
        raise ValueError(
            "Invalid DR search space: each min must be strictly lower than max. "
            f"Got min={min_space.tolist()}, max={max_space.tolist()}."
        )

    bound_min = rng.uniform(min_space, max_space, size=min_space.shape[0])
    bound_max = rng.uniform(min_space, max_space, size=min_space.shape[0])
    pair_min = np.minimum(bound_min, bound_max)
    pair_max = np.maximum(bound_min, bound_max)

    bounds = np.empty((4,), dtype=np.float64)
    bounds[0] = pair_min[0]
    bounds[1] = pair_max[0]
    bounds[2] = pair_min[1]
    bounds[3] = pair_max[1]
    return bounds, rng_seed


def save_uniform_distr(dynamics_names, uniform_dr, path):
    uniform_dr = np.asarray(uniform_dr, dtype=np.float64)
    if uniform_dr.shape != (len(dynamics_names) * 2,):
        raise ValueError(
            "uniform_dr shape mismatch: "
            f"expected {(len(dynamics_names) * 2,)}, got {uniform_dr.shape}."
        )
    output_path = os.path.join(path, "udr.bounds")
    with open(output_path, "w", encoding="utf-8") as file:
        print("uniform", file=file)
        for i, name in enumerate(dynamics_names):
            b_min = uniform_dr[i * 2]
            b_max = uniform_dr[i * 2 + 1]
            print(name, file=file)
            if i != len(dynamics_names) - 1:
                print(f"\t{b_min}, \t{b_max}\n", file=file, end="")
            else:
                print(f"\t{b_min}, \t{b_max}", file=file)
    return output_path


def save_dr_distribution(dr_type, dynamics_names, params, path, filename):
    params = np.asarray(params, dtype=np.float64)
    if params.shape != (len(dynamics_names) * 2,):
        raise ValueError(
            "Distribution params shape mismatch: "
            f"expected {(len(dynamics_names) * 2,)}, got {params.shape}."
        )
    output_path = os.path.join(path, filename)
    with open(output_path, "w", encoding="utf-8") as file:
        print(dr_type, file=file)
        for i, name in enumerate(dynamics_names):
            p1 = params[i * 2]
            p2 = params[i * 2 + 1]
            print(name, file=file)
            if i != len(dynamics_names) - 1:
                print(f"\t{p1}, \t{p2}\n", file=file, end="")
            else:
                print(f"\t{p1}, \t{p2}", file=file)
    return output_path


def load_transition_dataset(path, dataset_name="dataset"):
    abs_path = os.path.abspath(path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"{dataset_name} not found: {abs_path}")
    if abs_path.endswith(".npz"):
        with np.load(abs_path, allow_pickle=False) as data:
            dataset = {k: data[k] for k in data.files}
    else:
        loaded = np.load(abs_path, allow_pickle=True)
        if isinstance(loaded, np.ndarray) and loaded.dtype == object and loaded.shape == ():
            dataset = loaded.item()
        elif isinstance(loaded, dict):
            dataset = loaded
        else:
            raise ValueError(
                f"Unsupported {dataset_name} format in {abs_path}. "
                "Expected dict-style .npy or .npz."
            )

    required = ("observations", "actions", "next_observations", "terminals")
    for key in required:
        if key not in dataset:
            raise ValueError(f"Dataset is missing required key '{key}'.")
    observations = np.asarray(dataset["observations"])
    actions = np.asarray(dataset["actions"])
    next_observations = np.asarray(dataset["next_observations"])
    terminals = np.asarray(dataset["terminals"])
    if observations.ndim != 2:
        raise ValueError(f"'observations' must be 2D, got {observations.shape}.")
    if next_observations.ndim != 2:
        raise ValueError(f"'next_observations' must be 2D, got {next_observations.shape}.")
    if actions.ndim == 1:
        actions = actions.reshape((-1, 1))
    elif actions.ndim != 2:
        raise ValueError(f"'actions' must be 1D or 2D, got {actions.shape}.")
    if terminals.ndim != 1:
        raise ValueError(f"'terminals' must be 1D, got {terminals.shape}.")
    n = observations.shape[0]
    if next_observations.shape[0] != n or actions.shape[0] != n or terminals.shape[0] != n:
        raise ValueError(
            "Dataset transition lengths mismatch: "
            f"obs={n}, next_obs={next_observations.shape[0]}, "
            f"actions={actions.shape[0]}, terminals={terminals.shape[0]}."
        )
    terminals = terminals.astype(bool, copy=False)
    if np.count_nonzero(terminals) == 0:
        raise ValueError(f"{dataset_name} has no terminal transitions.")
    return {
        "observations": observations.astype(np.float64, copy=False),
        "actions": actions.astype(np.float64, copy=False),
        "next_observations": next_observations.astype(np.float64, copy=False),
        "terminals": terminals,
    }, abs_path


def load_dropo_dataset(path):
    return load_transition_dataset(path, dataset_name="DROPO dataset")


class WormDropoAdapter:
    """Expose WormEnv through the numpy VecEnv-like API expected by rfdropo.RFDROPO."""

    def __init__(self, env):
        self.env = env
        self.num_envs = env.num_envs
        self.dyn_ind_to_name = env.dyn_ind_to_name
        # RFDROPO reads get_attr('spec')[0].id to detect environment-specific options.
        self.spec = type("Spec", (), {"id": "worm-v0"})()

    def reset(self):
        obs, _ = self.env.reset()
        return obs.detach().cpu().numpy()

    def step(self, action):
        action_t = torch.as_tensor(action, dtype=gs.tc_float, device=self.env.device)
        if action_t.ndim == 1:
            action_t = action_t.unsqueeze(0)
        obs, reward, done, extras = self.env.step(action_t)
        assert torch.isfinite(obs).all(), "NaN in runner obs"
        assert torch.isfinite(action_t).all(), "NaN in runner action"
        assert torch.isfinite(reward).all(), "NaN in rewards"
        return (
            obs.detach().cpu().numpy(),
            reward.detach().cpu().numpy(),
            done.detach().cpu().numpy(),
            extras,
        )

    def get_task_search_bounds(self):
        return self.env.get_task_search_bounds()

    def get_task_lower_bound(self, index):
        return self.env.get_task_lower_bound(index)

    def get_task_upper_bound(self, index):
        return self.env.get_task_upper_bound(index)

    def get_task(self):
        return self.env.get_task().detach().cpu().numpy()

    def set_task(self, *task):
        if len(task) == 1:
            arr = np.asarray(task[0], dtype=np.float64)
        else:
            arr = np.asarray(task, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape[0] != 2:
                raise ValueError(
                    f"Expected task vector length 2 [E, nu], got shape {arr.shape}."
                )
            arr = arr.reshape(1, 2)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Expected task matrix shape (N, 2), got {arr.shape}.")
        if self.env.dr_application_mode == "global_per_reset" and arr.shape[0] > 1:
            ref = np.repeat(arr[0:1], arr.shape[0], axis=0)
            if not np.allclose(arr, ref, atol=1e-8, rtol=0.0):
                raise RuntimeError(
                    "WormDropoAdapter received multiple distinct tasks, but "
                    "env is in dr_application_mode='global_per_reset' (shared global material only). "
                    "Use --dropo_now 1 on this backend."
                )
        if arr.shape[0] == 1 and self.env.num_envs > 1:
            arr = np.repeat(arr, self.env.num_envs, axis=0)
        env_ids = torch.arange(arr.shape[0], device=self.env.device, dtype=torch.long)
        self.env.set_task(arr, env_ids=env_ids)

    def get_attr(self, attr):
        if not hasattr(self, attr) and not hasattr(self.env, attr):
            raise AttributeError(f"Unknown attr '{attr}' in WormDropoAdapter.")
        value = getattr(self, attr) if hasattr(self, attr) else getattr(self.env, attr)
        return [value]


def run_dropo_inference(args, log_dir, base_env_kwargs):
    if args.dropo_dataset_path is None:
        raise ValueError("--dropo_dataset_path is required for DROPO inference.")
    dataset, dataset_path = load_dropo_dataset(args.dropo_dataset_path)
    print(
        f"[DROPO] Loaded dataset {dataset_path} "
        f"(N={dataset['observations'].shape[0]}, obs_dim={dataset['observations'].shape[1]}, "
        f"act_dim={dataset['actions'].shape[1]})."
    )

    dropo_num_envs = args.dropo_now
    dropo_env_kwargs = dict(base_env_kwargs)
    dropo_env = WormEnv(num_envs=dropo_num_envs, show_viewer=False, **dropo_env_kwargs)

    mat = dropo_env.worm.material
    per_env_supported = (
        hasattr(mat, "E")
        and hasattr(mat, "nu")
        and torch.is_tensor(mat.E)
        and torch.is_tensor(mat.nu)
        and mat.E.ndim > 0
        and mat.nu.ndim > 0
    )
    if (not per_env_supported) and dropo_env.dr_application_mode != "global_per_reset":
        raise RuntimeError(
            "Current Genesis backend does not expose per-env tensor-backed E/nu, "
            "so strict per-env DR is unavailable. "
            "Rerun with --dr_application_mode global_per_reset."
        )
    if (not per_env_supported) and args.dropo_now > 1:
        raise RuntimeError(
            "RF-DROPO with --dropo_now > 1 requires per-env task assignment, "
            "but this backend supports only global material updates. "
            "Use --dropo_now 1."
        )

    dropo_adapter = WormDropoAdapter(dropo_env)

    dropo = RFDROPO(
        sim_env=dropo_adapter,
        t_length=None,
        seed=args.seed,
        scaling=args.dropo_scaling,
        clip_state=args.dropo_clip_state,
        # Horizon scheduling (Sec. 4.3 of the paper)
        schedule=("none" if args.dropo_no_horizon_schedule else "horizon"),
        alpha=args.dropo_alpha,
    )
    dropo.set_offline_dataset(dataset, n=args.dropo_n_trajectories)

    class _NoopWandbConfig:
        def update(self, *args, **kwargs):
            return None

        def as_dict(self):
            return {}

    class _NoopWandb:
        def __init__(self):
            self.config = _NoopWandbConfig()

    dropo_wandb = None
    dropo_wandb_run_started = False
    if args.logger == "wandb":
        try:
            import wandb as _wandb
            if args.dropo_inference_only:
                if _wandb.run is None:
                    infer_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    _wandb.init(
                        config=vars(args),
                        dir=log_dir,
                        project=args.wandb_project,
                        group=(
                            args.wandb_group
                            if args.wandb_group
                            else f"{args.exp_name}_dropo_inference"
                        ),
                        name=f"{args.exp_name}_dropo_infer_seed{args.seed}_{infer_ts}",
                        save_code=True,
                    )
                    dropo_wandb_run_started = True
                dropo_wandb = _wandb
            else:
                dropo_wandb = _wandb if _wandb.run is not None else _NoopWandb()
        except Exception:
            dropo_wandb = _NoopWandb()
    else:
        dropo_wandb = _NoopWandb()

    try:
        start = time.time()
        best_phi, best_score, mse, elapsed_min = dropo.optimize_dynamics_distribution_resetfree(
            opt=args.dropo_opt,
            budget=args.dropo_budget,
            additive_variance=args.dropo_additive_variance,
            epsilon=args.dropo_epsilon,
            sample_size=args.dropo_sample_size,
            now=args.dropo_now,
            normalize=args.dropo_normalize,
            logstdevs=args.dropo_logstdevs,
            clip_episode_length=args.dropo_clip_episode_length,
            wandb=dropo_wandb,
            run_path=log_dir,
        )
        elapsed = elapsed_min * 60.0
        elapsed_wall = time.time() - start
        best_phi = np.asarray(best_phi, dtype=np.float64)
        if best_phi.shape != (4,):
            raise RuntimeError(
                f"[DROPO] Unexpected best_phi shape {best_phi.shape}; expected (4,) for [muE,stdE,muNu,stdNu]."
            )
        np.save(os.path.join(log_dir, "best_phi.npy"), best_phi)
        dist_file = save_dr_distribution(
            "truncnorm",
            ["YoungModulus", "PoissonRatio"],
            best_phi,
            log_dir,
            "dropo_truncnorm.bounds",
        )
        summary = {
            "dataset_path": dataset_path,
            "best_phi": best_phi.tolist(),
            "best_score": float(best_score),
            "mse": float(mse) if mse is not None else None,
            "elapsed_optimizer": float(elapsed),
            "elapsed_wall_seconds": float(elapsed_wall),
            "horizon_schedule": not args.dropo_no_horizon_schedule,
            "wandb_inference_run_started": bool(dropo_wandb_run_started),
        }
        with open(os.path.join(log_dir, "dropo_inference_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[DROPO] best_phi saved to {os.path.join(log_dir, 'best_phi.npy')}")
        print(f"[DROPO] truncnorm bounds saved to {dist_file}")
        print(f"[DROPO] best_phi = {best_phi.tolist()}")
        return best_phi, summary
    finally:
        if dropo_wandb_run_started:
            try:
                dropo_wandb.finish()
            except Exception:
                pass


class WormOnPolicyRunner(OnPolicyRunner):
    """Extends OnPolicyRunner with best-checkpoint and reward-curve tracking."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._patch_policy_std_safety()

class WormOnPolicyRunner(OnPolicyRunner):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._patch_policy_std_safety()

    def _patch_policy_std_safety(self, min_std=1e-4, max_std=1.0):
        import torch
        from torch.distributions import Normal

        actor_critic = self.alg.actor_critic
        original_act = actor_critic.act

        def safe_act(obs, masks=None, hidden_states=None):
            # Let the actor build/update its distribution first
            if hasattr(actor_critic, "update_distribution"):
                actor_critic.update_distribution(obs)

            # Force-safe distribution immediately before sampling
            if hasattr(actor_critic, "distribution"):
                loc = actor_critic.distribution.loc
                scale = actor_critic.distribution.scale
                loc = torch.nan_to_num(loc, nan=0.0, posinf=0.0, neginf=0.0)
                scale = torch.nan_to_num(scale, nan=1e-6, posinf=1.0, neginf=1e-6)

                actor_critic.distribution = Normal(
                    loc,
                    scale.clamp(min=1e-6, max=1.0)
                )

            # Keep raw std parameter sane too, if present
            if hasattr(actor_critic, "std"):
                with torch.no_grad():
                    actor_critic.std.data = torch.nan_to_num(
                        actor_critic.std.data, nan=min_std, posinf=max_std, neginf=min_std
                    )
                    actor_critic.std.data.clamp_(min=min_std, max=max_std)

            return actor_critic.distribution.sample()

        actor_critic.act = safe_act

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
        reward_history = []
        best_metric_history = []

        best_metric_name = self.cfg.get("best_metric", "cum_tip_forward_terminal")
        best_metric_value = -float("inf")
        best_saved = False
        code_saved_to_wandb = False

        # Patch log to track rewards and save best
        original_log = self.log

        def _to_scalar(value):
            if hasattr(value, "item"):
                return float(value.item())
            return float(value)

        def patched_log(locs):
            nonlocal code_saved_to_wandb
            original_log(locs)
            # Log Train/mean_reward and Train/mean_episode_length from episode infos when
            # rewbuffer is empty (rsl_rl skips them otherwise; ensures Train group exists on wandb)
            ep_infos = locs.get("ep_infos") or []
            if not locs.get("rewbuffer") and ep_infos and self.writer is not None:
                rew_totals = [_to_scalar(e["rew_total"]) for e in ep_infos if "rew_total" in e]
                ep_lens = [_to_scalar(e["episode_length"]) for e in ep_infos if "episode_length" in e]
                if rew_totals:
                    self.writer.add_scalar("Train/mean_reward", statistics.mean(rew_totals), locs["it"])
                if ep_lens:
                    self.writer.add_scalar("Train/mean_episode_length", statistics.mean(ep_lens), locs["it"])
            # Save worm code files to wandb on first iteration
            if (
                not code_saved_to_wandb
                and self.writer is not None
                and self.cfg.get("logger") == "wandb"
                and hasattr(self.writer, "save_file")
            ):
                code_dir = os.path.join(self.log_dir, "code")
                for name in ("worm_train.py", "worm_env.py"):
                    path = os.path.join(code_dir, name)
                    if os.path.exists(path):
                        self.writer.save_file(path)
                code_saved_to_wandb = True
            # Track reward history for plotting
            mean_r = None
            if locs.get("rewbuffer"):
                mean_r = statistics.mean(locs["rewbuffer"])
            elif ep_infos:
                rew_totals = [_to_scalar(e["rew_total"]) for e in ep_infos if "rew_total" in e]
                if rew_totals:
                    mean_r = statistics.mean(rew_totals)

            if mean_r is not None:
                reward_history.append((locs["it"], mean_r))

            # Compute episode metrics from ep_infos
            mean_cum_forward_terminal = None
            mean_cum_tip_forward_terminal = None

            if ep_infos:
                cum_forward_terms = [
                    _to_scalar(e["cum_forward_terminal"])
                    for e in ep_infos
                    if "cum_forward_terminal" in e
                ]
                cum_tip_forward_terms = [
                    _to_scalar(e["cum_tip_forward_terminal"])
                    for e in ep_infos
                    if "cum_tip_forward_terminal" in e
                ]

                if cum_forward_terms:
                    mean_cum_forward_terminal = statistics.mean(cum_forward_terms)
                if cum_tip_forward_terms:
                    mean_cum_tip_forward_terminal = statistics.mean(cum_tip_forward_terms)

            # Log the locomotion metrics explicitly
            if self.writer is not None:
                if mean_cum_forward_terminal is not None:
                    self.writer.add_scalar(
                        "Train/mean_cum_forward_terminal",
                        mean_cum_forward_terminal,
                        locs["it"],
                    )
                if mean_cum_tip_forward_terminal is not None:
                    self.writer.add_scalar(
                        "Train/mean_cum_tip_forward_terminal",
                        mean_cum_tip_forward_terminal,
                        locs["it"],
                    )

            # Select the metric used for model_best.pt
            metric_candidates = {
                "mean_reward": mean_r,
                "cum_forward_terminal": mean_cum_forward_terminal,
                "cum_tip_forward_terminal": mean_cum_tip_forward_terminal,
            }

            metric_value = metric_candidates.get(best_metric_name, None)

            if metric_value is not None:
                best_metric_history.append((locs["it"], metric_value))
                nonlocal best_metric_value, best_saved
                if metric_value > best_metric_value:
                    best_metric_value = metric_value
                    self.save(os.path.join(self.log_dir, "model_best.pt"))
                    best_saved = True
                    print(
                        f"Saved new best model_best.pt at iter {locs['it']} "
                        f"using {best_metric_name}={metric_value:.6f}"
                    )

        self.log = patched_log
        super().learn(num_learning_iterations, init_at_random_ep_len)
        self.log = original_log

        # Save model_best if never saved (use last model as fallback)
        if not best_saved and self.log_dir:
            import shutil
            last_path = os.path.join(
                self.log_dir, f"model_{self.current_learning_iteration}.pt"
            )
            best_path = os.path.join(self.log_dir, "model_best.pt")
            if os.path.exists(last_path):
                shutil.copy(last_path, best_path)
                print(f"Saved model_best.pt (copy of last checkpoint; {best_metric_name} never improved)")  

        # Save reward curve (always, even if empty)
        plot_path = os.path.join(self.log_dir, "reward_curve.png")
        plot_reward_curve(reward_history, plot_path)
        if reward_history:
            print(f"Reward curve saved to {plot_path}")
        else:
            print(
                f"WARNING: No reward data collected (rewbuffer empty). "
                f"Reward curve not saved. Check that episodes terminate."
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="worm-locomotion")
    parser.add_argument(
        "-B", "--num_envs", type=int, default=32,
        help="Number of parallel envs (256 may OOM on some GPUs)",
    )
    parser.add_argument("--max_iterations", type=int, default=3000)
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for Genesis and PPO training",
    )
    parser.add_argument(
        "--mesh_path",
        type=str,
        default=None,
        help="Path to worm mesh (auto-resolved if not set)",
    )
    parser.add_argument(
        "--logger",
        type=str,
        choices=["tensorboard", "wandb"],
        default="wandb",
        help="Logger: tensorboard or wandb",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="worm-locomotion",
        help="WandB project name (when --logger wandb)",
    )
    parser.add_argument(
        "--wandb_group",
        type=str,
        default=None,
        help="WandB group name (use same value across seeds to group runs)",
    )
    parser.add_argument(
        "--no_save_final_video",
        action="store_true",
        help="Do not record final evaluation video after training",
    )
    parser.add_argument(
        "--w_forward",
        type=float,
        default=3.0,
        help="Forward progress reward scale (default 5.0; soft worms need higher than 2.0)",
    )
    parser.add_argument(
        "--w_ctrl",
        type=float,
        default=1e-4,
        help="Control cost penalty scale (default 0; set >0 to regularize actuation)",
    )
    parser.add_argument(
        "--w_smooth",
        type=float,
        default=0.1,
        help="Smoothness reward scale (default 0.1; penalize jerky motion)",
    )
    parser.add_argument(
        "--w_idle",
        type=float,
        default=0.0,
        help="Idle penalty: penalize low actuation to prevent policy collapse (default 0.5)",
    )
    parser.add_argument(
        "--reward_mode",
        type=str,
        choices=[
            "velocity",
            "positive_progress",
            "signed_progress",
            "tip_signed",
            "mixed",
            "worm_smooth",
            "worm_wave",
        ],
        default="tip_signed",
        help="Forward reward type",
    )

    parser.add_argument(
        "--w_forward_vel",
        type=float,
        default=0.5,
        help="Weight for forward velocity term in mixed mode",
    )

    parser.add_argument(
        "--w_forward_step",
        type=float,
        default=1.0,
        help="Weight for forward displacement term in mixed mode",
    )
    # parser.add_argument(
    #     "--use_gait_params",
    #     action="store_true",
    #     help="Use gait-parameter actions: policy outputs [amp,offset,shift,freq] -> sinusoids (easier for soft locomotion)",
    # )
    parser.add_argument(
        "--use_gait_params",
        action="store_true",
        default=True,
        help="Use 2-parameter gait policy: [amplitude, phase_shift] -> traveling-wave actuation",
    )
    parser.add_argument(
        "--gait_actuation_mode",
        type=str,
        choices=["wave4", "single3", "onehot4"],
        default="single3",
        help="Gait actuation mapping: wave4 (all 4 with phase lag), single3 (only muscle 3 oscillates, worm.py-like), or onehot4 (exactly one muscle active each timestep).",
    )
    parser.add_argument(
        "--reference_line_y",
        type=float,
        default=None,
        help="Y position for reference line visualization (default: None, no line)",
    )
    parser.add_argument(
        "--material_preset",
        type=str,
        choices=sorted(WORM_MATERIAL_PRESETS),
        default="default",
        help="Young's modulus and its search bounds: 'default' (E=5e5, bounds [2e5, 7e5], "
             "used in the paper) or 'soft' (E=5000, bounds [2000, 7000]). "
             "--material_E, --dr_E_min and --dr_E_max override it.",
    )
    parser.add_argument(
        "--material_E",
        type=float,
        default=None,
        help="Young's modulus (E) for worm MPM muscle material (default: from --material_preset)",
    )
    parser.add_argument(
        "--material_nu",
        type=float,
        default=0.45,
        help="Poisson ratio (nu) for worm MPM muscle material",
    )
    parser.add_argument(
        "--material_rho",
        type=float,
        default=10000.0,
        help="Density (rho) for worm MPM muscle material",
    )
    parser.add_argument(
        "--train_udr",
        action="store_true",
        help="Enable uniform domain randomization for E/nu during training.",
    )
    parser.add_argument(
        "--dr_E_min",
        type=float,
        default=None,
        help="Search-space lower bound for YoungModulus (E) (default: from --material_preset).",
    )
    parser.add_argument(
        "--dr_E_max",
        type=float,
        default=None,
        help="Search-space upper bound for YoungModulus (E) (default: from --material_preset).",
    )
    parser.add_argument(
        "--dr_nu_min",
        type=float,
        default=0.4,
        help="Search-space lower bound for PoissonRatio (nu).",
    )
    parser.add_argument(
        "--dr_nu_max",
        type=float,
        default=0.4999,
        help="Search-space upper bound for PoissonRatio (nu).",
    )
    parser.add_argument(
        "--dr_seed",
        type=int,
        default=None,
        help="Optional RNG seed used to sample run-level UDR bounds. Defaults to --seed.",
    )
    parser.add_argument(
        "--dr_application_mode",
        type=str,
        choices=["strict_per_env", "global_per_reset"],
        default="strict_per_env",
        help="How DR parameters are applied: strict_per_env gives every env its own sample "
             "at its own reset; global_per_reset uses "
             "one shared sample per episode, with all envs resetting together.",
    )
    parser.add_argument(
        "--dry_run_udr",
        action="store_true",
        help="Sample/save UDR bounds and exit before Genesis/PPO startup.",
    )
    parser.add_argument(
        "--train_dropo",
        action="store_true",
        help="Enable DROPO pipeline (inference and/or DR training with inferred truncnorm).",
    )
    parser.add_argument(
        "--dropo_inference_only",
        action="store_true",
        help="Run only DROPO inference, save best_phi, and exit before PPO training.",
    )
    parser.add_argument(
        "--dropo_training_only",
        action="store_true",
        help="Skip inference and train DR policy from --dropo_bounds_path.",
    )
    parser.add_argument(
        "--dropo_dataset_path",
        type=str,
        default=None,
        help="Path to external DROPO dataset (.npy/.npz with observations/actions/next_observations/terminals).",
    )
    parser.add_argument(
        "--dropo_bounds_path",
        type=str,
        default=None,
        help="Path to inferred DROPO best_phi (.npy shape (4,)) for --dropo_training_only.",
    )
    parser.add_argument("--dropo_budget", type=int, default=5000)
    parser.add_argument("--dropo_sample_size", type=int, default=100)
    parser.add_argument("--dropo_n_trajectories", type=int, default=1)
    parser.add_argument("--dropo_opt", type=str, default="cma")
    parser.add_argument("--dropo_epsilon", type=float, default=1e-4)
    parser.add_argument("--dropo_additive_variance", default=True, action="store_true")
    parser.add_argument("--dropo_now", type=int, default=32)
    parser.add_argument("--dropo_normalize", default=True, action="store_true")
    parser.add_argument("--dropo_logstdevs", default=True, action="store_true")
    parser.add_argument("--dropo_scaling", default=False, action="store_true")
    parser.add_argument(
        "--dropo_denormalize",
        default=False,
        action="store_true",
        help="In --dropo_training_only mode, denormalize loaded best_phi from DROPO "
             "normalized space back to physical YoungModulus/PoissonRatio space.",
    )
    parser.add_argument("--dropo_alpha", type=float, default=1.0,
                        help="Horizon-growth rate alpha of RF-DROPO's horizon scheduling (Eq. 4 of the paper).")
    parser.add_argument("--dropo_no_horizon_schedule", default=False, action="store_true",
                        help="Disable horizon scheduling: use the whole trajectory from the first iteration "
                             "('No scheduling' in the paper).")
    parser.add_argument("--dropo_clip_state", type=int, default=None)
    parser.add_argument("--dropo_clip_episode_length", type=int, default=None)
    parser.add_argument(
        "--episode_length_steps",
        type=int,
        default=1000,
        help="Episode horizon in control timesteps (overrides episode_length_s when set)",
    )

    parser.add_argument(
        "--clamp_actuation",
        action="store_true",
        help="Clamp final muscle actuation to [0, 1] before sending to Genesis",
    )
    parser.add_argument(
        "--w_terminal_progress",
        type=float,
        default=0.0,
        help="Terminal progress bonus weight (recommended 0.0 while debugging locomotion)",
    )
    parser.add_argument(
        "--timeout_terminal_bonus_only",
        action="store_true",
        default=True,
        help="Apply terminal progress bonus only on timeout terminations",
    )
    parser.add_argument(
        "--w_upward_vel",
        type=float,
        default=1.0,
        help="Penalty weight for positive COM vertical velocity",
    )
    parser.add_argument(
        "--w_air",
        type=float,
        default=3.0,
        help="Penalty weight for COM rising above nominal height",
    )
    parser.add_argument(
        "--gait_omega",
        type=float,
        default=0.08,
        help="Oscillator phase increment per control step in gait mode",
    )
    parser.add_argument(
        "--single3_offset",
        type=float,
        default=0.5,
        help="DC offset for single3 gait mode",
    )
    parser.add_argument(
        "--single3_amp_min",
        type=float,
        default=0.9,
        help="Minimum amplitude for single3 gait mode",
    )
    parser.add_argument(
        "--single3_amp_max",
        type=float,
        default=1.1,
        help="Maximum amplitude for single3 gait mode",
    )
    parser.add_argument(
        "--best_metric",
        type=str,
        choices=["mean_reward", "cum_forward_terminal", "cum_tip_forward_terminal"],
        default="cum_tip_forward_terminal",
        help="Metric used to select model_best.pt",
    )
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--entropy_coef", type=float, default=5e-5)
    parser.add_argument("--init_noise_std", type=float, default=0.2)
    args = parser.parse_args()

    preset = WORM_MATERIAL_PRESETS[args.material_preset]
    if args.material_E is None:
        args.material_E = preset["material_E"]
    if args.dr_E_min is None:
        args.dr_E_min = preset["dr_E_min_search"]
    if args.dr_E_max is None:
        args.dr_E_max = preset["dr_E_max_search"]
    if not args.dr_E_min <= args.material_E <= args.dr_E_max:
        print(
            f"[WARNING] material_E={args.material_E} is outside the E search bounds "
            f"[{args.dr_E_min}, {args.dr_E_max}]."
        )

    if args.train_udr and args.train_dropo:
        raise ValueError("Use only one DR pipeline among --train_udr and --train_dropo.")
    if args.dropo_inference_only and args.dropo_training_only:
        raise ValueError("--dropo_inference_only and --dropo_training_only are mutually exclusive.")
    if (args.dropo_inference_only or args.dropo_training_only) and not args.train_dropo:
        raise ValueError(
            "--dropo_inference_only/--dropo_training_only require --train_dropo."
        )
    if args.dropo_now <= 0:
        raise ValueError("--dropo_now must be > 0.")
    if args.dropo_sample_size <= 0:
        raise ValueError("--dropo_sample_size must be > 0.")
    if args.dropo_budget <= 0:
        raise ValueError("--dropo_budget must be > 0.")
    if args.dropo_n_trajectories <= 0:
        raise ValueError("--dropo_n_trajectories must be > 0.")
    if args.dropo_clip_episode_length is not None and args.dropo_clip_episode_length <= 0:
        raise ValueError("--dropo_clip_episode_length must be > 0 when provided.")

    run_id = make_run_id()
    log_dir = f"./logs/{args.exp_name}_{run_id}"
    os.makedirs(log_dir, exist_ok=True)
    print(f"Run ID: {run_id} | Log dir: {log_dir}")

    train_cfg = get_train_cfg(
        args.exp_name,
        args.max_iterations,
        logger=args.logger,
        wandb_project=args.wandb_project,
        wandb_group=args.wandb_group,
        learning_rate=args.learning_rate,
        entropy_coef=args.entropy_coef,
        init_noise_std=args.init_noise_std,
    )
    # Keep a full snapshot of CLI parameters in training config so WandB config
    # includes all run-time knobs used for this experiment.
    train_cfg["cli_args"] = vars(args).copy()
    train_cfg["seed"] = args.seed
    train_cfg["best_metric"] = args.best_metric
    if args.logger == "wandb":
        os.environ["WANDB_NAME"] = f"{args.exp_name}_{run_id}"
        if args.wandb_group:
            # Set both env variants for compatibility with different wandb wrappers.
            os.environ["WANDB_RUN_GROUP"] = args.wandb_group
            os.environ["WANDB_GROUP"] = args.wandb_group

    env_cfg = {
        "mesh_path": args.mesh_path,
        "reward_mode": args.reward_mode,
        "w_forward": args.w_forward,
        "w_forward_vel": args.w_forward_vel,
        "w_forward_step": args.w_forward_step,
        "w_ctrl": args.w_ctrl,
        "w_smooth": args.w_smooth,
        "w_idle": args.w_idle,
        "use_gait_params": args.use_gait_params,
        "gait_actuation_mode": args.gait_actuation_mode,
        "material_E": args.material_E,
        "material_nu": args.material_nu,
        "material_rho": args.material_rho,
        "episode_length_steps": args.episode_length_steps,
        "clamp_actuation": args.clamp_actuation,
        "w_terminal_progress": args.w_terminal_progress,
        "timeout_terminal_bonus_only": args.timeout_terminal_bonus_only,
        "w_upward_vel": args.w_upward_vel,
        "w_air": args.w_air,
        "gait_omega": args.gait_omega,
        "single3_offset": args.single3_offset,
        "single3_amp_min": args.single3_amp_min,
        "single3_amp_max": args.single3_amp_max,
        "train_udr": args.train_udr,
        "dr_E_min_search": args.dr_E_min,
        "dr_E_max_search": args.dr_E_max,
        "dr_nu_min_search": args.dr_nu_min,
        "dr_nu_max_search": args.dr_nu_max,
        "dr_application_mode": args.dr_application_mode,
        "train_dropo": args.train_dropo,
    }
    # Mirror environment/runtime settings into train_cfg for logger backends
    # (notably WandB config visibility).
    train_cfg["env_cfg"] = env_cfg.copy()

    run_udr_bounds = None
    run_udr_seed = args.dr_seed if args.dr_seed is not None else args.seed
    if args.train_udr:
        run_udr_bounds, run_udr_seed = sample_udr_bounds_once(args)
        env_cfg["dr_type"] = "uniform"
        env_cfg["dr_uniform_bounds"] = run_udr_bounds.tolist()
        env_cfg["dr_param_names"] = ["YoungModulus", "PoissonRatio"]
        env_cfg["dr_seed"] = run_udr_seed
        env_cfg["dr_search_space_bounds"] = {
            "YoungModulus": [args.dr_E_min, args.dr_E_max],
            "PoissonRatio": [args.dr_nu_min, args.dr_nu_max],
        }
        print(
            "Sampled run-level UDR bounds: "
            f"E=[{run_udr_bounds[0]}, {run_udr_bounds[1]}], "
            f"nu=[{run_udr_bounds[2]}, {run_udr_bounds[3]}] "
            f"(seed={run_udr_seed})"
        )
        print(f"UDR application mode: {args.dr_application_mode}")
        train_cfg["udr"] = {
            "enabled": True,
            "type": "uniform",
            "seed": run_udr_seed,
            "search_space_bounds": env_cfg["dr_search_space_bounds"],
            "sampled_bounds": env_cfg["dr_uniform_bounds"],
            "application_mode": args.dr_application_mode,
        }
    else:
        train_cfg["udr"] = {"enabled": False}

    # Save code version for reproducibility (files + hashes in config)
    save_code_version(log_dir, train_cfg)

    pickle.dump(
        {
            "train_cfg": train_cfg,
            "num_envs": args.num_envs,
            "run_id": run_id,
            "env_cfg": env_cfg,
        },
        open(f"{log_dir}/cfgs.pkl", "wb"),
    )

    if args.dry_run_udr:
        if not args.train_udr:
            raise ValueError("--dry_run_udr requires --train_udr.")
        if run_udr_bounds is None:
            raise RuntimeError(
                "Internal error: run_udr_bounds is None while --dry_run_udr is enabled."
            )
        udr_file = save_uniform_distr(
            dynamics_names=["YoungModulus", "PoissonRatio"],
            uniform_dr=run_udr_bounds,
            path=log_dir,
        )
        print(f"[UDR Dry Run] Distribution saved to {udr_file}")
        print(
            "[UDR Dry Run] Sampled bounds "
            f"E=[{run_udr_bounds[0]}, {run_udr_bounds[1]}], "
            f"nu=[{run_udr_bounds[2]}, {run_udr_bounds[3]}], seed={run_udr_seed}"
        )
        print("[UDR Dry Run] Exiting before Genesis/PPO initialization.")
        return

    gs.init(
        backend=gs.cuda,
        precision="32",
        logging_level="warning",
        seed=train_cfg["seed"],
        performance_mode=True,
    )

    base_env_kwargs = dict(
        mesh_path=args.mesh_path,
        reward_mode=args.reward_mode,
        w_forward=args.w_forward,
        w_forward_vel=args.w_forward_vel,
        w_forward_step=args.w_forward_step,
        w_ctrl=args.w_ctrl,
        w_smooth=args.w_smooth,
        w_idle=args.w_idle,
        use_gait_params=args.use_gait_params,
        gait_actuation_mode=args.gait_actuation_mode,
        reference_line_y=args.reference_line_y,
        material_E=args.material_E,
        material_nu=args.material_nu,
        material_rho=args.material_rho,
        dr_E_min_search=args.dr_E_min,
        dr_E_max_search=args.dr_E_max,
        dr_nu_min_search=args.dr_nu_min,
        dr_nu_max_search=args.dr_nu_max,
        dr_application_mode=args.dr_application_mode,
        episode_length_steps=args.episode_length_steps,
        clamp_actuation=args.clamp_actuation,
        w_terminal_progress=args.w_terminal_progress,
        timeout_terminal_bonus_only=args.timeout_terminal_bonus_only,
        w_upward_vel=args.w_upward_vel,
        w_air=args.w_air,
        gait_omega=args.gait_omega,
        single3_offset=args.single3_offset,
        single3_amp_min=args.single3_amp_min,
        single3_amp_max=args.single3_amp_max,
    )
    env = WormEnv(
        num_envs=args.num_envs,
        show_viewer=False,
        **base_env_kwargs,
    )

    dropo_best_phi = None
    train_cfg["dropo"] = {"enabled": False}
    if args.train_udr:
        if run_udr_bounds is None:
            raise RuntimeError("Internal error: run_udr_bounds is None while --train_udr is enabled.")
        env.set_dr_distribution(dr_type="uniform", distr=run_udr_bounds)
        env.set_dr_training(True)
        udr_file = save_uniform_distr(
            dynamics_names=["YoungModulus", "PoissonRatio"],
            uniform_dr=run_udr_bounds,
            path=log_dir,
        )
        print(f"UDR distribution saved to {udr_file}")
        train_cfg["dropo"] = {"enabled": False}
    elif args.train_dropo:
        if args.dropo_training_only:
            if args.dropo_bounds_path is None:
                raise ValueError("--dropo_training_only requires --dropo_bounds_path.")
            dropo_bounds_path = os.path.abspath(args.dropo_bounds_path)
            if not os.path.exists(dropo_bounds_path):
                raise FileNotFoundError(f"DROPO bounds file not found: {dropo_bounds_path}")
            dropo_best_phi = np.asarray(np.load(dropo_bounds_path), dtype=np.float64)
            if dropo_best_phi.shape != (4,):
                raise ValueError(
                    f"DROPO bounds must have shape (4,), got {dropo_best_phi.shape} from {dropo_bounds_path}."
                )
            if args.dropo_denormalize:
                min_task, max_task = env.get_task_search_bounds()
                e_smin, e_smax = float(min_task[0]), float(max_task[0])
                nu_smin, nu_smax = float(min_task[1]), float(max_task[1])

                normalized_width = 4.0

                def _stdev_bounds(smin, smax):
                    width = float(smax - smin)
                    initial_std = width / 8.0
                    stdev_lower_bound = float(np.min([0.00001, initial_std - 1e-5]))
                    stdev_upper_bound = float(width / 4.0)
                    if stdev_lower_bound <= 0.0 or not np.isfinite(stdev_lower_bound):
                        raise ValueError(
                            f"[DROPO] Invalid stdev lower bound for search interval [{smin}, {smax}]: {stdev_lower_bound}."
                        )
                    if stdev_upper_bound <= 0.0 or not np.isfinite(stdev_upper_bound):
                        raise ValueError(
                            f"[DROPO] Invalid stdev upper bound for search interval [{smin}, {smax}]: {stdev_upper_bound}."
                        )
                    if stdev_lower_bound >= stdev_upper_bound:
                        raise ValueError(
                            f"[DROPO] Invalid stdev bounds for search interval [{smin}, {smax}]: "
                            f"lower={stdev_lower_bound} >= upper={stdev_upper_bound}."
                        )
                    return stdev_lower_bound, stdev_upper_bound

                def _denormalize_one(norm_mean, norm_std, smin, smax, stdev_lower, stdev_upper):
                    mean = (float(norm_mean) * (float(smax) - float(smin))) / normalized_width + float(smin)
                    if not args.dropo_logstdevs:
                        std = (float(norm_std) * (stdev_upper - stdev_lower)) / normalized_width + stdev_lower
                    else:
                        # std = a × (b/a)^(x/normalized_width)
                        std = stdev_lower * ((stdev_upper / stdev_lower) ** (float(norm_std) / normalized_width))
                    return mean, std

                muE_den, stdE_den = _denormalize_one(
                    dropo_best_phi[0],
                    dropo_best_phi[1],
                    e_smin,
                    e_smax,
                    *_stdev_bounds(e_smin, e_smax),
                )
                muNu_den, stdNu_den = _denormalize_one(
                    dropo_best_phi[2],
                    dropo_best_phi[3],
                    nu_smin,
                    nu_smax,
                    *_stdev_bounds(nu_smin, nu_smax),
                )
                dropo_best_phi = np.asarray(
                    [muE_den, stdE_den, muNu_den, stdNu_den], dtype=np.float64
                )

                print(
                    "[DROPO] Denormalized loaded best_phi from normalized space "
                    f"(dropo_logstdevs={args.dropo_logstdevs}). "
                    f"Result muE={muE_den}, muNu={muNu_den}."
                )

                # Fail fast if denormalization didn't bring parameters into the right units.
                if not (e_smin <= float(dropo_best_phi[0]) <= e_smax) or not (
                    nu_smin <= float(dropo_best_phi[2]) <= nu_smax
                ):
                    raise ValueError(
                        f"[DROPO] Denormalization did not bring parameters into the physical search space. "
                        f"Loaded(denorm) muE={float(dropo_best_phi[0])}, muNu={float(dropo_best_phi[2])}, "
                        f"expected muE in [{e_smin}, {e_smax}] and muNu in [{nu_smin}, {nu_smax}]. "
                        f"Original file: {dropo_bounds_path}."
                    )

            print(f"[DROPO] Loaded best_phi from {dropo_bounds_path}: {dropo_best_phi.tolist()}")
        else:
            dropo_best_phi, dropo_summary = run_dropo_inference(
                args=args,
                log_dir=log_dir,
                base_env_kwargs=base_env_kwargs,
            )
            train_cfg["dropo_inference"] = dropo_summary
            if args.dropo_inference_only:
                env_cfg["dr_type"] = "truncnorm"
                env_cfg["dr_truncnorm_bounds"] = dropo_best_phi.tolist()
                env_cfg["dropo_best_phi_path"] = os.path.join(log_dir, "best_phi.npy")
                with open(f"{log_dir}/cfgs.pkl", "wb") as f:
                    pickle.dump(
                        {
                            "train_cfg": train_cfg,
                            "num_envs": args.num_envs,
                            "run_id": run_id,
                            "env_cfg": env_cfg,
                        },
                        f,
                    )
                print("[DROPO] Inference-only mode complete. Exiting before PPO training.")
                return

        env.set_dr_distribution(dr_type="truncnorm", distr=dropo_best_phi)
        env.set_dr_training(True)
        env_cfg["dr_type"] = "truncnorm"
        env_cfg["dr_truncnorm_bounds"] = dropo_best_phi.tolist()
        env_cfg["dropo_best_phi_path"] = os.path.join(log_dir, "best_phi.npy")
        np.save(env_cfg["dropo_best_phi_path"], dropo_best_phi)
        dropo_dist_file = save_dr_distribution(
            "truncnorm",
            ["YoungModulus", "PoissonRatio"],
            dropo_best_phi,
            log_dir,
            "dropo_truncnorm.bounds",
        )
        print(f"[DROPO] Truncnorm distribution saved to {dropo_dist_file}")
        train_cfg["dropo"] = {
            "enabled": True,
            "type": "truncnorm",
            "best_phi": dropo_best_phi.tolist(),
            "application_mode": args.dr_application_mode,
            "inference_only": args.dropo_inference_only,
            "training_only": args.dropo_training_only,
        }
    else:
        train_cfg["dropo"] = {"enabled": False}

    # Refresh persisted cfg after DR resolution (UDR/DROPO can modify env_cfg/train_cfg).
    train_cfg["env_cfg"] = env_cfg.copy()
    with open(f"{log_dir}/cfgs.pkl", "wb") as f:
        pickle.dump(
            {
                "train_cfg": train_cfg,
                "num_envs": args.num_envs,
                "run_id": run_id,
                "env_cfg": env_cfg,
            },
            f,
        )

    runner = WormOnPolicyRunner(env, train_cfg, log_dir, device=gs.device)
    runner.add_git_repo_to_log(os.path.abspath(__file__))

    shared_dr = env.get_dr_training() and env.dr_application_mode == "global_per_reset"
    # The runner does not reset the env: set the start positions that progress is
    # measured from, and sample the first episode's materials.
    env.reset()

    runner.learn(
        num_learning_iterations=args.max_iterations,
        # With a shared material all envs must start and end their episodes together.
        init_at_random_ep_len=not shared_dr,
    )

    if not args.no_save_final_video:
        print("Recording final evaluation video...")
        eval_env = WormEnv(
            num_envs=1,
            show_viewer=False,
            mesh_path=args.mesh_path,
            add_camera_for_recording=True,
            reward_mode=args.reward_mode,
            w_forward=args.w_forward,
            w_forward_vel=args.w_forward_vel,
            w_forward_step=args.w_forward_step,
            w_ctrl=args.w_ctrl,
            w_smooth=args.w_smooth,
            w_idle=args.w_idle,
            use_gait_params=args.use_gait_params,
            gait_actuation_mode=args.gait_actuation_mode,
            material_E=args.material_E,
            material_nu=args.material_nu,
            material_rho=args.material_rho,
            dr_E_min_search=args.dr_E_min,
            dr_E_max_search=args.dr_E_max,
            dr_nu_min_search=args.dr_nu_min,
            dr_nu_max_search=args.dr_nu_max,
            dr_application_mode=args.dr_application_mode,
            episode_length_steps=args.episode_length_steps,
        )
        policy = runner.get_inference_policy(device=gs.device)
        try:
            video_path = run_final_video(eval_env, policy, log_dir)
            print(f"Final eval video saved to {video_path}")
        except Exception as e:
            print(f"WARNING: Could not record final video: {e}")
    else:
        print(
            "Final video recording disabled. "
            "Run worm_eval.py on this run to evaluate and record later."
        )


if __name__ == "__main__":
    main()
