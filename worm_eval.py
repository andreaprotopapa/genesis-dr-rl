"""
Evaluate a trained worm policy: load checkpoint, run rollout, save video and reward plot.
Outputs to <exp_dir>/eval/

This version is robust to auto-resetting envs:
- prefers terminal metrics captured before reset when available
- reports both tip and COM displacement
- can stop on the first completed episode for clean single-episode videos
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import subprocess
import sys
from importlib import metadata
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import yaml
except ImportError as e:
    raise ImportError(
        "YAML batch config requires PyYAML. Install with: pip install pyyaml"
    ) from e

try:
    ver = metadata.version("rsl-rl-lib")
    if ver != "2.2.4":
        raise ImportError(
            f"Please install 'rsl-rl-lib==2.2.4'. Found: {ver}"
        )
except metadata.PackageNotFoundError as e:
    raise ImportError(
        "Please install 'rsl-rl-lib==2.2.4' for evaluation."
    ) from e

import torch
import genesis as gs

from rsl_rl.runners import OnPolicyRunner

from worm_env import WORM_MATERIAL_PRESETS, WormEnv
_ENV_MODULE_NAME = "worm_env"

def plot_episode_reward(rewards, save_path, reward_components=None):
    """Plot reward per step during the episode, with optional per-term breakdown."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = list(range(len(rewards)))
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True, height_ratios=[1, 1])

    ax = axes[0]
    ax.plot(steps, rewards, alpha=0.8, color="black", label="Total")
    ax.set_ylabel("Total reward")
    ax.set_title("Reward evolution during episode")
    ax.grid(True, alpha=0.3)
    if rewards:
        ax.axhline(y=sum(rewards) / len(rewards), color="gray", linestyle="--", alpha=0.7)
    ax.legend(loc="upper right")

    ax = axes[1]
    if reward_components:
        for name, values in reward_components.items():
            ax.plot(steps, values, alpha=0.8, label=name)
        ax.set_ylabel("Reward term")
        ax.legend(loc="upper right", fontsize=8)
    else:
        ax.plot(steps, rewards, alpha=0.8, color="black", label="Total")
        ax.set_ylabel("Reward")
        ax.legend(loc="upper right")
    ax.set_xlabel("Step")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def _to_float_scalar(x):
    if x is None:
        return None
    if isinstance(x, (float, int)):
        return float(x)
    if torch.is_tensor(x):
        if x.numel() == 1:
            return float(x.item())
        raise ValueError(f"Expected scalar tensor, got shape {tuple(x.shape)}")
    return float(x)


def _get_live_tip_and_com_y(env, env_idx=0):
    pos, _ = env._get_worm_state()
    tip_y = pos[env_idx, :, 1].min().item()
    com_y = pos[env_idx, :, 1].mean().item()
    return tip_y, com_y


def run_eval_rollout(
    env,
    policy,
    num_steps,
    video_path=None,
    print_actions=False,
    stop_on_first_done=True,
    collect_dataset=False,
):
    rewards_per_step = []
    reward_components = {}
    terminal_cum_forward = []
    terminal_cum_tip_forward = []
    terminal_rew_total = []
    transition_dataset = (
        {
            "observations": [],
            "actions": [],
            "next_observations": [],
            "terminals": [],
        }
        if collect_dataset
        else None
    )

    labels = {
        "step_rew_forward": "Forward",
        "step_rew_ctrl": "Ctrl cost",
        "step_rew_smooth": "Smooth",
        "step_rew_idle": "Idle",
        "step_rew_center": "Center",
        "step_rew_terminal": "Terminal",
        "step_rew_vert": "Vertical",
        "step_rew_height": "Height",
        "step_rew_lateral": "Lateral",
        "step_rew_wave": "Wave",
    }

    obs, _ = env.reset()
    obs = obs.to(env.device)

    pos0, _ = env._get_worm_state()
    initial_tip_y = pos0[0, :, 1].min().item()
    initial_com_y = pos0[0, :, 1].mean().item()

    final_tip_y = initial_tip_y
    final_com_y = initial_com_y

    completed_episode = False
    done_step = None

    if video_path and getattr(env, "record_cam", None) is not None:
        env.record_cam.start_recording()
        env.record_cam.render()  # initial frame

    for i in range(num_steps):
        obs_before_step = obs.clone()
        with torch.inference_mode():
            actions = policy(obs)
            if print_actions:
                print(f"Step {i} actions: {actions}")

        # Render BEFORE step, otherwise the timeout step shows the reset worm
        # We already rendered the initial frame above, so skip here on i == 0.
        if i > 0 and video_path and getattr(env, "record_cam", None) is not None:
            env.record_cam.render()

        obs, reward, done, extras = env.step(actions)
        obs = obs.to(env.device)

        if collect_dataset:
            done_np = done.detach().cpu().numpy() if torch.is_tensor(done) else np.asarray(done)
            transition_dataset["observations"].append(
                obs_before_step[0].detach().cpu().numpy()
            )
            transition_dataset["actions"].append(actions[0].detach().cpu().numpy())
            transition_dataset["next_observations"].append(obs[0].detach().cpu().numpy())
            transition_dataset["terminals"].append(bool(done_np[0]))

        rewards_per_step.append(reward.mean().item())
        for key, label in labels.items():
            if key in extras:
                reward_components.setdefault(label, []).append(extras[key])

        done0 = bool(done[0].item()) if torch.is_tensor(done) and done.ndim > 0 else bool(done)

        if done0:
            completed_episode = True
            done_step = i

            # Use terminal metrics captured before auto-reset
            if isinstance(extras, dict):
                if "episode" in extras and isinstance(extras["episode"], dict):
                    ep_rew_total = extras["episode"].get("rew_total")
                    if ep_rew_total is not None:
                        terminal_rew_total.append(float(ep_rew_total))

                if "terminal_cum_forward" in extras:
                    tcf = extras["terminal_cum_forward"]
                    terminal_cum_forward.append(float(tcf[0].item()) if torch.is_tensor(tcf) else float(tcf))

                if "terminal_cum_tip_forward" in extras:
                    tctf = extras["terminal_cum_tip_forward"]
                    terminal_cum_tip_forward.append(float(tctf[0].item()) if torch.is_tensor(tctf) else float(tctf))

                if "terminal_tip_y" in extras:
                    tty = extras["terminal_tip_y"]
                    final_tip_y = float(tty[0].item()) if torch.is_tensor(tty) else float(tty)

                if "terminal_com_pos" in extras:
                    tcp = extras["terminal_com_pos"]
                    if torch.is_tensor(tcp):
                        final_com_y = float(tcp[0, 1].item())
                    else:
                        final_com_y = float(tcp[0][1])

            if stop_on_first_done:
                break

        else:
            # Only update live metrics while episode is still alive
            pos_live, _ = env._get_worm_state()
            final_tip_y = pos_live[0, :, 1].min().item()
            final_com_y = pos_live[0, :, 1].mean().item()

    if video_path and getattr(env, "record_cam", None) is not None:
        env.record_cam.stop_recording(video_path, fps=60)

    tip_delta_y = final_tip_y - initial_tip_y
    com_delta_y = final_com_y - initial_com_y

    tip_forward_signed = -tip_delta_y
    com_forward_signed = -com_delta_y

    print(f"initial_tip_y: {initial_tip_y}")
    print(f"final_tip_y: {final_tip_y}")
    print(f"[Eval] Tip y signed displacement (final_y - initial_y): {tip_delta_y:.12f}")
    print(f"[Eval] Tip y absolute displacement: {abs(tip_delta_y):.12f}")

    print(f"initial_com_y: {initial_com_y}")
    print(f"final_com_y: {final_com_y}")
    print(f"[Eval] COM y signed displacement (final_y - initial_y): {com_delta_y:.12f}")
    print(f"[Eval] COM forward displacement (-delta_y): {com_forward_signed:.12f}")

    eval_stats = {
        "tip_delta_y_signed": tip_delta_y,
        "tip_delta_y_abs": abs(tip_delta_y),
        "tip_forward_signed": tip_forward_signed,
        "com_delta_y_signed": com_delta_y,
        "com_forward_signed": com_forward_signed,
        "num_completed_episodes": len(terminal_cum_forward),
        "terminal_cum_forward_values": terminal_cum_forward,
        "terminal_cum_tip_forward_values": terminal_cum_tip_forward,
        "terminal_rew_total_values": terminal_rew_total,
        "terminal_cum_forward_mean": (
            sum(terminal_cum_forward) / len(terminal_cum_forward)
            if terminal_cum_forward else None
        ),
        "terminal_cum_tip_forward_mean": (
            sum(terminal_cum_tip_forward) / len(terminal_cum_tip_forward)
            if terminal_cum_tip_forward else None
        ),
        "terminal_rew_total_mean": (
            sum(terminal_rew_total) / len(terminal_rew_total)
            if terminal_rew_total else None
        ),
        "completed_episode": completed_episode,
        "done_step": done_step,
    }

    if terminal_cum_forward:
        print(
            "[Eval] Terminal cum_forward (training-aligned): "
            f"mean={eval_stats['terminal_cum_forward_mean']:.12f}, "
            f"episodes={len(terminal_cum_forward)}"
        )
    else:
        print(
            "[Eval] No completed episode in rollout; terminal cum_forward unavailable."
        )

    reward_components = {k: v for k, v in reward_components.items() if v}
    if collect_dataset:
        for key in transition_dataset:
            transition_dataset[key] = np.asarray(transition_dataset[key])
    return rewards_per_step, reward_components, eval_stats, transition_dataset


def _load_bounds_from_udr_text(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    if not lines:
        raise ValueError(f"UDR bounds file is empty: {path}")
    if lines[0] != "uniform":
        raise ValueError(
            f"Unsupported distribution '{lines[0]}' in {path}. Only 'uniform' is supported."
        )
    values = []
    i = 1
    while i < len(lines):
        # Expected alternating lines:
        # parameter_name
        # <min>, <max>
        if i + 1 >= len(lines):
            raise ValueError(f"Malformed udr.bounds file at line {i + 1}: {path}")
        bounds_line = lines[i + 1]
        chunks = [c.strip() for c in bounds_line.split(",")]
        if len(chunks) != 2:
            raise ValueError(
                f"Malformed bounds line '{bounds_line}' in {path}; expected '<min>, <max>'."
            )
        values.extend([float(chunks[0]), float(chunks[1])])
        i += 2
    return np.asarray(values, dtype=np.float64)


def _validate_dropo_dataset(dataset):
    required = ("observations", "actions", "next_observations", "terminals")
    for key in required:
        if key not in dataset:
            raise ValueError(f"Dataset is missing required key '{key}'.")

    observations = np.asarray(dataset["observations"])
    actions = np.asarray(dataset["actions"])
    next_observations = np.asarray(dataset["next_observations"])
    terminals = np.asarray(dataset["terminals"])

    if observations.ndim != 2:
        raise ValueError(f"'observations' must be 2D, got shape {observations.shape}.")
    if next_observations.ndim != 2:
        raise ValueError(
            f"'next_observations' must be 2D, got shape {next_observations.shape}."
        )
    if actions.ndim == 1:
        actions = actions.reshape((-1, 1))
    elif actions.ndim != 2:
        raise ValueError(f"'actions' must be 1D or 2D, got shape {actions.shape}.")
    if terminals.ndim != 1:
        raise ValueError(f"'terminals' must be 1D, got shape {terminals.shape}.")

    n = observations.shape[0]
    if next_observations.shape[0] != n or actions.shape[0] != n or terminals.shape[0] != n:
        raise ValueError(
            "Dataset transition lengths mismatch: "
            f"obs={n}, next_obs={next_observations.shape[0]}, "
            f"actions={actions.shape[0]}, terminals={terminals.shape[0]}."
        )
    terminals = terminals.astype(bool, copy=False)
    if np.count_nonzero(terminals) == 0:
        raise ValueError("Dataset has no terminal transitions; DROPO trajectory extraction needs at least one.")

    return {
        "observations": observations.astype(np.float64, copy=False),
        "actions": actions.astype(np.float64, copy=False),
        "next_observations": next_observations.astype(np.float64, copy=False),
        "terminals": terminals,
    }


def load_dropo_dataset(path):
    abs_path = os.path.abspath(path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Dataset file not found: {abs_path}")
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
                f"Unsupported dataset format in {abs_path}. Expected dict-style .npy or .npz."
            )
    validated = _validate_dropo_dataset(dataset)
    return validated, abs_path


def save_dropo_dataset(path, dataset, metadata=None):
    validated = _validate_dropo_dataset(dataset)
    payload = dict(validated)
    if metadata is not None:
        payload["metadata"] = metadata
    out_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, payload)
    return out_path


def _load_dr_distribution_from_text(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    if len(lines) < 3:
        raise ValueError(f"Malformed DR distribution text file: {path}")
    dr_type = lines[0]
    values = []
    i = 1
    while i < len(lines):
        if i + 1 >= len(lines):
            raise ValueError(f"Malformed DR file at line {i + 1}: {path}")
        bounds_line = lines[i + 1]
        chunks = [c.strip() for c in bounds_line.split(",")]
        if len(chunks) != 2:
            raise ValueError(
                f"Malformed bounds line '{bounds_line}' in {path}; expected '<v1>, <v2>'."
            )
        values.extend([float(chunks[0]), float(chunks[1])])
        i += 2
    return dr_type, np.asarray(values, dtype=np.float64)


def _resolve_eval_dr_distribution(args, env_cfg):
    if args.distribution_type not in ("uniform", "truncnorm"):
        raise ValueError(
            f"Unsupported --distribution_type '{args.distribution_type}'. "
            "Supported types: uniform, truncnorm."
        )

    source = None
    if args.bounds_path is not None:
        bounds_path = os.path.abspath(args.bounds_path)
        if not os.path.exists(bounds_path):
            raise FileNotFoundError(f"Bounds file not found: {bounds_path}")
        if bounds_path.endswith(".npy"):
            bounds = np.asarray(np.load(bounds_path), dtype=np.float64)
            dr_type = args.distribution_type
        else:
            dr_type, bounds = _load_dr_distribution_from_text(bounds_path)
        if source is None:
            source = bounds_path
    else:
        dr_type = args.distribution_type
        if dr_type == "uniform":
            if "dr_uniform_bounds" not in env_cfg:
                raise ValueError(
                    "--test_rand_dynamics requires either --bounds_path or "
                    "'dr_uniform_bounds' saved in cfgs.pkl."
                )
            bounds = np.asarray(env_cfg["dr_uniform_bounds"], dtype=np.float64)
            source = "cfgs.pkl:dr_uniform_bounds"
        else:
            if "dr_truncnorm_bounds" not in env_cfg:
                raise ValueError(
                    "--test_rand_dynamics with truncnorm requires either --bounds_path or "
                    "'dr_truncnorm_bounds' saved in cfgs.pkl."
                )
            bounds = np.asarray(env_cfg["dr_truncnorm_bounds"], dtype=np.float64)
            source = "cfgs.pkl:dr_truncnorm_bounds"

    if bounds.shape != (4,):
        raise ValueError(f"Expected DR bounds shape (4,), got {bounds.shape}.")
    if dr_type == "uniform":
        if not (bounds[0] < bounds[1] and bounds[2] < bounds[3]):
            raise ValueError(
                "Invalid uniform bounds order. Expected [E_min, E_max, nu_min, nu_max] "
                f"with min<max for each parameter, got {bounds.tolist()}."
            )
    elif dr_type == "truncnorm":
        if not (bounds[1] > 0.0 and bounds[3] > 0.0):
            raise ValueError(
                "Invalid truncnorm bounds order. Expected [E_mean, E_std, nu_mean, nu_std] "
                f"with std>0, got {bounds.tolist()}."
            )
    else:
        raise RuntimeError(f"Unhandled distribution type '{dr_type}'.")
    return dr_type, bounds, source


def make_random_policy(num_actions, device):
    """Create a naive random policy in pre-tanh action space."""
    if num_actions <= 0:
        raise ValueError(f"num_actions must be positive, got {num_actions}")

    def _random_policy(obs):
        if not torch.is_tensor(obs):
            raise TypeError(f"Expected tensor obs, got {type(obs)}")
        batch_size = obs.shape[0]
        return torch.empty(
            (batch_size, num_actions),
            device=device,
            dtype=obs.dtype,
        ).uniform_(-1.0, 1.0)

    return _random_policy


# Preset sweep: (label, E as a fraction of the run's nominal material_E, nu).
DEFAULT_MATERIAL_TARGETS = [
    ("source", 1, 0.45),
    ("target1", 1, 0.49),
    ("target2", 1, 0.41),
    ("target3", 0.4, 0.45),
    ("target4", 0.6, 0.45),
    ("target5", 0.8, 0.45),
    ("target6", 0.9, 0.45),
    ("target7", 1.1, 0.45),
    ("target8", 1.2, 0.45),
    ("target9", 1.4, 0.45),
    ("target10", 1, 0.43),
    ("target11", 1, 0.47),
    ("target12a", 1, 0.48),
    ("target12b", 1, 0.485),
    ("target13", 1, 0.42),
    ("target14", 1, 0.40),
    ("target15a", 1, 0.4999),
    ("target15b", 0.9, 0.42),
]


def _parse_material_target_spec(spec):
    if ":" not in spec:
        raise ValueError(
            f"Invalid --task '{spec}'. Expected format 'label:E,nu', e.g. source:5000,0.45"
        )
    label, values = spec.split(":", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Invalid --task '{spec}': label cannot be empty.")

    parts = [x.strip() for x in values.split(",")]
    if len(parts) != 2:
        raise ValueError(
            f"Invalid --task '{spec}'. Expected exactly two numeric values: E,nu."
        )

    E = float(parts[0])
    nu = float(parts[1])
    if E <= 0:
        raise ValueError(f"Invalid Young modulus in --task '{spec}': E must be > 0.")
    if not (0.0 < nu < 0.5):
        raise ValueError(
            f"Invalid Poisson ratio in --task '{spec}': expected 0 < nu < 0.5."
        )
    return label, E, nu


def _collect_material_targets(args, nominal_E):
    targets = []
    if args.use_default_material_targets:
        targets.extend(
            (label, frac * nominal_E, nu) for label, frac, nu in DEFAULT_MATERIAL_TARGETS
        )
    if args.task:
        targets.extend(_parse_material_target_spec(s) for s in args.task)

    labels = [t[0] for t in targets]
    if len(labels) != len(set(labels)):
        raise ValueError(
            f"Duplicate material target labels are not allowed. Got labels: {labels}"
        )
    return targets


def _parse_batch_yaml(path: str) -> Tuple[List[Tuple[str, str]], str]:
    """Returns list of (exp_dir, checkpoint) and the path to the yaml file (for messages)."""
    abs_yaml = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(abs_yaml):
        raise FileNotFoundError(f"Batch config YAML not found: {abs_yaml}")
    with open(abs_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(
            f"Batch config must be a YAML mapping at top level, got {type(data).__name__}: {abs_yaml}"
        )
    runs = data.get("runs")
    if not runs or not isinstance(runs, list):
        raise ValueError(
            f"Batch config must contain a non-empty 'runs' list: {abs_yaml}"
        )
    default_ckpt = data.get("checkpoint", "model_best.pt")
    if not isinstance(default_ckpt, str) or not default_ckpt.strip():
        raise ValueError(
            f"'checkpoint' in batch config must be a non-empty string if set: {abs_yaml}"
        )
    default_ckpt = default_ckpt.strip()
    out: List[Tuple[str, str]] = []
    for i, item in enumerate(runs):
        if isinstance(item, str):
            exp_dir = os.path.abspath(os.path.expanduser(item.strip()))
            out.append((exp_dir, default_ckpt))
        elif isinstance(item, dict):
            ed = item.get("exp_dir")
            if ed is None or not str(ed).strip():
                raise ValueError(
                    f"runs[{i}] must be a string or a dict with non-empty 'exp_dir': {abs_yaml}"
                )
            exp_dir = os.path.abspath(os.path.expanduser(str(ed).strip()))
            ck = item.get("checkpoint", default_ckpt)
            if not isinstance(ck, str) or not ck.strip():
                raise ValueError(
                    f"runs[{i}].checkpoint must be a non-empty string if set: {abs_yaml}"
                )
            out.append((exp_dir, ck.strip()))
        else:
            raise ValueError(
                f"runs[{i}] must be a string or a dict, got {type(item).__name__}: {abs_yaml}"
            )
    return out, abs_yaml


BATCH_METRICS_BASENAME = "worm_eval_batch_metrics.json"


def _write_batch_metrics_file(
    path: str, stats: Dict[str, Any], checkpoint: str
) -> None:
    """Write per-run metrics JSON (used by single-run --batch_metrics_out and batch subprocesses)."""
    path = os.path.abspath(os.path.expanduser(path))
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {
        "exp_dir": stats["exp_dir"],
        "checkpoint": checkpoint,
        "com_forward_signed": float(stats["com_forward_signed"]),
        "tip_delta_y_signed": float(stats["tip_delta_y_signed"]),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def _load_batch_metrics_file(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    required = ("com_forward_signed", "tip_delta_y_signed")
    for k in required:
        if k not in data:
            raise ValueError(f"Metrics file {path!r} is missing key {k!r}")
    return data


def _batch_build_subprocess_cmd(
    script_path: str,
    args: argparse.Namespace,
    exp_dir: str,
    checkpoint: str,
    metrics_out: str,
) -> List[str]:
    """Rebuild argv for a fresh Python subprocess (same flags as parent, minus batch driver)."""
    cmd: List[str] = [
        sys.executable,
        script_path,
        exp_dir,
        "--checkpoint",
        checkpoint,
        "--batch_metrics_out",
        metrics_out,
    ]
    if args.num_steps is not None:
        cmd.extend(["--num_steps", str(args.num_steps)])
    if args.seed is not None:
        cmd.extend(["--seed", str(args.seed)])
    if args.no_video:
        cmd.append("--no_video")
    if args.print_actions:
        cmd.append("--print_actions")
    if args.keep_going_after_done:
        cmd.append("--keep_going_after_done")
    if args.gait_actuation_mode is not None:
        cmd.extend(["--gait_actuation_mode", args.gait_actuation_mode])
    if args.test_rand_dynamics:
        cmd.append("--test_rand_dynamics")
    cmd.extend(["--distribution_type", args.distribution_type])
    if args.bounds_path is not None:
        cmd.extend(["--bounds_path", args.bounds_path])
    if args.save_dataset:
        cmd.append("--save_dataset")
    if args.dataset_path is not None:
        cmd.extend(["--dataset_path", args.dataset_path])
    if args.load_dataset_path is not None:
        cmd.extend(["--load_dataset_path", args.load_dataset_path])
    if args.dr_application_mode is not None:
        cmd.extend(["--dr_application_mode", args.dr_application_mode])
    if args.test_random_policy:
        cmd.append("--test_random_policy")
    if args.task:
        for t in args.task:
            cmd.extend(["--task", t])
    if args.use_default_material_targets:
        cmd.append("--use_default_material_targets")
    if args.save_sweep_artifacts:
        cmd.append("--save_sweep_artifacts")
    if args.sweep_results_csv is not None:
        cmd.extend(["--sweep_results_csv", args.sweep_results_csv])
    return cmd


def _run_batch_from_yaml(args: argparse.Namespace) -> None:
    if args.task or args.use_default_material_targets:
        raise ValueError(
            "Batch mode (--batch_config) does not support material sweep "
            "(--task / --use_default_material_targets). Run sweeps per experiment separately."
        )
    run_list, yaml_path = _parse_batch_yaml(args.batch_config)
    com_vals: List[float] = []
    tip_vals: List[float] = []
    script_path = os.path.abspath(__file__)
    print(
        f"\n[Batch eval] {len(run_list)} run(s) from {yaml_path}\n"
        f"Each run uses a new Python subprocess (CUDA memory released between runs).\n"
        f"Per-run metrics JSON: <exp_dir>/eval/{BATCH_METRICS_BASENAME}\n",
        flush=True,
    )
    for idx, (exp_dir, ckpt) in enumerate(run_list):
        metrics_path = os.path.join(exp_dir, "eval", BATCH_METRICS_BASENAME)
        metrics_path = os.path.abspath(os.path.expanduser(metrics_path))
        cmd = _batch_build_subprocess_cmd(
            script_path, args, exp_dir, ckpt, metrics_path
        )
        print(
            f"\n{'=' * 72}\n[Batch {idx + 1}/{len(run_list)}] exp_dir={exp_dir}\n"
            f"checkpoint={ckpt}\nmetrics -> {metrics_path}\n{'=' * 72}\n",
            flush=True,
        )
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Batch eval subprocess failed with exit code {proc.returncode} "
                f"for exp_dir={exp_dir!r}. Command: {' '.join(cmd)}"
            )
        if not os.path.isfile(metrics_path):
            raise FileNotFoundError(
                f"Expected metrics file not written after subprocess: {metrics_path}. "
                "The eval run may have failed before writing metrics."
            )
        data = _load_batch_metrics_file(metrics_path)
        com_vals.append(float(data["com_forward_signed"]))
        tip_vals.append(float(data["tip_delta_y_signed"]))

    com_arr = np.asarray(com_vals, dtype=np.float64)
    tip_arr = np.asarray(tip_vals, dtype=np.float64)
    n = len(com_arr)
    com_mean = float(np.mean(com_arr))
    tip_mean = float(np.mean(tip_arr))
    if n >= 2:
        com_std = float(np.std(com_arr, ddof=1))
        tip_std = float(np.std(tip_arr, ddof=1))
    else:
        com_std = float("nan")
        tip_std = float("nan")

    print("\n" + "=" * 72)
    print(
        f"[Batch summary] {n} run(s) | "
        f"com_forward_signed: mean={com_mean:.12f} std={com_std:.12f} | "
        f"tip_delta_y_signed: mean={tip_mean:.12f} std={tip_std:.12f}"
    )
    print("Per-run values:")
    for i, (exp_dir, _) in enumerate(run_list):
        print(
            f"  [{i + 1}] {exp_dir}\n"
            f"       com_forward_signed={com_vals[i]:.12f}  "
            f"tip_delta_y_signed={tip_vals[i]:.12f}"
        )
    print("=" * 72 + "\n")


def _build_eval_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate trained worm policy: load checkpoint, run rollout, save video and reward plot."
    )
    parser.add_argument(
        "exp_dir",
        nargs="?",
        default=None,
        type=str,
        help="Path to experiment directory (e.g. logs/my_exp_20260307_170839_3f5d). "
             "Omit when using --batch_config.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="model_best.pt",
        help="Checkpoint filename (model_best.pt, model_100.pt, etc.)",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=None,
        help="Number of rollout steps (default: env max_episode_length)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (default: from train config)",
    )
    parser.add_argument(
        "--no_video",
        action="store_true",
        help="Skip video recording",
    )
    parser.add_argument(
        "--print_actions",
        action="store_true",
        help="Print policy actions at each step.",
    )
    parser.add_argument(
        "--keep_going_after_done",
        action="store_true",
        help="Do not stop after the first completed episode.",
    )
    parser.add_argument(
        "--gait_actuation_mode",
        type=str,
        choices=["wave4", "single3", "onehot4"],
        default=None,
        help="Override gait actuation mode for checkpoint eval (wave4, single3, or onehot4). Required for old gait checkpoints that lack this config.",
    )
    parser.add_argument(
        "--test_rand_dynamics",
        action="store_true",
        help="Evaluate on randomized dynamics by sampling E/nu at each reset.",
    )
    parser.add_argument(
        "--distribution_type",
        type=str,
        default="uniform",
        help="Type of DR distribution to use in eval: uniform or truncnorm.",
    )
    parser.add_argument(
        "--bounds_path",
        type=str,
        default=None,
        help="Optional path to DR bounds file (.npy or udr.bounds text). "
             "If not provided, bounds are read from cfgs.pkl.",
    )
    parser.add_argument(
        "--save_dataset",
        action="store_true",
        help="Save DROPO-compatible transition dataset from this rollout.",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="Output path for saved transition dataset (.npy). "
             "Default: <exp_dir>/eval/dropo_dataset_<checkpoint>.npy",
    )
    parser.add_argument(
        "--load_dataset_path",
        type=str,
        default=None,
        help="Validate and report an external DROPO dataset file before evaluation.",
    )
    parser.add_argument(
        "--dr_application_mode",
        type=str,
        choices=["strict_per_env", "global_per_reset"],
        default=None,
        help="Override DR application mode for eval. If omitted, uses saved env_cfg.",
    )
    parser.add_argument(
        "--test_random_policy",
        action="store_true",
        help="Also run a naive random-action baseline and compare against the checkpoint policy.",
    )
    parser.add_argument(
        "--task",
        action="append",
        default=None,
        help="Material target to evaluate. Repeat this flag. Format: label:E,nu "
             "(example: source:5000,0.45).",
    )
    parser.add_argument(
        "--use_default_material_targets",
        action="store_true",
        help="Run a preset sweep of source/target material pairs defined in this file "
             "(E relative to the run's nominal material_E).",
    )
    parser.add_argument(
        "--save_sweep_artifacts",
        action="store_true",
        help="In material sweep mode, also save per-target videos and reward plots. "
             "By default sweep mode skips these artifacts for speed.",
    )
    parser.add_argument(
        "--sweep_results_csv",
        type=str,
        default=None,
        help="Optional output CSV path for material sweep metrics. "
             "Default: <exp_dir>/eval/material_sweep_results_<checkpoint>.csv",
    )
    parser.add_argument(
        "--batch_config",
        type=str,
        default=None,
        help="YAML file listing multiple experiment dirs to evaluate sequentially; "
             "each run is a new subprocess (releases CUDA memory). Writes per-run "
             f"JSON under <exp_dir>/eval/{BATCH_METRICS_BASENAME}, then prints mean "
             "and sample std (ddof=1) for com_forward_signed and tip_delta_y_signed.",
    )
    parser.add_argument(
        "--batch_metrics_out",
        type=str,
        default=None,
        help="After a single-run eval, write com_forward_signed and tip_delta_y_signed "
             "(and paths) to this JSON file.",
    )
    return parser


def _run_eval_from_args(
    args: argparse.Namespace, _gs_init: bool = True
) -> Optional[Dict[str, Any]]:

    exp_dir = os.path.abspath(args.exp_dir)
    if not os.path.isdir(exp_dir):
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")

    cfgs_path = os.path.join(exp_dir, "cfgs.pkl")
    if not os.path.exists(cfgs_path):
        raise FileNotFoundError(
            f"Config not found: {cfgs_path}. Run training first."
        )

    checkpoint_path = os.path.join(exp_dir, args.checkpoint)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            f"Available: {[f for f in os.listdir(exp_dir) if f.startswith('model_') and f.endswith('.pt')]}"
        )

    with open(cfgs_path, "rb") as f:
        cfgs = pickle.load(f)

    train_cfg = cfgs["train_cfg"]
    num_envs = cfgs["num_envs"]
    env_cfg = dict(cfgs.get("env_cfg", {}))

    if args.load_dataset_path is not None:
        loaded_dataset, loaded_path = load_dropo_dataset(args.load_dataset_path)
        print(
            f"Validated DROPO dataset: {loaded_path} | "
            f"transitions={loaded_dataset['observations'].shape[0]}, "
            f"obs_dim={loaded_dataset['observations'].shape[1]}, "
            f"act_dim={loaded_dataset['actions'].shape[1]}, "
            f"terminals={int(loaded_dataset['terminals'].sum())}"
        )

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_num_obs = ckpt["model_state_dict"]["actor.0.weight"].shape[1]
    ckpt_num_actions = ckpt["model_state_dict"]["actor.6.weight"].shape[0]
    use_gait_params = ckpt_num_actions == 2

    if env_cfg.get("use_gait_params") is not None and env_cfg["use_gait_params"] != use_gait_params:
        print(
            f"Note: Checkpoint has num_actions={ckpt_num_actions}, using use_gait_params={use_gait_params} "
            f"(env_cfg had {env_cfg['use_gait_params']})"
        )

    env_cfg["use_gait_params"] = use_gait_params
    env_cfg["num_obs_override"] = ckpt_num_obs

    if use_gait_params:
        if args.gait_actuation_mode is not None:
            env_cfg["gait_actuation_mode"] = args.gait_actuation_mode
        elif "gait_actuation_mode" not in env_cfg:
            raise ValueError(
                "Checkpoint uses gait actions (num_actions=2) but 'gait_actuation_mode' is missing in saved env_cfg. "
                "Pass --gait_actuation_mode {wave4,single3,onehot4} explicitly for deterministic evaluation."
            )
    else:
        if args.gait_actuation_mode is not None:
            print("WARNING: --gait_actuation_mode is ignored because checkpoint uses direct 4-action control.")
        env_cfg["gait_actuation_mode"] = "wave4"

    if ckpt_num_obs != 9:
        print(f"Note: Checkpoint has num_obs={ckpt_num_obs}, using num_obs_override for env compatibility")

    eval_dir = os.path.join(exp_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)
    print(f"Eval output: {eval_dir}")
    print(f"Using env module: {_ENV_MODULE_NAME}")

    if _gs_init:
        gs.init(
            backend=gs.cuda,
            precision="32",
            logging_level="warning",
            seed=args.seed if args.seed is not None else train_cfg["seed"],
            performance_mode=True,
        )

    common_env_kwargs = dict(
        mesh_path=env_cfg.get("mesh_path"),
        w_forward=env_cfg.get("w_forward", 10.0),
        w_ctrl=env_cfg.get("w_ctrl", 0.0),
        w_idle=env_cfg.get("w_idle", 0.5),
        reward_mode=env_cfg.get("reward_mode", "mixed"),
        w_forward_vel=env_cfg.get("w_forward_vel", 0.5),
        w_forward_step=env_cfg.get("w_forward_step", 1.0),
        use_gait_params=env_cfg["use_gait_params"],
        gait_actuation_mode=env_cfg["gait_actuation_mode"],
        num_obs_override=env_cfg.get("num_obs_override"),
        material_E=env_cfg.get("material_E", WORM_MATERIAL_PRESETS["default"]["material_E"]),
        material_nu=env_cfg.get("material_nu", 0.45),
        material_rho=env_cfg.get("material_rho", 10000.0),
        dr_E_min_search=env_cfg.get(
            "dr_E_min_search", WORM_MATERIAL_PRESETS["default"]["dr_E_min_search"]
        ),
        dr_E_max_search=env_cfg.get(
            "dr_E_max_search", WORM_MATERIAL_PRESETS["default"]["dr_E_max_search"]
        ),
        dr_nu_min_search=env_cfg.get("dr_nu_min_search", 0.4),
        dr_nu_max_search=env_cfg.get("dr_nu_max_search", 0.4999),
        dr_application_mode=(
            args.dr_application_mode
            if args.dr_application_mode is not None
            else env_cfg.get("dr_application_mode", "strict_per_env")
        ),
        episode_length_steps=env_cfg.get("episode_length_steps"),
        clamp_actuation=env_cfg.get("clamp_actuation", False),
        w_terminal_progress=env_cfg.get("w_terminal_progress", 0.0),
        timeout_terminal_bonus_only=env_cfg.get("timeout_terminal_bonus_only", True),
        w_upward_vel=env_cfg.get("w_upward_vel", 2.0),
        w_air=env_cfg.get("w_air", 6.0),
        gait_omega=env_cfg.get("gait_omega", 0.08),
        single3_offset=env_cfg.get("single3_offset", 0.5),
        single3_amp_min=env_cfg.get("single3_amp_min", 0.6),
        single3_amp_max=env_cfg.get("single3_amp_max", 1.2),
    )
    material_targets = _collect_material_targets(args, common_env_kwargs["material_E"])

    eval_dr_type = None
    eval_dr_bounds = None
    eval_dr_source = None
    if args.test_rand_dynamics:
        if material_targets:
            raise ValueError(
                "Material sweep (--task/--use_default_material_targets) cannot be combined with "
                "--test_rand_dynamics. Use one deterministic task per run in sweep mode."
            )
        eval_dr_type, eval_dr_bounds, eval_dr_source = _resolve_eval_dr_distribution(args, env_cfg)
        print(
            f"Eval randomized dynamics enabled ({eval_dr_type}) with params: "
            f"{eval_dr_bounds.tolist()}"
        )
    if material_targets and args.test_random_policy:
        raise ValueError(
            "Material sweep mode does not support --test_random_policy in this script. "
            "Run random-policy comparison separately per target if needed."
        )

    env_for_runner = WormEnv(
        num_envs=num_envs,
        show_viewer=False,
        **common_env_kwargs,
    )
    if eval_dr_bounds is not None:
        env_for_runner.set_dr_distribution(dr_type=eval_dr_type, distr=eval_dr_bounds)
        env_for_runner.set_dr_training(True)

    runner = OnPolicyRunner(
        env_for_runner,
        train_cfg,
        log_dir=None,
        device=gs.device,
    )
    runner.load(checkpoint_path, load_optimizer=False)
    policy = runner.get_inference_policy(device=gs.device)

    env_for_runner.reset()
    reference_line_y, _ = _get_live_tip_and_com_y(env_for_runner, env_idx=0)
    print(f"Reference line at y={reference_line_y:.4f} (initial tip position)")

    eval_env = WormEnv(
        num_envs=1,
        show_viewer=False,
        add_camera_for_recording=not args.no_video,
        reference_line_y=reference_line_y,
        **common_env_kwargs,
    )
    if eval_dr_bounds is not None:
        eval_env.set_dr_distribution(dr_type=eval_dr_type, distr=eval_dr_bounds)
        eval_env.set_dr_training(True)

    num_steps = args.num_steps
    if num_steps is None:
        num_steps = eval_env.max_episode_length
    print(f"Rollout steps: {num_steps}")

    if material_targets:
        if not args.save_sweep_artifacts and not args.no_video:
            print(
                "Sweep mode: overriding video output for speed. "
                "Use --save_sweep_artifacts to keep per-target videos/plots."
            )

        sweep_rows = []
        for label, E, nu in material_targets:
            sweep_env_kwargs = dict(common_env_kwargs)
            sweep_env_kwargs["material_E"] = E
            sweep_env_kwargs["material_nu"] = nu
            target_eval_env = WormEnv(
                num_envs=1,
                show_viewer=False,
                add_camera_for_recording=(args.save_sweep_artifacts and not args.no_video),
                reference_line_y=reference_line_y,
                **sweep_env_kwargs,
            )
            target_video_path = None
            if args.save_sweep_artifacts and not args.no_video:
                target_video_path = os.path.join(
                    eval_dir,
                    f"eval_rollout_{args.checkpoint.split('.')[0]}_{label}.mp4",
                )

            rewards, reward_components, eval_stats, _ = run_eval_rollout(
                target_eval_env,
                policy,
                num_steps,
                video_path=target_video_path,
                print_actions=args.print_actions,
                stop_on_first_done=(not args.keep_going_after_done),
                collect_dataset=False,
            )
            del target_eval_env
            total_reward = sum(rewards)
            mean_reward = total_reward / len(rewards) if rewards else 0.0
            rew_total = eval_stats["terminal_rew_total_mean"]
            if rew_total is None:
                raise RuntimeError(
                    f"rew_total is unavailable for target '{label}' because no episode completed. "
                    "Increase --num_steps (or keep --keep_going_after_done disabled) so at least one "
                    "terminal episode metric is produced."
                )
            sweep_rows.append(
                {
                    "label": label,
                    "material_E": E,
                    "material_nu": nu,
                    "com_forward_displacement": eval_stats["com_forward_signed"],
                    "rew_total": rew_total,
                    "mean_reward_per_step": mean_reward,
                    "completed_episode": eval_stats["completed_episode"],
                    "done_step": eval_stats["done_step"],
                }
            )
            print(
                f"[Sweep:{label}] E={E:.6g}, nu={nu:.6g} | "
                f"COM_fwd={eval_stats['com_forward_signed']:.6f} | rew_total={rew_total:.6f}"
            )

            if args.save_sweep_artifacts:
                plot_path = os.path.join(
                    eval_dir,
                    f"episode_reward_{args.checkpoint.split('.')[0]}_{label}.png",
                )
                plot_episode_reward(rewards, plot_path, reward_components=reward_components)

        csv_path = args.sweep_results_csv
        if csv_path is None:
            csv_path = os.path.join(
                eval_dir,
                f"material_sweep_results_{args.checkpoint.split('.')[0]}.csv",
            )
        else:
            csv_path = os.path.abspath(csv_path)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "label",
                    "material_E",
                    "material_nu",
                    "com_forward_displacement",
                    "rew_total",
                    "mean_reward_per_step",
                    "completed_episode",
                    "done_step",
                ],
            )
            writer.writeheader()
            writer.writerows(sweep_rows)
        print(f"Sweep CSV saved to {csv_path}")
        return None

    video_path = None if args.no_video else os.path.join(eval_dir, f"eval_rollout_{args.checkpoint.split('.')[0]}.mp4")
    rewards, reward_components, eval_stats, transition_dataset = run_eval_rollout(
        eval_env,
        policy,
        num_steps,
        video_path=video_path,
        print_actions=args.print_actions,
        stop_on_first_done=(not args.keep_going_after_done),
        collect_dataset=args.save_dataset,
    )

    total_reward = sum(rewards)
    mean_reward = total_reward / len(rewards) if rewards else 0.0
    print(f"Total reward: {total_reward:.2f} | Mean reward/step: {mean_reward:.4f}")

    plot_path = os.path.join(eval_dir, f"episode_reward_{args.checkpoint.split('.')[0]}.png")
    plot_episode_reward(rewards, plot_path, reward_components=reward_components)
    print(f"Reward plot saved to {plot_path}")

    saved_dataset_path = None
    if args.save_dataset:
        if transition_dataset is None:
            raise RuntimeError(
                "Internal error: transition dataset collection is enabled but data is missing."
            )
        dataset_path = args.dataset_path
        if dataset_path is None:
            dataset_path = os.path.join(
                eval_dir, f"dropo_dataset_{args.checkpoint.split('.')[0]}.npy"
            )
        dataset_metadata = {
            "checkpoint": args.checkpoint,
            "env_module": _ENV_MODULE_NAME,
            "num_steps": num_steps,
            "distribution_type": eval_dr_type,
            "distribution_params": (
                eval_dr_bounds.tolist()
                if (eval_dr_bounds is not None and hasattr(eval_dr_bounds, "tolist"))
                else None
            ),
            "distribution_source": eval_dr_source,
        }
        saved_dataset_path = save_dropo_dataset(
            dataset_path, transition_dataset, metadata=dataset_metadata
        )
        print(f"DROPO dataset saved to {saved_dataset_path}")

    if video_path and os.path.exists(video_path):
        print(f"Video saved to {video_path}")

    random_total_reward = None
    random_mean_reward = None
    random_eval_stats = None
    if args.test_random_policy:
        random_eval_env = WormEnv(
            num_envs=1,
            show_viewer=False,
            add_camera_for_recording=not args.no_video,
            reference_line_y=reference_line_y,
            **common_env_kwargs,
        )
        if eval_dr_bounds is not None:
            random_eval_env.set_dr_distribution(dr_type=eval_dr_type, distr=eval_dr_bounds)
            random_eval_env.set_dr_training(True)

        random_policy = make_random_policy(
            num_actions=random_eval_env.num_actions,
            device=gs.device,
        )
        random_video_path = None if args.no_video else os.path.join(
            eval_dir, f"eval_rollout_random_policy_{args.checkpoint.split('.')[0]}.mp4"
        )
        random_rewards, random_reward_components, random_eval_stats, _ = run_eval_rollout(
            random_eval_env,
            random_policy,
            num_steps,
            video_path=random_video_path,
            print_actions=args.print_actions,
            stop_on_first_done=(not args.keep_going_after_done),
            collect_dataset=False,
        )
        random_total_reward = sum(random_rewards)
        random_mean_reward = random_total_reward / len(random_rewards) if random_rewards else 0.0
        print(
            f"[Random baseline] Total reward: {random_total_reward:.2f} | "
            f"Mean reward/step: {random_mean_reward:.4f}"
        )

        random_plot_path = os.path.join(
            eval_dir, f"episode_reward_random_policy_{args.checkpoint.split('.')[0]}.png"
        )
        plot_episode_reward(
            random_rewards,
            random_plot_path,
            reward_components=random_reward_components,
        )
        print(f"[Random baseline] Reward plot saved to {random_plot_path}")

        if random_video_path and os.path.exists(random_video_path):
            print(f"[Random baseline] Video saved to {random_video_path}")

        print(
            "[Comparison] Mean reward/step difference (policy - random): "
            f"{(mean_reward - random_mean_reward):.4f}"
        )

    with open(os.path.join(eval_dir, "eval_summary.txt"), "w") as f:
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Env module: {_ENV_MODULE_NAME}\n")
        f.write(f"DR application mode: {common_env_kwargs['dr_application_mode']}\n")
        f.write(f"Randomized dynamics eval: {args.test_rand_dynamics}\n")
        if eval_dr_bounds is not None:
            f.write(
                f"DR distribution ({eval_dr_type}) params: {eval_dr_bounds.tolist()}\n"
            )
        f.write(f"Dataset saved: {args.save_dataset}\n")
        if saved_dataset_path is not None:
            f.write(f"Dataset path: {saved_dataset_path}\n")
        f.write(f"Steps requested: {num_steps}\n")
        f.write(f"Total reward: {total_reward:.2f}\n")
        f.write(f"Mean reward/step: {mean_reward:.4f}\n")
        f.write(f"Tip y signed displacement: {eval_stats['tip_delta_y_signed']}\n")
        f.write(f"Tip y absolute displacement: {eval_stats['tip_delta_y_abs']}\n")
        f.write(f"Tip forward displacement: {eval_stats['tip_forward_signed']}\n")
        f.write(f"COM y signed displacement: {eval_stats['com_delta_y_signed']}\n")
        f.write(f"COM forward displacement: {eval_stats['com_forward_signed']}\n")
        f.write(f"Terminal rew_total mean: {eval_stats['terminal_rew_total_mean']}\n")
        f.write(f"Done step: {eval_stats['done_step']}\n")
        f.write(f"Completed episode: {eval_stats['completed_episode']}\n")
        f.write(
            f"Terminal cum_forward mean (training-aligned): {eval_stats['terminal_cum_forward_mean']}\n"
        )
        f.write(
            f"Terminal cum_tip_forward mean: {eval_stats['terminal_cum_tip_forward_mean']}\n"
        )
        f.write(
            f"Num completed episodes in rollout: {eval_stats['num_completed_episodes']}\n"
        )
        f.write(f"Random policy tested: {args.test_random_policy}\n")
        if args.test_random_policy:
            f.write(f"Random total reward: {random_total_reward:.2f}\n")
            f.write(f"Random mean reward/step: {random_mean_reward:.4f}\n")
            f.write(
                "Mean reward/step difference (policy - random): "
                f"{(mean_reward - random_mean_reward):.4f}\n"
            )
            f.write(
                f"Random tip y signed displacement: {random_eval_stats['tip_delta_y_signed']}\n"
            )
            f.write(
                f"Random tip y absolute displacement: {random_eval_stats['tip_delta_y_abs']}\n"
            )
            f.write(
                f"Random tip forward displacement: {random_eval_stats['tip_forward_signed']}\n"
            )
            f.write(
                f"Random COM y signed displacement: {random_eval_stats['com_delta_y_signed']}\n"
            )
            f.write(
                f"Random COM forward displacement: {random_eval_stats['com_forward_signed']}\n"
            )
            f.write(f"Random done step: {random_eval_stats['done_step']}\n")
            f.write(
                f"Random completed episode: {random_eval_stats['completed_episode']}\n"
            )
            f.write(
                "Random terminal cum_forward mean (training-aligned): "
                f"{random_eval_stats['terminal_cum_forward_mean']}\n"
            )
            f.write(
                f"Random terminal cum_tip_forward mean: {random_eval_stats['terminal_cum_tip_forward_mean']}\n"
            )
            f.write(
                "Random num completed episodes in rollout: "
                f"{random_eval_stats['num_completed_episodes']}\n"
            )

    return {
        "exp_dir": exp_dir,
        "com_forward_signed": float(eval_stats["com_forward_signed"]),
        "tip_delta_y_signed": float(eval_stats["tip_delta_y_signed"]),
    }


def main() -> None:
    parser = _build_eval_arg_parser()
    args = parser.parse_args()
    if args.batch_config is not None:
        if args.exp_dir is not None:
            raise ValueError(
                "Do not pass exp_dir when using --batch_config; list runs in the YAML file."
            )
        _run_batch_from_yaml(args)
        return
    if args.exp_dir is None:
        parser.error("exp_dir is required unless --batch_config is set.")
    if args.batch_metrics_out and args.batch_config:
        raise ValueError(
            "Use only one of --batch_config or --batch_metrics_out (batch mode writes "
            f"metrics per run under <exp_dir>/eval/{BATCH_METRICS_BASENAME})."
        )
    stats = _run_eval_from_args(args)
    if args.batch_metrics_out:
        if stats is None:
            raise ValueError(
                "--batch_metrics_out is only supported for single-run evaluation "
                "(not material sweep)."
            )
        _write_batch_metrics_file(args.batch_metrics_out, stats, args.checkpoint)


if __name__ == "__main__":
    main()
