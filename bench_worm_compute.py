#!/usr/bin/env python3
"""
Micro-benchmarks for WormEnv / RF-DROPO / PPO (one outer iteration).

- Simulation step: one WormEnv.step (full parallel batch).
- RF-DROPO: one call to RFDROPO._L_target_given_phi_resetfree (one CMA-ES objective
  evaluation). Reports sampling (sim loops) vs likelihood (NumPy/SciPy) time,
  plus sec/control step and sec/physics substep.
- Policy training: one OnPolicyRunner.learn(1) iteration. With rsl-rl-lib 2.2.4,
  uses a patched learn() to split rsl_rl "collection" (rollout) vs "learn"
  (compute_returns + PPO update), plus sec per rollout control step.

See printed metrics: rf_median_sampling_fraction, ppo_median_collection_fraction.

Example:
  python bench_worm_compute.py --only sim ppo --num-envs 32
  python bench_worm_compute.py --dropo-dataset /path/to/transitions.pkl \\
      --dropo-now 8 --rf-clip-transitions 64
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time

# Import the Genesis *simulator* before worm_* modules (they also `import genesis`).
# The simulator is the PyPI package genesis-world (not "genesis"). Optionally set GENESIS_ROOT
# to a Genesis source checkout (parent of the `genesis/` package dir) to use it instead.
_genesis_root = os.environ.get("GENESIS_ROOT")
if _genesis_root:
    _root = os.path.abspath(_genesis_root)
    if _root not in sys.path:
        sys.path.insert(0, _root)

import numpy as np
import torch

import genesis as gs

if not hasattr(gs, "init"):
    raise ImportError(
        "Imported module 'genesis' is not the Genesis simulator (missing gs.init). "
        "Install it with: pip install genesis-world==0.4.1 (see README.md), or set "
        "GENESIS_ROOT=/path/to/Genesis to use a source checkout."
    )

import worm_train as wt
from worm_env import WORM_MATERIAL_PRESETS, WormEnv


def _cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _median_ms(samples: list[float]) -> float:
    return statistics.median(samples) * 1000.0


def _mean(xs: list[float]) -> float:
    return statistics.mean(xs) if xs else float("nan")


def _stdev(xs: list[float]) -> float:
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def _bench_sim_step(env: WormEnv, warmup: int, repeats: int) -> dict:
    obs, _ = env.reset()
    obs = obs.to(env.device)
    actions = torch.randn(
        env.num_envs, env.num_actions, device=env.device, dtype=gs.tc_float
    )

    for _ in range(warmup):
        obs, _, _, _ = env.step(actions)
        obs = obs.to(env.device)

    times = []
    for _ in range(repeats):
        _cuda_sync()
        t0 = time.perf_counter()
        obs, _, _, _ = env.step(actions)
        _cuda_sync()
        times.append(time.perf_counter() - t0)
        obs = obs.to(env.device)

    med_s = statistics.median(times)
    return {
        "unit": "one env.step (all parallel envs)",
        "repeats": repeats,
        "median_ms": med_s * 1000.0,
        "mean_ms": statistics.mean(times) * 1000.0,
        "stdev_ms": statistics.stdev(times) * 1000.0 if len(times) > 1 else 0.0,
        "median_sec_per_env_step": med_s / float(env.num_envs),
        "control_steps_per_call": int(env.num_envs),
        "action_repeat": int(env.action_repeat),
    }


def _worm_env_kwargs_for_dropo_dataset(
    dataset: dict,
    base_env_kwargs: dict,
) -> tuple[dict, dict]:
    """Match WormEnv action/obs layout to offline transitions (gait vs direct control)."""
    env_kw = dict(base_env_kwargs)
    act = np.asarray(dataset["actions"])
    obs = np.asarray(dataset["observations"])
    if act.ndim != 2:
        raise ValueError(f"Expected 2D actions in dataset, got shape {act.shape}.")
    if obs.ndim != 2:
        raise ValueError(f"Expected 2D observations in dataset, got shape {obs.shape}.")
    adim = int(act.shape[1])
    odim = int(obs.shape[1])
    if adim == 2:
        env_kw["use_gait_params"] = True
    elif adim == 4:
        env_kw["use_gait_params"] = False
    else:
        raise ValueError(
            f"DROPO dataset action dimension is {adim}; expected 2 (gait) or 4 (direct muscle)."
        )
    if odim == 9:
        env_kw.pop("num_obs_override", None)
    elif odim == 11:
        env_kw["num_obs_override"] = 11
    else:
        raise ValueError(
            f"DROPO dataset observation dimension is {odim}; expected 9 or 11 for WormEnv."
        )
    info = {
        "dataset_action_dim": adim,
        "dataset_obs_dim": odim,
        "use_gait_params": env_kw["use_gait_params"],
        "num_obs": odim,
    }
    return env_kw, info


def _apply_rf_clip(dropo, clip: int | None) -> None:
    if clip is None:
        return
    if clip <= 0:
        raise ValueError("--rf-clip-transitions must be > 0 when set.")
    trans = dropo.transitions
    if len(trans) <= clip:
        return
    dropo.transitions = trans[:clip]
    dropo.T["terminals"][dropo.transitions[-1]] = True


def _bench_rf_dropo_objective(
    base_env_kwargs: dict,
    dataset_path: str,
    seed: int,
    dropo_now: int,
    dropo_sample_size: int,
    dropo_epsilon: float,
    dropo_additive_variance: bool,
    rf_clip_transitions: int | None,
    warmup: int,
    repeats: int,
) -> dict:
    dataset, resolved_path = wt.load_dropo_dataset(dataset_path)
    worm_kw, align_info = _worm_env_kwargs_for_dropo_dataset(dataset, base_env_kwargs)
    print(
        "[bench] RF-DROPO WormEnv aligned to dataset: "
        f"use_gait_params={align_info['use_gait_params']}, "
        f"num_obs={align_info['num_obs']}, action_dim={align_info['dataset_action_dim']}"
    )
    dropo_env = WormEnv(num_envs=dropo_now, show_viewer=False, **worm_kw)
    adapter = wt.WormDropoAdapter(dropo_env)

    dropo = wt.RFDROPO(
        sim_env=adapter,
        t_length=None,
        seed=seed,
        scaling=False,
        clip_state=None,
        alpha=1.0,
    )
    dropo.set_offline_dataset(dataset, n=1)
    _apply_rf_clip(dropo, rf_clip_transitions)

    min_task, max_task = dropo_env.get_task_search_bounds()
    dim_task = len(min_task)
    phi: list[float] = []
    for i in range(dim_task):
        width = float(max_task[i] - min_task[i])
        mean = float(min_task[i] + width / 2.0)
        std = max(float(width / 8.0), 1e-5)
        phi.extend([mean, std])

    kwargs = dict(
        phi=phi,
        sample_size=dropo_sample_size,
        epsilon=dropo_epsilon,
        rf_initial_obs_noise=None,
        additive_variance=dropo_additive_variance,
        normalize=False,
        horizon=len(dropo.transitions),
        it=0,
    )

    for _ in range(warmup):
        dropo._L_target_given_phi_resetfree(**kwargs)

    n_cycles = dropo_sample_size // dropo_now
    T = len(dropo.transitions)
    control_steps = n_cycles * T
    action_repeat = int(dropo_env.action_repeat)

    times = []
    sampling_s: list[float] = []
    rollout_s: list[float] = []
    likelihood_s: list[float] = []
    other_s: list[float] = []
    sampling_frac_pct: list[float] = []
    rollout_frac_pct: list[float] = []
    likelihood_frac_pct: list[float] = []
    other_frac_pct: list[float] = []
    for _ in range(repeats):
        _cuda_sync()
        t0 = time.perf_counter()
        dropo._L_target_given_phi_resetfree(**kwargs)
        _cuda_sync()
        times.append(time.perf_counter() - t0)
        ph = getattr(dropo, "_last_phase_seconds", None)
        if ph is None or ph.get("likelihood") is None or ph.get("rollout") is None:
            raise RuntimeError(
                "RFDROPO did not set _last_phase_seconds after the objective evaluation."
            )
        s_s = float(ph["sampling"])
        r_s = float(ph["rollout"])
        l_s = float(ph["likelihood"])
        wall_s = times[-1]
        if wall_s <= 0.0:
            raise RuntimeError(f"Invalid non-positive wall time measured: {wall_s}.")
        # Nested timers within the same call: residual covers task sampling,
        # env reset/set_task, buffer allocation, logging and control flow.
        o_s = wall_s - r_s - l_s
        sampling_s.append(s_s)
        rollout_s.append(r_s)
        likelihood_s.append(l_s)
        other_s.append(o_s)
        sampling_frac_pct.append(100.0 * s_s / wall_s)
        rollout_frac_pct.append(100.0 * r_s / wall_s)
        likelihood_frac_pct.append(100.0 * l_s / wall_s)
        other_frac_pct.append(100.0 * o_s / wall_s)
        print(
            f"[bench] RF-DROPO repeat {len(times)}/{repeats}: total={wall_s:.4f}s "
            f"rollout={r_s:.4f}s likelihood={l_s:.4f}s other={o_s:.4f}s",
            flush=True,
        )

    med_wall = statistics.median(times)
    med_samp = statistics.median(sampling_s)
    med_like = statistics.median(likelihood_s)
    denom_s = med_samp + med_like
    sampling_frac = (med_samp / denom_s) if denom_s > 0 else float("nan")

    return {
        "unit": "one RF-DROPO objective eval (_L_target_given_phi_resetfree)",
        "dataset": resolved_path,
        **align_info,
        "dropo_now": dropo_now,
        "dropo_sample_size": dropo_sample_size,
        "episode_transitions": T,
        "n_cycles": n_cycles,
        "control_steps_per_objective": control_steps,
        "action_repeat": action_repeat,
        "physics_substeps_per_objective": control_steps * action_repeat,
        "repeats": repeats,
        "rf_per_repeat_s": {
            "total": times,
            "rollout": rollout_s,
            "likelihood": likelihood_s,
            "other": other_s,
            "sampling": sampling_s,
        },
        "median_ms": _median_ms(times),
        "mean_ms": statistics.mean(times) * 1000.0,
        "stdev_ms": statistics.stdev(times) * 1000.0 if len(times) > 1 else 0.0,
        "rf_median_sampling_ms": med_samp * 1000.0,
        "rf_median_likelihood_ms": med_like * 1000.0,
        "rf_mean_sampling_ms": _mean(sampling_s) * 1000.0,
        "rf_mean_likelihood_ms": _mean(likelihood_s) * 1000.0,
        "rf_std_sampling_ms": _stdev(sampling_s) * 1000.0,
        "rf_std_likelihood_ms": _stdev(likelihood_s) * 1000.0,
        "rf_mean_total_obj_eval_ms": _mean(times) * 1000.0,
        "rf_std_total_obj_eval_ms": _stdev(times) * 1000.0,
        "rf_mean_sampling_frac_pct": _mean(sampling_frac_pct),
        "rf_std_sampling_frac_pct": _stdev(sampling_frac_pct),
        "rf_mean_likelihood_frac_pct": _mean(likelihood_frac_pct),
        "rf_std_likelihood_frac_pct": _stdev(likelihood_frac_pct),
        "rf_mean_rollout_s": _mean(rollout_s),
        "rf_std_rollout_s": _stdev(rollout_s),
        "rf_mean_likelihood_s": _mean(likelihood_s),
        "rf_std_likelihood_s": _stdev(likelihood_s),
        "rf_mean_other_s": _mean(other_s),
        "rf_std_other_s": _stdev(other_s),
        "rf_mean_total_s": _mean(times),
        "rf_std_total_s": _stdev(times),
        "rf_mean_rollout_frac_pct": _mean(rollout_frac_pct),
        "rf_std_rollout_frac_pct": _stdev(rollout_frac_pct),
        "rf_mean_other_frac_pct": _mean(other_frac_pct),
        "rf_std_other_frac_pct": _stdev(other_frac_pct),
        "rf_mean_total_obj_eval_frac_pct": 100.0,
        "rf_std_total_obj_eval_frac_pct": 0.0,
        "rf_median_sampling_fraction": sampling_frac,
        "sec_per_control_step_median_wall": med_wall / float(control_steps),
        "sec_per_control_step_median_sampling_only": med_samp / float(control_steps),
        "sec_per_physics_substep_median_sampling_only": med_samp / float(control_steps * action_repeat),
    }


def _bench_ppo_iteration(
    base_env_kwargs: dict,
    num_envs: int,
    seed: int,
    num_steps_per_env: int,
    log_dir: str,
    warmup: int,
    repeats: int,
) -> dict:
    from bench_rsl_on_policy_learn import install_on_policy_learn_timing_patch

    install_on_policy_learn_timing_patch()

    env = WormEnv(num_envs=num_envs, show_viewer=False, **base_env_kwargs)
    train_cfg = wt.get_train_cfg(
        exp_name="bench-worm-compute",
        max_iterations=max(warmup + repeats + 5, 50),
        logger="tensorboard",
        wandb_project=None,
        wandb_group=None,
        learning_rate=1e-4,
        entropy_coef=5e-5,
        init_noise_std=0.2,
    )
    train_cfg["seed"] = seed
    train_cfg["num_steps_per_env"] = num_steps_per_env

    runner = wt.WormOnPolicyRunner(env, train_cfg, log_dir, device=gs.device)

    for _ in range(warmup):
        runner.learn(num_learning_iterations=1, init_at_random_ep_len=True)

    times = []
    coll_s: list[float] = []
    learn_s: list[float] = []
    for _ in range(repeats):
        _cuda_sync()
        t0 = time.perf_counter()
        runner.learn(num_learning_iterations=1, init_at_random_ep_len=True)
        _cuda_sync()
        times.append(time.perf_counter() - t0)
        if not hasattr(runner, "_last_collection_time") or not hasattr(runner, "_last_learn_time"):
            raise RuntimeError(
                "PPO timing patch did not set _last_collection_time / _last_learn_time; "
                "check bench_rsl_on_policy_learn vs rsl-rl-lib version."
            )
        coll_s.append(float(runner._last_collection_time))
        learn_s.append(float(runner._last_learn_time))

    med_wall = statistics.median(times)
    med_c = statistics.median(coll_s)
    med_l = statistics.median(learn_s)
    rollout_steps = num_steps_per_env * num_envs
    ar = int(env.action_repeat)

    return {
        "unit": "one PPO outer iteration (learn(1): rollout + update)",
        "num_envs": num_envs,
        "num_steps_per_env": num_steps_per_env,
        "rollout_control_steps_per_iter": rollout_steps,
        "action_repeat": ar,
        "repeats": repeats,
        "median_ms": _median_ms(times),
        "mean_ms": statistics.mean(times) * 1000.0,
        "stdev_ms": statistics.stdev(times) * 1000.0 if len(times) > 1 else 0.0,
        "ppo_median_collection_sec": med_c,
        "ppo_median_learn_sec": med_l,
        "ppo_mean_collection_sec": _mean(coll_s),
        "ppo_mean_learn_sec": _mean(learn_s),
        "ppo_median_collection_fraction": (med_c / (med_c + med_l)) if (med_c + med_l) > 0 else float("nan"),
        "sec_per_rollout_control_step_median_collection": med_c / float(rollout_steps),
        "sec_per_physics_substep_median_collection": med_c / float(rollout_steps * ar),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--only",
        nargs="+",
        choices=["sim", "rf_dropo", "ppo"],
        default=["sim", "rf_dropo", "ppo"],
        help="Which benchmarks to run (default: all).",
    )
    p.add_argument("--num-envs", type=int, default=32, help="Parallel envs for sim + PPO.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument(
        "--num-steps-per-env",
        type=int,
        default=128,
        help="Rollout horizon per env per PPO iteration (train cfg).",
    )
    p.add_argument(
        "--dropo-dataset",
        type=str,
        default=None,
        help="Transition dataset for RF-DROPO benchmark (required if rf_dropo is selected).",
    )
    p.add_argument("--dropo-now", type=int, default=32, help="Parallel envs for RF-DROPO (must divide sample_size).")
    p.add_argument("--dropo-sample-size", type=int, default=100)
    p.add_argument(
        "--material-preset",
        type=str,
        choices=sorted(WORM_MATERIAL_PRESETS),
        default="default",
        help="Young's modulus and its search bounds (see worm_env.WORM_MATERIAL_PRESETS).",
    )
    p.add_argument("--dropo-epsilon", type=float, default=1e-4)
    p.add_argument(
        "--no-dropo-additive-variance",
        action="store_true",
        help="Disable additive_variance in the RF-DROPO objective (default: on).",
    )
    p.add_argument(
        "--rf-clip-transitions",
        type=int,
        default=None,
        help="Truncate offline episode to this many transitions for faster RF objective timing.",
    )
    p.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Write RF-DROPO per-repeat timings and summary stats to this JSON file.",
    )
    p.add_argument(
        "--mesh-path",
        type=str,
        default=None,
        help="Worm mesh path (same as worm_train; auto if unset).",
    )
    p.add_argument(
        "--gait-actuation-mode",
        type=str,
        default="wave4",
        choices=["wave4", "single3", "onehot4"],
        help=(
            "When the dataset has 2D gait actions, this must match how rollouts were produced "
            "(same flag as worm_train --gait_actuation_mode)."
        ),
    )
    p.add_argument(
        "--dr-application-mode",
        type=str,
        default="global_per_reset",
        choices=["strict_per_env", "global_per_reset"],
        help=(
            "strict_per_env needs tensor-backed material E/nu (multi-env RF-DROPO). "
            "global_per_reset matches non-tensor Genesis builds; RF-DROPO then requires "
            "--dropo-now 1 (same as worm_train / run_dropo_inference)."
        ),
    )
    args = p.parse_args()
    only = set(args.only)

    if "rf_dropo" in only:
        if not args.dropo_dataset:
            p.error("--dropo-dataset is required when benchmarking rf_dropo.")
        if args.dropo_sample_size % args.dropo_now != 0:
            p.error(
                f"dropo_sample_size ({args.dropo_sample_size}) must be divisible by "
                f"dropo_now ({args.dropo_now}) for RF-DROPO."
            )
        if args.dr_application_mode == "global_per_reset" and args.dropo_now > 1:
            p.error(
                "RF-DROPO with dr_application_mode=global_per_reset requires --dropo-now 1: "
                "each parallel env would need different truncnorm samples, but global "
                "material updates only allow one (E, nu) at a time. "
                "Use --dropo-now 1 here, or strict_per_env on a Genesis build with "
                "tensor-backed E/nu for multi-env RF-DROPO."
            )

    base_env_kwargs = dict(
        mesh_path=args.mesh_path,
        reward_mode="mixed",
        **WORM_MATERIAL_PRESETS[args.material_preset],
        dr_nu_min_search=0.4,
        dr_nu_max_search=0.4999,
        dr_application_mode=args.dr_application_mode,
        gait_actuation_mode=args.gait_actuation_mode,
    )

    gs.init(
        backend=gs.cuda,
        precision="32",
        logging_level="warning",
        seed=args.seed,
        performance_mode=True,
    )

    rows = []

    if "sim" in only:
        env = WormEnv(num_envs=args.num_envs, show_viewer=False, **base_env_kwargs)
        rows.append(("simulation step", _bench_sim_step(env, args.warmup, args.repeats)))

    if "rf_dropo" in only:
        rows.append(
            (
                "RF-DROPO objective (1 eval)",
                _bench_rf_dropo_objective(
                    base_env_kwargs,
                    args.dropo_dataset,
                    args.seed,
                    args.dropo_now,
                    args.dropo_sample_size,
                    args.dropo_epsilon,
                    dropo_additive_variance=not args.no_dropo_additive_variance,
                    rf_clip_transitions=args.rf_clip_transitions,
                    warmup=args.warmup,
                    repeats=args.repeats,
                ),
            )
        )

    if "ppo" in only:
        td = tempfile.mkdtemp(prefix="bench_worm_ppo_")
        rows.append(
            (
                "PPO iteration learn(1)",
                _bench_ppo_iteration(
                    base_env_kwargs,
                    args.num_envs,
                    args.seed,
                    args.num_steps_per_env,
                    td,
                    args.warmup,
                    args.repeats,
                ),
            )
        )

    print("\n=== Worm compute benchmark ===\n")
    _print_keys = (
        "median_ms",
        "mean_ms",
        "stdev_ms",
        "repeats",
        "num_envs",
        "dropo_now",
        "dropo_sample_size",
        "episode_transitions",
        "n_cycles",
        "control_steps_per_call",
        "control_steps_per_objective",
        "physics_substeps_per_objective",
        "rollout_control_steps_per_iter",
        "action_repeat",
        "median_sec_per_env_step",
        "dataset",
        "num_steps_per_env",
        "rf_median_sampling_ms",
        "rf_median_likelihood_ms",
        "rf_median_sampling_fraction",
        "sec_per_control_step_median_wall",
        "sec_per_control_step_median_sampling_only",
        "sec_per_physics_substep_median_sampling_only",
        "ppo_median_collection_sec",
        "ppo_median_learn_sec",
        "ppo_median_collection_fraction",
        "sec_per_rollout_control_step_median_collection",
        "sec_per_physics_substep_median_collection",
    )
    for name, stats in rows:
        print(f"{name}")
        print(f"  {stats['unit']}")
        for k in _print_keys:
            if k in stats:
                print(f"  {k}: {stats[k]}")
        print()

    rf_stats = next((s for n, s in rows if n == "RF-DROPO objective (1 eval)"), None)
    if rf_stats is not None:
        n = rf_stats["repeats"]
        print(f"RF-DROPO objective timing (mean ± std over {n} repeats; nested timers, same call)")
        print(f"  {'Component':<18}{'Time [s]':>22}{'Frac. [%]':>22}")
        table_rows = [
            ("MC Rollouts", "rollout", "rf_mean_rollout_frac_pct", "rf_std_rollout_frac_pct"),
            ("Likelihood Eval.", "likelihood", "rf_mean_likelihood_frac_pct", "rf_std_likelihood_frac_pct"),
            ("Other overhead", "other", "rf_mean_other_frac_pct", "rf_std_other_frac_pct"),
        ]
        for label, key, fm, fs in table_rows:
            print(
                f"  {label:<18}{rf_stats[f'rf_mean_{key}_s']:>12.4f} ± {rf_stats[f'rf_std_{key}_s']:<7.4f}"
                f"{rf_stats[fm]:>12.4f} ± {rf_stats[fs]:.4f}"
            )
        print(
            f"  {'Total Obj. Eval.':<18}{rf_stats['rf_mean_total_s']:>12.4f} ± {rf_stats['rf_std_total_s']:<7.4f}"
            f"{100.0:>12.4f}"
        )
        print()
        print("% LaTeX rows")
        for label, key, fm, _ in table_rows:
            print(
                f"{label:<16} & ${rf_stats[f'rf_mean_{key}_s']:.2f} \\pm {rf_stats[f'rf_std_{key}_s']:.2f}$"
                f" & ${rf_stats[fm]:.3f}$ \\\\"
            )
        print("\\midrule")
        print(
            f"{'Total Obj. Eval.':<16} & ${rf_stats['rf_mean_total_s']:.2f} \\pm {rf_stats['rf_std_total_s']:.2f}$"
            " & $100$ \\\\"
        )
        print()
        if args.json_out:
            with open(args.json_out, "w") as f:
                json.dump({"args": vars(args), "rf_dropo": rf_stats}, f, indent=2, default=str)
            print(f"Wrote raw per-repeat timings to {args.json_out}")
            print()

    sim_row = next((s for n, s in rows if n == "simulation step"), None)
    med_sim = sim_row["median_ms"] if sim_row is not None else None
    if med_sim is not None and len(rows) > 1:
        print("Ratios vs median simulation step (rough):")
        for name, stats in rows:
            if name == "simulation step":
                continue
            r = stats["median_ms"] / med_sim
            print(f"  {name}: {r:.1f}x")
        print()


if __name__ == "__main__":
    main()
