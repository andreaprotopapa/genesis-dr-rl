"""Regression test: DR on E/nu must change the simulated physics, per env.

On stock Genesis 0.4.1, assigning E/nu on a built material has no effect on the
solver, so DR used to run without randomizing anything. Every env is compared with
an unmodified Genesis worm that was built with the same E/nu.

Needs a CUDA GPU. Run from the repository root:
    python -m pytest tests
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Optional: a Genesis source checkout to import instead of the installed package.
GENESIS_ROOT = os.environ.get("GENESIS_ROOT")

NOMINAL = (5e5, 0.45)
SOFT = (2e5, 0.4)
STEPS = 150
SAME_MM = 0.1
DIFFERENT_MM = 10.0

MIXED = [NOMINAL, SOFT, (SOFT[0], NOMINAL[1]), (NOMINAL[0], SOFT[1])]
N = len(MIXED)

# Each case is one process (Genesis is initialised once per process):
# (DR mode, or "stock" for the unmodified Genesis muscle; E/nu the worm is built with;
#  tasks rolled out in turn within the same built scene).
CASES = {f"stock_{i}": ("stock", params, [None]) for i, params in enumerate(MIXED)}
CASES["per_env"] = ("strict_per_env", NOMINAL, [MIXED, MIXED[::-1]])
CASES["shared"] = ("global_per_reset", NOMINAL, [None, SOFT, NOMINAL])


def worker(case, out):
    sys.path[:0] = ([GENESIS_ROOT] if GENESIS_ROOT else []) + [str(PROJECT_ROOT)]
    import torch
    import genesis as gs

    gs.init(
        backend=gs.cuda, precision="32", logging_level="warning", seed=0, performance_mode=True
    )
    import worm_env as wep

    mode, (E, nu), tasks = CASES[case]
    if mode == "stock":

        def stock_muscle(n_envs, **kw):
            mat = gs.materials.MPM.Muscle(model="neohooken", **kw)
            mat.bind_env_index = lambda scene: None
            return mat

        wep.PerEnvMuscle = stock_muscle
        mode = "strict_per_env"
    env = wep.WormEnv(
        num_envs=N,
        use_gait_params=True,
        gait_actuation_mode="single3",
        dr_application_mode=mode,
        episode_length_steps=10 * STEPS,
        material_E=E,
        material_nu=nu,
    )
    results = []
    for task in tasks:
        if task is not None:
            env.set_task(np.array(task))
        env.reset()
        for _ in range(STEPS):
            env.step(torch.zeros((env.num_envs, env.num_actions), device=env.device))
        pos, _ = env._get_worm_state()
        results.append(pos.tolist())
    np.save(out, np.array(results))


@pytest.fixture(scope="module")
def rollouts(tmp_path_factory):
    out = tmp_path_factory.mktemp("rollouts")
    procs = {}
    for case in CASES:
        with open(out / f"{case}.log", "w") as log:
            procs[case] = subprocess.Popen(
                [sys.executable, __file__, case, str(out / f"{case}.npy")],
                cwd=GENESIS_ROOT or PROJECT_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    try:
        for case, proc in procs.items():
            code = proc.wait(timeout=300)
            assert code == 0, f"{case} failed:\n{(out / f'{case}.log').read_text()[-3000:]}"
    finally:
        for proc in procs.values():
            if proc.poll() is None:
                proc.kill()
    return {case: np.load(out / f"{case}.npy") for case in CASES}


def max_diff_mm(a, b):
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return np.abs(a - b).max() * 1000.0


def stock(rollouts, i):
    return rollouts[f"stock_{i}"][0][0]


@pytest.mark.parametrize("i", range(N))
def test_each_env_matches_stock_worm_with_its_params(rollouts, i):
    first, reversed_order = rollouts["per_env"]
    assert max_diff_mm(first[i], stock(rollouts, i)) < SAME_MM
    assert max_diff_mm(reversed_order[N - 1 - i], stock(rollouts, i)) < SAME_MM


def test_params_make_a_difference(rollouts):
    assert max_diff_mm(stock(rollouts, 1), stock(rollouts, 0)) > DIFFERENT_MM
    for i in (2, 3):  # Only E, only nu.
        assert max_diff_mm(stock(rollouts, i), stock(rollouts, 0)) > 10 * SAME_MM


def test_shared_mode_applies_to_all_envs(rollouts):
    for rollout, i in zip(rollouts["shared"], (0, 1, 0)):
        for env in rollout:
            assert max_diff_mm(env, stock(rollouts, i)) < SAME_MM


if __name__ == "__main__":
    worker(sys.argv[1], sys.argv[2])
