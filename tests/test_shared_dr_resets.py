"""Shared-material DR must keep one material per episode, for all envs.

Needs a CUDA GPU. Run from the repository root:
    python -m pytest tests
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Optional: a Genesis source checkout to import instead of the installed package.
GENESIS_ROOT = os.environ.get("GENESIS_ROOT")
EPISODE = 6
EARLY_STEP = 3  # Env 0 terminates early at this step of the first episode.


def worker(out):
    sys.path[:0] = ([GENESIS_ROOT] if GENESIS_ROOT else []) + [str(PROJECT_ROOT)]
    import torch
    import genesis as gs

    gs.init(
        backend=gs.cuda, precision="32", logging_level="warning", seed=0, performance_mode=True
    )
    from worm_env import WormEnv

    env = WormEnv(
        num_envs=3,
        use_gait_params=True,
        gait_actuation_mode="single3",
        dr_application_mode="global_per_reset",
        episode_length_steps=EPISODE,
    )
    env.set_dr_distribution("uniform", [2e5, 7e5, 0.4, 0.49])
    env.set_dr_training(True)
    env.reset()
    # rsl_rl does this with init_at_random_ep_len=True; it must not desync the envs.
    env.episode_length_buf = torch.tensor([0, 2, 4], device=env.device).to(
        env.episode_length_buf.dtype
    )

    compute_obs = env._compute_obs
    push_out = [False]

    def compute_obs_with_exit(*args, **kwargs):
        obs, com_pos, com_vel, height = compute_obs(*args, **kwargs)
        if push_out[0]:  # Report env 0 as out of the arena, once.
            push_out[0] = False
            com_pos = com_pos.clone()
            com_pos[0, 0] += 1.0
        return obs, com_pos, com_vel, height

    env._compute_obs = compute_obs_with_exit

    mat = env.worm.material
    trace = []
    for step in range(1, 2 * EPISODE + 1):
        before = [f[0] for f in (mat._mu_field, mat._lam_field, mat._stiffness_field)]
        push_out[0] = step == EARLY_STEP
        _, _, done, extras = env.step(torch.zeros((3, env.num_actions), device=env.device))
        trace.append(
            {
                "material": before,
                "done": done.tolist(),
                "timeout": extras["time_outs"].bool().tolist(),  # What PPO uses.
            }
        )
    Path(out).write_text(json.dumps(trace))


@pytest.fixture(scope="module")
def trace(tmp_path_factory):
    out = tmp_path_factory.mktemp("resets") / "trace.json"
    proc = subprocess.run(
        [sys.executable, __file__, str(out)],
        cwd=GENESIS_ROOT or PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-3000:]
    return json.loads(out.read_text())


def test_early_termination_resets_only_that_env(trace):
    step = trace[EARLY_STEP - 1]
    assert step["done"] == [True, False, False]
    assert step["timeout"] == [False, False, False]


def test_all_envs_time_out_together(trace):
    for i, step in enumerate(trace, start=1):
        assert step["timeout"] == [i % EPISODE == 0] * 3
        if i != EARLY_STEP:
            assert step["done"] == step["timeout"]


def test_material_changes_only_between_episodes(trace):
    first, second = trace[:EPISODE], trace[EPISODE:]
    assert all(s["material"] == first[0]["material"] for s in first)
    assert all(s["material"] == second[0]["material"] for s in second)
    assert all(a != b for a, b in zip(first[0]["material"], second[0]["material"]))


if __name__ == "__main__":
    worker(sys.argv[1])
