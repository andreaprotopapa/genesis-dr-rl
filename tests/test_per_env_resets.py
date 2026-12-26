"""Resetting one env must not disturb the others, and must resample only its E/nu.

The MPM solver in Genesis 0.4.1 ignores `envs_idx`: resetting one env used to put
the worms of all envs back at the start.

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
STEPS = 40
SAME_MM = 0.1
MOVED_MM = 10.0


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
        episode_length_steps=1000,
    )
    env.set_dr_distribution("uniform", [2e5, 7e5, 0.4, 0.49])
    env.set_dr_training(True)

    def positions():
        return torch.tensor(env._get_worm_state()[0].tolist())

    def run(steps):
        for _ in range(steps):
            env.step(torch.zeros((3, env.num_actions), device=env.device))
        return positions()

    def diff_mm(a, b):
        return ((a - b).abs().amax(dim=(1, 2)) * 1000).tolist()

    # Reference: no reset in between.
    env.reset()
    start, tasks = positions(), env.get_task()
    middle = run(STEPS)
    end = run(STEPS)

    # Same materials, but env 1 is reset halfway.
    env.set_dr_training(False)
    env.reset()
    env.set_task(tasks)
    run(STEPS)
    env.set_dr_training(True)
    env.reset_idx(torch.tensor([False, True, False], device=env.device))
    after_reset, new_tasks = positions(), env.get_task()
    end_with_reset = run(STEPS)

    result = {
        "tasks": tasks.tolist(),
        "new_tasks": new_tasks.tolist(),
        "material": torch.stack([env.worm.material.E, env.worm.material.nu], dim=1).tolist(),
        "moved": diff_mm(middle, start),
        "reset_vs_start": diff_mm(after_reset, start),
        "reset_vs_middle": diff_mm(after_reset, middle),
        "end_vs_reference": diff_mm(end_with_reset, end),
    }
    Path(out).write_text(json.dumps(result))


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    out = tmp_path_factory.mktemp("per_env") / "result.json"
    proc = subprocess.run(
        [sys.executable, __file__, str(out)],
        cwd=GENESIS_ROOT or PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-3000:]
    return json.loads(out.read_text())


def test_only_the_reset_env_returns_to_start(result):
    assert min(result["moved"]) > MOVED_MM
    assert result["reset_vs_start"][1] < SAME_MM
    for i in (0, 2):
        assert result["reset_vs_middle"][i] < SAME_MM


def test_other_envs_continue_as_if_nothing_happened(result):
    for i in (0, 2):
        assert result["end_vs_reference"][i] < SAME_MM


def test_only_the_reset_env_gets_a_new_material(result):
    old, new = result["tasks"], result["new_tasks"]
    assert len({tuple(t) for t in old}) == 3
    assert new[0] == old[0] and new[2] == old[2]
    assert new[1][0] != old[1][0] and new[1][1] != old[1][1]
    assert result["material"] == new


if __name__ == "__main__":
    worker(sys.argv[1])
