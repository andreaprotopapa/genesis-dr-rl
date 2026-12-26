# Worm: soft-body locomotion in Genesis for RF-DROPO

This repository contains the *Worm* task of the paper

> **RF-DROPO: Data-Efficient Adaptive Domain Randomization for Zero-Shot Sim-to-Real Transfer of Soft Robot Control Policies**
> Andrea Protopapa, Gabriele Tiboni, Julien Vandaele, Tatiana Tommasi, Raffaello Camoriano, Christian Duriez, Giuseppe Averta
> *The International Journal of Robotics Research (IJRR)*, 2026 · [Project page](https://andreaprotopapa.github.io/rfdropo/) · [arXiv](https://arxiv.org/abs/2612.34831)

The Worm is a soft body with four muscle groups simulated with the Material Point Method (MPM) of [Genesis](https://github.com/Genesis-Embodied-AI/Genesis). The paper uses it as a Sim2Sim benchmark on a second simulator (Sec. 5.3.7): RF-DROPO infers the Young's modulus and Poisson's ratio of the worm from a single trajectory, and a PPO policy is then trained with the inferred Domain Randomization distribution.

Related repositories:
- [rf-dropo](https://github.com/andreaprotopapa/rf-dropo): the RF-DROPO algorithm (installed as a package).
- [sofa-dr-rl](https://github.com/andreaprotopapa/sofa-dr-rl): the SOFA soft-robot tasks and the real-robot experiments of the paper.

## Installation

```bash
conda create -n genesis-dr-rl python=3.11 && conda activate genesis-dr-rl
pip install torch                                  # with CUDA, see pytorch.org
pip install "genesis-world==0.4.1"                 # version used for the paper
pip install "rsl-rl-lib==2.2.4" wandb tensorboard matplotlib
pip install git+https://github.com/andreaprotopapa/rf-dropo.git
```

## Files

| File | Content |
|---|---|
| `worm_env.py` | `WormEnv`: vectorized Genesis MPM environment with Domain Randomization of the Young's modulus `E` and Poisson's ratio `nu`. |
| `worm_train.py` | PPO training (rsl-rl), with Uniform DR (`--train_udr`) or RF-DROPO (`--train_dropo`). |
| `worm_eval.py` | Evaluation of a trained policy (rollout video, reward plot, forward distance). |
| `bench_worm_compute.py`, `bench_rsl_on_policy_learn.py` | Compute breakdown of simulation, RF-DROPO and PPO (Appendix I). |
| `worm_reproduce_reference.py`, `worm.py` | Open-loop reference actuation of the original Genesis worm example. |
| `rfdropo_dataset_20260317_084535.npy` | Target trajectory for RF-DROPO inference (`observations`, `actions`, `next_observations`, `terminals`). |
| `meshes/worm/` | Worm mesh, from the Genesis assets. |
| `tests/` | Checks of the per-environment Domain Randomization and of partial resets (CUDA GPU). |
| `DOCUMENTATION.md`, `DOCUMENTATION_ENV_CONFIG.md` | Environment, actions, observations and rewards in detail. |

## Reproducing the paper

The environment and reward configuration of the paper (`single3` gait actions, `tip_signed` reward) is described in [DOCUMENTATION_ENV_CONFIG.md](DOCUMENTATION_ENV_CONFIG.md). Below, `$CFG` stands for those flags:

```bash
CFG="--use_gait_params --gait_actuation_mode single3 --reward_mode tip_signed --episode_length_steps 1000 \
     --material_rho 10000 --gait_omega 0.08 --single3_offset 0.5 --single3_amp_min 0.9 --single3_amp_max 1.1 \
     --w_forward 1 --w_terminal_progress 0 --w_upward_vel 2 --w_air 6 --w_ctrl 0.0002 --w_smooth 0.1 --w_idle 0 \
     --learning_rate 3e-4 --entropy_coef 3e-4 --init_noise_std 0.5"
```

**RF-DROPO inference.** The defaults are the paper's settings: CMA-ES budget 5000, K = 100 Monte Carlo samples, ϵ = 1e-4, horizon scheduling with α = 1. The run folder under `logs/` receives `best_phi.npy` = [mean_E, std_E, mean_nu, std_nu]:

```bash
python worm_train.py $CFG -e worm_rfdropo_infer --seed 0 --train_dropo --dropo_inference_only \
    --dropo_dataset_path rfdropo_dataset_20260317_084535.npy
```

`--dropo_alpha` sets the horizon growth rate α; `--dropo_no_horizon_schedule` uses the whole trajectory from the first iteration ("No scheduling" in the paper).

**Policy training with the inferred distribution:**

```bash
python worm_train.py $CFG -e worm_rfdropo_train --seed 0 --train_dropo --dropo_training_only \
    --dropo_bounds_path logs/<inference_run>/best_phi.npy
```

Without a DR flag, `worm_train.py` trains on the nominal parameters (the *Target* policy); `--train_udr` trains with Uniform DR. The BayesSim and NPDR baselines of the paper are not part of this repository.

**Evaluation** of a trained policy in the nominal target domain:

```bash
python worm_eval.py logs/<run> --checkpoint model_best.pt
```

**Material parameters.** By default (`--material_preset default`, the setting of the paper and of the included target trajectory) the worm has Young's modulus `E = 5e5` with search/DR bounds `[2e5, 7e5]`, and Poisson's ratio `nu = 0.45` with bounds `[0.4, 0.4999]`. `--material_preset soft` uses a softer material (`E = 5000`, bounds `[2000, 7000]`); with it the worm moves much less and needs its own target trajectory. `--material_E`, `--dr_E_min` and `--dr_E_max` override either preset.

**Domain Randomization modes.** With `--dr_application_mode strict_per_env` (default) every parallel environment has its own `E` and `nu`, resampled at its own reset, and RF-DROPO can run on several environments at once (`--dropo_now`). Genesis 0.4.1 compiles the material constants into the MPM solver, so `worm_env.py` defines its own muscle material (`PerEnvMuscle`) that reads them per environment; Genesis itself is not modified. `global_per_reset` shares one sample across all environments.

Use `-B/--num_envs` for the number of parallel environments (a worm has about 3.7k MPM particles; 64 to 128 environments fit on most GPUs) and `--logger tensorboard` to log to TensorBoard instead of Weights & Biases (the default).

## Tests

```bash
pip install pytest
python -m pytest tests    # needs a CUDA GPU
```

## Citation

```bibtex
@article{protopapa2026rfdropo,
  title         = {RF-DROPO: Data-Efficient Adaptive Domain Randomization for Zero-Shot Sim-to-Real Transfer of Soft Robot Control Policies},
  author        = {Protopapa, Andrea and Tiboni, Gabriele and Vandaele, Julien and Tommasi, Tatiana and Camoriano, Raffaello and Duriez, Christian and Averta, Giuseppe},
  journal       = {The International Journal of Robotics Research},
  year          = {2026},
  note          = {To appear},
  eprint        = {2612.34831},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.34831}
}
```

The worm scene and mesh come from [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) (Apache-2.0).
