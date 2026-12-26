"""
Patched OnPolicyRunner.learn from rsl-rl-lib 2.2.4 that records per-iteration timings.

Adds on the runner instance after each iteration:
  _last_collection_time  — rollout (policy act + env.step + buffer), seconds
  _last_learn_time       — compute_returns + PPO update, seconds

This file must stay in sync with rsl_rl.runners.on_policy_runner.OnPolicyRunner.learn
for the installed rsl-rl-lib version (bench_worm_compute checks version == 2.2.4).
"""

from __future__ import annotations

import os
import time
from collections import deque

import torch

from rsl_rl.utils import store_code_state


def on_policy_runner_learn_with_timing(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):  # noqa: C901
    if self.log_dir is not None and self.writer is None:
        self.logger_type = self.cfg.get("logger", "tensorboard")
        self.logger_type = self.logger_type.lower()

        if self.logger_type == "neptune":
            from rsl_rl.utils.neptune_utils import NeptuneSummaryWriter

            self.writer = NeptuneSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
            self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
        elif self.logger_type == "wandb":
            from rsl_rl.utils.wandb_utils import WandbSummaryWriter

            self.writer = WandbSummaryWriter(log_dir=self.log_dir, flush_secs=10, cfg=self.cfg)
            self.writer.log_config(self.env.cfg, self.cfg, self.alg_cfg, self.policy_cfg)
        elif self.logger_type == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        else:
            raise ValueError("Logger type not found. Please choose 'neptune', 'wandb' or 'tensorboard'.")

    if init_at_random_ep_len:
        self.env.episode_length_buf = torch.randint_like(
            self.env.episode_length_buf, high=int(self.env.max_episode_length)
        )

    obs, extras = self.env.get_observations()
    critic_obs = extras["observations"].get("critic", obs)
    obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
    self.train_mode()

    ep_infos = []
    rewbuffer = deque(maxlen=100)
    lenbuffer = deque(maxlen=100)
    cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
    cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
    if self.alg.rnd:
        erewbuffer = deque(maxlen=100)
        irewbuffer = deque(maxlen=100)
        cur_ereward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_ireward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

    start_iter = self.current_learning_iteration
    tot_iter = start_iter + num_learning_iterations
    for it in range(start_iter, tot_iter):
        start = time.time()
        with torch.inference_mode():
            for _ in range(self.num_steps_per_env):
                actions = self.alg.act(obs, critic_obs)
                obs, rewards, dones, infos = self.env.step(actions.to(self.env.device))

                obs, rewards, dones = obs.to(self.device), rewards.to(self.device), dones.to(self.device)

                obs = self.obs_normalizer(obs)
                if "critic" in infos["observations"]:
                    critic_obs = self.critic_obs_normalizer(infos["observations"]["critic"].to(self.device))
                else:
                    critic_obs = obs

                self.alg.process_env_step(rewards, dones, infos)

                intrinsic_rewards = self.alg.intrinsic_rewards if self.alg.rnd else None

                if self.log_dir is not None:
                    if "episode" in infos:
                        ep_infos.append(infos["episode"])
                    elif "log" in infos:
                        ep_infos.append(infos["log"])
                    if self.alg.rnd:
                        cur_ereward_sum += rewards
                        cur_ireward_sum += intrinsic_rewards  # type: ignore
                        cur_reward_sum += rewards + intrinsic_rewards
                    else:
                        cur_reward_sum += rewards
                    cur_episode_length += 1
                    new_ids = (dones > 0).nonzero(as_tuple=False)
                    rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                    lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                    cur_reward_sum[new_ids] = 0
                    cur_episode_length[new_ids] = 0
                    if self.alg.rnd:
                        erewbuffer.extend(cur_ereward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        irewbuffer.extend(cur_ireward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        cur_ereward_sum[new_ids] = 0
                        cur_ireward_sum[new_ids] = 0

            stop = time.time()
            collection_time = stop - start

            start = stop
            self.alg.compute_returns(critic_obs)

        mean_value_loss, mean_surrogate_loss, mean_entropy, mean_rnd_loss, mean_symmetry_loss = self.alg.update()
        stop = time.time()
        learn_time = stop - start
        self.current_learning_iteration = it

        self._last_collection_time = float(collection_time)
        self._last_learn_time = float(learn_time)

        if self.log_dir is not None:
            self.log(locals())
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

        ep_infos.clear()

        if it == start_iter:
            git_file_paths = store_code_state(self.log_dir, self.git_status_repos)
            if self.logger_type in ["wandb", "neptune"] and git_file_paths:
                for path in git_file_paths:
                    self.writer.save_file(path)

    if self.log_dir is not None:
        self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))


def install_on_policy_learn_timing_patch() -> None:
    from importlib import metadata

    ver = metadata.version("rsl-rl-lib")
    if ver != "2.2.4":
        raise RuntimeError(
            "bench_rsl_on_policy_learn is written for rsl-rl-lib==2.2.4; "
            f"found {ver!r}. Update bench_rsl_on_policy_learn.py or pin the package."
        )
    import rsl_rl.runners.on_policy_runner as opr

    if getattr(opr.OnPolicyRunner, "_bench_timing_patch_v1", False):
        return
    opr.OnPolicyRunner.learn = on_policy_runner_learn_with_timing
    opr.OnPolicyRunner._bench_timing_patch_v1 = True
