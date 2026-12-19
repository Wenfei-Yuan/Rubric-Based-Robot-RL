"""One independent SAC run with native robosuite rewards."""
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import gettempdir
from time import monotonic

os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(gettempdir()) / "lift_sac_numba"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(gettempdir()) / "lift_sac_mpl"))
import numpy as np
import robosuite as suite
import torch
from robosuite.controllers import load_composite_controller_config
from robosuite.wrappers.gym_wrapper import GymWrapper
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit
from stable_baselines3.common.utils import set_random_seed, update_learning_rate

import experiment_config as cfg


class LiftEnv(GymWrapper):
    def reset(self, **kwargs):
        self.lifted = False
        return super().reset(**kwargs)

    def step(self, action):
        obs, reward, _, _, info = super().step(action)
        self.lifted |= bool(self.env._check_success())
        info["lifted"] = self.lifted
        # The only episode boundary in Lift is the time limit.
        if not self.env.reward_shaping and reward not in (0.0, 1.0):
            raise RuntimeError("Unexpected non-binary C1 reward")
        return obs, reward, False, self.env.timestep >= cfg.HORIZON, info


def make_env(seed, group):
    set_random_seed(seed)
    controller = load_composite_controller_config(robot=cfg.ENV["robots"])
    if controller["body_parts"]["right"]["type"] != cfg.CONTROLLER:
        raise RuntimeError("Expected Panda OSC_POSE")
    env = LiftEnv(suite.make(**cfg.ENV, controller_configs=controller, seed=seed,
                             reward_shaping=cfg.REWARD_SHAPING[group]))
    assert env.observation_space.shape == (60,) and env.action_space.shape == (7,)
    return env


class LiftSAC(SAC):
    def _update_learning_rate(self, optimizers):
        # SB3 applies one schedule to actor, critics and log alpha on every train call.
        super()._update_learning_rate(optimizers)
        update_learning_rate(self.critic.optimizer, cfg.CRITIC_LR)
        self.logger.record("train/critic_lr", cfg.CRITIC_LR)


def evaluate(model, folder, episodes, group):
    env = make_env(cfg.EVAL_SEED, group)
    rows, starts = [], []
    try:
        for i in range(episodes):
            obs, _ = env.reset()
            starts.append(obs.copy())
            start = hashlib.sha256(obs.tobytes()).hexdigest()
            total, first = 0.0, None
            for step in range(1, cfg.HORIZON + 1):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, _, timeout, info = env.step(action)
                total += reward
                if info["lifted"] and first is None:
                    first = step
            assert timeout and np.isfinite(total)
            rows.append((i + 1, start, int(first is not None), first, total))
    finally:
        env.close()
    np.save(folder / "starts.npy", np.stack(starts), allow_pickle=False)
    with (folder / "evaluation.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("episode", "start_hash", "success", "first_step", "return"))
        writer.writerows(rows)
    return mean(row[2] for row in rows), mean(row[4] for row in rows)


def run(seed, group, folder, *, check=False):
    result_file = folder / "result.json"
    epochs, episodes = (1, 2) if check else (cfg.EPOCHS, cfg.ROLLOUTS)
    torch.set_num_threads(1)
    env = Monitor(make_env(seed, group), str(folder / "train.monitor.csv"), info_keywords=("lifted",))
    try:
        model = LiftSAC(env=env, seed=seed, **deepcopy(cfg.SAC))
        # A separate rollout prevents SB3 rounding the first update to step 5,000.
        start = monotonic()
        model.train_freq = TrainFreq(cfg.WARMUP, TrainFrequencyUnit.STEP)
        model.learn(total_timesteps=cfg.WARMUP)
        assert model.num_timesteps == cfg.WARMUP and model._n_updates == 0
        warmup_seconds = monotonic() - start
        print(f"Seed {seed} warmup finished in {warmup_seconds:.1f}s", flush=True)
        model.train_freq = TrainFreq(cfg.COLLECT, TrainFrequencyUnit.STEP)
        model.learn(total_timesteps=epochs * cfg.COLLECT, reset_num_timesteps=False)
        seconds = monotonic() - start
        assert model.num_timesteps == cfg.WARMUP + epochs * cfg.COLLECT
        assert model._n_updates == epochs * cfg.UPDATES
        optimizers = (model.actor.optimizer, model.critic.optimizer, model.ent_coef_optimizer)
        rates = [opt.param_groups[0]["lr"] for opt in optimizers]
        assert rates == [cfg.ACTOR_LR, cfg.CRITIC_LR, cfg.ACTOR_LR]
        model.save(folder / "model.zip")
    finally:
        env.close()
    if check:
        model = LiftSAC.load(folder / "model.zip", device="cpu")
    score, ret = evaluate(model, folder, episodes, group)
    result = dict(group=group, reward_shaping=cfg.REWARD_SHAPING[group], seed=seed,
                  steps=model.num_timesteps, updates=model._n_updates,
                  warmup_seconds=warmup_seconds,
                  train_seconds=seconds, lr_actor_critic_alpha=rates, eval_seed=cfg.EVAL_SEED,
                  episodes=episodes, success_rate=score, mean_return=ret)
    if not check:
        (folder / "config.json").write_text(json.dumps(cfg.settings(group), indent=2), encoding="utf-8")
    temp = folder / "result.tmp"
    temp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temp.replace(result_file)
    print(result, flush=True)
