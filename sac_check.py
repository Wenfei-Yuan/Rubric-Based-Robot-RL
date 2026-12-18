"""Quick CPU integration test for SAC and Lift. No benchmark results."""
import os
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent / "outputs"
os.environ.setdefault("NUMBA_CACHE_DIR", str(OUTPUT / "cache"))

import numpy as np
import torch
from stable_baselines3 import SAC
import robosuite as suite
from robosuite.wrappers.gym_wrapper import GymWrapper


class LiftCheck(GymWrapper):
    def step(self, action):
        obs, reward, _, _, info = super().step(action)
        # The simulator's horizon is a time limit, not a terminal failure.
        return obs, reward, False, self.env.timestep >= self.env.horizon, info


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    env = LiftCheck(suite.make(
        "Lift", robots="Panda", seed=42, reward_shaping=True,
        has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
        hard_reset=False, horizon=100, control_freq=20,
    ))
    try:
        print("Observation:", env.observation_space.shape, "Action:", env.action_space.shape)
        model = SAC("MlpPolicy", env, device="cpu", seed=42, learning_starts=64,
                    buffer_size=1000, batch_size=32, policy_kwargs={"net_arch": [64, 64]})
        before = [p.detach().clone() for p in model.actor.parameters()]
        model.learn(total_timesteps=200)
        if not any(not torch.equal(p, q) for p, q in zip(before, model.actor.parameters())):
            raise RuntimeError("No actor update")
        path = OUTPUT / "sac_check.zip"
        model.save(path)
        restored = SAC.load(path, device="cpu")
        obs, _ = env.reset()
        action, _ = restored.predict(obs, deterministic=True)
        np.testing.assert_allclose(action, model.predict(obs, deterministic=True)[0])
        obs, reward, *_ = env.step(action)
        if not (np.isfinite(obs).all() and np.isfinite(reward) and env.action_space.contains(action)):
            raise RuntimeError("Invalid simulation output")
        print(f"PASS: {model.num_timesteps} steps, {model._n_updates} updates, save/reload OK")
    finally:
        env.close()


if __name__ == "__main__":
    main()
