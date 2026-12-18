"""Paired C1/C2 runs. Launch four workers with start_baselines.ps1."""
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

from sac_check import LiftCheck, OUTPUT, SAC, np, suite, torch

ROOT = OUTPUT / "baselines_10k"
STEPS, HORIZON, EVAL_SEED = 10000, 100, 10001


class LiftRun(LiftCheck):
    def step(self, action):
        obs, r, terminal, timeout, info = super().step(action)
        info["lifted"] = bool(self.env._check_success())
        return obs, r, terminal, timeout, info


def make_env(seed, dense):
    return LiftRun(suite.make(
        "Lift", robots="Panda", seed=seed, reward_shaping=dense, reward_scale=1.,
        has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
        hard_reset=False, horizon=HORIZON, control_freq=20))


def evaluate(model, folder):
    # A fresh, independently seeded simulator produces the same ten resets.
    np.random.seed(EVAL_SEED)
    env = make_env(EVAL_SEED, False)
    results = []
    try:
        with (folder / "rollouts.csv").open("w", newline="") as f:
            log = csv.writer(f)
            log.writerow(["rollout", "initial_obs_hash", "success", "first_success_step", "peak_cube_z"])
            for i in range(10):
                obs, _ = env.reset()
                key = hashlib.sha256(obs.tobytes()).hexdigest()
                first, peak = None, -np.inf
                for t in range(1, HORIZON + 1):
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, _, _, _ = env.step(action)
                    if not np.isfinite(obs).all():
                        raise ValueError("Non-finite observation")
                    peak = max(peak, env.env.sim.data.body_xpos[env.env.cube_body_id, 2])
                    if reward > 0 and first is None:
                        first = t
                results.append(int(first is not None))
                log.writerow([i + 1, key, results[-1], first, peak])
                f.flush()
    finally:
        env.close()
    return sum(results) / len(results)


def run(group, seed):
    folder = ROOT / f"{group}_seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / "result.json"
    if final.exists():
        return
    np.random.seed(seed)
    print("START", group, seed, flush=True)
    env = make_env(seed, group == "C2")
    try:
        model = SAC("MlpPolicy", env, device="cpu", seed=seed, learning_starts=500,
                    buffer_size=20000, batch_size=64, policy_kwargs={"net_arch": [64, 64]})
        start = time.monotonic()
        with (folder / "training.csv").open("w", newline="") as f:
            log = csv.writer(f)
            log.writerow(["steps", "episode_return", "success", "seconds"])
            lifted = False
            def record(local, _):
                nonlocal lifted
                info = local["infos"][0]
                lifted |= info["lifted"]
                if "episode" in info:
                    log.writerow([model.num_timesteps, info["episode"]["r"],
                                  int(lifted), round(time.monotonic()-start, 2)])
                    lifted = False
                    f.flush()
                return True
            model.learn(total_timesteps=STEPS, callback=record)
        seconds = time.monotonic() - start
        model.save(folder / "model.zip")
        model.save_replay_buffer(folder / "replay.pkl")
    finally:
        env.close()
    score = evaluate(model, folder)
    result = dict(group=group, seed=seed, steps=STEPS, seconds=seconds,
                  eval_seed=EVAL_SEED, rollouts=10, success_rate=score)
    tmp = folder / "result.tmp"
    tmp.write_text(json.dumps(result))
    tmp.replace(final)
    print("DONE", result, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    worker = int(sys.argv[1])
    for s in range(worker // 2, 10, 2):
        run(("C1", "C2")[worker % 2], s)
