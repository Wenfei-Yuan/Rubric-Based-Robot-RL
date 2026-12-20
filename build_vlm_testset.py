"""Replay trained baselines and save frames plus simulator ground truth for a VLM test set.

Usage: python build_vlm_testset.py OUT_DIR SEED N_ROLLOUTS RUN_DIR [RUN_DIR ...]
Example: python build_vlm_testset.py outputs/vlm_testset 20001 10 outputs/baselines_300k/C2_seed* outputs/baselines_300k/C1_seed0
"""
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
from baselines import HORIZON, SAC, LiftRun, np, suite
from PIL import Image

out, seed, n_roll = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
runs = [Path(p) for p in sys.argv[4:]]
FIELDS = ["run", "budget", "group", "rollout", "step", "frame", "cube_z", "eef_z",
          "eef_cube_dist", "gripper_action", "success_now"]
(out / "frames").mkdir(parents=True, exist_ok=True)
states = out / "states.csv"
done = set()
if states.exists():
    with states.open() as f:
        done = {r["run"] for r in csv.DictReader(f)}
else:
    with states.open("w", newline="") as f:
        csv.writer(f).writerow(FIELDS)


def eef_pos(base):
    sid = base.robots[0].eef_site_id
    if isinstance(sid, dict):
        sid = next(iter(sid.values()))
    return base.sim.data.site_xpos[sid]


for run in runs:
    name = f"{run.parent.name}_{run.name}"
    if name in done:
        print("skip", name, flush=True)
        continue
    model = SAC.load(run / "model.zip", device="cpu")
    np.random.seed(seed)  # every model sees the same sequence of start states
    env = LiftRun(suite.make(
        "Lift", robots="Panda", seed=seed, reward_shaping=False, reward_scale=1.,
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
        hard_reset=False, horizon=HORIZON, control_freq=20))
    base, rows = env.env, []
    try:
        for k in range(1, n_roll + 1):
            obs, _ = env.reset()
            action = np.zeros(7)
            for t in range(HORIZON + 1):
                if t:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, _, _, _ = env.step(action)
                if t % 20:
                    continue
                frame = f"{name}_r{k:02d}_s{t:03d}.png"
                img = base.sim.render(width=512, height=384, camera_name="agentview")
                Image.fromarray(img[::-1]).save(out / "frames" / frame)
                cube, eef = base.sim.data.body_xpos[base.cube_body_id], eef_pos(base)
                rows.append([name, run.parent.name, run.name[:2], k, t, frame,
                             round(float(cube[2]), 4), round(float(eef[2]), 4),
                             round(float(np.linalg.norm(cube - eef)), 4),
                             round(float(action[-1]), 3), int(base._check_success())])
    finally:
        env.close()
    with states.open("a", newline="") as f:  # written per model, so an interrupted run is redone
        csv.writer(f).writerows(rows)
    print("done", name, flush=True)
