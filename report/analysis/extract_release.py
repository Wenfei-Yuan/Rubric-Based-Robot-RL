"""Turn the reward histories of C3-Low seeds 0-5 into report/data/c3_low_rewards.csv.

usage: python extract_release.py FOLDER   with rew_SEED_1.npy = rewards.npy from resume_1.zip of the GitHub release
c3-seeds-0-5-20261221. The buffer is a ring of 200,000 rows x 5 simulators, saved at row 250,000.
"""
import csv, sys
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parents[1]/"data"; rows = []
for s in range(6):
    a = np.load(Path(sys.argv[1])/f"rew_{s}_1.npy", allow_pickle=False); assert a.shape == (200000, 5)
    a = np.roll(a, -50000, 0)                      # oldest row (simulator step 50,001) first
    g = a[99::100]; b = a.copy(); b[99::100] = 0
    assert not b.any() and g.min() >= -10 and g.max() <= 100
    part = np.where(g == 100, 0, g); assert part.max() <= 50   # 10*reaching+40*grasping, or 100 for success
    print(s, "graded", g.size, "success", int((g == 100).sum()), "grasp only", int(((g >= 30) & (g < 100)).sum()), "mean", g.mean().round(2))
    rows += [(s, e, 50000+100*(i+1), round(float(g[i, e]), 4)) for i in range(2000) for e in range(5)]
with (D/"c3_low_rewards.csv").open("w", newline="") as f:
    w = csv.writer(f); w.writerow(["seed", "env", "env_step", "reward"]); w.writerows(rows)
