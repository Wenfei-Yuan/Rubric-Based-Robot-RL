"""Compare VLM scores with simulator ground truth. Usage: python analyze_testset.py OUT_DIR"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

warnings.filterwarnings("ignore")
out = Path(sys.argv[1])
REST_Z, TARGET_Z, NEAR = 0.8205, 0.84, 0.03  # cube rest height, official success height, "touching" distance

states = pd.read_csv(out / "states.csv")
res = pd.DataFrame([json.loads(line) for line in (out / "results.jsonl").open()])
parts = res.window.str.rsplit("_", n=2, expand=True)
res["run"], res["rollout"], res["step"] = parts[0], parts[1].str[1:].astype(int), parts[2].str[1:].astype(int)
gt = states.rename(columns={"success_now": "success"})
res = res.merge(gt[["run", "rollout", "step", "group", "budget", "cube_z", "eef_cube_dist"]]
                .rename(columns={"group": "policy"}), on=["run", "rollout", "step"], how="left")
res["above"] = res.cube_z > TARGET_Z                      # official success height at the last frame
res["off"] = res.cube_z > REST_Z + 0.01                   # cube clearly off the table
res["near"] = res.eef_cube_dist < NEAR                    # gripper at the cube (weak proxy for "engaged")
res["control"] = res.off & res.near                       # lifted while still at the gripper (proxy)
res["ok"] = res.scores.notna()


def auc(score, label):
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0 or score.nunique() < 2:
        return np.nan
    return mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))


def rho(score, truth):
    return np.nan if score.nunique() < 2 else spearmanr(score, truth)[0]


wins = res.drop_duplicates("window")
print(f"windows: {len(wins)} | above target: {int(wins.above.sum())} | off table: {int(wins.off.sum())} "
      f"| lifted & at gripper: {int(wins.control.sum())}")
print(wins.groupby(["budget", "policy"]).agg(n=("window", "size"), above=("above", "sum"), off=("off", "sum")).to_string())

rows = []
for (variant, group), d in res.groupby(["variant", "group"]):
    v = d[d.ok]
    rows.append(dict(variant=variant, group=group, calls=len(d), parse_fail=int((~d.ok).sum()),
                     distinct_scores=v.total.nunique(),
                     mean_if_above=round(v.total[v.above].mean(), 3), mean_if_not=round(v.total[~v.above].mean(), 3),
                     spearman_cube_z=round(rho(v.total, v.cube_z), 3),
                     auc_above=round(auc(v.total, v.above), 3), auc_off=round(auc(v.total, v.off), 3)))
summary = pd.DataFrame(rows)
print("\n=== Total score vs ground truth (AUC 0.5 = chance, 1.0 = perfect) ===")
print(summary.to_string(index=False))
summary.to_csv(out / "summary_scores.csv", index=False)

PROXY = {("C4", 0): "off", ("C4", 1): "above", ("C5", 0): "near", ("C5", 1): "control",
         ("C5", 2): "control", ("C5", 3): "above"}
rows = []
for (variant, group), d in res[res.ok].groupby(["variant", "group"]):
    if group == "C3":
        continue
    for i in range(len(d.scores.iloc[0])):
        s = d.scores.apply(lambda x: x[i])
        rows.append(dict(variant=variant, group=group, item=i + 1, truth=PROXY[(group, i)],
                         auc=round(auc(s, d[PROXY[(group, i)]]), 3), mean_score=round(s.mean(), 3)))
print("\n=== Per-item AUC against the matching ground truth (near/control are proxies) ===")
print(pd.DataFrame(rows).to_string(index=False))

c4 = res[(res.group == "C4") & res.ok].copy()
c4["contradiction"] = c4.scores.apply(lambda x: x[1] - x[0] >= 0.5)  # "meets height" but "not off the table"
print("\n=== C4 contradiction rate (meets height without leaving the table) ===")
print(c4.groupby("variant").contradiction.mean().round(3).to_string())
