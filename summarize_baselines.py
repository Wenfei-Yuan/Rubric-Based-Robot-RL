"""Validate the ten final policies and report equally weighted seed statistics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

import experiment_config as cfg


def read_seed(folder, group, seed):
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    expected = dict(seed=seed, group=group, reward_shaping=cfg.REWARD_SHAPING[group],
                    steps=cfg.STEPS, updates=cfg.EPOCHS * cfg.UPDATES,
                    lr_actor_critic_alpha=[cfg.ACTOR_LR, cfg.CRITIC_LR, cfg.ACTOR_LR],
                    eval_seed=cfg.EVAL_SEED, episodes=cfg.ROLLOUTS)
    if config != cfg.settings(group) or any(result[k] != v for k, v in expected.items()):
        raise ValueError(f"Configuration mismatch in {folder}")
    with (folder / "evaluation.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    starts = np.load(folder / "starts.npy", allow_pickle=False)
    hashes = [r["start_hash"] for r in rows]
    if (starts.shape != (cfg.ROLLOUTS, 60) or not np.isfinite(starts).all()
            or len(set(hashes)) != cfg.ROLLOUTS
            or hashes != [hashlib.sha256(x.tobytes()).hexdigest() for x in starts]):
        raise ValueError(f"Invalid evaluation starts in {folder}")
    for i, row in enumerate(rows, 1):
        first = int(row["first_step"] or "0")
        reward = float(row["return"])
        if (int(row["episode"]) != i or not 0 <= first <= cfg.HORIZON
                or int(row["success"]) != int(first > 0) or not np.isfinite(reward)):
            raise ValueError(f"Invalid evaluation episode {i} in {folder}")
        if group == "C1" and (not reward.is_integer() or not 0 <= reward <= cfg.HORIZON
                              or (reward > 0) != (first > 0)):
            raise ValueError(f"Unexpected sparse return in {folder}")
    if (mean(int(r["success"]) for r in rows) != result["success_rate"]
            or not np.isclose(mean(float(r["return"]) for r in rows), result["mean_return"])):
        raise ValueError(f"Scores do not match evaluation.csv in {folder}")
    return result, starts


def summarize(root, group):
    missing = [s for s in cfg.SEEDS if not (root / f"seed_{s}" / "result.json").exists()]
    if missing:
        raise SystemExit(f"{group} incomplete, missing seeds {missing}. No final score.")
    results = []
    reference = None
    for seed in cfg.SEEDS:
        row, starts = read_seed(root / f"seed_{seed}", group, seed)
        if reference is None:
            reference = starts
        np.testing.assert_allclose(starts, reference, rtol=0, atol=1e-7,
                                   err_msg=f"Different starts in seed {seed}")
        results.append(row)
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    stats = dict(group=group, seeds=list(cfg.SEEDS), episodes_per_seed=cfg.ROLLOUTS)
    for metric in ("success_rate", "mean_return"):
        values = [r[metric] for r in results]
        stats[metric] = dict(mean=mean(values), sample_sd=stdev(values))
        print(f"{group} {metric} ({len(values)} seeds) mean={mean(values):.4f}  sample SD={stdev(values):.4f}")
    (root / "statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=cfg.REWARD_SHAPING, default="C1")
    parser.add_argument("--output", type=Path, default=cfg.OUTPUT)
    args = parser.parse_args()
    summarize(args.output / args.group, args.group)
