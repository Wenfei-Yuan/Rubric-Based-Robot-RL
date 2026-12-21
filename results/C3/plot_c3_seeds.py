"""Episode reward vs. environment steps for several C3 seeds, from their scores.csv files.

    python plot_c3_seeds.py "seed 0=C3/scores.csv" "seed 5=c3f_s5/scores.csv" "seed 10=c3f_s10/scores.csv"
"""
import csv
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HORIZON, N_ENVS, WINDOW = 500, 5, 25
COLORS = ["#257de0", "#f47230", "#00b894"]


def episode_rewards(path):
    per = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            t = int(r["env_step"])
            per[int(r["env"])][(t - 1) // HORIZON].append(float(r["reward"]))
    envs = []
    for env in sorted(per):
        full = [sum(v) for _, v in sorted(per[env].items()) if len(v) == 25]
        envs.append(full)
    n = min(map(len, envs))
    return np.array([e[:n] for e in envs]).T.ravel()  # episodes interleaved across the 5 envs


def moving_average(y, window):
    total = np.concatenate([[0.0], np.cumsum(y)])
    i = np.arange(1, len(y) + 1)
    j = np.maximum(0, i - window)
    return (total[i] - total[j]) / (i - j)


def main():
    runs = [a.split("=", 1) for a in sys.argv[1:]]
    fig, ax = plt.subplots(figsize=(9, 5.2), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for (label, path), color in zip(runs, COLORS):
        y = episode_rewards(path)
        x = np.arange(1, len(y) + 1) * HORIZON / 1000
        avg = moving_average(y, WINDOW)
        ax.plot(x, y, color=color, lw=0.5, alpha=0.18)
        ax.plot(x, avg, color=color, lw=2.2, label=label)
        ax.annotate(f"{avg[-1]:.0f}", (x[-1], avg[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color="#333333", fontsize=9)
        print(label, "episodes:", len(y), "last-50 mean reward:", round(float(y[-50:].mean()), 1))
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("Environment steps (thousands)")
    ax.set_ylabel("VLM reward per episode")
    ax.set_title("C3 training reward across seeds (Haiku reward, 25-episode moving average)",
                 loc="left", fontsize=11)
    ax.grid(axis="y", color="#e5e5e2", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig("c3_seeds_reward.png", dpi=200)
    print("saved c3_seeds_reward.png")


if __name__ == "__main__":
    main()
