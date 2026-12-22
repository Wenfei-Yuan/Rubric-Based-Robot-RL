"""Check the 100-episode evaluations, write the summary tables and draw every figure.

usage: python analyze.py [folder with the evaluation blocks]   (first run merges them into data/evaluation.csv)
"""
import csv, glob, hashlib, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[2]; D = R/"report/data"; F = R/"report/figures"
INK, SUB, GRID = "#191919", "#555555", "#e3e3e0"
COL = dict(C1="#257de0", C2="#f47230", slow="#00a585", fast="#6a4ce2")
NAME = dict(C1="C1 Sparse", C2="C2 Dense", slow="C3-Low", early="C3-Low at 250k", fast="C3-High")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK, "axes.labelcolor": SUB,
    "xtick.color": SUB, "ytick.color": SUB, "axes.edgecolor": "#bbbbbb", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": .7,
    "axes.axisbelow": True, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "pdf.fonttype": 42, "legend.frameon": False, "legend.fontsize": 8})
read = lambda p: list(csv.DictReader(open(p, newline="")))
def dump(name, rows):
    with (D/name).open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
def save(fig, name):
    fig.savefig(F/f"{name}.pdf", bbox_inches="tight", pad_inches=.03)
    fig.savefig(F/f"{name}.png", bbox_inches="tight", pad_inches=.03, dpi=150); plt.close(fig)

# ---------------------------------------------------------------- evaluation
if len(sys.argv) > 1:
    allrows = [r for p in sorted(glob.glob(sys.argv[1]+"/*.csv")) for r in read(p)]
    dump("evaluation.csv", allrows)
ev = defaultdict(list)
for r in read(D/"evaluation.csv"): ev[r["group"], int(r["seed"])].append(r)
starts = None; per = []
for (g, s), rows in sorted(ev.items()):
    rows.sort(key=lambda r: int(r["episode"]))
    assert [int(r["episode"]) for r in rows] == list(range(1, 101)), (g, s, len(rows))
    h = [r["start_hash"] for r in rows]
    starts = starts or h
    assert h == starts and len(set(h)) == 100 and len({r["sha256"] for r in rows}) == 1
    c = lambda k: np.array([float(r[k] or 0) for r in rows])
    assert ((c("clear_steps") > 0) == (c("success") > 0)).all() and ((c("peak_mm") > 0) == (c("success") > 0)).all()
    per.append(dict(group=g, seed=s, steps=rows[0]["steps"], success=c("success").sum(), c1_return=c("clear_steps").mean(),
        c1_return_4cm=c("native_sparse").mean(), c2_return=c("clear_dense").mean(), c2_return_4cm=c("native_dense").mean(), success_4cm=(c("native_sparse") > 0).sum(),
        one_step=(c("longest") == 1).sum(), five_steps=(c("longest") >= 5).sum(), grasped=(c("grasp_clear") > 0).sum(),
        seen_100=(c("q100") > 0).sum(), seen_20=(c("q20") > 0).sum()))
dump("per_seed.csv", per)
summ = []
for g in ("C1", "C2", "slow", "early", "fast"):
    p = [r for r in per if r["group"] == g]
    if not p: continue
    row = dict(group=g, seeds=len(p))
    for k in list(per[0])[3:]:
        v = np.array([r[k] for r in p], float)
        row[k] = round(v.mean(), 3); row[k+"_sd"] = round(v.std(ddof=1), 3) if len(v) > 1 else ""
    summ.append(row); print(json.dumps(row))
dump("summary.csv", summ)
for r in per: print({k: (round(float(v), 2) if k not in ("group",) else v) for k, v in r.items()})
# Same policies, earlier independent evaluation of the first 50 starts
for g, root in (("C1", R/"results/C1"), ("C2", R/"results/C2")):
    for s in range(10):
        old = json.loads((root/f"seed_{s}/result.json").read_text()); rows = ev[g, s][:50]
        k = "native_sparse" if g == "C1" else "native_dense"
        print("recheck", g, s, old["success_rate"], np.mean([float(r["native_sparse"]) > 0 for r in rows]),
              round(old["mean_return"], 3), round(np.mean([float(r[k]) for r in rows]), 3))

# ---------------------------------------------------------------- training curves
def roll(a, n):
    c = np.cumsum(np.insert(a, 0, 0, axis=-1), axis=-1)
    return (c[..., n:]-c[..., :-n])/n
base = read(D/"baseline_training.csv")
T = {g: np.array([[float(r["return"]) for r in base if r["group"] == g and int(r["seed"]) == s] for s in range(10)]) for g in ("C1", "C2")}
print("training 4cm episodes", {g: sum(int(r["lifted_4cm"]) for r in base if r["group"] == g) for g in T})
sc = defaultdict(dict)
for r in read(D/"c3_scores.csv"): sc[int(r["seed"])][int(r["env_step"]), int(r["env"])] = r
V, S = {}, {}
for s, k in ((195546116, 100), (871736222, 100), (0, 20), (5, 20), (10, 20)):
    n = max(t for t, _ in sc[s])//k
    S[s] = np.array([[float(sc[s][(i+1)*k, e]["reward"]) for e in range(5)] for i in range(n)])
    m = 500//k; V[s] = S[s][:n//m*m].reshape(-1, m, 5).sum(1).ravel()
T["slow"] = np.array([V[195546116], V[871736222]])
# Seeds 0-5: the published replay buffers hold environment steps 250,001 to 1,250,000 (2,000 grades per simulator).
NEW = {s: np.full((2000, 5), np.nan) for s in range(6)}
for r in read(D/"c3_low_rewards.csv"): NEW[int(r["seed"])][int(r["env_step"])//100-501, int(r["env"])] = float(r["reward"])
assert all(np.isfinite(a).all() for a in NEW.values())
low = np.array([S[s][500:2500] for s in (195546116, 871736222)]+[NEW[s] for s in range(6)])
lowT = low.reshape(8, 400, 5, 5).sum(2).reshape(8, 2000)
print("C3-Low, 8 seeds: episodes 501-600", lowT[:, :100].mean(1).round(1), lowT[:, :100].mean().round(1),
      "last 100", lowT[:, -100:].mean(1).round(1), lowT[:, -100:].mean().round(1), "5 blocks", lowT.reshape(8, 5, 400).mean((0, 2)).round(1))
for g in T:
    print(g, T[g].shape, "first100", T[g][:, :100].mean(1).round(2), "last100", T[g][:, -100:].mean(1).round(2),
          "last 5 x 100", T[g][:, -500:].reshape(len(T[g]), 5, 100).mean((0, 2)).round(2), "max roll", roll(T[g], 100).max(1).round(1))
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.35), gridspec_kw=dict(wspace=.36))
for a, g, t, u in zip(ax, ("C1", "C2", "slow"), ("(a) C1 Sparse, 10 seeds", "(b) C2 Dense, 10 seeds", "(c) C3-Low, 8 seeds"),
                      ("Sparse return", "Dense return", "VLM return")):
    y = roll(T[g] if g != "slow" else lowT, 100); x = np.arange(100, T[g].shape[1]+1)*500/1e6
    if g == "slow":
        for q in roll(T[g], 100): a.plot(x, q, color=COL[g], lw=.6, alpha=.45)
        x = np.arange(600, 2501)*500/1e6
    m, sd = y.mean(0), y.std(0, ddof=1)
    a.fill_between(x, np.maximum(m-sd, 0) if g != "slow" else m-sd, m+sd, color=COL[g], alpha=.18, lw=0)
    if g == "slow":
        for q in y[2:]: a.plot(x, q, color=COL[g], lw=.6, alpha=.45)
    a.plot(x, m, color=COL[g], lw=1.7); a.set_title(t, fontsize=8.4)
    a.set(xlabel="Environment steps (millions)", ylabel=u, xlim=(0, 1.26), xticks=[0, .25, .5, .75, 1, 1.25])
    a.set_xticklabels(["0", ".25", ".5", ".75", "1", "1.25"])
ax[1].set_ylim(0, 500); ax[0].set_ylim(0, None)
save(fig, "training_curves")

# ---------------------------------------------------------------- comparison
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.5), gridspec_kw=dict(wspace=.38))
for a, (k, t, u) in zip(ax, (("success", "(a) Success rate", "Episodes with a lift (%)"),
        ("c1_return", "(b) C1 return", "Steps off the table"), ("c2_return", "(c) C2 return", "Dense return"))):
    for i, g in enumerate(("C1", "C2", "slow")):
        v = np.array([r[k] for r in per if r["group"] == g], float)
        if not len(v): continue
        a.bar(i, v.mean(), .62, color=COL[g], alpha=.30, lw=0)
        a.errorbar(i, v.mean(), yerr=v.std(ddof=1), color=INK, lw=1, capsize=3, zorder=4)
        a.scatter(i+np.linspace(-.2, .2, len(v)) if len(v) > 2 else i+np.array([-.1, .1]), v, s=16, color=COL[g], edgecolor="white", lw=.5, zorder=5)
        top = max(v.mean()+v.std(ddof=1), v.max())
        a.text(i, top+(4 if k == "success" else 18), f"{v.mean():.1f}", ha="center", fontsize=8.5, weight="bold")
    a.set_xticks(range(3), ["C1", "C2", "C3-Low"]); a.set_title(t); a.set_ylabel(u)
    a.set_ylim(0, 118 if k == "success" else 540); a.set_yticks([0, 25, 50, 75, 100] if k == "success" else range(0, 501, 100))
save(fig, "comparison")

# ---------------------------------------------------------------- timing example (recorded C3-High evaluation episode)
ep = 16   # C3-High seed 0, episode 17: first lift above 40 mm seen by 20-step but not by 100-step grading
g = np.array([float(r["clearance_mm"] or 0) for r in read(D/"timing_episode.csv")]); up = np.flatnonzero(g > 0)+1; print("timing episode", ep+1, up, g.max())
fig, a = plt.subplots(figsize=(7.1, 1.95)); t = np.arange(1, 201)
a.plot(t, g[:200], color=INK, lw=1.6); a.axvspan(up[0], up[-1], color="#f2a600", alpha=.18, lw=0)
for n, (k, c, m, l) in enumerate(((20, COL["fast"], "o", "Scored every 20 steps"), (100, COL["slow"], "D", "Scored every 100 steps"))):
    q = np.arange(k, 201, k); y = -14-13*n
    hit = g[q-1] > 0
    a.scatter(q[~hit], [y]*sum(~hit), s=26, marker=m, facecolor="white", edgecolor=c, lw=1.2, clip_on=False)
    a.scatter(q[hit], [y]*sum(hit), s=34, marker=m, color=c)
    a.text(204, y, l, color=INK, va="center", fontsize=8)
a.set(xlim=(0, 202), ylim=(-34, g.max()*1.15), xlabel=f"Control step (evaluation episode {ep+1})", ylabel="Cube clearance (mm)")
a.set_yticks([0, 25, 50, 75]); a.set_xticks(range(0, 201, 20))
a.text(up[-1]+3, g.max()*.9, f"Cube off the table, steps {up[0]}–{up[-1]}", fontsize=8)
save(fig, "timing")

# ---------------------------------------------------------------- high-frequency run
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.45), gridspec_kw=dict(wspace=.28))
a = ax[0]; v = np.array([V[s] for s in (0, 5, 10)]); y = roll(v, 50)[:, ::5]; x = np.arange(50, 501, 5)*.5
for q, s, ls in zip(y, (0, 5, 10), ("--", ":", "-.")): a.plot(x, q, color=COL["fast"], lw=.9, ls=ls, alpha=.85, label=f"Seed {s}")
a.plot(x, y.mean(0), color=COL["fast"], lw=2.2, label="Mean"); a.legend(loc="upper left", handlelength=2.2)
a.set(xlabel="Environment steps (thousands)", ylabel="VLM return per episode", xlim=(0, 252)); a.set_title("(a) C3-High training return")
print("fast blocks", v.reshape(3, 10, 50).mean(2).round(1), v.reshape(3, 10, 50).mean((0, 2)).round(1))
a = ax[1]; W = 1250; cur = {}
for nm, ser, ls in (("slow", low.mean(0).ravel(), "--"), ("fast", (S[0]+S[5]+S[10]).ravel()/3, "-")):
    y = roll(ser, W)[::25]; xs = (np.arange(len(y))*25+W+(2500 if nm == "slow" else 0))/1000; cur[nm] = y
    a.plot(xs, y, color=COL[nm], lw=1.9, ls=ls); a.text(xs[-1]+.2, y[-1], NAME[nm], va="center", fontsize=8); print(nm, "per score final", y[-1])
a.set(xlabel="VLM scores used (thousands)", ylabel="Mean reward per score", xlim=(0, 12.6)); a.set_title("(b) Same scoring budget")
save(fig, "high_frequency")

# ---------------------------------------------------------------- grader accuracy
q = read(R/"outputs/c3_five/audit_195546116_871736222/queries.csv") if not (D/"grader_distance.csv").exists() else read(D/"grader_distance.csv")
if "eef_cube_cm" in q[0] and "env" in q[0]:
    q = [dict(seed=r["seed"], eef_cube_cm=r["eef_cube_cm"], grasping=r["grasping"], success=r["vlm_success"]) for r in q]; dump("grader_distance.csv", q)
dist = np.array([float(r["eef_cube_cm"]) for r in q]); gr = np.array([r["grasping"] == "1" for r in q])
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.3), gridspec_kw=dict(wspace=.62, width_ratios=[1.45, 1]))
a = ax[0]; b = np.arange(0, 61, 2.5)
a.hist(np.minimum(dist[gr], 59), b, color=COL["slow"], rwidth=.9); a.axvline(5, color=INK, lw=1, ls="--")
a.set_ylim(0, 370); a.text(6, 362, "Beyond 5 cm no grasp is possible", fontsize=7.6, va="top")
a.set(xlabel="Gripper-to-cube distance (cm)", ylabel="Judgements"); a.set_title(f"(a) Distance when VLM said “grasping” (n={gr.sum():,})", fontsize=8.4)
au = read(D/"training_audit.csv"); n = lambda k: sum(int(r[k]) for r in au)
a = ax[1]; vals = [n("judged_lift"), n("judged_and_off_in_window"), n("judged_and_off")]
a.barh([2, 1, 0], vals, .55, color=[COL["slow"], "#7fd2c1", "#7fd2c1"]); a.grid(False); a.set_xticks([]); a.spines["bottom"].set_visible(False)
a.set_yticks([2, 1, 0], ["VLM said “lifted”", "off table in the\nprevious 100 steps", "off table in the\nscored frame"], fontsize=8)
for y, k in zip((2, 1, 0), vals): a.text(k+8, y, str(k), va="center", weight="bold")
a.set_xlim(0, 580); a.set_title("(b) Checking “lifted”", fontsize=8.4)
save(fig, "grader_audit")
from PIL import Image
P = R/"image_rag/three/references/804"
for t_ in (0, 200, 400): Image.open(P/f"front_{t_}.png").convert("RGB").crop((60, 10, 452, 384)).save(F/f"view_{t_}.png")
