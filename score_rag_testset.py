"""Score test-set windows with image_rag prompts (default C3) and compare with the original prompts.

Usage: python score_rag_testset.py OUT_DIR [--group C3] [--workers 2] [--limit N] [--dry-run]
Reads OUT_DIR/states.csv, frames/, results.jsonl (original prompts); writes OUT_DIR/results_rag_<group>.jsonl.
Retrieval and prompt text come unchanged from the repository's image_rag/score.py (--rag-dir).
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--group", choices=["C3", "C4", "C5"], default="C3")
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--dry-run", action="store_true", help="retrieve and build prompts, no model")
local_rag = Path(__file__).resolve().parent / "image_rag"
ap.add_argument("--rag-dir", type=Path,
                default=local_rag if local_rag.exists() else Path.home() / "projects/Rubric-C1/image_rag")
args = ap.parse_args()

sys.path.insert(0, str(args.rag_dir.resolve()))
import score as rag  # noqa: E402  (the repository's image_rag/score.py)

out = Path(args.out_dir).resolve()
base = Path(os.environ.get("VLM_HOME") or (
    Path(os.environ["LOCALAPPDATA"]) / "RubricRobotRL" if os.name == "nt" else Path.home() / "rubric_vlm"))
exe = "llama-mtmd-cli.exe" if os.name == "nt" else "llama-mtmd-cli"
WINDOW_ENDS = (60, 80, 100)  # same windows as score_testset.py
results = out / f"results_rag_{args.group}.jsonl"


def windows(states):
    frames = {(r.run, int(r.rollout), int(r.step)): r.frame for r in states.itertuples()}
    for run, k in sorted({(r, int(k)) for r, k in zip(states.run, states.rollout)}):
        for e in WINDOW_ENDS:
            keys = [(run, k, e - 60 + 20 * i) for i in range(4)]
            if all(key in frames for key in keys):
                yield f"{run}_r{k:02d}_e{e:03d}", f"{run}_r{k:02d}", [out / "frames" / frames[key] for key in keys]


def call(job):
    wid, episode, targets = job
    start, scores, error, ref_id = time.monotonic(), None, None, None
    try:
        _, ref = rag.retrieve(targets, episode, None)  # fails if the red cube is not visible
        ref_id = ref["id"]
        text = rag.prompt(args.group, ref)
        images = [rag.HERE / "references" / name for name in ref["images"]] + targets
        missing = [p for p in images if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(str(missing[0]))
        cmd = [str(base / "llama" / exe), "-m", str(base / "Qwen3VL-4B-Instruct-Q4_K_M.gguf"),
               "--mmproj", str(base / "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"),
               "-ngl", "99", "-t", "2", "-c", "4096", "-n", "64", "--temp", "0", "--no-warmup", "-p", text]
        for image in images:
            cmd += ["--image", str(image)]
        if args.dry_run:
            return dict(window=wid, variant="rag", group=args.group, reference=ref_id, scores=None,
                        total=None, seconds=0, error="dry run", n_images=len(images))
        env = {**os.environ, "LD_LIBRARY_PATH": f"{base / 'llama'}:" + os.environ.get("LD_LIBRARY_PATH", "")}
        proc = subprocess.run(cmd, capture_output=True, timeout=240, env=env)
        raw = proc.stdout.decode(errors="replace")
        found = re.findall(r"\[[\d.,\s+-]+\]", raw)
        if len(found) != 1:
            error = (f"rc={proc.returncode} ambiguous: {raw[-150:]} | stderr: "
                     f"{proc.stderr.decode(errors='replace')[-300:]}")
        else:
            scores = json.loads(found[0])
            if len(scores) != len(rag.ITEMS[args.group]) or not all(0 <= x <= 1 for x in scores):
                error, scores = f"bad array {scores}", None
    except Exception as exc:
        error = repr(exc)[:300]
    return dict(window=wid, variant="rag", group=args.group, reference=ref_id, scores=scores,
                total=sum(scores) / len(scores) if scores else None,
                seconds=round(time.monotonic() - start, 2), error=error)


states = pd.read_csv(out / "states.csv")
wins = list(windows(states))
random.Random(0).shuffle(wins)
if args.limit:
    wins = wins[:args.limit]

if args.dry_run:
    rows = [call(job) for job in wins]
    ok = [r for r in rows if r["error"] == "dry run"]
    print(f"{len(rows)} windows | ready: {len(ok)} | retrieval/file errors: {len(rows) - len(ok)}")
    print("retrieved references:", pd.Series([r["reference"] for r in ok]).value_counts().to_dict())
    for r in [r for r in rows if r["error"] != "dry run"][:3]:
        print(r["window"], r["error"])
    sys.exit()

kept = [json.loads(line) for line in results.open()] if results.exists() else []
kept = [r for r in kept if r["scores"] is not None]  # failed calls are retried
done = {r["window"] for r in kept}
jobs = [job for job in wins if job[0] not in done]
print(f"{len(wins)} windows, {len(jobs)} calls to run ({len(done)} already done)", flush=True)
t0 = time.monotonic()
with ThreadPoolExecutor(args.workers) as ex, results.open("w") as f:
    for r in kept:
        f.write(json.dumps(r) + "\n")
    for i, row in enumerate(ex.map(call, jobs), 1):
        f.write(json.dumps(row) + "\n")
        f.flush()
        if i % 25 == 0 or i == len(jobs):
            print(f"{i}/{len(jobs)}  {time.monotonic() - t0:.0f}s", flush=True)

# ---- comparison with the original prompts, on the windows every variant scored ----
rows = [json.loads(line) for line in results.open()]
if (out / "results.jsonl").exists():
    rows += [r for r in map(json.loads, (out / "results.jsonl").open()) if r["group"] == args.group]
res = pd.DataFrame(rows)
failed = res[res.scores.isna()].groupby("variant").size().to_dict()
res = res[res.scores.notna()]
table = res.pivot_table(index="window", columns="variant", values="total", aggfunc="last").dropna()
parts = table.index.to_series().str.rsplit("_", n=2, expand=True)
keys = pd.DataFrame({"run": parts[0], "rollout": parts[1].str[1:].astype(int), "step": parts[2].str[1:].astype(int)})
truth = keys.reset_index().merge(states[["run", "rollout", "step", "cube_z"]], on=["run", "rollout", "step"],
                                 how="left").set_index("window").loc[table.index]
above, off = truth.cube_z > 0.84, truth.cube_z > 0.8305


def auc(s, label):
    if label.all() or not label.any() or s.nunique() < 2:
        return np.nan
    return mannwhitneyu(s[label], s[~label]).statistic / (label.sum() * (~label).sum())


print(f"\n{args.group}: {len(table)} windows scored by every variant ({int(above.sum())} above target)")
print("failed calls per variant:", failed or "none")
summary = [dict(variant=v, distinct=table[v].nunique(), mean_if_above=round(table[v][above].mean(), 3),
                mean_if_not=round(table[v][~above].mean(), 3), auc_above=round(auc(table[v], above), 3),
                auc_off=round(auc(table[v], off), 3),
                spearman_cube_z=round(spearmanr(table[v], truth.cube_z)[0], 3) if table[v].nunique() > 1 else np.nan)
           for v in table.columns]
print(pd.DataFrame(summary).to_string(index=False))
pd.DataFrame(summary).to_csv(out / f"summary_rag_{args.group}.csv", index=False)
