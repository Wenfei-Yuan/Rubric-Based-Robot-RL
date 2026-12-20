"""Score test-set windows with the local Qwen3-VL (C3/C4/C5 x direct/evidence prompts).

Usage: python score_testset.py OUT_DIR [--workers 4] [--limit N]
Reads OUT_DIR/states.csv and OUT_DIR/frames, appends to OUT_DIR/results.jsonl (resumable).
"""
import argparse
import json
import os
import random
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

# Model folder: llama/ plus the two GGUF files. Items are the same as in vlm_check.py.
base = Path(os.environ.get("VLM_HOME") or (
    Path(os.environ["LOCALAPPDATA"]) / "RubricRobotRL" if os.name == "nt" else Path.home() / "rubric_vlm"))
exe = "llama-mtmd-cli.exe" if os.name == "nt" else "llama-mtmd-cli"
questions = {
    "C3": ["Overall progress toward the task"],
    "C4": ["Cube is off the table", "Cube meets the target height"],
    "C5": ["Gripper securely engages the cube", "Cube rises under gripper control",
           "Gripper maintains control during lift", "Cube meets the target height"],
}

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
out = Path(args.out_dir)

# Same wording as vlm_check.py (direct) and vlm_check.py --evidence.
COMMON = {
    "direct": (
        "Four images show the same robot in chronological order. Judge progress at the LAST frame "
        "toward lifting the red cube until its center is more than one cube width above the table. "
        "Use only visible evidence. Give a number from 0 (absent) to 1 (fully achieved) for each item. "
        "Return ONLY a JSON array of numbers in order. "),
    "evidence": (
        "These four ordered frames are from one fixed camera. The task is to lift the red cube "
        "until its center is more than one cube width above the table. First describe in one "
        "sentence how the red cube position changes relative to the table edges and gripper "
        "from the first to last frame. Then judge the LAST frame. End with a single JSON array "
        "of numeric scores between 0 (absent) and 1 (fully achieved), one per item in order. "),
}
WINDOW_ENDS = (60, 80, 100)  # four frames each: end-60, end-40, end-20, end


def windows(states):
    frames = {(r.run, int(r.rollout), int(r.step)): r.frame for r in states.itertuples()}
    for (run, k) in sorted({(r, int(k)) for r, k in zip(states.run, states.rollout)}):
        for e in WINDOW_ENDS:
            keys = [(run, k, e - 60 + 20 * i) for i in range(4)]
            if all(key in frames for key in keys):
                yield f"{run}_r{k:02d}_e{e:03d}", [str(out / "frames" / frames[key]) for key in keys]


def call(job):
    wid, variant, group, images = job
    items = questions[group]
    prompt = COMMON[variant] + "Items: " + " | ".join(items)
    cmd = [str(base / "llama" / exe), "-m", str(base / "Qwen3VL-4B-Instruct-Q4_K_M.gguf"),
           "--mmproj", str(base / "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"),
           "-ngl", "99", "-t", "2", "-c", "4096", "-n", "128" if variant == "evidence" else "64",
           "--temp", "0", "--no-warmup", "-p", prompt]
    for image in images:
        cmd += ["--image", image]
    env = {**os.environ, "LD_LIBRARY_PATH": f"{base / 'llama'}:" + os.environ.get("LD_LIBRARY_PATH", "")}
    start, scores, error = time.monotonic(), None, None
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=180, env=env)
        raw = proc.stdout.decode(errors="replace")
        found = re.findall(r"\[\s*[0-9.]+(?:\s*,\s*[0-9.]+)*\s*\]", raw)
        if not found:
            error = (f"rc={proc.returncode} no array: {raw[-150:]} | stderr: "
                     f"{proc.stderr.decode(errors='replace')[-300:]}")
        else:
            scores = json.loads(found[-1])
            if len(scores) != len(items) or not all(0 <= x <= 1 for x in scores):
                error, scores = f"bad array {scores}", None
    except Exception as exc:  # keep going; failures are counted in the analysis
        error = repr(exc)[:200]
    return dict(window=wid, variant=variant, group=group, scores=scores,
                total=sum(scores) / len(scores) if scores else None,
                seconds=round(time.monotonic() - start, 2), error=error)


states = pd.read_csv(out / "states.csv")
results = out / "results.jsonl"
finished = set()
if results.exists():
    kept = [json.loads(line) for line in results.open()]
    kept = [r for r in kept if r["scores"] is not None]  # failed calls are dropped and retried
    with results.open("w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    finished = {(r["window"], r["variant"], r["group"]) for r in kept}
wins = list(windows(states))
random.Random(0).shuffle(wins)  # so --limit gives a mix of situations
if args.limit:
    wins = wins[:args.limit]
jobs = [(w, v, g, imgs) for w, imgs in wins for v in COMMON for g in questions
        if (w, v, g) not in finished]
print(f"{len(wins)} windows, {len(jobs)} calls to run ({len(finished)} already done)", flush=True)
t0 = time.monotonic()
with ThreadPoolExecutor(args.workers) as ex, results.open("a") as f:
    for i, row in enumerate(ex.map(call, jobs), 1):
        f.write(json.dumps(row) + "\n")
        f.flush()
        if i % 25 == 0 or i == len(jobs):
            print(f"{i}/{len(jobs)}  {time.monotonic() - t0:.0f}s", flush=True)
