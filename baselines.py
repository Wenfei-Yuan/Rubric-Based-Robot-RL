"""Train one group of independent SAC policies. Default reward is C1 (sparse)."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

import experiment_config as cfg

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")


def train_seed(group, seed, root):
    folder = root / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "result.json").exists():
        from summarize_baselines import read_seed
        read_seed(folder, group, seed)
        return f"Verified existing {group} seed {seed}, skipping"
    print(f"Starting {group} seed {seed} ({cfg.STEPS:,} steps)", flush=True)
    with (folder / "console.log").open("w", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                from lift_sac import run
                run(seed, group, folder)
            except Exception:
                traceback.print_exc()
                raise
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    return f"Finished {group} seed {seed}, success {result['success_rate']:.1%}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=cfg.REWARD_SHAPING, default="C1")
    p.add_argument("--workers", type=int, default=1, help="Maximum number of simultaneous seeds")
    p.add_argument("--output", type=Path, default=cfg.OUTPUT, help="Parent of C1 and C2 folders")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true", help="Run seeds 0 through 9")
    mode.add_argument("--seeds", type=int, choices=cfg.SEEDS, nargs="+")
    mode.add_argument("--check", action="store_true", help="One epoch in a temporary directory")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    if args.check:
        from lift_sac import run
        with TemporaryDirectory() as tmp:
            run(100, args.group, Path(tmp), check=True)
        return
    seeds = args.seeds or cfg.SEEDS
    if len(set(seeds)) != len(seeds):
        p.error("Duplicate seeds are not allowed")
    root = args.output.resolve() / args.group
    print(f"{args.group} reward_shaping={cfg.REWARD_SHAPING[args.group]}, output {root}", flush=True)
    with ProcessPoolExecutor(max_workers=min(len(seeds), args.workers),
                             mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(train_seed, args.group, s, root) for s in seeds]
        for job in as_completed(jobs):
            print(job.result(), flush=True)
    if set(seeds) == set(cfg.SEEDS):
        from summarize_baselines import summarize
        summarize(root, args.group)


if __name__ == "__main__":
    main()
