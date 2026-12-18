"""Check shared resets and aggregate completed runs, weighting seeds equally."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

root = Path(__file__).resolve().parent / "outputs" / "baselines_10k"
rows, keys = [], None
for result in sorted(root.glob("*/result.json")):
    run = json.loads(result.read_text())
    with result.with_name("rollouts.csv").open() as f:
        episodes = list(csv.DictReader(f))
    starts = [e["initial_obs_hash"] for e in episodes]
    assert len(starts) == len(set(starts)) == 10
    if keys is None:
        keys = starts
    assert keys == starts, result
    assert mean(int(e["success"]) for e in episodes) == run["success_rate"]
    rows.append(run)
if rows:
    with (root / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
for group in ("C1", "C2"):
    scores = [r["success_rate"] for r in rows if r["group"] == group]
    if scores:
        print(group, len(scores), "seeds, mean:", mean(scores),
              "SD:", stdev(scores) if len(scores) > 1 else "N/A")
print(len(rows), "of 20 models evaluated")
