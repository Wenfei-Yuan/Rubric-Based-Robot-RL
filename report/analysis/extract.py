"""Collect training logs from the original experiment folders into report/data."""
import csv, json, sqlite3, statistics as st
from pathlib import Path
R = Path(__file__).resolve().parents[2]; D = R/"report/data"
STORE = Path.home()/"PandaLiftLocal/C3_Haiku/c3_five/train"
def dump(name, head, rows):
    with (D/name).open("w", newline="") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
base = []
for g, root in (("C1", R/"results/C1"), ("C2", R/"results/C2")):
    for s in range(10):
        res = json.loads((root/f"seed_{s}/result.json").read_text())
        assert (res["steps"], res["updates"]) == (1253300, 500000)
        with (root/f"seed_{s}/train.monitor.csv").open() as f:
            ep = list(csv.DictReader(l for l in f if l[0] != "#"))
        assert len(ep) == 2506 and {e["l"] for e in ep} == {"500"}
        base += [(g, s, 500*(i+1), e["r"], int(e["lifted"] == "True")) for i, e in enumerate(ep)]
dump("baseline_training.csv", ["group", "seed", "steps", "return", "lifted_4cm"], base)
scores, cost = [], []
for s in (195546116, 871736222):
    sec, usd, calls = [], 0, 0
    for e in range(5):
        with sqlite3.connect((STORE/f"seed_{s}/env_{e}/scores.sqlite").as_uri()+"?mode=ro", uri=True) as c:
            for t, raw in c.execute("select t,record from calls where t<=250660 order by t"):
                j = json.loads(raw); a, b, k = j["scores"]
                r = 100 if k else 10*a+40*b
                assert abs(r-j["score"]) < 1e-6
                scores.append((s, e, t, a, b, k, r))
                for x in j["attempts"]:
                    sec.append(x["seconds"]); usd += x.get("usd") or 0; calls += 1
    cost.append((s, len(sec), round(st.median(sec), 2), round(st.quantiles(sec, n=20)[-1], 2), round(usd, 2)))
for s, p in ((0, "scores.csv"), (5, "seed_5/scores.csv"), (10, "seed_10/scores.csv")):
    for r in csv.DictReader((R/"results/C3"/p).read_text(encoding="utf-8-sig").splitlines()):
        scores.append((s, r["env"], r["env_step"], r["reaching"], r["grasping"], r["success"], r["reward"]))
dump("c3_scores.csv", ["seed", "env", "env_step", "reaching", "grasping", "success", "reward"], scores)
dump("grader_cost.csv", ["seed", "calls", "median_seconds", "p95_seconds", "cli_reported_usd_equivalent"], cost)
for s in (195546116, 871736222, 0, 5, 10): print(s, sum(x[0] == s for x in scores))
print(cost)
# Grader accuracy for reaching and grasping, final 1.0M steps
q = list(csv.DictReader((R/"outputs/c3_five/audit_195546116_871736222/queries.csv").open()))
last, conf, d_g, out = {}, {}, {}, []
for r in q:
    k = (r["seed"], r["env"]); d = float(r["eef_cube_cm"])
    if int(r["episode_step"]) > 100:
        delta = last[k]-d; v = float(r["reaching"])
        truth = 0 if abs(delta) < 1 else (1 if delta > 0 else -1)
        key = (r["seed"], truth, (v > 0)-(v < 0)); conf[key] = conf.get(key, 0)+1
    last[k] = d
    d_g.setdefault((r["seed"], r["grasping"], r["vlm_success"]), []).append(d)
dump("reaching_confusion.csv", ["seed", "true_direction_1cm", "grader_direction", "n"], [(*k, v) for k, v in sorted(conf.items())])
for k, v in sorted(conf.items()): print(k, v)
for k, v in sorted(d_g.items()): v.sort(); print("grasp,success", k, len(v), "median dist", v[len(v)//2], "within 3cm", sum(x < 3 for x in v)/len(v), "min", v[0])
dump("grasp_distance.csv", ["seed", "judged_grasp", "judged_success", "n", "median_cm", "share_within_3cm"],
     [(*k, len(v), v[len(v)//2], round(sum(x < 3 for x in v)/len(v), 4)) for k, v in sorted(d_g.items())])
