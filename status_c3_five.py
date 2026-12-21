"""Show live training progress and recent per-environment Haiku response times."""
from pathlib import Path
from statistics import mean
import json,sqlite3,sys
from datetime import datetime, timedelta
from c3_queue import HERE,STORE
seed=int(sys.argv[1])
root=HERE/"outputs"/"c3_five"/"train"/f"seed_{seed}"
store=STORE/"c3_five"/"train"/root.name
def read(name):
    p=root/name
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else {}
cfg=read("config.json")
print(read("processes.json"))
p=read("progress.json")
if p:
    for key in ("steps","updates","queries","calls","steps_per_env","actor_grad_device",
                "critic_grad_device","entropy_grad_device","mean_s_per_1000_updates","wait_s","at"):
        print(key,p.get(key))
    if p["updates"]>=1000:
        seconds=p["train_s"]*(cfg["total_steps"]-p["steps"])/p["steps"]
        print("Approx training end from total throughput (before evaluation)",
              (datetime.fromisoformat(p["at"])+timedelta(seconds=seconds)).isoformat(timespec="minutes"))
for i in range(5):
    db=store/f"env_{i}"/"scores.sqlite"
    if not db.exists():
        print(i,"waiting for agent");continue
    with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as con:
        rows=[json.loads(j) for j, in con.execute("SELECT record FROM calls ORDER BY t DESC LIMIT 50")]
    valid=[r for r in rows if "score" in r]
    if valid:
        print("env",i,"latest scored",valid[0]["step"],"recent responses",len(valid),
              "nonzero reach",sum(j["scores"][0]!=0 for j in valid),
              "mean latency",round(mean(j["attempts"][-1]["seconds"] for j in valid),2))
    if rows and "score" not in rows[0]:
        print(i,rows[0]["attempts"][-1]["raw"][:180])
if read("result.json"):
    print("Final success rate",read("result.json")["success_rate"])
