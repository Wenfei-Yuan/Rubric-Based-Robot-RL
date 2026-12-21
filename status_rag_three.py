"""Read-only status for the four rag_three workers, including pre-update calls."""
import json
import sqlite3
from pathlib import Path
from c3_queue import HERE, STORE

ROOT=HERE/"outputs"/"rag_three"

def read_scores(path):
    if not path.exists():
        return {}
    with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True,timeout=10) as db:
        return {t:json.loads(j) for t,j in db.execute("SELECT t,record FROM calls ORDER BY t DESC LIMIT 100")}

def main():
    queue=json.loads((ROOT/"queue.json").read_text())
    print("Queue",queue["at"],"started",queue["started"])
    for key,job in queue["jobs"].items():
        group,seed=key.split("_")
        folder=ROOT/group/f"seed_{seed}"
        scorepath=STORE.parent/f"{group}_Haiku"/"rag_three"/folder.name/"scores.sqlite"
        rows=read_scores(scorepath)
        valid={t:r for t,r in rows.items() if "score" in r}
        progress=folder/"progress.json"
        state=json.loads(progress.read_text()) if progress.exists() else {}
        print(key,job["status"],"latest scored step",max(valid,default=0),
              "applied through",state.get("steps",0),"updates",state.get("updates",0),
              "recent nonzero",sum(j["score"]!=0 for j in valid.values()),"/",len(valid))
        if rows and max(rows) not in valid:
            print("Pending/error",rows[max(rows)]["attempts"][-1]["raw"][:140])

if __name__=="__main__":
    main()
