"""On-demand four-job run, never refill from the original ten-seed queue."""
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from c3_queue import CLI, HERE, STORE, done

JOBS = (("C3",0),("C3",1),("C4",0),("C5",0))
ROOT = HERE / "outputs" / "mixed_rag6"
OPTIMIZED = "--optimized" in sys.argv[1:]
THREE = "--three" in sys.argv[1:]
if THREE:
    if OPTIMIZED:
        raise ValueError("Choose one protocol")
    sys.argv.remove("--three")
    JOBS = (("C3",0),("C4",0),("C3",1),("C4",1))
    ROOT = HERE/"outputs"/"rag_three"
if OPTIMIZED:
    sys.argv.remove("--optimized")
    JOBS = (("C5",0),("C5",1),("C3",0),("C4",0))
    ROOT = HERE/"outputs"/"rag6_opt"/"train"
    VERSIONS = json.loads((ROOT.parent/"selection.json").read_text(encoding="utf8"))["versions"]
    if VERSIONS.get("C5")!="v2" or any(VERSIONS[g] not in ("r1","r2","r3","r4","v2") for g in ("C3","C4")):
        raise ValueError("Invalid optimized protocol")


def protocol(group):
    if THREE:
        return "rag_three"
    return "rag6_"+VERSIONS[group] if OPTIMIZED else "rag6"


def paths(group,seed):
    assert (group,seed) in JOBS
    name = f"seed_{seed}"
    if THREE:
        return ROOT/group/name, STORE.parent/f"{group}_Haiku"/"rag_three"/name
    if OPTIMIZED:
        return ROOT/group/name, STORE.parent/f"{group}_Haiku"/"rag6_opt"/protocol(group)/name
    if group=="C4":
        return HERE/"outputs"/"C4_goal_rag6"/name, STORE.parent/"C4_Haiku"/"goal_rag6"/name
    return (HERE/"outputs"/f"{group}_full_rag6"/name,
            STORE.parent/f"{group}_Haiku"/"rag6"/name)


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def supervise():
    if not CLI.is_file():
        raise FileNotFoundError(CLI)
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[key]="1"
    os.environ["MPLBACKEND"]="Agg"
    os.environ["PYTHONUTF8"]="1"
    for g,s in JOBS:
        folder,store=paths(g,s)
        if not (OPTIMIZED or THREE) and g=="C3" and not any(store.glob("resume_*.zip")):
            raise RuntimeError(f"Missing C3 checkpoint for seed {s}")
        if not (OPTIMIZED or THREE) and g=="C3":
            for name in ("training_loss.csv","progress.json"):
                backup=ROOT/f"before_resume_{g}_{s}_{name}"
                if (folder/name).exists() and not backup.exists():
                    shutil.copyfile(folder/name,backup)
    active={}
    state={f"{g}_{s}":dict(status="pending",attempts=0) for g,s in JOBS}
    start=stamp()
    while True:
        for g,s in JOBS:
            key=f"{g}_{s}"
            row=state[key]
            folder,store=paths(g,s)
            if key in active:
                rc=active[key].poll()
                if rc is None:
                    continue
                del active[key]
                row.update(last_exit=rc,pid=None)
                row["status"]="failed" if row["attempts"]>=3 else "pending"
                row["retry_after"]=time.time()+60
            if done(folder.parent,s):
                row["status"]="finished"
            if row["status"]!="pending" or time.time()<row.get("retry_after",0):
                continue
            folder.mkdir(parents=True,exist_ok=True)
            args=[sys.executable,"-B","-X","utf8","-u",str(Path(__file__).resolve()),"--worker",g,str(s)]
            if OPTIMIZED:
                args.append("--optimized")
            if THREE:
                args.append("--three")
            with (folder/"console.log").open("ab") as f:
                f.write(f"\n{stamp()} starting {key} {protocol(g)}\n".encode())
                f.flush()
                active[key]=subprocess.Popen(args,cwd=HERE,stdout=f,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            row.update(status="running",pid=active[key].pid,attempts=row["attempts"]+1,launched=stamp())
        tmp=ROOT/"queue.tmp"
        tmp.write_text(json.dumps(dict(started=start,at=stamp(),pid=os.getpid(),protocol=VERSIONS if OPTIMIZED else protocol("C3"),jobs=state),
                                 indent=2),encoding="utf8")
        tmp.replace(ROOT/"queue.json")
        if not active and all(r["status"] in ("finished","failed") for r in state.values()):
            return int(any(r["status"]=="failed" for r in state.values()))
        time.sleep(10)


if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[1]=="--worker":
        group,seed=sys.argv[2],int(sys.argv[3])
        folder,store=paths(group,seed)
        from c3_full import run
        run(seed,folder,store,str(CLI),protocol(group),group,require_resume=not (OPTIMIZED or THREE) and group=="C3")
    elif sys.argv[1:]==["--start"]:
        ROOT.mkdir(parents=True,exist_ok=True)
        STORE.mkdir(parents=True,exist_ok=True)
        with (ROOT/"supervisor.log").open("a",encoding="utf8",buffering=1) as log:
            sys.stdout=sys.stderr=log
            try:
                with (STORE/"queue.lock").open("a+b") as lock:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                    print(stamp(),"Starting",JOBS)
                    sys.exit(supervise())
            except Exception:
                traceback.print_exc()
                sys.exit(1)
    else:
        print("No jobs started.",JOBS)
