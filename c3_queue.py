"""Local C3 queue. Dry run unless --start is explicitly requested."""
import argparse
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from datetime import datetime

HERE = Path(__file__).resolve().parent
C2 = HERE.parent/"Lift_SAC_10seeds"/"results"
STORE = Path.home()/"PandaLiftLocal"/"C3_Haiku"
CLI = Path(tempfile.gettempdir())/"rl-c3-claude-cli/node_modules/@anthropic-ai/claude-code-win32-x64/claude.exe"
SEEDS = list(range(10))


def done(root, seed):
    path = root/f"seed_{seed}"/"result.json"
    if not path.exists():
        return False
    result = json.loads(path.read_text(encoding="utf8"))
    return all(result.get(k)==v for k,v in dict(seed=seed,steps=1253300,updates=500000,
            episodes=50,eval_seed=20001).items()) and 0<=result.get("success_rate",-1)<=1


def status(root):
    return dict(waiting_for_C2=[s for s in range(4) if not done(C2,s)],
                pending_C3=[s for s in SEEDS if not done(root,s)],
                steps_per_seed=1253300,train_processes=4,vlm_workers_per_process=2,
                cli_found=CLI.is_file())


def supervise(root, store, protocol):
    env=os.environ.copy()
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","MKL_NUM_THREADS"):
        env[key]="1"
    env["MPLBACKEND"]="Agg"
    env["PYTHONUTF8"]="1"
    while status(root)["waiting_for_C2"]:
        time.sleep(60)
    pending=status(root)["pending_C3"]
    active={}
    attempts={s:0 for s in pending}
    failed=[]
    while pending or active:
        for seed, worker in list(active.items()):
            if worker.poll() is None:
                continue
            del active[seed]
            if not done(root,seed):
                if attempts[seed]<3:
                    pending.append(seed)
                else:
                    failed.append(seed)
        if pending and len(active)<4:
            seed=pending.pop(0)
            folder=root/f"seed_{seed}"
            folder.mkdir(exist_ok=True)
            args=[sys.executable,"-X","utf8","-u",str(HERE/"c3_full.py"),str(seed),
                  str(folder),str(store/f"seed_{seed}"),str(CLI),protocol]
            with (folder/"console.log").open("ab") as log:
                active[seed]=subprocess.Popen(args,env=env,cwd=HERE,stdout=log,stderr=subprocess.STDOUT,
                       creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            attempts[seed]+=1
        state=dict(at=datetime.now().isoformat(timespec="seconds"),protocol=protocol,
                   pids={s:p.pid for s,p in active.items()},pending=pending,failed=failed,attempts=attempts)
        tmp=root/"queue.tmp"
        tmp.write_text(json.dumps(state,indent=2),encoding="utf8")
        tmp.replace(root/"queue.json")
        if active:
            time.sleep(10)
    return int(bool(failed))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start",action="store_true")
    parser.add_argument("--protocol",choices=["english4","rag6"],required=True)
    args=parser.parse_args()
    root=HERE/"outputs"/("C3_full_"+args.protocol)
    print(status(root),flush=True)
    if not args.start:
        return 0
    if not CLI.is_file():
        raise FileNotFoundError(CLI)
    STORE.mkdir(parents=True,exist_ok=True)
    root.mkdir(parents=True,exist_ok=True)
    with (STORE/"queue.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        return supervise(root,STORE/args.protocol,args.protocol)


if __name__=="__main__":
    sys.exit(main())
