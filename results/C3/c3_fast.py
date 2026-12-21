"""C3/C4 with Haiku scoring every 20 steps and a 10-step frame spacing (t-20, t-10, t).

Copy of c4_five.py with the scoring interval and frame spacing made parameters. Everything else
(five environments, one SAC learner, replay-buffer relabeling, checkpoints, resume) is unchanged.
A stopped run can be extended: run the same command again with a larger --stop-at.

    python c3_fast.py --group C3 --seed S --cli PATH --folder OUT --store CKPT --stop-at 125000
    python c3_fast.py --group C3 --seed S --folder OUT --store CKPT --test     # fake scores, no Claude calls
"""
import argparse, json, os, sys
from pathlib import Path
from functools import partial
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
os.environ.setdefault("MPLBACKEND","Agg")
os.environ.setdefault("NUMBA_CACHE_DIR",str(HERE/"outputs/cache"))
os.environ.setdefault("LOCALAPPDATA",str(HERE))  # vlm_check reads it at import; absent on Linux

from c3_full import (DirectRagStream,create_scorer,make_env,LiftSAC,cfg,torch,np,
                     advance,next_step,restore,snapshot,save_json,save_losses,stamp,
                     evaluate,clock,CHECK,MODEL,C3_REWARD,c3_reward,FRONT,FRONT_RECORD)
from image_rag.three.score import settings
from stable_baselines3.common.vec_env import SubprocVecEnv
N=5
INTERVAL=20          # score every INTERVAL steps of each environment
SPACING=INTERVAL//2  # frames at t-INTERVAL, t-SPACING, t
assert cfg.HORIZON%INTERVAL==0 and INTERVAL%2==0


class FastStream(DirectRagStream):
    """DirectRagStream with a configurable scoring interval and frame spacing."""
    def step(self,action):
        obs,_,done,timeout,info=self.env.step(action)
        self.t+=1
        assert not done and timeout==(self.t%cfg.HORIZON==0)
        if self.t%SPACING==0:
            self.frames.append(self.frame())
        if self.t%INTERVAL==0:
            if len(self.jobs)>=4:
                self.jobs[self.t-3*INTERVAL].result()
            assert len(self.frames)==3
            self.jobs[self.t]=self.pool.submit(self.score,self.t,self.origin,self.frames)
            self.frames=self.frames[-1:]
        return obs,0.0,done,timeout,info

    def label(self,model):
        rb=model.replay_buffer
        assert self.t==model.num_timesteps and rb.pos==self.t%rb.buffer_size
        assert len(self.frames)==1 and list(self.jobs)==list(range(self.applied+INTERVAL,self.t+1,INTERVAL))
        start=clock()
        labels={k:v.result() for k,v in self.jobs.items()}
        wait=clock()-start
        indices=np.arange(self.applied,self.t)%rb.buffer_size
        assert not rb.rewards[indices,0].any()
        for t,job in labels.items():
            rb.rewards[(t-1)%rb.buffer_size,0]=job["score"]
        self.applied=self.t
        self.jobs.clear()
        return dict(wait_s=wait,queries=len(labels),
                    nonzero=sum(j["score"]!=0 for j in labels.values()),
                    calls=sum(len(j["attempts"]) for j in labels.values()),
                    api_usd=sum(a.get("usd") or 0 for j in labels.values() for a in j["attempts"]))


def lock(path):
    """Exclusive lock held for the life of the process. Returns the open file."""
    f=path.open("a+b")
    f.seek(0)
    if os.name=="nt":
        import msvcrt
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f




def lock(path):
    """Exclusive lock held for the life of the process. Returns the open file."""
    f=path.open("a+b")
    f.seek(0)
    if os.name=="nt":
        import msvcrt
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f


class Worker(FastStream):
    def drain(self):
        assert list(self.jobs)==list(range((self.applied//INTERVAL+1)*INTERVAL,self.t+1,INTERVAL))
        rows=[]
        for step,f in self.jobs.items():
            j=f.result()
            rows.append((step,j["score"],len(j["attempts"]),j["scores"][0]))
        self.jobs.clear()
        self.applied=self.t
        return self.idx,self.t,rows

    def checkpoint(self):
        assert self.env.env.timestep==0 and self.t==self.applied
        return self.before_reset

    def prepare_resume(self,states,rows):
        self.env.env.rng.bit_generator.state=states[self.idx]
        self.t=self.applied=rows

    def close(self):
        self.pool.shutdown(wait=True)
        self.env.close()


def make_worker(idx,seed,store,group,cli,graders):
    torch.set_num_threads(1)
    cfg.ENV=dict(cfg.ENV,has_offscreen_renderer=True)
    if cli is None:
        def score(t,origin,frames):
            assert len(frames)==3
            s=[(idx-2)/2,0,0]
            return dict(score=c3_reward(s) if group=="C3" else (idx-2)/6,attempts=[],scores=s)
    else:
        folder=store/f"env_{idx}"
        folder.mkdir(parents=True,exist_ok=True)
        score=create_scorer(cli,folder,"rag_three",group)
    env=Worker(make_env(seed+idx,"C1"),ThreadPoolExecutor(max_workers=graders),score)
    if group=="C3":
        env.camera=FRONT
    env.idx=idx
    return env


class FiveEnvs(SubprocVecEnv):
    def __init__(self,seed,store,group,cli,graders=1):
        self.t=self.applied=0
        self.test=cli is None
        self.group=group
        super().__init__([partial(make_worker,i,seed,store,group,cli,graders) for i in range(N)],start_method="spawn")

    @property
    def before_reset(self):
        return self.env_method("checkpoint")

    def label(self,model):
        self.t=model.num_timesteps
        rb=model.replay_buffer
        start,end=self.applied//N,self.t//N
        assert rb.pos==end%rb.buffer_size and end-start<=rb.buffer_size
        assert not rb.rewards[np.arange(start,end)%rb.buffer_size].any()
        begin=clock()
        batches=self.env_method("drain")
        metrics=dict(wait_s=clock()-begin,queries=0,calls=0,nonzero=0)
        assert [b[0] for b in batches]==list(range(N))
        low,high=C3_REWARD["reward_range"] if self.group=="C3" else (-1/3,1)
        for idx,last,rows in batches:
            assert last==end and len(rows)==end//INTERVAL-start//INTERVAL
            for step,value,calls,first in rows:
                assert start<step<=end and step%INTERVAL==0 and low<=value<=high
                rb.rewards[(step-1)%rb.buffer_size,idx]=value
                metrics["queries"]+=1
                metrics["calls"]+=calls
                metrics["nonzero"]+=int(value!=0)
                key=f"env_{idx}_nonzero_first_item"
                metrics[key]=metrics.get(key,0)+int(first!=0)
        if self.test:
            fake=(np.array([c3_reward([(i-2)/2,0,0]) for i in range(N)]) if self.group=="C3"
                  else (np.arange(N)-2)/6)
            for i in range(start,end):
                np.testing.assert_allclose(rb.rewards[i%rb.buffer_size],fake if (i+1)%INTERVAL==0 else np.zeros(N),atol=1e-6)
        self.applied=self.t
        return metrics


def train(seed,group,folder,store,cli,device,stop,graders=1):
    test=cli is None
    torch.set_num_threads(1)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable in {torch.__version__}")
    assert stop==cfg.STEPS or (stop%cfg.COLLECT==0 and 0<stop<cfg.STEPS) or test
    sac=dict(cfg.SAC,device=device,train_freq=cfg.COLLECT//N)
    if test:
        sac["buffer_size"]=5000
    config=dict(dict(settings(group),target_offsets=[-INTERVAL,-SPACING,0]),**(dict(C3_REWARD,camera=FRONT_RECORD) if group=="C3" else {}),seed=seed,env_seeds=list(range(seed,seed+N)),environments=N,
                policies=1,graders=N,model=MODEL,interval_per_env=INTERVAL,frame_spacing=SPACING,
                total_steps=cfg.STEPS,warmup=cfg.WARMUP,collect=cfg.COLLECT,updates=cfg.UPDATES,
                critic_lr=cfg.CRITIC_LR,sac={k:v for k,v in sac.items() if k!="device"},
                env=dict(cfg.ENV,has_offscreen_renderer=True),
                eval_seed=cfg.EVAL_SEED,episodes=cfg.ROLLOUTS,test=test)
    for path in (folder/"config.json",store/"config.json"):
        if path.exists() and json.loads(path.read_text())!=config:
            raise RuntimeError(f"Configuration mismatch with {path}")
        save_json(path,config)
    if (folder/"result.json").exists():
        print(stamp(),"already finished",flush=True)
        return
    start=clock()
    vec=FiveEnvs(seed,store,group,cli,graders)
    try:
        state=dict(group=group,seed=seed,started=stamp())
        files=sorted(store.glob("resume_*.zip"),key=lambda p:p.stat().st_mtime,reverse=True)
        if files and not test:
            for checkpoint in files:
                try:
                    model,state=restore(checkpoint,vec,seed,group=group,device=device)
                    print(stamp(),"Resumed",checkpoint,vec.t,flush=True)
                    break
                except Exception as err:
                    print(stamp(),"Cannot restore",checkpoint,repr(err),flush=True)
            else:
                raise RuntimeError("No valid snapshot")
        else:
            model=LiftSAC(env=vec,seed=seed,**sac)
        assert model.n_envs==N and str(model.device)==device
        save_json(folder/"processes.json",dict(learner=os.getpid(),workers=[p.pid for p in vec.processes],
                  started=stamp(),policy_device=device,torch_version=str(torch.__version__),
                  platform=sys.platform,stop_at=stop))
        print(stamp(),"group",group,"seed",seed,"device",device,"from",vec.t,"to",stop,flush=True)
        save_losses(folder,state)
        while vec.t<stop:
            target,update=next_step(vec.t,stop)
            if test and vec.t==0: target=2500
            cycle=clock()
            advance(vec,model,target,update,state)
            assert state["queries"]==N*(target//N//INTERVAL)
            if update:
                save_losses(folder,state)
            if target%CHECK==0 or (target==stop and stop<cfg.STEPS) or (test and target==2500):
                snapshot(model,vec,state,store)
                if test:
                    model,state=restore(store/"resume_0.zip",vec,seed,group=group,device=device)
            state["steps_per_env"]=target//N
            state["scores_per_env"]=target//N//INTERVAL
            state["session_wall_s"]=round(clock()-start,2)
            state["last_batch_s"]=round(clock()-cycle,2)
            if state.get("gradient_s") and state["updates"]:
                state["mean_s_per_1000_updates"]=round(1000*state["gradient_s"]/state["updates"],3)
            save_json(folder/"progress.json",dict(state,at=stamp()))
            print(stamp(),target,state["queries"],state["updates"],"wait_s",round(state.get("wait_s",0)),flush=True)
            if test and update:
                print("PASS: 5 workers, one buffer, checkpoint, restore, gradients",flush=True)
                return
        steps=vec.t
        if steps==cfg.STEPS:
            assert model._n_updates==500000
            model.save(folder/"model.zip")
    finally:
        vec.close()
    if steps==cfg.STEPS:
        rate,ret=evaluate(model,folder,cfg.ROLLOUTS,"C1")
        save_json(folder/"result.json",dict(state,success_rate=rate,mean_return=ret,
                  episodes=cfg.ROLLOUTS,eval_seed=cfg.EVAL_SEED,finished=stamp()))
        print(stamp(),"FINAL",rate,ret,flush=True)
    else:
        sub=folder/f"eval_{steps:07}"
        sub.mkdir(exist_ok=True)
        rate,ret=evaluate(model,sub,cfg.ROLLOUTS,"C1")
        save_json(folder/f"eval_{steps:07}.json",dict(state,success_rate=rate,mean_return=ret,
                  episodes=cfg.ROLLOUTS,eval_seed=cfg.EVAL_SEED,finished=stamp()))
        print(stamp(),"STOPPED at",steps,"success",rate,"return",ret,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--group",choices=("C3","C4"),default="C4")
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--store",type=Path,required=True)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--graders",type=int,default=1,help="Haiku calls in flight per environment")
    parser.add_argument("--stop-at",type=int,default=cfg.STEPS)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cli")
    mode.add_argument("--test",action="store_true")
    args=parser.parse_args()
    for d in (args.folder,args.store): d.mkdir(parents=True,exist_ok=True)
    held=lock(args.store/"learner.lock")
    train(args.seed,args.group,args.folder,args.store,args.cli,args.device,args.stop_at,args.graders)
