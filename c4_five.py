"""Five Panda simulators with Haiku graders and one SAC learner, for C4 (or C3), on Windows or Linux.

Same pipeline as c3_five.py: rag_three prompts, five environments seeded seed..seed+4, one replay
buffer, scores applied before each update batch, 50k-step resume checkpoints. Differences:
  * runs on Linux (Colab) as well as Windows, CPU or CUDA learner (--device)
  * --group C4 uses the binary goal prompt
  * --stop-at N trains to the checkpoint at step N, then evaluates that model (50 episodes) and
    exits. Running again with a larger --stop-at resumes from the newest checkpoint.
The configuration excludes device and torch build, so a run can continue on another machine.

    python c4_five.py --seed S --cli PATH --folder OUT --store CKPT --stop-at 500000
    python c4_five.py --seed S --folder OUT --store CKPT --test      # fake scores, no Claude calls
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


class Worker(DirectRagStream):
    def drain(self):
        assert list(self.jobs)==list(range((self.applied//100+1)*100,self.t+1,100))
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


def make_worker(idx,seed,store,group,cli):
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
    env=Worker(make_env(seed+idx,"C1"),ThreadPoolExecutor(max_workers=1),score)
    if group=="C3":
        env.camera=FRONT
    env.idx=idx
    return env


class FiveEnvs(SubprocVecEnv):
    def __init__(self,seed,store,group,cli):
        self.t=self.applied=0
        self.test=cli is None
        self.group=group
        super().__init__([partial(make_worker,i,seed,store,group,cli) for i in range(N)],start_method="spawn")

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
            assert last==end and len(rows)==end//100-start//100
            for step,value,calls,first in rows:
                assert start<step<=end and step%100==0 and low<=value<=high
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
                np.testing.assert_allclose(rb.rewards[i%rb.buffer_size],fake if (i+1)%100==0 else np.zeros(N),atol=1e-6)
        self.applied=self.t
        return metrics


def train(seed,group,folder,store,cli,device,stop):
    test=cli is None
    torch.set_num_threads(1)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable in {torch.__version__}")
    assert stop==cfg.STEPS or (stop%CHECK==0 and 0<stop<cfg.STEPS) or test
    sac=dict(cfg.SAC,device=device,train_freq=cfg.COLLECT//N)
    if test:
        sac["buffer_size"]=5000
    config=dict(settings(group),**(dict(C3_REWARD,camera=FRONT_RECORD) if group=="C3" else {}),seed=seed,env_seeds=list(range(seed,seed+N)),environments=N,
                policies=1,graders=N,model=MODEL,interval_per_env=100,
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
    vec=FiveEnvs(seed,store,group,cli)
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
            assert state["queries"]==N*(target//N//100)
            if update:
                save_losses(folder,state)
            if target%CHECK==0 or (test and target==2500):
                snapshot(model,vec,state,store)
                if test:
                    model,state=restore(store/"resume_0.zip",vec,seed,group=group,device=device)
            state["steps_per_env"]=target//N
            state["scores_per_env"]=target//N//100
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
    parser.add_argument("--stop-at",type=int,default=cfg.STEPS)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cli")
    mode.add_argument("--test",action="store_true")
    args=parser.parse_args()
    for d in (args.folder,args.store): d.mkdir(parents=True,exist_ok=True)
    held=lock(args.store/"learner.lock")
    train(args.seed,args.group,args.folder,args.store,args.cli,args.device,args.stop_at)
