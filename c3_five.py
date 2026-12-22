"""Five independent Panda simulators and Haiku graders, one SAC learner.

--stop-at N (a multiple of 50,000 total steps) ends the session right after the step-N checkpoint and
keeps a copy, checkpoint_<N>.zip, that rotation never overwrites. Run --start again, with a larger
--stop-at or none, to resume from the newest checkpoint. The setting is not part of the configuration.

--switch-camera resumes a run whose saved configuration differs from the current one only in the grader
camera and its demonstration images (seed 195546116: oblique to 500k, then front). The old configuration is
kept as config_before_<step>.json and the switch is recorded in camera_switch.json, in both folders.
"""
import os, sys, json, argparse, msvcrt, shutil
from zipfile import ZipFile
from pathlib import Path
from functools import partial
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
os.environ.setdefault("MPLBACKEND","Agg")
os.environ.setdefault("NUMBA_CACHE_DIR",str(HERE/"outputs/cache"))
# The CUDA torch build sits next to the venv. Check there first: a venv made inside a packaged
# app's AppData view is reached by its real Packages\...\LocalCache path from everywhere else.
CUDA=next((str(p) for p in (Path(sys.prefix).parent/"torch271cu126",
                             Path(os.environ["LOCALAPPDATA"])/"RubricRobotRL"/"torch271cu126") if p.is_dir()),
          str(Path(os.environ["LOCALAPPDATA"])/"RubricRobotRL"/"torch271cu126"))
# Child processes only simulate and grade. The learner is the sole GPU owner.
if CUDA in sys.path:
    sys.path.remove(CUDA)
if __name__=="__main__" and "--cpu-test" not in sys.argv:
    sys.path.insert(0,CUDA)

from c3_full import (DirectRagStream,create_scorer,make_env,LiftSAC,cfg,torch,np,
                     advance,next_step,restore,snapshot,save_json,save_losses,stamp,
                     evaluate,clock,CHECK,MODEL,C3_REWARD,c3_reward,FRONT,FRONT_RECORD)
from c3_queue import CLI,STORE
from image_rag.three.front import settings
from stable_baselines3.common.vec_env import SubprocVecEnv
N=5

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

def make_worker(idx,seed,store,test):
    torch.set_num_threads(1)
    cfg.ENV=dict(cfg.ENV,has_offscreen_renderer=True)
    if test:
        def score(t,origin,frames):
            assert len(frames)==3
            s=[(idx-2)/2,0,0]
            return dict(score=c3_reward(s),attempts=[],scores=s)
    else:
        folder=store/f"env_{idx}"
        folder.mkdir(parents=True,exist_ok=True)
        score=create_scorer(str(CLI),folder,"rag_three","C3")
    env=Worker(make_env(seed+idx,"C1"),ThreadPoolExecutor(max_workers=1),score)
    env.camera=FRONT
    env.idx=idx
    return env

class FiveEnvs(SubprocVecEnv):
    def __init__(self,seed,store,test):
        self.t=self.applied=0
        self.test=test
        super().__init__([partial(make_worker,i,seed,store,test) for i in range(N)],start_method="spawn")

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
        low,high=C3_REWARD["reward_range"]
        for idx,last,rows in batches:
            assert last==end and len(rows)==end//100-start//100
            for step,value,calls,reach in rows:
                assert start<step<=end and step%100==0 and low<=value<=high
                rb.rewards[(step-1)%rb.buffer_size,idx]=value
                metrics["queries"]+=1
                metrics["calls"]+=calls
                metrics["nonzero"]+=int(value!=0)
                key=f"env_{idx}_nonzero_reach"
                metrics[key]=metrics.get(key,0)+int(reach!=0)
        if self.test:
            fake=np.array([c3_reward([(i-2)/2,0,0]) for i in range(N)])
            for i in range(start,end):
                np.testing.assert_allclose(rb.rewards[i%rb.buffer_size],fake if (i+1)%100==0 else np.zeros(N),atol=1e-6)
        self.applied=self.t
        return metrics

SWITCHABLE={"camera","reference_sha256"}

def newest_resume(store):
    return sorted(store.glob("resume_*.zip"),key=lambda p:p.stat().st_mtime,reverse=True)

def accept_config(paths,config,switch_at=None):
    """Write config to each path; refuse a different saved config unless it is a recorded camera switch."""
    for path in paths:
        if path.exists():
            old=json.loads(path.read_text())
            if old!=config:
                changed=sorted(k for k in old.keys()|config.keys() if old.get(k)!=config.get(k))
                if switch_at is None or not set(changed)<=SWITCHABLE or path.with_name("camera_switch.json").exists():
                    raise RuntimeError(f"Configuration mismatch: {changed}")
                save_json(path.with_name(f"config_before_{switch_at:07}.json"),old)
                save_json(path.with_name("camera_switch.json"),dict(at_steps=switch_at,switched=stamp(),
                          before={k:old.get(k) for k in changed},after={k:config.get(k) for k in changed}))
        save_json(path,config)

def train(seed,folder,store,test,cpu,stop_at=None,switch=False):
    stop_at=stop_at or cfg.STEPS
    torch.set_num_threads(1)
    device="cpu" if cpu else "cuda:0"
    if not cpu:
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA required. Found {torch.__version__}")
        print(stamp(),torch.__version__,torch.cuda.get_device_name(0),flush=True)
    if not test:
        assert not cpu and CLI.is_file()
    sac=dict(cfg.SAC,device=device,train_freq=cfg.COLLECT//N)
    if test:
        sac["buffer_size"]=5000
    config=dict(settings("C3"),**C3_REWARD,camera=FRONT_RECORD,seed=seed,env_seeds=list(range(seed,seed+N)),environments=N,
                policies=1,graders=N,model=MODEL,interval_per_env=100,torch_version=str(torch.__version__),
                total_steps=cfg.STEPS,warmup=cfg.WARMUP,collect=cfg.COLLECT,updates=cfg.UPDATES,
                critic_lr=cfg.CRITIC_LR,sac=sac,env=dict(cfg.ENV,has_offscreen_renderer=True),
                eval_seed=cfg.EVAL_SEED,episodes=cfg.ROLLOUTS,test=test)
    switch_at=None
    if switch:
        with ZipFile(newest_resume(store)[0]) as z:
            switch_at=json.loads(z.read("state.json"))["steps"]
    accept_config((folder/"config.json",store/"config.json"),config,switch_at)
    if (folder/"result.json").exists():
        return
    start=clock()
    vec=FiveEnvs(seed,store,test)
    try:
        state=dict(group="C3",seed=seed,started=stamp())
        files=newest_resume(store)
        if files and not test:
            for checkpoint in files:
                try:
                    model,state=restore(checkpoint,vec,seed,device=device)
                    print(stamp(),"Resumed",checkpoint,vec.t,flush=True)
                    break
                except Exception as err:
                    print(stamp(),"Cannot restore",checkpoint,repr(err),flush=True)
            else:
                raise RuntimeError("No valid snapshot")
        else:
            model=LiftSAC(env=vec,seed=seed,**sac)
        if switch_at is not None and vec.t!=switch_at:
            raise RuntimeError(f"Camera switch recorded at {switch_at} but resumed at {vec.t}")
        assert model.n_envs==5 and str(model.device)==device
        assert all(str(p.device)==device for p in model.policy.parameters())
        workers=[p.pid for p in vec.processes]
        save_json(folder/"processes.json",dict(learner=os.getpid(),workers=workers,started=stamp(),
                  policy_device=device,device_name="CPU" if cpu else torch.cuda.get_device_name(0)))
        print(stamp(),"worker PIDs",workers,"learner",os.getpid(),device,flush=True)
        save_losses(folder,state)
        while vec.t<stop_at:
            target,update=next_step(vec.t,stop_at)
            if test and vec.t==0: target=2500
            cycle=clock()
            advance(vec,model,target,update,state)
            assert state["queries"]==N*(target//N//100)
            if update:
                save_losses(folder,state)
                for name,net in (("actor",model.actor),("critic",model.critic)):
                    grad=[p.grad for p in net.parameters() if p.grad is not None]
                    assert grad and all(str(g.device)==device for g in grad)
                    state[name+"_grad_device"]=str(grad[0].device)
                assert model.log_ent_coef.grad is not None and str(model.log_ent_coef.grad.device)==device
                state["entropy_grad_device"]=str(model.log_ent_coef.grad.device)
            if target%CHECK==0 or (test and target==2500):
                snapshot(model,vec,state,store)
                if test:
                    model,state=restore(store/f"resume_{target//CHECK%2}.zip",vec,seed,device=device)
            state["steps_per_env"]=target//N
            state["scores_per_env"]=target//N//100
            state["session_wall_s"]=round(clock()-start,2)
            state["last_batch_s"]=round(clock()-cycle,2)
            if state["updates"]:
                state["mean_s_per_1000_updates"]=round(1000*state["gradient_s"]/state["updates"],3)
            save_json(folder/"progress.json",dict(state,at=stamp()))
            print(stamp(),target,state["queries"],state["updates"],"gradient_s",state.get("gradient_s"),flush=True)
            if test and update and stop_at==cfg.STEPS:
                print("PASS: 5 workers, one buffer, reset, checkpoint, gradients",flush=True)
                return
        if vec.t<cfg.STEPS:
            # snapshot() has just written this step's resume file. Keep a copy outside the rotation.
            keep=store/f"checkpoint_{vec.t:07}.zip"
            shutil.copy2(store/f"resume_{vec.t//CHECK%2}.zip",keep)
            save_json(folder/f"stopped_{vec.t:07}.json",dict(state,checkpoint=str(keep),stopped=stamp()))
            print(stamp(),"STOPPED at",vec.t,"checkpoint",keep,flush=True)
            return
        assert model._n_updates==500000 and state["queries"]==12530
        model.save(folder/"model.zip")
    finally:
        vec.close()
    rate,ret=evaluate(model,folder,cfg.ROLLOUTS,"C1")
    save_json(folder/"result.json",dict(state,success_rate=rate,mean_return=ret,
              episodes=cfg.ROLLOUTS,eval_seed=cfg.EVAL_SEED,finished=stamp()))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start",action="store_true")
    mode.add_argument("--cpu-test",action="store_true")
    mode.add_argument("--gpu-test",action="store_true")
    parser.add_argument("--switch-camera",action="store_true",
                        help="resume a run saved with another grader camera (see the module docstring)")
    parser.add_argument("--stop-at",type=int,default=cfg.STEPS,
                        help="total steps at which to save a kept checkpoint and stop (multiple of 50000)")
    args=parser.parse_args()
    if not (args.stop_at==cfg.STEPS or (0<args.stop_at<cfg.STEPS and args.stop_at%CHECK==0)):
        parser.error(f"--stop-at must be a multiple of {CHECK} below {cfg.STEPS}, or {cfg.STEPS}")
    tag="train" if args.start else ("test_cpu" if args.cpu_test else "test_gpu")
    folder=HERE/"outputs"/"c3_five"/tag/f"seed_{args.seed}"
    store=STORE/"c3_five"/tag/f"seed_{args.seed}" if args.start else folder/"local"
    for d in (folder,store): d.mkdir(parents=True,exist_ok=True)
    with (store/"learner.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        train(args.seed,folder,store,not args.start,args.cpu_test,args.stop_at,args.switch_camera)
