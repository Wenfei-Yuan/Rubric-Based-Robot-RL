"""One Lift SAC seed for the baseline-compatible C3/C4/C5 queues."""
import csv
import hashlib
import io
import json
import os
import pickle
import random
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from image_rag import score as rag
from c3_train_10k import (LiftSAC, MODEL, PROMPT, Image, TrainFreq, TrainFrequencyUnit,
                          Wrapper, cfg, clock, make_env, np, scorer, stamp, torch)
from lift_sac import evaluate
from c3_direct import REWARD as C3_REWARD, reward as c3_reward
from lift_camera3 import FRONT, FRONT_RECORD

C4_GOAL = (rag.HERE/"C4"/"goal.txt").read_text(encoding="ascii").strip()
CHECK = 50000
FIELDS = ("observations","next_observations","actions","rewards","dones","timeouts")


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2),encoding="utf8")
    tmp.replace(path)


def next_step(t, total):
    update = cfg.WARMUP + (max(0,t-cfg.WARMUP)//cfg.COLLECT+1)*cfg.COLLECT
    target = min(total, (t//CHECK+1)*CHECK, cfg.WARMUP if t<cfg.WARMUP else update)
    return target, target==update


def reference_for(frames,group="C3"):
    paths=[io.BytesIO(f) for f in frames]
    for i,p in enumerate(paths):
        p.name=f"target{i}.png"
    try:
        _, ref=rag.retrieve(paths,"c3_training",False)
    except ValueError as error:
        if "Red cube not visible" not in str(error):
            raise
        # Occluded/out-of-view cube: keep the scene component of the same metric.
        def scene(p):
            with Image.open(p) as im:
                return np.asarray(im.convert("RGB").resize((96,72)),dtype=float)[:,20:76]
        targets=[scene(io.BytesIO(frames[i])) for i in (0,-1)]
        def dist(r):
            return sum(w*np.abs(a-scene(rag.HERE/"references"/name)).mean()
                       for w,a,name in zip((.25,.75),targets,r["images"]))
        ref=min(json.loads((rag.HERE/"library.json").read_text(encoding="utf8")),key=dist)
    if group == "C4":
        prompt = ("Images 1-2 are a retrieved teaching example in time order. "
                  "Images 3-6 are a separate target sequence in time order. "
                  "Use only the attached images. Do not use tools. "
                  "Teaching example only (1-2): " + ref["evidence"] + "\n\n" + C4_GOAL)
    else:
        shape="["+", ".join("xyzw"[:len(rag.ITEMS[group])])+"]"
        prompt=rag.prompt(group,ref)+f" Use only the attached images. Do not use tools. Return exactly {shape}, no markdown."
    assert prompt.isascii()
    return prompt,ref["id"],[(rag.HERE/"references"/name).read_bytes() for name in ref["images"]]


def create_scorer(cli, store, protocol, group="C3"):
    # Replaying after an interruption only reuses an identical, same-step request.
    db = store/"scores.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS calls(t INTEGER PRIMARY KEY, record TEXT)")

    def save(_, job):
        job["time"] = stamp()
        with sqlite3.connect(db,timeout=30) as conn:
            conn.execute("INSERT OR REPLACE INTO calls VALUES(?,?)",(job["step"],json.dumps(job)))

    direct=protocol=="rag_three"
    send = scorer(cli,save_call=save,group=group,
                  binary_goal=(group=="C4" and protocol in ("rag6","rag_three")),rag_three=direct)
    if protocol.startswith("rag6_"):
        from image_rag.optimized.score import reference_for as candidate
        version=protocol.split("_",1)[1]

    def score(t, origin, frames):
        with sqlite3.connect(db,timeout=30) as conn:
            row = conn.execute("SELECT record FROM calls WHERE t=?",(t,)).fetchone()
        if row:
            j = json.loads(row[0])
            if j.get("group","C3")==group and "score" in j and [i["sha256"] for i in j["images"]]==[hashlib.sha256(f).hexdigest() for f in frames]:
                if direct and group=="C3":
                    j["score"]=c3_reward(j["scores"])  # a cached call may predate the current C3 reward
                return j
        if direct:
            # C3 grades front-camera frames, so it retrieves front-camera demonstrations; C4 stays oblique.
            if group=="C3":
                from image_rag.three.front import reference_for as retrieve_three
            else:
                from image_rag.three.score import reference_for as retrieve_three
            ref=retrieve_three(frames,group)
        elif protocol.startswith("rag6_"):
            ref=candidate(frames,group,version)
        else:
            ref=reference_for(frames,group) if protocol=="rag6" else None
        for attempt in range(3):
            try:
                return send(t,origin,frames,ref)
            except (RuntimeError,TimeoutError,subprocess.TimeoutExpired) as err:
                with sqlite3.connect(db,timeout=30) as conn:
                    row = conn.execute("SELECT record FROM calls WHERE t=?",(t,)).fetchone()
                limits = json.loads(row[0])["attempts"][-1]["limits"] if row else []
                resets = [x.get("resetsAt") for x in limits if x.get("status")=="rejected"]
                if any(resets):
                    delay = max(60,max(filter(None,resets))-time.time()+60)
                    print(stamp(),"Quota pause seconds",round(delay),flush=True)
                    time.sleep(delay)
                elif attempt<2:
                    print(stamp(),"Retry",t,str(err),flush=True)
                    time.sleep(30*(attempt+1))
                else:
                    raise
        raise RuntimeError("Claude still unavailable")
    return score


class Stream(Wrapper):
    def __init__(self, env, pool, score):
        super().__init__(env)
        self.pool,self.score = pool,score
        self.t = self.applied = 0
        self.old = 0.
        self.frames,self.jobs = [],{}
        self.origin = clock()

    def reset(self, **kwargs):
        self.before_reset = self.env.env.rng.bit_generator.state
        return super().reset(**kwargs)

    def step(self, action):
        result = self.env.step(action)
        self.t += 1
        t = self.t
        assert not result[2] and result[3]==(t%cfg.HORIZON==0)
        if t%100 in (40,60,80,0):
            im = self.env.env.sim.render(width=512,height=384,camera_name="agentview")
            buf = io.BytesIO()
            Image.fromarray(im[::-1]).save(buf,format="PNG")
            self.frames.append(buf.getvalue())
        if t%100==0:
            if len(self.jobs)>=4:
                self.jobs[t-300].result()
            assert len(self.frames)==4
            self.jobs[t]=self.pool.submit(self.score,t,self.origin,self.frames)
            self.frames=[]
        return result

    def label(self, model):
        rb = model.replay_buffer
        assert self.t==model.num_timesteps and rb.pos==self.t%rb.buffer_size
        assert self.t-self.applied<=rb.buffer_size and not self.frames
        start = clock()
        labels = {k:v.result() for k,v in self.jobs.items()}
        wait = clock()-start
        for t in range(self.applied+1,self.t+1):
            if (t-1)%cfg.HORIZON==0:
                self.old=0.
            val = labels[t]["score"] if t%100==0 else self.old
            rb.rewards[(t-1)%rb.buffer_size,0] += cfg.SAC["gamma"]*val-self.old
            self.old=val
        self.applied=self.t
        self.jobs.clear()
        return dict(wait_s=wait,queries=len(labels),
                    calls=sum(len(j["attempts"]) for j in labels.values()),
                    api_usd=sum(a["usd"] for j in labels.values() for a in j["attempts"]))


class DirectRagStream(Stream):
    """Batch asynchronous VLM scores before SAC samples replay."""
    camera={}   # configure() arguments: {} is the shared oblique view, C3 sets lift_camera3.FRONT
    def reset(self, **kwargs):
        from lift_camera3 import configure
        obs=super().reset(**kwargs)
        configure(self.env.env.sim,**self.camera)
        self.frames=[self.frame()]
        return obs

    def frame(self):
        rgb=self.env.env.sim.render(width=512,height=384,camera_name="agentview")
        buf=io.BytesIO()
        Image.fromarray(rgb[::-1]).save(buf,format="PNG")
        return buf.getvalue()

    def step(self,action):
        obs,_,done,timeout,info=self.env.step(action)
        self.t+=1
        assert not done and timeout==(self.t%cfg.HORIZON==0)
        if self.t%50==0:
            self.frames.append(self.frame())
        if self.t%100==0:
            if len(self.jobs)>=4:
                self.jobs[self.t-300].result()
            assert len(self.frames)==3
            self.jobs[self.t]=self.pool.submit(self.score,self.t,self.origin,self.frames)
            self.frames=self.frames[-1:]
        return obs,0.0,done,timeout,info

    def label(self,model):
        rb=model.replay_buffer
        assert self.t==model.num_timesteps and rb.pos==self.t%rb.buffer_size
        assert len(self.frames)==1 and list(self.jobs)==list(range(self.applied+100,self.t+1,100))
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


def snapshot(model, env, state, store):
    t = env.t
    assert env.applied==t and t%(cfg.HORIZON*model.n_envs)==0
    if model.n_envs==1:
        assert env.env.env.timestep==0
    rb = model.replay_buffer
    rng = (env.before_reset,random.getstate(),np.random.get_state(),torch.get_rng_state(),
           model.action_space.np_random.bit_generator.state)
    data = io.BytesIO()
    model.save(data)
    path = store/f"resume_{t//CHECK%2}.zip"
    temp = path.with_suffix(".part")
    with temp.open("wb") as f:
        with ZipFile(f,"w") as z:
            z.writestr("state.json",json.dumps(state))
            z.writestr("rng.pkl",pickle.dumps(rng))
            if model.device.type=="cuda":
                z.writestr("cuda.pkl",pickle.dumps(torch.cuda.get_rng_state(model.device)))
            z.writestr("model.zip",data.getvalue())
            for name in FIELDS:
                with z.open(name+".npy","w") as fp:
                    np.save(fp,getattr(rb,name)[:rb.size()],allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)
    (store/f"model_{t:07}.zip").write_bytes(data.getvalue())


def restore(path, env, seed, group="C3", device="cpu"):
    with ZipFile(path) as z:
        state = json.loads(z.read("state.json"))
        t = state["steps"]
        assert state["seed"]==seed and state["group"]==group and t%cfg.HORIZON==0
        model = LiftSAC.load(io.BytesIO(z.read("model.zip")),env=env,device=device,force_reset=False)
        assert model.num_timesteps==t and model._n_updates==state["updates"]
        rb = model.replay_buffer
        assert t%model.n_envs==0
        rows=t//model.n_envs
        rb.pos,rb.full=rows%rb.buffer_size,rows>=rb.buffer_size
        for key in FIELDS:
            with z.open(key+".npy") as fp:
                getattr(rb,key)[:rb.size()]=np.load(fp,allow_pickle=False)
        before,py,numpy,tor,action=pickle.loads(z.read("rng.pkl"))
        if model.n_envs==1:
            env.env.env.rng.bit_generator.state=before
        else:
            env.env_method("prepare_resume",before,rows)
        obs=model.get_env().reset()
        np.testing.assert_allclose(obs,model._last_obs,atol=1e-7,rtol=0)
        model._last_obs=obs
        model.action_space.np_random.bit_generator.state=action
        random.setstate(py)
        np.random.set_state(numpy)
        torch.set_rng_state(tor)
        if model.device.type=="cuda":
            torch.cuda.set_rng_state(pickle.loads(z.read("cuda.pkl")),model.device)
        env.t=env.applied=t
        return model,state


def save_losses(folder, state):
    """Regenerate from checkpointed history, discarding rows past a resumed snapshot."""
    path = folder / "training_loss.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=["steps","updates","actor_loss","critic_loss",
                                               "ent_coef_loss","ent_coef"])
        writer.writeheader()
        writer.writerows(state.get("training_loss", []))
    tmp.replace(path)


def advance(env,model,target,update,state):
    start=clock()
    assert (target-env.t)%model.n_envs==0
    model.train_freq=TrainFreq((target-env.t)//model.n_envs,TrainFrequencyUnit.STEP)
    model.gradient_steps=0
    model.learn(total_timesteps=target-env.t,reset_num_timesteps=env.t==0)
    metrics=env.label(model)
    if update:
        train_start=clock()
        model.train(batch_size=model.batch_size,gradient_steps=cfg.UPDATES)
        if model.n_envs>1:
            if model.device.type=="cuda":
                torch.cuda.synchronize(model.device)
            metrics["gradient_s"]=clock()-train_start
        # SB3 records arithmetic means over this call's gradient updates.
        log = model.logger.name_to_value
        names = ("actor_loss", "critic_loss", "ent_coef_loss", "ent_coef")
        values = {k:float(log["train/"+k]) for k in names}
        assert log["train/n_updates"] == model._n_updates
        if not all(np.isfinite(v) for v in values.values()):
            raise FloatingPointError(f"Non-finite training metric at step {target}")
        state.setdefault("training_loss", []).append(dict(steps=target,updates=model._n_updates,**values))
    model.gradient_steps=cfg.UPDATES
    model.train_freq=TrainFreq(cfg.COLLECT//model.n_envs,TrainFrequencyUnit.STEP)
    assert model._n_updates==max(0,(target-cfg.WARMUP)//cfg.COLLECT)*cfg.UPDATES
    state.update(steps=target,updates=model._n_updates)
    metrics["train_s"]=clock()-start
    for k,v in metrics.items():
        state[k]=state.get(k,0)+v


def run(seed,folder,store,cli,protocol,group="C3",require_resume=False):
    optimized=protocol in ("rag6_v2","rag6_r1","rag6_r2","rag6_r3","rag6_r4")
    direct=protocol=="rag_three"
    assert (optimized or direct or protocol in ("english4","rag6")) and seed in cfg.SEEDS
    assert group in rag.ITEMS and (group=="C3" or protocol=="rag6" or optimized or (direct and group=="C4"))
    if optimized and group=="C5" and protocol!="rag6_v2":
        raise ValueError("C5 is the fixed V2 control")
    torch.set_num_threads(1)
    folder.mkdir(parents=True,exist_ok=True)
    store.mkdir(parents=True,exist_ok=True)
    assert cfg.STEPS==1253300 and cfg.HORIZON==500
    config=dict(seed=seed,model=MODEL,protocol=protocol,prompt=PROMPT,interval=100,weight=1,base="C1",
                steps=cfg.STEPS,sac=cfg.SAC,env=cfg.ENV,critic_lr=cfg.CRITIC_LR,
                warmup=cfg.WARMUP,query_workers=2,eval_seed=cfg.EVAL_SEED,episodes=cfg.ROLLOUTS)
    if direct:
        if group=="C3":
            from image_rag.three.front import settings
            config.update(settings(group),**C3_REWARD,camera=FRONT_RECORD)
        else:
            from image_rag.three.score import settings
            config.update(settings(group))
    if protocol=="rag6" or optimized:
        spec=rag
        if optimized:
            from image_rag.v2 import score as spec
        sources=[spec.HERE/"library.json",spec.HERE/"score.py",*sorted((spec.HERE/"references").glob("*.png"))]
        config["references"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        if optimized:
            from image_rag.optimized import score as opt
            config["items"]=spec.ITEMS[group]
            config["visual_code_sha256"]={str(p.relative_to(rag.HERE)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (Path(opt.__file__), Path(rag.__file__))}
        config["prompt"]=f"English {group} prompt with retrieved example, recorded per call"
        if group=="C4" and protocol=="rag6":
            config.update(group=group,items=["Goal achieved"],weights=[1.0],prompt=C4_GOAL)
        elif group!="C3":
            n=len(spec.ITEMS[group])
            config.update(group=group,items=spec.ITEMS[group],weights=[1/n]*n)
    for path in (folder/"config.json",store/"config.json"):
        if path.exists() and json.loads(path.read_text())!=config:
            raise ValueError("Incompatible training configuration")
        save_json(path,config)
    trained=folder/"trained.json"
    if trained.exists():
        state=json.loads(trained.read_text())
        model=LiftSAC.load(folder/"model.zip",device="cpu")
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            score=create_scorer(cli,store,protocol,group)
            cfg.ENV=dict(cfg.ENV,has_offscreen_renderer=True)
            env=(DirectRagStream if direct else Stream)(make_env(seed,"C1"),pool,score)
            if direct and group=="C3":
                env.camera=FRONT
            try:
                paths=sorted(store.glob("resume_*.zip"),key=lambda p:p.stat().st_mtime,reverse=True)
                if paths:
                    for path in paths:
                        try:
                            model,state=restore(path,env,seed,group)
                            print(stamp(),"Resumed",group,seed,"at",env.t,"updates",model._n_updates,flush=True)
                            break
                        except Exception as exc:
                            print(stamp(),"Invalid snapshot",path,exc,flush=True)
                    else:
                        raise RuntimeError("No valid snapshot")
                else:
                    if require_resume:
                        raise RuntimeError("Missing required checkpoint; refusing to restart from scratch")
                    model=LiftSAC(env=env,seed=seed,**cfg.SAC)
                    state=dict(seed=seed,group=group)
                save_losses(folder,state)
                while env.t<cfg.STEPS:
                    target,update=next_step(env.t,cfg.STEPS)
                    advance(env,model,target,update,state)
                    if update:
                        save_losses(folder,state)
                    if target%CHECK==0:
                        snapshot(model,env,state,store)
                    assert state["queries"]==target//100
                    save_json(folder/"progress.json",dict(state,at=stamp()))
                    print(stamp(),seed,target,state["updates"],state["calls"],flush=True)
                assert state["updates"]==500000
                model.save(folder/"model.zip")
                save_json(trained,state)
            finally:
                env.close()
                cfg.ENV=config["env"]
    rate,ret=evaluate(model,folder,cfg.ROLLOUTS,"C1")
    save_json(folder/"result.json",dict(state,success_rate=rate,mean_return=ret,
              episodes=cfg.ROLLOUTS,eval_seed=cfg.EVAL_SEED,finished=stamp()))


if __name__=="__main__":
    run(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],sys.argv[5])
