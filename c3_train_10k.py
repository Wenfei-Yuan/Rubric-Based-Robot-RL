"""C3 Haiku pilot. Resolve pending rewards before SAC can sample the replay buffer."""
import base64
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter as clock

PROCESS_START = clock()
CLI_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
import numpy as np
from gymnasium import Wrapper
from PIL import Image
from lift_sac import cfg, make_env, LiftSAC, TrainFreq, TrainFrequencyUnit, torch
from c3_haiku import MODEL
from c3_benchmark import parse
from c3_direct import reward as c3_reward
from vlm_check import common, questions

ROOT = Path(__file__).resolve().parent / "outputs" / "c3_10k"
N, INTERVAL, WORKERS = 10000, 100, 8
PROMPT = (common + "Items: " + questions["C3"][0] +
          ". Use only the attached images. Do not use tools. There is ONE item. "
          "Output exactly [x] with ONE number for the LAST frame only. No markdown.")


def write(name, data):
    path = ROOT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf8")
    tmp.replace(path)


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_scores(raw, count, *, binary_goal=False, reaching=False):
    values = parse(raw)
    if reaching:
        if (not isinstance(values, list) or len(values)!=3 or
                any(type(x) not in (int,float) for x in values) or
                not -1<=values[0]<=1 or any(x not in (0,1) for x in values[1:])):
            raise ValueError("Expected [signed reaching, binary grasping, binary success]")
        return values
    if (not isinstance(values, list) or len(values) != count or
            any(type(v) not in (int, float) or not 0 <= v <= 1 for v in values)):
        raise ValueError("Wrong score count or range")
    if binary_goal and values not in ([0], [1]):
        raise ValueError("Expected a binary goal judgment")
    return values


def scorer(cli, *, save_call=write, group="C3", binary_goal=False, rag_three=False):
    count = 1 if binary_goal else {"C3":1, "C4":2, "C5":4}[group]
    reaching = rag_three and group=="C3"
    if reaching:
        count = 3
    env = {k:v for k,v in os.environ.items()
           if not k.upper().startswith(("ANTHROPIC_", "CLAUDE_CODE_", "CLAUDE_CONFIG_"))}
    with tempfile.TemporaryDirectory() as cwd:
        auth = json.loads(subprocess.check_output([cli, "auth", "status"], cwd=cwd, env=env,
                                                  creationflags=CLI_FLAGS))
    if not (auth.get("loggedIn") and auth.get("authMethod") == "claude.ai"
            and auth.get("apiProvider") == "firstParty" and auth.get("subscriptionType") == "pro"):
        raise RuntimeError("Requires a Claude Pro subscription login")
    args = [cli, "-p", "--model", MODEL, "--safe-mode", "--strict-mcp-config", "--tools", "",
            "--no-session-persistence", "--effort", "low", "--input-format", "stream-json",
            "--output-format", "stream-json", "--verbose"]

    def score(t, origin, frames=None, reference=None):
        if rag_three:
            if frames is None or len(frames)!=3 or reference is None:
                raise ValueError("Expected three target frames and a demonstration")
        elif frames is not None and len(frames) != 4:
            raise ValueError("Expected four past frames")
        if count > 1 and reference is None:
            raise ValueError("Multi-item runs require a retrieved example")
        job = dict(step=t, group=group, start=clock()-origin, attempts=[], images=[])
        content = []
        instruction = PROMPT
        if reference is not None:
            instruction, ref_id, pair = reference
            assert len(pair)==2
            job.update(reference=ref_id,prompt=instruction)
            for data in pair:
                content.append(dict(type="image", source=dict(type="base64", media_type="image/png",
                                                              data=base64.b64encode(data).decode("ascii"))))
        times = (t-100,t-50,t) if rag_three else range(t-60,t+1,20)
        for idx, frame in enumerate(times):
            p = ROOT / f"frames/{frame:05}.png"
            data = p.read_bytes() if frames is None else frames[idx]
            job["images"].append(dict(file=p.name, sha256=hashlib.sha256(data).hexdigest()))
            content.append(dict(type="image", source=dict(type="base64", media_type="image/png",
                                                         data=base64.b64encode(data).decode("ascii"))))
        for i in range(3):
            retry = (" Only one scalar wrapped in a JSON array." if count == 1
                     else f" Return exactly {count} numbers in one JSON array in the given order.")
            prompt = instruction + (retry if i else "")
            body = dict(type="user", message=dict(role="user", content=content+[dict(type="text", text=prompt)]))
            start = clock()
            with tempfile.TemporaryDirectory() as cwd:
                proc = subprocess.run(args, input=json.dumps(body)+"\n", env=env, cwd=cwd, capture_output=True,
                                      encoding="utf8", timeout=120, creationflags=CLI_FLAGS)
            events = [json.loads(x) for x in proc.stdout.splitlines() if x.strip()]
            notices = [e["rate_limit_info"] for e in events if e.get("type")=="rate_limit_event"]
            result = next((e for e in reversed(events) if e.get("type")=="result"), {})
            record = dict(seconds=clock()-start, limits=notices, usd=result.get("total_cost_usd"),
                          models=result.get("modelUsage"), raw=result.get("result","")[:400])
            job["attempts"].append(record)
            path = f"calls/{t:05}.json"
            if proc.returncode or result.get("is_error") or list(result.get("modelUsage",{})) != [MODEL]:
                save_call(path, job)
                raise RuntimeError(f"Step {t}: CLI error or model mismatch, inspect {path}")
            try:
                values = parse_scores(record["raw"],count,binary_goal=binary_goal,reaching=reaching)
            except (TypeError, ValueError):
                save_call(path, job)
                continue
            job.update(scores=values, score=c3_reward(values) if reaching else sum(values)/count,
                       end=clock()-origin)
            save_call(path, job)
            return job
        raise ValueError(f"No valid {group} response at {t}")
    return score


class OnlineC3(Wrapper):
    def __init__(self, env, pool, score):
        super().__init__(env)
        self.pool, self.score = pool, score
        self.t = self.applied = 0
        self.potential = 0.
        self.jobs, self.logs, self.stages = {}, [], []
        self.env_rewards = []

    def step(self, action):
        result = self.env.step(action)
        self.t += 1
        self.env_rewards.append(float(result[1]))
        t = self.t
        assert not result[2] and result[3] == (t % 500 == 0)
        if t % INTERVAL in (40, 60, 80, 0):
            rgb = self.env.env.sim.render(width=512, height=384, camera_name="agentview")
            Image.fromarray(rgb[::-1]).save(ROOT / f"frames/{t:05}.png")
        if t % INTERVAL == 0:
            for task in self.jobs.values():
                if task.done() and task.exception():
                    task.result()
            self.jobs[t] = self.pool.submit(self.score, t, self.origin)
            if t % 500 == 0:
                print(stamp(), "step", t, "completed", sum(f.done() for f in self.jobs.values()),
                      "elapsed", round(clock()-self.origin, 2), flush=True)
        return result

    def apply(self, model):
        # Buffer cannot wrap in this pilot. Only the main thread mutates rewards.
        rb = model.replay_buffer
        assert rb.pos == self.t == model.num_timesteps and not rb.full
        before = clock()
        scores = {t:f.result()["score"] for t,f in self.jobs.items() if t > self.applied}
        wait = clock()-before
        for t in range(self.applied+1, self.t+1):
            if (t-1) % cfg.HORIZON == 0:
                self.potential = 0.
            old = self.potential
            if t % INTERVAL == 0:
                self.potential = scores[t]
            bonus = cfg.SAC["gamma"]*self.potential-old
            env = self.env_rewards[t-1]
            assert rb.rewards[t-1,0] == env
            rb.rewards[t-1,0] = env + bonus
            self.logs.append((t, env, old, self.potential, round(bonus,10), round(env+bonus,10)))
        self.applied = self.t
        self.stages.append(dict(step=self.t, wait_s=wait, apply_s=clock()-before-wait,
                                ready_s=clock()-self.origin))
        print("Rewards ready", self.stages[-1], flush=True)


def main(cli):
    assert (cfg.HORIZON,cfg.WARMUP,cfg.COLLECT,cfg.UPDATES)==(500,3300,2500,1000)
    score = scorer(cli)
    ROOT.mkdir(parents=True, exist_ok=False)
    (ROOT/"frames").mkdir()
    (ROOT/"calls").mkdir()
    torch.set_num_threads(1)
    cfg.ENV = dict(cfg.ENV, has_offscreen_renderer=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        env = OnlineC3(make_env(0,"C1"),pool,score)
        try:
            model = LiftSAC(env=env, seed=0, **dict(cfg.SAC,buffer_size=N+1))
            write("config.json",dict(group="C3",seed=0,model=MODEL,prompt=PROMPT,workers=WORKERS,
                  env=cfg.ENV,base="C1",sac=dict(cfg.SAC,buffer_size=N+1),critic_lr=cfg.CRITIC_LR,
                  interval=INTERVAL,weight=1,started=stamp()))
            env.origin = clock()
            # Collect without automatic training, label, then run the baseline update schedule.
            for size in (3300,2500,2500,1700):
                model.train_freq = TrainFreq(size,TrainFrequencyUnit.STEP)
                model.gradient_steps = 0
                begin = clock()
                model.learn(total_timesteps=size,reset_num_timesteps=(env.t==0))
                collect = clock()-begin
                env.apply(model)
                begin = clock()
                if size == cfg.COLLECT:
                    model.train(batch_size=model.batch_size,gradient_steps=cfg.UPDATES)
                env.stages[-1].update(collect_s=collect,optimization_s=clock()-begin,updates=model._n_updates)
                write("stages.json",env.stages)
                print(stamp(), "updates",model._n_updates,flush=True)
            elapsed = clock()-env.origin
            assert env.t == N and model._n_updates == 2000 and len(env.jobs)==100
            assert model.replay_buffer.timeouts.sum()==20
            model.gradient_steps = cfg.UPDATES
            model.train_freq = TrainFreq(cfg.COLLECT,TrainFrequencyUnit.STEP)
            model.save(ROOT/"model.zip")
            model.save_replay_buffer(ROOT/"replay.pkl")
            with (ROOT/"rewards.csv").open("w",newline="") as f:
                w = csv.writer(f)
                w.writerow(["step","env","old","score","bonus","total"])
                w.writerows(env.logs)
            jobs = [f.result() for f in env.jobs.values()]
            calls = [r for j in jobs for r in j["attempts"]]
            summary = dict(steps=env.t,updates=model._n_updates,finished=stamp(),train_s=elapsed,
                           wait_s=sum(r["wait_s"] for r in env.stages),calls=len(calls),
                           peak=max(sum(k["start"]<=j["start"]<k["end"] for k in jobs) for j in jobs),
                           env_successes=int(np.any(np.reshape(env.env_rewards,(20,500)),axis=1).sum()),
                           api_equivalent_usd=sum(r["usd"] for r in calls),wall_s=clock()-PROCESS_START)
            write("summary.json",summary)
            print(summary)
        finally:
            env.close()


if __name__ == "__main__":
    main(sys.argv[1])
