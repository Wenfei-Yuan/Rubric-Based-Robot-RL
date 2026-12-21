"""Time one 2,500-step warm-up rollout and two fixed-workload Haiku pools."""
import base64
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter as now

ROOT = Path(__file__).resolve().parent / "outputs" / "c3_2500"
ENDS = range(100, 2501, 100)


def images(t):
    return [ROOT / f"frame{i:04}.png" for i in range(t-60, t+1, 20)]


def collect():
    import numpy as np
    from PIL import Image
    from gymnasium import Wrapper
    from lift_sac import LiftSAC, make_env, torch, TrainFreq, TrainFrequencyUnit, cfg
    from vlm_check import common, questions

    class Capture(Wrapper):
        steps = 0

        def step(self, action):
            result = self.env.step(action)
            self.steps += 1
            t = self.steps
            if t % 100 in (40, 60, 80, 0):
                rgb = self.env.env.sim.render(width=512, height=384, camera_name="agentview")
                Image.fromarray(rgb[::-1]).save(ROOT / f"frame{t:04}.png")
            if t in ENDS:
                ready[t] = now() - start
                if t % 500 == 0:
                    print(t, round(ready[t], 2), flush=True)
            return result

    assert cfg.HORIZON == 500 and cfg.WARMUP > 2500 and cfg.COLLECT == 2500
    ROOT.mkdir(parents=True, exist_ok=True)
    if (ROOT / "manifest.json").exists():
        raise FileExistsError("Already collected")
    ready = {}
    torch.set_num_threads(1)
    cfg.ENV = dict(cfg.ENV, has_offscreen_renderer=True)
    env = Capture(make_env(0, "C1"))
    try:
        model = LiftSAC(env=env, seed=0, **dict(cfg.SAC, buffer_size=2501))
        model.train_freq = TrainFreq(2500, TrainFrequencyUnit.STEP)
        start = now()
        model.learn(total_timesteps=2500)
        seconds = now() - start
        rb = model.replay_buffer
        assert rb.pos == model.num_timesteps == 2500 and model._n_updates == 0
        assert np.array_equal(np.flatnonzero(rb.timeouts[:, 0]), np.arange(499, 2500, 500))
        np.savez_compressed(ROOT / "rollout.npz", obs=rb.observations[:2500, 0],
                            actions=rb.actions[:2500, 0], next_obs=rb.next_observations[:2500, 0],
                            env_rewards=rb.rewards[:2500, 0], timeouts=rb.timeouts[:2500, 0])
        prompt = common + "Items: " + questions["C3"][0] + ". Use only the attached images. Do not use tools."
        manifest = dict(seed=0, steps=2500, updates=0, seconds=seconds, ready=ready, prompt=prompt,
                        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for t in ENDS for p in images(t)})
        (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
        print("rollout time", seconds)
    finally:
        env.close()


def benchmark(cli, repair=False):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import os
    import subprocess
    import tempfile
    import threading
    from c3_haiku import MODEL
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("ANTHROPIC_", "CLAUDE_CODE_", "CLAUDE_CONFIG_"))}
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf8"))
    with tempfile.TemporaryDirectory() as cwd:
        auth = json.loads(subprocess.check_output([cli, "auth", "status"], env=env, cwd=cwd))
    if not (auth.get("loggedIn") and auth.get("authMethod") == "claude.ai"
            and auth.get("apiProvider") == "firstParty" and auth.get("subscriptionType") == "pro"):
        sys.exit("No Claude Pro login")
    stop = threading.Event()

    def score(t):
        row = dict(step=t, start=now()-start, score=None, usd=None, error="", limit="")
        try:
            if stop.is_set():
                raise RuntimeError("Stopped after quota or login error")
            content = []
            for p in images(t):
                data = p.read_bytes()
                assert hashlib.sha256(data).hexdigest() == manifest["sha256"][p.name]
                content.append(dict(type="image", source=dict(type="base64", media_type="image/png",
                                                             data=base64.b64encode(data).decode())))
            prompt = manifest["prompt"]
            if repair:
                prompt += " There is ONE item. Output exactly [x] with ONE number for the LAST frame only. No markdown."
            content.append(dict(type="text", text=prompt))
            body = json.dumps(dict(type="user", message=dict(role="user", content=content))) + "\n"
            with tempfile.TemporaryDirectory() as cwd:
                proc = subprocess.run([cli, "-p", "--model", MODEL, "--safe-mode", "--strict-mcp-config",
                                       "--tools", "", "--no-session-persistence", "--effort", "low",
                                       "--input-format", "stream-json", "--output-format", "stream-json",
                                       "--verbose"], cwd=cwd, env=env, input=body, encoding="utf8",
                                      capture_output=True, timeout=120)
            events = [json.loads(s) for s in proc.stdout.splitlines() if s.strip()]
            notices = [e["rate_limit_info"] for e in events if e.get("type")=="rate_limit_event"]
            row["limit"] = ",".join(str(n.get("status")) for n in notices)
            results = [e for e in events if e.get("type") == "result"]
            if not results:
                raise RuntimeError(proc.stderr[:160] or "No result")
            result = results[-1]
            if proc.returncode or result.get("is_error"):
                raise RuntimeError(str(result.get("result", "CLI failure"))[:160])
            assert list(result["modelUsage"]) == [MODEL], "Wrong model"
            row["usd"] = result.get("total_cost_usd")
            row["usage"] = result["modelUsage"][MODEL]
            row["raw"] = result["result"]
            value, = parse(row["raw"]) if repair else json.loads(row["raw"])
            assert type(value) in (int, float) and 0 <= value <= 1
            row["score"] = value
        except Exception as exc:
            row["error"] = type(exc).__name__ + ": " + str(exc)[:180]
            if any(x in row["error"].lower() for x in ("usage limit","hit your limit","quota","login","not logged","credit balance")):
                stop.set()
        row["end"] = now()-start
        row["seconds"] = row["end"]-row["start"]
        return row

    for n in (4, 8):
        folder = ROOT / f"pool{n}"
        if repair:
            for t in ENDS:
                original = read(folder / f"{t}.json")
                path = folder / f"retry{t}.json"
                if original.get("score") is not None or path.exists():
                    continue
                values = parse(original.get("raw", ""))
                if len(values) != 4:
                    continue
                start = now()
                row = score(t)
                path.write_text(json.dumps(row, indent=2), encoding="utf8")
                print(n, t, row["seconds"], row["score"], row["error"], flush=True)
            continue
        folder.mkdir()
        start = now()
        rows = []
        with ThreadPoolExecutor(max_workers=n) as pool:
            jobs = [pool.submit(score, t) for t in ENDS]
            for job in as_completed(jobs):
                row = job.result()
                rows.append(row)
                (folder / f"{row['step']}.json").write_text(json.dumps(row, indent=2), encoding="utf8")
                print(n, row["step"], round(row["seconds"], 2), row["score"], row["limit"], row["error"], flush=True)
        seconds = now()-start
        print("pool", n, "elapsed", seconds, flush=True)
        (folder / "elapsed.json").write_text(json.dumps(seconds))
        if stop.is_set() or not any(r["score"] is not None for r in rows):
            break


def parse(raw):
    return json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def summarize():
    import heapq
    from statistics import mean
    manifest = read(ROOT / "manifest.json")
    capture = manifest["seconds"]
    result = dict(rollout_seconds=capture, steps=2500, updates=0, model="claude-haiku-5-5")
    comparison = {t: dict(step=t, ready_s=manifest["ready"][str(t)]) for t in ENDS}
    for n in (4, 8):
        folder = ROOT / f"pool{n}"
        batch = read(folder / "elapsed.json")
        rows = [read(folder / f"{t}.json") for t in ENDS]
        retries = []
        # FIFO replay with measured release times and measured service durations.
        free = [0.] * n
        peak = 0
        for row in rows:
            t = row["step"]
            delay = row["seconds"]
            status = "ok"
            if row["score"] is not None:
                value = row["score"]
            elif len(parse(row["raw"])) == 1:
                status = "removed markdown"
                value, = parse(row["raw"])
            else:
                status = "retried separately"
                retry = read(folder / f"retry{t}.json")
                retries.append(retry)
                value = retry["score"]
                delay += retry["seconds"]
            assert type(value) in (float,int) and 0 <= value <= 1
            begin = max(comparison[t]["ready_s"], free[0])
            heapq.heapreplace(free, begin + delay)
            peak = max(peak, sum(f > begin for f in free))
            comparison[t].update({f"pool{n}_first_s":row["seconds"], f"pool{n}_status":status,
                                  f"pool{n}_score":value, f"pool{n}_retry_s":delay-row["seconds"]})
        result[f"pool{n}"] = dict(batch_seconds=batch, strict_valid=sum(not r["error"] for r in rows),
            allowed=sum(r["limit"]=="allowed" for r in rows), retry_count=len(retries),
            retry_seconds=sum(r["seconds"] for r in retries), mean_request_s=mean(r["seconds"] for r in rows),
            batch_usd=sum(r["usd"] for r in rows), retry_usd=sum(r["usd"] for r in retries),
            estimated_overlap_total_s=max(capture,max(free)), estimated_tail_s=max(0,max(free)-capture),
            estimated_peak_workers=peak)
    with (ROOT / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=comparison[100])
        w.writeheader()
        w.writerows(comparison.values())
    (ROOT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["collect"]:
        collect()
    elif len(sys.argv)==3 and sys.argv[1]=="benchmark":
        benchmark(sys.argv[2])
    elif len(sys.argv)==3 and sys.argv[1]=="repair":
        benchmark(sys.argv[2], True)
    elif sys.argv[1:]==["summarize"]:
        summarize()
