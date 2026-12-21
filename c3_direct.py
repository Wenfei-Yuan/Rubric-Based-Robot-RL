"""Local-only VLM scoring. Run directly for the offline C3 audit."""
import base64, csv, json, math, subprocess, time, urllib.request
from contextlib import contextmanager
from pathlib import Path

HOME = Path(__file__).resolve().parent
BIN = HOME.parent / ".local-vlm"
OUT = HOME / "outputs/c3_direct"
MODEL = "Qwen3-VL-2B-Instruct-Q8_0.gguf"
URL = "http://127.0.0.1:18743"
PROMPT = """You are evaluating a robot performing a cube-lifting task.

You are given three chronological images:
the previous state, an intermediate state,
and the current state.

Evaluate the following criteria:

1. Reaching [-1, 1]:
How much closer or farther has the gripper moved
relative to the red cube?
Positive means closer, negative means farther,
and zero means no significant change.

2. Grasping {0, 1}:
Is the gripper currently grasping the red cube?

3. Success {0, 1}:
Has the robot successfully lifted the red cube
off the table?

Return only [reaching, grasping, success]."""

# C3 reward at a scoring step, rising by stage: reaching 10, grasping 40, a lifted cube 100.
# Training configs record REWARD, so a run started under another C3 reward cannot resume.
REWARD=dict(reward="100 if Success else 10*Reaching + 40*Grasping at query, zero otherwise",
            weights=[10,40,0],lift_reward=100,reward_range=[-10,100])

def reward(vals):
    reaching,grasping,success=vals
    if success:
        return float(REWARD["lift_reward"])
    w=REWARD["weights"]
    return float(w[0]*reaching+w[1]*grasping)

@contextmanager
def server():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"server.log").open("w") as log:
        p=subprocess.Popen([str(BIN/"b13555/llama-server.exe"),"--offline","--no-webui",
            "--host","127.0.0.1","--port","18743","-m",MODEL,"--mmproj","mmproj-"+MODEL,
            "-ngl","99","-c","4096","-np","1","--no-warmup"],cwd=BIN,stdout=log,stderr=log)
        try:
            for _ in range(120):
                if p.poll() is not None: raise RuntimeError("See server.log")
                try:
                    with urllib.request.urlopen(URL+"/health",timeout=2) as res:
                        if res.status==200: break
                except OSError: time.sleep(.5)
            else: raise TimeoutError()
            yield
        finally:
            if p.poll() is None: p.terminate()
            p.wait()

def score(frames):
    assert len(frames)==3
    content=[dict(type="image_url",image_url=dict(url="data:image/png;base64,"+base64.b64encode(f).decode())) for f in frames]
    content.append(dict(type="text",text=PROMPT))
    body=dict(messages=[dict(role="user",content=content)],temperature=0,max_tokens=64,seed=42)
    req=urllib.request.Request(URL+"/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=180) as res:
        raw=json.load(res)["choices"][0]["message"]["content"]
    vals=json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
    if not (isinstance(vals,list) and len(vals)==3 and all(type(x) in (float,int) for x in vals)
            and -1<=vals[0]<=1 and all(x in (0,1) for x in vals[1:])):
        raise ValueError(raw)
    return vals

def direction(x,eps=0):
    return int(x>eps)-int(x< -eps)

def audit():
    rows=[]
    (OUT/"prompt.txt").write_text(PROMPT)
    for seed in [202,*range(301,308)]:
        root=HOME/"outputs/camera3"/str(seed)
        truth=json.loads((root/"truth.json").read_text())
        for t in range(100,501,100):
            cache=OUT/f"{seed}_{t}.json"
            if not cache.exists():
                vals=score([(root/f"25_28_{k}.png").read_bytes() for k in (t-100,t-50,t)])
                cache.write_text(json.dumps(vals))
            r,g,s=json.loads(cache.read_text())
            a,b=truth[t//50-2],truth[t//50]
            delta=math.hypot(*a["offset_cm"])-math.hypot(*b["offset_cm"])
            row=dict(seed=seed,t=t,delta_cm=delta,gt_dir=direction(delta,.5),gt_g=int(b["grasp"]),
                     gt_s=int(b["success"]),reach=r,grasp=g,success=s,reward=reward([r,g,s]))
            rows.append(row)
            print(seed,t,round(delta,2),[r,g,s],flush=True)
    with (OUT/"audit.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)

if __name__=="__main__":
    with server(): audit()
