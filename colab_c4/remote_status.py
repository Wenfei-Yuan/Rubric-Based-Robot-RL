# Executed in the Colab kernel by `colab exec` every poll. Prints one STATUS_JSON line.
# With LAUNCH=1 it starts the trainer when it is not running, Claude is logged in and the
# requested stop point has not been evaluated yet.
from pathlib import Path
import json, os, subprocess, tempfile, zipfile

ROOT = Path("/content/c4")
SEED, GROUP, STOP = int(os.environ["SEED"]), os.environ.get("GROUP", "C4"), int(os.environ["STOP"])
TOTAL = 1_253_300
OUT = ROOT / "out" / f"seed_{SEED}"
STORE = ROOT / "store" / f"seed_{SEED}"
PIDFILE = OUT / "trainer.pid"
LOG = OUT / "console.log"
OUT.mkdir(parents=True, exist_ok=True)
STORE.mkdir(parents=True, exist_ok=True)
info = dict(seed=SEED, group=GROUP, stop=STOP, load=os.getloadavg()[0])


def alive():
    try:
        pid = int(PIDFILE.read_text())
        os.kill(pid, 0)
        return pid if "c4_five.py" in Path(f"/proc/{pid}/cmdline").read_text() else None
    except (OSError, ValueError):
        return None


def auth():
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("ANTHROPIC_", "CLAUDE_CODE_", "CLAUDE_CONFIG_"))}
    try:
        with tempfile.TemporaryDirectory() as cwd:
            out = subprocess.run(["/usr/local/bin/claude", "auth", "status"], cwd=cwd, env=env,
                                 capture_output=True, text=True, timeout=60).stdout
        a = json.loads(out)
        return bool(a.get("loggedIn") and a.get("authMethod") == "claude.ai"
                    and a.get("subscriptionType") == "pro")
    except Exception:
        return False


checkpoints = []
for path in STORE.glob("resume_*.zip"):
    try:
        with zipfile.ZipFile(path) as z:
            state = json.loads(z.read("state.json"))
        checkpoints.append((state["steps"], str(path)))
    except Exception:
        pass
checkpoints.sort(reverse=True)
info["checkpoint"] = checkpoints[0] if checkpoints else None
info["models"] = sorted(p.name for p in STORE.glob("model_*.zip"))
done_file = OUT / ("result.json" if STOP == TOTAL else f"eval_{STOP:07}.json")
info["done"] = done_file.exists()
info["done_file"] = done_file.name
progress = OUT / "progress.json"
if progress.exists():
    p = json.loads(progress.read_text())
    info["progress"] = {k: p.get(k) for k in ("steps", "updates", "queries", "calls", "nonzero",
                                              "wait_s", "train_s", "gradient_s", "at")}
info["logged_in"] = auth()
pid = alive()
if not pid and os.environ.get("LAUNCH") == "1" and info["logged_in"] and not info["done"]:
    env = dict(os.environ, MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", VLM_HOME=str(ROOT),
               PYTHONUNBUFFERED="1")
    cmd = [str(ROOT / ".venv/bin/python"), "-X", "utf8", "-u", str(ROOT / "c4_five.py"),
           "--seed", str(SEED), "--group", GROUP, "--folder", str(OUT), "--store", str(STORE),
           "--cli", "/usr/local/bin/claude", "--stop-at", str(STOP)]
    with LOG.open("a") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    PIDFILE.write_text(str(proc.pid))
    info["launched"] = pid = proc.pid
info["alive"] = bool(pid)
if LOG.exists():
    tail = LOG.read_text(errors="replace").splitlines()[-40:]
    info["tail"] = [l for l in tail if "WARN" not in l and "gym.logger" not in l and "robosuite INFO" not in l][-6:]
    info["traceback"] = any("Traceback" in l for l in tail)
print("STATUS_JSON " + json.dumps(info), flush=True)
