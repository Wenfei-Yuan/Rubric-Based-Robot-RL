"""Local supervisor for one C4 seed on a High-RAM CPU Colab session (c4_five.py, 5 envs).

Creates the session, uploads code and the newest local checkpoint, builds the environment, waits
until Claude Code is logged in on the VM (the user does that once per session), launches training
to the --stop step, mirrors every new resume checkpoint, model and score database to
%USERPROFILE%/PandaLiftLocal/C4_colab/seed_S and progress files to outputs/c4_five/colab/seed_S.
When the stop step is checkpointed, mirrored and evaluated it downloads the evaluation and stops
the session. If Colab drops the session it creates a new one from the newest local checkpoint
(Claude must be logged in again there).

    pythonw -u supervisor.py 500000            # first 500k steps
    pythonw -u supervisor.py 1253300           # continue to the full budget later
"""
import io
import json
import msvcrt
import os
import sqlite3
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CLI = str(Path.home() / ".local/bin/colab.exe")
SEED, GROUP = 1041342913, "C4"
STOP = int(sys.argv[1]) if len(sys.argv) > 1 else 500_000
TOTAL, CHECK, N = 1_253_300, 50_000, 5
assert STOP == TOTAL or (STOP % CHECK == 0 and 0 < STOP < TOTAL)
MIRROR = Path.home() / "PandaLiftLocal/C4_colab" / f"seed_{SEED}"
RESULTS = PROJECT / "outputs/c4_five/colab" / f"seed_{SEED}"
REMOTE = "/content/c4"
R_OUT, R_STORE = f"{REMOTE}/out/seed_{SEED}", f"{REMOTE}/store/seed_{SEED}"
POLL, DEAD_AFTER, MAX_LAUNCHES = 300, 3, 4
DONE_FILE = "result.json" if STOP == TOTAL else f"eval_{STOP:07}.json"
ENV = dict(os.environ, PYTHONUTF8="1", BROWSER="disabled", PYTHONUNBUFFERED="1", COLUMNS="200")
CODE = ["c4_five.py", "c3_full.py", "c3_train_10k.py", "lift_sac.py", "experiment_config.py",
        "c3_haiku.py", "c3_benchmark.py", "vlm_check.py", "c3_direct.py", "lift_camera3.py",
        "colab_c4/render_check.py", "image_rag/score.py", "image_rag/library.json",
        "image_rag/C4/goal.txt", "image_rag/three/score.py", "image_rag/three/library.json"]
CODE_DIRS = ["image_rag/references", "image_rag/three/references"]
STATE = HERE / "state.json"


def log(*args):
    print(datetime.now().isoformat(timespec="seconds"), *args, flush=True)


def cli(*args, timeout=300):
    try:
        res = subprocess.run([CLI, *map(str, args)], capture_output=True, text=True, env=ENV,
                             timeout=timeout, encoding="utf-8", errors="replace",
                             creationflags=subprocess.CREATE_NO_WINDOW)
        return res.returncode, (res.stdout or "") + (res.stderr or "")
    except subprocess.TimeoutExpired:
        return -9, "timeout"


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {"gen": 0, "session": None, "ready": False}


def save_state(state):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE)


def bundle():
    path = HERE / "code.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE:
            z.write(PROJECT / name, name)
        for folder in CODE_DIRS:
            for p in sorted((PROJECT / folder).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    z.write(p, p.relative_to(PROJECT).as_posix())
    return path


def verify_checkpoint(path, step):
    with zipfile.ZipFile(path) as z:
        state = json.loads(z.read("state.json"))
        assert state["seed"] == SEED and state["group"] == GROUP and state["steps"] == step, state
        bad = z.testzip()
        assert bad is None, f"CRC error in {bad}"


def mirrored():
    """Local resume checkpoints, newest first, as (step, path)."""
    out = []
    for path in MIRROR.glob("resume_*.zip"):
        try:
            out.append((int(path.stem.split("_")[1]), path))
        except ValueError:
            pass
    return sorted(out, reverse=True)


def remote_exec(session, script, timeout, *env):
    args = []
    for e in env:
        args += ["--env", e]
    return cli("exec", "-s", session, "-f", script, "--timeout", str(timeout), *args, timeout=timeout + 120)


def status(session, launch):
    env = [f"SEED={SEED}", f"GROUP={GROUP}", f"STOP={STOP}"] + (["LAUNCH=1"] if launch else [])
    code, out = remote_exec(session, HERE / "remote_status.py", 120, *env)
    for line in out.splitlines():
        if line.startswith("STATUS_JSON "):
            return json.loads(line[len("STATUS_JSON "):]), out
    return None, out


def render_diff(remote_png):
    """Mean absolute pixel difference between the Colab and Windows first frames."""
    import numpy as np
    from PIL import Image
    local = HERE / f"render_local_{SEED}.png"
    if not local.exists():
        py = Path(sys.executable).with_name("python.exe")  # run the supervisor with the training venv
        subprocess.run([str(py), "-X", "utf8", str(HERE / "render_check.py"), str(SEED), str(local)],
                       cwd=PROJECT, capture_output=True, timeout=600, creationflags=subprocess.CREATE_NO_WINDOW)
    a = np.asarray(Image.open(local).convert("RGB"), dtype=float)
    b = np.asarray(Image.open(remote_png).convert("RGB"), dtype=float)
    return float(np.abs(a - b).mean())


def create(state):
    state["gen"] += 1
    name = f"c4-{state['gen']}"
    state.update(session=name, ready=False, launches=0)
    save_state(state)
    log("creating session", name)
    code, out = cli("new", "-s", name, "--high-mem", timeout=900)
    log("new:", code, out.strip()[-300:])
    if code != 0:
        return False
    code, out = cli("status", "-s", name, timeout=120)
    log("status:", out.strip()[-300:])
    mk = HERE / "_mkdirs.py"
    dirs = [R_OUT] + [f"{R_STORE}/env_{i}" for i in range(N)]
    mk.write_text("import os\nfor d in %r:\n    os.makedirs(d, exist_ok=True)\nprint('MKDIR_OK')\n" % dirs)
    code, out = remote_exec(name, mk, 60)
    if "MKDIR_OK" not in out:
        log("mkdir failed", code, out[-300:])
        return False
    code, out = cli("upload", "-s", name, bundle(), f"{REMOTE}/code.zip", timeout=900)
    if code != 0:
        log("code upload failed", code, out[-300:])
        return False
    for step, path in mirrored():
        try:
            verify_checkpoint(path, step)
        except Exception as exc:
            log("skip bad local checkpoint", path, exc)
            continue
        t0 = time.monotonic()
        code, out = cli("upload", "-s", name, path, f"{R_STORE}/resume_{step // CHECK % 2}.zip", timeout=3600)
        if code != 0:
            log("checkpoint upload failed", step, code, out[-300:])
            return False
        log(f"uploaded checkpoint {step} ({path.stat().st_size / 2**20:.0f} MiB, {time.monotonic() - t0:.0f}s)")
        for i in range(N):
            db = MIRROR / f"env_{i}/scores.sqlite"
            if db.exists():
                cli("upload", "-s", name, db, f"{R_STORE}/env_{i}/scores.sqlite", timeout=900)
        break
    else:
        log("no local checkpoint, training starts from step 0")
    log("installing environment")
    code, out = remote_exec(name, HERE / "remote_setup.py", 2400, f"SEED={SEED}")
    log("setup:", code, " | ".join(out.strip().splitlines()[-4:]))
    if "SETUP_OK" not in out:
        return False
    png = HERE / f"render_colab_{SEED}.png"
    code, out = cli("download", "-s", name, f"{REMOTE}/render_check.png", png, timeout=300)
    if code == 0 and png.exists():
        log(f"render check: mean abs pixel difference Colab vs Windows = {render_diff(png):.3f} (0-255 scale)")
    state["ready"] = True
    save_state(state)
    return True


def download(session, remote, local, timeout=600):
    local.parent.mkdir(parents=True, exist_ok=True)
    part = local.with_name(local.name + ".part")
    code, out = cli("download", "-s", session, remote, part, timeout=timeout)
    if code == 0 and part.exists():
        return part
    if part.exists():
        part.unlink()
    return None


def fetch_progress(session):
    for name in ("progress.json", "training_loss.csv", "console.log", "processes.json", "config.json"):
        part = download(session, f"{R_OUT}/{name}", RESULTS / name)
        if part:
            part.replace(RESULTS / name)


def fetch_scores(session):
    for i in range(N):
        dest = MIRROR / f"env_{i}/scores.sqlite"
        part = download(session, f"{R_STORE}/env_{i}/scores.sqlite", dest)
        if not part:
            continue
        try:
            with sqlite3.connect(part) as con:
                assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            part.replace(dest)
        except Exception as exc:
            log(f"env {i}: score database copy not consistent ({exc}), keeping previous")
            part.unlink()


def fetch_checkpoint(session, info):
    have = mirrored()
    for name in info.get("models", []):
        if not (MIRROR / name).exists():
            part = download(session, f"{R_STORE}/{name}", MIRROR / name)
            if part:
                part.replace(MIRROR / name)
    if not info.get("checkpoint"):
        return
    step, archive = info["checkpoint"]
    if have and have[0][0] >= step:
        return
    t0 = time.monotonic()
    part = download(session, archive, MIRROR / f"resume_{step:07d}.zip", timeout=3600)
    if not part:
        log(f"checkpoint {step} download failed")
        return
    try:
        verify_checkpoint(part, step)
    except Exception as exc:
        log(f"checkpoint {step} invalid ({exc}), will retry")
        part.unlink()
        return
    dest = MIRROR / f"resume_{step:07d}.zip"
    part.replace(dest)
    log(f"mirrored checkpoint {step} ({dest.stat().st_size / 2**20:.0f} MiB, {time.monotonic() - t0:.0f}s)")
    for _, old in mirrored()[2:]:
        old.unlink()
    fetch_scores(session)


def fetch_final(session):
    files = [DONE_FILE] + ([f"eval_{STOP:07}/evaluation.csv", f"eval_{STOP:07}/starts.npy"] if STOP < TOTAL
                           else ["evaluation.csv", "starts.npy", "model.zip"])
    staged = {}
    for name in files:
        part = download(session, f"{R_OUT}/{name}", RESULTS / name, timeout=900)
        if not part or part.stat().st_size == 0:
            log("final download failed", name)
            return False
        staged[name] = part
    result = json.loads(staged[DONE_FILE].read_text())
    assert result["seed"] == SEED and result["group"] == GROUP and result["steps"] == STOP, result
    assert result["episodes"] == 50, result
    for name, part in staged.items():
        if name != DONE_FILE:
            part.replace(RESULTS / name)
    staged[DONE_FILE].replace(RESULTS / DONE_FILE)  # last: marks the stop point complete
    log(f"DONE at {STOP}: success_rate={result['success_rate']} mean_return={result['mean_return']}")
    return True


def main():
    state = load_state()
    failures, login_note = 0, 0.0
    while True:
        session = state.get("session")
        if (RESULTS / DONE_FILE).exists() and mirrored() and mirrored()[0][0] >= STOP:
            if session:
                code, out = cli("stop", "-s", session, timeout=180)
                log("finished, stopped", session, code, out.strip()[-200:])
                state.update(session=None, ready=False)
                save_state(state)
            log("stop point", STOP, "complete")
            return 0
        if not session or not state.get("ready"):
            if session:
                cli("stop", "-s", session, timeout=180)
            if not create(state):
                log("session setup failed, retrying in 10 min")
                time.sleep(600)
            failures = 0
            continue
        info, out = status(session, state.get("launches", 0) < MAX_LAUNCHES)
        if info is None:
            failures += 1
            log(f"status failed ({failures}/{DEAD_AFTER}):", out.strip()[-300:])
            if failures >= DEAD_AFTER:
                # Only Colab's own session list decides; timeouts and dropped tunnels are common.
                code, listing = cli("sessions", timeout=120)
                if code == 0 and f"[{session}]" not in listing:
                    log("SESSION LOST:", session, "- recreating from local checkpoints")
                    cli("stop", "-s", session, timeout=180)  # in case it lingers server-side
                    state.update(session=None, ready=False)
                    save_state(state)
                    continue
                log(session, "still listed by Colab, waiting")
            time.sleep(60 if failures < DEAD_AFTER else POLL)
            continue
        failures = 0
        if not info["logged_in"] and not info["done"]:
            if time.monotonic() - login_note > 1800:
                log(f"LOGIN NEEDED on {session}: run  colab ssh -s {session} -- claude auth login  "
                    f"(or open  colab url -s {session}  and run  claude auth login  in its terminal)")
                login_note = time.monotonic()
            time.sleep(60)
            continue
        if "launched" in info:
            state["launches"] = state.get("launches", 0) + 1
            save_state(state)
            log(f"launched trainer PID {info['launched']} (launch {state['launches']}) to step {STOP}")
        p = info.get("progress") or {}
        log(session, f"load={info['load']:.1f}", "alive" if info["alive"] else "DOWN",
            f"steps={p.get('steps')} updates={p.get('updates')} queries={p.get('queries')} "
            f"wait_s={round(p.get('wait_s') or 0)} ckpt={(info.get('checkpoint') or [None])[0]}",
            "DONE" if info["done"] else "")
        if info.get("traceback") and not info["alive"]:
            log("trainer crashed:", " / ".join(info.get("tail", [])))
        fetch_progress(session)
        fetch_checkpoint(session, info)
        if info["done"]:
            fetch_scores(session)
            if fetch_final(session):
                continue
        time.sleep(POLL)


if __name__ == "__main__":
    sys.stdout = sys.stderr = (HERE / f"supervisor_{SEED}.log").open("a", encoding="utf-8", buffering=1)
    with (HERE / "supervisor.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            log("another supervisor is running; exiting")
            sys.exit(0)
        log("supervisor start", GROUP, SEED, "stop", STOP, "PID", os.getpid())
        while True:
            try:
                sys.exit(main())
            except SystemExit:
                raise
            except Exception:
                import traceback
                traceback.print_exc()
                log("supervisor error, continuing in 2 min")
                time.sleep(120)
