# Executed in the Colab kernel by `colab exec`. Expects /content/c4/code.zip uploaded by supervisor.py.
# Builds the pinned training venv (same versions as the Windows venv), OSMesa rendering and the
# Claude Code CLI (same version as the local one), then renders one check frame.
from pathlib import Path
import os, shutil, subprocess, sys, zipfile

os.environ["MPLBACKEND"] = "Agg"
ROOT = Path("/content/c4")
PY = ROOT / ".venv/bin/python"
CLAUDE_VERSION = "2.1.353"


def sh(*args, cwd=ROOT, env=None):
    with subprocess.Popen(list(map(str, args)), cwd=cwd, stdout=subprocess.PIPE, env=env,
                          stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            print(line.rstrip(), flush=True)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, proc.args)


with zipfile.ZipFile(ROOT / "code.zip") as z:
    z.extractall(ROOT)
print("code extracted", flush=True)

if not (ROOT / ".apt_ok").exists():
    sh("apt-get", "-qq", "update")
    sh("apt-get", "-qq", "install", "-y", "libosmesa6")
    (ROOT / ".apt_ok").write_text("ok")

if not (ROOT / ".venv_ok").exists():
    if not shutil.which("uv"):
        sh(sys.executable, "-m", "pip", "install", "-q", "uv")
    if not PY.exists():
        sh("uv", "venv", "--python", "3.12", "--seed", ROOT / ".venv")
    sh(PY, "-m", "pip", "install", "-q", "torch==2.7.1", "--index-url", "https://download.pytorch.org/whl/cpu")
    sh(PY, "-m", "pip", "install", "-q", "numpy==1.26.4", "scipy==1.17.1", "numba==0.68.1",
       "opencv-python==4.11.0.86", "mujoco==3.3.7", "robosuite==1.5.2", "gymnasium==1.2.2",
       "stable-baselines3==2.7.1", "h5py==3.14.0", "pillow==13.0.0", "PyOpenGL==4.0.0")
    sh(PY, "-m", "pip", "check")
    (ROOT / ".venv_ok").write_text("ok")

claude = Path("/usr/local/bin/claude")
if not claude.exists():
    cli = ROOT / "cli"
    if shutil.which("npm"):
        cli.mkdir(exist_ok=True)
        sh("npm", "install", "--silent", "--prefix", cli, f"@anthropic-ai/claude-code@{CLAUDE_VERSION}")
        native = cli / "node_modules/@anthropic-ai/claude-code-linux-x64/claude"
        target = native if native.exists() else cli / "node_modules/.bin/claude"
    else:
        sh("bash", "-c", f"curl -fsSL https://claude.ai/install.sh | bash -s {CLAUDE_VERSION}")
        target = Path.home() / ".local/bin/claude"
    claude.symlink_to(target)
sh(claude, "--version")

env = dict(os.environ, MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", VLM_HOME=str(ROOT))
sh(PY, "-c", "import sys, torch, numpy, robosuite, stable_baselines3 as s, PIL; "
   "print(sys.version.split()[0], torch.__version__, numpy.__version__, robosuite.__version__, s.__version__, PIL.__version__)",
   env=env)
sh(PY, "-X", "utf8", ROOT / "colab_c4/render_check.py", os.environ.get("SEED", "0"), ROOT / "render_check.png", env=env)
print("CPUS", len(os.sched_getaffinity(0)), "MEM_GB",
      round(int(Path('/proc/meminfo').read_text().split('MemTotal:')[1].split()[0]) / 2**20, 1))
print("SETUP_OK", flush=True)
