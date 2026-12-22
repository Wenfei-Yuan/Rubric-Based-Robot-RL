"""Build a self-contained C1 handoff from the same sources used locally."""
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
SHARE = ROOT / "outputs" / "share"
FILES = ("experiment_config.py", "baselines.py", "lift_sac.py",
         "summarize_baselines.py", "requirements-lift.txt")


def cell(source, kind="code", **metadata):
    data = dict(cell_type=kind, metadata=metadata, source=source.strip().splitlines(True))
    if kind == "code":
        compile(source, "<notebook>", "exec")
        data.update(execution_count=None, outputs=[])
    return data


SETUP = '''
from pathlib import Path
import os, shutil, subprocess, sys, zipfile

PART = "A" #@param ["A", "B", "Home", "All"]
SEEDS = {"A": [4,5,8], "B": [6,7,9], "Home": [0,1,2,3], "All": list(range(10))}[PART]
WORKERS = 3 #@param {type:"integer"}
assert WORKERS >= 1
WORK = Path("/content/lift_c1") / PART
WORK.mkdir(parents=True, exist_ok=True)
os.environ.update(PYNPUT_BACKEND="dummy", MPLBACKEND="Agg")
def run(*args):
    with subprocess.Popen(list(map(str,args)), cwd=WORK, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as p:
        for line in p.stdout:
            print(line.rstrip(), flush=True)
        if p.wait():
            raise subprocess.CalledProcessError(p.returncode, p.args)
print("C1", PART, "seeds", SEEDS, "workers", min(WORKERS, len(SEEDS)))
'''

INSTALL = '''
PY = WORK / ".venv/bin/python"
if not PY.exists():
    if not shutil.which("uv"):
        run(sys.executable, "-m", "pip", "install", "-q", "uv")
    run("uv", "venv", "--python", "3.12", "--seed", WORK / ".venv")
run(PY, "-m", "pip", "install", "-q", "torch==2.7.1", "--index-url", "https://download.pytorch.org/whl/cpu")
run(PY, "-m", "pip", "install", "-q", "-r", "requirements-lift.txt")
run(PY, "-m", "pip", "check")
run(PY, "-c", "import lift_sac, experiment_config as c; print(c.settings('C1'))")
'''

TRAIN = '''
RUN_FULL = False #@param {type:"boolean"}
SAVE_TO_DRIVE = True #@param {type:"boolean"}
OUT = WORK / "outputs"
if RUN_FULL:
    if SAVE_TO_DRIVE:
        from google.colab import drive
        drive.mount("/content/drive")
        OUT = Path("/content/drive/MyDrive/Lift_SAC") / PART
    run(PY, "-u", "baselines.py", "--group", "C1", "--workers", WORKERS,
        "--output", OUT, "--seeds", *SEEDS)
else:
    print("训练关闭。确认种子后，勾选 RUN_FULL 并重新执行本单元。")
'''

DOWNLOAD = '''
if RUN_FULL:
    from google.colab import files
    archive = WORK / f"C1_{PART}.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for seed in SEEDS:
            folder = OUT / "C1" / f"seed_{seed}"
            for name in ("config.json", "result.json", "model.zip", "train.monitor.csv",
                         "console.log", "starts.npy", "evaluation.csv"):
                z.write(folder / name, f"seed_{seed}/{name}")
        if PART == "All":
            for name in ("summary.csv", "statistics.json"):
                z.write(OUT / "C1" / name, name)
    files.download(str(archive))
'''


def main():
    SHARE.mkdir(parents=True, exist_ok=True)
    sources = {name: (ROOT / name).read_text(encoding="utf-8") for name in FILES}
    write = "#@title 写入训练代码和依赖清单\n" + "\n".join(
        f"(WORK / {name!r}).write_text({source!r}, encoding='utf-8')"
        for name, source in sources.items())
    cells = [
        cell("""# Panda Lift · C1 原生稀疏奖励
选择 CPU 运行时。分机时本机跑 Home，两个云端会话分别选择 A 和 B。
只有在一台机器独立跑全部种子时才选 All。每个种子从零训练 1,253,300 步。
下面的代码已经内置在 notebook 中。更改分组后请从头运行。""", "markdown"),
        cell(SETUP), cell(write, cellView="form"), cell(INSTALL),
        cell("""## 正式训练
勾选 RUN_FULL 才会启动。SAVE_TO_DRIVE 会请求挂载个人 Drive，保存到 MyDrive/Lift_SAC/分组/C1。
已完成的种子会跳过，中断的种子从头重跑。若关闭挂载，请在会话结束前下载。""", "markdown"),
        cell(TRAIN),
        cell("""## 下载
把各压缩包中的 seed_编号 目录合并到本机 outputs/lift_sac/C1/。
用 python summarize_baselines.py --group C1 核对并汇总十个种子。""", "markdown"),
        cell(DOWNLOAD),
    ]
    notebook = dict(nbformat=4, nbformat_minor=4, cells=cells,
                    metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
    nb = SHARE / "C1_Colab.ipynb"
    nb.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    readme = (ROOT / "README_zh.md").read_text(encoding="utf-8").split("## 从仓库生成队友交付包")[0]
    with ZipFile(SHARE / "Lift_C1.zip", "w", compression=ZIP_DEFLATED) as z:
        z.writestr("README.md", readme)
        for name in FILES + ("start_baselines.ps1",):
            z.write(ROOT / name, name)
        z.write(nb, nb.name)
    print(SHARE)


if __name__ == "__main__":
    main()
