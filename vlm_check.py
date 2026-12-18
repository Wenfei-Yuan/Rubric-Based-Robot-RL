"""Local Qwen3-VL scoring pilot using a shared four-frame history."""
import json
import os
from pathlib import Path
import re
import subprocess
import time
import sys
from PIL import Image

base = Path(os.environ.get("VLM_HOME", Path(os.environ["LOCALAPPDATA"]) / "RubricRobotRL"))
out = Path(__file__).resolve().parent / "outputs"
evidence = "--evidence" in sys.argv
suffix = "_evidence" if evidence else ""
common = (
    "Four images show the same robot in chronological order. Judge progress at the LAST frame "
    "toward lifting the red cube until its center is more than one cube width above the table. "
    "Use only visible evidence. Give a number from 0 (absent) to 1 (fully achieved) for each item. "
    "Return ONLY a JSON array of numbers in order. "
)
questions = {
    "C3": ["Overall progress toward the task"],
    "C4": ["Cube is off the table", "Cube meets the target height"],
    "C5": ["Gripper securely engages the cube", "Cube rises under gripper control",
           "Gripper maintains control during lift", "Cube meets the target height"],
}
if evidence:
    common = (
        "These four ordered frames are from one fixed camera. The task is to lift the red cube "
        "until its center is more than one cube width above the table. First describe in one "
        "sentence how the red cube position changes relative to the table edges and gripper "
        "from the first to last frame. Then judge the LAST frame. End with a single JSON array "
        "of numeric scores between 0 (absent) and 1 (fully achieved), one per item in order. "
    )


def score(group, images, clip):
    items = questions[group]
    prompt = common + "Items: " + " | ".join(items)
    args = [base / "llama/llama-mtmd-cli.exe",
            "-m", base / "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
            "--mmproj", base / "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
            "-ngl", "99", "-t", "2", "-c", "4096", "-n", "128" if evidence else "64", "--temp", "0",
            "--no-warmup", "-p", prompt]
    for image in images:
        args.extend(["--image", image])
    start = time.monotonic()
    proc = subprocess.run(args, cwd=out / "lift", capture_output=True, timeout=180)
    raw = proc.stdout.decode(errors="replace")
    (out / f"{clip}_{group}{suffix}.log").write_bytes(proc.stderr + b"\n" + proc.stdout)
    proc.check_returncode()
    values = re.findall(r"\[\s*[0-9.]+(?:\s*,\s*[0-9.]+)*\s*\]", raw)
    if not values:
        raise ValueError(raw[-300:])
    scores = json.loads(values[-1])
    if len(scores) != len(items) or not all(0 <= x <= 1 for x in scores):
        raise ValueError(scores)
    return dict(group=group, clip=clip, prompt=prompt, images=images, scores=scores,
                total=sum(scores)/len(items), seconds=time.monotonic()-start)


if __name__ == "__main__":
    with Image.open(out / "lift/lift.gif") as gif, (out / f"vlm_check{suffix}.jsonl").open("w", encoding="utf-8") as f:
        # GIF frame k is simulation step 2*k+1. Match spacing in both clips.
        for clip, end in [("raised", 57), ("approach", 30)]:
            frames = []
            for idx in range(end-30, end+1, 10):
                gif.seek(idx)
                name = f"frame{idx}.png"
                gif.convert("RGB").save(out / "lift" / name)
                frames.append(name)
            for group in questions:
                row = score(group, frames, clip)
                print(clip, group, row["scores"], row["total"], row["seconds"], flush=True)
                print(json.dumps(row), file=f, flush=True)
