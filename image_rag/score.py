"""Retrieve a visual example, then score four target frames with local Qwen3-VL."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ITEMS = {
    "C3": ["Overall task progress"],
    "C4": ["Cube clear of table", "Target height reached"],
    "C5": ["Fingers securely engage cube", "Controlled lift with gripper",
           "Sustained control across raised frames", "Target height reached"],
}


def feature(path):
    # Fixed agentview camera. Compare both the central workspace and red cube location.
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB").resize((96, 72)), dtype=np.float32) / 255
    r, g, b = rgb.transpose(2, 0, 1)
    y, x = np.where((r > .25) & (r > 1.45*g) & (r > 1.45*b))
    if len(x) < 3:
        raise ValueError(f"Red cube not visible in {path.name}. Review manually.")
    return rgb[:, 20:76], np.array([x.mean()/96, y.mean()/72])


def distance(a, b):
    return float(np.mean(np.abs(a[0]-b[0])) + np.linalg.norm(a[1]-b[1]))


def retrieve(paths, episode, demo):
    bank = json.loads((HERE / "library.json").read_text(encoding="utf8"))
    first, last = feature(paths[0]), feature(paths[-1])
    matches = []
    for entry in bank:
        if not demo and entry["episode"] == episode:
            continue
        a, b = [feature(HERE / "references" / f) for f in entry["images"]]
        matches.append((.25*distance(first, a) + .75*distance(last, b), entry))
    if not matches:
        raise ValueError("No independent reference episode. Add references or use another episode.")
    return min(matches, key=lambda pair: pair[0])


def prompt(group, ref):
    example = ref["evidence"]
    if group != "C3":
        example += " Example scores in item order: " + json.dumps(ref[group]) + "."
    return (
        "There are SIX images. Images 1-2 are a retrieved teaching example, in time order. "
        "Images 3-6 are a SEPARATE target sequence, in time order. "
        "Goal: lift the red cube until its center is more than one cube width above the table. "
        "Items in order: " + " | ".join(ITEMS[group]) + ". "
        "Teaching example ONLY (1-2): " + example +
        " Now judge ONLY the target at image 6 using images 3-6. Do not copy the example. "
        "Use 0 for absent, 0.5 for partial, 1 for full; intermediate values allowed. "
        "Return only a JSON array of " + str(len(ITEMS[group])) + " numbers in item order."
    )


def generate(paths, text, group):
    base = Path(os.environ.get("VLM_HOME") or Path(os.environ["LOCALAPPDATA"]) / "RubricRobotRL").resolve()
    cmd = [base/"llama/llama-mtmd-cli.exe", "-m", base/"Qwen3VL-4B-Instruct-Q4_K_M.gguf",
           "--mmproj", base/"mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf", "-ngl", "99",
           "-t", "2", "-c", "4096", "-n", "64", "--temp", "0", "--no-warmup", "-p", text]
    # Relative ASCII names also work when the repo is in a Chinese desktop folder.
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        for i, path in enumerate(paths):
            name = f"image{i+1}.png"
            with Image.open(path) as im:
                im.convert("RGB").save(Path(tmp)/name)
            cmd.extend(["--image", name])
        proc = subprocess.run(cmd, cwd=tmp, capture_output=True, timeout=240)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-1200:])
    raw = proc.stdout.decode(errors="replace").strip()
    arrays = re.findall(r"\[[\d.,\s+-]+\]", raw)
    if len(arrays) != 1:
        raise ValueError(f"Review ambiguous output: {raw!r}")
    scores = json.loads(arrays[0])
    if len(scores) != len(ITEMS[group]) or not all(0 <= s <= 1 for s in scores):
        raise ValueError(raw)
    return dict(scores=scores, total=sum(scores)/len(scores), raw=raw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=[*ITEMS, "all"], default="C5")
    p.add_argument("--frames", type=Path, nargs=4)
    p.add_argument("--episode")
    p.add_argument("--demo", choices=["raised", "approach"])
    p.add_argument("--preview", action="store_true", help="Retrieve and print without model inference")
    args = p.parse_args()
    if args.demo:
        if args.frames or args.episode:
            p.error("Use --demo alone or supply --frames and --episode")
        indices = [27,37,47,57] if args.demo == "raised" else [0,10,20,30]
        args.frames = [HERE/"demo"/f"frame{i}.png" for i in indices]
        args.episode = "lift_demo_42"
    elif not args.frames or not args.episode:
        p.error("Supply --frames and --episode or choose --demo")
    dist, ref = retrieve(args.frames, args.episode, args.demo)
    images = [HERE/"references"/name for name in ref["images"]] + args.frames
    for group in ITEMS if args.group == "all" else [args.group]:
        text = prompt(group, ref)
        row = dict(mode="demo_only" if args.demo else "image_rag_v1", group=group,
                   episode=args.episode, reference=ref["id"], reference_episode=ref["episode"],
                   distance=dist, images=[str(x) for x in images], prompt=text)
        if not args.preview:
            start = time.monotonic()
            row.update(generate(images, text, group))
            row["seconds"] = round(time.monotonic()-start, 2)
            out = HERE.parent/"outputs"/"image_rag"
            out.mkdir(parents=True, exist_ok=True)
            with (out/(row["mode"]+".jsonl")).open("a", encoding="utf8") as f:
                f.write(json.dumps(row)+"\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
