"""Render the first rag_three frame of one environment, to compare Colab (OSMesa) with Windows.

    python colab_c4/render_check.py SEED OUT.png
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("LOCALAPPDATA", str(ROOT))  # vlm_check reads it at import; absent on Linux

import hashlib
import io

from PIL import Image

from c3_full import cfg, make_env
from lift_camera3 import configure

seed, out = int(sys.argv[1]), Path(sys.argv[2])
cfg.ENV = dict(cfg.ENV, has_offscreen_renderer=True)
env = make_env(seed, "C1")
try:
    env.reset()
    configure(env.env.sim)
    rgb = env.env.sim.render(width=512, height=384, camera_name="agentview")
    buf = io.BytesIO()
    Image.fromarray(rgb[::-1]).save(buf, format="PNG")
    out.write_bytes(buf.getvalue())
    print("RENDER_OK", rgb.shape, round(float(rgb.mean()), 3), hashlib.sha256(buf.getvalue()).hexdigest()[:16])
finally:
    env.close()
