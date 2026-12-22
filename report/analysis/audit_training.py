"""Compare grader judgements with simulator state for the two completed C3-Low runs.

Reads the final 1.0M transitions kept in each replay buffer (read-only). The cube
dimensions are fixed by the environment seed, so each environment is rebuilt to get them.
"""
import csv, json, sqlite3, sys, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lift_sac import make_env
STORE = Path.home() / "PandaLiftLocal/C3_Haiku/c3_five/train"
OUT = Path(__file__).resolve().parents[1] / "data"
TABLE = 0.8

def columns(z, name, cols):
    with z.open(name + ".npy") as f:
        np.lib.format.read_magic(f)
        shape, fortran, dt = np.lib.format.read_array_header_1_0(f)
        assert not fortran
        row = int(np.prod(shape[1:])); n = 5000; out = []
        for i in range(0, shape[0], n):
            k = min(n, shape[0] - i)
            a = np.frombuffer(f.read(k * row * dt.itemsize), dt).reshape((k,) + shape[1:])
            out.append(a[..., cols].copy())
    return np.concatenate(out)

def cube_size(seed):
    env = make_env(seed, "C1")
    try:
        env.reset()
        a = env.env
        g = a.sim.model.geom_name2id(a.cube.contact_geoms[0])
        size = a.sim.model.geom_size[g].copy()
        for _ in range(3):
            env.reset()
            assert np.array_equal(size, a.sim.model.geom_size[g])
        return size
    finally:
        env.close()

rows = []
for seed in (195546116, 871736222):
    half = np.array([cube_size(seed + i) for i in range(5)])
    with zipfile.ZipFile(STORE / f"seed_{seed}/resume_1.zip") as z:
        end = json.loads(z.read("state.json"))["steps"] // 5
        o = columns(z, "next_observations", list(range(7))).astype(float)
    start = end - len(o)
    o = o[np.arange(start, end) % len(o)]
    zc, q = o[..., 2] - TABLE, o[..., 3:7]
    x, y, zz, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    v = np.abs(np.stack([2*(x*zz - w*y), 2*(y*zz + w*x), 1 - 2*(x*x + y*y)], -1))
    gap = 1000 * (zc - (v * half[None]).sum(-1))          # mm above the table
    E = len(o) // 500
    gap = gap.reshape(E, 500, 5)
    print(seed, "half sizes mm\n", (1000*half).round(3), "\nmedian gap by env (expect about -0.2)", np.median(gap, (0, 1)).round(3))
    # Ignore the initial drop: count only after the first step in contact.
    landed = np.maximum.accumulate(gap <= 0, axis=1)
    off = landed & (gap > 0)
    scores = []
    for e in range(5):
        db = STORE / f"seed_{seed}/env_{e}/scores.sqlite"
        with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as c:
            scores.append([json.loads(r)["scores"] for _, r in
                           c.execute("SELECT t,record FROM calls WHERE t>? AND t<=? ORDER BY t", (start, end))])
    s = np.array(scores).transpose(1, 0, 2).reshape(E, 5, 5, 3)   # episode, query, env, item
    said = s[..., 2] == 1
    at = off[:, 99::100]
    window = off.reshape(E, 5, 100, 5).any(2)
    r = dict(seed=seed, episodes=E*5, judgements=said.size, judged_lift=int(said.sum()),
             judged_grasp=int((s[..., 1] == 1).sum()),
             off_table_at_query=int(at.sum()), judged_and_off=int((at & said).sum()),
             judged_and_off_in_window=int((window & said).sum()),
             judged_gap_over_1mm=int(((gap[:, 99::100] > 1) & said).sum()),
             episodes_off_table=int(off.any(1).sum()),
             captured_100=int(at.any(1).sum()), captured_20=int(off[:, 19::20].any(1).sum()))
    half_way = E // 2
    for name, sl in (("first_half", slice(0, half_way)), ("second_half", slice(half_way, E))):
        r["off_episodes_" + name] = int(off[sl].any(1).sum())
        r["judged_lift_" + name] = int(said[sl].sum())
    rows.append(r); print(json.dumps(r, indent=1))
with (OUT / "training_audit.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
