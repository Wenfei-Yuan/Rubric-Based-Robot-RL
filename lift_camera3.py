"""Shared C3/C4 oblique camera and reproducible three-frame Lift test."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent / "outputs" / "camera3"
VIEW = (25, 28)
VIEWS = {"original": None, "20_25": (20,25), "25_28": VIEW, "45_40": (45,40)}


# C3 grader camera from 2026-12-21: head-on to the table, 15 degrees down, 1.3 m away. C4 keeps VIEW.
FRONT = dict(angles=(0, 15), look=(-0.1, 0.0, 1.0), distance=1.3)
FRONT_RECORD = dict(yaw=0, pitch=15, distance=1.3, look=[-0.1, 0.0, 1.0], width=512, height=384)


def configure(sim, angles=VIEW, look=(-.03, 0, .93), distance=.65):
    i = sim.model.camera_name2id("agentview")
    yaw, pitch = np.radians(angles)
    z = np.array([np.cos(yaw)*np.cos(pitch), np.sin(yaw)*np.cos(pitch), np.sin(pitch)])
    x = np.array([-np.sin(yaw), np.cos(yaw), 0])
    rot = Rotation.from_matrix(np.column_stack((x, np.cross(z,x), z)))
    sim.model.cam_pos[i] = np.asarray(look) + distance*z
    sim.model.cam_quat[i] = np.roll(rot.as_quat(), 1)
    sim.forward()


def test(seed=42):
    import os
    os.environ.setdefault("NUMBA_CACHE_DIR", str(OUT.parent/"cache"))
    import robosuite as suite
    root = OUT / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    env = suite.make("Lift", robots="Panda", initialization_noise=None, seed=seed,
                     has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
                     hard_reset=False, control_freq=20, horizon=500)
    plan = [(-.12,-.12,.08,-1),(-.12,0,.08,-1),(0,0,.08,-1),
            (0,0,0,-1),(0,0,0,1),(0,0,.10,1)]
    rows = []
    try:
        obs = env.reset()
        cube = obs["cube_pos"].copy()
        sim = env.sim
        i = sim.model.camera_name2id("agentview")
        pos, quat = sim.model.cam_pos[i].copy(), sim.model.cam_quat[i].copy()
        for t in range(501):
            if t:
                j = min(5, (t-1)//100 + (t>350))
                target = plan[j]
                move = np.clip(10*(cube+target[:3]-obs["robot0_eef_pos"]),-1,1)
                obs, *_ = env.step(np.r_[move,0,0,0,target[3]])
            if t%50:
                continue
            row = dict(step=t,offset_cm=((obs["robot0_eef_pos"]-obs["cube_pos"])*100).round(2).tolist(),
                       grasp=bool(env._check_grasp(gripper=env.robots[0].gripper, object_geoms=env.cube)),
                       success=bool(env._check_success()))
            rows.append(row)
            print(row, flush=True)
            for name, angles in VIEWS.items():
                if angles:
                    configure(sim, angles)
                else:
                    sim.model.cam_pos[i], sim.model.cam_quat[i] = pos, quat
                    sim.forward()
                a = sim.render(width=512,height=384,camera_name="agentview")[::-1]
                assert a.std()>1
                Image.fromarray(a).save(root/f"{name}_{t}.png")
    finally:
        env.close()
    (root/"truth.json").write_text(json.dumps(rows,indent=2))
    sheet = Image.new("RGB",(7*240,4*202),"#172331")
    for y,name in enumerate(VIEWS):
        for x,t in enumerate([0,100,200,300,350,400,500]):
            sheet.paste(Image.open(root/f"{name}_{t}.png").resize((240,180)),(240*x,202*y+22))
            ImageDraw.Draw(sheet).text((240*x+6,202*y+4),f"{name}   step {t}",fill="white")
    sheet.save(root/"comparison.png")
    preview(root)


def preview(root):
    clips = []
    labels = ["Initial approach", "Horizontal motion", "Depth motion", "Lower and grasp", "Lift"]
    sheet = Image.new("RGB",(960,5*264),"#162433")
    draw = ImageDraw.Draw(sheet)
    for n,label in enumerate(labels):
        frames = []
        for k in range(3):
            t = n*100 + 50*k
            path = root/f"25_28_{t}.png"
            frames.append(path.name)
            x,y = k*320,n*264
            draw.text((x+8,y+5),f"{label}    t = {t}",fill="white")
            sheet.paste(Image.open(path).resize((320,240)),(x,y+24))
        clips.append(frames)
    (root/"clips.json").write_text(json.dumps(clips,indent=2))
    sheet.save(root/"triplets.png")


if __name__=="__main__":
    import sys
    test(int(sys.argv[1]) if len(sys.argv)>1 else 42)


