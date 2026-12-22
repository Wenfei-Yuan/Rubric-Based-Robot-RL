"""Generate held-out C3 three-frame episodes. No labels are rendered."""
import os,json
from lift_camera3 import configure, OUT
os.environ.setdefault("NUMBA_CACHE_DIR",str(OUT.parent/"cache"))
import robosuite as suite
import numpy as np
from PIL import Image

# Targets in centimetres relative to initial cube, with gripper command.
a=(0,0,8,-1)
b=(0,0,0,-1)
g=(0,0,0,1)
h=(0,0,10,1)
plans={
301:[a,b,g,h,h],
302:[a,(-12,0,8,-1),(-12,12,8,-1),(-12,12,8,-1),a],
303:[b,g,(0,0,1,1),h,(0,0,10,-1)],
304:[a,(0,-12,8,-1),(0,-12,18,-1),(0,-12,8,-1),a],
305:[b,a,(0,0,16,-1),(0,0,16,-1),(-14,0,16,-1)],
306:[b,g,h,g,b],
307:[a,(0,2,8,-1),(0,6,8,-1),(0,6,7,-1),(0,6,10,-1)]
}
def generate(seed, plan, out=OUT, camera=None, prefix="25_28"):
    """camera: lift_camera3.configure() arguments; None is the oblique 25/28 view."""
    root=out/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    env=suite.make("Lift",robots="Panda",initialization_noise=None,seed=seed,has_renderer=False,
                   has_offscreen_renderer=True,use_camera_obs=False,hard_reset=False,control_freq=20,horizon=500)
    try:
        obs=env.reset()
        configure(env.sim,**(camera or {}))
        cube=obs["cube_pos"].copy()
        rows=[]
        for t in range(501):
            if t:
                p=plan[(t-1)//100]
                move=np.clip(10*(cube+np.array(p[:3])/100-obs["robot0_eef_pos"]),-1,1)
                obs,*_=env.step(np.r_[move,0,0,0,p[3]])
            if t%50: continue
            im=env.sim.render(width=512,height=384,camera_name="agentview")[::-1]
            assert im.std()>1
            Image.fromarray(im).save(root/f"{prefix}_{t}.png")
            rows.append(dict(step=t,offset_cm=((obs["robot0_eef_pos"]-obs["cube_pos"])*100).tolist(),
                        grasp=bool(env._check_grasp(gripper=env.robots[0].gripper,object_geoms=env.cube)),
                        success=bool(env._check_success())))
        (root/("truth.json" if prefix=="25_28" else f"truth_{prefix}.json")).write_text(json.dumps(rows,indent=2))
        print(seed,[tuple([round(np.linalg.norm(r["offset_cm"]),2),int(r["grasp"]),int(r["success"])]) for r in rows[::2]],flush=True)
    finally:
        env.close()

if __name__ == "__main__":
    for seed, plan in plans.items():
        generate(seed, plan)

