"""One retrieved pair + three target frames. The search never reads simulator state."""
from functools import lru_cache
from pathlib import Path
import hashlib
import io
import json

import numpy as np
from PIL import Image
from c3_direct import PROMPT

HERE=Path(__file__).resolve().parent
GOAL=(HERE.parent/"C4"/"goal.txt").read_text(encoding="ascii").strip()
TASKS={"C3":PROMPT.replace("You are given three chronological images:",
                          "Target images 3, 4 and 5 show, in order,").replace(
                          "How much closer", "From image 3 to image 5, how much closer"),
       "C4":GOAL}
ITEMS={"C3":["Reaching","Grasping","Success"],"C4":["Goal achieved"]}

def feature(data):
    with Image.open(io.BytesIO(data)) as im:
        rgb=np.asarray(im.convert("RGB").resize((96,72)),dtype=np.float32)/255
    r,g,b=rgb.transpose(2,0,1)
    y,x=np.where((r>.25)&(r>1.45*g)&(r>1.45*b))
    return rgb[:,12:84], np.array([x.mean()/96,y.mean()/72]) if len(x)>=3 else None

def distance(a,b):
    scene=np.abs(a[0]-b[0]).mean()
    if a[1] is None or b[1] is None:
        return float(scene)
    return float(scene + np.linalg.norm(a[1]-b[1]))

@lru_cache(maxsize=1)
def bank():
    entries=[]
    for ref in json.loads((HERE/"library.json").read_text(encoding="utf8")):
        root=HERE/"references"/str(ref["seed"])
        pair=[(root/f"25_28_{t}.png").read_bytes() for t in (ref["end"]-100,ref["end"])]
        entries.append((ref,pair,feature(pair[0]),feature(pair[1])))
    return entries

def reference_for(frames,group):
    if len(frames)!=3:
        raise ValueError("Exactly three target frames required")
    a,b=feature(frames[0]),feature(frames[-1])
    # Give both endpoints equal weight so movement direction matters.
    ref,pair,_,_=min(bank(),key=lambda e:distance(a,e[2])+distance(b,e[3]))
    prompt=("Images 1 and 2 are the start and end of a separate demonstration. "
            "Its scores in the requested order are "+json.dumps(ref[group])+". "
            "Evaluate ONLY images 3, 4 and 5, a new sequence in chronological order. "
            "Current means image 5. Use only these images. Do not use tools.\n\n"+TASKS[group])
    return prompt, f"{ref['seed']}_{ref['end']}",pair

def settings(group):
    digest=hashlib.sha256(Path(__file__).read_bytes())
    for ref,pair,_,_ in bank():
        digest.update(json.dumps(ref,sort_keys=True).encode())
        for data in pair:
            digest.update(data)
    items=ITEMS[group]
    return dict(group=group,items=items,weights=[1/len(items)]*len(items),base=None,
                reward="direct mean at query, zero otherwise",prompt=TASKS[group],
                target_offsets=[-100,-50,0],reference_frames=2,reference_sha256=digest.hexdigest(),
                camera=dict(yaw=25,pitch=28,distance=.65,width=512,height=384))
