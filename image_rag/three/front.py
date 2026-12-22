"""C3 retrieval with the front-camera demonstrations (references/<seed>/front_<t>.png).

Same library, labels, features and prompt as score.py; only the demonstration images change.
score.py is left untouched so C4's oblique settings and reference hash stay the same.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import json

from image_rag.three.score import HERE, TASKS, ITEMS, feature, distance, settings as oblique_settings
from lift_camera3 import FRONT_RECORD


@lru_cache(maxsize=1)
def bank():
    entries=[]
    for ref in json.loads((HERE/"library.json").read_text(encoding="utf8")):
        root=HERE/"references"/str(ref["seed"])
        pair=[(root/f"front_{t}.png").read_bytes() for t in (ref["end"]-100,ref["end"])]
        entries.append((ref,pair,feature(pair[0]),feature(pair[1])))
    return entries


def reference_for(frames,group="C3"):
    if len(frames)!=3:
        raise ValueError("Exactly three target frames required")
    a,b=feature(frames[0]),feature(frames[-1])
    ref,pair,_,_=min(bank(),key=lambda e:distance(a,e[2])+distance(b,e[3]))
    prompt=("Images 1 and 2 are the start and end of a separate demonstration. "
            "Its scores in the requested order are "+json.dumps(ref[group])+". "
            "Evaluate ONLY images 3, 4 and 5, a new sequence in chronological order. "
            "Current means image 5. Use only these images. Do not use tools.\n\n"+TASKS[group])
    return prompt, f"{ref['seed']}_{ref['end']}",pair


def settings(group="C3"):
    digest=hashlib.sha256(Path(__file__).read_bytes())
    digest.update((HERE/"score.py").read_bytes())
    for ref,pair,_,_ in bank():
        digest.update(json.dumps(ref,sort_keys=True).encode())
        for data in pair:
            digest.update(data)
    return dict(oblique_settings(group),reference_sha256=digest.hexdigest(),camera=FRONT_RECORD)
