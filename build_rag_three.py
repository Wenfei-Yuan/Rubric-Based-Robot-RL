"""Produce independent demonstrations: the oblique view (C4), or with --front the C3 front view."""
import sys
from pathlib import Path
from c3_offline_scenes import a,b,g,h,generate
from lift_camera3 import FRONT
if __name__=="__main__":
    out=Path(__file__).resolve().parent/"image_rag"/"three"/"references"
    view=dict(camera=FRONT,prefix="front") if "--front" in sys.argv else {}
    generate(801,[a,b,g,h,h],out,**view)
    generate(802,[b,a,(0,0,16,-1),(0,0,16,-1),(0,0,12,-1)],out,**view)
    generate(803,[a,(0,-12,8,-1),a,(0,0,4,-1),(0,0,4,-1)],out,**view)
    generate(804,[b,g,(0,0,1,1),h,(0,0,10,-1)],out,**view)
