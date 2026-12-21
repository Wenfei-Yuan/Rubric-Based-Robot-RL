"""Produce independent demonstrations in the same oblique camera as training."""
from pathlib import Path
from c3_offline_scenes import a,b,g,h,generate
if __name__=="__main__":
    out=Path(__file__).resolve().parent/"image_rag"/"three"/"references"
    generate(801,[a,b,g,h,h],out)
    generate(802,[b,a,(0,0,16,-1),(0,0,16,-1),(0,0,12,-1)],out)
    generate(803,[a,(0,-12,8,-1),a,(0,0,4,-1),(0,0,4,-1)],out)
    generate(804,[b,g,(0,0,1,1),h,(0,0,10,-1)],out)
