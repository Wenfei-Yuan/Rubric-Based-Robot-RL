"""Check three-frame RAG, signed scores and replay without any paid calls."""
from c3_full import DirectRagStream, cfg, make_env, clock, np, ThreadPoolExecutor
from c3_train_10k import parse_scores
from image_rag.three.score import reference_for
from types import SimpleNamespace
from pathlib import Path

def check():
    assert parse_scores("[-0.6,1,0]",3,reaching=True)==[-.6,1,0]
    for raw in ("[1,0,0.5]","[0,0]","[1.4,0,0]"):
        try: parse_scores(raw,3,reaching=True)
        except ValueError: continue
        raise AssertionError(raw)
    pairs=set()
    for s in [202,*range(301,308)]:
        for t in range(100,501,100):
            frames=[Path(f"outputs/camera3/{s}/25_28_{i}.png").read_bytes() for i in (t-100,t-50,t)]
            a,b=[reference_for(frames,g) for g in ("C3","C4")]
            assert a[1:]==b[1:] and len(a[2])==2
            pairs.add(a[1])
    print("40 matched, reference IDs",pairs,flush=True)
    cfg.ENV=dict(cfg.ENV,has_offscreen_renderer=True)
    clips={}
    def fake(t,origin,frames):
        clips[t]=frames
        return dict(score=-.2 if t==100 else .5,attempts=[])
    with ThreadPoolExecutor(2) as pool:
        env=DirectRagStream(make_env(0,"C1"),pool,fake)
        try:
            env.reset()
            rb=SimpleNamespace(buffer_size=500,pos=0,rewards=np.zeros((500,1)))
            for t in range(1,601):
                _,r,_,timeout,_=env.step(np.zeros(7))
                assert r==0
                rb.rewards[(t-1)%500,0]=r
                if timeout: env.reset()
                if t in (200,500,600):
                    rb.pos=t%500
                    env.label(SimpleNamespace(num_timesteps=t,replay_buffer=rb))
                    assert rb.rewards[(t-1)%500,0]==.5
                    if t==200: assert rb.rewards[99,0]==-.2
            assert len(clips)==6 and clips[200][-1]==clips[300][0] and clips[500][-1]!=clips[600][0]
            print("PASS replay and reset")
        finally:
            env.close()

if __name__=="__main__":
    check()
