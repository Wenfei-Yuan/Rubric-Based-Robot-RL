"""Test every frozen policy on the same 100 starts and log all metrics per episode.

python evaluate.py --workers 10      (from the training environment)
Each 20-episode block goes to report/data/blocks. analyze.py merges and checks them.
"""
import os, sys, time, argparse, io, json, csv, hashlib, zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=HERE.parent/'data'
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='1'
sys.path.insert(0,str(ROOT))
os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'outputs/cache'))
SEEDS=[195546116,871736222]
def model_path(group,seed):
    return {'C1':ROOT/f'results/C1/seed_{seed}/model.zip',
            'C2':ROOT/f'results/C2/seed_{seed}/model.zip',
            'slow':ROOT/(f'models/C3/seed_{seed}/model.zip' if seed<6 else f'results/C3_low/seed_{seed}/model.zip'),
            'early':ROOT/(f'models/C3/seed_{seed}/checkpoints/model_0250000.zip' if seed<6 else f'results/C3_low/seed_{seed}/model_0250000.zip'),
            'fast':ROOT/('results/C3/model_0250000.zip' if seed==0 else f'results/C3/seed_{seed}/model_0250000.zip')}[group]
def policies():
    for s in (0,5,10): yield 'fast',s
    for s in [*range(6),*SEEDS]: yield 'slow',s
    for s in range(10): yield 'C1',s
    for s in [*range(6),*SEEDS,1635862779]: yield 'early',s
    for s in range(10): yield 'C2',s

def evaluate(task):
    import numpy as np, torch
    from lift_sac import make_env, cfg
    from stable_baselines3.sac.policies import SACPolicy
    torch.set_num_threads(1)
    name,seed,lo,hi=task
    start_time=time.time()
    model=model_path(name,seed)
    out=DATA/'blocks'/f'{name}_{seed}_{lo:03d}.csv'
    digest=hashlib.sha256(model.read_bytes()).hexdigest()
    ref=np.load(DATA/'starts.npy',allow_pickle=False)
    if out.exists() and os.environ.get('RUBRIC_FRESH_EVAL')!='1':
        with out.open() as f: prior=list(csv.DictReader(f))
        if len(prior)==hi-lo and all(r['sha256']==digest for r in prior): return 'cached '+out.stem
    assert cfg.HORIZON==500 and cfg.EVAL_SEED==20001
    env=make_env(20001,'C2')
    try:
        with zipfile.ZipFile(model) as z:
            info=json.loads(z.read('data'))
            short=name in ('fast','early')
            steps=250000 if short else 1253300
            assert [info[k] for k in ('seed','num_timesteps','n_envs','_n_updates')]==[seed,steps,1 if name in ('C1','C2') else 5,98000 if short else 500000]
            policy=SACPolicy(env.observation_space,env.action_space,lambda _:1e-3,net_arch=[256,256],use_sde=False)
            policy.load_state_dict(torch.load(io.BytesIO(z.read('policy.pth')),weights_only=True,map_location='cpu'))
            policy.set_training_mode(False)
        for _ in range(lo): env.reset()
        rows=[]
        for ep in range(lo,hi):
            obs,_=env.reset()
            np.testing.assert_array_equal(obs,ref[ep])
            start=hashlib.sha256(obs.tobytes()).hexdigest()
            a=env.env
            g=a.sim.model.geom_name2id(a.cube.contact_geoms[0])
            table=a.model.mujoco_arena.table_offset[2]
            half=a.sim.model.geom_size[g]
            landed=False
            peak=-float('inf')
            first=hits=streak=longest=grabs=old=q20=q100=0
            dense=adjusted=0.
            for t in range(1,501):
                action,_=policy.predict(obs,deterministic=True)
                obs,reward,done,timeout,info=env.step(action)
                assert not done and timeout==(t==500) and 0<=reward<=1
                d=a.sim.data
                landed=landed or a.check_contact(a.cube,'table_collision')
                gap=1000*(d.geom_xpos[g,2]-np.abs(d.geom_xmat[g].reshape(3,3)[2])@half-table)
                if landed: peak=max(peak,gap)
                above=bool(d.body_xpos[a.cube_body_id,2]>table+0.04)
                assert (reward==1)==above
                old+=int(above)
                dense+=reward
                if landed and gap>0:
                    first=first or t
                    hits+=1
                    streak+=1
                    longest=max(longest,streak)
                    grabs+=int(a._check_grasp(a.robots[0].gripper,a.cube))
                    q20+=int(t%20==0)
                    q100+=int(t%100==0)
                    adjusted+=1
                else:
                    streak=0
                    if above:
                        dist=a._gripper_to_target(gripper=a.robots[0].gripper,target=a.cube.root_body,target_type='body',return_distance=True)
                        adjusted+=(1-np.tanh(10*dist)+0.25*a._check_grasp(a.robots[0].gripper,a.cube))/2.25
                    else: adjusted+=reward
            assert landed and bool(hits)==(peak>0) and bool(old)==bool(info['lifted'])
            rows.append(dict(group=name,seed=seed,steps=steps,episode=ep+1,eval_seed=20001,
                success=int(hits>0),clear_steps=hits,first=first or '',longest=longest,
                grasp_clear=grabs,peak_mm=peak,q20=q20,q100=q100,
                native_sparse=old,native_dense=dense,clear_dense=adjusted,start_hash=start,sha256=digest))
        with out.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        return f'{out.stem} {sum(r["success"] for r in rows)}/{len(rows)} in {time.time()-start_time:.1f}s'
    finally: env.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--fresh',action='store_true',help="recompute all policies instead of reusing checkable CSV blocks")
    args=parser.parse_args()
    (DATA/'blocks').mkdir(exist_ok=True,parents=True)
    if args.fresh: os.environ['RUBRIC_FRESH_EVAL']='1'
    jobs=[(g,s,lo,lo+20) for g,s in policies() for lo in range(0,100,20)]
    with ProcessPoolExecutor(args.workers) as pool:
        fut=[pool.submit(evaluate,j) for j in jobs]
        try:
            for f in as_completed(fut): print(f.result(),flush=True)
        except Exception:
            for j in fut: j.cancel()
            raise
