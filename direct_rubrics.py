"""Direct C3 reward for three-frame visual scoring. No simulator reward or PBRS."""
import io
from gymnasium import Wrapper
from PIL import Image
from lift_camera3 import configure, FRONT
from c3_direct import score, reward as c3_reward

class DirectRubrics(Wrapper):
    def __init__(self, env, scorer=score):
        super().__init__(env)
        self.scorer = scorer

    def frame(self):
        rgb = self.env.env.sim.render(width=512,height=384,camera_name="agentview")
        buf = io.BytesIO()
        Image.fromarray(rgb[::-1]).save(buf,format="PNG")
        return buf.getvalue()

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        configure(self.env.env.sim, **FRONT)
        self.frames = [self.frame()]
        self.t = 0
        return result

    def step(self, action):
        obs, _, done, truncated, info = self.env.step(action)
        self.t += 1
        reward = 0.
        if self.t % 50 == 0:
            self.frames.append(self.frame())
        if self.t % 100 == 0:
            scores = self.scorer(self.frames)
            reward = c3_reward(scores)
            info["rubrics"] = scores
            self.frames = self.frames[-1:]
        return obs, reward, done, truncated, info

if __name__ == "__main__":
    import argparse
    import os
    from c3_direct import OUT, server
    os.environ.setdefault("NUMBA_CACHE_DIR",str(OUT.parent/"cache"))
    from lift_sac import cfg, make_env, LiftSAC, torch, TrainFreq, TrainFrequencyUnit
    parser = argparse.ArgumentParser(description="C3 local direct-reward pilot")
    parser.add_argument("--steps",type=int,required=True)
    parser.add_argument("--seed",type=int,default=0)
    args = parser.parse_args()
    if args.steps < cfg.WARMUP+cfg.COLLECT or (args.steps-cfg.WARMUP)%cfg.COLLECT:
        parser.error("Use 3300 warmup steps plus one or more complete 2500-step blocks")
    dest = OUT/f"pilot_{args.seed}_{args.steps}"
    dest.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    cfg.ENV = dict(cfg.ENV,has_offscreen_renderer=True)
    with server():
        env = DirectRubrics(make_env(args.seed,"C1"))
        try:
            model = LiftSAC(env=env,seed=args.seed,**dict(cfg.SAC,buffer_size=min(args.steps+1,cfg.SAC["buffer_size"])))
            model.train_freq = TrainFreq(cfg.WARMUP,TrainFrequencyUnit.STEP)
            model.gradient_steps = 0
            model.learn(total_timesteps=cfg.WARMUP)
            model.train_freq = TrainFreq(cfg.COLLECT,TrainFrequencyUnit.STEP)
            model.gradient_steps = cfg.UPDATES
            model.learn(total_timesteps=args.steps-cfg.WARMUP,reset_num_timesteps=False)
            model.save(dest/"model.zip")
        finally:
            env.close()
