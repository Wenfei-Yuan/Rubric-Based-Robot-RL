"""Paired Panda Lift SAC experiment. Both groups share the same training budget."""
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent / "outputs" / "lift_sac"
REWARD_SHAPING = {"C1": False, "C2": True}
SEEDS = tuple(range(10))
EVAL_SEED, ROLLOUTS = 20001, 50
HORIZON, WARMUP = 500, 3_300
EPOCHS, COLLECT, UPDATES = 500, 2_500, 1_000
STEPS = WARMUP + EPOCHS * COLLECT
ACTOR_LR, CRITIC_LR = 1e-3, 5e-4
CONTROLLER = "OSC_POSE"
ENV = dict(env_name="Lift", robots="Panda", control_freq=20, horizon=HORIZON,
           reward_scale=1.0, use_object_obs=True, use_camera_obs=False,
           has_renderer=False, has_offscreen_renderer=False, hard_reset=False,
           ignore_done=False)
SAC = dict(policy="MlpPolicy", device="cpu", policy_kwargs={"net_arch": [256, 256]},
           learning_rate=ACTOR_LR, batch_size=128, buffer_size=1_000_000,
           gamma=0.99, tau=0.005, ent_coef="auto", target_entropy="auto",
           learning_starts=WARMUP, train_freq=COLLECT, gradient_steps=UPDATES,
           target_update_interval=5)


def settings(group):
    """JSON-compatible record saved with every seed and checked on aggregation."""
    return dict(group=group, env=dict(ENV, reward_shaping=REWARD_SHAPING[group]),
                controller=CONTROLLER, sac=SAC, critic_lr=CRITIC_LR, epochs=EPOCHS,
                steps=STEPS, eval_seed=EVAL_SEED, episodes=ROLLOUTS)
