# C3 · Reaching, grasping and success

Score three items from a chronological image sequence. The reward rises by stage: reaching earns 10, grasping 40 and a lifted cube 100.

[Rubric overview and reward formula](../../RUBRICS.md) · [C4 goal rubric](../C4/README.md)

## Rubric

| Position | Item | Range | Question |
|---:|---|---|---|
| 1 | Reaching | [−1, 1] | How much closer or farther has the gripper moved relative to the red cube? Positive means closer, negative means farther, and zero means no significant change. |
| 2 | Grasping | {0, 1} | Is the gripper currently grasping the red cube? |
| 3 | Success | {0, 1} | Has the robot successfully lifted the red cube off the table? |

C3 reward = 100 if Success is 1, otherwise 10 × Reaching + 40 × Grasping (at most 50). It ranges from −10 to 100. The model still returns the three scores in this order; `c3_direct.reward` applies the weights.

## Prompt

The model receives the frames at steps t−100, t−50 and t, in that order.

```text
You are evaluating a robot performing a cube-lifting task.

You are given three chronological images:
the previous state, an intermediate state,
and the current state.

Evaluate the following criteria:

1. Reaching [-1, 1]:
How much closer or farther has the gripper moved
relative to the red cube?
Positive means closer, negative means farther,
and zero means no significant change.

2. Grasping {0, 1}:
Is the gripper currently grasping the red cube?

3. Success {0, 1}:
Has the robot successfully lifted the red cube
off the table?

Return only [reaching, grasping, success].
```

With image retrieval, two demonstration frames come first and the target frames become images 3, 4 and 5. The prompt then reads "Target images 3, 4 and 5 show, in order, …" and "From image 3 to image 5, how much closer …". The demonstration's C3 scores are given in the same order.

## Model

Training uses `claude-haiku-5-5` through Claude Code CLI 2.1.353 in print mode (`-p`) with a Claude Pro login. Each request runs with `--effort low`, no tools and no saved session. A reply must contain three numbers in range, or the model is asked again, up to two more times. Full settings are in [RUBRICS.md](../../RUBRICS.md#5-评分模型配置).

## Reward

```text
r_t = 100                                at every 100th step, if Success = 1
r_t = 10 × Reaching + 40 × Grasping      at every 100th step, if Success = 0
r_t = 0                                  at all other steps
```

No environment reward is added, and no difference between consecutive scores is used. Training configs record the reward (`reward`, `weights`, `lift_reward`, `reward_range`), so a run started under another C3 reward, such as the old mean of the three scores, cannot resume with this one.
