# C4 · Goal achievement

Judge only whether the goal is achieved in the final target frame. The model returns [1] or [0].

[goal.txt](goal.txt) · [Rubric overview and reward formula](../../RUBRICS.md) · [C3 rubric](../C3/README.md)

## Rubric

| Position | Item | Range |
|---:|---|---|
| 1 | Goal achieved | {0, 1} |

The goal is met only when the red cube's center is clearly more than one cube width above the tabletop. Approaching, touching, grasping or partially lifting the cube scores 0. Earlier frames only help interpret the final state.

## Prompt

The model receives the frames at steps t−100, t−50 and t, in that order. The text is stored in [goal.txt](goal.txt).

```text
The goal is to lift the red cube until its center is more than one cube width above the tabletop.

Evaluate whether the goal has been achieved in the final frame of the target sequence. Use the preceding frames only to help understand the final state.

The task is complete only when the red cube has clearly reached the required height. Approaching, touching, grasping, or partially lifting the cube does not constitute task completion.

Return [1] if the goal is achieved, or [0] otherwise.
Return only the JSON array without explanation.
```

With image retrieval, two demonstration frames come first and the demonstration's C4 score is given.

## Model

Training uses the same settings as C3: `claude-haiku-5-5` through Claude Code CLI 2.1.353 in print mode (`-p`) with a Claude Pro login, `--effort low`, no tools and no saved session. A reply other than [0] or [1] is asked again, up to two more times. Full settings are in [RUBRICS.md](../../RUBRICS.md#5-评分模型配置).

## Reward

```text
r_t = Goal achieved    at every 100th step
r_t = 0                at all other steps
```

No environment reward is added, and no difference between consecutive scores is used.
