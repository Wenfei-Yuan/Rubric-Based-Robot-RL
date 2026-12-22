# Rubric-Based Robot RL: `zhenkai` branch

Can a robot learn from a rubric written in plain English? We train a simulated Franka Panda arm to lift a cube (robosuite *Lift*, SAC) and compare the simulator's sparse and dense rewards with a reward given by a vision-language model (VLM) that looks at camera frames.

This branch holds one set of runs and their raw results: the sparse baseline (C1), the high-frequency VLM runs (C3, graded every 20 steps), one run of a binary VLM reward (C4) and an earlier offline test of VLM grading. The full project, the report and the unified evaluation are on [`main`](https://github.com/Wenfei-Yuan/Rubric-Based-Robot-RL/tree/main).

[中文说明（旧版）](README_zh.md). The notes inside `results/` are written in Chinese.

## Results on this branch

| Folder | Reward | Seeds | Training steps | Success (%), this branch's test |
|---|---|---:|---:|---|
| [results/C1](results/C1) | Sparse: 1 while the cube is more than 4 cm above the table | 10 (0–9) | 1,253,300 | 0.4 ± 1.3 |
| [results/C3](results/C3) | VLM rubric, every 20 steps | 3 (0, 5, 10) | 250,000 | 4.7 ± 4.2 (seeds: 8, 6, 0) |
| [results/C4](results/C4) | VLM yes/no "goal reached", every 100 steps | 1 (0) | 500,000 | 0 (notes only, no model or data files) |

**This branch's test:** 50 episodes, evaluation seed 20001, deterministic actions, robosuite's original success rule (cube centre more than 4 cm above the table). Values are mean ± sample SD across seeds.

### The same C1 and C3 policies under the unified test on `main`

The report uses a different test: 100 shared start states, where an episode succeeds if the cube's lowest point ever rises **more than 0 mm** above the table.

| Policy | Success (%), 0 mm rule | Success (%), 4 cm rule |
|---|---|---|
| C1 Sparse (10 seeds) | 6.9 ± 16.7 | 0.7 |
| C3, every 20 steps (3 seeds) | 37.7 ± 40.8 (seeds: 32, 81, 0) | 4.0 |

The two tables differ because of the success rule and the number of episodes. A lift under the 0 mm rule can last a single step. For C2 (dense reward) and C3 graded every 100 steps, see `main`.

## The VLM reward (C3)

The VLM (`claude-haiku-5-5`, low effort, through the Claude Code command-line client) receives two retrieved example frames and three frames from t−20, t−10 and t, and answers:

| Criterion | Score | Question |
|---|---|---|
| Reaching | −1 to 1 | Did the gripper move closer to or farther from the cube? |
| Grasping | 0 or 1 | Is the gripper grasping the cube? |
| Success | 0 or 1 | Has the cube been lifted off the table? |

The reward is 100 if Success is 1, otherwise 10 × Reaching + 40 × Grasping. Steps that are not graded get 0, and the simulator reward is never added. The graded frames come from a front camera. The retrieved example frames come from an oblique camera.

![C3 training reward for seeds 0, 5 and 10](results/C3/c3_seeds_reward.png)

## Things to keep in mind

- Three C3 seeds differ widely, so these results are preliminary. We make no claim of statistical significance.
- Successful C3 episodes were brief. None held the cube stably.
- The VLM's grades did not always match the simulator. Seed 10 received 98 "lifted" grades in training and scored 0 in the test.
- Seed 10 stopped at about 80,000 steps after malformed VLM replies. It was resumed from the 50,000-step checkpoint with the retry logic extended.
- Training curves had not levelled off at 250,000 steps.

## Files

Each C1 seed folder holds `config.json`, `result.json`, `evaluation.csv`, `train.monitor.csv`, `starts.npy` and `model.zip`. Each C3 seed (seed 0 at the top level, seeds 5 and 10 in subfolders) holds:

| File | Content |
|---|---|
| `config.json` | Run settings |
| `scores.csv` | Every VLM grade |
| `training_loss.csv` | SAC losses |
| `evaluation_0250000.csv`, `eval_0250000.json` | The 50 test episodes and their summary |
| `model_0250000.zip` | Final SAC model |

Models load with `stable_baselines3.SAC.load`. They contain Python-serialised objects, so load them only if you trust the source.

[results/qwen_scoring](results/qwen_scoring) records an offline test of an open VLM (Qwen3-VL-4B) as a grader. No policy was trained with those scores.

## Running C3

[results/C3/c3_fast.py](results/C3/c3_fast.py) builds on the training code on `main`, so it does not run from this branch alone. Install the requirements as described in the `main` README, then from a `main` checkout:

```bash
git show origin/zhenkai:results/C3/c3_fast.py > c3_fast.py
git checkout c3b2bd9 -- c3_full.py
python c3_fast.py --group C3 --seed 0 --cli "$(which claude)" \
  --folder outputs/c3f_s0 --store ~/c3f_s0 --stop-at 250000
```

It needs a logged-in Claude Code client, and one seed makes about 12,700 VLM calls. Our runs were on Ubuntu with CPU training and a small local Linux compatibility patch that is not in this repository. VLM replies are not deterministic, so a repeated run will differ.
