# Evaluating Rubric-Based Visual Rewards for Robot Reinforcement Learning

Wenfei Yuan, Zhenkai Gao · [Report (PDF)](report/report.pdf) · [LaTeX source](report/overleaf/main.tex) · [中文说明（旧版，含详细操作）](README_zh.md)

Can a robot learn from a rubric written in plain English? We train a simulated Franka Panda arm to lift a cube. In our main condition the only training reward comes from a vision-language model (VLM, Claude Haiku 5.5) that looks at a few camera frames and answers three questions. We compare this with the simulator's sparse and dense rewards.

![The Lift task with the cube lifted, seen by the grading camera](image_rag/three/references/804/front_400.png)

## Conditions

All conditions use the same Soft Actor-Critic (SAC) settings and the robosuite *Lift* task. The policy reads simulator state. Only the reward differs.

| Condition | Reward | Given |
|---|---|---|
| **C1 Sparse** | 1 while the cube is more than 4 cm above the table, otherwise 0 | every step |
| **C2 Dense** | robosuite's shaped reward for approaching, grasping and lifting | every step |
| **C3-Low** | VLM rubric | every 100 steps |
| **C3-High** | VLM rubric | every 20 steps, stopped at 250,000 steps |

The rubric asks for *Reaching* (−1 to 1), *Grasping* (0 or 1) and *Success* (0 or 1). The reward is 100 if Success is 1, otherwise 10 × Reaching + 40 × Grasping. Steps that are not graded receive 0, and the simulator reward is never added.

## Results

Every trained policy is tested on the same 100 starts (evaluation seed 20001, 500 steps, deterministic actions, no VLM). An episode succeeds if, after the cube has settled, its lowest point is ever **more than 0 mm** above the table. Values are mean ± SD across training seeds.

| Policy | Training steps | Seeds | Success (%) | C1 return | C2 return |
|---|---:|---:|---:|---:|---:|
| C1 Sparse | 1,253,300 | 10 | 6.9 ± 16.7 | 0.19 ± 0.52 | 3.1 ± 5.6 |
| C2 Dense | 1,253,300 | 10 | 96.5 ± 6.1 | 353.7 ± 80.2 | 385.8 ± 61.3 |
| C3-Low | 1,253,300 | 8 | 11.8 ± 11.8 | 0.67 ± 1.11 | 24.7 ± 32.3 |
| C3-High | 250,000 | 3 | 37.7 ± 40.8 | 2.12 ± 2.25 | 31.8 ± 40.0 |
| C3-Low, checkpoint | 250,000 | 9 | 12.9 ± 13.2 | 0.31 ± 0.34 | 4.8 ± 5.0 |

*C1 return* is the number of steps with the cube off the table. *C2 return* is the dense reward summed over the episode. Both use the 0 mm rule.

![Comparison of C1, C2 and C3-Low](report/figures/comparison.png)

**What we found**

1. **Rubric versus sparse reward: partly better.** Five of eight C3-Low policies learned to lift the cube, against two of ten for C1. The variation between seeds is too large to call the difference in success rate established.
2. **Rubric versus dense reward: far behind.** C3-Low earns 6% of the C2 policies' dense return and rarely holds the cube.
3. **More frequent grading looks promising but unstable.** With almost the same number of VLM grades and one fifth of the robot experience, C3-High reached a higher mean success rate. Its three seeds scored 32%, 81% and 0%.
4. **The grader is often wrong.** In two audited C3-Low runs the VLM reported a lifted cube 492 times, but the cube was off the table in only one of those frames. A rising training return did not always mean a better robot.

**Read the success rate with care.** It counts any clearance above 0 mm, even for one step. Under robosuite's original 4 cm rule the success rates are 0.7% (C1), 88.4% (C2), 0.5% (C3-Low) and 4.0% (C3-High). Results under both rules are in [per_seed.csv](report/data/per_seed.csv).

## Repository layout

| Path | Content |
|---|---|
| [experiment_config.py](experiment_config.py), [lift_sac.py](lift_sac.py), [baselines.py](baselines.py) | Shared SAC settings, environment and C1/C2 training |
| [c3_five.py](c3_five.py), [c3_full.py](c3_full.py) | C3-Low training with five simulators and asynchronous VLM grading |
| [results/C3/c3_fast.py](results/C3/c3_fast.py) | C3-High training script |
| [image_rag/three](image_rag/three) | Rubric prompt, 20 labelled example pairs and example retrieval |
| [results/C1](results/C1), [results/C2](results/C2) | Final models and training logs, seeds 0–9 |
| [models/C3](models/C3) | C3-Low models, seeds 0–5 (intermediate checkpoints in Git LFS) |
| [results/C3_low](results/C3_low) | C3-Low models, seeds 195546116 and 871736222, plus the 250,000-step model of the unfinished seed 1635862779 |
| [results/C3](results/C3) | C3-High models, grades and logs, seeds 0 (top level), 5 and 10 |
| [report/data](report/data) | Every test episode, summary tables and the data behind the figures |
| [report/analysis](report/analysis) | Evaluation and figure scripts |

## Installation

Use 64-bit Python 3.12. On Windows, keep the virtual environment in a path with only ASCII characters, because MuJoCo may fail to load the robot model otherwise.

```bash
git clone https://github.com/Wenfei-Yuan/Rubric-Based-Robot-RL.git
cd Rubric-Based-Robot-RL
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lift.txt pillow matplotlib
```

The checkpoints under `models/C3/seed_*/checkpoints` total several gigabytes. To clone without them, set `GIT_LFS_SKIP_SMUDGE=1` first. The final models are ordinary Git files and are always included.

## Reproducing the results

**Figures and tables from the stored data** (no simulator or VLM needed):

```bash
python report/analysis/analyze.py
```

**Testing all policies again** (CPU, about 3 minutes per batch of 10 blocks with 10 workers, 200 blocks in total):

```bash
git lfs pull --include="models/C3/seed_*/checkpoints/model_0250000.zip"
python report/analysis/evaluate.py --workers 10
python report/analysis/analyze.py report/data/blocks
```

**Training the baselines:**

```bash
python -u baselines.py --group C1 --all --workers 4
python -u baselines.py --group C2 --all --workers 4
```

**Training C3-Low.** `c3_five.py` has been run on Windows only and needs an NVIDIA GPU, a CUDA build of PyTorch and a logged-in Claude Code command-line client. The setup is described in [README_zh.md](README_zh.md).

```bash
python -u c3_five.py --seed 0 --start
```

**Training C3-High.** Copy `results/C3/c3_fast.py` to the repository root first. Our runs retrieved example images from the oblique camera, which is the behaviour of `c3_full.py` at commit `c3b2bd9`. Restore that version to repeat them exactly.

```bash
cp results/C3/c3_fast.py .
git checkout c3b2bd9 -- c3_full.py
python c3_fast.py --group C3 --seed 0 --cli "$(which claude)" \
  --folder outputs/c3f_s0 --store ~/c3f_s0 --stop-at 250000
```

One C3 run makes about 12,600 VLM calls, roughly $11 at public API prices in December 2026. VLM answers are not deterministic, so a repeated C3 run will differ even with the same seed. Physics results can also differ slightly between machines.

`extract.py`, `extract_release.py` and `audit_training.py` document how the logs were turned into `report/data`. They need raw training files that are not in this repository, namely the grade databases and replay buffers of seeds 195546116 and 871736222. The replay buffers of seeds 0–5 are in the [release](https://github.com/Wenfei-Yuan/Rubric-Based-Robot-RL/releases/tag/c3-seeds-0-5-20261221).

## Limitations

- C3 has fewer seeds than the baselines, and results vary strongly between seeds. We make no claims of statistical significance.
- C3-High was trained for one fifth of the steps of the other conditions.
- C3-Low seed 195546116 was graded from an oblique camera for its first 500,000 steps and from the front camera afterwards.
- We tested one task, one simulator, one VLM and one rubric. The policy itself reads simulator state, not images.

Model and checkpoint files contain Python-serialised objects. Load them only if you trust the source.
