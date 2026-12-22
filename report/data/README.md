# Evaluation and training data

40 policies, 100 test episodes each (4,000 in total). Evaluation seed 20001, the same 100 starts for every policy, 500 steps, deterministic actions, CPU, no VLM. An episode succeeds if the cube's lowest point rises more than 0 mm above the table after first touching it.

Group names: `C1` sparse, `C2` dense, `slow` C3-Low, `early` C3-Low at 250,000 steps, `fast` C3-High.

| File | Content |
|---|---|
| `evaluation.csv` | One row per test episode, with start hash and model SHA-256. `clear_steps` = steps off the table, `clear_dense` = C2 return with the 0 mm rule, `native_*` = robosuite's original 4 cm rule |
| `per_seed.csv`, `summary.csv` | One row per policy; mean and sample SD (`_sd`) per group. `*_4cm` columns use the original rule |
| `starts.npy` | The 100 initial observations |
| `baseline_training.csv` | Training return of every C1 and C2 episode |
| `c3_scores.csv` | All grades of C3-Low seeds 195546116 and 871736222 and of C3-High seeds 0, 5 and 10 |
| `c3_low_rewards.csv` | Rewards of C3-Low seeds 0-5, steps 250,001 to 1,250,000 |
| `training_audit.csv`, `grader_distance.csv`, `grasp_distance.csv`, `reaching_confusion.csv` | VLM grades compared with simulator state (two C3-Low seeds) |
| `grader_cost.csv` | VLM calls, latency and API-equivalent cost |
| `timing_episode.csv` | Cube clearance in the episode of Figure 5 |
