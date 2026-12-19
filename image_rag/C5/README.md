# C5 · Process-aware scoring

Judge how the gripper engages, lifts and controls the cube, then check the target height. Give each item equal weight. For example, a secure grasp with the cube still resting on the table earns 0.25 in the teaching example below.

[English prompts for all four scenes](prompts.json) · [Shared retrieval method](../README.md) · [Scoring code](../score.py)

## Model input and output

Images 1 and 2 show the retrieved example. Images 3 through 6 show the target episode in chronological order. Score image 6 using the preceding target frames for context. Return a JSON array in the order below. Each score ranges from 0 to 1.

| Position | Item | Weight |
|---:|---|---:|
| 1 | Fingers securely engage cube | 25% |
| 2 | Controlled lift with gripper | 25% |
| 3 | Sustained control across raised frames | 25% |
| 4 | Target height reached | 25% |

## Reference library

Each request uses one row. The four examples come from the same scripted demonstration. Use separate episodes for evaluation.

| Scene | First frame | Last frame | Evidence | Example scores |
|---|---|---|---|---|
| approach | ![approach start](../references/frame0.png) | ![approach end](../references/approach.png) | The open fingers are above the cube. The cube stays on the table. | `[0, 0, 0, 0]` |
| lower | ![lower start](../references/approach.png) | ![lower end](../references/lower.png) | The open fingers descend around the cube. A visible gap remains. Alignment alone is not a grasp. | `[0, 0, 0, 0]` |
| grasp | ![grasp start](../references/lower.png) | ![grasp end](../references/grasp.png) | Both fingers close around the cube. Its position relative to the table is unchanged. No lift yet. | `[1, 0, 0, 0]` |
| raised | ![raised start](../references/frame47.png) | ![raised end](../references/lift.png) | The cube is above the target, held between closed fingers in both views. The grip is maintained after lifting. | `[1, 1, 1, 1]` |

## Preview without inference

Run from the repository root with NumPy and Pillow installed. The demo reuses reference footage and only checks the input format.

```sh
python image_rag/score.py --demo raised --group C5 --preview
```

## Preview a separate episode

Replace the episode identifier and four image paths with your own. The retrieval code excludes matching episode identifiers.

```sh
python image_rag/score.py --episode run02_ep07 --frames a.png b.png c.png d.png --group C5 --preview
```
