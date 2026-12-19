# C3 · Holistic progress

Estimate overall progress toward lifting the red cube. Return one score. The example supplies visual evidence only. The model sees no example scores or scoring checklist.

[English prompts for all four scenes](prompts.json) · [Shared retrieval method](../README.md) · [Scoring code](../score.py)

## Model input and output

Images 1 and 2 show the retrieved example. Images 3 through 6 show the target episode in chronological order. Score image 6 using the preceding target frames for context. Return a JSON array in the order below. Each score ranges from 0 to 1.

| Position | Item | Weight |
|---:|---|---:|
| 1 | Overall task progress | 100% |

## Reference library

Each request uses one row. The four examples come from the same scripted demonstration. Use separate episodes for evaluation.

| Scene | First frame | Last frame | Evidence |
|---|---|---|---|
| approach | ![approach start](../references/frame0.png) | ![approach end](../references/approach.png) | The open fingers are above the cube. The cube stays on the table. |
| lower | ![lower start](../references/approach.png) | ![lower end](../references/lower.png) | The open fingers descend around the cube. A visible gap remains. Alignment alone is not a grasp. |
| grasp | ![grasp start](../references/lower.png) | ![grasp end](../references/grasp.png) | Both fingers close around the cube. Its position relative to the table is unchanged. No lift yet. |
| raised | ![raised start](../references/frame47.png) | ![raised end](../references/lift.png) | The cube is above the target, held between closed fingers in both views. The grip is maintained after lifting. |

## Preview without inference

Run from the repository root with NumPy and Pillow installed. The demo reuses reference footage and only checks the input format.

```sh
python image_rag/score.py --demo raised --group C3 --preview
```

## Preview a separate episode

Replace the episode identifier and four image paths with your own. The retrieval code excludes matching episode identifiers.

```sh
python image_rag/score.py --episode run02_ep07 --frames a.png b.png c.png d.png --group C3 --preview
```
