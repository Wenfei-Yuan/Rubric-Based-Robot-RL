# C3 五环境 SAC 模型与断点

本目录包含 Panda Lift 的 6 次独立训练。每个 seed 使用 5 个并行仿真环境、1 个 SAC 学习器，每个环境每 100 步由 Claude Haiku 5.5 评分一次。每次训练共 1,253,300 步、500,000 次梯度更新。Seed 4 保存了最终模型，停止时尚未完成最终评估。

| Seed | 最终模型 | 中间模型和训练断点 |
| --- | --- | --- |
| 0 | [model.zip](seed_0/model.zip) | [checkpoints](seed_0/checkpoints/) |
| 1 | [model.zip](seed_1/model.zip) | [checkpoints](seed_1/checkpoints/) |
| 2 | [model.zip](seed_2/model.zip) | [checkpoints](seed_2/checkpoints/) |
| 3 | [model.zip](seed_3/model.zip) | [checkpoints](seed_3/checkpoints/) |
| 4 | [model.zip](seed_4/model.zip) | [checkpoints](seed_4/checkpoints/) |
| 5 | [model.zip](seed_5/model.zip) | [checkpoints](seed_5/checkpoints/) |

## 下载与使用

最终模型保存在普通 Git 中，可单独下载。每个 `checkpoints/` 目录由 Git LFS 管理，包含以下文件。

- `model_XXXXXXX.zip` 共 25 个，从 50,000 到 1,250,000 步，每 50,000 步保存一次。
- `resume_0.zip` 对应 1,200,000 步，`resume_1.zip` 对应 1,250,000 步。两者均含模型、经验回放、随机数状态和训练进度。

只需要一个 seed 的断点时，可以在已有仓库根目录运行以下命令，按需替换 seed 编号。

```sh
git lfs pull --include="models/C3/seed_0/checkpoints/*"
```

使用 [c3_five.py](../../c3_five.py) 的五环境配置和 [c3_full.py](../../c3_full.py) 的 `restore` 读取完整断点。训练环境为 Python 3.12、Stable-Baselines3 2.7.1、PyTorch 2.7.1+cu126、robosuite 1.5.2 和 MuJoCo 3.3.7。加载含 Python 序列化对象的模型或断点前，请确认来源并核对 [SHA-256](SHA256SUMS.txt)。

[GitHub Release](https://github.com/Wenfei-Yuan/Rubric-Based-Robot-RL/releases/tag/c3-seeds-0-5-20261221) 也提供相同文件的打包下载，其中 `local/` 对应这里的 `checkpoints/`。
