# Rubric-Based-Robot-RL

在 robosuite **Panda Lift** 上比较原生稀疏奖励 C1 与原生密集奖励 C2。每组用种子 0–9 从零训练 10 个 SAC。两个组共用 [训练配置](experiment_config.py) 和 [SAC 实现](lift_sac.py)，唯一改变的环境参数是 `reward_shaping`。训练只用环境返回的奖励，无示范、预训练权重、相机或视觉评分。

## 队友运行 C1

[在 Colab 打开 C1](https://colab.research.google.com/github/Wenfei-Yuan/Rubric-Based-Robot-RL/blob/main/outputs/share/C1_Colab.ipynb) · [查看 Notebook](https://github.com/Wenfei-Yuan/Rubric-Based-Robot-RL/blob/main/outputs/share/C1_Colab.ipynb) · [下载完整训练包](https://github.com/Wenfei-Yuan/Rubric-Based-Robot-RL/raw/refs/heads/main/outputs/share/Lift_C1.zip)

**只负责 C1 时，运行下面的 C1 命令即可。** C2 由另一端独立训练。所有命令都在解压后的目录或仓库根目录执行。请用 64 位 Python 3.12，Windows 上建议虚拟环境路径使用英文字符。

### Windows PowerShell

首次安装依赖。虚拟环境放在用户目录下，无需激活。

```powershell
$py = "$env:LOCALAPPDATA\RubricRobotRL\venv\Scripts\python.exe"
py -3.12 -m venv "$env:LOCALAPPDATA\RubricRobotRL\venv"
& $py -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements-lift.txt
```

一次提交 C1 的 10 个种子，最多同时运行 4 个进程。其余种子自动排队。训练在前台运行，请保持终端开启并避免电脑休眠。若重新打开 PowerShell，请先重新设置 `$py`。

```powershell
& $py -X utf8 -u baselines.py --group C1 --all --workers 4
```

也可直接调用 `./start_baselines.ps1 -Group C1 -Workers 4`。两种入口任选一个。同一目录中不要重复启动同一组、同一种子。

### Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-lift.txt
python -u baselines.py --group C1 --all --workers 4
```

### 分给多台机器或 Colab

下面是与当前 C2 一致的分配示例。**全量运行和分机运行任选一种。** 每一行只在对应的一台机器执行。使用已安装依赖的 Python，Windows 可把 `python` 换成 `& $py`。

| 位置 | 种子 | 命令 |
|---|---|---|
| 本机 | 0、1、2、3 | `python -u baselines.py --group C1 --seeds 0 1 2 3 --workers 4` |
| Colab A | 4、5、8 | `python -u baselines.py --group C1 --seeds 4 5 8 --workers 3` |
| Colab B | 6、7、9 | `python -u baselines.py --group C1 --seeds 6 7 9 --workers 3` |

使用交付包里的 `C1_Colab.ipynb` 时，分别在两个独立的 CPU 会话里选 A 和 B。按顺序运行单元，在正式训练单元勾选 `RUN_FULL`。默认会请求挂载自己的 Google Drive 并保存到 `MyDrive/Lift_SAC/分组/C1/`。也可关闭挂载，在会话回收前下载结果。将每份结果压缩包内的 `seed_编号` 目录合并到本机 `outputs/lift_sac/C1/` 下。

### 运行检查和进度

- 可选短测用 `python baselines.py --group C1 --check`。临时种子 100 跑一次预热、一个完整训练轮次、保存与重载、两回合评估。临时文件自动清理。
- `--workers` 是同时运行的独立训练进程上限，默认 1。每个进程有独立的网络和经验池。内存不足时调低并发即可，训练预算保持相同。
- 每个种子在 `outputs/lift_sac/C1/seed_0/` 这样的目录中写入 `console.log` 和 `train.monitor.csv`。监控表的 `r` 是回合回报，`l` 是步数，`lifted` 表示该回合是否曾成功。C1 初期长时间零回报是可能的。
- 完成后写入 `model.zip`、`evaluation.csv`、`starts.npy`、`config.json` 和 `result.json`。同一命令重跑时校验并跳过已完成种子，中断种子从头重训。请保持配置一致。
- 如需独立复现 C2，可将命令的 `--group C1` 改成 `--group C2`，结果写入 `outputs/lift_sac/C2/`。

## 正式实验参数

| 项目 | 统一设置 |
|---|---|
| 环境 | robosuite 1.5.2，MuJoCo 3.3.7，Panda Lift，OSC_POSE，20 Hz |
| 状态与动作 | 60 维本体和物体状态，7 维连续动作，关闭渲染与相机，hard_reset=False |
| 奖励 | C1 为 reward_shaping=False，C2 为 True，reward_scale=1.0 |
| Horizon | 训练和评估均为 500 步，成功后继续，时间上限按截断处理 |
| 每个种子 | 随机预热 3,300 步，再跑 500 轮，每轮采样 2,500 步并更新 1,000 次 |
| 总计 | 每种子 1,253,300 个训练步，500,000 次梯度更新，每组共 12,533,000 个训练步 |
| SAC | Stable-Baselines3 2.7.1，MlpPolicy，Actor 与两个 Q 网络均为 [256, 256]，ReLU，Adam，CPU |
| 学习率 | Actor 0.001，Critic 0.0005，log α 0.001，恒定学习率 |
| 熵 | 自动调节，α 初值 1，目标熵 −7 |
| 经验池与批量 | 1,000,000 条，batch size 128 |
| 折扣和软更新 | γ = 0.99，τ = 0.005，每 5 次梯度更新一次目标网络 |
| 评估 | 每个最终模型独立新建评估环境，种子 20001 初始化一次，连续重置 50 次，确定性动作 |

训练日程采用 [robosuite 论文 §3.2](https://arxiv.org/html/2009.12293v3#S3.SS2) 报告的 500 轮，采样和更新频率、网络及学习率参考 [官方 Panda Lift 配置](https://github.com/ARISE-Initiative/robosuite-benchmark/blob/master/runs/Lift-Panda-OSC-POSE-SEED17/Lift_Panda_OSC_POSE_SEED17_2020_09_13_00_26_56_0000--s-0/variant.json)。SB3 每次训练会统一重设学习率，本实现随后单独调整 Critic。预热与正式采样分两阶段，首次梯度更新发生在第 5,800 步后。

## 汇总和交付

用 `--all` 跑完后自动汇总。跨机器合并后运行以下命令。

```bash
python summarize_baselines.py --group C1
```

以每回合内至少一次满足官方 `_check_success()` 为成功。方块中心高度须超过桌面 4 cm。C1 每个达标步骤给 1，其余给 0。C2 在未成功时也可能获得接近或抓取奖励。**跨组比较以成功率为主**，累计回报受奖励定义影响。

程序核对 10 个种子的配置、步数和 50 个起点。先计算每个种子的成功回合数除以 50，再对 10 个成功率等权取均值和样本标准差（分母 9）。缺少种子时不输出新的最终统计。

请交回 `outputs/lift_sac/C1/` 下的 `summary.csv` 和 `statistics.json`，并保留每个种子目录以便核对。成功率采用 0–1 的小数表示。

## 从仓库生成队友交付包

在仓库目录运行 `python bundle_c1.py`，生成 `outputs/share/Lift_C1.zip` 和独立的 `C1_Colab.ipynb`。压缩包只含正式训练所需的代码、参数、依赖、操作说明和 notebook，不包含本机模型、训练数据或登录信息。

## 其他项目工具

以下工具用于仿真演示和视觉评分研究。运行 C1 或 C2 时无需执行这些步骤。其他工具的依赖见 [requirements.txt](requirements.txt)。

### 预设动作演示

在已配置的 Windows 电脑上双击 `run_lift.bat`。第一次运行可能需要等待编译。
脚本在后台绘制画面，结束后打开 `outputs/lift/lift.gif` 看回放。重复运行会更新同名输出。

在新电脑上使用 Python 3.12，在仓库目录打开 PowerShell，依次执行以下命令。

```powershell
py -3.12 -m venv "$env:LOCALAPPDATA\RubricRobotRL\venv"
& "$env:LOCALAPPDATA\RubricRobotRL\venv\Scripts\python.exe" -m pip install -r requirements.txt
.\run_lift.bat
```

1. 创建独立的 Python 环境，让项目的依赖与其他程序隔离。
2. 安装 robosuite 机器人任务库、MuJoCo 物理引擎和图像处理依赖。
3. 运行一次预设动作示范。脚本使用模拟器提供的方块位置，尚未训练 SAC，也没有调用视觉模型。

请将环境放在全英文路径下。此电脑测试时，MuJoCo 3.3.7 在含中文的路径下未能加载 Panda 模型。启动器优先使用仓库内的 .venv，再依次查找本机 Codex 安装位置和 LocalAppData 下的项目环境。请在正常 Windows 桌面运行，以便相机使用 OpenGL。

### 如何检查演示结果

打开 `outputs/lift/`，依次查看 approach、lower、grasp、lift 四张 PNG 图片。
`steps.csv` 的每一行对应一次动作，记录步数、阶段、方块中心高度、夹爪参考点高度（米）、官方稀疏奖励和成功标记。
最后一行的 success 为 1 表示方块达到官方要求的高度。一次脚本示范不能用来估计学习算法的成功率。

### 单独测试 SAC 依赖

PyTorch 负责更新神经网络，Gymnasium 负责把 Lift 的观察、动作和奖励传给算法，Stable-Baselines3 提供 SAC 实现。
运行 `sac_check.py` 时使用 CPU 和官方密集奖励。前 64 步随机探索，之后开始更新模型，总计 200 步。
程序会检查策略参数发生变化，把模型写入 `outputs/sac_check.zip`，再加载并核对同一状态下的确定性动作。
看到 PASS 表示训练和保存流程正常。该模型仅供测试，不能用作正式实验结果。

### C3–C5 视觉评分规范

C3 改为 Reaching、Grasping、Success 三项：分值逐级变大，靠近 10、夹住 40、抬起 100（抬起直接给 100，否则 10 × Reaching + 40 × Grasping），C4 改为判断目标是否达成，只返回 0 或 1。两组每 100 步评分一次，评分步按上面的公式给训练奖励，其他步为 0，不叠加环境奖励。评分项、提示词和公式见 [视觉评分规范](RUBRICS.md)。

### C3、C4 视觉奖励训练

**相机**：[lift_camera3.py](lift_camera3.py) 把 `agentview` 改为斜向对准桌面中心，水平 25°、俯视 28°、距离 0.65 m，输出 512 × 384。训练、示范库和离线测试都用这个视角。运行 `python lift_camera3.py 202` 会用种子 202 跑一段预设动作，在 `outputs/camera3/202/` 保存原视角和三种新视角的对比图。

**示范库**：[image_rag/three](image_rag/three/README.md) 是 C3、C4 共用的 20 个示范，来自独立种子 801–804，由 [build_rag_three.py](build_rag_three.py) 生成。训练运行期间不要重新生成。

**运行条件**：脚本用到 Windows 文件锁，目前只在 Windows 上运行过。依赖为 `requirements-lift.txt` 加 Pillow。评分调用 Claude Code CLI 2.1.353，需要登录 Claude Pro 订阅，程序固定从下面的位置调用 CLI。

```powershell
npm install --prefix "$env:TEMP\rl-c3-claude-cli" @anthropic-ai/claude-code@2.1.353
```

在仓库根目录、用项目 Python 运行以下命令。

| 用途 | 命令 | 说明 |
|---|---|---|
| 生成离线测试回合 | `python lift_camera3.py 202` 和 `python c3_offline_scenes.py` | 写入 `outputs/camera3/`，供离线自检使用 |
| 离线自检 | `python check_rag_three.py` | 检查检索、分数解析和奖励写回，不调用模型 |
| C3、C4 配对训练 | `python rag_mixed.py --three --start` | C3、C4 各训练种子 0、1。中断后用同一命令恢复 |
| 配对训练进度 | `python status_rag_three.py` | |
| C3 五环境自检 | `python c3_five.py --seed 0 --cpu-test` | 用固定假分数跑到第一次梯度更新，并检查断点保存和恢复，不调用模型 |
| C3 五环境训练 | `python c3_five.py --seed <种子> --start` | 5 个仿真环境和 5 个评分线程，共用一个 SAC 学习器。中断后用同一命令从断点恢复 |
| C3 五环境分段训练 | `python c3_five.py --seed <种子> --start --stop-at 500000` | 跑到总步数 500k（每个环境 100k）时存断点并停下，另存一份不会被轮换覆盖的 `checkpoint_0500000.zip`。之后去掉 `--stop-at` 或换更大的值，用同一命令继续 |
| 五环境进度 | `python status_c3_five.py <种子>` | |

C3 五环境正式训练需要 CUDA 版 PyTorch 2.7.1+cu126。用 `pip install --target <目录> torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126` 装到虚拟环境旁边的 `torch271cu126` 目录，或 `%LOCALAPPDATA%\RubricRobotRL\torch271cu126`。只有学习器使用 GPU，仿真进程仍用 CPU 版 PyTorch。`--gpu-test` 可在正式训练前检查 GPU。

结果写入 `outputs/rag_three/` 和 `outputs/c3_five/`。断点和评分缓存位于用户目录下的 `PandaLiftLocal`。

### C3–C5 本地试评（旧版评分项）

先运行 Lift 演示。设置 VLM_HOME 指向本地模型目录（默认 LocalAppData 下的 RubricRobotRL），内含 llama/llama-mtmd-cli.exe 和两个 GGUF 文件。
使用 llama.cpp b13465 Vulkan 和 Qwen/Qwen3-VL-4B-Instruct-GGUF 的 Q4_K_M 权重、Q8_0 视觉投影。
用项目环境的 Python 执行 `python vlm_check.py` 直接评分，执行 `python vlm_check.py --evidence` 先描述画面再评分。每个片段取四帧，三组使用相同画面，单独提问，分项等权。两段来自同一次演示，只用于调试。`vlm_check.py` 仍使用旧版 C3、C4 评分项，结果只作调试记录。

[试评记录](第一轮结果.md)
