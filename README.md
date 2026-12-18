# Rubric-Based-Robot-RL

本项目在 robosuite 的 Panda Lift 任务上比较稀疏奖励、密集奖励和视觉评分。当前已完成 C1/C2 的首轮 SAC 训练与评估，以及 C3–C5 的离线试评。详见[第一轮结果](第一轮结果.md)。

在已配置的 Windows 电脑上，可在仓库目录用 PowerShell 执行 `.\run_lift.bat sac_check` 检查强化学习环境。无参数运行则执行预设动作并保存回放。

## 第一步 · 运行 Panda Lift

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

## 如何检查结果

打开 `outputs/lift/`，依次查看 approach、lower、grasp、lift 四张 PNG 图片。
`steps.csv` 的每一行对应一次动作，记录步数、阶段、方块中心高度、夹爪参考点高度（米）、官方稀疏奖励和成功标记。
最后一行的 success 为 1 表示方块达到官方要求的高度。一次脚本示范不能用来估计学习算法的成功率。

## 第二步 · 验证 SAC 训练

PyTorch 负责更新神经网络，Gymnasium 负责把 Lift 的观察、动作和奖励传给算法，Stable-Baselines3 提供 SAC 实现。
运行 `sac_check.py` 时使用 CPU 和官方密集奖励。前 64 步随机探索，之后开始更新模型，总计 200 步。
程序会检查策略参数发生变化，把模型写入 `outputs/sac_check.zip`，再加载并核对同一状态下的确定性动作。
看到 PASS 表示训练和保存流程正常。该模型仅供测试，不能用作正式实验结果。

## C1 / C2 第一轮

在仓库目录运行 `./start_baselines.ps1` 启动四个后台进程，分别处理两组的奇偶种子。已完成的模型会跳过，中断的种子从头重跑。
每组独立训练种子 0–9，每个种子 10,000 步，每回合 100 步。C1 为官方稀疏奖励，C2 为官方密集奖励。
SAC 使用 60 维状态、7 维动作、两层各 64 单元的网络、500 步预热、64 条样本的小批量，其他设置见 baselines.py。

每个模型在全新稀疏奖励环境中用确定性动作评估 10 个回合。评估随机数生成器从 10001 开始，所有模型共享相同起点序列。一个回合内任一步达到官方高度即计成功。
在项目 Python 环境运行 `python summarize_baselines.py`，检查各模型初始观测的哈希值并生成 `outputs/baselines_10k/summary.csv`。
各运行目录下 training.csv 记录训练表现，rollouts.csv 记录独立评估，model.zip 和 replay.pkl 保存策略与经验。两组训练回报的数值尺度不同，请用评估成功率比较。

## C3–C5 本地试评

先运行 Lift 演示。设置 VLM_HOME 指向本地模型目录（默认 LocalAppData 下的 RubricRobotRL），内含 llama/llama-mtmd-cli.exe 和两个 GGUF 文件。
使用 llama.cpp b13465 Vulkan 和 Qwen/Qwen3-VL-4B-Instruct-GGUF 的 Q4_K_M 权重、Q8_0 视觉投影。
用项目环境的 Python 执行 `python vlm_check.py` 直接评分，执行 `python vlm_check.py --evidence` 先描述画面再评分。每个片段取四帧，三组使用相同画面，单独提问，分项等权。两段来自同一次演示，只用于调试。
