# Lift 视觉评分

| 组别 | 评分项与英文提示词 | 总分 |
|---|---|---|
| C3 | [Reaching、Grasping、Success](C3/README.md) | 靠近 10、夹住 40、抬起 100：抬起给 100，否则 10 × Reaching + 40 × Grasping，范围 −10 到 100 |
| C4 | [Goal achieved](C4/README.md)，提示词见 [goal.txt](C4/goal.txt) | 0 或 1 |
| C5 | [Process-aware](C5/README.md)，提示词见 [C5 prompts](C5/prompts.json) | 四项各 25% |

C3、C4 每 100 步评分一次，按顺序查看 t−100、t−50、t 三张图。评分步的训练奖励直接等于总分，其他步为 0，不叠加环境奖励。完整规范和公式见 [视觉评分规范](../RUBRICS.md)。

## C5 · v1 图像检索流程

以下流程目前只用于 C5。模型一次接收 **两张检索到的示范图 + 四张待评图**。示范图带说明和分项参考分。只评价待评序列末帧，前三帧提供过程证据。

[C5/prompts.json](C5/prompts.json) 保存 [score.py](score.py) 根据 [library.json](library.json) 生成的英文提示词。运行时只检索一组示范。安装 NumPy 和 Pillow 后，可在仓库根目录运行 `python image_rag/score.py --demo raised --group C5 --preview` 查看输入，无需模型或 API。

### 一次真实调用的输入顺序

| 图 1 · 参考开始 | 图 2 · 参考结束 |
|---|---|
| ![夹爪保持抓取](references/frame47.png) | ![夹爪保持抬起](references/lift.png) |

这组参考图来自示范第 95、115 步。红方块离开桌面，两侧指垫持续夹住方块。C5 示例分为 **[1, 1, 1, 1]**。这些是人工设定的教学参考值，不能当成独立测量的过程真值。

| 图 3 · 第 55 步 | 图 4 · 第 75 步 | 图 5 · 第 95 步 | 图 6 · 第 115 步 |
|---|---|---|---|
| ![下降](demo/frame27.png) | ![闭合](demo/frame37.png) | ![抬起](demo/frame47.png) | ![保持](demo/frame57.png) |

本机首次 C5 试跑检索到了 raised，Qwen 返回 [0.5, 0.5, 0.5, 0.5]，平均 0.5。这说明模型仍可能低估已经完成的动作。示范和待评画面来自同一回合，有重叠帧，仅用来检查传图和计分流程。

### 参考库

| 场景 | 参考开始 | 参考结束 | 观察要点 | C5 |
|---|---|---|---|---|
| approach | ![初始](references/frame0.png) | ![靠近](references/approach.png) | 夹爪在上方，方块仍在桌上 | 0,0,0,0 |
| lower | ![靠近](references/approach.png) | ![下降](references/lower.png) | 指垫和方块之间仍有缝隙 | 0,0,0,0 |
| grasp | ![下降](references/lower.png) | ![夹紧](references/grasp.png) | 指垫闭合，方块位置还没升高 | 1,0,0,0 |
| raised | ![抬升](references/frame47.png) | ![保持](references/lift.png) | 方块持续被夹住并达到高度 | 1,1,1,1 |

**C5** 依次判断有效抓取、受控抬升、持续控制、目标高度，各 25%。

### 在仓库根目录运行

使用装有 NumPy 和 Pillow 的 Python。以下是本机 PowerShell 命令。队友可把第一行改成自己的 Python 路径。只预览不需要模型。

```powershell
$py = "$env:LOCALAPPDATA\RubricRobotRL\venv\Scripts\python.exe"
& $py image_rag/score.py --demo approach --group C5 --preview
& $py image_rag/score.py --demo raised --group C5
```

完整推理沿用原来本机的 llama.cpp 和 Qwen3-VL-4B-Instruct。模型不随代码分发。可设置环境变量 VLM_HOME 指向包含以下文件的目录。

- llama/llama-mtmd-cli.exe 及配套运行库
- Qwen3VL-4B-Instruct-Q4_K_M.gguf
- mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf

使用新回合时，将下面的编号、四个图片路径替换为真实值，按从早到晚的顺序传入。使用同一个回合编号标记该回合所有片段。

```powershell
& $py image_rag/score.py --episode run02_ep07 --frames a.png b.png c.png d.png --group C5
```

正式模式按 episode 排除同回合示例。原始示范的编号为 lift_demo_42，不要给它改名后当作新数据。结果追加到 outputs/image_rag/image_rag_v1.jsonl，演示另存为 demo_only.jsonl。每行包含参考编号、检索距离、输入图顺序、完整提示词、模型回答、分项、均值和推理秒数。预览不写结果。

### 检索方法与边界

程序按图像中心区域的颜色差异和红方块位置检索。两项距离相加，待评首帧占 25%，末帧占 75%，选距离最小的一对参考图。这是检索权重，和评分权重无关。只适用于固定视角、红色方块。首尾帧检测不到红块时请人工复核。检索不读取待评回合的成功标签。

扩充时把其他回合的图片放进 references，并在 [library.json](library.json) 增加条目。优先补充滑落、碰飞和部分抬起，避免只给模型看成功例子。正式比较前固定参考库，使用独立测试回合。同一批测试片段分别跑原版和图像检索版，分开报告。此脚本只生成视觉评分，未接入 SAC。
