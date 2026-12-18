"""Run one scripted Panda Lift episode and record the simulator output."""
import csv
import os
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parent / "outputs" / "cache"))

import numpy as np
from PIL import Image
import robosuite as suite


def main():
    out = Path(__file__).resolve().parent / "outputs" / "lift"
    out.mkdir(parents=True, exist_ok=True)
    # 1. 创建桌面、方块、机械臂和摄像机，每秒发出 20 次控制指令。
    env = suite.make(
        "Lift", robots="Panda", initialization_noise=None, seed=42,
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
        camera_names="agentview", camera_heights=384, camera_widths=512,
        control_freq=20, reward_shaping=False, reward_scale=1.0,
    )
    frames = []
    try:
        # 2. 重置场景，读取模拟器提供的方块中心坐标。
        obs = env.reset()
        cube = obs["cube_pos"].copy()
        print("Starting cube position (m):", cube)
        # 3. 每个阶段指定步数、相对初始方块中心的高度和夹爪开合。
        phases = [("approach", 35, .10, -1), ("lower", 30, .0, -1),
                  ("grasp", 15, .0, 1), ("lift", 35, .16, 1)]
        step = 0
        with (out / "steps.csv").open("w", newline="", encoding="utf-8") as f:
            log = csv.writer(f)
            log.writerow(["step", "phase", "cube_z_m", "eef_z_m", "reward", "success"])
            for phase, count, height, grip in phases:
                goal = cube + [0, 0, height]
                for _ in range(count):
                    # 4. 按夹爪与目标之间的距离移动，保持朝向不变。
                    delta = goal - obs["robot0_eef_pos"]
                    action = np.r_[np.clip(10 * delta, -1, 1), 0, 0, 0, grip]
                    obs, reward, done, _ = env.step(action)
                    step += 1
                    success = bool(env._check_success())
                    log.writerow([step, phase, obs["cube_pos"][2],
                                  obs["robot0_eef_pos"][2], reward, int(success)])
                    # 5. 将模拟器的图像转为顶部朝上的普通图片。
                    frame = Image.fromarray(obs["agentview_image"][::-1])
                    if step % 2:
                        frames.append(frame)
                    if done:
                        raise RuntimeError("Episode ended early")
                print(phase, step, obs["robot0_eef_pos"], obs["cube_pos"], success)
                frame.save(out / f"{phase}.png")
    finally:
        env.close()
    frames[0].save(out / "lift.gif", save_all=True, append_images=frames[1:],
                   duration=100, loop=0)
    print("Saved: outputs/lift")
    if np.asarray(frame).std() < 1:
        raise RuntimeError("Camera returned blank frames. Check OpenGL access.")
    if not success:
        raise RuntimeError("Lift did not reach the official success height")


if __name__ == "__main__":
    main()
