import os
# 画面なしのColab環境で3D描画するための設定
os.environ["MUJOCO_GL"] = "osmesa"

import mujoco
import numpy as np
import imageio
from IPython.display import Image, display

# 1. XMLモデルの読み込み
model = mujoco.MjModel.from_xml_path("stl_robot.xml")
data = mujoco.MjData(model)

# 2. 描画用レンダラーの準備
renderer = mujoco.Renderer(model, height=480, width=640)

frames = []
fps = 30
duration_sec = 4
total_steps = int(duration_sec / model.opt.timestep)
render_interval = int(1.0 / (fps * model.opt.timestep))

print("シミュレーションと動画レンダリングを開始します...")
for step in range(total_steps):
    t = step * model.opt.timestep

    # サイン波で各関節を滑らかに動かす
    data.ctrl[0] = 1.0 * np.sin(2 * np.pi * 0.5 * t)  # joint_yaw
    data.ctrl[1] = 0.6 * np.sin(2 * np.pi * 0.5 * t)  # joint_pitch

    mujoco.mj_step(model, data)

    if step % render_interval == 0:
        renderer.update_scene(data)
        frames.append(renderer.render())

renderer.close()

# 3. GIFファイルとして保存＆Colab上に表示
imageio.mimsave("stl_robot.gif", frames, fps=fps)
print("完了！ stl_robot.gif を作成しました。")
display(Image(filename="stl_robot.gif"))