# Piper-LeRobot-VLA

这是一个面向**双臂 Piper 机器人**的 LeRobot 真机推理与训练项目。项目主要目标是把真实机器人、多相机输入、LeRobot 数据集和不同策略模型连接起来，形成一套可以复用的机器人操作学习工程流程。

项目当前支持的核心流程包括：

- 读取双臂 Piper 机器人的 ROS 关节状态
- 读取三路相机图像
- 组装 LeRobot 风格的 observation
- 通过 TCP 将 observation 发送给策略模型服务器
- 加载训练好的 LeRobot 策略模型进行推理
- 返回 14 维动作
- 支持安全调试模式，只打印动作、不直接控制机械臂
- 支持后续扩展 SmolVLA、ACT、Diffusion Policy、PI0、PI0.5、PI0-Fast 等策略模型

> 本项目仍在持续开发中，部分脚本针对本地双臂 Piper 机器人和 ROS Noetic 环境进行适配。

---

## 1. 项目背景

在真实机器人操作任务中，数据采集、数据格式转换、模型训练和真机推理通常是分散的。尤其是在使用 LeRobot 训练策略模型后，如果想把模型接入真实机械臂，还需要处理以下问题：

1. 机器人 ROS topic 和模型 observation 格式不一致；
2. 多相机图像、双臂关节状态和动作维度需要统一；
3. 不同策略模型的加载方式和推理接口不同；
4. 真机推理存在安全风险，不能直接把模型输出发布到机械臂；
5. ROS 环境和深度学习模型环境可能存在依赖冲突。

因此，本项目采用 **ROS-TCP 分离式结构**：  
ROS bridge 只负责真实机器人数据读取和动作发布，policy server 只负责模型加载和推理。这样可以降低接口耦合，方便后续替换不同策略模型。

---

## 2. 系统结构

项目整体结构如下：

```text
真实机器人 / ROS
    |
    | 关节状态 + 多相机图像
    v
ros_piper_bridge.py
    |
    | TCP 发送 observation
    v
lerobot_policy_server.py
    |
    | 模型推理，返回 action
    v
ros_piper_bridge.py
    |
    | 可选：发布 action 到机械臂
    v
双臂 Piper 机器人
```

其中：

- `ros_piper_bridge.py`：连接 ROS 和策略服务器；
- `lerobot_policy_server.py`：加载 LeRobot 策略模型并执行推理；
- `common_tcp.py`：封装 TCP 通信；
- `test_inference_once.py`：用于单步测试 TCP 推理链路；
- `read_initial_joint.py`：读取当前机械臂初始关节位置；
- `dataset_tools/`：数据集检查与 HDF5 转换工具；
- `train_commands/`：不同策略模型的训练命令模板；
- `docs/`：项目说明文档。

---

## 3. 项目目录

```text
piper-lerobot-vla/
├── README.md
├── piper_scripts/
│   ├── common_tcp.py
│   ├── ros_piper_bridge.py
│   ├── lerobot_policy_server.py
│   ├── test_inference_once.py
│   └── read_initial_joint.py
├── dataset_tools/
│   ├── convert_piper_hdf5_to_lerobot_v21.py
│   └── check_lerobot_dataset.py
├── train_commands/
│   ├── train_smolvla.sh
│   ├── train_act.sh
│   └── train_pi0fast.sh
├── docs/
│   ├── system_architecture.md
│   ├── data_format.md
│   ├── real_robot_inference.md
│   └── troubleshooting.md
└── assets/
```

---

## 4. 机器人输入与输出

### 4.1 相机输入

默认使用三路 RGB 相机：

```text
/camera_f/color/image_raw
/camera_l/color/image_raw
/camera_r/color/image_raw
```

对应含义：

```text
front        前视角相机
left_wrist   左腕部相机
right_wrist  右腕部相机
```

### 4.2 机器人状态

默认读取两个从臂关节状态 topic：

```text
/puppet/joint_left
/puppet/joint_right
```

每个机械臂取 7 维：

```text
左臂 7 维 + 右臂 7 维 = 14 维 state
```

### 4.3 模型动作

模型输出默认为 14 维动作：

```text
左臂 7 维 + 右臂 7 维 = 14 维 action
```

在安全模式下，程序只会打印 action，不会发布到真实机械臂。

---

## 5. 快速开始

### 5.1 启动策略服务器

示例命令：

```bash
conda activate lec
cd /home/agilex/Lerobot_0427

python piper_scripts/lerobot_policy_server.py \
  --policy_path /home/agilex/output/your_job/checkpoints/010000/pretrained_model \
  --host 127.0.0.1 \
  --port 5555 \
  --device cuda \
  --task_instruction diyao \
  --action_dim 14 \
  --allow_dummy_policy
```

说明：

- `--policy_path`：训练好的 LeRobot 模型路径；
- `--device`：推理设备，可以是 `cuda` 或 `cpu`；
- `--task_instruction`：任务指令，建议和训练数据中的 task 保持一致；
- `--action_dim`：动作维度，双臂 Piper 默认是 14；
- `--allow_dummy_policy`：如果模型加载失败，使用零动作测试通信链路。

如果你要进行真实模型推理，可以去掉：

```bash
--allow_dummy_policy
```

---

### 5.2 启动 ROS bridge，安全模式

安全模式只读取真实机器人数据、发送给模型、接收动作并打印，不会控制机械臂。

```bash
conda activate lec
source /opt/ros/noetic/setup.bash
cd /home/agilex/Lerobot_0427

python piper_scripts/ros_piper_bridge.py \
  --host 127.0.0.1 \
  --port 5555 \
  --task_instruction diyao \
  --publish_rate 10 \
  --max_publish_step 0
```

程序会打印：

```text
front image shape
left image shape
right image shape
state shape
action
```

这一步用于确认：

1. 相机 topic 是否正常；
2. 关节状态 topic 是否正常；
3. TCP 通信是否正常；
4. 模型是否能输出 14 维 action。

---

### 5.3 单步测试

如果只想跑一轮，可以加入：

```bash
--run_once
```

完整示例：

```bash
python piper_scripts/ros_piper_bridge.py \
  --host 127.0.0.1 \
  --port 5555 \
  --task_instruction diyao \
  --publish_rate 10 \
  --run_once
```

---

### 5.4 开启动作发布

确认安全模式输出正常后，才建议开启动作发布。

```bash
python piper_scripts/ros_piper_bridge.py \
  --host 127.0.0.1 \
  --port 5555 \
  --task_instruction diyao \
  --enable_publish \
  --publish_rate 10 \
  --max_publish_step 50
```

参数说明：

- `--enable_publish`：允许向机械臂发布动作；
- `--publish_rate 10`：以 10 Hz 发布；
- `--max_publish_step 50`：最多发布 50 步，防止长时间失控。

---

## 6. 数据集转换

项目提供了 HDF5 到 LeRobot 数据集的转换模板：

```bash
python dataset_tools/convert_piper_hdf5_to_lerobot_v21.py \
  --raw-dir /home/agilex/data/raw/diyao \
  --repo-id diyao \
  --output-root /home/agilex/data/lerobot_datasets/diyao \
  --task "diyao" \
  --fps 50
```

常见 HDF5 字段包括：

```text
/observations/qpos
/action
/observations/images/cam_high
/observations/images/cam_left_wrist
/observations/images/cam_right_wrist
```

如果你的 HDF5 字段名称不同，需要修改转换脚本里的 key 映射。

---

## 7. 训练命令

项目中提供了三个训练命令模板：

```text
train_commands/train_smolvla.sh
train_commands/train_act.sh
train_commands/train_pi0fast.sh
```

例如 SmolVLA：

```bash
bash train_commands/train_smolvla.sh
```

示例训练配置：

```bash
lerobot-train \
  --policy.type=smolvla \
  --policy.pretrained_path=/home/agilex/models/smolvla_base \
  --dataset.repo_id=diyao \
  --dataset.root=/home/agilex/data/lerobot_datasets/diyao \
  --output_dir=/home/agilex/Lerobot_0427/model_output/smolvla_diyao_60000 \
  --policy.device=cuda \
  --batch_size=2 \
  --steps=60000 \
  --save_freq=10000 \
  --wandb.enable=false
```

---

## 8. 安全设计

真实机器人推理具有风险，因此本项目默认采用安全策略：

1. 默认不发布动作，只打印模型输出；
2. 只有加入 `--enable_publish` 才会控制机械臂；
3. 可以通过 `--max_publish_step` 限制最大发布步数；
4. 可以通过 `--run_once` 只测试一轮；
5. 运行时打印图像尺寸、状态维度和动作维度；
6. 建议每次更换模型后先在安全模式下验证。

开启真实动作发布前，请确认：

- 急停按钮可用；
- 机械臂周围没有人；
- 工作空间没有易碰撞物体；
- action 维度正确；
- 夹爪动作范围合理；
- 模型输出没有明显异常。

---

## 9. AI Agent 使用说明

本项目也是一个 AI Agent 辅助开发案例。开发过程中使用了 Claude Code、Codex、GPT、DeepSeek 等工具辅助完成：

- ROS 接口分析；
- LeRobot 数据格式理解；
- HDF5 转换脚本整理；
- 训练命令配置；
- TCP 推理架构设计；
- 真机推理代码重构；
- 错误定位与排查文档整理。

AI Agent 主要用于提高工程开发效率，但项目仍需要结合真实机器人硬件、ROS topic、LeRobot 版本和本地环境进行调试。

---

## 10. 后续计划

后续可以继续扩展：

- 适配更多 LeRobot policy；
- 增加 Diffusion Policy 推理接口；
- 增加 PI0 / PI0.5 / PI0-Fast 更完整的加载逻辑；
- 增加数据集可视化工具；
- 增加动作限幅与安全检查；
- 增加 Web UI 或命令行状态监控；
- 增加更多真实机器人任务示例。

---

## 11. 免责声明

本项目用于机器人学习、真机推理和研究实验。真实机械臂运行具有一定风险，使用者需要自行确认硬件安全、动作范围、急停机制和运行环境。项目代码不保证可以直接适配所有机器人平台，需要根据具体硬件和软件环境进行修改。
