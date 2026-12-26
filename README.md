# UR5 Wrist-Hand Grasping PPO (Isaac Gym)

基于 Isaac Gym Preview 4 的 UR5 机械臂 + 欠驱动腕手强化学习抓取项目。环境、观测、动作、奖励和课程训练过程记录在 [`ppo/plan.md`](ppo/plan.md)。

## 目录结构

```text
dexgraspnet_ven/
├── ppo/                         # PPO 环境、训练、评估与测试
│   ├── assets/palm_sensors_hw.json
│   ├── configs/                 # 环境/奖励/PPO 配置
│   ├── src/grasp_rl/            # 环境、奖励、观测、接触与传感器代码
│   ├── tests/                   # 单元测试与 Isaac Gym 集成测试
│   ├── train.py                 # PPO 训练/续训入口
│   ├── evaluate.py              # 无头确定性评估
│   ├── render_checkpoint_eval.py# 离线 URDF 渲染
│   ├── plan.md                  # 设计与训练实验记录
│   └── pyproject.toml
├── URDF/                        # UR5、腕手与组合 URDF/Mesh/配置资产
└── .gitignore
```

旧毕设代码（`contact_net/`、`grasp_generation/`、`ppo_old/` 等）和 Isaac Gym 安装包不属于本仓库，已在 `.gitignore` 中排除。

## 环境说明

- WSL2 + Ubuntu 22.04
- NVIDIA Isaac Gym Preview 4
- Python 3.8（Conda 环境，例如 `isaacgym`）
- PyTorch 2.x、Stable-Baselines3、NumPy、Pillow、trimesh

> URDF 中的部分速度/力矩数值仍是占位值，仅用于仿真训练，不代表真机安全限制。

## 训练与评估

在 `ppo/` 目录下运行：

```bash
python train.py \
  --env-config configs/env_grasp.json \
  --reward-config configs/reward_grasp.json \
  --ppo-config configs/ppo_stage1.json \
  --run-name stage1_grasp_ur5wrist_v22 \
  --total-timesteps 1478272

python evaluate.py \
  artifacts/models/stage1_grasp_ur5wrist_v22/checkpoints/step_001478272 \
  --num-episodes 100 --device cpu --seed 0
```

训练产物（`artifacts/models/`、`artifacts/logs/`、`artifacts/reports/`）默认由 `ppo/.gitignore` 排除；最佳模型权重建议通过 GitHub Releases 发布。

## 关键模型

- `v20 step_001398272`：100 回合成功率 93.0%，稳定抓取基线；
- `v22 step_001478272`：100 回合成功率 87.0%，最新成功率最佳模型；
- `v22 step_001468272`：100 回合成功率 82.0%，成功时食指接触率 17.1%，食指参与率最高。

模型权重、关键 100 回合评估报告和最终渲染图：[GitHub Release v0.1.0](https://github.com/hitven/ur5-dexterous-grasping-ppo/releases/tag/v0.1.0)。详细对比和实验结果见 [`ppo/plan.md`](ppo/plan.md)。