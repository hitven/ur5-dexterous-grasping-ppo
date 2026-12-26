# 新强化学习项目计划

## 0. 项目状态

- 日期：2026-12-13
- 目标平台：WSL Ubuntu 22.04 + Isaac Gym
- 训练算法：第一版使用 PPO
- 项目策略：不迁移旧代码，重新编写训练环境、策略接口和课程训练流程
- 当前阶段：第一阶段最小抓取任务的动作协议已确认，其他模块待继续设计

## 1. 第一阶段目标

第一阶段使用完全固定的仿真设置：

- 固定 UR5 基座
- 固定机械臂初始关节位姿
- 固定手掌初始朝向
- 固定方块
- 固定桌面
- 固定方块位置、尺寸、质量和摩擦
- 不使用视觉图像
- 不使用预抓取位姿
- 不使用专家轨迹

成功标准：

- 手部形成有效抓取
- 方块被抬离桌面并超过设定高度阈值
- 方块在高度阈值以上保持稳定一段时间
- 方块没有掉落、飞出工作空间或被碰撞弹起误判为成功

## 2. 已确认的动作协议 V1

### 2.1 动作维度与冻结开关

完整动作目录保留 13 个关节；实际策略动作维度由 `configs/env_stage1.json` 的 `task.frozen_action_joints` 决定。

当前默认冻结腕手模块 `joint17`、`joint18`、`joint19`，因此默认策略动作维度为 10：

| 默认动作索引 | 关节 | 说明 |
|---:|---|---|
| 0-5 | UR5 六个关节 | 提供机械臂位置和全部三轴腕部姿态 |
| — | joint17 | 冻结，目标固定为 0 |
| — | joint18 | 冻结，目标固定为 0 |
| — | joint19 | 冻结，目标固定为 0 |
| 6 | joint4 | 食指弯曲主动关节 |
| 7 | joint3 | 中指弯曲主动关节，并通过 1:1 约束带动无名指和小指 |
| 8 | joint14 | 拇指弯曲主动关节 |
| 9 | joint13 | 拇指主动侧摆关节 |

默认动作顺序：

```text
shoulder_pan_joint
shoulder_lift_joint
elbow_joint
wrist_1_joint
wrist_2_joint
wrist_3_joint
joint4
joint3
joint14
joint13
```

切换方式：

- 默认冻结腕手模块：`task.frozen_action_joints = ["joint17", "joint18", "joint19"]`，动作 10 维；
- 恢复完整 13 维动作：`task.frozen_action_joints = []`；
- 对比实验冻结 UR5 腕关节：`task.frozen_action_joints = ["wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]`，动作 10 维。

`URDF/ur5_hw_description/config/action_space.json` 仍保留完整 13 个关节的参数定义，冻结仅通过环境配置选择，不删除相关模型和配置。

动作顺序在后续训练阶段中必须保持不变；切换冻结集合视为新的策略版本，需要重新训练。

### 2.2 动作范围和归一化

动作空间：

```text
Box(low=-1.0, high=1.0, shape=(10,), dtype=float32)  # 默认冻结模式；完整模式为 (13,)
```

采用每关节独立的线性缩放，不使用曲线缩放。

动作语义：

- 0：保持当前关节目标
- 正值：向关节正方向运动或闭合手指
- 负值：向关节反方向运动或张开手指

每关节的物理增量映射：

```text
a_policy = clip(policy_output, -1.0, 1.0)

delta_q_j = a_policy[j] * delta_q_max[j]

q_target_next[j] = clip(
    q_target_prev[j] + delta_q_j,
    q_min[j],
    q_max[j]
)
```

其中 `delta_q_max` 的长度等于当前激活动作维度（默认 10，完整模式 13）；每个关节的原始参数仍保存在 `action_space.json`。

### 2.3 控制频率

第一版设置：

```text
物理仿真频率：60 Hz
策略控制频率：30 Hz
action_repeat：2 个仿真步
```

也就是说，每个策略动作保持 2 个仿真步，控制周期为 `1/30` 秒。

如果后续改变策略频率或 `action_repeat`，必须同步重新标定 `delta_q_max` 和奖励。

### 2.4 关节增量上限

关节增量上限优先由关节速度约束确定：

```text
dt_ctrl = action_repeat * dt_sim

delta_q_max[j] = min(
    safety_factor[j] * v_max[j] * dt_ctrl,
    range_fraction[j] * (q_max[j] - q_min[j])
)
```

统一安全系数取 0.3，控制周期为 `1/30 s`：

| 关节组 | 仿真速度上限 | `delta_q_max` |
|---|---:|---:|
| 6 个 UR5 关节 | 3.141592653589793 rad/s | 0.031415926535898 rad/控制步 |
| 3 个腕部关节 | 3.141592654 rad/s | 0.031415927 rad/控制步 |
| 4 个手指主动关节 | 5.0 rad/s | 0.05 rad/控制步 |

计算规则：

```text
delta_q_max[j] = 0.3 * velocity_limit[j] * (1/30)
```

腕手速度和力矩仍为仿真占位值，不能作为真机安全限制。

### 2.4.1 完整关节目录与默认激活状态

| 默认动作索引 | 关节 | 下限 | 上限 | `delta_q_max` | 默认状态 |
|---:|---|---:|---:|---:|---|
| 0 | shoulder_pan_joint | -6.283185307 | 6.283185307 | 0.031415927 | 激活 |
| 1 | shoulder_lift_joint | -6.283185307 | 6.283185307 | 0.031415927 | 激活 |
| 2 | elbow_joint | -3.141592654 | 3.141592654 | 0.031415927 | 激活 |
| 3 | wrist_1_joint | -6.283185307 | 6.283185307 | 0.031415927 | 激活 |
| 4 | wrist_2_joint | -6.283185307 | 6.283185307 | 0.031415927 | 激活 |
| 5 | wrist_3_joint | -6.283185307 | 6.283185307 | 0.031415927 | 激活 |
| — | joint17 | -2.0 | 2.0 | 0.031415927 | 冻结为 0 |
| — | joint18 | -0.6 | 0.6 | 0.031415927 | 冻结为 0 |
| — | joint19 | -1.2 | 1.2 | 0.031415927 | 冻结为 0 |
| 6 | joint4 | 0.0 | 1.2 | 0.05 | 激活 |
| 7 | joint3 | 0.0 | 1.2 | 0.05 | 激活 |
| 8 | joint14 | 0.0 | 1.2 | 0.05 | 激活 |
| 9 | joint13 | -0.6 | 0.6 | 0.05 | 激活 |

完整目录中的关节参数仍由 `action_space.json` 保存；冻结关节不参与策略动作，环境每步将其位置目标显式设为 0。
### 2.5 动作执行约束

环境必须执行以下约束：

1. 策略输出先裁剪到 `[-1, 1]`
2. 按每关节 `delta_q_max` 缩放
3. 更新关节目标并裁剪到关节限位
4. 限制关节速度
5. 限制关节加速度或目标变化率
6. 使用低通滤波或动作平滑
7. 使用位置控制器执行目标
8. 将上一控制步动作加入后续观测设计

### 2.5.1 初始关节目标

第一阶段初始位姿固定。当前初始位姿还没确定，等用户看到实际环境后结合实验室环境确定。
环境 reset 时：

```text
q_target_0 = q_init
```

第一个控制步收到动作 `a_0` 后：

```text
q_target_1 = clip(
    q_init + a_0 * delta_q_max,
    q_min,
    q_max
)
```

也就是说，初始 `q_target` 就是固定初始位姿，第一个动作直接相对该目标更新；不等待关节完全静止后再执行第一个动作。

### 2.5.2 显式被动关节目标映射（唯一方案）

运行时不再使用 URDF `mimic` 方案，生成后的 URDF 也不包含 `<mimic>` 标签。

每个控制步计算主动手指关节目标后，环境必须根据 `joint_coupling.json` 显式设置被动关节目标：

```text
q_target[passive_joint] = multiplier * q_target[master_joint] + offset
```

当前所有耦合关节的 `multiplier = 1.0`、`offset = 0.0`。冻结关节在每个控制步显式设置为：

```text
q_target[frozen_joint] = 0.0
```

冻结关节不属于主动动作，也不属于被动耦合关节。

### 2.5.3 动作参数与冻结配置

动作目录参数硬编码在 `action_space.json`，包含完整 13 个关节的顺序、`lower`、`upper` 和 `delta_q_max`。环境通过 `task.frozen_action_joints` 选择当前激活关节：

- 默认冻结 `joint17/joint18/joint19`，激活 10 个动作；
- 设为空列表 `[]` 恢复完整 13 个动作；
- 冻结 `wrist_1_joint/wrist_2_joint/wrist_3_joint` 可得到使用实验室腕手模块的 10 维对比模式。

不实现从 URDF 自动同步。修改 URDF 关节限位、速度、控制频率或 `delta_q_max` 时，仍须手动同步 `action_space.json` 并重新运行资产校验。

### 2.6 动作协议稳定性

动作维度、顺序、语义和归一化方式属于模型接口，后续课程阶段不得随意修改。

如果必须修改冻结集合、动作维度、动作顺序或物理映射，应视为新的策略版本，并重新训练或做网络适配。缺失 `frozen_action_joints` 的旧环境配置按完整 13 维模式加载，以保持旧 checkpoint 可评估。

## 2.7 已确认的设备与资产信息

记录日期：2026-12-13。

### 2.7.1 机器人组成

- UR5 六关节机械臂，基座固定在桌面。
- UR5 末端安装实验室腕手机构。
- 腕手机构包含 3 个主动手腕关节：joint17、joint18、joint19。
- 手部包含 4 个主动手指关节：joint4、joint3、joint13、joint14。
- 动作只输出 13 个关节位置目标，不输出电机位置。
- 底层控制器负责把关节位置目标转换为电机控制量。

### 2.7.2 欠驱动手指的 1:1 耦合关系

模型中已确认以下三节手指运动比为 1:1：

- 食指：joint4 为主动关节，joint8、joint12 跟随。
- 中指：joint3 为主动关节，joint7、joint11 跟随。
- 无名指：joint2、joint6、joint10 跟随 joint3。
- 小指：joint1、joint5、joint9 跟随 joint3。
- 拇指弯曲：joint14 为主动关节，joint15、joint16 跟随。
- 拇指侧摆：joint13 独立主动。

策略动作只包含 4 个手部主动关节，其他耦合关节由底层关节目标映射或约束维持。

### 2.7.3 腕手模型资产

已找到完整腕手 ROS 包：

```text
D:\000venner\ven的本科毕设\lab_hand\hand00\hw
```

本次需要迁移或参考的内容：

- `meshes` 下全部 21 个 STL 文件。
- `urdf/hw.urdf`：包含完整连杆、惯性、视觉和碰撞定义。
- `config/joint_names_hw.yaml`：关节名称顺序参考。
- `urdf/hw.csv`：SolidWorks 导出元数据，调试时可参考。
- `package.xml`、`CMakeLists.txt`、`launch`：ROS 可视化时可保留，不是 Isaac Gym 训练必需。

不需要作为仿真资产来源的文件：

- `export.log`

### 2.7.4 模型以 URDF 还是 MJCF 为准

当前应采用 `hw.urdf` 作为几何、惯性和关节限位的主要参考，原因是：

- 21 个 STL 引用均存在。
- 视觉和碰撞网格完整。
- 关节树和惯性信息来自 SolidWorks 导出。
- Isaac Gym 对 URDF 的支持更直接。

`hw(ua).xml` 可用于参考主动关节分组、传感器和 1:1 耦合关系，但不能直接假设其所有 MuJoCo 特性都会被 Isaac Gym 保留。

特别注意：Isaac Gym 导入后需要验证 `<equality>` 约束是否生效。最稳妥的方案是在训练环境中由底层控制器根据主动关节目标计算所有耦合关节目标：

```text
q_child = q_master
```

这样不依赖 MJCF equality 约束是否被 Isaac Gym 支持。

### 2.7.5 关节限位决策

按要求，动作范围和目标裁剪采用关节限位，而不是 actuator 的 `ctrlrange`。

当前 `hw.urdf` 中相关关节限位为：

- joint17：-2 到 2
- joint18：-0.6 到 0.6
- joint19：-1.2 到 1.2
- joint3：0 到 1.2
- joint4：0 到 1.2
- joint13：-0.6 到 0.6
- joint14：0 到 1.2
- 四指被动耦合关节 joint1/joint5/joint9/joint2/joint6/joint10/joint7/joint11/joint8/joint12 及拇指被动关节 joint15/joint16：0 到 1.2

这些限位需要在导入前与真实硬件额定范围再次核对。URDF 中的速度值和力矩值可能是导出占位值，不能直接当作真实安全上限。

### 2.7.6 UR5 模型来源

优先使用 Universal Robots 官方 ROS 2 描述仓库：

```text
https://github.com/UniversalRobots/Universal_Robots_ROS2_Description
```

Ubuntu 22.04 对应 ROS 2 Humble，可使用 `humble` 分支。仓库包含 UR5 的 URDF/Xacro、网格、关节限位、运动学参数和物理参数。

后续需要：

1. 获取官方 UR5 描述。
2. 将 Xacro 展开为 Isaac Gym 可加载的 URDF。
3. 修正 `package://` 网格路径。
4. 将腕手模型作为固定安装件接到 UR5 末端 `tool0` 或 `flange`。
5. 使用固定关节连接 UR5 末端与腕手 `base_link`。
6. 测量或从 CAD 装配体获取安装变换 `xyz/rpy`。
7. 验证最终串联链包含 UR5 六关节、joint17-joint19 和手部四主动关节。

SolidWorks 装配体的作用主要是确认机械接口和安装变换，不是必须把整个 UR5 加腕手装配体重新导出为 URDF。

### 2.7.7 当前模型文件问题

- `hw(ua).xml` 当前 `meshdir="./mjcf/meshes/"` 与新目录结构不兼容，迁移时需要修正。
- `hw(ua).xml` 当前只有 7 个手部 actuator，最终组合模型需要 13 个策略动作关节。
- XML 与 URDF 的部分关节限位不一致，后续统一以核对后的关节限位为准。
- 需要确认 Isaac Gym 中固定关节、耦合关节和碰撞网格的导入效果。
- 需要补齐 UR5 与腕手之间的安装固定变换。

### 2.8 URDF 资产整理状态（2026-12-13）

资产根目录：

```text
D:\GitHubDesktop\reinforcement\dexgraspnet_ven\URDF
```

已完成：

- 建立 `ur5_description`、`hw_description`、`ur5_hw_description` 和 `tools` 四个标准目录。
- 从 WSL 中官方 `ur_description 2.16.0` 复制 UR5 配置、Xacro 和网格。
- 展开生成静态 `ur5.urdf`。
- 从原始 `hand00/hw` 包复制 21 个腕手 STL、`hw.urdf`、关节名称配置和导出元数据。
- 将静态 URDF 中的 `package://` 路径改为相对路径。
- 在腕手 URDF 和组合 URDF 中移除 `mimic` 标签，耦合只由运行时显式目标映射实现。
- 生成组合 URDF `ur5_hw.urdf`。
- 建立机器可读的动作顺序 `action_space.json`。
- 建立耦合映射 `joint_coupling.json`。
- 添加固定安装关节 `tool0_to_hw_base`，当前占位变换为 `xyz=0 0 0.03`、`rpy=(0, 0, pi/2)`。
- 添加资产生成脚本和结构校验脚本。

校验命令：

```bash
python URDF/tools/validate_assets.py
```

校验结果：

- 网格路径全部存在且不使用 `package://`
- 组合模型包含 34 个 link 和 33 个 joint
- 13 个动作关节顺序和关节限位一致
- 1:1 耦合映射一致
- `tool0 -> hw_base_link` 固定安装关节存在

注意：腕手速度和力矩仍是占位值，不能作为真机安全限制。

### 2.9 已确认的观测空间（2026-12-13）

第一阶段采用特权状态 + 预留视觉维度，不使用物体参数和精确接触状态。

| 观测组 | 维度 | 内容 |
|---|---:|---|
| 关节位置 | 10 | 6 个 UR5 关节 + 4 个手指主动关节；冻结的 joint17-19 不进入观测 |
| 关节速度 | 10 | 对应的 10 个激活动作关节速度 |
| 手物相对位姿 | 7 | 手/末端相对方块的位置 3 + 四元数 4 |
| 方块世界位姿 | 7 | 方块位置 3 + 四元数 4 |
| 方块速度 | 6 | 方块线速度 3 + 角速度 3 |
| 上一步动作 | 10 | 上一控制周期的 10 维归一化动作 |
| 掌心接近觉 | 24 | 5×5 阵列去掉中心无效通道，直接输入归一化后的 24 个值 |
| 视觉占位特征 | 64 | 第一阶段全部填 0，后续替换为点云或图像编码特征 |
| **总计** | **138** |  |

不加入以下观测：

- 物体参数
- 精确接触状态
- 末端线速度和角速度
- episode 进度

默认冻结模式下观测接口为 138 维；如果通过 `frozen_action_joints=[]` 恢复完整 13 维动作，观测维度自动变为 147 维。维度由当前动作空间长度统一计算。第一版只对以下三个量做线性缩放：

| 观测项 | 归一化方式 |
|---|---|
| 关节位置 10 | 按激活关节限位线性映射到 `[-1, 1]` |
| 关节速度 10 | 按对应速度上限缩放并裁剪到 `[-1, 1]` |
| 掌心接近觉 24 | `distance / 0.10`，范围 `[0, 1]` |

其余字段保留物理单位：

- 手物相对位置：米制原始值；
- 方块世界位置：米制原始值；
- 方块速度：原始线速度/角速度单位；
- 四元数：只做单位化和符号统一，不做均值/方差缩放；
- 上一步动作：已经是 `[-1, 1]`；
- 视觉占位：第一阶段全零。

第一版不使用运行均值/方差归一化（`VecNormalize`），所有缩放规则固定写死，保证课程继续训练和部署时输入语义一致。冻结关节不进入策略观测，避免固定为 0 的冗余输入维度。

接触状态和物体参数即使不进入观测，仍可在仿真奖励、成功判定和终止条件中使用。

### 2.10 阶段0成功、失败与 episode 条件（2026-12-15）

阶段0最大 episode 长度确定为 8 秒。控制频率为 30 Hz，因此最多执行约 240 个控制步；成功时提前终止，只有失败或未成功时才使用满时间。

预抓取成功条件：

- 掌心法向与指向方块中心方向的夹角不超过 `30°`。
- 掌心到方块表面的全知距离不超过 `0.12 m`。
- 上述两个条件连续保持 `0.5 s`，即 15 个控制步。
- 成功后立即终止 episode，并返回 `success=True`、`reason="success"`。

失败条件：

- episode 超时。
- 方块掉落或离开工作空间。
- 手部或机械臂发生严重非预期碰撞。
- 严重碰撞与预抓取成功同一步发生时，碰撞失败优先。

碰撞检测优先使用 Isaac Gym `get_rigid_contacts` 返回的逐对接触信息，并通过 rigid body 映射区分手部、UR5、桌面和方块。手指与方块的正常接触、方块与桌面的支撑接触不产生碰撞失败。

接触状态和物体参数不进入策略观测，但允许用于仿真和终止判断。

### 2.11 当前已确认的阶段0奖励（2026-12-15）

当前训练阶段采用预抓取阶段（阶段0）奖励。取消奖励内部状态机，不启用接触、手指闭合、抓取、提升、稳定保持和成功奖励，只保留：

- 朝向与距离耦合的接近势能；
- 动作平滑惩罚；
- 严重碰撞惩罚。

掌心参考点和法向仍使用 Link20：

```text
p_palm_local = [0.0145, -0.008, 0.167]
n = R_link20 @ [1, 0, 0]
v = cube_center - p_palm_world
v_hat = v / ||v||
alignment = dot(n, v_hat)
```

掌心到方块表面的全知距离使用：

```text
d_approach = point_to_box_surface_distance(p_palm_world, cube)
```

朝向项采用全角度余弦势能，不以 30° 作为奖励硬门控：

```text
alignment_gate = clip(
    0.5 * (alignment + 1.0),
    0,
    1
)
```

距离势能在 0.40 m 处归零，并将最小有效距离限制为 0.01 m，避免通过继续穿入方块获取额外奖励：

```text
closeness = clip(
    1 - max(d_approach, 0.01) / 0.40,
    0,
    1
)
Phi_approach = alignment_gate * closeness
r_approach = 4.0 * (Phi_approach_t - Phi_approach_{t-1})
```

reset 后第一步只建立势能基线，不发放跳变奖励。朝向在 90° 时仍保留一半朝向势能，只有完全反向或超出 0.40 m 距离范围时接近势能为零；势能下降时对应产生负奖励，因此往返运动不能重复刷取正奖励。30° 朝向阈值仅用于预抓取成功判定。

动作平滑惩罚和严重碰撞惩罚为：

```text
r_smooth = -0.01 * mean((a_t - a_{t-1})^2)
r_collision = -10.0 * 1[severe_collision]
```

训练日志必须分别记录 `approach`、`smooth_penalty`、`collision_penalty` 三个奖励项。

阶段0终止与预抓取成功判定已同步实现：夹角不超过 30°、掌心到方块表面距离不超过 0.12 m，并连续保持 15 个控制步。
### 2.11.1 阶段1抓取奖励与终止配置（2026-12-15）

阶段1使用独立配置文件 `configs/env_grasp.json` 和 `configs/reward_grasp.json`，保持 10 维动作、138 维观测不变。奖励函数通过权重是否大于 0 自动启用阶段1项，阶段0配置保持原三项奖励输出。

阶段1保留：

```text
r_approach = 6.0 * ΔPhi_approach
r_smooth = -0.003 * mean((a_t - a_t-1)^2)
r_collision = -5.0 * 1[severe_collision]
```

阶段1新增抓取奖励：

```text
closure_progress = clip(c_t / 0.5, 0, 1)
r_finger_closure = 1.0 * (closure_progress_t - closure_progress_t-1)
```

仅在夹角 <= 30°、掌心到方块表面距离严格小于 0.05 m 且 grasp_valid=False 时启用，进入门控首步不奖励跳变；闭合度达到 0.5 后势能封顶，单次 episode 最多获得 1.0 闭合奖励。

五指指腹距离奖励使用各远端 link 的局部参考点：

```text
little / hw_Link9:  [0.0052, 0.011,  0.014]
ring   / hw_Link10: [0.0052, 0.011,  0.014]
middle / hw_Link11: [0.0052, 0.011,  0.014]
index  / hw_Link12: [0.0052, 0.011,  0.014]
thumb  / hw_Link16: [0.0046, 0.011, -0.014]
```

每个指腹点先由 Isaac Gym 的 link 世界位姿变换到世界坐标系，再计算到方块表面的最短距离：

```text
d_i = point_to_box_surface_distance(p_pad_i_world, cube)
tip_closeness_i = clip(1 - max(d_i, 0.005) / 0.12, 0, 1)
Phi_fingertip =
    0.5 * tip_closeness_thumb
    + 0.25 * tip_closeness_index
    + 0.25 * max(tip_closeness_little, tip_closeness_ring,
                 tip_closeness_middle)
r_fingertip_distance = 4.0 * DeltaPhi_fingertip
```

指腹距离奖励复用掌心门控（夹角 <= 30°、掌心到方块表面距离严格小于 0.05 m），进入门控首步和离开后重新进入首步只建立势能基线，不奖励跳变；势能下降时产生负奖励，避免反复刷分。食指获得独立的 `0.25` 权重，不再能被其他手指通过 `max` 操作完全替代；其余非拇指、非食指手指取最近一根，权重为 `0.25`。

```text
r_contact = 0
```

首次接触奖励已取消，`contact_weight=0.0`，当前阶段1不再输出 `contact` 奖励项。


```text
grasp_valid = thumb_contact and any(other_finger_contact)
lift_progress = clip((cube_z - initial_z) / 0.08, 0, 1)

k_t = k_t-1 + 1[grasp_valid_t]
k_lift_t = k_lift_t-1 + 1[grasp_valid_t and cube_lift_t >= 0.01]

r_grasp_base = 0.2 * 0.9^(k_t - 1) * 1[grasp_valid_t]
r_grasp_lift = 0.8 * lift_progress * 0.9^(k_lift_t - 1) * 1[grasp_valid_t]
```

抓取奖励拆为两部分：`grasp_base` 在桌面上最高约 2.0；`grasp_lift` 随抬升线性增加，完全抬起后与基础部分合计仍可达到约 10.0。`k_lift_t` 只在 `grasp_valid=True` 且方块抬升至少 1 cm 时累计，避免在桌面停留消耗抬升抓取衰减预算。

```text
lift_progress = clip((cube_z - initial_z) / 0.08, 0, 1)
r_lift = 15.0 * Δ(grasp_valid * lift_progress)
```

抬升使用有界势能，失去抓取会失去对应势能奖励。

```text
r_lift_milestone = 3.0 * 1[grasp_valid_t and cube_lift_t >= lift_height and not awarded]
```

`r_lift_milestone` 每个 episode 只发放一次，在首次满足有效抓取且抬升达到 `lift_height`（当前 8 cm）时给 +3；即使之后方块掉落也不会扣回。

```text
overlift_excess = clip((cube_lift - 0.35) / 0.10, 0, 1)
r_overlift = -0.5 * overlift_excess^2
```

过高惩罚从 35 cm 开始，35–45 cm 按平方逐渐增大，45 cm 及以上封顶为 `-0.5/步`。

```text
velocity_gate = grasp_valid and cube_lift >= 0.01
r_velocity_penalty =
    -0.4 * clip(||v_cube|| / 0.6, 0, 1)^2
    -0.25 * clip(||ω_cube|| / 10.0, 0, 1)^2
```

仅在有效抓取且方块已经抬升至少 1 cm 时启用速度惩罚，单步最大约 `-0.65`，并在更低的速度尺度处达到封顶。

```text
r_tool0_velocity_penalty =
    -0.20 * clip(||v_tool0|| / 0.8, 0, 1)^2
    -0.10 * clip(||ω_tool0|| / 6.0, 0, 1)^2
```

`tool0` 速度惩罚全程启用，不依赖 `grasp_valid` 或方块抬升高度；单步最大约 `-0.30`。速度直接读取 Isaac Gym 中 `tool0` 刚体的世界坐标系线速度和角速度。

当前奖励不包含 `arm_table_safety` 塑形项；机械臂与桌面的严重碰撞仍由碰撞检测和 `collision_penalty` 处理。

```text
drop_armed <- drop_armed or (cube_lift >= 0.08 and finger_contact_count > 0)
drop_active = drop_armed and finger_contact_count == 0
drop_fail_counter <- drop_fail_counter + 1 if drop_active else 0
drop_failed = drop_fail_counter >= 9
r_drop = -25.0 * 1[drop_failed]
```

当方块相对初始高度达到 8 cm 且至少一根手指与方块接触后进入待掉落状态。随后若 5 根手指的接触数降为 0，连续保持 9 个控制步（30 Hz 下为 0.3 s），则判定 `drop_failed`，终止当前 episode 记为失败，并在终止步给予一次 `-25.0` 惩罚。中途重新接触会清零连续计时；episode reset 时清除待掉落状态与计时。`finger_contacts` 使用接触力阈值 0.5 N。

```text
r_hold = 0.5 * 1[stable]
r_success = 30.0   # 每个 episode 只发放一次
```

阶段1终止模式为 `mode="grasp"`：

- `grasp_valid == True`；
- 方块中心高度达到初始高度 + `0.08 m`；
- 连续保持 15 个控制步；
- 成功判定不再使用方块线速度和角速度阈值；
- 在 8 cm 以上曾建立手指接触后，若连续 9 个控制步（0.3 s）接触手指数为 0，则判定 `drop_failed` 失败；
- 成功、超时、掉落失败、越界或严重碰撞时终止。

阶段0预抓取条件不再作为阶段1终止条件，仅作为手指闭合奖励的门控条件。当前没有使用接触法线，拇指与至少一个其他手指接触是“异侧抓取”的近似判据，不是严格的相反面几何证明。

### 2.12 已确认的场景与初始状态（2026-12-14）

### 2.12.1 桌面

- 桌面尺寸：x = 1.4 m，y = 2.0 m，厚度 = 0.05 m。
- 桌面中心位置：`(0, 0, 0.775)`。
- 桌面上表面高度：`z = 0.8 m`。
- 桌腿高度：0.75 m，从地面到桌面下表面。
- 第一阶段可以只建模桌面顶板，桌腿暂不参与碰撞。
- 桌面摩擦系数第一版暂定 0.8，后续按接触稳定性调整。

### 2.12.2 UR5 基座与初始关节角

- UR5 基座固定位置：`(-0.4, 0, 0.8)`。
- UR5 基座姿态：`rpy = (0, 0, pi)`，即绕世界 Z 轴旋转 180°；四元数为 `[0, 0, 1, 0]`（xyzw）。
- UR5 初始关节角：

```text
[0.0000, -1.5708, -1.5708, -1.5708, 1.5708, 0.0000] rad
```

该值作为第一阶段固定 reset 位姿。

### 2.12.3 腕手初始状态

- 腕部 `joint17/joint18/joint19` 初始值为 0。
- 手指主动关节 `joint4/joint3/joint14/joint13` 初始值为 0。
- 所有被动耦合手指关节初始值也由主动关节映射得到 0。

### 2.12.4 方块

- 形状：固定立方体。
- 边长：0.05 m。
- 质量：名义值 0.05 kg；当前训练按 `mass ∈ [0.04, 0.08] kg` 均匀随机。
- 摩擦系数：1.0。
- 恢复系数：0.0。
- 名义初始位置：`(0.25, 0, 0.827)`。
- 名义初始姿态：四元数 `(0, 0, 0, 1)`。
- 当前阶段 1 初始随机化范围（v15 进一步扩大的位置随机化）：
  - `x ∈ [0.20, 0.30] m`；
  - `y ∈ [-0.08, 0.08] m`；
  - 绕世界 Z 轴 `yaw ∈ [0°, 90°)` 随机；
  - `z` 固定为 `0.827 m`，不随机上下位置。
- v14 已完成 `±3 cm x、±5 cm y` 阶段的验证；v15 在此基础上扩大到约 `±5 cm x、±8 cm y`。
- 方块中心高度为桌面上表面加半高再加 PhysX 稳定接触间隔：0.8 + 0.025 + 0.002 = 0.827 m。
- 当前固定位置距机械臂基座约 0.65 m，在 UR5 最大工作半径约 0.85 m 内。

### 2.13 已确认的控制器与物理参数（2026-12-14）

### 2.13.1 底层位置控制器

使用 Isaac Gym 位置驱动：

```text
driveMode = DOF_MODE_POS
torque = stiffness * (q_target - q) - damping * qdot
```

当前参数（2026-12-15 根据逐关节 1 s 阶梯跟踪测试更新）：

| 关节组 | stiffness | damping | effort | velocity |
|---|---:|---:|---:|---:|
| UR5 肩部、肘部 | 2400 | 84.8528 | 150 Nm | 3.1416 rad/s |
| UR5 三个腕关节 | 1600 | 56.5685 | 28 Nm | 3.1416 rad/s |
| 实验室腕部 joint17-joint19 | 200 | 2.8284 | 10 Nm | 3.1416 rad/s |
| 手指主动关节 joint4/joint3/joint14/joint13 | 40 | 0.7071 | 5 Nm | 5.0 rad/s |
| 手指被动耦合关节 | 40 | 0.7071 | 5 Nm | 5.0 rad/s |

更新规则为整体 `stiffness × 2`、`damping × sqrt(2)`。对比测试中 13 个动作关节均未出现振荡，实际关节速度仍在速度上限内，且末端跟踪误差明显下降。

附加参数：

```text
armature:
  UR5: 0.001
  腕部: 0.0005
  手指: 0.0001

joint damping:
  UR5: 0.01
  腕部: 0.01
  手指: 0.005

friction loss:
  全部: 0.001
```

### 2.13.2 摩擦和恢复系数

| 对象 | 静摩擦 | 动摩擦 | 恢复系数 |
|---|---:|---:|---:|
| 方块 | 1.0 | 1.0 | 0.0 |
| 手指接触面 | 1.0 | 1.0 | 0.0 |
| 桌面 | 0.8 | 0.8 | 0.0 |
| 其他机械臂连杆 | 0.5 | 0.5 | 0.0 |

### 2.13.3 物理引擎参数

物理求解参数使用 Isaac Gym / PhysX 默认值，不手动覆盖以下参数：

- 位置约束和速度约束迭代次数
- contact offset
- rest offset
- 最大去穿透速度
- 求解器和接触参数

仍然显式设置：

```text
sim_dt = 1/60 s
action_repeat = 2
控制频率 = 30 Hz
gravity = (0, 0, -9.81)
use_gpu_pipeline = True
up_axis = Z
```

如果后续出现接触抖动、穿透或求解不稳定，再基于日志单独调整 PhysX 参数。

### 2.13.4 控制器验证要求

进入 PPO 训练前必须完成：

1. 空载关节阶跃测试，检查跟踪时间、过冲和振荡。
2. 手指空载闭合测试，检查 1:1 耦合和自碰撞。
3. 方块接触夹持测试，检查冲击、滑落和抬起稳定性。

若出现高频振荡，优先降低 stiffness、适当调整 damping，不直接提高力矩上限。

### 2.14 已确认的掌心接近觉、指尖和成功阈值（2026-12-14）

### 2.14.1 掌心接近觉阵列

传感器点定义文件：

```text
D:\GitHubDesktop
einforcement\dexgraspnet_ven\grasp_generation\mjcf\palm_sensors_hw.json
```

- 坐标参考：手掌 `Link20` 局部坐标系。
- 阵列：5×5 共 25 个位置，去掉阵列几何中心后得到 24 个有效通道。
- 缺失的几何中心点：`[0.0145, -0.008, 0.167]`。
- 阵列本身不关于 y=0 对称，y 列坐标为 `[0.008, 0.000, -0.008, -0.016, -0.024]`。
- 掌心法向：Link20 局部 +X 轴，仿真导入后需可视化确认方向。
- 检测方式：从每个传感器点沿掌心法向发射射线。
- 最大检测距离：0.10 m。
- 超过 0.10 m 或无交点：输出 0.10 m。
- 输出物理量：距离，不输出接近度。
- 不加入噪声和零点漂移。
- 不模拟锥形视场，第一版采用垂直掌心的平行射线。

网络输入前归一化：

```text
d_norm = distance / 0.10
```

### 2.14.2 指尖 link

- 小指指尖：Link9 / hw_Link9。
- 无名指指尖：Link10 / hw_Link10。
- 中指指尖：Link11 / hw_Link11。
- 食指指尖：Link12 / hw_Link12。
- 拇指指尖：Link16 / hw_Link16。

这些 link 保留用于后续抓取阶段的接触与指尖指标；阶段0的奖励和预抓取成功判定不使用指尖。

### 2.14.3 手部自碰撞

第一版关闭手部自碰撞，降低碰撞计算量和训练难度。后续需要检查真机动作真实性时再考虑开启关键手指之间的自碰撞。

### 2.14.4 阶段0预抓取成功阈值

- 掌心法向与指向方块中心方向的夹角不超过 `30°`。
- 掌心到方块表面的距离不超过 `0.12 m`。
- 两个条件同时满足并连续保持 `0.5 s`，即 30 Hz 下的 15 个控制步。
- 成功时提前终止 episode；碰撞失败与成功同一步发生时失败优先。

### 2.15 已确认的奖励参考点、碰撞映射与阈值（2026-12-14）

### 2.15.1 奖励参考点

掌心参考点使用 Link20 局部坐标系下 5×5 接近觉阵列的几何中心：

```text
p_palm_local = [0.0145, -0.008, 0.167]
```

指尖参考点使用 `contact_points_hw.json` 中各指尖的固定接触点：

| 手指 | 指尖 link | 局部参考点 |
|---|---|---|
| 小指 | hw_Link9 | [0.0052, 0.011, 0.014] |
| 无名指 | hw_Link10 | [0.0052, 0.011, 0.014] |
| 中指 | hw_Link11 | [0.0052, 0.011, 0.014] |
| 食指 | hw_Link12 | [0.0052, 0.011, 0.014] |
| 拇指 | hw_Link16 | [0.0046, 0.011, -0.014] |

这些点在计算前通过各自 link 的当前世界位姿转换到世界坐标系。

方块表面距离使用解析点到轴对齐立方体的距离：

```text
q = abs(p_cube_local) - [0.025, 0.025, 0.025]
d_surface = norm(max(q, 0))
```

如果点在方块内部，距离取 0。后续方块旋转时，先将点变换到方块局部坐标系。

### 2.15.2 碰撞映射与过滤

| 对象组合 | 碰撞 | 说明 |
|---|---|---|
| 手部与手部 | 关闭 | 全部手部自碰撞关闭 |
| UR5 与 UR5 | 关闭 | 避免相邻连杆自碰撞 |
| 手部与 UR5 | 关闭 | 腕手通过固定关节安装 |
| 基座与手部/UR5 | 关闭 | 固定安装件不参与碰撞 |
| 基座与基座 | 关闭 | 固定结构不自碰撞 |
| 基座与桌面 | 关闭 | 避免初始固定穿透 |
| 桌面与桌面 | 关闭 | 单个桌面无自碰撞需求 |
| 手部与方块 | 开启 | 抓取接触 |
| UR5 与方块 | 开启 | 防止机械臂穿过方块 |
| 方块与基座 | 开启 | 方块 filter=0，与基座保持物理碰撞 |
| 手部与桌面 | 开启 | 防止手掌穿桌 |
| UR5 与桌面 | 开启 | 防止机械臂穿桌 |
| 方块与桌面 | 开启 | 正常支撑接触，不使用碰撞惩罚 |

### 2.15.3 接触和严重碰撞初始阈值

| 判定 | 初始阈值 |
|---|---:|
| 有效手指接触力 | 每指 0.5 N |
| 形成有效抓取 | 拇指 + 至少一个其他手指有效接触 |
| 手部/桌面严重碰撞 | 净接触力 10 N，持续 3 个控制步 |
| UR5/桌面严重碰撞 | 净接触力 50 N，持续 3 个控制步 |
| UR5/方块严重碰撞 | 净接触力 20 N，持续 3 个控制步 |

30 Hz 下 3 个控制步约为 0.1 秒。阈值属于第一版初始值，必须通过 Isaac Gym 接触日志标定。

第一版仍使用异常接触力、持续时间和运动异常作为穿透代理，不计算精确穿透深度。

## 3. 待确定的模块

### 3.1 首版实现前必须确定

- Isaac Gym 中碰撞网格、碰撞过滤和严重碰撞阈值的验证

### 3.2 首版训练参数

- PPO 网络结构
- 并行环境数量
- 总训练步数、rollout 长度和 batch size
- 学习率、gamma、GAE lambda 和 PPO 其他超参数
- 奖励初始权重的最终数值和奖励归一化方式
- checkpoint 保存、加载和继续训练策略

### 3.3 后续阶段

- 课程学习阶段划分
- 方块位置与偏航随机化（第一版已实现，后续可扩大范围或做课程学习）
- 方块尺寸、质量和摩擦随机化
- 从简单几何体扩展到多种物体
- 点云或 RGB 视觉编码器接入
- 视觉特征从仿真到真机的迁移
- 多物体后训练
- 真机部署接口和安全限制

已经确定的模块包括动作维度/顺序/归一化、默认 10 维动作与 138 维观测（完整模式可为 13/147）、8 秒 episode、成功失败条件、奖励结构和第一版初始权重。

## 4. 后续实施记录

后续每次确定新的设计或计划，按日期追加到本节。

### 待补充

-

## 5. 环境安装与冒烟测试记录（2026-12-14）

### 5.1 Isaac Gym 环境

- Conda 环境：`/home/hitven/miniforge3/envs/isaacgym`
- Python：3.8.20
- PyTorch：2.2.2+cu121
- NumPy：1.24.4
- Stable-Baselines3：2.3.2
- Gymnasium：0.29.1
- Isaac Gym：Preview 4，`isaacgym==1.0rc4`
- Isaac Gym 安装目录：`/home/hitven/isaacgym`
- GPU：RTX 4060 Laptop，CUDA 可用
- PhysX：GPU PhysX 可用
- GPU Pipeline：enabled

WSL 运行需要：

```text
PATH 包含 Conda 环境的 bin
LD_LIBRARY_PATH=/usr/lib/wsl/lib:${CONDA_PREFIX}/lib
LD_PRELOAD=${CONDA_PREFIX}/lib/libpython3.8.so.1.0
```

### 5.2 Smoke 测试入口

已创建：

- `ppo/smoke_config.json`
- `ppo/smoke_test.py`
- `ppo/run_smoke_headless.sh`
- `ppo/smoke_report.json`

WSL 运行：

```bash
bash ppo/run_smoke_headless.sh --steps 240
```

### 5.3 Headless 测试结果

240 步测试通过：

- DOF 数量：25
- 动作关节缺失：0
- 被动 DOF 数量：12
- Rigid body 数量：34
- 最大关节目标误差：约 0.02077 rad
- 方块最终位置：`[0.251919, 0.001710, 0.826999]`
- 方块最终线速度很小，初始场景基本稳定

### 5.4 Viewer 限制

WSLg 中尝试创建 Isaac Gym viewer 时进程崩溃并产生 core dump。当前 WSL 只有 Mesa 软件 Vulkan ICD，没有可用 NVIDIA Vulkan ICD。

因此：

- headless 仿真训练可用；
- Isaac Gym viewer 暂不可用；
- 如需可视化，需要继续配置 Vulkan/Mesa/Dozen 或改用其他离线渲染方式。

### 5.5 初始位姿与 mimic 探针结果（2026-12-14）

初始姿态几何检查（按当前固定 UR5 初始角、腕手全零）：

- `tool0` 世界位置约为 `[-0.886986, 0.109128, 1.230293]` m。
- `hw_base_link` 世界位置约为 `[-0.886879, 0.109089, 1.200293]` m。
- 掌心参考点世界位置约为 `[-0.894215, 0.123306, 1.033226]` m。
- 掌心局部 +X 法向在世界坐标中约为 `[0.00578, 0.99998, -0.00287]`，即主要朝向世界 +Y。
- 五个指尖到方块表面的距离约为 1.08 到 1.14 m。
- 组合靠近距离 `d_hand` 约为 1.122 m。
- 24 路接近觉距离全部为 0.10 m，即全部超出检测范围。
- 场景运行 240 步后基本稳定，方块偏移约毫米级。

结论：当前固定初始姿态是稳定的自由空间姿态，但手部离方块较远，掌心法向也不朝向方块。如果第一阶段希望从“接近并抓取”开始，需要决定是保留该姿态，还是调整到一个位于桌面上方、靠近方块的固定初始姿态。

Mimic 探针结果：

- 只驱动主动手指关节 `joint3/joint4/joint14/joint13`，被动关节目标保持 0 时，被动关节基本停留在 0。
- 隐式 mimic 最大跟随误差约 `0.24945 rad`，说明 Isaac Gym 没有保留 URDF `<mimic>` 的自动耦合。
- 显式将被动关节目标设为对应主动关节目标后，120 步内最大跟随误差约 `0.00219 rad`。

结论：正式环境统一使用显式耦合目标映射，不再使用或依赖 URDF `<mimic>`；生成后的 URDF 已移除 `<mimic>` 标签。

### 5.6 基座与腕手安装旋转修正（2026-12-14）

按要求完成两项姿态修正：

- UR5 基座位置保持 `(-0.4, 0, 0.8)` 不变，绕世界 Z 轴旋转 180°。
- `tool0_to_hw_base` 固定关节保持 `xyz=(0, 0, 0.03)` 不变，姿态改为绕 tool0 的 Z 轴旋转 90°，即 `rpy=(0, 0, pi/2)`。

修正后的仿真初始状态：

- 掌心参考点约为 `[0.072188, -0.116829, 1.033342]` m。
- 掌心到方块表面距离约为 `0.238 m`，组合靠近距离约 `0.215 m`。
- 掌心法向约为 `[-0.99997, 0.00764, 0.00038]`，即主要朝世界 -X。
- 24 路接近觉仍全部输出 `0.10 m`，说明仍在 10 cm 检测范围外。

初始姿态已重新渲染到 `ppo/initial_pose.png`。

## 6. 正式代码架构（已确认，2026-12-14）

### 6.1 总体方案

采用：

```text
Stable-Baselines3 PPO
+ 自研批量 Isaac Gym VecEnv 适配层
+ 模块化环境/观测/动作/传感器/奖励/终止组件
```

不自己重写 PPO 算法、GAE、rollout buffer 或优化器。正式代码使用 Python 包结构，配置、训练、评估和测试分离。

### 6.2 目录结构

```text
ppo/
├── pyproject.toml
├── README.md
├── plan.md
├── configs/
│   ├── env_stage1.json
│   ├── reward_stage1.json（当前承载阶段0奖励）
│   └── ppo_stage1.json
├── src/
│   └── grasp_rl/
│       ├── __init__.py
│       ├── specs.py
│       ├── geometry.py
│       ├── quaternion.py
│       ├── normalization.py
│       ├── sensors/
│       │   ├── __init__.py
│       │   └── proximity.py
│       └── envs/
│           ├── __init__.py
│           ├── scene_builder.py
│           ├── action_mapper.py
│           ├── observation_builder.py
│           ├── contact_monitor.py
│           ├── reward.py
│           ├── termination.py
│           └── isaac_vec_env.py
├── train.py
├── evaluate.py
├── tests/
└── artifacts/
    ├── models/
    ├── logs/
    └── reports/
```

### 6.3 模块职责

- `specs.py`：动作顺序、观测维度、schema 版本、显式耦合关系和固定常量。
- `configs/`：环境、奖励和 PPO 三类独立配置。
- `sensors/proximity.py`：24 路掌心接近觉距离计算和 0.10 m 截断。
- `geometry.py` / `quaternion.py`：距离、射线求交、四元数和坐标变换。
- `normalization.py`：仅缩放关节位置、关节速度和接近觉。
- `envs/scene_builder.py`：桌面、地面、方块、UR5、腕手和碰撞过滤。
- `envs/action_mapper.py`：将当前激活动作（默认 10 维，可切换为 13 维）映射到 25 个 DOF 目标，支持冻结关节、显式被动关节映射。
- `envs/observation_builder.py`：按当前动作维度构建观测（默认 138 维，完整动作模式为 147 维）。
- `envs/contact_monitor.py`：接触、抓取有效性和碰撞信息。
- `envs/reward.py`：阶段0接近势能、动作平滑惩罚和严重碰撞惩罚。
- `envs/termination.py`：成功、超时、掉落和严重碰撞判定。
- `envs/isaac_vec_env.py`：批量 Isaac Gym 仿真和 SB3 `VecEnv` 接口。
- `train.py`：创建环境、加载配置、训练 PPO、保存日志和 checkpoint。
- `evaluate.py`：确定性评估、成功率和指标报告。

### 6.4 数据流

```text
PPO 策略
→ ActionMapper
→ Isaac Gym PhysX
→ State Snapshot
→ ObservationBuilder / ProximitySensor / ContactMonitor / Reward / Termination
→ SB3 VecEnv step 返回
```

### 6.5 Checkpoint 内容

每次训练保存：

```text
model.zip
env_config.json
reward_config.json
ppo_config.json
schema_version.txt
run_metadata.json
```

加载时校验观测和动作 schema，保证课程阶段继续训练兼容。

### 6.6 实施顺序

1. `specs.py`、几何/四元数工具和单元测试；
2. `action_mapper.py`、`normalization.py`；
3. `sensors/proximity.py`、`contact_monitor.py`；
4. `observation_builder.py`、`reward.py`、`termination.py`；
5. `scene_builder.py`、`isaac_vec_env.py`；
6. `train.py`、`evaluate.py`；
7. 单环境验证后扩展批量环境。

## 7. 正式环境实现记录（2026-12-15）

### 7.1 配置文件

- `configs/env_stage1.json`：场景、URDF、动作/耦合配置路径、接近觉传感器路径、接触阈值和终止条件。
- `configs/reward_stage1.json`：当前承载阶段0奖励权重与惩罚系数，与 `RewardConfig` 字段一一对应。

### 7.2 接触读取与物理管线

Isaac Gym Preview 4 的 GPU tensor 管线在仿真开始后不支持 `get_env_rigid_contacts`，只能通过 CPU tensor 管线读取逐对 `RigidContact`。

当前正式环境采用：

```text
physx.use_gpu = True
use_gpu_pipeline = False
```

已实测 `RigidContact.lambda` 的合力与方块重力一致（0.05 kg 方块约为 0.4905 N），因此直接作为接触力输入 `ContactMonitor`。

### 7.3 IsaacVecEnv

`envs/isaac_vec_env.py` 已实现 Stable-Baselines3 `VecEnv` 接口：

- 默认 10 维归一化增量动作 `[-1, 1]`（通过 `frozen_action_joints=[]` 可切回完整 13 维）；
- 默认 138 维观测拼装（完整模式 147 维），视觉占位保持全零；
- 逐对接触读取和严重碰撞判定；
- 奖励、成功/失败/超时和自动 reset；
- `TimeLimit.truncated` 与 `terminal_observation` 信息；
- 多环境批量 reset、step 和局部重置。

注意：Isaac Gym 必须在 PyTorch / Stable-Baselines3 之前导入，否则会触发 ImportError。`isaac_vec_env.py` 已在模块顶部处理该顺序要求。

### 7.4 验证结果

- Windows 单元测试：88 项中 83 项通过，5 项需要 Isaac Gym/PyTorch 的测试按环境跳过。
- WSL Isaac Gym：88/88 全部通过。
- Stable-Baselines3 PPO 冒烟：2 环境、32 timesteps 的 rollout/update/save/predict 全部通过。
- `train.py` 端到端冒烟：2 环境、1 个 rollout（1024 timesteps）、checkpoint 保存及重新加载预测全部通过。

### 7.5 PPO 配置与训练入口（2026-12-15）

确认的第一版 PPO 网络结构，写入 `configs/ppo_stage1.json`：

```text
policy: MlpPolicy
# 当前默认冻结 joint17-19：10 维动作 / 138 维观测
actor: 138 -> 256 -> 256 -> 10, Tanh
critic: 138 -> 256 -> 256 -> 1, Tanh
# 若 frozen_action_joints=[]，则自动变为 147 -> 256 -> 256 -> 13
ortho_init: true
log_std_init: -0.5
use_sde: false
```

初始训练超参数：

```text
learning_rate: 3e-4
n_steps: 512
batch_size: 256
n_epochs: 10
gamma: 0.99
gae_lambda: 0.95
clip_range: 0.2
target_kl: 0.02
num_envs: 4
total_timesteps: 200000
save_freq_timesteps: 25000
```

`train.py` 负责：

- 加载环境、奖励和 PPO 配置；
- 创建 `IsaacVecEnv` 和 PPO 模型；
- 支持命令行覆盖总步数、环境数量、随机种子、设备、运行名称等；
- 支持 TensorBoard 日志；
- 周期性保存完整 checkpoint bundle：
  `model.zip`、`env_config.json`、`reward_config.json`、`ppo_config.json`、`schema_version.txt`、`run_metadata.json`。

### 7.6 续训与无头评估（2026-12-15）

#### 续训入口

`train.py` 新增：

```text
--resume <checkpoint_dir_or_model.zip>
```

续训行为：

- 接受 checkpoint 目录或其中的 `model.zip`；
- 校验 `schema_version.txt` 中的观测/动作协议；
- 校验 checkpoint 内 `ppo_config.json` 的 policy 结构与 rollout 关键 PPO 超参数一致；
- 使用 `PPO.load` 恢复网络权重、优化器和 `num_timesteps`；
- `reset_num_timesteps=False`，保留累计训练步数；
- `--total-timesteps` 统一表示累计目标步数，续训时必须大于 checkpoint 当前步数；
- 未显式指定 `--run-name` 时自动推断原运行目录名并继续写入同一 run。

#### 无头评估

新增 `evaluate.py`，仅做无头确定性评估，不包含相机和视频：

```bash
python evaluate.py <checkpoint_dir_or_model.zip> --num-episodes 1 --device cpu
```

`ppo_stage1.json` 新增：

```text
eval_on_checkpoint: true
eval_episodes: 1
eval_device: cpu
```

每个周期性 checkpoint 和最终 checkpoint 保存后，训练进程通过独立子进程调用 `evaluate.py`，并在 checkpoint 目录下生成：

```text
eval/metrics.json
```

指标包括：成功/失败/超时率、严重碰撞率、平均回报、平均 episode 长度、最大方块高度/提升高度、有效抓取步数及各奖励分项。

自动评估使用独立子进程，因为实测在同一进程中创建两个 Isaac Gym 仿真会发生段错误。checkpoint 中的 `env_config.json` 保存时会重写资产相对路径，使评估与续训可以直接从 checkpoint 目录加载。

端到端验证已通过：

- 首次训练保存最终 checkpoint 并自动生成 `eval/metrics.json`；
- 从最终 checkpoint 使用 `--resume` 成功续训到目标累计步数；
- 周期性 `step_*` checkpoint 同样自动生成 `eval/metrics.json`。

### 7.7 监控修复、KL 调整与手指闭合引导（2026-12-15）

根据 `stage1_pilot` 50k 步试训结果：

- `train.py` 使用 `VecMonitor` 包装 `IsaacVecEnv`，TensorBoard 新增：
  - `rollout/ep_rew_mean`
  - `rollout/ep_len_mean`
- `ppo_stage1.json` 调整：
  - `target_kl`: 从 `0.02` 调整为 `0.04`
  - `learning_rate` 保持 `3e-4`
- 续训时允许用当前配置覆盖 `target_kl`，其余 policy 与 rollout 关键 PPO 超参数仍需与 checkpoint 保持一致。
- 初始机械臂位姿、手指初始角（含 `joint14=0` 全张开状态）保持不变；当时使用 147 维观测和 13 维动作空间，后由 7.12 改为默认冻结腕手模块的 138 维观测和 10 维动作空间。

手指闭合引导奖励规则：

```text
闭合度 c = mean(normalize(q_joint4), normalize(q_joint3), normalize(q_joint14))
激活条件：掌心参考点到方块表面距离 <= 0.12 m 且尚未形成有效抓取
reward_finger_closure = 0.5 * (c_t - c_{t-1})
```

- 只统计三个主动屈曲关节；`joint13` 为拇指侧摆，不计入闭合度；
- 进入激活距离的第一步不发放闭合奖励，避免奖励“提前在空气中闭手”；
- 激活区间内张开手指会产生对应负增量，防止反复开合刷奖励；
- 有效抓取形成后自动关闭该引导项。

### 7.8 URDF 轴向、限位与掌心 link 索引修复（2026-12-15）

对照原始 `hw(ua).xml` 检查后发现并修复：

- 四指 12 个屈曲关节轴统一为 `0 1 0`；
- 拇指 `joint14/15/16` 轴统一为 `0 -1 0`；
- `joint13` 保持侧摆轴 `0 0 1`；
- 四指及拇指屈曲关节限位统一为 `0..1.2`；
- `joint13` 侧摆限位改为 `-0.6..0.6`；
- 腕部 `joint17/joint18/joint19` 保持现有轴向和限位不变；
- `action_space.json` 中 `joint4/joint3/joint14` 更新为 `0..1.2`，`joint13` 更新为 `-0.6..0.6`；速度上限未变，因此 `delta_q_max` 仍为 `0.05 rad/控制步`。

修复 `IsaacVecEnv` 的掌心索引错误：原代码把 `robot_local_body_index_by_name` 的
环境局部索引误当成 `robot_body_indices` 的资产列索引，导致实际使用了 `hw_Link1`。现在改为
`robot_body_names.index("hw_Link20")` 进行映射，并在集成测试中验证观测读取的确实是
`hw_Link20` 的刚体状态。

归一化随之自动使用修复后的 URDF 限位：`ObservationBuilder` 的关节位置归一化范围、
`ActionMapper` 的绝对限位裁剪以及 `finger_closure` 的 0..1 归一化均以 `0..1.2` 为基准。

验证结果：

- `URDF/tools/validate_assets.py` 通过；
- Windows：84 项中 79 项通过，5 项按环境跳过；
- WSL Isaac Gym：84/84 全部通过；
- 受控屈曲测试：所有手指关节设置为 `+1 rad` 后，四指各节向掌心侧一致卷曲；
- 渲染验证图：`artifacts/reports/urdf_eval/hand_axis_check.png`。

`stage1_pilot` 与 `stage1_ppo_2` 的 checkpoint 是在错误的掌心 link 索引和错误的手指关节轴下训练的，
不能作为修复后环境的有效基线，需要重新训练。

### 7.9 奖励漏洞修复（2026-12-15）

根据 200k 训练中发现的 reward hacking 问题，已完成：

- CLOSE 阶段增加朝向和距离滞回门控：
  - 进入：`angle <= 20°` 且 `d_close <= 0.30 m`；
  - 退出：`angle > 30°` 或 `d_close > 0.35 m`；
- `close` 奖励改为有界势能差，权重 `4.0`，单次接近总 shaping 不超过 `4.0`；
- ALIGN 阶段增加退远惩罚，权重 `0.2`、距离尺度 `0.05 m`；
- 手指闭合引导增加 `angle <= 25°` 条件，激活距离保持 `0.12 m`，权重保持 `0.5`；
- 掌心穿入方块且未形成有效抓取时加入 `-0.2/step` 惩罚，并将 close 势能的最小有效距离限制为 `0.01 m`；
- 新增 `align_retreat` 和 `palm_penetration` 奖励记录项。

验证结果：

- Windows 88 项测试中 83 项通过，5 项按环境跳过；
- WSL Isaac Gym 88/88 通过；
- 奖励单元测试覆盖 CLOSE 滞回、有界势能、退远惩罚、闭合引导朝向门控和掌心穿入保护。

### 7.10 阶段0奖励精简（2026-12-15）

阶段0只保留与朝向和掌物表面距离耦合的有界接近势能，以及动作平滑和严重碰撞惩罚：

- 删除 `ALIGN / CLOSE / GRASP` 状态机及 `phases` 输出；
- 删除接触、抓取、提升、稳定、成功、手指闭合、掌心穿入、动作幅度和退远等阶段1奖励项；
- `RewardConfig` 仅保留 `approach_weight`、`alignment_max_angle_deg`（随后在 7.11 移除）、`approach_max_distance`、`approach_min_distance`、`smooth_weight`、`collision_penalty`；
- 奖励分项固定为 `approach`、`smooth_penalty`、`collision_penalty`；
- 阶段0终止与预抓取成功判定尚未修改（随后在 7.11 实现）。

### 7.11 全角度接近奖励与阶段0预抓取成功判定（2026-12-15）

根据实测初始掌心夹角为 126.46°，将阶段0奖励从 30° 硬门控改为全角度余弦势能：

- `alignment_gate = clip(0.5 * (alignment + 1.0), 0, 1)`；
- `RewardConfig` 移除 `alignment_max_angle_deg`；
- 预抓取成功条件更新为：夹角不超过 30°、掌心到方块表面距离不超过 0.12 m，连续保持 15 个控制步后成功终止；
- 碰撞失败优先于同一步的预抓取成功；
- `TerminationReport` 和 `IsaacVecEnv` 增加 `pregrasp_reached`、`pregrasp_hold_steps`、`pregrasp_angle_deg`、`pregrasp_distance`；
- `evaluate.py` 改为统计预抓取最小距离、最小夹角和最大保持步数。

验证结果：

- Windows：85 项中 80 项通过，5 项按环境跳过；
- WSL Isaac Gym：85/85 全部通过。

### 7.12 冻结腕手模块动作空间并保留切换能力（2026-12-15）

根据 9 个臂/腕关节控制 6 维掌心位姿时存在 3 个运动学零空间的结论，默认冻结实验室腕手模块：

- `configs/env_stage1.json` 的 `task.frozen_action_joints` 默认为
  `["joint17", "joint18", "joint19"]`；
- 默认动作维度从 13 降为 10：6 个 UR5 关节 + 4 个手指主动关节；
- 默认观测维度从 147 降为 138：冻结关节不再进入关节位置、关节速度和上一步动作；
- `action_space.json` 保留完整 13 个关节的目录、范围和增量参数，不删除相关配置；
- `ActionMapper` 将冻结关节的位置目标固定为 0，并校验所有非动作 DOF 必须由被动耦合或冻结关系覆盖；
- `ObservationBuilder` 根据当前动作维度动态生成观测布局；
- `RewardFunction`、`IsaacVecEnv`、`train.py`、`evaluate.py` 和 `checkpoint.py` 均改为使用环境实际动作/观测维度；
- checkpoint 元数据记录 `action_joints` 和 `frozen_action_joints`，schema 校验同时支持 10/138 与 13/147 两种布局。

切换方式：

```text
默认实验室腕手冻结：task.frozen_action_joints = ["joint17", "joint18", "joint19"]  -> 10 维
完整 13 维模式：      task.frozen_action_joints = []                                  -> 13 维
冻结 UR5 腕关节：     task.frozen_action_joints = ["wrist_1_joint", "wrist_2_joint", "wrist_3_joint"] -> 10 维
```

旧 checkpoint 的 `env_config.json` 不含 `frozen_action_joints` 字段，加载时按完整 13 维模式处理，因此既有 50k checkpoint 仍可评估和对比；新训练默认使用冻结模式，不能直接续训旧 13 维 checkpoint。

验证结果：

- Windows：91 项中 86 项通过，5 项按环境跳过；
- WSL Isaac Gym：91/91 全部通过；
- 实际环境冒烟：`action_shape=(10,)`、`observation_shape=(138,)`，随机动作下 `joint17/joint18/joint19` 目标保持 `[0.0, 0.0, 0.0]`。

### 7.13 Isaac Gym 离屏相机渲染验证（2026-12-15）

在 WSL2 的当前 Isaac Gym Preview 4 环境中验证了离屏相机渲染，结论如下：

- CPU 相机图像路径可用：
  `create_camera_sensor` → `set_camera_location` → 每步 `step_graphics` 和 `render_all_camera_sensors` → `get_camera_image` 或 `write_camera_image_to_file`；
- `CameraProperties.horizontal_fov` 在当前绑定中实际按度解释，默认值为 `90.0`，45° 视角需设置 `45.0`；
- `IMAGE_COLOR` 的 `get_camera_image` 返回 `(H, W*4)` 的紧致 RGBA 数组，reshape 为 `(H, W, 4)` 后取前三个通道即可得到正确 RGB 图；
- 该 RGB 数组与 `write_camera_image_to_file` 输出逐像素一致；
- 深度图 `IMAGE_DEPTH` 可正常读取，返回 `float32` 深度数组；
- 设置 `enable_tensors=True` 并访问 GPU 相机张量时，当前 WSL 环境报错 `cudaImportExternalMemory failed on rgbImage buffer with error 801` 并卡住，`use_gpu_pipeline=True` 下仍相同，因此不使用 GPU 相机张量路径。

重要问题：UR5 的 `.dae` 视觉网格在 Isaac Gym Preview 4 中会被错误解析，视觉上显示为各连杆散开、错位。已通过 rigid body state 核对物理 link 位姿连续正常，问题仅在 DAE 视觉网格渲染，不是物理或 URDF 关节断裂。

相机显示修正方式：

- 在 `CameraProperties` 中设置 `use_collision_geometry = True`，改用 STL 碰撞网格渲染；
- 修正后 UR5 基座、肩、上臂、前臂、腕关节和手掌连续正常；
- `tool0` 到 `hw_base_link` 之间当前仍有约 3 cm 的占位安装间隙，因为中间连接件尚未建模，与 DAE 显示错位无关；
- 后续若要使用高细节视觉网格，应先将 UR5 DAE 转为 STL 并同步替换视觉引用。

稳定性：5–20 帧的短时渲染稳定；连续 70 帧压测和“PPO 回放 + 持续相机抓帧”的长序列均出现过一次段错误，因此相机序列必须放在独立短进程中运行，并与训练主循环隔离。PPO 回放在关闭持续渲染、只在初始和终止状态各抓一帧的低频模式下成功，旧 50k 策略在第 49 步成功终止并输出正常位姿图。

修正后的验证图像：

```text
artifacts/reports/offscreen_camera_test/camera_full_robot_collision_colored.png
artifacts/reports/isaac_camera_eval/initial.png
artifacts/reports/isaac_camera_eval/final_pregrasp.png
artifacts/reports/isaac_camera_eval/initial_vs_final.png
```

#### 7.13.1 后续 Isaac Gym 相机可视化固定标准（2026-12-15 确认）

后续新的训练结果统一使用以下相机与图像参数，不再随意改变视角：

```text
width = 800
height = 600
horizontal_fov = 50.0  # Isaac Gym 当前绑定按度解释
near_plane = 0.01
far_plane = 20.0
camera_position_xyz = [1.50, -1.90, 1.70]
camera_target_xyz = [-0.02, 0.0, 0.99]
use_collision_geometry = True
```

说明：

- 该视角已经确认能完整容纳 UR5 基座、全部机械臂连杆、腕手机构和方块；
- 必须使用 `use_collision_geometry = True`，避免 UR5 DAE 视觉网格错位；
- 使用彩色连杆区分肩部、上臂、前臂、腕部和手掌；
- 后续每个 50k 新模型至少渲染初始姿态、最终预抓取姿态和关键过程帧。

### 7.14 可配置阶段1抓取奖励与终止（2026-12-15）

已完成阶段1配置化实现：

- 新增 `configs/env_grasp.json`：终止 `mode="grasp"`，抬升阈值 `0.06 m`，稳定保持 15 步，速度阈值 `0.05 m/s` 和 `0.5 rad/s`；
- 新增 `configs/reward_grasp.json`：启用手指闭合、首次接触、抓取保持、有界抬升势能、稳定保持和成功奖励；
- 阶段0的 `configs/env_stage1.json` 与 `configs/reward_stage1.json` 保持兼容，阶段0奖励项仍只有 `approach`、`smooth_penalty`、`collision_penalty`；
- `RewardConfig` 的阶段1字段默认权重为 0，奖励函数根据权重大于 0 自动启用对应项，不需切换代码；
- `TerminationConfig` 增加 `mode: pregrasp | grasp`，终止管理器按配置计算预抓取或抓取成功；
- `IsaacVecEnv.info` 增加 `stable`、`grasp_hold_steps`、`cube_lift`；
- `evaluate.py` 同时记录预抓取指标、最大抬升高度、有效抓取步数和最大抓取保持步数。

阶段1续训示例（加载当前 10 维阶段0 checkpoint，目标累计 151,200 步，即再训练约 100k 步）：

```bash
python train.py \
  --env-config configs/env_grasp.json \
  --reward-config configs/reward_grasp.json \
  --resume artifacts/models/stage1_ppo/final \
  --run-name stage1_grasp_ur5wrist \
  --total-timesteps 151200
```

验证结果：

- Windows：99 项中 94 项通过，5 项按环境跳过；
- WSL Isaac Gym：99/99 全部通过；
- 阶段1配置冒烟：`action_shape=(10,)`、`observation_shape=(138,)`、`termination_mode=grasp`，奖励项为 `approach/finger_closure/contact/grasp/lift/hold/success/smooth_penalty/collision_penalty`，阶段0 checkpoint 可直接加载。

### 7.15 有效抓取定义与阶段1防刷分修正（2026-12-15）

根据第一次阶段 1 100k 续训的评估结果，完成以下修正：

- `ContactMonitor.grasp_valid` 改为 `thumb_contact & any(other_finger_contact)`，不再把任意两个非拇指手指接触视为有效抓取；
- 手指闭合奖励改为目标截断势能：
  `closure_progress = clip(c / 0.5, 0, 1)`，`r_finger_closure = 1.0 * Δclosure_progress`；
- 闭合门控距离从 `0.12 m` 改为 `0.10 m`；
- `grasp` 奖励改为有界建立势能 `1.0 * Δ1[grasp_valid]`，不再按步持续发放；
- `lift` 有界势能权重从 `4.0` 提高到 `6.0`；
- 阶段1平滑惩罚从 `0.01` 降为 `0.003`，避免随机探索噪声压过手指动作学习；
- 首次接触奖励仍按每个手指每个 episode 只发放一次；
- `hold` 仍为稳定抬升抓取期间 `0.2/步`，但因成功后 episode 终止，单次最多持续15步，合计3.0；
- `success` 仍为一次性 `20.0`。

当前碰撞过滤和严重碰撞确认如下：

- 关闭碰撞：手-手、UR5-UR5、手-UR5、基座-手、基座-UR5、基座-桌面、桌面-桌面；
- 开启碰撞：手-方块、UR5-方块、手-桌面、UR5-桌面、方块-桌面、方块-基座；
- 严重碰撞 = 手-桌面接触力 >= 10 N、UR5-桌面 >= 50 N、UR5-方块 >= 20 N，且分别连续持续 3 个控制步；
- 手指与方块的接触属于预期接触，不触发严重碰撞；方块与桌面的接触被忽略；
- 当前不检查接触法线或穿透深度，严重碰撞是持续接触力代理判据。

验证结果：

- Windows：99 项测试中 94 项通过，5 项按环境跳过；
- WSL Isaac Gym：99/99 全部通过；
- 阶段1配置冒烟通过，阶段0 checkpoint 仍可加载。

### 7.16 指腹距离奖励接入与食指未弯曲诊断（2026-12-16）

#### 7.16.1 指腹点渲染中 index 未弯曲的结论

该现象不是渲染错误，也不是 `joint4` 与 `hw_Link12` 的运动学链错误。核对结果为：

- `joint4 -> hw_Link8 -> hw_Link12` 的 URDF 父子链和轴向正常，食指指腹参考点挂在 `hw_Link12` 局部坐标系下；
- `joint4=0` 时食指指腹在局部坐标系中的位置约为 `[0.0047, 0.0351, 0.2710]`，`joint4=0.932 rad` 时移动到约 `[0.0580, 0.0351, 0.2390]`，说明机械链会正常随 `joint4` 弯曲；
- 半闭图采用的是 v2 中期 checkpoint 的实际姿态：`step_000151200` 最接近闭合时 `joint4≈0.0788 rad`、`joint3≈0.8786 rad`、`joint14≈0.8408 rad`，食指主动关节只弯了约 4.5°，因此食指看起来几乎不动；
- v2 不同 checkpoint 的姿态并不一致：`step_000101200` 中 `joint4` 最大可达 `0.9445 rad`，食指会正常弯曲；`final` checkpoint 的 `joint4` 最大仅 `0.0008 rad`；
- 原因是闭合奖励使用三个主动屈曲关节归一化值的平均值，目标为 `0.5`，策略只需闭合 `joint3` 和 `joint14` 即可达到目标并停止，不必驱动 `joint4`。这是奖励冗余下的策略选择，不是渲染器或环境映射故障。

#### 7.16.2 实现与验证

已完成五指指腹距离奖励接入：

- `isaac_vec_env.py` 保存五个指腹点的局部坐标，通过 `scene.robot_body_indices[:, asset_index]` 取得正确的 Isaac Gym 全局 rigid body 索引，并把指腹点从局部坐标变换到世界坐标；
- `_RawSceneState` 增加 `(num_envs, 5, 3)` 的 `fingertip_pad_positions`，`step_wait()` 将其传入 `RewardFunction`，不改变 138 维观测；
- `reward.py` 增加 `fingertip_distance_weight`、`fingertip_max_distance`、`fingertip_min_distance`，实现组合方式 1 的有界势能差，并复用掌心门控；
- `configs/reward_grasp.json` 启用 `fingertip_distance_weight=2.0`、`fingertip_max_distance=0.12`、`fingertip_min_distance=0.005`；阶段0配置未启用该字段，行为保持不变；
- 新增单元测试覆盖门控、首步基线、最佳非拇指手指组合、最小距离防刷分、离开后重入门控和输入校验。

验证结果：

- Windows：104 项测试中 99 项通过，5 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：104/104 全部通过；
- 真实阶段1配置冒烟：`action_shape=(10,)`、`observation_shape=(138,)`、`termination_mode=grasp`，奖励项包含 `fingertip_distance`，`fingertip_pad_positions.shape=(1,5,3)` 且全部有限；
- 阶段0 10 维/138 维 checkpoint 仍可正常加载。

### 7.17 阶段1奖励调整（2026-12-17）

根据 v3 训练出现“依次触碰方块、推方块但不抓取”的局部最优，完成以下调整：

- 取消首次接触奖励：`configs/reward_grasp.json` 设置 `contact_weight=0.0`，当前阶段1不再输出 `contact` 奖励项；
- 提高掌心接近权重：`approach_weight` 从 `4.0` 提高到 `6.0`；
- 提高指腹距离权重：`fingertip_distance_weight` 从 `2.0` 提高到 `4.0`；
- 收紧掌心门控：`closure_max_distance` 从 `0.10 m` 改为 `0.05 m`，代码改为严格小于阈值并加入 `1e-9` 浮点边界保护；闭合奖励和指腹距离奖励共用该门控；
- `grasp` 从一次性跳变改为有效抓取期间持续衰减奖励：

```text
k_t = k_t-1 + 1[grasp_valid_t]
r_grasp,t = 1.0 * 0.9^(k_t - 1) * 1[grasp_valid_t]
```

`k_t` 为本 episode 内累计有效抓取步数，reset 时清零；失去抓取期间不发放 `grasp` 奖励，恢复抓取后继续按累计步数衰减，不重置计数。单 episode 理论上限为 `1.0 / (1 - 0.9) = 10.0`，避免反复失去/恢复抓取刷分。

验证结果：

- Windows：105 项测试中 100 项通过，5 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：105/105 全部通过；
- 真实阶段1配置冒烟：`approach_weight=6.0`、`fingertip_distance_weight=4.0`、`closure_max_distance=0.05`、`contact_weight=0.0`、`grasp_weight=1.0`、`grasp_decay=0.9`；
- 奖励项为 `approach / collision_penalty / finger_closure / fingertip_distance / grasp / hold / lift / smooth_penalty / success`，不再包含 `contact`。

### 7.18 离线渲染 Z-buffer 修复（2026-12-17）

远景镜头中桌面错误遮挡灵巧手和方块，不是桌面几何高度错误。场景配置的桌面中心为 z=0.775 m、厚度 0.05 m，顶面位于 z=0.800 m，与方块底面一致。

根因是 `render_checkpoint_eval.py` 原先把所有三角面按单个平均深度排序并顺序绘制；桌面三角面尺度远大于手部和方块，三角面平均深度不能代表遮挡关系。

修正方式：

- 移除按三角面平均深度排序的画家算法；
- `_add_mesh` 返回每个顶点的相机空间深度；
- 新增 `_rasterize_triangles`，对每个像素进行重心坐标插值、透视正确深度插值和 Z-buffer 深度测试；
- 已重新生成 `artifacts/reports/urdf_eval/stage1_grasp_ur5wrist_v4_maxlift` 下的最大抬升图，桌面不再遮挡手部和方块；
- 新增 `tests/test_renderer.py` 回归测试，验证遮挡结果与绘制顺序无关。

### 7.19 v5 成功条件与奖励调整（2026-12-18）

根据 v4 已能形成持续有效抓取并偶尔抬升、但硬速度阈值阻止 `hold/success` 触发的结果，完成 v5 调整：

- 成功抬升高度从 `0.06 m` 降到 `0.04 m`，同时修改 `env_grasp.json` 的 `grasp_lift_height` 与 `reward_grasp.json` 的 `lift_height`；
- 稳定保持条件改为 `grasp_valid and cube_lift >= 0.04 m`，连续保持 15 步即成功；
- 从终止配置和终止管理器中移除 `linear_speed_threshold`、`angular_speed_threshold` 及其速度门控逻辑；观测中的方块 twist 保持不变；
- 奖励调整：
  - `lift_weight`：`6.0 -> 10.0`；
  - `hold_weight`：`0.2 -> 0.4`；
  - `success_bonus`：`20.0 -> 30.0`；
  - `grasp_weight=1.0`、`grasp_decay=0.9`、`approach_weight=6.0`、`fingertip_distance_weight=4.0`、`closure_max_distance=0.05` 保持不变；
- 新增独立过高惩罚项：

```text
overlift_excess = clip((cube_z - initial_z - 0.10) / 0.10, 0, 1)
r_overlift = -0.5 * overlift_excess^2
```

即抬升不超过 0.10 m 时不惩罚，10 cm 到 20 cm 之间按平方逐渐增大，20 cm 及以上封顶为 `-0.5/步`。

验证结果：

- Windows：107 项测试中 102 项通过，5 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：107/107 全部通过；
- 真实阶段1配置冒烟：`grasp_lift_height=0.04`、`lift_weight=10.0`、`lift_height=0.04`、`hold_weight=0.4`、`success_bonus=30.0`、过高惩罚参数为 `(0.5, 0.10, 0.10)`；
- 当前阶段1奖励项包含 `overlift_penalty`，不再包含 `contact`。

### 7.20 v6 碰撞惩罚与抬升权重调整（2026-12-18）

根据 v5 中桌面抓取局部最优、最终模型随机评估严重碰撞率高的问题，v6 仅调整两项：

- 严重碰撞惩罚从 `-2.0/次` 提高到 `-10.0/次`；
- 抬升奖励权重 `lift_weight` 从 `10.0` 提高到 `15.0`；
- 保持当前 `grasp_weight=1.0`、`grasp_decay=0.9` 不变；
- 保持 `lift_height=0.04`、`hold_weight=0.4`、`success_bonus=30.0`、`overlift_penalty_weight=0.5` 等 v5 设置不变。

v6 从 `v5/checkpoints/step_000501200` 续训。该 checkpoint 内部累计步数为 501,200，计划再训练 200,000 步时 `--total-timesteps` 应设为 701,200。

验证结果：

- Windows：108 项测试中 103 项通过，5 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：108/108 全部通过；
- 真实配置冒烟确认 v5 `step_000501200` 可在 v6 配置下加载，`collision_penalty=10.0`、`lift_weight=15.0`、`grasp_weight=1.0`、`grasp_decay=0.9`。

### 7.21 v7 降低保持步数并缩短续训（2026-12-22）

根据 v6 `step_000651200` 已达到 11–12 步保持、距离 15 步成功仅差数步的结果，确定首次 v7 设置（该次 v7 结果已清除，随后按 7.22 重新启动 v7）：

- 保持步数从 `15` 降为 `8`（30 Hz 下约 0.267 s）；
- 成功抬升高度保持 `0.04 m` 不变；
- 取消过高惩罚，移除 `reward_grasp.json` 中的过高惩罚配置，默认权重为 0，不再输出 `overlift_penalty`；
- 暂不添加速度/角速度惩罚，也不恢复速度硬门控；
- 保持 `lift_weight=15.0`、`hold_weight=0.4`、`success_bonus=30.0`、`collision_penalty=10.0`；
- `grasp_weight=1.0`、`grasp_decay=0.9` 保持不变；
- 学习率保持原来的 `3e-4`，不修改 PPO 恢复校验逻辑；
- 从 `v6/checkpoints/step_000651200` 续训，训练步数从 200k 缩短为 150k，累计目标 `801,200`，新运行名 `stage1_grasp_ur5wrist_v7`。

验证结果：

- Windows：108 项测试中 103 项通过，5 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：108/108 全部通过；
- 真实配置冒烟确认 v6 `step_000651200` 与当前 PPO 配置完全一致（学习率均为 `3e-4`）；
- 冒烟确认 `grasp_stable_steps=8`、`grasp_lift_height=0.04`、`overlift_penalty_weight=0.0`，奖励项中不再包含 `overlift_penalty`。

### 7.22 清除旧 v7 并重启 v7 训练（2026-12-22）

根据 v7 训练退化分析和碰撞诊断，清除旧 v7 模型目录及对应 TensorBoard 事件文件，并从 v6 `step_000651200` 重新开始 v7：

- 严重碰撞惩罚：`10.0 -> 5.0`，不拆分碰撞类型；
- 保留原本抬升势能奖励：`lift_weight=15.0`、`lift_height=0.04`；
- 抓取奖励拆分：
  - `grasp_base = 0.2 * 0.9^(k_t-1) * G_t`；
  - `grasp_lift = 0.8 * lift_progress * 0.9^(k_lift_t-1) * G_t`；
  - `k_lift_t` 仅在 `G_t=1` 且抬升 ≥ `0.01 m` 时累计；
- 新增一次性里程碑奖励：首次满足 `G_t=1` 且抬升 ≥ `0.04 m` 时给 `+3.0`，每 episode 只发放一次且不因后续掉落扣回；
- 保持当前 v7 其他设置：保持 8 步、成功高度 4 cm、不添加速度惩罚、取消过高惩罚、学习率 `3e-4`；
- 仍从 `v6/checkpoints/step_000651200` 续训 150k 步，累计目标 `801,200`，新运行名 `stage1_grasp_ur5wrist_v7`。

验证结果：

- Windows：108 项测试中 103 项通过，5 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：108/108 全部通过；
- 旧 `stage1_grasp_ur5wrist_v7` 目录和对应 TensorBoard 事件已删除；
- 冒烟确认 v6 `step_000651200` 与当前配置可加载，`collision_penalty=5.0`、`lift_weight=15.0`、`grasp_table_fraction=0.2`、`grasp_lift_threshold=0.01`、`lift_milestone_bonus=3.0`；
- 当前阶段1奖励项为 `approach / collision_penalty / finger_closure / fingertip_distance / grasp_base / grasp_lift / hold / lift / lift_milestone / smooth_penalty / success`，不含 `contact` 和 `overlift_penalty`。

### 7.23 v7 成功后继续提高抬升奖励目标（2026-12-22）

新 v7 已稳定成功。从其 `final`（内部累计步数 802,752）继续训练 50k 步：

- 仅修改奖励配置 `reward_grasp.json` 的 `lift_height: 0.04 -> 0.06`；
- 成功判定高度 `env_grasp.json` 的 `grasp_lift_height` 保持 `0.04 m` 不变；
- 保持步数保持 8 步；
- 里程碑奖励复用 `lift_height`，因此一次性 +3 里程碑的触发高度从 4 cm 变为 6 cm；
- 从 `v7/final` 续训，新运行名 `stage1_grasp_ur5wrist_v8`，累计目标 `852,752`，再训练 50k 步；
- 暂不随机化物体初始位置和姿态。

### 7.24 v8 后提高成功难度并加入微小速度惩罚（2026-12-22）

在 v8 已达到稳定成功后，将下一阶段训练条件调整为：

- 成功抬升高度从 4 cm 提高到 8 cm，`env_grasp.json` 的 `grasp_lift_height=0.08`；
- 抬升奖励目标高度同步提高到 8 cm，`reward_grasp.json` 的 `lift_height=0.08`；
- 成功保持步数从 8 步恢复到 15 步（0.5 s）；
- 一次性 +3 里程碑奖励随 `lift_height` 提高到 8 cm；
- 保持碰撞惩罚 `5.0`、`lift_weight=15.0`、`hold_weight=0.4`、`success_bonus=30.0`、`grasp_base/grasp_lift` 不变；
- 新增微小速度惩罚：
  - 线性速度权重 `0.1`、参考尺度 `1.0 m/s`；
  - 角速度权重 `0.05`、参考尺度 `20 rad/s`；
  - 仅在 `grasp_valid=True` 且抬升 ≥ `0.01 m` 时生效；
  - 每步最大合计惩罚约 `-0.15`，不进入成功判定；
- 暂不随机化物体初始位置和姿态。

验证结果：

- Windows：109 项测试中 104 项通过，5 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：109/109 全部通过；
- 冒烟确认 v8 `step_000852752` 可在当前配置加载：`grasp_lift_height=0.08`、`grasp_stable_steps=15`、`lift_height=0.08`、速度惩罚参数 `(0.1, 0.05, 1.0, 20.0)`；
- 当前阶段1奖励项新增 `velocity_penalty`，不含 `contact` 与 `overlift_penalty`。

### 7.25 开启 35cm 过高惩罚并加强速度与防撞塑形（2026-12-22）

针对 v9 成功回合抬升至 38 cm、失败回合中 4/6 为 `wrist_2_link` 撞桌、2/6 为手指撞桌的问题，完成以下修改：

- 重新启用过高惩罚：
  - `overlift_penalty_weight=0.5`；
  - `overlift_height=0.35`；
  - `overlift_span=0.10`；
  - 35 cm 开始惩罚，45 cm 达到单步 `-0.5` 并封顶；
- 加强方块速度惩罚：
  - 线速度权重 `0.1 -> 0.4`，参考尺度 `1.0 -> 0.8 m/s`；
  - 角速度权重 `0.05 -> 0.25`，参考尺度 `20 -> 15 rad/s`；
  - 单步最大合计惩罚从 `-0.15` 提高到 `-0.65`；
- 新增 `arm_table_safety` 塑形项：
  - 从 Isaac Gym rigid body state 读取 UR5 各连杆的世界 z 坐标和线速度；
  - `arm_table_clearance = min(arm_link_z) - table_top_z`；
  - `arm_downward_speed = max(max(-arm_link_vz, 0))`；
  - 状态记录 `grasp_ever_valid`，仅在“曾经成功抓取过但当前失去抓取”时启用；
  - 权重 `3.0`，安全距离 `0.10 m`，向下速度尺度 `0.5 m/s`；
  - 单步最大惩罚约 `-3.0`，在接近桌面且向下运动时最强；
- 成功高度仍为 8 cm、保持步数仍为 15、碰撞惩罚 5.0、抬升权重 15.0、成功率奖励 30.0 保持不变。

验证结果：

- Windows：110 项测试中 105 项通过，5 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：110/110 全部通过；
- 冒烟确认 v9 `final` 可加载，奖励项包含 `overlift_penalty`、`velocity_penalty`、`arm_table_safety`；
- 初始状态 `arm_table_clearance≈0.089 m`、`arm_downward_speed≈0.072 m/s`，遥测正常。

### 7.26 收紧速度尺度并允许慢速重新抓取（2026-12-22）

根据 v9 中掉落后下压碰撞的诊断，完成以下修正：

- 方块速度惩罚尺度收紧：
  - `linear_velocity_scale: 0.8 -> 0.6 m/s`；
  - `angular_velocity_scale: 15.0 -> 10.0 rad/s`；
  - 权重保持 `0.4` / `0.25`，单步上限仍为 `-0.65`；
- 修正机械臂防撞塑形，避免阻止重新抓取：
  - 原公式在接近桌面时即使向下速度很低也会扣分；
  - 新公式改为乘以 `down_excess^2`，只在存在明显向下速度时扣分；
  - 缓慢靠近桌面或重新尝试抓取时惩罚接近 0，快速下压时仍会强烈惩罚；
- 保持 35 cm 过高惩罚、8 cm 成功高度、15 步保持、碰撞惩罚 5.0 等设置不变。

验证结果：

- Windows：110 项测试中 105 项通过，5 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：110/110 全部通过；
- 新测试验证：桌面附近向下速度为 0 时安全惩罚为 0；慢速 0.1 m/s 时仅约 -0.077；快速 0.5 m/s 时约 -0.75。

### 7.27 移除 `arm_table_safety` 奖励项

- 从当前奖励函数、奖励输入、环境状态采集和 `configs/reward_grasp.json` 中完整移除 `arm_table_safety`；
- 保留 `arm_table_force_threshold` 以及 `ContactMonitor` 的机械臂-桌面严重碰撞检测，碰撞仍会触发终止和 `collision_penalty`；
- 保留现有方块速度惩罚、碰撞惩罚、成功/保持/抬升等奖励不变；
- 历史 checkpoint 中的旧 `reward_config.json` 仅作为训练快照保留，不修改；续训或评估时应显式使用当前 `configs/reward_grasp.json`。

### 7.28 添加 `tool0_velocity_penalty` 与 `drop_penalty`

- 新增全程启用的 `tool0_velocity_penalty`：
  - 线速度权重 `0.20`，参考尺度 `0.8 m/s`；
  - 角速度权重 `0.10`，参考尺度 `6.0 rad/s`；
  - 单步最大合计 `-0.30`，不依赖抓取状态和抬升高度；
  - 从 Isaac Gym 刚体状态直接读取 `tool0` 的世界坐标系线速度和角速度。
- 新增 `drop_penalty`：
  - `drop_penalty_weight=3.0`；
  - `drop_detect_height=0.05 m`；
  - 方块抬升达到 5 cm 且至少一根手指有接触时待命；
  - 待命后接触手指数变为 0 时触发一次 `-3.0`；
  - 持续无接触不重复触发，重新接触后可在下一次掉落时再次触发；
  - episode reset 时清除待命状态。
- 当前奖励项新增 `tool0_velocity_penalty` 和 `drop_penalty`；碰撞检测、终止条件和其余奖励项不变。

验证结果：

- Windows：111 项测试通过，5 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：111/111 全部通过；
- 集成测试确认 `tool0` 刚体速度读取与 Isaac Gym rigid body state 一致。

### 7.29 调整速度尺度说明与掉落失败终止

关于 `cube` 与 `tool0` 速度尺度：

- `cube` 的 `0.6 m/s`、`10 rad/s` 和 `tool0` 的 `0.8 m/s`、`6 rad/s` 都是奖励函数的归一化/封顶尺度，不是 UR5 官方安全限值；
- `cube` 速度惩罚只在有效抓取且抬升至少 1 cm 后启用，用于限制被搬运物体的抖动和甩动；
- `tool0` 速度惩罚全程启用，用于抑制机械臂末端快速运动；线速度尺度略宽，为正常搬运保留速度，角速度尺度更严，用于抑制手腕快速甩动；
- UR5 的官方限制是关节层面的速度和力矩限制，部署时仍需结合具体速度与分离监控，不能把这两个奖励尺度直接当作安全认证阈值。

掉落失败规则调整：

- 掉落检测高度从 5 cm 提高到 8 cm，配置位于 `configs/env_grasp.json` 的 `task.termination.drop_detect_height`；
- 新增 `drop_fail_steps=9`，对应 30 Hz 控制频率下的 0.3 s；
- 达到 8 cm 且曾有手指接触后，接触手指数降为 0 并连续保持 9 个控制步才判定失败；中途重新接触会清零计时；
- 失败终止原因为 `drop_failed`，终止步给予一次 `-20.0` 惩罚（`drop_penalty_weight=20.0`）；
- `drop_penalty` 不再在每次失去接触时立即触发，而是由终止管理器确认掉落失败后触发。

验证结果：

- Windows：112 项测试通过，5 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：112/112 全部通过；
- 正式抓取配置冒烟确认 `drop_detect_height=0.08`、`drop_fail_steps=9`、`drop_penalty_weight=20.0`，并正常输出 `drop_failed` 与 `drop_penalty`。

### 7.30 修正方块初始静止高度与抬升零点

问题现象：

- 手部尚未接触方块时，渲染序列在第 9、18、27 步已显示 `cube_lift=0.2 cm`；
- 此前 v1–v6 的早期指标也出现过约 0.2 cm 的非抓取抬升。

根因：

- Isaac Gym/PhysX 默认方块与桌面的 `rest_offset` 均为 `0.001 m`，两者稳定接触间隔为 `0.002 m`；
- 方块从几何接触高度 `z=0.825 m` 生成后，第一步被接触求解器稳定到 `z=0.827 m`；
- 抬升指标和奖励仍以生成高度 `0.825 m` 为零点，因此把 2 mm 物理稳定位移误计为抬升；
- 这不是渲染错误，也不是手提前接触方块，且不修改 PhysX 接触偏移以保持已有策略的动力学一致性。

修正：

- `env_grasp.json`、`env_stage1.json` 和 `smoke_config.json` 的方块初始中心高度改为 `0.827 m`；
- `RewardFunction` 和 `TerminationConfig` 的默认初始方块高度改为 `0.827 m`；
- 奖励抬升量、成功高度和评估中的 `cube_lift` 均以 PhysX 静止高度 `0.827 m` 为零点；
- 新增集成测试断言零动作第一步的 `cube_lift` 约等于 0；
- 不修改物理接触偏移、质量、摩擦、阻尼或既有 v1–v12 checkpoint 文件。

验证结果：

- Windows：112 项测试通过，5 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：112/112 全部通过；
- 零动作连续 30 步：方块中心稳定在约 `0.8269997 m`，`info["cube_lift"]` 约 `-0.0003 mm`，不再出现虚假的 `+2 mm` 抬升；
- 使用修正后的配置重放 `v12/final`：确定性回合仍以 `success@63` 成功终止。

### 7.31 实现方块初始位置与 Z 轴偏航随机化

配置：

- 在 `configs/env_grasp.json` 的 `task.cube_initial_randomization` 中启用：
  - `x_range = [0.20, 0.35] m`；
  - `y_range = [-0.15, 0.15] m`；
  - `yaw_deg_range = [0.0, 90.0]`；
  - `z` 保持 `0.827 m`。
- 阶段 0 的 `env_stage1.json` 未启用随机化，保持固定初始位姿。

实现：

- 新增 `CubeRandomizationConfig` 和 `sample_cube_initial_poses()`；
- `load_env_config()` 解析并校验随机范围、yaw 范围、桌面边界和水平对角线占用；
- `IsaacVecEnv._reset_envs()` 对每次 reset 的环境分别采样 `x/y/yaw`，并写入该环境对应的 cube root state；
- 采样四元数固定为 `[0, 0, sin(yaw/2), cos(yaw/2)]`，`z` 固定为场景初始高度 `0.827 m`；
- 环境内部使用独立 `np.random.Generator`，训练和评估通过 `seed` 初始化；
- 每个 episode 的初始 `x/y/yaw` 会写入 `info` 和 `evaluate.py` 的 `metrics.json`；
- `render_checkpoint_eval.py` 与 `evaluate.py` 均支持固定随机种子，保证评估可复现；
- 阶段 0 与固定模式保持向后兼容。

验证结果：

- Windows：114 项测试通过，5 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：114/114 全部通过；
- 4 并行环境冒烟：初始 `x/y/yaw` 均在范围内，`z=0.827 m`，实际 rigid body pose 与采样 pose 一致；
- 零动作第一步 `cube_lift` 为约 `0.0003–0.0009 mm`；再次 reset 会重新采样不同初始位姿。

### 7.32 缩小随机化范围并重训 v13

第一次 v13 结果：

- 使用 `x ∈ [0.20, 0.35]`、`y ∈ [-0.15, 0.15]`、`yaw ∈ [0°, 90°)` 训练 50k；
- 自动评估因 `eval_episodes=1`，所有 checkpoint 都只评估 seed 0 的同一个位姿 `(x=0.2025, y=0.094, yaw=82.1°)`，显示成功率为 0；
- 12 个随机位姿评估：v12/final 为 0/12，旧 v13 25k 为 4/12，50k 为 1/12，final 为 1/12；
- 失败主要为手部撞桌（`hw_Link9`、`hw_Link16` 等）和 `wrist_1_link` 撞桌，均发生在抬升前；
- 原始固定位姿下旧 v13 仍可成功，说明不是随机化实现或环境损坏，而是完整随机范围对固定位姿策略的分布跳变过大。

重训前修改：

- `configs/ppo_stage1.json` 的 `eval_episodes: 1 -> 12`；
- `configs/env_grasp.json` 的随机化范围缩小为：
  - `x_range = [0.225, 0.30]`；
  - `y_range = [-0.05, 0.05]`；
  - `yaw_deg_range = [0.0, 90.0]`；
- 删除旧 v13 模型目录和对应 TensorBoard 事件；
- 从 `v12/final` 重新续训 50k，运行名仍为 `stage1_grasp_ur5wrist_v13`。

新 v13 自动评估结果（12 回合）：

- `step_001056352`：成功率 8.3%，平均奖励 4.12，平均最大抬升 4.2 cm，严重碰撞率 83.3%；
- `step_001081352`：成功率 33.3%，平均奖励 17.88，平均最大抬升 10.9 cm，严重碰撞率 58.3%；
- `final`：成功率 25.0%，平均奖励 14.14，平均最大抬升 6.6 cm，严重碰撞率 75.0%；
- 当前最佳 checkpoint 为 `step_001081352`，但随机化抓取仍严重依赖初始位置，碰撞率偏高。

### 7.33 改为固定位置仅随机 yaw 并重训 v13

根据碰撞诊断，碰撞主要发生在低位接近/桌面抓取阶段，由 `wrist_1_link/wrist_2_link-table`、`hw_Link16/hw_Link9-table` 构成，说明同时随机位置和 yaw 对固定位姿策略的分布跳变仍然过大。

新一轮课程设置：

- 丢弃此前的全部 v13 模型与对应 TensorBoard 日志；
- 从 `v12/final` 重新开始新的 v13；
- 新 v13 只学习固定位置下的 Z 轴旋转抓取：
  - `x_range = [0.25, 0.25]`；
  - `y_range = [0.0, 0.0]`；
  - `yaw_deg_range = [0.0, 90.0]`；
  - `z = 0.827 m` 固定；
- `CubeRandomizationConfig` 允许启用随机化时 `x/y` 为单点范围，但要求 yaw 范围仍为正区间；
- 自动评估保持 `eval_episodes=12`；
- 训练 75k，累计目标 `v12/final 1,031,352 + 75,000 = 1,106,352`，运行名仍为 `stage1_grasp_ur5wrist_v13`。

验证结果：

- Windows：114 项测试通过，5 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：114/114 全部通过；
- 单点 `x/y` 与随机 yaw 的采样测试通过。

### 7.34 收紧 target_kl

- 根据 v13 yaw-only 训练中 25k 后出现的策略振荡与退化，将 `configs/ppo_stage1.json` 的 `target_kl` 从 `0.04` 收紧到 `0.03`；
- 保持学习率、网络结构、rollout 和 batch 等其余 PPO 参数不变；
- `target_kl` 不属于续训严格一致性校验字段，允许在续训时直接覆盖。

### 7.35 缩短 checkpoint 保存间隔并计划从 v13 25k 续训

- 将 `configs/ppo_stage1.json` 的 `training.save_freq_timesteps` 从 `25000` 缩短为 `10000`；
- 保持 `target_kl=0.03`、`eval_episodes=12` 和其余 PPO 参数不变；
- 计划从 `v13/checkpoints/step_001056352`（累计 1,056,352 步）继续训练 40k，累计目标 1,096,352；
- 结果继续写入 `stage1_grasp_ur5wrist_v13`，以便按更密 checkpoint 选择最佳模型。

### 7.36 开启 v14 小范围位置随机化

- 以 `v13/checkpoints/step_001066352` 作为 yaw-only 阶段最佳模型；
- v14 保持学习率 `3e-4`、`target_kl=0.03`、`eval_episodes=12`、checkpoint 间隔 `10k` 不变；
- 位置随机化范围设为：
  - `x_range = [0.24, 0.26]`；
  - `y_range = [-0.02, 0.02]`；
  - `yaw_deg_range = [0.0, 90.0]`；
  - `z = 0.827 m` 固定；
- 计划从 `step_001066352`（累计 1,066,352 步）续训 60k，累计目标 1,126,352，新运行名 `stage1_grasp_ur5wrist_v14`。

### 7.37 允许续训时覆盖学习率

- 将 `learning_rate` 从 `RESUME_PPO_KEYS` 中移除，其余 policy 结构和 rollout 关键 PPO 超参数继续严格校验；
- 新增 `apply_resume_learning_rate()`：
  - 将当前配置中的学习率写入 `model.learning_rate`；
  - 调用 `_setup_lr_schedule()` 更新调度器；
  - 同步更新 `model.policy.optimizer.param_groups` 中所有学习率；
- `PPO.load()` 后续训可以直接使用新的学习率，不需要修改 checkpoint 文件；
- 当前配置文件中的学习率仍保持 `3e-4`，是否使用 `1e-4` 等更小值由后续训练命令的配置决定。

### 7.38 降低 v14 学习率并重训

- 将 `configs/ppo_stage1.json` 的 `learning_rate` 从 `3e-4` 降到 `1e-4`；
- 保留 `target_kl=0.03`、`eval_episodes=12`、`save_freq_timesteps=10000`；
- 删除旧 v14 模型目录和对应 TensorBoard 事件文件；
- 从 `v13/checkpoints/step_001066352`（累计 1,066,352 步）重新续训 30k，累计目标 1,096,352，运行名为 `stage1_grasp_ur5wrist_v14`。

### 7.39 v14 扩大位置随机化范围

- 从 `v14/final`（累计 1,097,072 步）继续训练 50k，累计目标 1,147,072；
- 当前配置继续使用 `learning_rate=1e-4`、`target_kl=0.03`、`eval_episodes=12`、checkpoint 间隔 `10k`；
- 位置随机化范围调整为：
  - `x_range = [0.22, 0.28]`；
  - `y_range = [-0.05, 0.05]`；
  - `yaw_deg_range = [0.0, 90.0]`；
  - `z = 0.827 m` 固定。

### 7.40 v15 进一步扩大位置随机化范围

- 从 `v14/final`（累计 1,148,272 步）继续训练 50k，累计目标 1,198,272；
- 新运行名 `stage1_grasp_ur5wrist_v15`，保留 `v14/final` 不被覆盖；
- 保持 `learning_rate=1e-4`、`target_kl=0.03`、`eval_episodes=12`、checkpoint 间隔 `10k`；
- 位置随机化范围调整为：
  - `x_range = [0.20, 0.30]`；
  - `y_range = [-0.08, 0.08]`；
  - `yaw_deg_range = [0.0, 90.0]`；
  - `z = 0.827 m` 固定。

### 7.41 加强抓取保持奖励、提高掉落惩罚并加入质量随机化

- 奖励调整：
  - `hold_weight: 0.4 -> 0.5`；
  - `drop_penalty_weight: 20.0 -> 25.0`；
  - 其余奖励参数保持不变；
- 质量随机化：
  - `configs/env_grasp.json` 新增 `task.cube_mass_randomization`：
    - `enabled = true`；
    - `mass_range = [0.04, 0.08] kg`；
  - 每次 reset 按环境均匀采样质量；
  - 通过 Isaac Gym `set_actor_rigid_body_properties(..., recomputeInertia=True)` 更新该环境方块质量并重算惯量；
  - `eval` 与 `info` 记录 `cube_mass` / `initial_cube_mass`；
  - `z = 0.827 m` 和方块几何尺寸保持不变。

验证结果：

- Windows：117 项测试通过，5 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：117/117 全部通过；
- 4 并行环境质量冒烟：采样质量均在 `[0.04, 0.08] kg` 内，实际 rigid body mass 与采样值一致，惯性张量随质量正确重算；
- 零动作第一步抬升约 `-0.0008–0.0009 mm`，质量随机化不引入初始高度误差。

### 7.42 增加食指显式塑形

- 保留 `overlift_height=0.35` 不变；
- 保留评估逻辑和评估指标不变；
- 将指腹距离势能由：

  `0.5*拇指 + 0.5*其余四指最大值`

  改为：

  `0.5*拇指 + 0.25*食指 + 0.25*其余三指最大值`；
- `RewardFunction` 增加 `index_finger_index` 参数，环境中从 `fingertip_links` 顺序显式解析 `index`，当前为索引 3；
- 食指不再能被 `max` 操作完全替代，接近方块时可获得独立正势能收益。

### 7.43 提高食指权重并加入多指接触奖励（已撤销）

- 该修改已由 7.44 撤销，当前配置不包含多指接触奖励，食指权重恢复为 `0.25`；
- 食指接近权重：`0.25 -> 0.40`；
- 其余三指最大值权重：`0.25 -> 0.10`；
- 拇指权重保持 `0.50`，使指腹势能总权重仍为 `1.00`；
- 新增 `multi_finger_contact_weight = 2.0`：
  - 仅在掌心门控内计算；
  - 使用 `contact_potential = finger_contact_count / 5` 的有界势能；
  - 接触手指从 `k` 增加到 `k+1` 时增加奖励；
  - 首次进入门控只建立基线，离开门控后不计分；
- 保留 `overlift_height=0.35` 和现有评估内容不变。

验证结果：

- Windows：118 项测试通过，5 项 Isaac Gym 集成测试按环境跳过。

### 7.44 撤销 v18 奖励修改并清除 v18 训练

- 撤销 7.43 的奖励修改：
  - 食指权重恢复为 `0.25`；
  - 其余三指最大值权重恢复为 `0.25`；
  - 从 `RewardConfig`、奖励计算、配置和测试中完整移除 `multi_finger_contact`；
- 保留 7.42 的食指显式 `0.25` 塑形；
- 保留 `hold_weight=0.5`、`drop_penalty_weight=25.0` 和 `mass_range=[0.04,0.08]`；
- 删除 v18 模型目录及对应 TensorBoard 日志；
- v17 及其 checkpoint 保持不变。

验证结果：

- Windows：117 项测试通过，5 项 Isaac Gym 集成测试按环境跳过；
- `reward_grasp.json` 中不存在 `multi_finger_contact_weight`；
- v18 模型目录已不存在。

### 7.45 v18 方块几何尺寸随机化

- 在 `configs/env_grasp.json` 的 `task` 下新增：

```json
"cube_size_randomization": {
  "enabled": true,
  "edge_length_range": [0.045, 0.055]
}
```

- 名义边长保持 `0.05 m`；每次 reset 为每个并行环境独立采样边长 `L ∈ [0.045, 0.055] m`。
- 通过 Isaac Gym `set_actor_scale(env, cube_actor, L / 0.05)` 缩放方块 actor，使碰撞体、质量属性和渲染几何保持一致。
- 方块初始中心高度随边长联动，保持与桌面之间原有的 `0.002 m` PhysX 稳定接触间隔：

```text
z_init(L) = table_top_z + 0.5 * L + 0.002
          = 0.800 + 0.5 * L + 0.002
```

  - `L = 0.045 m` 时 `z_init = 0.8245 m`；
  - `L = 0.050 m` 时 `z_init = 0.8270 m`；
  - `L = 0.055 m` 时 `z_init = 0.8295 m`。

- 每个 reset 的执行顺序：
  1. 采样位置、yaw、边长；
  2. 按边长重算初始高度并写入 root state；
  3. 调用 `set_actor_scale` 缩放方块；
  4. 独立采样质量 `m ∈ [0.04, 0.08] kg`；
  5. 调用 `set_actor_rigid_body_properties(..., recomputeInertia=True)` 写回质量并重算惯量。
- 质量随机化与尺寸随机化相互独立，不按恒密度耦合；缩放后实际惯量满足实心立方体公式：

```text
I_xx = I_yy = I_zz = m * L^2 / 6
```

- 所有逐环境几何计算已改为读取当前 `cube_half_extents`：
  - 掌心接近觉 ray-AABB 距离；
  - 掌心到方块表面距离；
  - 五个指腹到方块表面距离；
  - 奖励中的 lift / grasp / overlift 相对于各环境自身初始高度；
  - 终止条件中的抬升阈值与掉落检测；
  - `info` / `eval` 记录 `cube_edge_length`、`cube_initial_z`；
  - 离线 URDF 渲染按实际半边长绘制方块。
- 观测空间与动作空间维度保持不变；不额外加入物体参数输入，尺寸变化通过相对位姿与接近觉读数隐式体现。
- 旧配置未提供 `cube_size_randomization` 时默认关闭，回退到名义 `0.05 m`；`configs/env_stage1.json` 保持关闭。

验证结果：

- Windows：125 项测试通过，6 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：125/125 全部通过；
- 4 并行环境冒烟：边长均在 `[0.045, 0.055] m`、actor scale 与 `L / 0.05` 一致、初始高度误差 `< 1e-7 m`、质量与惯量正确；
- 零动作第一步方块高度变化约 `1e-6 m`；
- 240 步超时 auto-reset 后再次验证边长重采样、缩放、初始高度、质量和惯量均正确。

### 7.46 v18 尺寸随机化 50k 训练与评估

- 从 v17 最佳 checkpoint `stage1_grasp_ur5wrist_v17/checkpoints/step_001258272`（累计 1,258,272 步）续训；
- 运行名 `stage1_grasp_ur5wrist_v18`；
- 配置：方块边长 `L ∈ [0.045, 0.055] m`，质量 `m ∈ [0.04, 0.08] kg`；
- 目标累计步数 `1,308,272`，实际结束 `1,309,472`（PPO 每个 rollout 为 2048 步，实际多训练 1,200 步，属正常取整）。

12 回合自动评估：

| checkpoint | 成功率 | 平均奖励 |
| --- | ---: | ---: |
| `step_001268272` | 83.3% | 50.03 |
| `step_001278272` | 91.7% | 55.11 |
| `step_001288272` | 83.3% | 50.07 |
| `step_001298272` | 75.0% | 45.37 |
| `step_001308272` | 66.7% | 38.18 |
| `final` | 91.7% | 54.52 |

为降低 12 回合评估噪声，对 v17 基线和两个 v18 并列候选做了 100 回合同口径评估（seed=0，随机初始化）：

| 模型 | 成功率 | 平均奖励 | 严重碰撞率 | 平均最大抬升 | 平均抓取保持步数 | 失败原因 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| v17 `step_001258272` | 70.0% | 41.98 | 24.0% | 0.210 m | 11.4 | 24 severe_collision，6 drop_failed |
| v18 `step_001278272` | 82.0% | 49.56 | 16.0% | 0.217 m | 12.3 | 16 severe_collision，2 drop_failed |
| v18 `final` | 82.0% | 48.90 | 14.0% | 0.234 m | 12.7 | 14 severe_collision，4 drop_failed |

结论：

- 加入 `4.5–5.5 cm` 尺寸随机化后，100 回合成功率由 70.0% 提升到 82.0%，平均奖励由 41.98 提升到 49.56，效果明显；
- 两个候选成功率相同，`step_001278272` 在 12 回合和 100 回合评估中平均奖励均更高，选为 v18 最佳 checkpoint；
- 评估报告：`artifacts/reports/eval_v17_best_100_uniform.json`、`eval_v18_step1278272_100_uniform.json`、`eval_v18_final_100_uniform.json`；
- 由于 v18 效果好，按计划只向更重方向扩大质量随机化范围，不降低质量下界。

### 7.47 v19 扩大质量随机化并续训 50k

- 质量随机化范围调整为 `m ∈ [0.04, 0.10] kg`，下界保持 `0.04 kg` 不变，仅把上界从 `0.08 kg` 提高到 `0.10 kg`；
- 尺寸随机化范围保持 `L ∈ [0.045, 0.055] m`；
- 从 v18 最佳 checkpoint `stage1_grasp_ur5wrist_v18/checkpoints/step_001278272`（累计 1,278,272 步）续训；
- 运行名 `stage1_grasp_ur5wrist_v19`；
- 目标累计步数 `1,328,272`，实际结束 `1,329,472`（多训练 1,200 步）；
- v18 checkpoint 自带的 `env_config.json` 仍保留 `m ∈ [0.04, 0.08] kg`，可复现原 v18 结果；当前 `configs/env_grasp.json` 为 v19 配置 `m ∈ [0.04, 0.10] kg`。

12 回合自动评估：

| checkpoint | 成功率 | 平均奖励 |
| --- | ---: | ---: |
| `step_001288272` | 75.0% | 45.63 |
| `step_001298272` | 83.3% | 50.39 |
| `step_001308272` | 66.7% | 37.88 |
| `step_001318272` | 58.3% | 35.76 |
| `step_001328272` | 83.3% | 49.75 |
| `final` | 75.0% | 44.22 |

按平均奖励选出 v19 最佳 checkpoint 为 `step_001298272`。对其在 `m ∈ [0.04, 0.10] kg`、`L ∈ [0.045, 0.055] m` 下做 100 回合独立评估：

- 成功率 80.0%，平均奖励 48.62，严重碰撞率 20.0%；
- 平均最大抬升 0.215 m，平均抓取保持步数 12.1；
- 失败原因为 20 次 severe_collision；
- 按质量分层（每层样本较少，仅作趋势参考）：
  - `[0.040, 0.055) kg`：17 回合，71%；
  - `[0.055, 0.070) kg`：28 回合，89%；
  - `[0.070, 0.085) kg`：22 回合，73%；
  - `[0.085, 0.100) kg`：33 回合，82%。

评估报告：`artifacts/reports/eval_v19_step1298272_100_uniform.json`。

结论：在质量上界提高到 `0.10 kg` 后，v19 最佳模型在更重的分布下仍保持 80% 的 100 回合成功率，最高质量区间 `[0.085, 0.100] kg` 成功率为 82%，说明向更重方向扩展质量随机化是可行的。

### 7.48 v20 食指专属一次性奖励与 100k 训练

- 保持 `grasp_valid` 定义不变（仍为拇指接触 + 任意一根其余手指接触），不直接把食指加入有效抓取要求；
- 在 `configs/reward_grasp.json` 中新增两个独立奖励项：
  - `index_contact_bonus = 5.0`：食指接触方块，同时拇指接触，且中指/无名指/小指中至少一根接触时触发，每回合只奖励一次；
  - `index_success_bonus = 10.0`：终止判定为成功的这一步，如果食指仍与方块接触，再奖励一次；
- 奖励函数为两个奖励分别维护一次性状态，并在 reset 时清零；
- `info` 新增 `index_contact`、`finger_contacts`（五根手指的接触布尔值）、`index_joint`（`joint4` 角度）；
- `evaluate.py` 的每回合指标新增：
  - `index_contact_steps`；
  - `index_contact_at_success`；
  - `final_index_joint`。

训练设置：

- 从 v19 最佳 `stage1_grasp_ur5wrist_v19/checkpoints/step_001298272`（累计 1,298,272 步）续训；
- 运行名 `stage1_grasp_ur5wrist_v20`；
- 目标累计步数 `1,398,272`（新增 100k），实际结束 `1,398,624`；
- 尺寸 `L ∈ [0.045, 0.055] m`，质量 `m ∈ [0.04, 0.10] kg`；PPO、学习率、奖励其余项保持不变。

自动评估结果（12 回合）：

- 训练过程中出现明显波动，最低约 50%，说明提高食指权重后需要较长适应期；
- `step_001398272`：成功率 91.7%，平均奖励 57.24；
- `final`：成功率 91.7%，平均奖励 54.44；
- 选 `step_001398272` 为 v20 最佳 checkpoint。

与 v19 最佳 checkpoint 的 100 回合同口径评估对比（seed=0，随机初始化）：

| 指标 | v19 `step_001298272` | v20 `step_001398272` |
| --- | ---: | ---: |
| 成功率 | 80.0% | 93.0% |
| 平均奖励 | 48.62 | 58.61 |
| 成功回合中曾出现食指接触 | 4.0%（3/80） | 14.0%（13/93） |
| 成功时食指仍接触 | 3.0%（2/80） | 10.8%（10/93） |
| 成功回合终止时 `joint4` 平均角度 | 0.28 rad | 0.47 rad |

结论：

- 两次一次性奖励使食指参与率明显提高，同时整体成功率从 80% 提升到 93%，平均奖励提升约 10 分；
- 但成功时食指仍接触的比例只有约 11%，说明食指接触仍是一个稀疏事件，策略尚未把食指作为主要抓取手指；
- 如果继续强化，下一步应优先增加更密集的食指接近/闭合塑形，或增加“连续接触若干步”的奖励，而不是现在直接修改 `grasp_valid`。

评估报告：`artifacts/reports/eval_v19_step1298272_100_uniform_index.json`、`artifacts/reports/eval_v20_step1398272_100_uniform.json`。

验证结果：

- Windows：127 项测试通过，6 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：127/127 全部通过。

### 7.49 连续食指接触时长奖励（已实现）

- 在 `configs/reward_grasp.json` 中新增：
  - `index_contact_duration_weight = 0.01`（v21 按用户指定从 0.05 下调）；
  - `index_contact_duration_steps = 15.0`。
- 触发门控与一次性食指接触奖励一致：拇指接触、食指接触，且中指/无名指/小指中至少一根接触。
- 连续计数：
  - 满足门控时 `s_t = s_{t-1} + 1`；
  - 任一步不满足门控时 `s_t = 0`。
- 单步奖励：

```text
r_cont,t = w * min(s_t, K)   当 c_t < K
         0                  当 c_t >= K
```

其中 `w = 0.01`，`K = 15`，`c_t` 为当前 episode 已获得连续接触奖励的总步数（不随断触清零）。

- 单步奖励随连续接触步数线性增长，15 步时单步最高 `0.15`；每个 episode 最多奖励 15 个接触步，故总上限为：

```text
0.01 * (1 + 2 + ... + 15) = 1.2
```

- 该上限防止策略通过在桌面上保持食指接触刷分，同时给“连续夹持食指”提供比原来一次性奖励更密集的信号。
- 原有的一次性奖励保持不变：
  - `index_contact_bonus = 5.0`；
  - `index_success_bonus = 10.0`。
- `grasp_valid` 定义保持不变。
- 已补充单元测试，覆盖奖励递增、断触重置、每回合上限和配置校验。

验证结果：

- Windows：128 项测试通过，6 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：128/128 全部通过；
- v21 训练使用 `w = 0.01`，从 v20 最佳 `stage1_grasp_ur5wrist_v20/checkpoints/step_001398272` 继续 100k。

### 7.50 v21 连续食指接触权重 0.01 的 100k 训练结果

- 按用户指定，将 `index_contact_duration_weight` 从 `0.05` 调整为 `0.01`（注意该值比 0.05 更小，连续奖励被削弱）；
- `index_contact_duration_steps` 保持 `15.0`，一次性奖励仍为 `index_contact_bonus=5.0`、`index_success_bonus=10.0`；
- 从 v20 最佳 `stage1_grasp_ur5wrist_v20/checkpoints/step_001398272`（累计 1,398,272 步）续训；
- 运行名 `stage1_grasp_ur5wrist_v21`；
- 目标累计步数 `1,498,272`，实际结束 `1,498,624`；
- 尺寸 `L ∈ [0.045, 0.055] m`、质量 `m ∈ [0.04, 0.10] kg` 保持不变。

12 回合自动评估最佳 checkpoint：

- `step_001458272`：成功率 100%（12/12），平均奖励 61.79；
- `step_001468272`、`step_001478272`：成功率 100%，平均奖励约 60.4；
- 训练末段出现退化：`final` 为 75%，`step_001488272` 为 75%。

100 回合独立评估（seed=0，随机初始化）对比：

| 模型 | 成功率 | 平均奖励 | 成功回合中曾出现食指接触 | 成功时食指仍接触 | 成功回合终止时 `joint4` 平均角度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v20 `step_001398272` | 93.0% | 58.61 | 14.0%（13/93） | 10.8%（10/93） | 0.47 rad |
| v21 `step_001408272`（10k 处） | 88.0% | 55.36 | 17.0%（15/88） | 13.6%（12/88） | 0.52 rad |
| v21 `step_001458272`（60k 处） | 93.0% | 56.03 | 1.1%（1/93） | 1.1%（1/93） | 0.24 rad |

结论：

- `0.01` 的连续奖励强度不足以维持食指接触，训练后期策略重新回到不依赖食指的高成功率策略；
- 主要目标“让食指参与抓取”没有达成，v20 仍比 v21 末段更依赖食指；
- 如果目标是增强食指使用，连续奖励权重应高于 `0.01`，建议下一轮从 v20 或 v21 的 `step_001408272` 试验 `0.05` 或 `0.10`；
- 如果目标只是维持成功率，v21 `step_001458272` 的成功率与 v20 持平（93%），但平均奖励略低且几乎不使用食指。

评估报告：`artifacts/reports/eval_v21_step1458272_100_uniform.json`、`artifacts/reports/eval_v21_step1408272_100_uniform.json`。

### 7.51 v21 修正连续奖励为 0.1 并续训 90k

- 用户更正：`index_contact_duration_weight` 应为 `0.1`，而非 `0.01`；
- 实际配置：
  - `index_contact_duration_weight = 0.1`；
  - `index_contact_duration_steps = 15.0`；
  - `index_contact_bonus = 5.0`；
  - `index_success_bonus = 10.0`；
- 为避免从已退化的 `v21/final`（75%）继续，从 v21 阶段中表现最好的 `stage1_grasp_ur5wrist_v21/checkpoints/step_001458272`（累计 1,458,272 步）续训；
- 使用原运行名 `stage1_grasp_ur5wrist_v21`，目标累计步数 `1,548,272`（新增 90k），实际结束 `1,548,384`；
- 同运行名导致 `step_001468272` 及之后的 checkpoint 和 `final` 被本轮 0.1 续训覆盖；`step_001408272` 至 `step_001458272` 仍保留 0.01 阶段结果。

12 回合自动评估（0.1 续训阶段）：

- `step_001528272`：成功率 91.7%，平均奖励 56.63（本轮最佳）；
- `step_001508272`：成功率 83.3%，平均奖励 50.35；
- `step_001548272`：成功率 83.3%，平均奖励 51.01；
- `final`：成功率 83.3%，平均奖励 49.00。

100 回合独立评估（seed=0，随机初始化）对比：

| 模型 | 成功率 | 平均奖励 | 成功回合中曾出现食指接触 | 成功时食指仍接触 | 成功回合平均食指接触步数 | 成功回合 `joint4` 平均角度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v20 `step_001398272` | 93.0% | 58.61 | 14.0% | 10.8% | 0.48 | 0.47 rad |
| v21 0.01 `step_001408272` | 88.0% | 55.36 | 17.0% | 13.6% | 0.98 | 0.52 rad |
| v21 0.01 `step_001458272` | 93.0% | 56.03 | 1.1% | 1.1% | 0.03 | 0.24 rad |
| v21 0.1 `step_001528272` | 89.0% | 53.80 | 4.5% | 3.4% | 0.13 | 0.32 rad |

结论：

- 将连续奖励从 `0.01` 提高到 `0.1` 后，成功率和平均奖励较 `step_001458272`（0.01 阶段）有所下降，食指接触率仍然偏低；
- 仅提高“已经接触之后”的一次性和连续奖励权重，没有解决“食指如何首次稳定接触”的稀疏奖励问题；
- 当前最均衡的模型仍是 v20 `step_001398272`（成功率 93%、成功时食指接触 10.8%）或 v21 0.01 阶段的 `step_001408272`（成功率 88%、成功时食指接触 13.6%）；
- 若继续攻食指，应优先增加接触前的密集食指塑形（例如提高食指指腹接近权重、加入 `joint4` 闭合/指尖距离势能），而不是继续增大接触后的稀疏奖励。

评估报告：`artifacts/reports/eval_v21_step1528272_100_uniform.json` 及此前的 `eval_v21_step1408272_100_uniform.json`、`eval_v21_step1458272_100_uniform.json`。

### 7.52 食指接触权重 0.2 与独立指尖距离势能（已实现，待训练）

- 将连续食指接触奖励权重从 `0.1` 提高到 `0.2`：
  - `index_contact_duration_weight = 0.2`；
  - `index_contact_duration_steps = 15.0`；
  - 单步奖励仍为 `0.2 * min(s_t, 15)`，每个 episode 最多 15 个接触步，因此连续奖励总上限为 `0.2 * (1+...+15) = 24.0`；
- 原有一次性奖励保持不变：
  - `index_contact_bonus = 5.0`；
  - `index_success_bonus = 10.0`；
- 新增独立的食指指尖-方块距离连续势能奖励：
  - `index_fingertip_distance_weight = 2.0`；
  - 复用已有的指腹最近点、表面距离计算和 `fingertip_max_distance=0.12`、`fingertip_min_distance=0.005`；
  - 定义食指指尖接近度：

```text
c_index = clip(1 - max(d_index, d_min) / d_max, 0, 1)
```

  - 势能奖励为：

```text
r_index_tip,t = w_index_tip * (c_index,t - c_index,t-1)
```

  - 仅在掌心门控内生效：掌心法向与方块方向夹角 `<= 30°`，掌心到方块表面距离 `< 5 cm`；
  - 首次进入门控只建立势能基线，不产生跳变；离开门控时不奖励；
  - 该独立项不会放大原有的拇指和其余三指指腹权重。
- 当前 `fingertip_distance_weight = 4.0`，原有势能为：

```text
0.5 * c_thumb + 0.25 * c_index + 0.25 * max(c_middle, c_ring, c_little)
```

  其中食指原有最大贡献仅为 `4.0 * 0.25 = 1.0`；新增独立食指势能后，食指接近度最大贡献提高到 `1.0 + 2.0 = 3.0`，且不影响其他手指的塑形权重。

验证结果：

- Windows：129 项测试通过，6 项 Isaac Gym 集成测试按环境跳过；
- WSL Isaac Gym：129/129 全部通过；
- v22 训练结果见 7.53。

### 7.53 v22 食指指尖势能与 0.2 连续奖励的 80k 训练结果

- 从 v20 最佳 `stage1_grasp_ur5wrist_v20/checkpoints/step_001398272`（累计 1,398,272 步）新开 v22；
- 运行名 `stage1_grasp_ur5wrist_v22`；
- 目标新增 80k，目标累计 `1,478,272`，实际结束 `1,480,192`；
- 配置：尺寸 `[0.045, 0.055] m`、质量 `[0.04, 0.10] kg`、`fingertip_distance_weight=4.0`、`index_fingertip_distance_weight=2.0`、`index_contact_bonus=5.0`、`index_success_bonus=10.0`、`index_contact_duration_weight=0.2`、`index_contact_duration_steps=15.0`。

12 回合自动评估：

- `step_001408272`：66.7%，43.49；
- `step_001418272`：66.7%，40.20；
- `step_001428272`：58.3%，34.76；
- `step_001438272`：83.3%，51.03；
- `step_001448272`：83.3%，51.76；
- `step_001458272`：66.7%，42.39；
- `step_001468272`：75.0%，51.62；
- `step_001478272`：91.7%，58.16（自动评估最佳）；
- `final`：83.3%，50.68。

100 回合独立评估（seed=0，随机初始化）对比：

| 模型 | 成功率 | 平均奖励 | 成功回合中曾出现食指接触 | 成功时食指仍接触 | 平均食指接触步数 | `joint4` 平均角度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v20 `step_001398272` | 93.0% | 58.61 | 14.0% | 10.8% | 0.48 | 0.47 rad |
| v22 `step_001468272` | 82.0% | 54.22 | 20.7% | 17.1% | 0.89 | 0.53 rad |
| v22 `step_001478272` | 87.0% | 56.65 | 16.1% | 11.5% | 0.95 | 0.50 rad |

结论：

- 新增食指指尖势能和提高连续接触权重后，食指参与率确实进一步提高（最佳食指模型成功时接触率 17.1%），说明密集接触前塑形是有效的方向；
- 但食指参与率提高伴随着成功率下降（从 v20 的 93% 降到 82%–87%）和平均奖励下降，说明当前奖励强度偏强，存在成功率与食指使用之间的权衡；
- 如果优先保证成功率，v22 `step_001478272`（87%）或 v20 `step_001398272`（93%）更好；
- 如果优先提高食指使用，v22 `step_001468272` 是目前食指参与率最高的模型（17.1%），但成功率降到 82%；
- 下一步若要平衡，可考虑将 `index_contact_duration_weight` 或 `index_fingertip_distance_weight` 略微下调，或从 v20 以更小的食指奖励重新训练。

评估报告：`artifacts/reports/eval_v22_step1468272_100_uniform.json`、`artifacts/reports/eval_v22_step1478272_100_uniform.json`。

