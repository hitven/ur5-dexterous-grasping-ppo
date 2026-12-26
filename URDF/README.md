# URDF 资产目录

本目录只存放 UR5、腕手机构和二者组合后的 URDF/Mesh/配置资产，不包含强化学习环境代码。

## 目录结构

```text
URDF/
├── ur5_description/
│   ├── config/ur5/          # 官方 UR5 关节限位、运动学、物理和视觉参数
│   ├── meshes/ur5/          # 官方 UR5 视觉 DAE 和碰撞 STL
│   ├── urdf/ur5.urdf        # 已展开、路径已修复的静态 URDF
│   └── xacro/               # 官方 Xacro 源文件
├── hw_description/
│   ├── config/              # 腕手关节名称配置
│   ├── meshes/              # 21 个腕手 STL
│   └── urdf/hw.urdf         # 路径已修复、不含 mimic 的腕手 URDF
├── ur5_hw_description/
│   ├── config/action_space.json
│   ├── config/joint_coupling.json
│   └── urdf/ur5_hw.urdf     # UR5 + 腕手组合 URDF
└── tools/
    ├── build_assets.py      # 规范化路径、添加耦合、生成组合 URDF
    └── validate_assets.py   # 检查网格、关节、动作顺序和安装关节
```

## 数据来源

- UR5：WSL `/opt/ros/humble/share/ur_description`，来自 Universal Robots 官方 ROS 2 描述包。
  - 上游仓库：https://github.com/UniversalRobots/Universal_Robots_ROS2_Description
  - 本地版本：`ur_description 2.16.0`
- 腕手：`D:\000venner\ven的本科毕设\lab_hand\hand00\hw`
  - 本文只复制必要资产，原始目录未修改。

## 动作关节顺序

`ur5_hw_description/config/action_space.json` 固定以下顺序：

```text
0  shoulder_pan_joint
1  shoulder_lift_joint
2  elbow_joint
3  wrist_1_joint
4  wrist_2_joint
5  wrist_3_joint
6  joint17
7  joint18
8  joint19
9  joint4
10 joint3
11 joint14
12 joint13
```

每个动作是 `[-1, 1]` 的关节位置增量。目标位置会裁剪到 URDF 关节限位。`delta_q_max` 按 `0.3 * velocity_limit * control_dt` 计算，其中 `control_dt = 1/30 s`。

## 安装变换

组合 URDF 中新增固定关节：

```text
tool0_to_hw_base
parent: tool0
child: hw_base_link
xyz: 0 0 0.03
rpy: 0 0 1.5707963267948966
```

当前 `0.03 m` 只是连接件尚未设计时的占位值。连接件完成后需要修改 `action_space.json` 和组合 URDF。

## 欠驱动手指耦合

`joint_coupling.json` 记录以下 1:1 关系：

- joint1/joint5/joint9/joint2/joint6/joint10/joint7/joint11 跟随 joint3
- joint8/joint12 跟随 joint4
- joint15/joint16 跟随 joint14

腕手 URDF 和组合 URDF 已移除 `mimic` 标签。策略运行时唯一采用显式目标映射：根据 `joint_coupling.json` 将被动关节目标设为对应主动关节目标。

## 占位参数

腕手 URDF 中的速度和力矩值来自原 SolidWorks 导出，当前按占位值处理：

- 关节速度和力矩仅用于资产占位
- 不得作为真机安全限制
- 不得直接用于真机部署
- 进入训练前需要替换为实际驱动参数或经实验确认的保守值

## 重建与校验

```bash
python URDF/tools/build_assets.py
python URDF/tools/validate_assets.py
```

`build_assets.py` 会原地规范化本目录内的副本；不会修改原始 `hw` 目录或旧 `grasp_generation/mjcf` 文件。

## 路径规则

所有 URDF 网格路径已经改为相对路径，不依赖 ROS `package://` 解析。