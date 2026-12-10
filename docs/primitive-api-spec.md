# 统一机器人上半身系统原语 API 规范与能力清单（Capability-Gated Primitive API Spec）

> **设计定位**：面向机械臂与机器人上半身（单臂 / 双臂 + 末端执行器 + 可选腕部/头部相机）的**统一、任务无关、物理完备、可中断**系统原语规范。  
> **代码对应**：`cap-runtime/agentic_cap/robot_primitives.py`、`cap-runtime/agentic_cap/tabletop_scene.py`、`cap-runtime/agentic_cap/tabletop_domain.py`、`cap-runtime/agentic_cap/tabletop_actions.py`、`runtime/robot/tabletop-model.mjs`。  
> **启用方式**：实验能力默认关闭；显式设置 `TABLETOP_UNIVERSAL_PRIMITIVES=1` 启用，不改变旧冻结契约与默认行为。

---

## 一、核心原则：为什么不需要给每类真机都写一张专属 API 表？

答案是：**不需要为每种品牌或型号的机械臂重写一张新表**。系统采用 **「1 套统一原语契约 + 每台机器 1 份声明式硬件能力清单（`RobotProfile`）」** 的两层设计：

```text
[1 份统一系统原语 API 规范]  +  [每台真机的声明式能力清单 GET /system.capabilities]
                │
                ▼  Runtime 自动能力裁剪（Capability Gating）
    该机器实际可用原语子集 + 允许参数模式 + 安全限位边界
```

1. **同一套操作原语跨所有上半身机械臂复用**：Franka、UR5e、xArm、Piper、双臂人形上半身全部共享下面这 12+1 个标准原语名称、单位约定（米 `m`、弧度 `rad`、牛顿 `N`、四元数 `wxyz`）和三值返回契约（`verified / failed / unknown`）。
2. **硬件差异只写在 `RobotProfile`（能力清单）里，不写进新接口**：
   - 单臂机械臂（`arms: ["primary"]`）自动隐藏双臂原语（`move_sync`、`carry_bimanual`、`hold_stabilize`），误调用直接抛出 `UnsupportedCapabilityError`；
   - 无力矩传感器（`force_sensing: "none"`）自动禁用 `stop_on_force` / `stop_on_torque` 参数，**绝不伪造力控成功**；
   - 无腕部/云台主动视角相机自动隐藏 `look_at`；
   - 仅当扩展到**完全不同的物理形态**（如轮式/足式底盘移动 `base_locomotion` 或无人机飞行）时，才在正交命名空间下追加独立的能力扩展包，而不是为不同型号机械臂重复建表。
3. **四条原语边界红线**：
   - **任务无关**：原语名只描述物理交互（运动、接触、力、视角、协同），不出现 `open_drawer` / `pour_water` 等具体任务名；
   - **>10 Hz 闭环下沉**：避障规划（cuRobo）、柔顺阻抗控制、双臂内力同步、夹爪防滑全部在 S1/S0 底层闭环；
   - **数量克制**：核心同步原语控制在 12 个以内，避免本地 4B–27B 模型选择混乱；
   - **诚实终止与可中断**：所有原语必须支持 `hold_ack < hold_serial` 异步急停打断，且不读取仿真器私有真值。

---

## 二、统一系统原语 API 规范表（Upper-Body v1）

> **通用约定**：位置单位 `m`、角度单位 `rad`、力单位 `N`、力矩单位 `N·m`、姿态四元数 `[w, x, y, z]`（单位四元数）、坐标系 `world | robot_base | tool`。  
> **统一返回包络**：`{ status: "verified"|"failed"|"unknown", primitive, reason, evidence_ref, ...payload }`。

### 1. 开放感知原语（Perception）

| 原语名 | 所需硬件能力 | 输入参数（核心字段） | 返回载荷 | 安全与边界约束 |
|---|---|---|---|---|
| `localize_3d` | `sensors` 含标定 RGB-D | `query: string`（开放词汇或目录 ID）<br>可选 `camera: string`、`pixel_uv: [u, v]` | `position_xyz`, `bbox_min_xyz`, `bbox_max_xyz`, `surface_normal_xyz`, `extent_xyz`, `confidence`, `evidence_source` | 严禁读取仿真真值；遮挡或点云不足必须返回 `status="unknown"` |
| `propose_contact` | `sensors` 含标定 RGB-D；`grasp` 模式可选依赖 `grasp_planner` | `target: string`<br>`mode: "grasp" \| "push" \| "press"`<br>可选 `max_candidates: int (1..8)` | `candidates: [{ contact_xyz, approach_xyz, quat_wxyz, normal_xyz, score, provider }]` | 仅返回几何/模型候选，**不执行运动**；候选均不满足可达包络时返回 `unknown` |
| `look_at` | `active_camera: true`（腕部相机或云台头） | `target_xyz: [x, y, z]`<br>可选 `camera: string`、`distance_m: float (0.15..0.8)` | `camera`, `views_used`, `tcp_xyz`, `evidence_ref` | 须经碰撞规划且目标在工作空间包络内；持物移动视角须重新核验 `holding` |

### 2. 运动与接触原语（Motion & Contact）

| 原语名 | 所需硬件能力 | 输入参数（核心字段） | 返回载荷 | 安全与边界约束 |
|---|---|---|---|---|
| `move_free` | `arms >= 1` + `collision_planner: true` | `arm: string`<br>`target_xyz: [x, y, z]`<br>`target_wxyz: [w, x, y, z]`<br>可选 `exclude_object: string`、`held_bounds_xyz: [dx, dy, dz]`、`speed_scale: float (0.05..1.0)` | `tcp_xyz`, `tcp_wxyz`, `collision_aware`, `motion_steps` | 强制走避障规划器（cuRobo），禁止绕过碰撞检查；目标超出 `workspace_bounds_m` 立即拒收；逐步检查急停栅栏 |
| `move_compliant` | `arms >= 1`（启用 `stop_on_force` 须 `force_sensing != "none"`） | `arm: string`<br>`delta_xyz: [dx, dy, dz]`<br>`frame: "world" \| "tool" \| "robot_base"`<br>可选 `stiffness: "low" \| "medium" \| "high"`、`stop_on_force_n: float`、`speed_scale: float (0.05..0.5)` | `start_tcp_xyz`, `end_tcp_xyz`, `traveled_m`, `termination: "target_reached" \| "force_triggered" \| "halted"`, `peak_force_n` | 单次位移步幅受 `max_compliant_delta_m` 硬限位（默认 ≤ 0.25 m）；无力传感器时传入 `stop_on_force_n` 直接拒绝 |
| `rotate_tool` | `arms >= 1`（启用 `stop_on_torque_nm` 须 `force_sensing != "none"`） | `arm: string`<br>`axis: "x" \| "y" \| "z"`<br>`angle_rad: float`<br>可选 `frame: "tool" \| "world"`、`stop_on_torque_nm: float` | `end_tcp_wxyz`, `rotated_rad`, `termination` | 单次旋转角受 `max_rotate_rad` 硬限位（默认 ≤ $\pi/2$ rad） |
| `control_ee` | `end_effectors[arm]` 存在 | `arm: string`<br>`command: "open" \| "close" \| "width" \| "preset"`<br>可选 `width_m: float`、`max_force_n: float`、`preset: "pinch" \| "power" \| "hook"` | `command`, `measured_width_m`, `holding_evidence`, `force_n` | 灵巧手 `preset` 仅在 `ee.type == "dexterous_hand"` 时开放；`max_force_n` 不得超过硬件上限；释放前仍受 Runtime 证据守卫约束 |

### 3. 双臂 / 上半身协同原语（Bimanual Coordination，单臂自动隐藏）

| 原语名 | 所需硬件能力 | 输入参数（核心字段） | 返回载荷 | 安全与边界约束 |
|---|---|---|---|---|
| `move_sync` | `len(arms) >= 2` + `bimanual_sync: true` | `targets: { [arm]: { target_xyz, target_wxyz } }` | `arms_tcp`, `collision_aware`, `motion_steps` | 联合双臂避障规划（含自碰撞检测），任一臂失败则原子拒绝 |
| `carry_bimanual` | `len(arms) >= 2` + `bimanual_closed_chain: true` | `arms: [arm_a, arm_b]`<br>`delta_xyz: [dx, dy, dz]`<br>可选 `delta_rpy: [r, p, y]`、`internal_force_n: float` | `end_arms_tcp`, `relative_drift_m`, `termination` | 底层维持闭链相对位姿恒定与柔顺内力；双臂均须先通过 `holding` 核验 |
| `hold_stabilize` | `len(arms) >= 2` + `force_sensing != "none"` | `arm: string`<br>`axis_xyz: [nx, ny, nz]`<br>`target_force_n: float`<br>`duration_s: float` | `applied_force_n`, `stable` | 一臂维持按压/扶稳力，同时释放执行权限给另一臂操作 |

### 4. 安全、验证与可扩展策略原语（Safety, Verification & Escape Hatch）

| 原语名 | 所需硬件能力 | 输入参数（核心字段） | 返回载荷 | 安全与边界约束 |
|---|---|---|---|---|
| `hold_stop` *(带外异步通道)* | **所有机器人强制支持**（`POST /episodes/{id}/cancel`） | `reason: string` | `stopped: true`, `hold_serial`, `hold_ack`, `confirm_ms` | 最高优先级异步控制信号；锁死所有新动作派发直到 `hold_ack >= hold_serial` 物理确认 |
| `retract_safe` | `arms >= 1` | `arm: string`<br>可选 `distance_m: float (0.02..0.20)`、`mode: "recorded_path" \| "vertical_clearance"` | `end_tcp_xyz`, `preserved_gripper: true`, `holding_status` | 严格保持当前夹爪状态不张开；支持反向回放或安全竖直撤离 |
| `verify_state` | **所有机器人强制支持** | `predicates: [{ predicate, ... }]` 或 `expectation: string` | `status: "verified" \| "failed" \| "unknown"`, `checks`, `evidence_ref` | 仅消费公开观测与本体反馈，绝不把模型自述当作验证结果 |
| `run_policy_skill` *(局部策略扩展口)* | `policy_skills` 非空 | `policy_id: string`<br>`arm: string`<br>可选 `target: string`、`timeout_s: float` | `status`, `policy_id`, `elapsed_s`, `evidence_ref` | 仅允许调用已注册、通过安全边界验收的局部 VLA/RL 策略（如柔性/亚毫米插拔），受同一急停与超时栅栏管控 |

---

## 三、同一张规范表如何适配不同真机（`RobotProfile` 示例）

部署新真机时，只需实现对应的 `EnvironmentAdapter` 并声明一份能力清单 JSON，**S2 与 Harness 代码零修改**：

| 机器类型 | `capabilities` 关键声明 | Runtime 自动裁剪后的可用原语 |
|---|---|---|
| **当前 MuJoCo Panda（单臂仿真）** | `arms: ["primary"]`, `ee: parallel_jaw`, `active_camera: true`, `collision_planner: true`, `force_sensing: "none"`, `policy_skills: []` | 启用：`localize_3d`, `propose_contact`, `look_at`, `move_free`, `move_compliant`(仅位移模式), `rotate_tool`(仅角度模式), `control_ee`, `retract_safe`, `verify_state`<br>自动禁用：双臂原语、`stop_on_force/torque`、`run_policy_skill` |
| **真机 UR5e / Franka + 腕部 F/T + D405** | `arms: ["primary"]`, `ee: parallel_jaw(width+current)`, `active_camera: true`, `collision_planner: true`, `force_sensing: "wrist_ft"`, `max_force_n: 30` | 自动解锁 `move_compliant(stop_on_force_n)` 与 `rotate_tool(stop_on_torque_nm)`，夹爪宽度/电流接入 `verify_state` |
| **双臂人形上半身 + 灵巧手 + 局部 VLA** | `arms: ["left","right"]`, `ee: dexterous_hand`, `bimanual_sync: true`, `bimanual_closed_chain: true`, `force_sensing: "wrist_ft"`, `policy_skills: ["insert_usb"]` | 自动解锁全部 12 个同步原语（含双臂协同、灵巧手抓握预设与 `run_policy_skill`） |

---

## 四、当前项目中的落地状态与边界

- **已实现**：
  - 统一原语注册表、硬件能力清单（`RobotProfile`）、自动能力裁剪与安全参数校验器（`cap-runtime/agentic_cap/robot_primitives.py`）；
  - `GET /system` 能力清单发布与 `TABLETOP_UNIVERSAL_PRIMITIVES=1` 准入开关；
  - `tabletop_domain.py` / `tabletop_actions.py` / `tabletop_fixture.py` 对当前单臂 Panda 可用原语的绑定与执行；
  - S2 提示词（`runtime/robot/tabletop-model.mjs`）根据 `system_description.primitives` 动态宣告可用原语与硬件边界。
- **尚未完成的真机项**：
  - 真实硬件 `RealRobotAdapter`（ROS 2 Jazzy / `ros2_control`）驱动桥接；
  - 被持物体的动态碰撞几何挂载到 cuRobo 场景；
  - 真实腕部力传感器（`wrist_ft`）与双臂硬件物理实测。
