# RUA 与场景工厂进展 · 2026-12-13

本轮目标是让未做任务训练的 RUA 更稳定地完成抓放，并减少每条合格轨迹需要的模型调用。控制器只能读取公开观测和本体反馈。MuJoCo 真值在回合结束后用于独立计分和筛选数据。

## 已落地

- 场景工厂支持模板或本地 Qwen 生成约束场景图，复用 LIBERO 和 Lightwheel 资产，通过布局、沉降、可见性与位置逆运动学检查。详见[场景工厂说明](scene-factory.md)。
- R0 汇总 73 条历史纯 RUA 记录。44 条通过末帧物理判分，52 条公开声明成功，41 条两者均通过。历史记录跨任务和代码版本，不能当作新版的统一成绩。
- R1 从公开 RGB-D 估计细长物体的抓取方向，依据可见高度调整接触位置和释放高度。
- R2 记录曾失败的接触点，复查释放后目标，增加薄壁物体持有证据和容器遮挡检查。
- R3 在场景工厂的单目标抓放任务中自动安排两次定位，满足条件后发起独立公开复验。抓取和放置仍由模型选择。默认配置保持原版。

## 第一批配对回归

固定 24 个原场景，按场景编号和随机种子与历史原版对齐，每轮最多 9 步。本表仅含已完整配对的前 18 个场景，不能外推到整批。另有 6 个新布局通过预检，后续用新跑的原版和实验版独立对照。两组均保留失败样本。

| 指标 | 原版 | R3 |
| --- | ---: | ---: |
| 物理成功 | 7 | 11 |
| 双验证通过 | 6 | 9 |
| 误报次数 | 2 | 1 |
| 平均模型调用次数 | 7.39 | 4.56 |
| 平均耗时（秒） | 274.96 | 208.53 |
| 平均 token 用量 | 47758.06 | 31717.67 |

双验证指公开声明与末帧物理判分均通过。误报指公开声明成功但物理判分失败。录制数据还需通过训练划分、夹爪动作次数、无失败重试、相机和位移通道检查。平均耗时包含模型推理及动作执行，受并行负载影响。

已发现客户端有时会先于长动作超时，以及目标和支撑物被分到同一视觉区域时发生重复抓取。两项修复均单独验证，不混入冻结结果。当前 Python 测试 547 项通过。

## 在 Thor 上复核

使用已安装 LIBERO、MuJoCo、Node 和本地推理服务的环境。在仓库根目录设置 `PYTHONPATH=$PWD/cap-runtime` 和 `MUJOCO_GL=egl`。以下命令需要对应的冻结场景和历史记录。模型权重、第三方资产、原始图像和轨迹不随本次提交发布。

```bash
python -m unittest discover -s cap-runtime/tests -p 'test_*.py'
python scripts/linux/rua-diagnostics.py research/rua_r0_r3/baseline.json
python scripts/linux/rua-paired.py r3 --source research/rua24_dec13/final --out research/rua_replay
python scripts/linux/rua-diagnostics.py research/rua_replay/report.json --source research/rua24_dec13/final --batch research/rua_replay/r3
python -m agentic_cap.scene_factory.dataset research/rua24_dec13/final --trial research/rua_replay/r3
```
