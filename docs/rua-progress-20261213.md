# RUA 与场景工厂进展 · 2026-12-13

本轮目标是让未做任务训练的 RUA 更稳定地完成抓放，并减少每条合格轨迹需要的模型调用。控制器只能读取公开观测和本体反馈。MuJoCo 真值在回合结束后用于独立计分和筛选数据。

## 已落地

- 场景工厂支持模板或本地 Qwen 生成约束场景图，复用 LIBERO 和 Lightwheel 资产，通过布局、沉降、可见性与位置逆运动学检查。详见[场景工厂说明](scene-factory.md)。
- R0 汇总 73 条历史纯 RUA 记录。44 条通过末帧物理判分，52 条公开声明成功，41 条两者均通过。历史记录跨任务和代码版本，不能当作新版的统一成绩。
- R1 从公开 RGB-D 估计细长物体的抓取方向，依据可见高度调整接触位置和释放高度。
- R2 记录曾失败的接触点，复查释放后目标，增加薄壁物体持有证据和容器遮挡检查。
- R3 在场景工厂的单目标抓放任务中自动安排两次定位，满足条件后发起独立公开复验。抓取和放置仍由模型选择。默认配置保持原版。

## 固定 24 场回归

R3 使用提交 `f17fe17` 的控制逻辑。重放同一批场景和种子，与此前存档的原版结果配对。任务均为单目标桌面抓放，每轮最多 9 步。18 个场景属于训练划分，6 个属于原测试划分，整批已用于问题诊断。[逐场结果和场景哈希](rua-20261213/paired.csv)

| 指标 | 原版 | R3 |
| --- | ---: | ---: |
| 末帧物理成功 | 8/24（33.3%） | 13/24（54.2%） |
| 公开声明和物理判分均通过 | 7/24 | 10/24 |
| 误报 / 公开成功声明 | 3/10 | 1/11 |
| 首次抓取事务通过公开验证 | 13/24 | 13/24 |
| 相同候选编号与坐标的重复尝试 | 16 | 0 |
| 平均模型调用次数 | 7.46 | 5.00 |
| 平均执行决策步数（含自动步骤） | 7.46 | 7.50 |
| 平均 token 用量 | 46,820 | 34,876 |
| 平均耗时 | 269.04 秒 | 219.34 秒 |
| 耗时中位数 | 266.86 秒 | 244.64 秒 |
| 所有回合耗时之和 / 双验证成功数 | 922.42 秒 | 526.42 秒 |
| 因运行时繁忙被拒的请求次数 | 4 | 11 |

物理判分新增 5 次成功，未丢失旧成功。双验证新增 4 次，丢失 1 次。配对精确 McNemar 检验的双侧 p 值分别为 0.0625 与 0.375。样本量小，历史对照和本轮运行的负载可能不同。每个场景每个版本只跑了一次，不能把结果当作全任务成功率或稳定增益。

首次抓取通过数持平。R3 的 11 次物理失败中，10 次的首个报错发生在抓取阶段。首个报错仅用于定位排查点。3 个物理成功的场景未通过公开验证，另有白碗场景公开通过但最终物理失败。

### 可用数据

18 个训练场景中 9 个通过双验证，2 个因执行重试被排除。其余 7 条共 3,465 步，通过夹爪开闭、双相机、动作和相邻帧末端位移一致性检查。原版为 5 条、2,605 步。新增任务为番茄酱罐入篮和巧克力布丁盒入篮。留出场景不进训练集。本轮未训练学生策略。

## 补充测试

另有 6 个新布局已通过预检，原版与 R3 在相同新场景中对跑。分步对照、动作等待与释放后目标身份检查另行测试。上述 24 场统计不包含这些实验。Python 测试套件 547 项通过。

## 在 Thor 上复核

需要已安装 LIBERO、MuJoCo、Node 和本地模型、感知及规划服务的环境。以下命令在仓库根目录执行。使用新的输出路径以保护已有结果。原始图像、权重、第三方资产与轨迹留在运行主机。

```bash
export PATH="$HOME/.local/share/agentic-robotics/tools/node-v24.22.3-linux-arm64/bin:$PWD/.venv-libero/bin:$PATH"
export PYTHONPATH="$PWD/cap-runtime" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -m unittest discover -s cap-runtime/tests -p 'test_*.py'

# 用已有 24 场存档复测。新环境可先用 scene_factory.batch 重新生成场景和原版记录。
src=research/rua24_dec13/final
out=research/rua_replay
python scripts/linux/rua-paired.py r3 --source "$src" --out "$out"
python scripts/linux/rua-diagnostics.py "$out/report.json" --source "$src" --batch "$out/r3"
python -m agentic_cap.scene_factory.dataset "$src" --trial "$out/r3"

# 仅首次在空目录中执行 rua-holdout.py 生成新布局。已有冻结场景时直接复用。
hold=research/rua_r0_r3/holdout
python scripts/linux/rua-paired.py base r3 --source "$hold" --out "$out/test"
python scripts/linux/rua-diagnostics.py "$out/holdout.json" --source "$hold" --reference "$out/test/base" --batch "$out/test/r3"
```
