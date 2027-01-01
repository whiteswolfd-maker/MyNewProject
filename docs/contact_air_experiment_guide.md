# 固定物理测点与连续缺测受控实验方案

本文是唯一正式实验说明，当前仿真配置为
`configs/contact_air/experiments/controlled.yaml`，协议名
`controlled_fixed_physical_v4`。旧 ζ 选点、相对缺测区间、综合分数、RMSE
评价、覆盖率评分和自动排名均已删除。

## 1. 任务与不变量

结果限定为：给定测得激波轨迹 `R_s(t)`、`dR_s/dt`，在同工况下重构空气流场
和接触区间。`R_s/D_s` 是共同外部输入，不是网络输出。

实验层不改变模型结构、激活、联合/交替训练、跨网络梯度隔离、JAC/轨迹映射、
前置物理、初始条件、界面、RH 边界、PDE、数据转换、缓存生成以及原有数据
完整性和物理一致性检查。普通 `train` 不是 12 组正式矩阵入口。

## 2. 三种模型和统一权重

| 损失 | Full PINN | PINN w/o PDE | ANN |
|---|---:|---:|---:|
| 空气观测 | 是 | 是 | 是 |
| 接触区间观测 | 是 | 是 | 是 |
| 接触/空气初值及界面、RH | 是 | 是 | 否 |
| PDE 残差 | 是 | 否 | 否 |

“否”表示不构图。三种模式允许的损失类别保持上述定义，所有数据项统一使用
`schedule_weights(loop, 3300)`：

```text
lambda_data(0) = 0.9
lambda_data(t) = 0.3 + 0.3 * (1 + cos(pi*t/3300)), 0 <= t < 3300
lambda_data(t) = 0.3, t >= 3300
```

空气和接触数据项都乘实际 `lambda_data`；启用 PDE 时乘 `1-lambda_data`。
Adam 学习率余弦是独立调度。每轮 `term_contributions` 是组成反向目标的实际
数值贡献，`effective_weights` 中禁用项为数值 0。日志、实际损失和图用同一
掩码。ANN 不再把数据权重强制为 1。

## 3. 五类观测集合与稳定行号

必须区分：

1. 原始观测集：缓存全表，由 `(case_id, original_row_index)` 和 cache SHA-256
   标识。
2. 实验允许训练集：manifest 中某条件允许的原始行。
3. 当轮候选集：采样器按固定 RNG 流和预算抽出的原行号，可含重复抽样。
4. 模型实际有效集：原字段有效、位于该模型当轮预测 `R_c..R_s` 域内且预测
   有限的行。
5. 共同有效集：模型组在同一候选批次上实际有效集合的交集。

每轮 `observation_accounting` 记录候选行、各变量实际行号/数量/摘要、失效
原因和所用公共掩码。禁止 clamp、填零、参考标签替换预测或只比较数量。

缓存保留物理半径但无原始 `cell_id`。`station_id` 从训练部分允许的物理位置
派生，来源标为 `derived_from_training_physical_positions`，不冒充原始单元
ID。容差、出现帧数和清单指纹版本化保存；训练行不能唯一映射到固定物理位置
即硬失败。`station_frame_status` 分开记录未观测、原无效、有效和重复歧义。
个别时刻无效时保留测点编号，不以邻点替代。

## 4. A/B/C 固定测点稀疏实验

A 是训练时间块内注册的全部物理测点。B 为 A 的 50%，C 为 A 的 10%，数量
半入取整且至少一个；C 从 B 中确定，因此 `C ⊂ B ⊂ A`。清单版本 4 保存测点
索引、物理位置、行池和逐帧计数。逐帧有效数量可以不同，同一 `station_id`
在不同时刻必须对应同一物理位置。

测点清单只生成一次，三模型共用；不逐帧重选、不插值、不重复原始行、不邻近
替代、不利用测试误差。

## 5. D 固定物理区间连续缺测

D 使用与 A 相同的测点、时间划分和规范测试行。必须显式配置闭区间：

```yaml
gap:
  enabled: true
  physical_interval_m: [low_m, high_m]
```

正式 `controlled.yaml` 当前为 `physical_interval_m: null`。旧
`[0.45, 0.55]` 是随时间变化的 ζ，不能擅自换成米制数值；未提供正式区间时
12 组计划必须失败。工程测试使用通用合成夹具；R50 专用受控配置已删除。

给定正式区间后，所有训练帧删除区间内 A 有效训练行；验证保留区外行；区内
参考行保留做独立测试。`gap_removed_train_rows` 只含原有效而人为删除的行，
与原始无效状态分开。原行号、测点、物理位置、移除标记和原因均保存；区内目标
不进入训练统计量、训练验证和选模。

## 6. 数据划分和公平对照

连续帧块按 70%/15%/15% 划分，并在早/中/晚三层内固定种子分配；`t0` 块强制
训练。A/B/C/D 共享时间划分；同一观测条件下三模型共享标签、接触观测、
结构、初始化、训练统计量、优化器、学习率、数据权重、更新数、验证集和测试集。
接触标签不随测点比例变化。内部随机状态只保证复现和续训，不是实验变量。

## 7. 12 个正式身份

| 条件 | Full PINN | PINN w/o PDE | ANN |
|---|---:|---:|---:|
| A 100% | A1 | A2 | A3 |
| B 50% | B1 | B2 | B3 |
| C 10% | C1 | C2 | C3 |
| D 固定物理缺测 | D1 | D2 | D3 |

`plan-experiments` 验证数据、配置和代码指纹后生成恰好 12 个唯一身份，目录
为 `runs/A1` 等，计划为 `matrix_plan_v4.json`。正式预算 6600 轮；短试跑
只算测试，不能通过正式完成检查。

## 8. 严格训练配对的架构边界

正式矩阵每个身份是独立进程。该进程不知道另外两模型同轮预测接触面，因此无法
保证逐轮共同有效点。计划与身份明确写 `strict_common_training_mask: false`
及原因；逐轮仍审计动态差异，不把独立训练冒称强制共同训练。

`PairedExperimentTrainer` 是同进程锁步实现：同一候选批先预览三模型真实有效
掩码，按变量取交集，再把固定公共掩码用于三个更新。只有声明使用该协调器时才
能声称严格共同训练。独立正式运行不会引用这项声明。

## 9. 正式评价与保存

唯一协议 `final_epoch`：只评价声明预算结束时的最终 `last.pt`。验证只监控，
不选 checkpoint、不调权重。对每个变量 `rho/u/p` 和每个时刻：

```text
RL2(t) = 100 * sqrt(sum((prediction-reference)^2))
              / sqrt(sum(reference^2))
```

分子、分母使用同一组共同可评价原行。参考范数为零、共同集为空或数值非有限
时值为 `null` 并记录原因。不输出三场平均、时间平均、综合分、RMSE 分数、
覆盖率分数或自动排名；计数只用于工程审计。

每个实验保存逐帧 RL2 CSV、逐行 CSV/NPZ 和 JSON。逐行至少含原行号、帧、时间、
`station_id`、物理位置、三变量参考与预测、逐变量有效/可评价掩码、观测状态、
实验号和区域。D 保存区内、区外和完整测试三套结果。A1-D1、A2-D2、A3-D3
在相同变量、时刻和共同原行上分别算 RL2，差值固定为 `D-A` 百分点。

## 10. 执行与产物隔离

```powershell
$PY = 'C:\Users\work\AppData\Local\Programs\Python\Python310\python.exe'
$env:PYTHONPATH = 'src'
$config = 'configs/contact_air/experiments/controlled.yaml'

& $PY -m spherical_blast_pinn.cli.contact_air audit-data --config $config
& $PY -m spherical_blast_pinn.cli.contact_air build-split --config $config
& $PY -m spherical_blast_pinn.cli.contact_air check-split `
  --config $config --manifest outputs/controlled_radial_air_r50_v4/split/split_manifest.npz
& $PY -m spherical_blast_pinn.cli.contact_air plan-experiments --config $config
```

当前正式配置无物理缺测区间，因此计划命令按设计失败。补齐真实物理区间且数据
审计全通过后，才允许运行 `run-matrix` 和评价。输出根为
`outputs/controlled_radial_air_r50_v4/`。历史 `contact_air_zeta*` 不兼容，不会
被读取为新结果，也不会被自动覆盖或删除。

manifest 版本 4、identity schema 3、checkpoint 版本 7、矩阵 schema 3、
evaluation rule 5。旧产物硬拒绝。

## 11. 图表

结果脚本生成四类图：原始/映射/固定稀疏/连续缺测四分图；A/B/C 三行三列逐帧
RL2 图，三列为密度/速度/压力；D 区内三变量对比；A/D 同区域配对图。不使用
综合误差柱状图或排名。

D 是固定物理空间中的连续缺测重构，不是完全盲外推。给轨迹、接触训练标签、
初边值和启用物理项仍可用；不能仅凭区内、外误差大小判断缺测影响，必须读取
严格配对结果。
