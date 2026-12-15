# R50 流场重构实验最终执行方案

本文是当前代码的唯一正式实验说明，适用于
`configs/contact_air/experiments/r50_controlled.yaml` 和
`configs/contact_air/experiments/r50_gap.yaml`。

## 1. 任务

所有结果都定义为：

> 给定测得激波轨迹 `R_s(t)` 与 `dR_s/dt`，重建同一工况下的空气流场和
> 接触面区间。

`R_s` 和 `D_s` 是共同外部输入，不是网络输出。接触面参考值是区间
`[R_c,low, R_c,up]`，不构造或使用区间中点。

## 2. 三种同架构模型

三种模型均继承主 PINN 工程配置：

- ContactNet：6 个隐藏层，每层 100 个神经元；
- AirNet：10 个隐藏层，每层 64 个神经元；
- 隐藏层采用 `tanh`，空间输入采用移动域坐标 `zeta`；
- ContactNet 固定采用 `R_c = R0 + (R_s(t) - R0) * sigmoid(raw)`，
  给定的外边界参与输出变换，接触速度包含外边界随时间变化的贡献；
- 时间与空气场采用训练集统计量做 Z-score 标准化；
- AirNet 密度和压力输出采用平移 Softplus，速度输出采用线性反标准化；
- 两个网络各自使用 Adam，学习率按同一余弦日程从 `1e-4` 衰减到 `1e-5`；
- 接触区间项采用 R0 归一化平方越界损失，系数固定为 1；
- 每网络梯度裁剪阈值 `10.0`；
- 6600 轮，损失权重调度 `n_schedule=3300`；损失权重与 Adam 学习率是两个独立调度；
- `n_pde=2048`、`n_ic=64`、`n_right=512`、`n_data=512`、
  `n_contact=983`。

三种模型均参考 [Xing 等论文](https://arxiv.org/abs/2508.07633) 第 3.3 节的区间约束。
按正文“仅惩罚越界预测”的定义，约定 `low <= up`，区间内及端点的损失为零。
式（3.10）印刷版的上下界顺序和外层平方与该定义有出入。本项目采用

```text
d = ReLU(low - Rc) + ReLU(Rc - up)
L_interval = mean((d / R0)^2)
```

`R0` 是本项目选定的长度尺度。两种 PINN 的接触初值偏差也按 `R0` 归一化。
联合训练中，接触区间项与启用的初值、边界和界面相容项的系数均为 1。
两种 PINN 的空气观测权重在前 3300 轮由 0.9 余弦衰减至 0.3，之后保持不变。
完整 PINN 的两个方程残差权重均为 1 减去空气观测权重。ANN 的两项数据权重均为 1。
单元宽度仅用于诊断。更换接触面映射后，不得把旧映射的检查点或结果混入同一组对照。

| 损失项 | ANN | PINN w/o PDE | Full PINN |
|---|---:|:---:|:---:|
| 空气场数据 MSE | 是 | 是 | 是 |
| 接触区间数据 | 是 | 是 | 是 |
| 初始条件 | 否 | 是 | 是 |
| 界面相容 | 否 | 是 | 是 |
| 有限马赫 RH 边界 | 否 | 是 | 是 |
| 空气/接触 PDE 残差 | 否 | 否 | 是 |

“否”表示该项不构建计算图，不是把权重设为零。

## 3. 数据划分

固定划分比例：

| 数据集 | 比例 | 用途 |
|---|---:|---|
| 训练 | 70% | 反向传播 |
| 验证 | 15% | 泛化监控和结果报告 |
| 测试 | 15% | 训练结束后的独立最终评价 |

划分按连续时间块完成，并在早、中、晚三个时间层内分配。训练、验证和测试
互斥，`t0` 初始条件帧固定进入训练。测试集不参与训练、损失权重调整、
检查点选择或缺失区间定义。

500 mm 算例继续作为独立盲测，不进入归一化、训练和验证。

## 4. 四种观测条件

| 编号 | 观测条件 |
|---|---|
| A | 每帧保留全部有效原始点 |
| B | 每帧保留约 50%，沿相对坐标分散选取 |
| C | 每帧保留约 10%，从 B 中分散选取 |
| D | 每帧从 A 中删除相对区间 `ζ ∈ [0.45, 0.55]` 内的流场观测（含端点） |

### 4.1 移动域与逐帧计数

按缓存构造有效空气域时的边界定义采样坐标。左端取接触区间上界
`L = contact.up`，右端取同一时刻给定的 `R = Rs(t)`。令 `ζ = (r - L)/(R - L)`。
该坐标只用于建立观测清单和评价分区，模型输入仍由原始物理半径和各自预测的接触位置映射。
三种模型共用预先划定的行号，模型预测不能改变缺口位置或测试集合。

先划分时间块。对每个非初始训练帧，令 N 为至少一个流场变量有效的原始观测行数。
每条记录的三个变量分开掩码，整行计一次。B、C 的目标数量均按 A 的 N 计算，
`max(1, floor(f × N + 0.5))`，例如 125 点对应 125、63、13 点。
对目标数量 k，在 [0,1] 上取 k 个等宽区间的中心，按 ζ 递增选择最近可用原始点，
冲突时保留足够的后续点，距离相同时取左侧。A → B → C 逐级选取，保证嵌套。
抽样清单不插值、不重复，训练批次从该清单抽取。训练帧数和实际比例由数据决定。
共同初始帧不计入空间预算，正式配置不额外抽取该帧的空气观测。

### 4.2 连续空间缺测

D 组删除每帧有效域中间 10% 宽度内的全部空气场标签，保留区间外全部点。
实际删除点数随网格而变。某帧若被全部删除，生成清单时会报错。
缺口内的流场数据不参与训练、统计量拟合或验证监控。接触标签和给定轨迹不随缺口移除。
物理损失按模型模式开关。先固定与 A/B/C 相同的完整测试行，再分缺口内和缺口外。
以缺口内为主，另列缺口外与完整测试结果。代码同时核对缓存、划分、训练候选行和测试行。

清单采用版本 3。每帧原始行的 ζ、各预算保留数、D 组移除数可在清单中复核。
汇总输出 `sampling_per_frame.csv`，包括帧号、时间、A/B/C/D 保留数和 D 移除数。
旧版清单和检查点不能用于本轮实验。新输出单独存放，不覆盖旧实验。

最终矩阵为：

| 条件 | Full PINN | PINN w/o PDE | ANN |
|---|---|---|---|
| A 100% | A1 | A2 | A3 |
| B 50% | B1 | B2 | B3 |
| C 10% | C1 | C2 | C3 |
| D 空间缺测 | D1 | D2 | D3 |

每个组合只训练一次，共 12 次正式训练，每次 6600 轮。随机数的内部起点只用于
可复现和断点续训，不作为实验变量，不比较不同起点，也不报告均值加减标准差。

## 5. 正式评价协议

正式评价采用 `final_epoch`。命令 `evaluate-split` 自动读取实验目录的 `last.pt`。
验证指标配置位于 `contact_air.experiments.evaluation`，报告用 `field_score` 记录三场综合分数。

训练入口每 100 轮把完整验证报告写入运行目录的
`validation_history.jsonl`，包括逐变量 RL2、RMSE、覆盖率和接触指标。
该文件只用于诊断训练过程，不用于选择检查点。

1. 每个组合完成声明的 6600 轮训练；
2. 评价该次训练结束时的最终模型；
3. 不在训练过程中挑选另一轮保存为正式模型；
4. 测试集只在训练完成后读取；
5. 不使用测试结果反向调整训练。

这与 Xu 等论文固定训练轮数后直接评价最终模型的做法一致。项目自身的扩展是
保留独立 15% 测试集和 15% 验证集，分别用于泛化检查和最终报告。

### 5.1 相对 L2 主指标

对每个评价时刻 `t_j`：

```text
RL2(t_j) = ||prediction(t_j) - reference(t_j)||_2
           / ||reference(t_j)||_2
```

再对所有可评价时刻取等权平均：

```text
mean RL2 = (1/N_t) * sum_j RL2(t_j)
```

密度、速度、压力分别报告。验证综合分数定义为：

```text
validation score = (RL2_rho + RL2_u + RL2_p) / 3
```

该分数只用于验证集综合汇总。接触误差、命中率、RMSE、MAE、评价覆盖率和
训练耗时全部独立报告，不进入流场主排名。

### 5.2 辅助指标

- 密度/速度/压力 RMSE 与 MAE；
- 接触区间命中率；
- 接触违反距离 MAE、RMSE、P95、最大值；
- 空气场逐变量评价覆盖率；
- 域外、非有限预测和求值失败计数；
- 训练耗时。

域外和非有限点不得 clamp、填零或静默删除；它们保留在固定参考分母和覆盖率
报告中。

除各模型自身可评价支持上的主 RL2 外，结果脚本还输出
`common_support_results.csv` 和 `paired_differences.csv`：三个模型都有效且
都位于预测域内的行取交集，在共同支持上计算标准化 RMSE。配对差值固定为
“左侧模型减右侧模型”，正值表示左侧误差更大。

### 5.3 D 组区域指标

D 组同时输出三套固定评价：

- `inside_gap`：缺口内主指标；
- `outside_gap`：缺口外对照；
- `full_test_evaluation_set`：完整固定测试集合。

三套集合使用相同测试行定义，不按模型重新采样。

## 6. 输出目录

```text
outputs/contact_air_zeta/
  split/split_manifest.npz
  runs/<experiment_id>/
  evaluations/final_epoch/
    validation/
    test/
    logs/
  final_results/
    sampling_per_frame.csv
    common_support_results.csv
    paired_differences.csv
    cross_condition_alignment.csv

outputs/contact_air_zeta_gap/
  split/split_manifest.npz
  runs/<experiment_id>/
  evaluations/final_epoch/
    validation/
    test/
    gap/
    logs/
```

每次 run 的正式结果唯一来自其 6600 轮结束时的最终训练状态。训练中间状态
只服务于断点续训；正式结果不包含第二个候选模型。

## 7. 执行命令

```powershell
$PY = 'C:\Users\work\AppData\Local\Programs\Python\Python310\python.exe'
$env:PYTHONPATH = 'src'

& $PY -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.ones(1, device='cuda'))"

$pipeline = 'scripts/run_contact_air_experiment_pipeline.py'
foreach ($name in @('r50_controlled', 'r50_gap')) {
    $config = "configs/contact_air/experiments/$name.yaml"
    & $PY $pipeline --config $config --stage all
    if ($LASTEXITCODE -ne 0) { throw "检查或计划失败 $name" }
    & $PY $pipeline --config $config --stage matrix
    if ($LASTEXITCODE -ne 0) { throw "训练失败 $name" }
}
```

`all` 只执行数据审计、生成与检查划分、生成计划。两个矩阵分别有 9 和 3 个组合。
同一批次续训时复用原清单和计划。

## 8. 汇总

```powershell
& $PY scripts/evaluate_experiment_matrix.py `
  --config configs/contact_air/experiments/r50_controlled.yaml `
  --manifest outputs/contact_air_zeta/split/split_manifest.npz `
  --plan outputs/contact_air_zeta/matrix_plan_final.json --workers 2

& $PY scripts/evaluate_experiment_matrix.py `
  --config configs/contact_air/experiments/r50_gap.yaml `
  --manifest outputs/contact_air_zeta_gap/split/split_manifest.npz `
  --plan outputs/contact_air_zeta_gap/matrix_plan_gap_final.json --workers 2

& $PY scripts/build_experiment_results.py `
  --main-plan outputs/contact_air_zeta/matrix_plan_final.json `
  --gap-plan outputs/contact_air_zeta_gap/matrix_plan_gap_final.json `
  --output-dir outputs/contact_air_zeta/final_results
```

汇总前保留同一批实验的计划、划分清单、运行记录、最终检查点和评价报告。
只使用可信的本地训练产物。汇总程序逐项核对实验身份、划分指纹、检查点内容和
实际完成轮数。遇到不匹配会停止写表。每个组合只记录一次，不计算跨种子均值或标准差。

覆盖不全的变量仍报告误差与覆盖率，只有两种模型对该变量的覆盖率均为 100%
时才计算配对差值。D 组验证使用缺口外观测，缺口内误差来自独立的缺测测试。

## 9. 解释边界

1. 所有结论都限定在已知 `R_s(t)`、`dR_s/dt` 的条件下。
2. 不预设完整 PINN 最优；结果可以显示无优势、局部优势或失败。
3. 不同模型的总损失定义不同，不能直接比较最终总损失大小。
4. PDE 残差只作为补充诊断，不替代留出场误差。
5. D 组被称为“连续缺失空气观测重建”，不是完全盲外推，也不是所有信息缺失。
