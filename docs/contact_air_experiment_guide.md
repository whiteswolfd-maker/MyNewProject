# ContactNet + AirNet 受控对照实验运行说明

本文说明本轮新增的 `supervised / no_pde / full` 对照实验。它不是第二套物理
模型，也不是第二套 CLI：数据划分、固定标签池、实验身份、固定验证/测试评价
和批量编排都接入现有 `contact_air` 代码，训练仍由
`AlternatingTrainer` 的两个持久 Adam、阶段梯度隔离和现有检查点完成。

---

## 1. 任务定义（所有报告必须原样说明）

> **给定测得激波轨迹的同工况流场与接触面重建。**

- `R_s(t)` 与 `dR_s/dt` 是共同给定的外部输入，不是模型输出；
- 不得把结果表述为“自主激波预测能力”的证据；
- 即使轨迹来自完整参考场的压力梯度识别，结论也只能按“已知轨迹条件下”解释；
- 接触面标签是区间 `[R_c,low, R_c,up]`，不是单点真值；不构造、不缓存、不使用
  区间中点。

实验矩阵只改变**空气场训练标签预算**。接触面训练标签、共同给定的激波轨迹、
初始/边界条件、网络结构、坐标映射、输出变换、数值精度和参数规模在三个模式
与三个预算间保持一致。

---

## 2. 本轮实际数据状态

审计命令写入 `outputs/contact_air_experiments/audit/data_audit.json`，同时审计
R50/R100 的结果写入 `outputs/contact_air_experiments/audit/data_audit_r50_r100.json`。

| 项目 | R50 | R100 |
|---|---|---|
| 缓存 | `outputs/fullframes/cache/r50_full.npz` | `outputs/fullframes/cache/r100_full.npz` |
| 标准源 | `outputs/fullframes/standard/r50_full.npz` | `outputs/fullframes/standard/r100_full.npz` |
| 原始/导入/丢帧 | 1002 / 1002 / 0 | 1002 / 1002 / 0 |
| 缓存版本 | 7 | 7 |
| 标准摘要与缓存记录 | 一致 | 一致 |
| 单位/约定 | SI；`radial_r`；`radial_u`；绝对压力 | 同左 |
| 接触帧 valid / 有 `R_s` 斜率可用 | 1002 / 994 | 1002 / 994 |
| 激波有效帧/连续段 | 994 / 1 段 | 994 / 1 段 |
| 空气观测行/帧 | 2,504,713 / 994 | 2,504,713 / 994 |
| 逐字段有效 | rho/u/p 全部有效，缺失 0 | 同左 |

判断：现有 R50 全帧缓存可直接复用；缓存记录的 `standard_data_digest` 与当前
标准文件重新计算的摘要一致，`raw_frame_count == imported_frame_count`，
`dropped_frame_count = 0`，没有发现旧抽帧缓存混入。R100 同样审计通过，但本轮
**不进入 R50 主实验**；`configs/contact_air/experiments/r100_controlled.yaml`
只作为后续独立重新训练的入口。

说明：

- 用户提到的 `configs/contact_air/r50_real.yaml` 在当前工作副本中不存在；
  当前 R50 相关配置是 `split_train_r50_500_fullframes*.yaml`、`ideal_r50_no_r0.yaml`
  及本轮新增的 `experiments/r50_*.yaml`。
- 当前工作副本不是 git 仓库，无法核对审阅提交 `df5b78b...`。每个 manifest 和
  运行记录都会写入当前 `src/spherical_blast_pinn/**/*.py` 的内容哈希；在 git
  克隆中则记录 HEAD、分支、工作区修改和 diff 哈希。
- 旧的 `_tmp_single_r50_*` 配置是历史实验（其中部分是 joint 训练）。本轮对照
  实验显式要求 `training_mode: alternating`，不会加载旧的 joint 或全标签权重。

---

## 3. 固定划分与三档标签

划分算法：候选帧按时间排序，每 `block_frames: 10` 帧为一个连续块；块再按
块序号分成 3 个等量时间层（早/中/晚）。每个时间层内用 `split_seed` 的固定
随机置换分配块，目标比例 70%/15%/15%。第一个块强制进入训练，保证 `t0` 初始
条件帧不会成为未知测试标签。样本不足时明确报错，不做有利划分筛选。

R50 实际结果（`outputs/contact_air_experiments/split/split_manifest.json`）：

```text
候选帧            983
块数              99
训练/验证/测试块   69 / 15 / 15
训练/验证/测试帧   683 / 150 / 150   (69.70% / 15.15% / 15.15%)
每个时间层        23 / 5 / 5 块
物理求解区间       [1.8913854868e-05, 9.9992645811e-04] s
```

空气标签：

```text
候选训练观测记录        1,751,618
共同初始条件记录                72（t0 帧，独立于预算，从不作为验证/测试）
air_budget_fraction=0.01        17,522 条（逐字段有效各 17,522）
air_budget_fraction=0.10       175,194 条（逐字段有效各 175,194）
air_budget_fraction=1.00     1,751,618 条（完整候选训练池）
```

三档满足 `S_1% ⊆ S_10% ⊆ S_100%`。抽样是“每帧一条固定种子置换、按比例取
前缀”，因此每个训练帧在各预算下都有贡献；100% 严格等于完整候选训练池，不含
验证/测试标签。预算是**观测记录**的预算；逐字段有效标量数量单独记录。1% 只
表示空气场训练标签的 1%，不是全部信息的 1%。

固定验证/测试点：

```text
主实验验证池行数      385,046；固定验证评价点 8,192
主实验测试池行数      367,530；固定测试评价点 16,384
接触可用帧            994
接触训练/验证/测试     683 / 150 / 150
接触初始帧            1（t0，强制在训练块）
```

验证/测试点在 manifest 中预先固定，不随模型、模式或训练种子改变。数据量大时
按 `chunk_size: 8192` 分块评价。

**Gap 实验的验证排除**：缺口 manifest 不使用上述完整验证池。缺口时间区间
`tau ∈ [0.4,0.6]` 内的空气标签同时从训练和验证中移除；验证只能使用缺口外
空气标签。R50 gap manifest 实际计数：

```text
原始验证空气行        385,046
缺口内验证空气行       57,484   （排除，不参与选模）
缺口外验证空气行      327,562
固定验证评价点          8,192   （全部在缺口外）
```

接触标签、激波轨迹、初值/边界仍按既定条件保留，因此缺口实验仍可评价接触项；
但用于 `best.pt` 选择的空气场验证点绝不包含缺口内答案。如果某次划分使缺口
外验证点为空，manifest 生成直接报错，而不是退回使用缺口内标签。

`t_end`、给定 `R_s/D_s`、初始几何和 PDE 采样范围不因标签限制而改变。实现上
不使用 `subset_frames` 来构造训练池（它会重算 `t_end`）；只替换观测池和接触
标签表，保留完整 shock/几何/求解区间。

归一化使用前置固定物理尺度（`rho_a_sep`、`u_a_sep`、`p_a_sep`、`R_sep`），
不从验证/测试标签拟合。

---

## 4. 三种模式的损失参与表

模式由 `TermPlan` 控制。`not_computed` 表示该项根本不构建计算图；不是乘零。

### AirNet 阶段

| 项目 | supervised | no_pde | full |
|---|---|---|---|
| PDE 三条残差 | not_computed | not_computed | backward |
| 空气初值 `air_ic` | backward | backward | backward |
| 界面相容 `interface` | not_computed | backward | backward |
| 有限马赫 RH 右边界 | backward | backward | backward |
| 空气观测数据 | backward | backward | backward |

### ContactNet 阶段

| 项目 | supervised | no_pde | full |
|---|---|---|---|
| PDE 三条残差 | not_computed | not_computed | backward |
| 接触初值 `contact_ic` | backward | backward | backward |
| 界面相容 `interface` | not_computed | backward | backward |
| 接触区间数据 | backward | backward | backward |

共同项与调度：

- `lambda_data` 仍按现有余弦调度从 0.9 到 0.3；`lambda_pde = 1 - lambda_data`；
- 初值、界面、右边界权重为 1；
- 接触数据权重为 `lambda_data * training.contact_data_weight`（本轮 1.0）；
- 每个 loop 的 `train_log.jsonl` 写入 `term_plan`、`effective_weights`、
  `air_stage_update`、`contact_stage_update`。

`supervised` 是“相同架构、给定初边值的数据驱动对照”，仍保留几何参数化、
`zeta` 映射和输出变换等结构先验，不能称为完全没有物理信息的黑箱。

接触阶段初值/界面使用同一个 `t_pde` 采样集；关闭 PDE 时 `t_pde` 仍会被抽取，
但不会构建 PDE 导数图。因此关闭 PDE 不会顺带删除初值或 B 的界面约束。实验
训练器要求 `n_pde > 0`，否则拒绝启动。

零梯度：接触区间恰好满足时损失可合法为零梯度。实验模式下若目标网络所有梯度
张量存在但全为零，记录 `zero_gradient` 并跳过该阶段优化器 step；若梯度全为
`None`（图断开）、非有限、或泄漏到非目标网络，仍然硬失败。不会为了制造非零
梯度而虚构损失或扰动参数。

---

## 5. 目录与身份

新增输出根目录：

```text
outputs/contact_air_experiments/           # R50 主实验（新目录）
outputs/contact_air_experiments_gap/       # R50 连续缺失观测实验
outputs/contact_air_experiments_r100/      # R100 后续独立复现
outputs/contact_air_experiments_smoke/     # 小网络工程 smoke
outputs/contact_air_experiments_gap_smoke/ # gap 工程 smoke
outputs/contact_air_experiments_cellscale/evaluations/fixed_budget/
                                            # 固定预算独立评价目录
```

每个正式 run：

```text
runs/<experiment_id>/
  expanded_config.yaml        # 展开后的有效配置（含本 run 的 seed/loops/validation 覆盖）
  experiment_identity.json    # 实验身份与 core hash
  run_overrides.json          # 模式/预算/种子/输出目录
  run_metadata.json           # 代码、数据、manifest、初始化、权重、耗时、标签访问
  run_status.json             # running/completed/failed
  train_log.jsonl             # 每个 loop 的完整记录
  validation_history.jsonl    # 每次验证的门槛、覆盖率、分数
  validation_report.json      # 最终验证（best 选择依据）
  best.pt                     # 仅当验证完全覆盖、门槛通过并优于历史
  last.pt                     # 最后状态
  label_access.json           # 允许/实际访问的唯一标签、总抽样、逐字段有效数
  test_report.json            # 独立测试（evaluate-split --split test）
  test_report_per_row.npz     # 测试逐行归一化误差（补充共同子集用）
  gap_report.json             # gap 实验（evaluate-split --split gap）
```

身份包含：case/data/cache 指纹、manifest digest、代码指纹、配置指纹、模式、
预算、全部种子、网络描述、term plan、初始化参数 SHA-256、循环预算。已有目录
与身份不符时拒绝覆盖；`--resume` 只接受同一身份、同一数据/划分/预算/模式/网络/
权重策略/种子及匹配优化器状态的检查点。实验检查点没有身份块时拒绝续训，因此
不会误用旧的 joint 或全标签权重。

---

## 6. Windows PowerShell 逐步命令

以下命令在仓库根目录执行。解释器路径来自本仓库 README 的已验证环境；**不要
使用 PATH 中其他 Python**（当前机器 PATH 上的默认 `python` 是 Amesim 自带
解释器，没有 PyTorch）。

```powershell
Set-Location "F:\2-codex-coupled-handoff-pinn\2-codex-coupled-handoff-pinn\2-codex-coupled-handoff-pinn1"
$PY = "C:\Users\work\AppData\Local\Programs\Python\Python310\python.exe"
& $PY -c "import sys, torch, numpy, scipy, yaml; print(sys.executable); print('torch', torch.__version__)"
$env:PYTHONPATH = "src"
& $PY -c "import spherical_blast_pinn; print(spherical_blast_pinn.__file__)"
```

期望：解释器路径一致；`spherical_blast_pinn.__file__` 指向本工作副本的
`src\spherical_blast_pinn\__init__.py`；torch 可导入。

### 6.1 数据审计（只读）

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air audit-data `
  --config configs/contact_air/experiments/r50_controlled.yaml `
  --output outputs/contact_air_experiments/audit/data_audit.json
```

成功标志：退出码 0；JSON 顶层 `"ok": true`；`problems` 为空。
输出：`outputs/contact_air_experiments/audit/data_audit.json`。

同时审计 R100（只读；不会混入 R50）：

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air audit-data `
  --config configs/contact_air/split_train_r50_500_fullframes.yaml `
  --output outputs/contact_air_experiments/audit/data_audit_r50_r100.json
```

### 6.2 生成固定 split manifest 与三档标签池

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air build-split `
  --config configs/contact_air/experiments/r50_controlled.yaml
```

成功标志：退出码 0；生成
`outputs/contact_air_experiments/split/split_manifest.npz` 与 `.json`；
JSON 中 `frame_split.block_counts = {train:69, validation:15, test:15}`，
`air_budget.0.01.rows = 17522`，`0.10 = 175194`，`1.00 = 1751618`。

### 6.3 核对 manifest 与当前数据/配置/代码

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air check-split `
  --config configs/contact_air/experiments/r50_controlled.yaml `
  --manifest outputs/contact_air_experiments/split/split_manifest.npz
```

成功标志：退出码 0；JSON `"ok": true`；`problems` 为空。
输出：`outputs/contact_air_experiments/split/split_check.json`。
若修改过 `src/` 代码，代码指纹会变化，需要重新执行 `build-split`；这是有意
的，避免用旧划分跑新代码。

### 6.4 生成实验矩阵（先 dry-run）

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air plan-experiments `
  --config configs/contact_air/experiments/r50_controlled.yaml `
  --dry-run
```

成功标志：退出码 0；打印 JSON，`counts = {official:27, batch_1:18, batch_2:9, pilot:2}`，
`pilot` 为 supervised/full × 10% × seed 20261211。dry-run 不写文件。

写入矩阵：

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air plan-experiments `
  --config configs/contact_air/experiments/r50_controlled.yaml
```

输出：`outputs/contact_air_experiments/matrix_plan.json`。计划中每个 spec 都记录
`target_loops`（本配置 4000）；`run-matrix` 和 `summarize-experiments` 以此作为
正式轮数基准，不会接受同目录下 `--max-loops` 短试跑留下的 2/2 元数据。

### 6.5 执行 pilot（正式二组，4000 loops）

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air run-pilot `
  --plan outputs/contact_air_experiments/matrix_plan.json
```

（工程检查请改用 smoke 配置，见第 8 节；不要把 smoke 误差当论文结果。）

成功标志：两个 run 目录的 `run_status.json` 为 `"state": "completed"`；
若验证门槛通过，存在 `best.pt`。日志：`outputs/contact_air_experiments/matrix_driver.log`。

### 6.6 正式矩阵

第一批（A=supervised 与 C=full，18 次）：

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air run-matrix `
  --plan outputs/contact_air_experiments/matrix_plan.json --batch 1
```

第二批（B=no_pde，9 次）：

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air run-matrix `
  --plan outputs/contact_air_experiments/matrix_plan.json --batch 2
```

一次运行全部 27 次（按计划顺序）：

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air run-matrix `
  --plan outputs/contact_air_experiments/matrix_plan.json --batch all
```

成功标志：`run-matrix` 退出码 0；
`outputs/contact_air_experiments/matrix_status.json` 中 `failed`、`missing` 为空。
只有同时满足 `state=completed`、身份文件存在、`last.pt` 存在、按规则应有的
`best.pt` 存在且 `loops_completed == target_loop` 的 run 才会被跳过。只是一个
`state=completed` 的空目录/缺检查点目录会记为失败。失败或未完成但有
`last.pt` 的 run 会自动带 `--resume` 重入同一身份；子进程退出 0 后还会再次
执行完成检查。不会因为某次失败而静默汇总成功文件。

单次运行（调试/补跑）：

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air run-experiment `
  --config configs/contact_air/experiments/r50_controlled.yaml `
  --manifest outputs/contact_air_experiments/split/split_manifest.npz `
  --case r50_full --mode supervised --budget 0.10 --train-seed 20261211
```

### 6.7 续训同一实验

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air run-experiment `
  --config configs/contact_air/experiments/r50_controlled.yaml `
  --manifest outputs/contact_air_experiments/split/split_manifest.npz `
  --case r50_full --mode supervised --budget 0.10 --train-seed 20261211 `
  --output-dir outputs/contact_air_experiments/runs/r50_full__supervised__air010__seed20261211 `
  --resume
```

成功标志：打印 `resumed ... at loop N`；身份/数据/划分/预算/模式/种子/网络/
权重策略/优化器任一不匹配都会拒绝，不会静默换数据。

### 6.8 独立验证/测试评价

#### 6.8.1 两种评价协议（默认行为不变）

2026-12-02 用户明确授权新增固定训练预算评价协议；它不是旧规则的替代品，旧
协议继续保留。评价协议与训练身份分开记录，新增协议不修改、不重写任何历史
检查点或训练身份。

| 协议 | 检查点 | 是否按验证误差选最优 | 覆盖率处理 | 报告默认文件 |
|---|---|---|---|---|
| `validation_selected`（默认） | `best.pt` | 是；原完全覆盖门槛不变 | 不完全覆盖不生成 `best.pt`，旧主比较仍排除 | 训练期 `validation_report.json`；复查 `validation_reevaluation.json` |
| `fixed_budget`（新） | 指定训练预算的 `last.pt` | **否**；`selected_by_validation=false` | 不因空气覆盖率不足 100% 拒绝评价；部分覆盖与有效子集误差共同报告 | `validation_fixed_budget.json` / `test_fixed_budget.json` / `gap_fixed_budget.json` |

`fixed_budget` 的完整性要求：
`checkpoint.loop == metadata.loops_completed == target_loops`，并核对计划目标
轮数、运行身份目标、检查点内部 `loop`/`config.loops`、case/mode/budget/seed、
数据与划分身份、检查点实际内容 SHA-256。短试跑、未完成训练、损坏检查点、
身份不匹配都拒绝；空气覆盖率不足是预测/评价事实，不当作训练未完成。
`--allow-unselected` 是旧诊断逃生口，不能与 `--protocol fixed_budget` 组合。

报告新增字段包括：`evaluation_protocol`、`evaluation_rule_version`、
`checkpoint_role`、`checkpoint_sha256`、`checkpoint_loop`、`target_loops`、
`selected_by_validation`、`training_identity`、`split_identity`、
`config_lineage`、`evaluation_identity`。汇总会重新计算检查点内容 SHA-256；
同一路径检查点被替换后旧报告拒绝使用。

逐行文件 `*_per_row.npz` 现在有 schema（`fixed_split_per_row`）、所属
`experiment_id`、`split`、协议/规则版本、`evaluation_identity_sha256`、
`checkpoint_sha256`、固定评价行身份和行号哈希。JSON 报告在**NPZ 写完之后**才
写 `per_row_file.path / sha256 / size_bytes`，不会宣称绑定尚未写完的文件。
汇总在使用补充共同子集前会重算文件 SHA-256，并核对所属实验、split、协议、
检查点、评价身份、固定行号集合、行号唯一性、数组长度以及
`reference_valid/evaluable` 计数。逐行文件被替换、来自其他实验/其他 split、
行号重复/长度不符或字段计数不一致时，拒绝使用共同子集，写入
`per_row_integrity_failures` 和 `integrity_failures`，并返回非零；
`--allow-incomplete` 不能压制这类完整性错误。旧报告没有 `per_row_file` 绑定
时不会被自动信任，会进入 `per_row_missing` 并要求重新生成评价报告；只有主
指标可显示，正式完成状态为 false，退出码非零（探索性 `--allow-incomplete`
也不能把缺少补充文件伪装成正式完整）。

空气场分别报告 `reference_valid / evaluable / out_of_domain /
non_finite_prediction / evaluation_failure / other_failure / coverage`；没有
可评价点时 RMSE/MAE 为 `null`，不是 0。接触面报告参考帧、可评价帧、
`evaluable_coverage`、区间内比例、偏内/区间内/偏外数量，以及归一化和毫米
单位的 MAE/RMSE/P95/最大值；不构造区间中点。

**固定预算报告不是“最佳模型”或“验证最优”。** 其结论表述必须写成
“在 4000 轮固定训练预算检查点上的验证集评价”。

> fixed_budget 使用指定训练轮数的检查点；
> 未按验证误差选最优；
> 部分覆盖与有效区域误差共同报告；
> 共同可评价子集仅用于补充比较。

使用示例（本任务的候选配置；不读取测试集）：

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air evaluate-split `
  --config configs/contact_air/experiments/r50_contact_cellscale.yaml `
  --manifest outputs/contact_air_experiments/split/split_manifest.npz `
  --experiment-dir outputs/contact_air_experiments_cellscale/runs/<experiment_id> `
  --split validation --protocol fixed_budget `
  --output outputs/contact_air_experiments_cellscale/evaluations/fixed_budget/validation/<experiment_id>.json
```

汇总固定预算验证报告：

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air summarize-experiments `
  --plan outputs/contact_air_experiments_cellscale/evaluations/fixed_budget/evaluation_plan.json `
  --protocol fixed_budget --split validation `
  --evaluation-dir outputs/contact_air_experiments_cellscale/evaluations/fixed_budget
```

汇总固定预算测试报告（本任务不执行真实测试评价；示意命令）：

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air summarize-experiments `
  --plan <test_plan.json> --protocol fixed_budget --split test --require-test `
  --evaluation-dir <evaluation_root>
```

`--evaluation-dir` 是评价根目录；报告从 `<root>/<split>/<experiment_id>.json`
读取。如果传入的目录本身已命名为 `validation` 或 `test`，则直接使用该目录。
验证/测试报告、逐行文件和汇总文件名都包含 split；`--output` 也必须包含
`validation` 或 `test`，否则拒绝，避免互相覆盖。固定预算默认输出
`fixed_budget_validation_summary.json` / `fixed_budget_test_summary.json`。

`fixed_budget` 汇总保留所有预期运行和部分覆盖结果，不把“没有 `best.pt`”
算缺失；同时输出精度、覆盖率、域外/非有限/求值失败数量、训练耗时和逐种子
原始结果。空气条件误差的支持集随模型变化，只作描述性均值/标准差，不做跨
支持集排名。固定接触帧完全可评价时输出配对接触差值；缺失/不完整配对单列。
共同可评价子集只作补充，依赖当前参与模型，不替代完整固定集合。正式测试
汇总使用 `--split test --require-test`；缺少测试报告、逐行绑定或身份不一致
时退出非零。`--allow-incomplete` 只能产生明确标记为 `exploratory` 的不完整
汇总，不能压制完整性错误。

本任务的三组已有运行使用原 split manifest，训练配置是
`r50_contact_cellscale.yaml`；manifest 记录的是原 formal config 指纹。报告中的
`config_lineage` 明确保存两组指纹及差异，不重写 manifest 或训练身份。若要把
候选配置纳入可 `check-split` 的正式矩阵，必须另建独立候选 manifest（保留父
manifest 来源、复用原划分/标签池/评价点并记录当前配置/代码指纹），不能靠
关闭指纹检查通过。本任务未建立该正式 manifest，也未启动剩余训练矩阵。

本任务修改了 `src/` 中的评价/汇总逻辑，因此原 manifest 记录的代码指纹与当前
工作树不同；用原 manifest 做只读数据/划分核对时会出现明确的代码指纹警告。
这不改变任何历史检查点或划分数组，但**正式训练前必须用当前代码重建 manifest**，
不能把 `--allow-code-change` 当作正式训练许可。

#### 6.8.2 候选配置与正式计划复用审计

只读审计命令：

```powershell
& $PY scripts/audit_fixed_budget_reuse.py `
  --config configs/contact_air/experiments/r50_contact_cellscale.yaml `
  --formal-config configs/contact_air/experiments/r50_controlled.yaml `
  --manifest outputs/contact_air_experiments/split/split_manifest.npz `
  --runs-root outputs/contact_air_experiments_cellscale/runs `
  --plan <formal_plan.json> `
  --output <audit.json>
```

审计把 `internal_consistent`（运行身份、metadata、检查点、实际 cache/manifest
字节彼此一致）与 `candidate_consistent`（还符合候选有效训练设置和正式计划
spec）分开。候选设置用现有 `_training_section`、`_train_config`、
`training_signature`、`build_identity` 生成，不另写 YAML 解释器；核对网络/
输入变换、优化器学习率、采样数量、损失/归一化/权重、初始化与采样种子、目标
与完成轮数、数据/划分身份。`output_dir` 等非训练字段不同不判失败；缺计划、
缺展开配置、缺实际 cache/manifest 字节或优化器状态时明确标为
`cannot_verify`，不把“未发现不一致”当作“已证明一致”。状态非 `reusable` 时
审计退出非零。旧报告不会因审计而改写。

#### 6.8.3 旧协议：验证最优 `best.pt`

测试集（必须等训练与选模完成；默认只接受 `best.pt`）：

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air evaluate-split `
  --config configs/contact_air/experiments/r50_controlled.yaml `
  --manifest outputs/contact_air_experiments/split/split_manifest.npz `
  --experiment-dir outputs/contact_air_experiments/runs/r50_full__supervised__air010__seed20261211 `
  --split test --include-pde-diagnostic
```

输出：`test_report.json`、`test_report_per_row.npz`。成功标志：退出码 0；报告
包含 `air.fields.{rho,u,p}` 的 `reference_valid / evaluable / out_of_domain /
non_finite_prediction / coverage / rmse / mae`，`contact` 的违反量统计和覆盖率，
以及 `selection` 门槛结果。报告还会记录 `checkpoint_sha256`、
`checkpoint_internal_loop`、`checkpoint_target_loops` 和检查点内部身份；
如果同一路径的 `best.pt` 在评价后被替换，汇总会因 SHA-256 或内部 loop 不一致
拒绝旧报告并要求重新评价。PDE 诊断是补充项，可能因几何无效标为
`available: false`，不影响主指标。

若没有通过完全覆盖门槛的 `best.pt`，默认拒绝用 `last.pt` 代替。仅做诊断时：

```powershell
... --split test --checkpoint last.pt --allow-unselected
```

报告会明确 `selected_by_validation: false`。

验证集复查（不覆盖训练期 `validation_report.json`）：

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air evaluate-split `
  --config configs/contact_air/experiments/r50_controlled.yaml `
  --manifest outputs/contact_air_experiments/split/split_manifest.npz `
  --experiment-dir outputs/contact_air_experiments/runs/r50_full__supervised__air010__seed20261211 `
  --split validation
```

输出：`validation_reevaluation.json`。

### 6.9 汇总完成/失败/缺失

旧 `validation_selected` 协议汇总：

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air summarize-experiments `
  --plan outputs/contact_air_experiments/matrix_plan.json --require-test
```

固定训练预算评价的汇总使用
`--protocol fixed_budget --split validation|test --evaluation-dir ...`。验证汇总
不需要 `--require-test`；测试的正式完整性汇总使用 `--split test --require-test`，
缺少测试报告或逐行绑定时退出非零。输出
`fixed_budget_validation_summary.json` / `fixed_budget_test_summary.json`，包含
`missing_seeds`、`incomplete_pairs`、`per_row_missing`、
`per_row_integrity_failures`、`formal_complete`、`exploratory`、逐种子结果、
覆盖率/失败数与训练耗时。`--allow-incomplete` 不能压制完整性错误。

输出：`outputs/contact_air_experiments/experiment_summary.json`。
成功标志（全部完成后）：退出码 0；`failed`、`missing`、`integrity_failures`、
`completion_failures` 为空；每个 (mode,budget) 组有 `n`、`n_validation_complete`、
`n_test_complete`、逐种子结果与 mean/std。默认按预期清单核对 27 个身份，并核验
每份报告的 experiment_id、manifest、split、checkpoint、选模状态和固定评价点；
还会重新计算 `checkpoint_sha256` 并核对检查点内部 loop/身份/目标轮数，任一
不匹配都以非零退出。部分覆盖结果只出现在 `partial_coverage_runs`，不进入
主比较。测试报告缺失时 `--require-test` 退出非零；gap 计划缺 gap 报告默认失败。

---

## 7. 连续缺失观测实验（gap）

配置：`configs/contact_air/experiments/r50_gap.yaml`（继承 R50 主配置，开启
`tau ∈ [0.4, 0.6]` 的内部空气场观测移除）。该区间在运行前固定，不按结果调整。

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air build-split `
  --config configs/contact_air/experiments/r50_gap.yaml
& $PY -m spherical_blast_pinn.cli.contact_air check-split `
  --config configs/contact_air/experiments/r50_gap.yaml `
  --manifest outputs/contact_air_experiments_gap/split/split_manifest.npz
& $PY -m spherical_blast_pinn.cli.contact_air plan-experiments `
  --config configs/contact_air/experiments/r50_gap.yaml
& $PY -m spherical_blast_pinn.cli.contact_air run-matrix `
  --plan outputs/contact_air_experiments_gap/matrix_plan_gap.json --batch all
```

R50 gap manifest 实际结果：

```text
tau 区间             [0.4, 0.6]
模型时间              [4.1891240382e-04, 6.0690149128e-04] s
原始时间              [4.1899765585e-04, 6.0698674330e-04] s
移除空气标签          334,800 行 / 139 帧（rho/u/p 各 334,800）
缺口外训练标签        1,416,818 行
```

缺口内空气标签是专用 gap-test，不进入训练或选模；缺口内验证空气行（57,484）
也被排除，缺口外验证行（327,562）另设固定评价点。其他验证/测试标签保持互斥。
缺口内仍保留给定激波轨迹、训练侧接触标签、初值/边界、PDE/界面/右边界约束，因此
只能称为“连续缺失空气观测重建”，不是完全盲外推，也不是所有信息缺失。

评价：

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air evaluate-split `
  --config configs/contact_air/experiments/r50_gap.yaml `
  --manifest outputs/contact_air_experiments_gap/split/split_manifest.npz `
  --experiment-dir outputs/contact_air_experiments_gap/runs/<experiment_id> `
  --split gap
```

输出：`gap_report.json`；报告写明缺口边界、移除数量、模型时间和“非盲外推”说明。

---

## 8. 小网络 smoke（只证明工程链路）

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air build-split `
  --config configs/contact_air/experiments/r50_smoke.yaml
& $PY -m spherical_blast_pinn.cli.contact_air plan-experiments `
  --config configs/contact_air/experiments/r50_smoke.yaml
& $PY -m spherical_blast_pinn.cli.contact_air run-matrix `
  --plan outputs/contact_air_experiments_smoke/matrix_plan.json --batch all
```

smoke 使用 8×1 网络、2 loops，只验证 audit → split → check → plan → run →
validation → best.pt → test evaluation → summary 的工程流程。**smoke 的误差和
耗时不是论文结果。**

---

## 9. R100 后续独立复现（不在本轮主矩阵）

```powershell
& $PY -m spherical_blast_pinn.cli.contact_air build-split `
  --config configs/contact_air/experiments/r100_controlled.yaml
& $PY -m spherical_blast_pinn.cli.contact_air plan-experiments `
  --config configs/contact_air/experiments/r100_controlled.yaml
```

R100 使用独立输出根目录 `outputs/contact_air_experiments_r100`，不与 R50 共用
manifest 或计划。正式训练命令与 R50 相同，只是 `--config` 换成
`r100_controlled.yaml`；本轮未执行。

---

## 10. 解释与报告规则

1. 所有结果都在“给定 `R_s(t)`、`dR_s/dt`”条件下解释；`R_s/D_s` 共同给定。
2. 分别报告空气训练标签、接触训练标签和外部轨迹数量；1% 仅指空气标签。
3. 训练/验证/测试由 manifest 固定；测试不参与选模，训练循环不读取测试性能。
4. `validation_selected` 协议的验证覆盖门槛是 **完全覆盖**：三个空气场逐字段
   `evaluable == reference_valid`，接触可评价覆盖率也必须是 1.0。部分覆盖的
   结果不生成 `best.pt`，也不进入该协议主比较。没有合格模型时明确报告，不把
   `last.pt` 冒充验证最优。用户授权的 `fixed_budget` 协议不要求 `best.pt`，
   使用指定训练轮数的 `last.pt`，明确 `selected_by_validation=false`；两者不得
   混用报告或混称“最佳”。
5. 主指标为 rho/u/p 固定尺度归一化 RMSE、MAE；接触区间违反量 mean/RMSE/max；
   接触区间覆盖率；评价点覆盖率；训练和推理耗时（分别标注范围）。
6. 域外点计数后排除，不 clamp 成正常预测；非有限预测单独计数。
7. 旧 `validation_selected` 协议只有完全覆盖的验证/测试/gap 结果进入组均值、
   标准差和配对差值；部分覆盖结果在 `partial_coverage_runs` 中单独列出，禁止
   与完整覆盖结果直接排名。`fixed_budget` 协议保留所有预期运行和部分覆盖结果，
   空气条件误差标注支持集随模型变化，不做跨支持集排名；固定接触帧完全可
   评价时才做配对接触比较。共同可评价子集只在
   `supplementary_common_evaluable_subset` 中标注为补充，不替代固定集合。
8. PDE 残差只在独立固定配点上作为补充诊断，不替代真实留出误差。
9. 汇总会核对每份报告的 experiment_id、manifest digest、split、checkpoint
   （旧协议的测试/gap 必须是 `best.pt` 且 `selected_by_validation=true`；
   `fixed_budget` 必须是 `last.pt`、`checkpoint_role=last`、
   `selected_by_validation=false` 且 loop/target 与计划一致）、固定评价点
   数量和 gap 移除数量；还会重新计算 `checkpoint_sha256`，并核对文件内部
   loop 与报告 `checkpoint_loop`、内部身份与报告身份、内部目标轮数与计划，
   以及 `training_identity` 与当前检查点配置。任一不匹配（包括同一路径的
   `best.pt` 或 `last.pt` 被更新）即拒绝汇总并以非零退出。
10. `run-matrix` 不把只有 `state=completed` 的目录当作完成：要求计划的
   `target_loops`、身份文件、`last.pt`、按规则应有的 `best.pt`、metadata/
   identity/checkpoint 的目标轮数一致，`loops_completed == target_loop`，且
   `last.pt` 能正常加载、内部 loop 等于 metadata 完成轮数、内部身份匹配；
   1 字节或损坏的检查点不通过。检查失败则记录失败或以 `--resume` 续训，不会
   静默跳过。正式计划的 4000 轮不会被同目录下 `--max-loops 2` 的短试跑冒充。
11. 三个训练种子的波动称为“固定划分下的训练波动”，不是独立工况不确定性。
12. 本流程不预设 PINN 优势；结果可以是无优势、局部优势或训练失败。

---

## 11. 当前已运行与待运行

已实际运行（工程验证）：

- 真实 R50/R100 数据审计；
- R50、R50-gap、R100、R50-smoke split manifest 生成与 `check-split`；
- 真实数据上的 R50 smoke：9 个 `supervised/no_pde/full × 1%/10%/100%` 2-loop
  run、固定测试评价、汇总；
- 真实数据上的 gap smoke：2-loop supervised run 与 gap-test 评价；
- 全量测试套件（当前 332 passed）与新进程 CLI 链路；新增测试覆盖缺口验证排除、
  完全覆盖选模、报告身份/checkpoint/split/固定评价点核验、完成状态健康检查、
  计划 target_loops 与身份/metadata/检查点内部轮数核对、损坏检查点拒绝、
  检查点内容 SHA-256 变化后旧报告拒绝，以及 gap 报告缺失/错配拒绝。
- 2026-12-02 固定预算评价协议：`validation_selected` 默认行为保持；新增
  `fixed_budget`，要求检查点 loop == metadata 完成轮数 == 计划 target_loops，
  不要求 best.pt，保留部分覆盖并报告条件误差/覆盖率/失败数。三组已完成的
  cellscale 10% × seed 20261211 运行已重新通过只读候选配置审计（未读取测试集）；
  但旧 fixed_budget 报告生成于逐行绑定字段之前，正式汇总前必须用新代码重新
  评价以生成 `per_row_file` 绑定，不能把旧报告自动视为完整。
- 2026-12-02 三项完整性修复：复用审计改为候选有效设置/正式计划核对，并分开
  `internal_consistent` / `candidate_consistent` / `cannot_verify`；逐行 NPZ
  增加 schema/所属身份/检查点/固定行绑定，JSON 报告记录路径和实际 SHA-256；
  fixed_budget 汇总增加 `--split validation|test` 和正式测试完整性
  `--require-test`。仅使用合成 fixture 验证测试汇总，未读取或评价真实测试标签。

尚未运行（已配置、等待正式执行）：

- R50 正式 27 次（pilot 2 次 + batch1 18 次 + batch2 9 次）；
- R50 gap 正式 9 次；
- R100 独立正式实验；
- 正式验证/测试评价与最终汇总。

这些命令都在上面给出；正式训练前先确认 `check-split` 的 `"ok": true`。
