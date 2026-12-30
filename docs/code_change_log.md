# 代码修改与删除日志

本文件供后续维护者和 AI 阅读。每次修改代码或配置后，必须追加一条记录，至少包含：

1. 修改日期与任务原因；
2. 修改、删除或移动的确切文件；
3. 保留的设计依据与行为变化；
4. 测试或训练验证结果。

> 早期条目保留当时的本地操作记录。当前输出映射与验证状态以文末的合并修复记录为准。

## 2026-12-30：固定物理测点与连续缺测受控协议 v4

依据用户提供的严格受控重构说明，旧逐帧 ζ 预算、相对 D 区间和综合评分协议
整体退出；没有修改原始仿真、缓存、模型、映射、物理损失或梯度传播语义。

### 修改

- `experiment_protocol.py`：固定物理测点注册、A/B/C 嵌套、D 物理区间、
  manifest v4、原始行集合审计、12 身份、绑定新版本指纹。
- `experiment_eval.py`：逐变量逐帧 RL2、共同原行评价、完整逐行实测/预测/
  掩码证据；删除综合分、时间平均、RMSE 分数和覆盖率评分。
- `experiment_pairing.py`：显式同进程三模型共同有效掩码协调器。
- `trainer.py`、`experiment_trainer.py`：三模式统一 0.9→0.3/3300 步数据
  权重，实际逐项贡献与数值权重日志，训练有效点行号审计，checkpoint v7，
  验证只监控；保留联合/交替训练和梯度隔离。
- `experiment_cli.py`、`cli.py`：唯一新协议命令、最终模型评价、逐行/逐帧
  文件、旧协议和旧检查点拒绝；普通 `train` 不再伪装成受控矩阵入口。
- 配置：新增通用 `experiments/controlled.yaml`，继承当前 `air2d_r5_joint.yaml`
  并绑定 `yue_tnt_r5`；删除 `r50_controlled.yaml`、`r50_smoke.yaml`、
  `r50_gap.yaml`，`r50_joint.yaml` 仅保留为历史模型回归夹具。正式物理缺测
  区间保持未填写。
- 汇总：重写 `build_experiment_results.py`，更新流水线、基线记录和 PDE
  诊断导入；删除只服务旧协议的 `analyze_experiment_errors.py`。
- 测试：删除旧协议测试，新增 `test_controlled_protocol_v4.py` 和
  `test_controlled_cli_v4.py`，更新训练与联合物理契约。
- 文档：同步 `AGENTS.md`、`README.md`、`contact_air_experiment_guide.md`；
  删除 `experiments.py` 旧 2444 行实现和兼容空壳。

### 保留与验证

`models.py`、`mapping.py`、`losses.py`、`one_d.py`、`geometry.py`、
`precursor.py`、`sampling.py` 与快照基线字节一致。合成工程测试覆盖 6600 步
权重、实际损失/日志、固定测点、嵌套、D 隔离、
统计量、原行批次、动态有效点、共同评价点、RL2 复算、A/D 配对、12 身份、
续训、旧产物拒绝和 12 组短训练。该次提交未启动正式训练。

## 2026-12-30：同步新模型事件前置，删除严格首次转换规则

对照 `ANN-PINN/ANN-PINN-yue-migration/ann_pinn/yue_ray.py` 后确认，两边
`precursor.py` 的核心状态方程、`Rc0/Rs0` 公式和时间原点一致；F 盘旧项目仍保留
了旧的“首次无空气层→有空气层”事件函数，导致错误选择第 4 帧并拒绝 R5 数据。

### 删除与替换

- `prelude.py`：删除 `align_event`；新增新模型同规则的
  `select_outflow_position_event`，选择首个同时满足
  `contact_low <= Rc0 <= contact_up`、`Rs_data >= Rs0` 且 `Rs_data > contact_up`
  的帧。
- `data.py`：删除旧事件调用与首帧特例，改用出流位置匹配；合成工程夹具在首帧
  为拟合激波保留离散余量，使其满足新事件契约。
- `scripts/diagnose_air2d_prelude.py`：删除硬编码旧参数，直接读取当前
  `air2d_r5_joint.yaml`、当前前置和标准源，并调用真实 `build_case` 前置。
- `tests/test_contact_air_prelude.py`：删除旧转换规则测试，改为出流位置匹配及
  无匹配帧失败测试。
- `README.md`、`AGENTS.md`、R5 配置注释和本日志：删除第 4 帧/严格转换的旧
  声明，记录第 9 帧匹配规则。

### 当前验证

真实 R5 标准源前置得到第 9 帧：接触区间 `9–10 mm` 包含理论
`Rc0=9.903819 mm`，拟合激波 `11.017538 mm` 包含理论
`Rs0=9.952131 mm`，`training_ready=true`。随后生成
`outputs/yue_tnt_r5/cache/yue_tnt_r5.npz`，`audit-data` 通过；受控清单生成
111 个训练测点（A/B/C 为 111/56/11），`check-split` 通过。正式计划仍因用户
尚未提供 D 固定物理区间而停止；未启动训练。

## 2026-12-30：R5 基础模型初值权重调低并完成 CUDA 6600 轮运行

用户要求当前 R5 基础模型在两个网络上降低初始条件影响，并在 CUDA 上运行。

- `TrainConfig` 新增独立 `air_ic_weight`、`contact_ic_weight`，要求有限且非负；
  alternating、joint、TermPlan 与贡献日志使用同一实际系数。默认仍为 1.0，
  不改变其他实验配置；checkpoint 恢复会核对这两个值。
- 新增 `configs/contact_air/air2d_r5_joint_ic010.yaml`：继承
  `air2d_r5_joint.yaml`，显式 `networks.device: cuda`，两个初值权重均为 0.1。
- `cli.py` 解析并记录最终初值权重；`losses.py` 的组合函数接收 IC 乘数，
  不改初值损失本体、PDE、数据、界面或 RH 公式。
- 联合测试验证原始 IC 损失乘 0.1/0.2 后进入实际目标与日志，并拒绝负数、
  NaN、Inf。

验证：原权重基线的 5 轮 GPU 检查成功；调权 20 轮探针显示 AirNet IC 从
`2.41540654` 计为 `0.24154065`、ContactNet IC 从 `0.10591836` 计为
`0.01059184`。完整 joint 运行在 RTX 5060 Ti CUDA 0 上完成 6600 loops，
两优化器各更新 6600 次，最终学习率均为 `1e-5`，最终 checkpoint
`outputs/yue_tnt_r5/joint_ic010/last.pt` 可由 predict/evaluate 正常加载。

## 2026-12-30：建立 CJ 后局部 JWL—空气出流初值并对比第 4 帧

用户明确限定前置从 CJ 爆轰后开始，不求解此前的点火和反应过程，也不再把
整个产物球压成一个均匀膨胀比容。此前按显式 Mach 输入并需要“独立
Mach 来源”的试验方向已经删除。

- `air_shock_emergence.py` 现在从 CJ 状态沿 JWL 等熵线计算局部稀疏波速度
  `u_c(V)`，与常比热完全空气的精确 Rankine–Hugoniot 关系
  `u_a[p(V)]` 联立，解出药球表面的共同压力、速度、密度和冲击 Mach 数。
  `V*` 只表示药球最外层产物微元的局部相对比容，不用于计算全局
  `R_sep`。
- 小时间步只推进初始位置：
  `t0=R0/D_CJ+epsilon`、`Rc0=R0+u* epsilon`、
  `Rs0=R0+D* epsilon`。热力学出流状态不依赖 `epsilon`；恒定 `D_CJ`
  明确定位为常速程序燃烧时钟近似。
- `air2d_r5_emergence.yaml` 删除显式/诊断 Mach 输入。R5 取
  `epsilon=2.650002917735e-8 s`，使 `t0` 与第 4 帧原始时刻
  `7.480007506780715e-7 s` 对齐。
- `audit_air_shock_emergence.py` 读取第 4 帧，保存理论点态出流状态和包含
  理论接触面、冲击波的实际 ALE 单元原始值，不再从第 4–9 帧拟合 Mach 数。
  `alpha_air≈1` 只表示该单元被标为空气，不表示接触面和冲击波已经分开。

R5 结果为 `p*=56.7875 MPa`、`u*=6531.47 m/s`、`rho_a*=6.56185 kg/m3`、
`M*=21.9215`、`D*=7854.10 m/s`、`Rc0=5.17308 mm`、`Rs0=5.20813 mm`。
第 4 帧的理论接触面和冲击波都落在同一个 `5–6 mm` ALE 单元内；该单元
原始值为 `p=16.4358 MPa`、`u=168.825 m/s`、`rho=4.33048 kg/m3`，并含
约 0.41% 产物体积分数。它是网格平均，不是冲击波后点态样本。第 4 帧只
提供时间和几何区间检查，点态压力、密度、速度与理论值不可做数值误差比较，
也不用于反求或校正前置参数。

新模块目前是独立前置与只读诊断，不替换现有训练入口；现有双网络和联合
训练代码未改。

## 2026-12-14：删除论文方案之外的设计与试验产物（历史记录）

### 判定依据

依据用户提供的以下两份文档，而不是仓库后来形成的实现说明：

- `C:/Users/work/Desktop/参考论文/论文架构.docx`
- `C:/Users/work/Downloads/流场重构实验计划与文献对照.docx`

两份文档定义的是双网络 `ContactNet/AirNet`、相同结构与输出变换、接触区间外
平方惩罚、三模型约束消融、70/15/15 划分和四种观测条件。文档没有定义
`bounded_rs` 或其他接触输出映射。`bounded_rs` 是仓库中的既有实现，不能归因于
用户的论文设计。

### 删除的设计选项

以下内容不属于用户的论文设计，已从源码和配置中删除，而不是仅关闭：

- ContactNet 的 `bounded_rs`、`sigmoid_rs` 输出分支和可配置 `contact_output`；
- ContactNet 的 `log1p`、`sqrt`、`chebyshev` 时间特征及 `chebyshev_degree`；
- 接触区间损失的 `interval_width`、`smooth_l1`、beta、delta 选项；
- `contact_data_weight`、`contact_ic_weight`、`contact_pde_weight` 独立调权；
- 实测首帧区间替代理论初值的 `contact_ic_target`；
- ContactNet 独立学习率窗口、底线覆盖、周期重启配置；
- 可选点值接触 RMSE（`contact_point_rmse`）及其测试。

删除后固定行为：

- 两网络各用一个 Adam，学习率共同按余弦从 `1e-4` 降到 `1e-5`，窗口 6600；
- ContactNet 仅保留参考论文明确给出的 shifted-positive softplus：
  `R_c(t) = R0 * (1 + softplus(raw(t)))`，速度由自动微分得到；
- 区间损失只惩罚区间外距离，按 `R0` 归一化后平方；区间内为零，权重固定 1；
- 接触初值约束仍以理论 `Rc0` 为目标，按 `R0` 归一化，权重固定 1；
- PDE、界面、初边界和其他物理项保持原定义。

### 删除的临时配置

从 `configs/contact_air/experiments/` 删除了 14 个本轮优化配置：

- `r50_full_diag_contact_only.yaml`
- `r50_full_opt_icw01.yaml`
- `r50_full_opt_measured_ic.yaml`
- `r50_full_opt_orig_w4_lr5e4_icw05.yaml`
- `r50_full_opt_w128_cell_huber.yaml`
- `r50_full_opt_w128_cheb24.yaml`
- `r50_full_opt_w128_min1e4.yaml`
- `r50_full_opt_w128_restart1000.yaml`
- `r50_full_opt_w128_w3_lr5e4.yaml`
- `r50_full_opt_w128_w4_lr5e4.yaml`
- `r50_full_opt_w128_w4_lr5e4_icw05.yaml`
- `r50_full_opt_width128.yaml`
- `r50_contact_pilot_w2.yaml` / `r50_contact_pilot_w3.yaml`（此前已删除）

当前只保留正式工程配置：

- `configs/contact_air/base.yaml`
- `configs/contact_air/r50_joint.yaml`
- `configs/contact_air/smoke.yaml`
- `configs/contact_air/smoke_cached.yaml`
- `configs/contact_air/experiments/r50_controlled.yaml`
- `configs/contact_air/experiments/r50_gap.yaml`
- `configs/contact_air/experiments/r50_smoke.yaml`

### 删除的文档

- 删除 `docs/single_radius_r50_design.md`：该文档把仓库既有映射写成正式模型设计，
  不是用户提供的论文设计文档；
- 删除 `docs/contact_interface_resolution_log.md`：其中包含本轮已否决方案的说明，
  不属于正式方法；
- 更新 `AGENTS.md`、`README.md`、`docs/contact_air_experiment_guide.md`，删除对
  已删除设计和文档的引用。

### 移出工作区的试验结果

为避免旧设计结果污染新实验，本轮生成的 `outputs/contact_air_*`、`outputs/archive`
和 `outputs/pde_gradient_diagnostics` 共 25 个目录已移出工作区，保存在可恢复位置：

`C:\Users\work\.codex\trash\mynewproject-nondesign-20261214`

`outputs/fullframes`（用户数据缓存）保留。当前工作区没有可继续引用的旧结果，
后续必须在最终论文设计上重新训练和评价。

### 修改的源码

- `contact_air/models.py`：删除多输出映射和多时间特征，固定为论文的
  shifted-positive softplus；
- `contact_air/losses.py`：固定论文区间平方损失和理论初值，删除扩展损失形态；
- `contact_air/trainer.py`：删除本轮新增的私有调权、目标、学习率窗口和周期开关，
  恢复两网络共用余弦日程；
- `contact_air/cli.py`、`experiment_cli.py`、`experiments.py`：删除对应配置解析、
  元数据和校验；
- 相关测试删除了已移除接口的测试，并改为验证固定的论文规则。

### 验证

- 全量测试：`248 passed`；
- 合成数据 `.npz → build-cache → train → resume → predict → evaluate` 通过；
- 合成验证产生的临时目录已移出工作区：
  `C:\Users\work\.codex\trash\mynewproject-cleanup-smoke-20261214`。

### 当前尚未决定的事项

用户尚未给出自己的 ContactNet 输出公式。当前可执行实现仅使用参考论文明确给出的
shifted-positive softplus，不将其称为用户独创设计。后续不得在未记录的情况下恢复
其他映射或额外结构。

## 2026-12-14 合并修复与论文模型核对

`audit/time-input-similarity` 的 `73dfe92` 留下 7 处冲突，主配置及其三份派生配置加载失败。
合并前 `1a21ffd` 仍有一个测试文件导入已删除的点值损失，继续收集后得到 248 通过、1 个收集错误。
上条记录中的本地验证结果不能代表这两个提交。

### 本次变更

- `src/spherical_blast_pinn/contact_air/models.py` 恢复论文初稿式（10）和图 3 的有界 Sigmoid，
  同步更新速度与模型描述。仅保留这一种接触面输出，AirNet 保持原输出变换。
  旧平移 Softplus 接触面检查点不适用于此模型。
- `configs/contact_air/r50_joint.yaml` 清除冲突和已移除的配置项，
  同步 `configs/contact_air/experiments/r50_controlled.yaml` 的说明。
  逐帧嵌套抽样、中部 10% 缺口、三种模式、损失、权重和训练日程保持不变。
- `AGENTS.md`、`README.md`、`docs/contact_air_experiment_guide.md` 和本日志
  `docs/code_change_log.md` 统一当前说明。删除重复的 `docs/single_radius_r50_design.md`
  和意外提交的 Git 帮助输出 `$null`。
- `tests/test_contact_air_experiments.py`、`tests/test_joint_contact_physics.py`
  清除冲突并保留对实际损失及元数据的校验。
- 将 `tests/test_contact_air_contact_point.py` 中仍有效的三项参考数据测试迁至
  `tests/test_contact_air_contact_reference.py`，删除旧点值损失与选项测试。
- `tests/test_contact_air_time_scaling.py` 检验上下界和移动上界的导数贡献。
  `tests/test_contact_air_training.py` 检验拒绝同形状但不同输出映射的检查点。
  `tests/test_contact_air_data.py` 修正正则表达式的转义警告。

### 验证

- CPU 下全量 pytest 通过 253 项。修正唯一的测试字符串警告后，以 SyntaxWarning 为错误复查数据模块，15 项全部通过。
- 7 份 YAML 全部通过项目加载器、网络构造和训练配置解析。
- README 合成数据流程在新进程中通过生成、构建缓存、训练、续训、预测及评价，主配置输入检查通过。
- 未重跑真实数据实验，以上结果不代表重构精度。

## 2026-12-14：将下载的 audit 版本整体覆盖到当前项目

### 来源

- 覆盖源：
  `C:\Users\work\Downloads\MyNewProject-audit-time-input-similarity\MyNewProject-audit-time-input-similarity`
- 覆盖前本地代码备份：
  `C:\Users\work\.codex\trash\mynewproject-before-audit-overwrite-20261214`
- 覆盖前文件差异清单：
  `C:\Users\work\.codex\trash\mynewproject-before-audit-overwrite-20261214\audit-overwrite-file-list.txt`

### 覆盖内容

使用源目录中的 `src/`、`configs/`、`tests/`、`scripts/`、`docs/` 及根目录配置文件
覆盖当前项目，保留真实数据目录 `outputs/fullframes`。覆盖前有 13 个文件不同：

- `AGENTS.md`、`README.md`
- `configs/contact_air/r50_joint.yaml`
- `configs/contact_air/experiments/r50_controlled.yaml`
- `docs/code_change_log.md`、`docs/contact_air_experiment_guide.md`
- `src/spherical_blast_pinn/contact_air/models.py`
- `tests/test_contact_air_contact_reference.py`
- `tests/test_contact_air_data.py`
- `tests/test_contact_air_time_scaling.py`
- `tests/test_contact_air_training.py`
- `tests/test_joint_contact_physics.py`
- `scripts/diagnose_pde_effect.py`

覆盖后、追加本条目之前，源目录与当前项目的对应文件 SHA-256 差异数为 0。
同时删除了根目录遗留的 Git 帮助输出文件 `$null`。

### 验证

- 当前 audit 代码全量 pytest：`253 passed`；
- 合成数据 `.npz → build-cache → train → resume → predict → evaluate` 通过；
- 合成验证产物已移出工作区：
  `C:\Users\work\.codex\trash\mynewproject-audit-smoke-20261214`；
- 未启动或重跑真实数据实验。

## 2026-12-15：只训练 audit 版 Full PINN 的接触误差优化试验（已回退）

### 试验目标

只训练 Full PINN，不启动 w/o PDE 和 ANN；目标是在验证集把接触区间 MAE 降到
`0.1 mm` 量级，再将该配置用于另外两组。

### 训练配置试验

所有试验都使用 audit 的 6×100 bounded-sigmoid ContactNet、原区间平方损失、
原 70/15/15 固定划分和 6600 轮计划，只改变训练日程或 ContactNet 宽度：

- 默认 Full PINN：1800 轮验证接触 MAE 约 `0.69 mm`，停止；
- `--contact-learning-rate 0.0003`：3000 轮约 `0.533 mm`，700 轮曾出现
  `13 mm` 尖峰，停止；
- 数据约束预热 5000 轮 + 峰值 `0.001`：2000 轮约 `0.293 mm`，4900 轮
  `0.301 mm`；5000 轮恢复物理项后回升，5100 轮约 `0.393 mm`，停止；
- 数据约束预热 + 峰值 `0.005`：3000 轮计划内剧烈振荡，2000 轮约 `0.296 mm`，
  无进一步下降，停止；
- 接触小批 `n_contact=128`：1500 轮约 `0.568 mm`，差于全批，停止；
- ContactNet 宽度 256：2000 轮约 `0.293 mm`、3000 轮约 `0.306 mm`，与原宽度
  同一平台，停止；
- 在已有数据预热 checkpoint 上用 L-BFGS 只优化原区间损失：训练损失继续下降
  但验证 MAE 最低约 `0.277 mm`，随后回升，未保存为正式模型。

### 结论

上述试验没有修改接触输出映射或 AirNet。结果显示：即使只保留接触数据项，
audit 版 6×100 MLP 在固定训练集上的区间误差也停在约 `0.28–0.30 mm`；增加宽度、
改变学习率、批大小、预热或 L-BFGS 均不能达到 `0.1 mm`。因此继续调训练参数
已没有证据支持，需要用户决定是否允许修改时间特征/网络表达设计；未经确认不再
改变模型结构。

### 回退与产物

为保持“使用 audit 新代码”的前提，试验添加的 `contact_warmup_loops` 训练开关、
临时配置和全部试验输出均已回退/移出工作区。除本日志外，当前源码、配置、测试、
脚本和文档与下载的 audit 版本 SHA-256 一致。

试验输出保存在：

`C:\Users\work\.codex\trash\mynewproject-full-opt-pilots-20261215`

当前 `outputs` 只保留 `outputs/fullframes`，没有正在运行的训练进程。

## 2026-12-15：补充 Full PINN 接触误差离线诊断

未修改运行代码、未重新训练。从已归档 checkpoint、训练日志、固定 split 和原数据
重算了训练集/验证集接触 MAE、RMSE、区间命中率、有符号越界、分时段误差、预热前后
损失，以及标签宽度与量化连续性。完整结果见
`docs/contact_diagnostics_20261215.md`。

核心结果：各 checkpoint 的训练 MAE 与验证 MAE 同量级（例如宽度 256 为训练
`0.360 mm`、验证 `0.306 mm`），不呈现“训练已到 0.01–0.05、验证卡在 0.29”的
典型过拟合；误差主要集中在 120–220 μs 且训练、验证方向一致。纯数据预热到
5000 轮验证最低约 `0.293 mm`，恢复 IC/PDE 后到 5100 轮升到 `0.393 mm`。
因此当前证据同时指向原时间表达/优化平台与接触约束竞争，不能只归因于泛化不足。

### 追加核查（同日）

- 理论 `Rc0=0.1091689 m` 在训练首帧实测区间 `[0.1072,0.1073] m` 之外
  `1.8689 mm`，相当于 18.69 个标签宽度；两者存在明确初值冲突。
- 在宽度 256 的 3000 轮 checkpoint 上分别统计：
  验证零宽度标签 16 帧 MAE `0.490 mm`，非零宽度 134 帧 MAE `0.284 mm`；
  120–220 μs 高误差段内两类标签误差都超过 `1.4 mm`，不能由零宽度标签单独解释。
- 独立时间基曲线拟合：线性完整区间 Chebyshev 基条件数 2–4，但到 32 阶验证
  MAE 仍为 `1.52 mm`；`tanh(zscore/2)` 阶数 16/24/32 的条件数为
  `3.69e5/5.26e8/7.02e11`，验证 MAE 虽可到 `0.0982/0.0320/0.0342 mm`，
  但数值病态且 32 阶未优于 24 阶，不能直接定为正式架构。
- 以上结果只更新离线报告，没有修改模型或启动训练。

## 2026-12-15：绘制四组真实流场 `r-t` 重构图

### 新增与修改

- 新增 `scripts/plot_field_reconstructions.py`，使用 Python、NumPy、PyTorch 和
  Matplotlib 绘制用户指定的三变量四列版式。
- 本文件追加本次脚本、输出和核验记录。
- 未修改模型、损失、数据划分或训练配置，也未启动训练。

### 数据来源与计算方式

- A/B/C 参考、模型与报告来自真实归档
  `C:\Users\work\.codex\trash\mynewproject-nondesign-20261214\archive\contact_air_zeta_baseline_pre_contact_lr_20261214`；
  D 来自同一归档目录下的
  `contact_air_zeta_gap_baseline_pre_contact_lr_20261214`。
- 原始参考场来自 `outputs/fullframes/cache/r50_full.npz`
  （SHA-256 `ea2516bb4094c791d01ad413dfff5013f6acd1ae7e4ed4278b2d95c33cb6100b`），
  共 983 个有效时间帧。参考场由保存的 LS-DYNA 有效单元值按 `ζ` 线性插值到
  `146` 个统一网格点，没有合成参考场。
- 每个模型加载对应归档 `last.pt` 的真实权重，在统一时间序列上现场推理；
  网格定义为 `r = Rc(t) + ζ [Rs(t) - Rc(t)]`。参考列使用参考 `Rc(t)`，模型列
  使用各自模型预测的 `Rc(t)`。
- 每格顶部 `L2` 百分比直接读取对应 `final_epoch` 测试报告，不使用参考截图中的
  示意数值。
- 密度、速度、压力分别为原始空气场；压力图换算为 MPa。每个变量在四张图中
  共用同一色标范围，下限为 0，显示上限取所有真实参考场和预测场合并样本的
  99.5 百分位，色标以 `extend=max` 明示顶端截断；实际极值和显示上限完整写入
  `output/pdf/field_reconstruction_provenance.json`。
- D 组用两条虚线边界标出 `ζ∈[0.45,0.55]` 连续缺测区，只描边、不遮盖底层真实
  重构颜色；D 的顶部百分比为完整固定测试集指标。

### 输出

- `output/pdf/field_reconstruction_A_100pct.png` / `.pdf`
- `output/pdf/field_reconstruction_B_50pct.png` / `.pdf`
- `output/pdf/field_reconstruction_C_10pct.png` / `.pdf`
- `output/pdf/field_reconstruction_D_gap.png` / `.pdf`
- `output/pdf/field_reconstruction_provenance.json`

### 核验

- 重新运行脚本正常结束，12 个归档 checkpoint 均可加载并生成有限场；
- 四张 PNG（240 dpi）和 PDF 均已生成，逐张查看后确认无中文缺字、坐标裁切、
  轴标题重叠或色标缺失；
- 报告复读值：A 为完整 PINN `3.467/1.979/4.728%`、无 PDE
  `3.481/2.252/4.786%`、ANN `2.936/1.753/3.854%`；B 为完整 PINN
  `3.404/1.854/4.083%`、无 PDE `3.396/1.844/4.024%`、ANN
  `2.801/1.898/3.680%`；C 为完整 PINN `3.306/1.953/4.725%`、无 PDE
  `3.283/1.916/4.463%`、ANN `2.607/1.466/3.680%`；D 为完整 PINN
  `3.540/2.170/3.903%`、无 PDE `3.581/2.189/3.918%`、ANN
  `3.009/1.745/3.659%`（各三元组顺序为密度/速度/压力）。

## 2026-12-15：更正流场重构图的空间网格与边界显示

### 问题与原因

复核发现首版图虽然读取的是真实权重，但视觉比较口径不正确：

1. 参考列按参考 `Rc(t)` 铺在 `zeta` 网格上，三个模型列却各自按模型预测的
   `Rc(t)` 铺设；相同屏幕位置并非同一物理 `(r,t)`，因此色带边界不重合。
2. 使用了精确的 `zeta=1` 激波外边界点。该处参考缓存落在间断/稀疏支撑边缘，
   内插值与模型内部值差异很大；单点高幅值还会放大稠密网格相对误差，使视觉
   色差明显大于正式测试报告中的逐帧 `RL2`。
3. 模型中混用 NumPy 半径与 PyTorch 冲击半径曾产生一个布尔掩码广播错误；
   已统一转为 NumPy 浮点矩阵并加严格域检查。

### 修改文件与行为

- 修改 `scripts/plot_field_reconstructions.py`：
  - 每一条件的四列现在共用同一物理网格，其下边界为该条件参考
    `contact_up(t)`、完整 PINN、无 PDE 和 ANN 预测 `Rc(t)` 的逐时刻最大值，
    上边界取缓存激波半径与网络解析激波轨迹的较小值，四列覆盖完全相同的
    `(r,t)` 点且不产生域外空洞；
  - 每个模型仅用自己的预测 `Rc(t)` 把共同物理半径反算为训练坐标
    `zeta_model=(r-Rc_model)/(Rs-Rc_model)`，再调用真实 `AirNet`；
  - 改用单元中心坐标 `zeta=(k+0.5)/nz`，不把 `zeta=1` 间断端点当作内部
    求值点；
  - 参考列改为直接把原始 LS-DYNA 有效单元值内插到同一物理 `r_grid`；
  - 保留同一行共用线性真实单位色标、`turbo` 色图及 99.5% 顶端截断标记；
  - provenance 的 `grid_rule`、`zeta_rule` 与每条件共同下边界范围同步更新。

### 数值和成图复核

- 重新运行脚本正常结束，四张 240 dpi PNG/PDF 均重新生成；逐张检查无缺字、
  无裁切、无色带空洞或错位。
- 正式报告读取值未改变；在当前 `contact_air_zeta_baseline_pre_contact_lr`
  与对应 gap 归档中，ANN 的逐帧空气 `RL2` 确实低于另外两组：
  A 平均 `2.848%`（完整 `3.391%`、无 PDE `3.506%`），
  B `2.793%`（`3.113%`、`3.088%`），
  C `2.584%`（`3.328%`、`3.221%`），D `2.804%`（`3.204%`、`3.229%`）。
  覆盖率差仅约 `0.1` 个百分点，不能解释该差距；接触 MAE 也是 ANN
  `0.551 mm` 低于完整 PINN `0.940/0.971/0.996 mm`。这是该归档实验的真实
  结果，不是图中标签互换。
- 另一套较早的 `MyNewProject-audit-e12e1f9-results-20261214` 归档中，ANN
  空气误差为 `13.6–21.8%`、完整 PINN 约 `5.4–7.5%`；两套结果不可混用。
  本图使用接触 MAE 与用户此前核对值一致的后一套最新完整归档，未为迎合
  预期修改模型名次或顶部数值。
- 实际压力范围约 `0.087–23.56 MPa`，四图共用线性显示上限
  `17.63 MPa`；参考截图是不同数值范围的版式示意，因此其约 `1.3 MPa`
  色标不能套到真实 R50 数据上。后段低压区在统一线性色标下呈深色是真实
  幅值差异，不是绘图缺色。

## 2026-12-15：按水下爆炸与缺测重构论文重画结果图

### 对照的论文与图型

- 水下爆炸论文 `Modeling Dynamic Gas–Liquid Interfaces in.pdf`：
  Fig. 6/9/10 将高冲击早期阶段单独放大，采用参考/PINN 两列、密度/速度/
  压力三行和每行独立色标。高压阶段在局部时间窗口内用线性压力标尺，
  因而不会把晚期的低压场压成同一种颜色。
- 缺测实验论文 `A practical approach to flow field reconstruction with
  sparse orincomplete data through physics informed neural network.pdf`：
  Fig. 7/12 采用参考基准加多个观测/缺测条件的多列布局，每字段一条色标，
  并用明确边界标出缺失区域。

### 新增与修改

- 新增 `scripts/plot_paper_style_results.py`，从归档真实权重与 `r50_full.npz`
  现场计算公共物理 `(r,t)` 网格上的参考场和预测场，生成三类论文式结果图。
- 修改 `scripts/plot_field_reconstructions.py`：
  - 压力显示由跨四幅图的统一线性色标改为每幅图独立 `LogNorm`；
    色标保留真实 MPa 数值，并明确写“对数色标”；
  - 密度和速度也取消跨四图的全局统一范围，按每个实验自身参考+三模型的
    99.5% 分位上限独立显示；
  - 修复原脚本四行复用 `first_mesh` 导致第二、三行色标错误沿用第一行
    density mesh/norm 的问题；现在每个 field 使用本行真实 mesh 和 norm；
  - provenance 改为 `display_ranges_by_condition`，记录 A/B/C/D 各自范围。
- 在同一张多模型对比图内部仍保持同行同色标；否则颜色在物理上不可直接
  比较。取消的是“不同实验图必须共用一套标准”。

### 压力发暗的原因与处理

- 真实全时段压力约为 `0.0879–23.57 MPa`，跨约 2.4 个数量级。统一直线
  色标 `0–17.6 MPa` 把绝大部分晚期 `0.1–0.5 MPa` 映射到色图最低端，
  所以整行看起来深紫，并非数据缺失或 NaN。
- 全时段图使用真实正压范围的对数色标，刻度明确显示
  `0.1/0.5/2/10/20 MPa`；这是显示变换，没有修改、截断或合成任何场值。
- 按水下论文的早期高冲击做法，额外绘制
  `18.914–43.914 μs`（自 `t0` 起 25 μs）的局部线性压力图，压力范围约
  `4–23.6 MPa`，可直接观察早期强压力梯度。

### 输出

- `output/pdf/paper_style/underwater_style_full_pinn_early25us.png/.pdf`
- `output/pdf/paper_style/missing_style_conditions_full_pinn.png/.pdf`
- `output/pdf/paper_style/missing_style_gap_model_comparison.png/.pdf`
- 原四幅分实验图 `output/pdf/field_reconstruction_A_100pct.*`、
  `field_reconstruction_B_50pct.*`、`field_reconstruction_C_10pct.*`、
  `field_reconstruction_D_gap.*` 已按每实验独立范围重画；压力改用对数色标。

### 核验

- 两个脚本均重新运行成功；6 个论文式模型（A/B/C/D full 与 D no_pde/ANN）
  真实权重全部成功加载，报告 `RL2` 与原归档一致。
- 逐张查看最终 PNG：中文/数学符号正常；压力色标刻度与色图一致，不再出现
  深紫单色；D 缺测带两条虚线完整；无缺字、裁切或空隙。

## 2026-12-15：移除缺测黑线并改进论文式结果图配色

### 用户反馈与本轮处理

上一版仍使用高饱和 `turbo`，并在 D 组叠加了两条黑色虚线；用户明确要求
缺测图不画黑线、颜色要更适合展示。因此本轮不改变任何模型或物理数据，只
调整可视化：

- `scripts/plot_field_reconstructions.py` 与
  `scripts/plot_paper_style_results.py` 的色图全部由 `turbo` 改为感知更均匀、
  过渡更柔和的 `plasma`；
- 删除所有 `fill_betweenx` 缺测边界叠加代码，并删除 D 组关于灰色虚线的
  字幕；四张分实验图、A/B/C/D 条件对比图和 D 组三模型对比图均不再出现黑线；
- 全时段图的三场均为严格正值，统一改用各自真实正范围的 `LogNorm` 显示，
  并在色标上明确写“对数色标”与真实单位刻度；这进一步解决线性显示下速度、
  密度后段也偏暗的问题；
- 水下论文式早期 `25 μs` 图仍使用三行局部线性色标，因为该窗口范围窄且需要
  按真实物理量直接比较；
- 同一张对比图内部共用同行色标，不同实验图仍各自确定范围。

### 图的真实生成方式

- 载入归档 `last.pt` 真实网络权重；
- `ContactNet` 预测每个时刻的 `Rc(t)`，`AirNet` 在训练所用归一化坐标得到
  `rho/u/p`；所有面板映射到同一物理 `(r,t)` 网格；
- ALE 参考场由原始 LS-DYNA 有效单元值直接插值到该网格；
- Matplotlib `pcolormesh` 绘制真实场值；压力由 Pa 换算为 MPa，除此之外没有
  缩放、平滑、合成或修改数值；对数处理仅是带明确标签的颜色映射；
- 面板顶部 `L2` 仍读取最终测试报告，不由稠密展示网格反算。

### 重新生成与核验

- 三张论文式 PNG/PDF 和四张分实验 PNG/PDF 均重新生成；
- 逐张查看：D 组无黑线或虚线，色带为 `plasma` 的深紫→洋红→橙→亮黄连续过渡，
  中文、上下标、对数刻度、行标、色标均无裁切或重叠；
- provenance 中各条件的 `normalization` 均更新为 `log10`，数值真实范围未变。

## 2026-12-15：建立顶刊图件证据库并按新规范重画

### 本地新 skill

- 位置：`C:\Users\work\.codex\skills\top-journal-figure-design`
- 通过 bundled `init_skill.py` 初始化，并通过 `quick_validate.py` 校验。
- `references/evidence_corpus.md/.json` 收录并逐篇查看 35 篇开放获取论文的主图：
  Nature Communications 16 篇、Science Advances 12 篇、PNAS 7 篇；每篇记录
  DOI、PMC 链接、审阅图号与可迁移视觉规律。未把论文图片复制进 skill。
- `references/design_rules.md` 汇总 Nature figure guide、Science 作者规范、
  Cell Press 图件建议、Matplotlib colormap 指南、Wilke 可视化教材与 PLOS
  “Ten Simple Rules for Better Figures”，整理为配色、版式、字体、色标、
  缺测与导出规则。
- `assets/top_journal.mplstyle` 提供白底、细线、小字号、可嵌入字体的 Matplotlib
  起点样式；`scripts/audit_figure.py` 检查 PNG 尺寸/DPI/透明度、边缘裁切、
  大面积高饱和与过暗区域，并可核对 PDF 头。

### 依据新规范对项目图的修改

- 两个项目绘图脚本由高饱和 `plasma` 改为低饱和、亮度单调的 `cividis`。
- 去掉粗大居中标题，改为左对齐小标题与灰色小字号副标题；缩小轴标题、
  刻度、行标、色标文字和 L2 注记，减细边框和色标轮廓。
- PNG 输出由 240 dpi 提高为 300 dpi，PDF 使用 TrueType 42 嵌入。
- 没有修改模型、数据、色标范围或数值；三场仍为各自真实正范围的对数色标，
  D 组仍无任何黑色缺测线。

### 验收

- 重跑 `plot_paper_style_results.py` 与 `plot_field_reconstructions.py` 均成功；
- 新 `missing_style_gap_model_comparison.png` 审计：`4740×2520`、300 dpi、
  完全不透明、边缘内容占比 0、高饱和面积约 0.01%、过暗面积约 0.34%、
  warnings 为空；
- 逐张查看新图，低饱和蓝灰—灰绿—暖黄梯度、轻量排版与留白均正常。

## 2026-12-15：删除自建绘图 skill 并改用 `Alto-R/nature-figure-craft`

### Skill 变更

- 按用户要求删除自建 `C:\Users\work\.codex\skills\top-journal-figure-design`
  整个目录，避免继续被自动发现。
- 使用官方 `skill-installer` 从 `Alto-R/nature-figure-craft` 的 `main`
  （提交 `09e00df70f6760ea16d89817e870f167f355511a`）安装两个 skill 到
  `C:\Users\work\.agents\skills\`：
  - `chart-type-chooser`
  - `nature-figure-production`
- 完整读取两个 `SKILL.md` 及 `spec.md`、`style.md`、`composition.md`、
  `workflow.md` 和 `nature_style.py` 相关接口。

### 新绘图脚本与输出

- 新增 `scripts/plot_nature_figure_craft.py`，继续加载同一批真实归档权重与
  原始缓存，但绘图完全改用 `nature_style.py`：
  - `new_figure("double", ...)` 直接建立 180 mm 双栏 1:1 画布；
  - `journal` 预设：正文 7 pt、刻度/轴标题/色标 6.5 pt、粗体子图号 8.5 pt；
  - `pdf.fonttype=42`、`svg.fonttype=none`；
  - `save_all()` 同时导出 PDF、SVG、300 dpi PNG；
  - `audit_figure()` 自动检查 PDF 物理尺寸、字号范围与跨面板一致性。
- 输出根目录：`output/pdf/nature_figure_craft/{pdf,svg,png}`。
- 三张正式结果：
  - `underwater_early25us`：180×132 mm，早期 18.914–43.914 μs，参考/完整
    PINN 两列，三行局部线性 `jet` 色标；
  - `missing_conditions_full_pinn`：180×92 mm，ALE 与 A/B/C/D 四条件完整
    PINN 五列，全时段 `jet + LogNorm`，每行一个共享细色标；
  - `missing_gap_model_comparison`：180×108 mm，ALE/完整/无PDE/ANN 四列，
    全时段 `jet + LogNorm`，仅显示真实报告 L2，不叠加缺测黑线。
- 颜色按用户给定两篇论文附件的色标采用标准 `jet`；这是明确的用户参考优先
  例外，skill 默认偏好不覆盖用户指定色标。

### 自检与修复

- 首次渲染后按 skill 强制视觉检查发现：水下早期图错误沿用全时段坐标范围，
  300 dpi PNG 中真实数据只占左下角极小区域；已改为真实早期窗口坐标
  `r≈90–240 mm, t≈18.4–44.4 μs` 并重导。
- 最终三张 PDF 的 `/MediaBox` 宽度均为 180.0 mm；文件约 0.07–0.14 MB；
  文本字号 6.5/8.5 pt；三张 `audit_figure()` 均为 0 violations、0 notes。
- 逐张打开最终 PNG 检查，无缺字、裁切、重叠或空白错误区域。

## 2026-12-15：用 `nature-figure-craft` 绘制完整数据 Full PINN 损失演化图

### 数据范围

- 只使用 A 组 100% 观测条件、完整 PINN（`A/full`）的一次 6600 轮真实训练：
  `runs/r50_full__full__air100__seed20261212/train_log.jsonl`。
- 不混合其余条件、不混合无 PDE 和 ANN、不使用合成曲线。

### 新增脚本与内容

- 新增 `scripts/plot_loss_evolution.py`，使用已安装
  `nature-figure-production/assets/nature_style.py` 的 `new_figure()`、
  `clean_axes()`、`label_panels()`、`save_all()`、`audit_figure()`。
- 180×88 mm 双栏 1:1 画布，`journal` 预设：8.5 pt 粗体子图号、6.5 pt
  轴/刻度/图例，PDF TrueType 42，SVG 文本可编辑，300 dpi PNG。
- 两个面板：
  - a：日志原字段 `total_loss`、`air_loss`、`contact_loss`；
  - b：AirNet 分项：
    - `data_rho + data_u + data_p`；
    - `ic`；
    - `interface + right`；
    - `pde_mass_normalised + pde_momentum_normalised + pde_energy_normalised`。
- 原始日志逐 iteration 记录，直接连线噪声过厚；每个序列使用居中
  100-iteration 滚动平均并明确写入子图标题。图中不删任何点，末尾值仍取自
  原始日志第 6600 轮。

### 输出与核验

- `output/pdf/nature_figure_craft/png/training_loss_evolution_full_data_full_pinn.png`
- `output/pdf/nature_figure_craft/pdf/training_loss_evolution_full_data_full_pinn.pdf`
- `output/pdf/nature_figure_craft/svg/training_loss_evolution_full_data_full_pinn.svg`
- `output/pdf/nature_figure_craft/training_loss_evolution_full_data_full_pinn_audit.json`
- 审计：PDF 实际尺寸 180.0×88.0 mm，字号 6.5/8.5 pt，0 violations、0 notes。
- 视觉检查：曲线、对数坐标、图例、标题、子图号均无重叠或裁切。
- 第 6600 轮原始值：总目标 `0.7134777`，AirNet `0.7094923`，ContactNet
  `0.0039854`；Air 数据项 `0.2369847`，初值 `0.6326802`，界面+右边界
  `0.0024975`，归一化 PDE 残差 `0.0045990`。

## 2026-12-15：按用户反馈改用柔和彩虹色图

### 原因

用户提供的 `ptu*.png` 参考风格本身就是高区分度彩虹渐变。上一轮把“颜色不
一样”误解为要避免彩虹并改成 `cividis`，导致画面过灰、过黄、缺乏层次；
直接换回纯 `turbo` 又因橙黄高值区过亮而被用户否定。

### 修改

- `scripts/plot_field_reconstructions.py` 新增 `SOFT_TURBO`：
  对 `turbo` 的 256 个采样颜色执行
  `soft = 0.88 * (0.80 * rgb + 0.20 * luminance)`；
  保留蓝—青—绿—黄—红的色相顺序，同时降低饱和度和整体亮度。
- 两个项目绘图脚本的大面积连续场改用 `SOFT_TURBO`，其余轻量排版、无黑线、
  每实验独立色标、真实物理单位对数刻度、300 dpi 与 PDF 字体设置保持不变。
- 本地新 skill 的 `SKILL.md` 与 `references/design_rules.md` 增加例外规则：
  当用户明确给出高彩度参考图时，应匹配参考图意图，使用柔和化的 `turbo`，
  不能机械地强制改成 `cividis`。

### 验收

- 重新生成三类论文式图和四张分实验图；
- 新缺测对比图审计：高饱和面积由纯 `turbo` 的约 `4.51%` 降到 `0.46%`，
  过暗面积约 `0.35%`，边缘内容为 0，warnings 为空；
- 查看成图：保留了参考图的蓝—青—绿—黄—红层次，亮黄区域已转为较柔和的
  金黄，未出现 `cividis` 的灰暗单调或纯 `turbo` 的荧光刺眼。

## 2026-12-15：按附件色标反查并改用 `jet`

### 色标核对

对用户提供的两张论文截图色标进行像素抽样：

- 水下爆炸论文色标从低到高为深蓝→蓝→青→绿→黄→橙→红→深红；
- 缺测论文同样为深蓝→青→绿→黄→红；
- 与 Matplotlib/MATLAB `jet` 的色相顺序和端点一致。截图中的轻微灰化来自
  PDF 栅格化与压缩，不应误做成自创柔化色图。

### 修改

- `scripts/plot_field_reconstructions.py` 将自创 `SOFT_TURBO` 删除，定义
  `PAPER_RAINBOW = plt.get_cmap("jet")`；两个绘图脚本统一使用 `jet`。
- 水下早期窗口的线性色标由 `0–max` 改为窗口内真实 `min–max`，使最低值对应
  深蓝、最高值对应红色；否则真实最小压力约 `4 MPa`，会被错误映射成绿色。
- 全时段仍使用真实正范围对数色标，色标标注与真实物理单位不变。
- 新 skill 的规则同步修正：用户明确要求匹配所给经典彩虹色标时，应使用与
  附件相符的 `jet`，不能擅自换成 `cividis` 或自创柔化配色。

### 重新生成

- 三张论文式图与四张分实验图全部改用 `jet` 重画；
- 逐张查看确认蓝—青—绿—黄—红顺序与两张附件一致，早期压力最低值已呈蓝色，
  全时段压力由深蓝逐步过渡到青绿黄，不再整行发暗或发灰。
