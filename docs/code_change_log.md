# 代码修改与删除日志

本文件供后续维护者和 AI 阅读。每次修改代码或配置后，必须追加一条记录，至少包含：

1. 修改日期与任务原因；
2. 修改、删除或移动的确切文件；
3. 保留的设计依据与行为变化；
4. 测试或训练验证结果。

> 早期条目保留当时的本地操作记录。当前输出映射与验证状态以文末的合并修复记录为准。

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
