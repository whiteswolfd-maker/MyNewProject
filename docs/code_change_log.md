# 代码修改与删除日志

本文件供后续维护者和 AI 阅读。每次修改代码或配置后，必须追加一条记录，至少包含：

1. 修改日期与任务原因；
2. 修改、删除或移动的确切文件；
3. 保留的设计依据与行为变化；
4. 测试或训练验证结果。

## 2026-12-14：删除论文方案之外的设计与试验产物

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
