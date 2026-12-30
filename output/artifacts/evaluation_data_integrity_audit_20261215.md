# 评价数据完整性只读检查报告

检查时间：2026-12-15。当前项目目录：`F:\MyNewProject-main\MyNewProject-main`。本检查仅读取已有文件，不训练、不推理、不补充或修改评价数据。

## 1. 范围与文件数量

- 当前项目工作区：`*_per_row.npz` 数量 = 0；评价结果不在当前工作区 `outputs`，而在正式归档中。
- 当前正式 `contact_air_zeta_*` 归档：27 个 `*_per_row.npz`（主套 18 + gap 9），27 个 final-epoch 实验 JSON，另有 2 个 `evaluation_driver_status.json`。
- 较早 audit e12 归档：同样 27 个 `*_per_row.npz`，本报告作为历史对照单独记录，不与当前正式结果混合。

## 2. 当前正式归档路径

- 主实验：`C:\Users\work\.codex\trash\mynewproject-nondesign-20261214\archive\contact_air_zeta_baseline_pre_contact_lr_20261214`
- 缺测实验：`C:\Users\work\.codex\trash\mynewproject-nondesign-20261214\archive\contact_air_zeta_gap_baseline_pre_contact_lr_20261214`

## 3. NPZ schema（当前正式 27 文件）

### Schema 1（12 个文件）

| 字段 | 形状 | dtype |
|---|---|---|
| `row_index` | `('N',)` | `int64` |
| `inside` | `(16384,)` | `bool` |
| `rho_valid` | `(16384,)` | `bool` |
| `u_valid` | `(16384,)` | `bool` |
| `p_valid` | `(16384,)` | `bool` |
| `rho_error` | `(16384,)` | `float64` |
| `u_error` | `(16384,)` | `float64` |
| `p_error` | `(16384,)` | `float64` |
| `contact_row_index` | `('M',)` | `int64` |
| `contact_violation` | `(150,)` | `float64` |
| `contact_evaluable` | `(150,)` | `bool` |
| `contact_inside` | `(150,)` | `bool` |

对应文件：
- `evaluations/final_epoch/test/r50_full__ann__air010__seed20261212_per_row.npz`（实验 C3，test）
- `evaluations/final_epoch/test/r50_full__ann__air050__seed20261212_per_row.npz`（实验 B3，test）
- `evaluations/final_epoch/test/r50_full__ann__air100__seed20261212_per_row.npz`（实验 A3，test）
- `evaluations/final_epoch/test/r50_full__full__air010__seed20261212_per_row.npz`（实验 C1，test）
- `evaluations/final_epoch/test/r50_full__full__air050__seed20261212_per_row.npz`（实验 B1，test）
- `evaluations/final_epoch/test/r50_full__full__air100__seed20261212_per_row.npz`（实验 A1，test）
- `evaluations/final_epoch/test/r50_full__no_pde__air010__seed20261212_per_row.npz`（实验 C2，test）
- `evaluations/final_epoch/test/r50_full__no_pde__air050__seed20261212_per_row.npz`（实验 B2，test）
- `evaluations/final_epoch/test/r50_full__no_pde__air100__seed20261212_per_row.npz`（实验 A2，test）
- `evaluations/final_epoch/test/gap_r50_full__ann__air100__seed20261212_per_row.npz`（实验 D3，test）
- `evaluations/final_epoch/test/gap_r50_full__full__air100__seed20261212_per_row.npz`（实验 D1，test）
- `evaluations/final_epoch/test/gap_r50_full__no_pde__air100__seed20261212_per_row.npz`（实验 D2，test）

### Schema 2（12 个文件）

| 字段 | 形状 | dtype |
|---|---|---|
| `row_index` | `('N',)` | `int64` |
| `inside` | `(8192,)` | `bool` |
| `rho_valid` | `(8192,)` | `bool` |
| `u_valid` | `(8192,)` | `bool` |
| `p_valid` | `(8192,)` | `bool` |
| `rho_error` | `(8192,)` | `float64` |
| `u_error` | `(8192,)` | `float64` |
| `p_error` | `(8192,)` | `float64` |
| `contact_row_index` | `('M',)` | `int64` |
| `contact_violation` | `(150,)` | `float64` |
| `contact_evaluable` | `(150,)` | `bool` |
| `contact_inside` | `(150,)` | `bool` |

对应文件：
- `evaluations/final_epoch/validation/r50_full__ann__air010__seed20261212_per_row.npz`（实验 C3，validation）
- `evaluations/final_epoch/validation/r50_full__ann__air050__seed20261212_per_row.npz`（实验 B3，validation）
- `evaluations/final_epoch/validation/r50_full__ann__air100__seed20261212_per_row.npz`（实验 A3，validation）
- `evaluations/final_epoch/validation/r50_full__full__air010__seed20261212_per_row.npz`（实验 C1，validation）
- `evaluations/final_epoch/validation/r50_full__full__air050__seed20261212_per_row.npz`（实验 B1，validation）
- `evaluations/final_epoch/validation/r50_full__full__air100__seed20261212_per_row.npz`（实验 A1，validation）
- `evaluations/final_epoch/validation/r50_full__no_pde__air010__seed20261212_per_row.npz`（实验 C2，validation）
- `evaluations/final_epoch/validation/r50_full__no_pde__air050__seed20261212_per_row.npz`（实验 B2，validation）
- `evaluations/final_epoch/validation/r50_full__no_pde__air100__seed20261212_per_row.npz`（实验 A2，validation）
- `evaluations/final_epoch/validation/gap_r50_full__ann__air100__seed20261212_per_row.npz`（实验 D3，validation）
- `evaluations/final_epoch/validation/gap_r50_full__full__air100__seed20261212_per_row.npz`（实验 D1，validation）
- `evaluations/final_epoch/validation/gap_r50_full__no_pde__air100__seed20261212_per_row.npz`（实验 D2，validation）

### Schema 3（3 个文件）

| 字段 | 形状 | dtype |
|---|---|---|
| `row_index` | `('N',)` | `int64` |
| `inside` | `(1633,)` | `bool` |
| `rho_valid` | `(1633,)` | `bool` |
| `u_valid` | `(1633,)` | `bool` |
| `p_valid` | `(1633,)` | `bool` |
| `rho_error` | `(1633,)` | `float64` |
| `u_error` | `(1633,)` | `float64` |
| `p_error` | `(1633,)` | `float64` |

对应文件：
- `evaluations/final_epoch/gap/gap_r50_full__ann__air100__seed20261212_per_row.npz`（实验 D3，gap_region）
- `evaluations/final_epoch/gap/gap_r50_full__full__air100__seed20261212_per_row.npz`（实验 D1，gap_region）
- `evaluations/final_epoch/gap/gap_r50_full__no_pde__air100__seed20261212_per_row.npz`（实验 D2，gap_region）

## 4. 当前正式 27 个 NPZ 逐文件清单

| 实验 | 条件/模型 | split | 空气行数 | 接触字段 | 文件 | 字节 |
|---|---|---|---:|---|---|---:|
| A1 | A 100% / Full PINN | test | 16384 | 有 | `evaluations/final_epoch/test/r50_full__full__air100__seed20261212_per_row.npz` | 405697 |
| A1 | A 100% / Full PINN | validation | 8192 | 有 | `evaluations/final_epoch/validation/r50_full__full__air100__seed20261212_per_row.npz` | 206546 |
| A2 | A 100% / w/o PDE | test | 16384 | 有 | `evaluations/final_epoch/test/r50_full__no_pde__air100__seed20261212_per_row.npz` | 405116 |
| A2 | A 100% / w/o PDE | validation | 8192 | 有 | `evaluations/final_epoch/validation/r50_full__no_pde__air100__seed20261212_per_row.npz` | 206177 |
| A3 | A 100% / ANN | test | 16384 | 有 | `evaluations/final_epoch/test/r50_full__ann__air100__seed20261212_per_row.npz` | 407028 |
| A3 | A 100% / ANN | validation | 8192 | 有 | `evaluations/final_epoch/validation/r50_full__ann__air100__seed20261212_per_row.npz` | 207089 |
| B1 | B 50% / Full PINN | test | 16384 | 有 | `evaluations/final_epoch/test/r50_full__full__air050__seed20261212_per_row.npz` | 406679 |
| B1 | B 50% / Full PINN | validation | 8192 | 有 | `evaluations/final_epoch/validation/r50_full__full__air050__seed20261212_per_row.npz` | 207015 |
| B2 | B 50% / w/o PDE | test | 16384 | 有 | `evaluations/final_epoch/test/r50_full__no_pde__air050__seed20261212_per_row.npz` | 406766 |
| B2 | B 50% / w/o PDE | validation | 8192 | 有 | `evaluations/final_epoch/validation/r50_full__no_pde__air050__seed20261212_per_row.npz` | 207113 |
| B3 | B 50% / ANN | test | 16384 | 有 | `evaluations/final_epoch/test/r50_full__ann__air050__seed20261212_per_row.npz` | 406092 |
| B3 | B 50% / ANN | validation | 8192 | 有 | `evaluations/final_epoch/validation/r50_full__ann__air050__seed20261212_per_row.npz` | 206620 |
| C1 | C 10% / Full PINN | test | 16384 | 有 | `evaluations/final_epoch/test/r50_full__full__air010__seed20261212_per_row.npz` | 405715 |
| C1 | C 10% / Full PINN | validation | 8192 | 有 | `evaluations/final_epoch/validation/r50_full__full__air010__seed20261212_per_row.npz` | 206597 |
| C2 | C 10% / w/o PDE | test | 16384 | 有 | `evaluations/final_epoch/test/r50_full__no_pde__air010__seed20261212_per_row.npz` | 406336 |
| C2 | C 10% / w/o PDE | validation | 8192 | 有 | `evaluations/final_epoch/validation/r50_full__no_pde__air010__seed20261212_per_row.npz` | 206801 |
| C3 | C 10% / ANN | test | 16384 | 有 | `evaluations/final_epoch/test/r50_full__ann__air010__seed20261212_per_row.npz` | 407379 |
| C3 | C 10% / ANN | validation | 8192 | 有 | `evaluations/final_epoch/validation/r50_full__ann__air010__seed20261212_per_row.npz` | 207323 |
| D1 | D gap / Full PINN | gap_region | 1633 | 无 | `evaluations/final_epoch/gap/gap_r50_full__full__air100__seed20261212_per_row.npz` | 41154 |
| D1 | D gap / Full PINN | test | 16384 | 有 | `evaluations/final_epoch/test/gap_r50_full__full__air100__seed20261212_per_row.npz` | 405823 |
| D1 | D gap / Full PINN | validation | 8192 | 有 | `evaluations/final_epoch/validation/gap_r50_full__full__air100__seed20261212_per_row.npz` | 206640 |
| D2 | D gap / w/o PDE | gap_region | 1633 | 无 | `evaluations/final_epoch/gap/gap_r50_full__no_pde__air100__seed20261212_per_row.npz` | 41145 |
| D2 | D gap / w/o PDE | test | 16384 | 有 | `evaluations/final_epoch/test/gap_r50_full__no_pde__air100__seed20261212_per_row.npz` | 406027 |
| D2 | D gap / w/o PDE | validation | 8192 | 有 | `evaluations/final_epoch/validation/gap_r50_full__no_pde__air100__seed20261212_per_row.npz` | 206773 |
| D3 | D gap / ANN | gap_region | 1633 | 无 | `evaluations/final_epoch/gap/gap_r50_full__ann__air100__seed20261212_per_row.npz` | 41354 |
| D3 | D gap / ANN | test | 16384 | 有 | `evaluations/final_epoch/test/gap_r50_full__ann__air100__seed20261212_per_row.npz` | 406673 |
| D3 | D gap / ANN | validation | 8192 | 有 | `evaluations/final_epoch/validation/gap_r50_full__ann__air100__seed20261212_per_row.npz` | 206964 |

## 5. 逐帧诊断 CSV


### `air_per_frame_rl2.csv`

- 行数：5391
- 字段：`condition`, `combination_id`, `mode`, `variable`, `time_ms`, `split`, `relative_l2_percent`, `difference_norm`, `reference_norm`, `normalised_rmse`, `reference_rms`, `error_rms`, `evaluable_rows`, `sampled_rows`
- 实验编号：A1, A2, A3, B1, B2, B3, C1, C2, C3, D1, D2, D3
- 条件：A, B, C, D
- 变量：p, rho, u

### `validation_air_per_frame_rl2.csv`

- 行数：5400
- 字段：`condition`, `combination_id`, `mode`, `variable`, `time_ms`, `split`, `relative_l2_percent`, `difference_norm`, `reference_norm`, `normalised_rmse`, `reference_rms`, `error_rms`, `evaluable_rows`, `sampled_rows`
- 实验编号：A1, A2, A3, B1, B2, B3, C1, C2, C3, D1, D2, D3
- 条件：A, B, C, D
- 变量：p, rho, u

### `contact_per_frame.csv`

- 行数：1800
- 字段：`condition`, `combination_id`, `mode`, `time_ms`, `reference_low_mm`, `reference_up_mm`, `reference_width_mm`, `predicted_radius_mm`, `violation_mm`, `direction`
- 实验编号：A1, A2, A3, B1, B2, B3, C1, C2, C3, D1, D2, D3
- 条件：A, B, C, D

## 6. 所需数据是否已保存

| 检查项 | 结论 | 位置/说明 |
|---|---|---|
| 测试时刻或帧编号 | 部分直接保存；NPZ 可间接映射 | `air_per_frame_rl2.csv` 直接存 `time_ms`；NPZ 只有 `row_index`，可经 cache 的 `obs_frame/obs_time` 与 manifest 映射。 |
| 观测行原始编号 | 已保存 | 所有 NPZ 的 `row_index`；空气行与 manifest 的 eval rows 完全一致。 |
| 接触逐帧越界距离 | 已保存 | NPZ `contact_violation` 为归一化无量纲距离；`contact_per_frame.csv` 另有 `violation_mm`、`time_ms`、参考上下界、预测半径、方向。 |
| 密度逐帧 RL2 | 直接存在于诊断 CSV；NPZ 只有行级误差 | `air_per_frame_rl2.csv` / `validation_air_per_frame_rl2.csv` 有 `relative_l2_percent`; NPZ 无逐帧 RL2 数组。 |
| 速度逐帧 RL2 | 同上 | 同上。 |
| 压力逐帧 RL2 | 同上 | 同上。 |
| 各变量有效评价掩码 | 可精确重构，无单独 evaluable 字段 | `inside & rho_valid/u_valid/p_valid & isfinite(rho_error/u_error/p_error)`。 |
| 各时刻有效评价点数 | 诊断 CSV 已保存 | `air_per_frame_rl2.csv`、`validation_air_per_frame_rl2.csv` 有 `evaluable_rows` 与 `sampled_rows`。 |
| 接触 mm 逐帧 | NPZ 缺失；CSV 存在 | `contact_per_frame.csv` 有 `violation_mm`；NPZ 需乘 `length_scale` 才能得到 mm，不能算直接保存。 |
| 缺测区 D 逐帧 RL2 | 部分存在 | `air_per_frame_rl2.csv` 的 D 为 gap 内 149 帧×3变量；D 的完整 test evaluation 逐帧 RL2 数组未单独保存，仅 NPZ 行级误差与汇总 JSON。 |
| 预测值、目标值数组 | 缺失 | NPZ 仅保存误差、掩码与行号；未保存 `prediction` / `target`。 |

## 7. 帧号与时间对应核验

| 集合 | 空气唯一帧数/范围 | 时间范围 (ms) | 接触唯一帧数 | 空气与接触帧集合相同 |
|---|---:|---:|---:|---|
| main_test | 150 / 119–898 | 0.118911–0.897910 | 150 | 是 |
| main_validation | 150 / 29–938 | 0.028915–0.937906 | 150 | 是 |
| gap_test | 150 / 119–898 | 0.118911–0.897910 | 150 | 是 |
| gap_validation | 150 / 29–938 | 0.028915–0.937906 | 150 | 是 |
| gap_region | 149 / 119–898 | 0.118911–0.897910 | — | — |

结论：主测试、主验证、gap 的 test/validation NPZ 中，空气 `row_index` 映射出的帧集合与 `contact_row_index` 完全一致；gap region 自身不存接触数组，且只有 149 个有缺测区空气行的测试帧。

## 8. 较早 audit e12 归档附录

- `C:\Users\work\Desktop\MyNewProject-audit-e12e1f9-results-20261214\contact_air_experiments` 与 `C:\Users\work\Desktop\MyNewProject-audit-e12e1f9-results-20261214\contact_air_experiments_gap` 合计 27 个逐行 NPZ；schema 与当前正式归档相同，区别为 e12 的 gap region 空气行数 663（当前正式为 1633），其余 test/validation 主行数仍为 16384/8192。该套属于较早 audit 实验，不应与当前结果合并。

## 9. 明确缺失

1. NPZ 不直接包含 `time_s`、`obs_frame` 或 `frame_id` 数组；需经 `row_index` → cache 映射。
2. NPZ 不包含逐帧 RL2 数组；已存在的逐帧 RL2 只在 diagnostics CSV 中。
3. NPZ 的 `contact_violation` 是归一化值，不是 mm；毫米值为诊断 CSV 中的 `violation_mm`。
4. gap region NPZ 没有接触面字段。
5. D 的完整测试集没有独立的逐帧 RL2 CSV；现有 `air_per_frame_rl2.csv` 中 D 是 gap 内区域。
6. 没有保存预测值和目标值数组，只有误差、有效性掩码和行号。
