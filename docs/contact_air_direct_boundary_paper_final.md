# R50 三网络直接边界 PINN：论文候选结果

日期：2026-12-11  
正式配置：`configs/contact_air/r50_direct_boundary_paper_final.yaml`  
正式运行：`outputs/r50_direct_boundary_detached/final_paper_6600`

修改前备份：
`backups/pinn_before_direct_boundaries_20261211.zip`，SHA-256
`9AF2472FB5C658A675C838F7BF376CE40E5650E8F1209791179CFCF5D67C1CC0`。

## 1. 方法与模型

正式模型由三个参数独立的网络组成：

```text
AirNet:     (ζ, τ) → (ρ, u, p)
ContactNet: τ → Rc = R0 f_c(τ)
ShockNet:   τ → Rs = R0 f_s(τ)
Ds = dRs/dt
Rc_dot = dRc/dt
ζ = (r - Rc) / (Rs - Rc)
```

- `R0` 只作为物理半径输出尺度，不是三个网络的输入特征。
- ContactNet 和 ShockNet 使用相同的边界网络设计：宽度 50、配置深度 5、Chebyshev-30 时间特征和线性残差支路。
- 接触半径和激波半径均由网络直接预测，没有 `sigmoid` 上界、`Rc=R0+(Rs-R0)σ` 或输出层硬约束。
- 未增加论文中没有的 `Rc<Rs` 排序惩罚。界面条件、接触区间数据和数值稳定共同维持边界顺序。
- 跨网络边界值在损失中 `detach`，三个常驻 Adam 的参数所有权为

```text
θ_air     ← L_air
θ_contact ← L_contact
θ_shock   ← L_shock
```

损失组成：

```text
L_air     = λd L_data + λp L_PDE + L_interface + L_RH
L_contact = λp L_PDE + L_interface + L_interval
            + L_IC + w_s L_PCHIP
L_shock   = λd w_d L_data + L_IC + L_RH + λp L_PDE
            + w_v L_speed + w_m L_mono
```

`L_PCHIP` 是训练集接触区间的全时间窗稠密约束。`L_speed` 和
`L_mono` 是直接预测 ShockNet 的工程稳定化项，不是 `Rc<Rs`
排序惩罚，论文中应如实说明。

本次代码改动集中在直接边界、参数隔离和训练鲁棒性：

- ContactNet 支持直接的 `Rc=R0 f_c(τ)`；ShockNet 支持直接 MLP
  半径和自动微分速度。
- 新增 `joint_detached` 参数隔离训练路径和边界网络预热阶段。
- 接触 PCHIP 密集损失已真正接入 `joint_detached`，并增加回归测试。
- 空气和激波 RH 路径对子临界 batch 采用一致的“记录并跳过”处理，
  不截断或修改预测速度。
- 新增只读自主评价脚本，避免把历史条件评价误当成三网络评价。

## 2. 参数选择

只调整训练轮数、学习率、损失权重和稳定化系数，没有改变三网络结构。

| 运行 | 接触 RMSE (mm) | 激波 RMSE (% R_sep) | 空气覆盖率 | 说明 |
| --- | ---: | ---: | ---: | --- |
| tune B, 2200 | 0.422 | 5.645 | 98.779% | 未启用激波位置强化 |
| tune C, 2200 | 0.228 | 5.648 | 98.743% | 增强稠密接触约束 |
| tune D, 2200 | 0.228 | 0.826 | 99.695% | 增强激波位置监督 |
| final, 6600 | 0.120 | 0.626 | 99.756% | 正式固定预算 |

最终参数：

```text
boundary_warmup_loops:             1000
warmup contact learning rate:      5e-4
warmup shock learning rate:        1e-4
post-warmup AirNet learning rate:  1e-4
post-warmup ContactNet LR:         1e-5
post-warmup ShockNet LR:           2e-6
contact data weight:               10
dense PCHIP contact weight:        100
shock position weight:             100
shock speed weight:                20
shock monotonicity weight:         500
shock speed margin:                100 m/s
gradient clip:                     1.0
```

## 3. 数据划分

- 固定连续性块划分，按早、中、晚三个时间层交错分配。
- 训练、验证、测试接触帧分别为 683、150、150。
- 训练使用 100% 训练空气观测池；测试没有参与训练或选模。
- 接触参考保持 ALE 区间 `[Rc_low, Rc_up]`，没有构造区间中点。

## 4. 正式验证与测试

正式指标使用 6600 轮 `last.pt`，属于固定预算评价，不是验证集选出的
`best.pt`。正式训练耗时 1588.5 s，即约 26.5 min。

| 指标 | 验证集 | 独立测试集 |
| --- | ---: | ---: |
| 空气覆盖率 | 99.756% | 99.817% |
| `ρ` 归一化 RMSE | 0.01719 | 0.01561 |
| `u` 归一化 RMSE | 0.003552 | 0.003452 |
| `p` 归一化 RMSE | 0.000795 | 0.000300 |
| 接触区间 RMSE | 0.120 mm | 0.111 mm |
| 接触区间 MAE | 0.077 mm | 0.069 mm |
| 接触误差 P95 | 0.299 mm | 0.235 mm |
| 接触误差最大值 | 0.366 mm | 0.321 mm |
| 激波位置 RMSE | 0.626% R_sep | 0.501% R_sep |
| 激波最大绝对误差 | 1.900% R_sep | 1.163% R_sep |

空气覆盖率不足 100% 的剩余点均按域外点计数，没有 clamp，也没有从分母
删除。验证集有 60 个域外点，测试集有 90 个域外点，三者分别对应三个场。

接触区间中位正宽度仅为 0.10 mm。测试集中 36% 的帧落入离散 ALE 区间，
而绝对位置 RMSE 为 0.111 mm。论文中应以毫米 RMSE 和 P95 作为主要精度
指标，并将区间命中率解释为离散单元判定。

主结果文件：

- `outputs/r50_direct_boundary_detached/evaluations/fixed_budget/final_paper_6600/validation_autonomous.json`
- `outputs/r50_direct_boundary_detached/evaluations/fixed_budget/final_paper_6600/test_autonomous.json`
- `outputs/paper_figures_20261210/final_validation/final_metrics.csv`
- `outputs/paper_figures_20261210/final_validation/paper_acceptance.json`

历史 `evaluate-split` 命令仍采用“给定实测激波轨迹”的条件评价。本次额外
使用 `scripts/evaluate_autonomous_split.py`，让 AirNet 和 ContactNet 通过
ShockNet 的预测 `Rs/Ds` 评价；自主测试报告才是三网络模型的主测试证据。

## 5. 几何和物理检查

- 5000 个稠密时间点中没有 `Rs-Rc≤0`。
- 最小边界厚度为 2.894 mm。
- 稠密时间点上的最小激波速度为 491.4 m/s，环境声速为 340.3 m/s，
  安全余量为 151.1 m/s。
- 训练日志中只有 2 个 batch 出现子临界 RH 样本；两者被明确记录并跳过
  RH 项，没有物理 clamp，速度、单调性和位置监督继续生效。
- 数据审计、split 复核和全部 351 项测试通过。

## 6. 可编辑图和收敛图

- 可编辑架构图：
  `outputs/paper_figures_20261210/editable/图3_网络架构_三网络_论文最终可编辑_v2.pptx`
- 架构预览：
  `outputs/paper_figures_20261210/图3_网络架构_论文最终可编辑_v2.png`
- 验证收敛图：
  `outputs/paper_figures_20261210/final_validation/convergence_final.pdf`
- 收敛图数据：
  `outputs/paper_figures_20261210/final_validation/convergence_final_data.csv`
- 收敛图复现代码：
  `scripts/make_validation_convergence_figure.py`

架构图中的所有框、神经元、文字和箭头均为独立 PowerPoint 对象，可直接
删除或修改。最终文件包含 102 个原生形状、39 个原生文本框和 0 个嵌入
图片对象。收敛图直接读取验证集指标，没有对曲线做后处理平滑；虚线标出
1000 轮预热结束、进入联合训练的位置。

## 7. 复现

```powershell
$PY = "C:\Users\work\AppData\Local\Programs\Python\Python310\python.exe"
$env:PYTHONPATH = "src"

& $PY -m spherical_blast_pinn.cli.contact_air build-split `
  --config configs/contact_air/r50_direct_boundary_paper_final.yaml `
  --case r50_full `
  --output outputs/r50_direct_boundary_detached/split_final_paper/split_manifest.npz

& $PY -m spherical_blast_pinn.cli.contact_air run-experiment `
  --config configs/contact_air/r50_direct_boundary_paper_final.yaml `
  --manifest outputs/r50_direct_boundary_detached/split_final_paper/split_manifest.npz `
  --case r50_full --mode full --budget 1.0 --train-seed 20261211 `
  --output-dir outputs/r50_direct_boundary_detached/final_paper_6600

& $PY scripts/evaluate_autonomous_split.py `
  --config configs/contact_air/r50_direct_boundary_paper_final.yaml `
  --manifest outputs/r50_direct_boundary_detached/split_final_paper/split_manifest.npz `
  --experiment-dir outputs/r50_direct_boundary_detached/final_paper_6600 `
  --split test `
  --output outputs/r50_direct_boundary_detached/evaluations/fixed_budget/final_paper_6600/test_autonomous.json
```

## 8. 适用范围

本结果基于 R50 单工况、单训练种子和固定 70/15/15 划分，可用于当前论文
初稿的单工况验证与消融。若要主张跨装药半径泛化，仍需增加独立半径算例和
多种子重复实验，不能把本结果外推为普适性能。
