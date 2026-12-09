# 自主激波预测模式（ShockNet）

本文件说明 2026-12 加入的自主激波模式。它是现有
ContactNet + AirNet 方案的**增量升级**，不是第二套物理模型：

- ContactNet：`(t, R0) -> R_c`，使用 `bounded_rs` 参数化；
- AirNet：流场分支 `(zeta, t, R0) -> (rho, u, p)`；
- ShockNet：激波分支 `(t, R0) -> (R_s, D_s)`。

旧的条件预测路径仍然保留：`predict` 命令继续要求外部测得的 `R_s(t)`
轨迹，并且只能读取 version 5 检查点。自主模式使用新的
`predict-autonomous` 命令和 version 6 检查点；两者不会互相静默解释。

---

## 1. 几何与参数化

空气域仍是

```text
R_c(t) < r < R_s(t)
zeta = (r - R_c) / (R_s - R_c)
L = R_s - R_c
L_dot = D_s - R_c_dot
r = R_c + zeta * L
v_g = R_c_dot + zeta * L_dot
```

### 1.1 ContactNet

新配置使用 `contact_output: bounded_rs`：

```text
s_c = sigmoid(a_c(t, R0))
R_c = R0 + (R_s - R0) * s_c
R_c_dot = D_s * s_c
          + (R_s - R0) * s_c * (1 - s_c) * da_c/dt
```

`R_c` 位于 `(R0, R_s)`，且速度包含 `R_s` 的完整乘积导数。

### 1.2 ShockNet

ShockNet 只依赖时间和明确的工况信息（`R0`），不读取 `zeta` 或查询半径；
同一时刻、同一工况只有一条激波位置。参数化为：

```text
M(t) = 1 + softplus(a(t, R0))
D_s(t) = c_inf * M(t)
R_s(t) = R0 + R0 * softplus(b(R0))
         + c_inf * integral_{t0}^{t} M(tau) dtau
c_inf = sqrt(gamma_a * p_inf / rho_inf)
```

其中：

- `a` 是 Mach 支路 MLP 的输出；
- `b` 是偏移支路 MLP 的输出；
- `a`、`b` 是两个独立 MLP，可以分别冻结；
- 积分用固定 Gauss-Legendre 节点（默认 32）在物理秒内计算；
- `D_s` 直接由积分核给出，`dR_s/dt` 由自动微分得到，二者在测试中核对
  到相对误差 `1e-9` 量级。

**约束由输出结构保证**：

```text
R_s(t) > R0
D_s(t) > c_inf
R_s 严格单调递增
```

没有对位置或速度做 clamp，也没有静默丢弃 `M <= 1` 的时间点。

`R_s(t0) = R0 + R0*softplus(b)` 是**可学习的偏移**，不是硬编码的理论
`Rs0`；激波初始位置通过软损失约束（见 §4.1）。

### 1.3 早期 Mach 初始基线

激波在爆轰早期速度很高（R50 的 `D_s_sep` 约为 8.35 km/s），而晚期
平均速度只有约 0.6–1.2 km/s。为了让初始预测域包含第一帧空气观测，
ShockNet 在 `a` 上叠加一个可被网络抵消的衰减基线：

```text
M(t) = 1 + softplus(a(t, R0) + b0 * exp(-(t - t0) / tau))
b0 = softplus^{-1}(M0 - 1)
M0 = D_s_sep / c_inf
tau = shock_initial_decay_factor * (R_sep / u_a_sep)
```

这是**输出结构的初始猜测**，不是速度标签损失，也不是硬约束：`a(t)`
可以随时抵消它。配置中 `shock_initial_decay_factor: 0` 可关闭基线。

---

## 2. 三阶段训练

每个 loop 依次执行三个阶段，三个持久 Adam 优化器不重建：

```text
A. 空气阶段：更新 AirNet 流场分支
   冻结 ContactNet、ShockNet
   使用当前预测 R_s/D_s 建立几何
   保留空气数据、空气 IC、界面、RH、PDE

B. 接触面阶段：更新 ContactNet
   冻结 AirNet、ShockNet
   使用当前预测 R_s/D_s
   保留接触 IC、接触标签、界面、PDE

C. 激波阶段：更新 ShockNet
   冻结 AirNet、ContactNet
   四项损失：激波 IC、位置数据、RH、PDE
```

“冻结参数”不等于 `no_grad`：

- 空气/接触阶段用 `detach_parameters=True` 冻结 ShockNet 权重，但时间
  依赖仍然保留；
- 激波阶段用 `ContactNet.forward_functional` 冻结接触权重，但
  `R_c = R0 + (R_s-R0)*sigmoid(a_c)` 对预测 `R_s` 的依赖保留；
- 激波阶段的 PDE 使用冻结参数、输入导数保留的 `AirNet.forward_functional`。

每个阶段结束后下一阶段重新前向计算，不混用更新前的边界、映射或流场。

### 梯度流向

| 阶段 | 目标参数 | 梯度来源 |
|---|---|---|
| 空气 | AirNet 流场 | 空气数据、空气 IC、界面、RH、PDE（几何来自预测激波） |
| 接触 | ContactNet | 接触 IC、接触标签、界面、PDE（`zeta/t` 与预测几何保留） |
| 激波 | ShockNet | 激波 IC、位置数据、RH（目标依赖预测 `D_s`）、PDE（几何依赖预测 `R_s/D_s`） |

每个阶段反传后检查：

- 目标网络有有限、非全零梯度；
- 非目标网络梯度为 `None`；
- 非目标网络参数没有移动。

---

## 3. 四项激波损失

```text
L_s = lambda_s_ic * L_s_IC
    + lambda_s_data * L_s_data
    + lambda_rh * L_RH
    + lambda_pde * L_PDE
```

实际权重：

```text
lambda_s_ic   = training.shock_ic_weight                 (默认 1.0)
lambda_s_data = lambda_data * training.shock_data_weight (默认 1.0)
lambda_rh     = training.shock_rh_weight                 (默认 1.0)
lambda_pde    = lambda_pde * training.shock_pde_weight   (默认 1.0)
```

其中 `lambda_data`、`lambda_pde` 沿用现有余弦调度
`schedule_weights()`。日志分别记录原始项、实际权重和加权贡献
（`shock_*_weight`、`shock_*_weighted`）。

### 3.1 激波初始位置

```text
L_s_IC = mean( ((R_s_hat(t0) - Rs0) / s_R)^2 )
Rs0 = R_sep + D_s_sep * epsilon
```

`t0 = t_sep + epsilon`，`epsilon` 与接触面使用同一个小正时间步。
`Rs0` 来自前置模块，不是首帧数据标签。

### 3.2 激波位置数据

```text
L_s_data = mean( ((R_s_hat(t_i) - R_s_ref(t_i)) / s_R)^2 )
```

- 训练标签只来自**训练子集帧**（`case.contact.times`，该视图已经按
  holdout 切分）；
- 验证/测试帧的激波标签只在评价时读取，不进入训练图；
- 不增加 `D_s` 标签损失；参考 PCHIP 导数只作为速度诊断；
- 起始帧监督保留（`sample_case_batch` 强制加入首个可用帧）。

### 3.3 RH 相容

```text
M = D_s_hat / c_inf
rho_RH = rho_inf (gamma+1) M^2 / ((gamma-1) M^2 + 2)
u_RH   = 2 c_inf/(gamma+1) * (M^2 - 1)/M
p_RH   = p_inf (2 gamma M^2 - (gamma-1)) / (gamma+1)

L_RH = mean( ((rho_b - rho_RH)/s_rho)^2
           + ((u_b   - u_RH  )/s_u  )^2
           + ((p_b   - p_RH  )/s_p  )^2 )
```

`rho_b/u_b/p_b` 是 AirNet 在 `zeta=1` 的波后状态。RH 目标依赖**预测**
`D_s`，不 detach；因此该损失可以向 ShockNet 反传梯度。

### 3.4 PDE

复用 `mapping.assemble_residuals()` 的球对称质量、动量、总能量残差；
不复制第二套 PDE。几何使用预测 `R_s/D_s` 与
`R_c = R0 + (R_s-R0)*sigmoid(a_c)`，残差尺度沿用
`residual_scales()`。

---

## 4. 两条边界的初始条件

| 边界 | 损失 | 目标 | 执行阶段 |
|---|---|---|---|
| 接触面 | `L_c_IC` | `Rc0 = R_sep + u_c_sep*epsilon` | 接触面阶段 |
| 激波 | `L_s_IC` | `Rs0 = R_sep + D_s_sep*epsilon` | 激波阶段 |

两条边界使用同一个 `epsilon`，但两个 IC 是**独立软损失**，不合并进
数据项，也不互相替代。理论初始位置与数据首帧的偏差如实保留：

R50 实测：

```text
R_s0 theory = 0.109701 m
R_s0 data   = 0.114450 m
difference  = -0.004749 m
```

报告同时给出 theory / predicted / data 三者，不修改标签掩盖差异。

---

## 5. 数据隔离与预测信息

### 训练读取

- 训练子集的空气观测、接触标签、激波位置标签；
- 前置物理、初始几何、环境常数；
- 验证子集的标签**只**用于固定验证评分与 `best.pt` 选择。

### 预测读取（`predict-autonomous`）

- 配置文件中的前置物理（`R0`、JWL、空气状态、`epsilon` 等）；
- 检查点中的网络权重与配置身份；
- 显式给出的物理时间范围 `--t-end`。

**不读取**目标工况的参考激波轨迹、激波速度、内部空气场、接触标签或
数据缓存。`evaluate-autonomous --reference-cache` 才能读取参考数据，
并且只影响评价报告，不改变已保存的预测数组。

### 激波标签划分

训练子集的帧时间来自 `case.subset_frames(training_frames)`；验证子集
的帧时间与训练子集不相交。`sample_case_batch` 的
`t_shock_data` 从当前视图的 `contact.times` 中抽取，因此：

- 训练不会访问留出的激波标签；
- 训练视图的 `shock_supervision` 只由训练子集的帧构建，PCHIP 目标
  不会通过插值 stencil 借用留出帧；
- `t_right` 的压缩判定和接触帧的 `has_slope` 判定也使用该训练子集
  轨迹；
- 验证/测试激波标签只在 `evaluate()` / `evaluate-autonomous` 中读取；
- 测试通过 `shock_row_index` 记录实际访问的原始帧号。

时间归一化使用 `legacy`：`x_t = t / time_reference_s`，训练与预测一致。
`similarity` 的窗口模式依赖查询区间，自主模式目前明确拒绝，避免训练
和预测使用不同的输入尺度。

---

## 6. 检查点

- 自主模式检查点 **version 6**：保存 ContactNet、AirNet、ShockNet、
  三个 Adam 状态、RNG、采样流、阶段状态、时间规范、参数化描述、
  数据/验证划分身份。
- 条件模式仍是 **version 5**。
- version 5 检查点不能被自主训练器加载；version 6 检查点不能被旧
  条件预测/训练路径静默解释。错误信息会明确要求重训或改用
  `predict-autonomous`。

---

## 7. 配置与命令（Windows）

新配置：[configs/contact_air/autonomous_r50.yaml](../configs/contact_air/autonomous_r50.yaml)

```powershell
$env:PYTHONPATH = "src"
$py = "C:\Users\work\AppData\Local\Programs\Python\Python310\python.exe"

# 1) 短训练（验证实现用；不是正式矩阵）
& $py -m spherical_blast_pinn.contact_air.cli train `
  --config configs/contact_air/autonomous_r50.yaml `
  --max-loops 600 `
  --output-dir outputs/autonomous_shock_r50

# 2) 续训（可选）
& $py -m spherical_blast_pinn.contact_air.cli train `
  --config configs/contact_air/autonomous_r50.yaml `
  --resume outputs/autonomous_shock_r50/last.pt `
  --max-loops 600 `
  --shock-learning-rate 1.0e-3 `
  --output-dir outputs/autonomous_shock_r50

# 3) 无参考轨迹的自主预测
& $py -m spherical_blast_pinn.contact_air.cli predict-autonomous `
  --config configs/contact_air/autonomous_r50.yaml `
  --checkpoint outputs/autonomous_shock_r50/best.pt `
  --case r50_full --t-end 0.001 --n-times 64 --n-zeta 64 `
  --output outputs/autonomous_shock_r50/autonomous_prediction.npz

# 4) 独立评价（参考缓存只用于评价）
& $py -m spherical_blast_pinn.contact_air.cli evaluate-autonomous `
  --config configs/contact_air/autonomous_r50.yaml `
  --prediction outputs/autonomous_shock_r50/autonomous_prediction.npz `
  --reference-cache outputs/fullframes/cache/r50_full.npz `
  --checkpoint outputs/autonomous_shock_r50/best.pt `
  --output outputs/autonomous_shock_r50/autonomous_evaluation.json
```

测试：

```powershell
& $py -m pytest -q
& $py -m pytest -q tests/test_contact_air_autonomous_shock.py
```

---

## 8. 输出字段

`predict-autonomous` 的 `.npz` 至少包含：

```text
times, zeta, radius
contact_radius, contact_speed
shock_radius, shock_speed, shock_mach
density, velocity, pressure, specific_energy
shock_overpressure_pa          # p(zeta=1,t) - p_inf，逐时刻
time_origin_s, time_range_s
trajectory_source = "predicted"
charge_radius_m, scales
initial_positions              # theory / predicted / data(可空)
geometry                        # 最小气层厚度、Rs-R0
prediction_data_scope           # 明确列出未读取的目标数据
training_time_range_s
extrapolation_beyond_training_range
```

注意：`shock_overpressure_pa` 是**某一时刻激波紧后方超压**，不是固定
测点的时程峰值超压；两者不能自动等同。

`evaluate-autonomous` 报告：

```text
geometry                         # 有限性、L>0、Rs>R0
shock_overpressure_pa
rh_residuals                     # rho/u/p 分量
pde_residuals                    # mass/momentum/energy（需 --checkpoint）
shock_reference                  # 位置误差、参考速度来源/局限
contact_reference                # 误差与覆盖率
air_reference                    # 场误差、域内/接触侧/激波侧计数
initial_positions                # theory / predicted / data
```

---

## 9. 本次 R50 验证结果（工程 smoke，不是精度声明）

### 9.1 训练配置的两轮工程比较

没有按测试集调参；下面的比较只用于让三阶段训练可收敛，验证集始终是
固定的 R50 留出帧。

1. `shock_learning_rate=1e-4`、`holdout_fraction=0.25`：100 loops 后
   训练激波数据项下降，但验证晚段 `shock_rmse_Rsep=1.65`，激波分支
   在训练时间范围外明显外推失效。结论：0.25 的纯晚段留出对当前
   表示过远，不是有效的短训练验证。
2. 把激波学习率提高到 `1e-3`：训练数据项下降更快；0.25 留出仍表现为
   外推误差。
3. 把 `holdout_fraction` 改为 0.05（真正的后 5% 留出，训练仍看到
   95% 的衰减），`shock_learning_rate=1e-3`：验证激波误差在 100
   loops 为 0.156 R_sep，300 loops 为 0.041 R_sep，550 loops 为
   0.092 R_sep（验证分数 0.216 最优）。接触面和空气场也随训练改善。
4. 600 loops 时验证分数回升到 0.320，因此 `best.pt` 取 loop 550；
   这是固定验证规则下的早停，不是测试集选择。

最终训练：R50 单算例，600 loops，`best.pt` 在 loop 550。验证集 49 帧：

```text
shock RMSE      0.0916 R_sep  (约 9.8 mm)
shock max abs   0.0942 R_sep  (约 10.0 mm)
air RMSE        0.1105
rho/u/p RMSE    0.229 / 0.088 / 0.0147
contact violation 0.0137 R_sep (14.5 cells)
air coverage    508 / 512
```

自主预测/评价（64×64 网格，0.001 s，63 个参考可比时刻）：

```text
shock RMSE      0.1106 R_sep  (约 11.8 mm)
shock max abs   0.3756 R_sep  (约 40 mm)
air coverage    97.1%
rho/u/p RMSE    0.235 / 0.0956 / 0.0564
RH residuals    0.083 / 0.148 / 0.170
PDE residuals   0.246 / 0.245 / 0.248
contact coverage 0.2% (全时段)     <-- 明显限制
initial Rc0     theory 0.10917, predicted 0.09866
initial Rs0     theory 0.10970, predicted 0.10937, data 0.11445
```

结论：

- 激波分支在留出晚段和整段网格上都能给出毫米到厘米量级的 `R_s` 误差；
- 接触面在全时段仍然明显偏离，验证晚段表现好不能代表全时段；
- RH 与 PDE 残差是工程量级，**没有**收敛到高精度；
- 以上是单算例 smoke，不构成“优于 KB/Henrych”或“已完成未见工况
  泛化验证”的声明。

---

## 10. 已知限制

1. 本次只使用 R50 真实数据；R100 或其他半径、其他装药没有验证。
2. 参数化强制 `D_s > c_inf`。如果真实激波在建模窗口内衰减到声速以下，
   该模式不适用；R50 窗口内参考速度仍为正。
3. 预测时间范围超过训练子集 `t_end` 时，输出会标记
   `extrapolation_beyond_training_range=true`；这不等于已验证外推。
4. 接触面全时段误差仍大；不能用晚段验证分数代表全时段。
5. RH/PDE 残差只说明当前网络的相容程度，不是离散误差估计。
6. 参考速度来自 PCHIP 导数，plateau 时刻速度未定义/为 0，只作诊断，
   不作为训练目标。
7. 旧的条件预测路径仍需要外部测得轨迹；它没有被删除，也没有被伪装成
   自主预测。
8. 旧的受控实验矩阵（supervised/no_pde/full）没有接入三阶段自主模式；
   不要用旧矩阵结果直接当新任务的对照。

---

## 11. 旧模式 + 独立激波分支（2026-12-08 二轮）

用户明确要求：**除激波训练外，空气/接触面完全沿用旧模式；激波训练单独进行，
尽量与旧训练一致并把激波误差降到最低。** 这一轮采用解耦方案：

1. 旧模式原样训练：`joint`、ContactNet 100×6 Chebyshev-30、AirNet 64×10、
   similarity 时间窗、`charge_radius`、`cw=1.0`、`n_contact=683`、
   `n_pde=2048`、`pressure_data_loss=log`、6600 loops、旧 70/15/15 划分。
2. 旧模型权重冻结，单独训练 ShockNet：
   - 同一 R50、同一 70/15/15 训练帧、同一固定时间窗、同一测得 `R_s` 标签；
   - 位置数据 + 软 IC；不改变旧空气/接触权重；
   - 时间特征用 Chebyshev-30（与旧 ContactNet 一致），Mach 积分参数化保留。
3. 推理时把预测 `R_s/D_s` 送入旧 ContactNet/AirNet；旧网络不重新训练。

### 11.1 旧模式复现

全新 6600-loop 旧模式训练（`outputs/audit_old_method/full_air100`）与旧检查点
逐项一致：

```text
contact full   mean 1.166 mm  RMSE 5.548 mm  coverage 14.95%
contact val    mean 3.177 mm  RMSE 7.258 mm
contact test   mean 3.990 mm  RMSE 12.20 mm
air full rho/u/p RMSE 0.02182 / 0.00430 / 0.000741
air val  rho/u/p RMSE 0.02163 / 0.003957 / 0.000741
```

### 11.2 激波分支自动搜索

在旧训练帧上训练、旧验证帧上选择（单位：mm）：

| 变体 | train RMSE | val RMSE | test RMSE | all RMSE |
|---|---:|---:|---:|---:|
| Cheb-30 100×6, lr 3e-3 (3000 步) | 0.710 | 1.752 | 0.314 | 0.913 |
| Cheb-30 100×6, lr 1e-3 | 0.731 | 1.795 | 0.387 | 0.941 |
| Cheb-30 50×5, lr 1e-3 | 0.819 | 2.218 | 0.692 | 1.136 |
| sqrt 100×6, lr 1e-3 | 2.415 | 4.958 | 0.390 | 2.798 |
| Cheb-50 100×6, lr 3e-3 | 0.524 | 2.479 | 2.258 | 1.381 |
| Cheb-50 128×6, lr 3e-3 | 0.559 | 2.680 | 2.834 | 1.593 |
| **Cheb-30 128×6, lr 3e-3 (5000 步)** | **0.518** | **1.239** | **0.500** | **0.677** |

选中 Cheb-30 128×6、lr 3e-3、5000 步。全段 RMSE 0.677 mm，最大 5.72 mm。
另外测试了把 t0 实测激波权重加到 10：Rc0 从 0.10286 回到 0.10670，但全段
激波误差恶化到 1.240 mm、接触 1.238 mm，未采用。

### 11.3 组合结果（旧网络 + 预测激波）

`outputs/old_mode_plus_shock/evaluation.json`：

```text
shock full (64-grid)  RMSE 0.795 mm   max 4.78 mm
contact full          mean 1.167 mm   coverage 13.73%
air coverage          99.91%
air rho/u/p RMSE      0.02136 / 0.00408 / 0.000680
RH rho/u/p            0.0489 / 0.0493 / 0.0657
initial R_s0          predicted 0.10967, theory 0.10970, data 0.11445
```

与旧模式（测得激波）相比，接触面与空气场几乎不变：

```text
contact full: 1.166 → 1.167 mm     (差 0.001 mm)
air rho/u/p : 0.02182/0.00430/0.000741 → 0.02136/0.00408/0.000680
```

结论：这一轮满足“旧模式不动、激波单独训练”的要求。激波全段约 1 mm，
接触面保持旧模型的毫米级；代价是旧的接触/空气网络没有用预测激波重新训练，
预测激波与旧网络的联合 RH/PDE 相容性只是诊断值（PDE mass 残差 0.55），
不是联合优化的结果。

产物：

```text
outputs/audit_old_method/full_air100/last.pt       旧模式 6600-loop
outputs/audit_shock_only_cheb30_128x6_lr3e3.pt    独立 ShockNet（选中）
outputs/old_mode_plus_shock/combined.pt           旧网络 + ShockNet 推理包
outputs/old_mode_plus_shock/prediction.npz
outputs/old_mode_plus_shock/evaluation.json
configs/contact_air/old_mode_plus_shock.yaml
```

命令：

```powershell
$env:PYTHONPATH = "src"
$py = "C:\Users\work\AppData\Local\Programs\Python\Python310\python.exe"

& $py -m spherical_blast_pinn.contact_air.cli predict-autonomous `
  --config configs/contact_air/old_mode_plus_shock.yaml `
  --checkpoint outputs/old_mode_plus_shock/combined.pt `
  --case r50_full --t-end 0.001 --n-times 64 --n-zeta 64 `
  --output outputs/old_mode_plus_shock/prediction.npz

& $py -m spherical_blast_pinn.contact_air.cli evaluate-autonomous `
  --config configs/contact_air/old_mode_plus_shock.yaml `
  --prediction outputs/old_mode_plus_shock/prediction.npz `
  --reference-cache outputs/fullframes/cache/r50_full.npz `
  --checkpoint outputs/old_mode_plus_shock/combined.pt `
  --output outputs/old_mode_plus_shock/evaluation.json
```

注意：`combined.pt` 是**推理包**，不是可续训的三阶段检查点；旧接触/空气权重
没有用预测激波重新训练。

---

## 12. 旧 joint 策略内的统一三损失（2026-12-09 最终方案）

### 12.1 策略

配置：`configs/contact_air/old_mode_integrated_shock.yaml`。

一个 loop 只有一次 backward，三个损失相加：

```text
L = L_air + L_contact + L_shock
  ↓
一次 backward
  ↓
opt_air.step() → opt_contact.step() → opt_shock.step()
```

三个 step 使用同一次 backward 已经算好的梯度；三组参数互不重叠，所以
step 的书写顺序不影响结果。这不是三阶段交替，也不是先冻结旧网络再单独
拟合激波。

`L_air`、`L_contact` 保持旧 joint 的项和权重，但几何使用**预测** `R_s`：

```text
R_s_pred, D_s_pred = ShockNet(t)
L_air     用 R_s_pred.detach()、R_c.detach()
L_contact 用 R_s_pred.detach()
L_shock   用 R_s_pred、AirNet、ContactNet（均不 detach）
```

梯度契约：

```text
θ_air     ← L_air + L_shock
θ_contact ← L_contact + L_shock
θ_shock   ← L_shock
```

- `L_air/L_contact` 对预测 `R_s` detach，是旧规则“空气损失不更新
  ContactNet”的对称做法；空气/接触损失不更新 ShockNet。
- `L_shock` 的 RH/PDE 不 detach AirNet/ContactNet；激波损失反过来训练
  空气和接触网络。
- `R_c` 在 `L_air` 内 detach，和旧 joint 配方一致。
- 测得的 `R_s` 只作 `L_shock` 的位置标签和验证/评价参考；训练几何使用
  预测值。

`L_shock` 仍由四项组成：

```text
L_shock = w_ic L_IC + λ_data w_data L_data
        + w_rh L_RH + λ_pde w_pde L_PDE
```

默认四个权重都是 1.0，`λ_data/λ_pde` 沿用旧 0.9→0.3 调度。

边界 IC：joint 路径默认 `air_ic_weight=contact_ic_weight=0`（旧配方）。
contact IC 的目标是理论 `R_c0`；常数强权重会把全局 Chebyshev 时间基
整体抬高，拖累中段接触，因此选中配置让 contact-IC 权重前 2000 loops
为 1.0、2000–4000 loops 线性降到 0.1，之后保持 0.1
（`contact_ic_decay_start/end/floor`）。air IC 保持 0：模型 t0 的分离
空气层不是均匀状态，强 air IC 会明显拉坏 p，空气初始行已由数据项约束。

### 12.2 结果（6600 loops，R50）

#### 12.2.1 最终选中：contact-IC decay

配置：`configs/contact_air/old_mode_integrated_shock_contact_icdecay.yaml`
（contact-IC 权重前 2000 loops 为 `1.0`，2000–4000 loops 线性衰减到
`0.1`，之后保持 `0.1`；`air_ic_weight=0`）。
检查点：`outputs/old_mode_integrated_shock_contact_icdecay/run_6600/last.pt`。

自主预测/评价（`predict-autonomous` + `evaluate-autonomous`，64×64 网格，
全部使用预测 `R_s`）：

```text
shock full RMSE        1.189 mm      max 4.70 mm
shock train/val/test   1.026 / 1.174 / 1.050 mm
contact full mean      1.205 mm      coverage 4.98%
contact train          0.465 mm      RMSE 0.822 mm
contact val            2.760 mm      RMSE 6.048 mm
contact test           3.269 mm      RMSE 9.517 mm
air coverage           99.73%
air rho/u/p RMSE       0.02109 / 0.00490 / 0.001107
RH rho/u/p             0.00596 / 0.01559 / 0.01326
PDE mass/mom/energy    0.16021 / 0.07102 / 0.03769
R_s0 predicted        0.109745 m    theory 0.109701, data 0.11445
R_c0 predicted        0.103450 m    theory 0.109169（差 5.72 mm）
min air layer          6.30 mm
```

选择理由：decay 的接触全段 `1.21 mm` 与旧模式 `1.17 mm` 基本持平，
激波 `1.19 mm`，并且 contact IC 确实参与训练，`R_c0` 从无 IC 的差
`9.9 mm` 改善到差 `5.7 mm`。常数权重 `1.0` 能把 `R_c0` 修到差
`1.1 mm`，但接触和激波都退化到约 `1.45 mm`；无 IC 版本接触/激波最好，
但 `R_c0` 仍差 `9.9 mm`。如果 `R_c0` 必须压到 2 mm 以内，应改用
`configs/contact_air/old_mode_integrated_shock_contact_ic.yaml`（常数
权重 1.0），代价是接触/激波约 `1.45 mm`。

#### 12.2.2 三个候选的同口径对比

```text
                         no-IC        contact-IC 1.0   decay (selected)
contact full mean        0.941 mm     1.465 mm         1.205 mm
contact coverage         10.68%       4.68%            4.98%
shock full RMSE          0.881 mm     1.430 mm         1.189 mm
shock max                4.78 mm      5.28 mm          4.70 mm
air rho/u/p              0.01742/     0.02230/         0.02109/
                         0.00462/     0.00556/         0.00490/
                         0.000941     0.000852         0.001107
R_c0 vs theory           -9.88 mm     -1.09 mm         -5.72 mm
min(R_s-R_c)             10.37 mm     1.78 mm          6.30 mm
RH rho/u/p               0.00621/     0.00785/         0.00596/
                         0.01013/     0.00440/         0.01559/
                         0.01291      0.00587          0.01326
PDE mass/mom/energy      0.0755/      0.1405/          0.1602/
                         0.0689/      0.0654/          0.0710/
                         0.00873      0.04166          0.03769
```

分块接触/激波（固定的 train/val/test 接触帧，直接对网络求值，预测几何）：

```text
                   no-IC                    contact-IC 1.0           decay
contact train      0.290 / RMSE 0.740      0.880 / 1.099            0.465 / 0.822
contact val        2.454 / RMSE 5.341      3.474 / 7.011            2.760 / 6.048
contact test       2.961 / RMSE 8.497      3.459 / 8.378            3.269 / 9.517
shock train        0.703                    1.367                    1.026
shock val          0.985                    1.839                    1.174
shock test         0.641                    1.216                    1.050
```

IC 调参记录：

- 常数 `contact_ic_weight=1.0`：R_c0 差 `1.09 mm`，但接触 `1.465 mm`、
  激波 `1.430 mm`，且 `min(R_s-R_c)` 只有 `1.78 mm`。
- 常数 `0.5`：2200-loop 中点接触 `3.02 mm`、激波 `3.89 mm`、
  R_c0 差 `3.5 mm`，没有解决常数权重的接触畸变，2300-loop 后停止。
- decay：前 2000 loops 全强，2200/2500-loop 时 R_c0 已到差 `2.4 mm`；
  衰减后接触/激波恢复，最终接触 `1.205 mm`、激波 `1.189 mm`，
  但 `R_c0` 在最后 1100 loops 回落到差 `5.72 mm`。
- 物理上，理论 `R_c0=0.109169 m` 比重测接触区间
  `[0.1072, 0.1073] m` 高约 `1.9 mm`；接触网使用全局 Chebyshev 时间基，
  常数 IC 会把整条 R_c 曲线抬高，导致中段接触误差增大。decay 是对这个
  冲突的折中，不是把 R_c0 硬压到理论值的方案。

验证选模说明：验证已经使用预测 `R_s`（`validation_report.json` 的
`task_statement` 为 autonomous），并把 `shock_rmse_Rsep` 计入选择分数。
但预测激波在验证集上覆盖约 `99.3–99.7%` 的空气点，达不到
`min_air_field_coverage=1.0` 的硬门限，因此三个候选都没有 `best.pt`，
最终报告的是 `last.pt`，不是“验证最优”模型。

#### 12.2.3 无 IC accuracy baseline（原选中模型）

配置：`configs/contact_air/old_mode_integrated_shock_data.yaml`
（`n_data=1024`；基线 `run_final` 用 512）。
检查点：`outputs/old_mode_integrated_shock_data/run_6600/last.pt`。

自主预测/评价（64×64 网格）：

```text
shock full RMSE        0.881 mm      max 4.78 mm
contact full mean      0.941 mm      coverage 10.68%
air coverage           99.82%
air rho/u/p RMSE       0.01742 / 0.00462 / 0.000940
RH rho/u/p             0.00621 / 0.01013 / 0.01291
PDE mass/mom/energy    0.07547 / 0.06894 / 0.00873
R_s0 predicted        0.109667 m    theory 0.109701, data 0.11445
R_c0 predicted        0.099294 m    theory 0.109169（差 9.88 mm）
min air layer          10.37 mm
```

与旧模式/解耦组合对比（历史结果，评价条件不完全相同）：

```text
                         old measured   decoupled+shock   unified no-IC
contact full mean        1.166 mm       1.167 mm          0.941 mm
contact val mean         3.177 mm       3.018 mm          2.171 mm
contact test mean        3.990 mm       3.129 mm          2.382 mm
shock full RMSE          —              0.795 mm          0.881 mm
air rho/u/p              0.02182/       0.02136/          0.01742/
                         0.00430/       0.00408/          0.00462/
                         0.000741       0.000680          0.000940
```

无 IC baseline 的结论：接触面全段 `0.941 mm` 优于旧模式 `1.166 mm`，
激波 `0.881 mm` 在 1 mm 内，空气 rho/u 优于旧模式，p 略差；RH/PDE
相容性明显优于解耦组合。它的唯一明显缺陷是 `R_c0` 差理论 `9.88 mm`，
因为 joint 路径没有 contact-IC 项。

元数据注意：`ShockNet.describe()` 的 `depth` 使用包含输出层的 Linear 计数
（配置 `depth: 6` 会记为 7）；`time_scale_rule` 仍写 `case.time_scale`，
但 similarity + 固定窗口模式下实际归一化以 `config.time_input_window_s`
（identity 的 `time_input.window_s`）为准。加载/复现时不要只看 describe 的
这两个字段。
