# 单半径 R50：ContactNet + AirNet 完整设计（从头到尾）

本文记录当前配置的**单半径 R50** 方案：只用 R50 数据训练。
对应代码在 `src/spherical_blast_pinn/contact_air/`。

这不是旧的交替训练版本。当前版本的关键约定是：

```text
τ* = (t - μ_train) / σ_train
R_c = R0 + (R_s - R0) * sigmoid(raw)
联合训练使用两条独立的残差求导路径，两次反传完成后再更新两个网络
接触网络的梯度来自区间监督、独立位置初值和接触分支的 PDE 残差
空气初值由前置模块提供，按均匀近似单独计算损失
单半径 R50，按连续时间块划分训练、验证和测试集
```

---

## 0. 一句话概括

用 LS-DYNA ALE1D 的 R50 球对称算例，提取接触面区间 `[R_c,low, R_c,up]`、
外激波 `R_s(t)` 和空气场 `(rho,u,p)`；用前置解给出 `t0, Rc0, R_sep` 和
物理残差参考尺度，流场统计量来自训练观测。用 ContactNet 预测 `R_c(t)`，用 AirNet 在移动坐标
`ζ=(r-R_c)/(R_s-R_c)` 上预测空气场；用球对称 Euler 残差、接触界面条件、
有限马赫 RH 激波条件、空气数据、接触区间数据及两个网络各自的初值联合训练。`R_s(t)` 和 `D_s(t)`
始终是数据，不是网络输出。

---

## 1. 数据生成

### 1.1 LS-DYNA 算例

- 一维球对称 ALE1D，TNT 在空气中爆炸。
- 使用 R50 算例（装药半径 0.05 m）。
- 50,000 个 ALE 单元，外边界 100 R0（5 m），单元宽
  `Δr = R0/500 = 1.0e-4 m`。
- 本轮数据使用二阶格式 `METH=2`（strict van Leer）和时间步安全系数
  `TSSFAC=0.2`，用于消除旧数据在接触面附近的数值抹平。
- 材料卡来自 `G:/50-500/50/R50_meth2_tssfac02.k`，`material_source_verified=true`；
  所有半径共用同一 JWL/爆轰/空气参数，只缩放几何。
- 每个算例输出 1002 个 d3plot state。

### 1.2 d3plot 导入

`scripts/import_lsdyna_d3plot_1d.py` 读取 d3plot 第一个体积平均 ALE 层：

```text
axial stress      -> 体积平均压力 p
rs-shear          -> 体积平均密度 rho
tr-shear          -> 压缩比
plastic strain    -> 单位体积内能
axial strain      -> 体积分数加权 ALE group ID
alpha_air         = gid - 1
alpha_product     = 2 - gid
单元速度           = 梁单元两节点 x 速度平均
单元边界           = 该 state 的节点坐标
```

导出为标准一维 npz：

```text
frame_times, frame_offsets, cells_per_frame
r_left, r_right, radius
alpha_product, alpha_air
rho, u, p
valid_density, valid_velocity, valid_pressure
```

压力是绝对压力；超压只在后处理中形成，不进入 EOS/PDE/RH。

### 1.3 接触区间标签

`contact_air/one_d.py` 对每一帧按以下规则定位接触带：

1. `alpha_product >= 0.95` 的单元是纯产物；
2. `alpha_air >= 0.95` 的单元是纯空气；
3. 其余是混合单元；
4. 只取与中央产物区外缘相连的连续混合段；
5. `low` = 第一个混合单元的 `r_left`；
6. `up` = 最后一个混合单元的 `r_right`；
7. 没有混合单元时，`low = up` = 最后一个纯产物单元与第一个纯空气单元的共享边界；
8. 几何必须连续；出现 gap/overlap 整帧无效。

因此标签是**实际单元边界包住的区间**，不是 `alpha=0.5` 等值面，也不是区间
中点。当前 ALE 界面很锐，绝大多数帧的区间宽度正好是 0 或 1 个单元。

R50 在 `t0` 的第一帧（事件帧 19）：

```text
[R_c,low, R_c,up] = [0.1072, 0.1073] m
R_s(t0)          = 0.11445 m
```

### 1.4 激波识别

`R_s(t)` 是每一帧原始径向压力剖面的**最外层显著正 `-dp/dr` 峰**：

- 只在有效、几何连续的空气单元上找；
- `relative_prominence = 8`；
- 最小压力跳变 `1.0e-3`；
- 至少离接触面 1 个单元；
- 不加平滑；
- 只保留连续、非下降的段；平台记录但不当作可用的 `D_s`；
- 回归段不修、不补、不外推。

`R_s(t)` 用 PCHIP 插值，`D_s(t)` 用 PCHIP 的解析导数。torch 路径直接在
计算图中求值，保证乘积法则里的 `dR_s/dt` 正确。

### 1.5 空气观测

对每个有效帧，在 `contact_up <= r <= R_s` 内取纯空气单元：

- 位置资格只看空气体积分数；
- 密度、速度、压力各有独立 `valid_*` 掩码；
- 观测存**物理半径和物理时间**，不存 `ζ`；
- 训练时用当前预测的 `R_c` 重新算
  `ζ = (r - R_c(pred)) / (R_s - R_c(pred))`；
- `ζ` 不在 `[0,1]` 的点计数后排除，不 clamp。

R50 缓存中共有 2,504,713 个观测点；在 `[t0,t_end]` 和预测域内的有效点
2,503,964 个。

### 1.6 事件对齐

原始 d3plot 时间和模型时间不是同一个绝对时钟。对齐规则是：

```text
t_model = t0 + (t_raw - t_event_raw)
```

`t_event_raw` 是满足以下条件的第一帧，且不早于理论分离时间 `t_sep`：

- 接触区间可定位；
- 外激波可识别；
- 接触面和激波之间至少有一个连续纯空气单元。

R50 的结果：

```text
event_frame      = 19
t_event_raw      = 1.899910688996108e-05 s
t0               = 1.891385486802314e-05 s
offset           = -8.525202193794264e-08 s
```

事件帧映射到模型时间 `t0`。这只是时间平移，不声称 d3plot 的绝对时钟等于
前置解时钟。

---

## 2. 前置解

`contact_air/precursor.py` 从 JWL、爆轰和空气参数计算分离状态、`t0` 和
初始几何。全部为 SI。

### 2.1 CJ 状态

```text
V_cj = rho_TNT / rho_CJ
u_cj = D_CJ * (1 - rho_TNT / rho_CJ)
```

JWL：

```text
p(V) = A exp(-R1 V) + B exp(-R2 V) + C / V^(1+omega)
```

`C` 未给定时，由 `p(V_cj)=p_CJ` 闭合：

```text
C = (p_CJ - A exp(-R1 V_cj) - B exp(-R2 V_cj)) * V_cj^(1+omega)
```

### 2.2 等熵释放与空气 Hugoniot 匹配

沿 JWL 释放等熵线积分声速：

```text
u_c(V) = u_cj + ∫_{V_cj}^{V} c(η)/η dη
```

空气 Hugoniot（当前 `strong` 模型）：

```text
D_s = sqrt((gamma+1) p / (2 rho_inf))
u_a = sqrt(2 p / ((gamma+1) rho_inf))
rho_a = rho_inf (gamma+1)/(gamma-1)
e_a = p / ((gamma-1) rho_a)
```

求根：

```text
u_c(V_sep) = u_a_sep(V_sep)
```

### 2.3 分离半径、时间和初始几何

```text
R_sep = R0 * V_sep^(1/3)
t_sep = t_cj + ∫_{R_cj}^{R_sep} 1/u_c(r) dr
epsilon = R_sep / [200 * (D_s_sep - u_c_sep)]
t0 = t_sep + epsilon
Rc0 = R_sep + u_c_sep * epsilon
Rs0 = R_sep + D_s_sep * epsilon
```

`epsilon` 的 200 是配置选择，不是实验验证常数。它的作用是把初始时刻放在
分离之后一个很薄的时间层，避免从奇异的分离点直接开始。

R50 数值：

```text
V_cj        = 0.7409090909
V_sep       = 9.6652993991
C           = 1.3522530832e9
u_cj        = 1795.5 m/s
c_cj        = 5073.6152 m/s
p_cj        = 2.1e10 Pa
p_sep       = 7.1225390215e7 Pa
u_c_sep     = 6960.7935183 m/s
u_a_sep     = 6960.7935183 m/s
rho_a_sep   = 7.35 kg/m^3
e_a_sep     = 2.4226323202e7 J/kg
D_s_sep     = 8352.9522220 m/s
R_cj        = 0.0452437206 m
R_sep       = 0.1065062535 m
t_cj        = 6.5286754178e-6 s
t_sep       = 1.8531332914e-5 s
epsilon     = 3.8252195404e-7 s
t0          = 1.8913854868e-5 s
Rc0         = 0.1091689099 m
Rs0         = 0.1097014411 m
```

数据在 `t0` 的激波半径是 `R_s(t0)=0.11445 m`，与理论 `Rs0` 不完全相同；
这个差异只报告，不强行抹平。

### 2.4 物理参考尺度

```text
rho_scale    = rho_a_sep      = 7.35 kg/m^3
u_scale      = u_a_sep        = 6960.7935 m/s
p_scale      = p_a_sep        = 7.1225390215e7 Pa
e_scale      = e_a_sep        = 2.4226323202e7 J/kg
length_scale = R_sep          = 0.1065062535 m
time_scale   = R_sep/u_a_sep  = 1.5300878162e-5 s
```

这些尺度用于物理约束和误差报告。主配置的流场输出使用第 5.2 节的训练统计量。

---

## 3. 单半径数据集

```text
case_id      : r50_full
role         : train
R0           : 0.05 m
cache        : outputs/fullframes/cache/r50_full.npz
t0           : 1.8913854868e-5 s
t_end        : 9.9992645811e-4 s
window       : t_end - t0 = 9.8101260324e-4 s
cell width   : 1.0e-4 m
contact frames in [t0,t_end] : 983
air observations             : 2,504,713
```

### 3.1 固定训练、验证和测试集

主配置启用 `experiments.split_on_train`。`train` 复用受控实验入口，在
`split/split_manifest.npz` 保存划分。先按时间顺序将有效帧每 10 帧分为一块，
再在早、中、晚三个时间段内用固定种子分配整块。首块进入训练集。空气标签
和接触标签按相同的帧归属分配。按 983 个候选帧计算，分配结果如下。

| 集合 | 目标占比 | 时间块 | 帧数 | 用途 |
|---|---:|---:|---:|---|
| 训练 | 70% | 69 | 683 | 更新网络参数 |
| 验证 | 15% | 15 | 150 | 固定验证点上选择模型 |
| 测试 | 15% | 15 | 150 | 训练结束后独立评价 |

整块分配会造成取整差异，实际数量以清单为准。`holdout_fraction: 0` 禁止
再次从训练集尾部切出验证帧。普通 `train` 使用全部候选训练标签；100%、
50%、10% 的分母均为训练集中的候选空气标签。各档共享接触训练标签、
固定验证点和固定测试点。主入口不自动启动另外两档训练。

这是已知激波轨迹条件下的同工况重构。给定轨迹、时间范围和方程配点
仍覆盖完整时段，验证和测试集的流场与接触标签不进入参数更新。

---

## 4. 时间输入

主配置采用 `networks.time_input: zscore`。ContactNet 和 AirNet 共用同一时间输入。

```text
τ* = (t - μ_train) / σ_train
μ_train = mean(t_i)
σ_train = sqrt(mean((t_i - μ_train)^2))
```

`trainer.py` 在划分完成后，从训练子集的有效接触面帧取出时间，每帧等权，
使用总体标准差（`ddof=0`）。空间观测点数、空气标签预算和每批随机采样
均不改变统计量。验证、测试和预测直接复用训练值。两个网络都将
`time_stats` 随参数保存，续训时核对其与训练集的一致性。
`run_metadata.json` 的 `time_statistics` 记录均值和标准差（秒）、帧数和自由度修正。
旧时间输入的检查点不能用于本配置续训。

标准化时间可为负，也可大于 1。空间坐标 ζ 仍在 [0,1] 内。
时间窗口、缺测区间和诊断分段仍使用原有定义。
`models.py` 的 `scaled_time` 在计算图内执行变换，保留以秒为单位的自变量，
自动求导会包含 `dτ*/dt = 1/σ_train`。

---

## 5. 网络结构

### 5.1 ContactNet

主配置使用 `time_features: linear`。ContactNet 将单个标准化时间
`τ*` 直接输入 6 个隐藏层、每层 100 个神经元的全连接网络。隐藏层使用
`tanh`，计算精度为 `float64`。这里的 `linear` 只描述输入特征的变换。
网络仍然可以拟合非线性曲线。

这次去掉了 30 阶 Chebyshev 展开、相应的线性旁路和特征展开前的时间截断。
旧配置使用两条路径时有 53,732 个参数。早期试验曾记录普通 MLP 的接触误差
在 5 至 7 个单元附近停滞，加入多项式特征和旁路后约为 1 个单元。
这些记录来自旧版训练，不能归因于单一改动，也不能代表当前划分上的表现。

输出：

```text
s      = sigmoid(raw)
R_c    = R0 + (R_s(t) - R0) * s
R_c_dot = D_s(t) * s + (R_s(t) - R0) * s * (1-s) * d(raw)/dt
```

这是 `bounded_rs` 形式：

- 下界是 `R0`，对应论文里的装药半径下界；
- 上界是数据激波 `R_s(t)`，保证 `L=R_s-R_c>0`；
- 输出由平滑映射得到。Sigmoid 接近两端时梯度会变小。
- 速度用完整乘积法则，`D_s` 和 `d(raw)/dt` 都进入。

产物压力由 JWL 闭合：

```text
V   = V_sep * (R_c / R_sep)^3
p_c = A exp(-R1 V) + B exp(-R2 V) + C / V^(1+omega)
```

`V` 是无量纲相对体积，不与质量比容 `1/rho` 混用。

这里的 `V` 由质量守恒和球对称得到（产物均匀充满 `r < R_c`），`p_c` 沿 JWL
等熵线取值。均匀状态与等熵释放都是模型假设：产物区的粘性、热传导、混合和
内部激波不解析。

参数量：

```text
MLP: 1*100+100 + 5*(100*100+100) + 100+1 = 50,801
```

### 5.2 AirNet

输入：

```text
[ζ, τ*]
```

- `ζ = (r - R_c)/(R_s - R_c) ∈ [0,1]`；
- 10 个隐藏层 × 64 神经元，`tanh`，`float64`；
- 三个输出头：`rho_raw, u_raw, p_raw`。

主配置使用 `networks.air.field_normalization: zscore`，按水下论文式（3.14）
对密度、速度、压力分别标准化。对每个变量 q，定义

```text
q* = (q - μ_q) / σ_q
q  = μ_q + σ_q q*
```

每个变量只统计当前训练池中有效的观测点，每点等权，使用总体标准差
（`ddof=0`）。训练池已经过划分和标签比例或缺测区间筛选。当前初值来自
前置模块，因此不纳入首帧观测。统计量在训练开始前确定，不随模型预测的
域内点、采样批次或训练轮次变化。不同标签比例独立统计。
若某个变量缺少足够的有效观测或标准差为零，训练会明确报错。

本项目保留密度和压力的正值约束。在标准化坐标中，正物理值对应
`q* > -μ_q / σ_q`，允许低于均值的负标准分。令 `a = μ_q / σ_q`，
按以下方式处理各输出头。

```text
q* = softplus(raw + inverse_softplus(a)) - a     (q = rho, p)
u* = u_raw
e  = p / ((gamma_a - 1) * rho)
```

原始输出为零时还原为训练均值。代码合并了密度和压力反变换中相互抵消的
均值项。两条计算路径使用相同的反标准化，物理约束使用恢复单位后的变量。
此处的正值约束和训练池统计规则是本项目的实现选择。

`run_metadata.json` 的 `field_statistics` 记录每个变量的均值、标准差和有效点数。
这些数量覆盖用于统计的训练池，`label_access.json` 的访问计数仅指训练批次采样。
AirNet 将统计量存入检查点的 `field_stats`。验证、测试、预测复用训练统计量，
续训会核对训练池统计量。旧版物理尺度输出的检查点不能直接用于本配置。

参数量：

```text
2*64+64 + 9*(64*64+64) + 3*(64+1) = 37,827
```

---

## 6. 坐标映射与 PDE

### 6.1 移动域

```text
L      = R_s - R_c
L_dot  = D_s - R_c_dot
r      = R_c + ζ L
v_g    = R_c_dot + ζ L_dot
```

`ζ=0` 是接触面，`ζ=1` 是激波内侧。

### 6.2 球对称 Euler 方程

```text
mass:     rho_t + (rho u)_r + 2 rho u / r = 0
momentum: (rho u)_t + (rho u^2 + p)_r + 2 rho u^2 / r = 0
energy:   E_t + (u(E+p))_r + 2 u(E+p)/r = 0
E = p/(gamma-1) + 0.5 rho u^2
```

映射到 `(ζ,t)` 后，代码组装的残差是：

```text
mass:
  rho_t + [(rho u)_ζ - v_g rho_ζ]/L + 2 rho u/r

momentum:
  (rho u)_t + [(rho u^2 + p)_ζ - v_g (rho u)_ζ]/L
            + 2 rho u^2/r

energy:
  E_t + [(u(E+p))_ζ - v_g E_ζ]/L + 2 u(E+p)/r
```

PDE 损失按三个残差分别归一化：

```text
mass_scale     = rho_scale / T_star
momentum_scale = rho_scale * u_scale / T_star
energy_scale   = E_scale / T_star
T_star         = R_sep / u_a_sep
```

```text
L_pde = mean((mass/mass_scale)^2)
      + mean((momentum/momentum_scale)^2)
      + mean((energy/energy_scale)^2)
```

---

## 7. 损失函数

### 7.1 联合总损失

当前 `training_mode=joint`，两条路径各反传一次。下式的总和用于日志汇总。

```text
L_total = L_flow + L_contact
```

其中：

```text
L_flow = λ_pde * L_pde_air
       + λ_data * L_air_data
       + L_air_ic
       + L_interface
       + L_RH
```

```text
L_contact = w_c * L_interval + L_contact_ic + λ_pde * L_pde_contact
L_contact_ic = ((R_c(t0) - Rc0) / R0)^2
L_interval = mean_i [
    (ReLU(low_i - R_c,i)/R0)^2
  + (ReLU(R_c,i - up_i)/R0)^2
]
```

当前：

```text
w_c = contact_data_weight = 1.0
contact_normalization = charge_radius (R0)
contact_ic_normalization = charge_radius (R0)
loss_shape = quadratic
beta = 1.0
```

`r50_joint.yaml` 启用 `training.joint_contact_physics: true`。每个算例单独在
`t0` 求一次接触位置，用已有的 `contact_ic_loss` 和前置模块给出的 `Rc0` 计算
初值损失，系数为 1。该项独立于首帧区间标签和空气观测。区间权重只作用于
`L_interval`。

参照 Xing 等[预印本](https://arxiv.org/abs/2508.07633)的图 4 和式（3.9），
主配置采用 `joint_pde_paths: separate`。两个分支共用配点和前向计算结果，
各自构建残差。空气分支固定接触几何，接触分支固定空气场及其导数。
这两处 `detach` 保留数值并阻断跨网络的梯度。界面相容项只更新 AirNet。
两次反传、随后一起更新是本项目的实现选择，原文没有说明反传调用次数。

`air_parts` 和 `contact_parts` 分别记录各自的残差。相同配点与权重下，
两个残差数值相同，各自只对一个网络求导。此时每个网络的梯度可与旧共享
写法相同。日志 `total_loss` 是两个目标的和，含两份残差数值，不能直接与
旧版总损失比较。比较收敛性可分别看两个网络的分项、验证误差与覆盖率。
`no_pde` 关闭两条方程路径，`data_only` 不使用方程和初值项。

#### 空气初值来源

单半径主配置设置 `training.joint_air_ic_source: precursor`。前置模块计算
一组空气分离态标量。训练时沿用 `air_ic_loss` 的均匀近似，将这组数值作为
初始时刻各内部采样位置的共同目标。前置模块没有逐点求解随位置变化的
初始剖面。此近似和仿真首帧可能存在偏差。

`L_air_ic` 是密度、速度和压力各自归一化均方误差之和，系数为 1。
它只更新 AirNet，独立于空气观测项的权重和接触面位置初值。
训练记录中的 `air_ic_active` 表示实际是否启用，`air_parts.ic` 记录数值，
`counts["air.ic"]` 记录采样点数。`data_only` 禁用该损失。

旧版联合训练配置省略该选项时使用 `observations`，将首帧观测并入数据项。
不同初值来源的检查点不能混合续训。交替训练的行为保持原样。

### 7.2 损失权重的余弦调度

主配置中 `lambda_data` 乘空气观测损失，`lambda_pde` 分别乘两个分支的方程残差。
接触区间损失有独立系数，两个初值项也不参与这组调度。Adam 学习率单独设置。

```text
progress = min(max(loop / n_schedule, 0), 1)
lambda_data = 0.3 + 0.3 * (1 + cos(pi * progress))
lambda_pde  = 1 - lambda_data
```

起点：

```text
lambda_data = 0.9, lambda_pde = 0.1
```

终点：

```text
lambda_data = 0.3, lambda_pde = 0.7
```

`n_schedule=3300`。前 3300 圈走完 schedule；从 3300 resume 到 6600 时，
`progress` 已经饱和，所以后 3300 圈固定为 `lambda_pde=0.7, lambda_data=0.3`。
这不是把 `n_schedule` 改成 6600；两者是不同的实验。

### 7.3 界面条件

在 `ζ=0`：

```text
u_air(R_c,t) = R_c_dot(t)
p_air(R_c,t) = p_c(R_c)
```

```text
L_interface = mean(((u_air - R_c_dot)/u_scale)^2)
            + mean(((p_air - p_c)/p_scale)^2)
```

### 7.4 激波条件

在 `ζ=1` 使用有限马赫 RH 后激波状态：

```text
c_inf = sqrt(gamma_a p_inf / rho_inf)
M     = D_s / c_inf
```

必须 `M>1`；否则硬失败，不截断。

```text
rho_rh = rho_inf (gamma+1) M^2 / ((gamma-1) M^2 + 2)
u_rh   = 2 c_inf/(gamma+1) * (M^2-1)/M
p_rh   = p_inf (2 gamma M^2 - (gamma-1))/(gamma+1)
```

```text
L_RH = mean(((rho_air - rho_rh)/rho_scale)^2)
     + mean(((u_air - u_rh)/u_scale)^2)
     + mean(((p_air - p_rh)/p_scale)^2)
```

右边界只采样 `D_s > c_inf` 的时间；不会把亚声速或外推激波静默用作边界。

### 7.5 空气数据损失

空气观测的坐标用**当前预测的接触面**重算：

```text
ζ = (r - R_c(pred)) / (R_s - R_c(pred))
```

- `R_c(pred)` 在空气数据项里被 detach，作为固定几何；
- 只用 `0<=ζ<=1` 的点；
- 域外点计数后排除，不 clamp；
- 整批都在域外则硬失败。

损失：

```text
rho: mean_valid(((rho-rho_data)/σ_rho)^2)
u:   mean_valid(((u-u_data)/σ_u)^2)
p:   mean_valid(((p-p_data)/σ_p)^2)
```

预测值和观测值采用同一组训练统计量，二者相减时均值抵消。
主配置显式设置 `training.pressure_data_loss: linear`。压力和另外两个变量
一样按各自的训练标准差缩放残差，再计算有效观测点的均方误差。
压力观测项不取对数，也不应用旧对数损失的截断下限。网络仍输出正的绝对压力。
初值、方程残差和评价指标的定义保持不变。

旧版采用固定物理尺度时，曾记录晚期压力偏低而线性损失仍很小的现象。
本次使用训练标准差，尚无正式训练结果。此前对数损失的结果不能代表当前配置。
新实验使用单独的输出目录，续训要求检查点和当前配置的压力损失类型一致。

### 7.6 接触损失

```text
d_i = max(low_i - R_c,i, 0) + max(R_c,i - up_i, 0)
L_interval = mean_i (d_i / R0)^2
```

区间内为零，区间外才有惩罚。主配置用原始半径 `R0` 作为两项位置误差的
共同参考长度。这个选择使同样大小的位置偏差在平方前采用相同尺度。
`R0` 也是输出映射的下界，`Rc0` 是 `t0` 时刻的理论位置目标。
网络输出映射和评价指标不变。训练日志里的 `contact_data_cells_rmse`
以单元宽度计，仅用于诊断。

旧配置省略 `contact_ic_normalization` 时，初值误差仍默认除以 `R_sep`。
相同的初值位置偏差在新配置下的损失为原值的 `(R_sep/R0)^2` 倍。
切换尺度后应在新目录从头训练。续训时会检查两个归一化设置是否与检查点一致。

---

## 8. 采样

单 case 每个 loop 的预算：

```text
n_pde     = 2048
n_ic      = 64
n_right   = 512
n_data    = 512
n_contact = 983
```

具体含义：

- **PDE**：`t` 在 `[t0,t_end]` 均匀，`ζ` 在 `[1e-4, 1-1e-4]` 均匀；
- **右边界**：只接受 `D_s>c_inf` 的时间，最多重抽 8 次；
- **空气数据**从 `t > t0` 的观测中先抽帧再抽单元，每步抽 512 点。
- **空气初值**在 `t = t0` 采 64 个内部位置，单独计算理论初值损失。普通
  空气观测池排除首帧，也不再额外追加首帧观测。接触标签和给定轨迹仍保留。
- **接触**：`n_contact=983` 为抽样上限，只从训练帧中抽取，包含窗口内首帧。

等权：每帧是采样单元，抽中的点和标签权重相同；没有 `τ` 单元权重，没有
早/晚帧加权，同一帧抽两次就是两个独立点。

---

## 9. 优化与训练流程

```text
dtype          : float64
optimizer      : Adam, ContactNet 和 AirNet 各一个
learning rate  : 1e-4 (both)
gradient_clip  : 0
seed           : 20261110
loops          : 6600 total
n_schedule     : 3300
log_every      : 50
checkpoint_every: 100
validate_every : 100
```

每轮在同一组参数和配点上完成以下步骤。

1. 计算两个网络的输出及所需输入导数。
2. 空气分支对接触量截断梯度，用空气损失反传。
3. 接触分支对空气量及其导数截断梯度，用接触损失反传。
4. 检查两侧梯度后更新两个 Adam 优化器。

新结果写入 `outputs/r50_joint_r0_losses`。每 100 轮使用固定验证集评价；
仅当满足覆盖率要求且分数改进时保存 `best.pt`。`last.pt` 用于续训。
恢复时核对划分清单、训练配置、数据及检查点身份，旧版全数据训练
的权重不能用于这组独立评价。使用 30 维时间特征的检查点与当前输入层不兼容。

训练分两段：

```text
第一段：0 -> 3300，从零开始，n_schedule=3300
第二段：3300 -> 6600，从 last_3300.pt resume
```

resume 恢复网络、Adam 状态、RNG、history 和 case signature；`n_schedule`
仍是 3300，所以第二段固定使用 schedule 终点权重。

两段的实际命令：

```bash
# 第一段：0 -> 3300
PYTHONPATH=src python -m spherical_blast_pinn.contact_air.cli train \
  --config configs/contact_air/r50_joint.yaml --cases all

# 保存 3300 快照（保留该阶段末尾状态）
cp outputs/r50_joint_r0_losses/last.pt outputs/r50_joint_r0_losses/last_3300.pt

# 第二段：3300 -> 6600；resume 的目标是绝对总轮数
PYTHONPATH=src python -m spherical_blast_pinn.contact_air.cli train \
  --config configs/contact_air/r50_joint.yaml --cases all \
  --resume outputs/r50_joint_r0_losses/last_3300.pt --max-loops 6600
```

`training.loops` 记录总计划 6600 轮。`first_stage_loops` 设置首次暂停位置，
默认 3300 轮；续训默认完成总计划。`--max-loops` 指定本次停止的绝对轮数。
暂停期间状态为 `paused`，不会自动评价测试集。

---

## 10. 预测与评估

正式训练结束并确定选模规则后，用 `evaluate-split` 对固定测试点单独评价。
默认协议使用通过验证筛选的 `best.pt`。没有满足门槛的模型时应报告这一情况。
固定预算协议是另一项独立评价，不能混用两类报告。以下网格预测和通用
`evaluate` 仅作整场可视化和诊断，不能代替独立测试。

### 10.1 预测

`predict` 生成：

```text
times  = linspace(t0, t_end, n_t)
zeta   = linspace(0, 1, n_z)
```

历史整场诊断使用 `983 × 64` 网格。输出包括：

```text
radius, contact_radius, contact_speed
shock_radius, shock_speed
density, velocity, pressure, specific_energy
```

### 10.2 空气误差

`evaluate` 把每个观测点用预测的 `R_c` 映射到 `ζ`，再在预测网格上插值：

```text
rho_rmse = sqrt(mean(((rho_pred-rho_data)/rho_scale)^2))
u_rmse   = sqrt(mean(((u_pred-u_data)/u_scale)^2))
p_rmse   = sqrt(mean(((p_pred-p_data)/p_scale)^2))
```

### 10.3 接触误差

```text
d_i = max(low_i - R_c,i, 0) + max(R_c,i - up_i, 0)
mean_violation_over_Rsep = mean(d_i / R_sep)
coverage = 区间内帧数 / 当前评价集合的有效帧数
```

另外把 `d_i/Δr` 换算成“接触单元”数，报告 mean、RMSE、median、p90、max。

---

## 11. 旧版联合训练结果

第 11、12 节保留启用共享残差与接触初值之前的历史记录。新配置尚未完成正式训练，不能沿用这些结果。

### 11.1 接触面

```text
mean violation       = 0.692 cell
RMSE                 = 1.304 cell
median               = 0.392 cell
p90                  = 1.790 cell
max                  = 19.93 cell（早期单帧离群）
coverage             = 27.4% (官方 evaluate，精确帧)
mean(d)/R_sep        = 6.466e-4
```

按原时间窗比例 τ 分段（与网络输入 τ* 区分，预测均匀网格，单位 cell）

| τ | n | mean | RMSE |
| 0.00–0.05 | 50 | 2.176 | 4.109 |
| 0.05–0.10 | 49 | 1.574 | 1.980 |
| 0.10–0.20 | 98 | 1.194 | 1.414 |
| 0.20–0.40 | 196 | 0.627 | 0.897 |
| 0.40–0.60 | 197 | 0.345 | 0.516 |
| 0.60–0.80 | 196 | 0.303 | 0.455 |
| 0.80–1.00 | 197 | 0.644 | 0.975 |

早期误差大是因为接触面在几微秒内快速加速，一帧的相位差就会变成几个单元；
中后期已经稳定在半个单元以内。

### 11.2 空气场

```text
rho_rmse = 0.019728   -> 0.145 kg/m^3
u_rmse   = 0.002837   -> 19.75 m/s
p_rmse   = 0.000963   -> 6.86e4 Pa
```

归一化误差都在 2% 以内；物理上压力误差约 0.07 MPa，相对当地压力随位置变化。

### 11.3 训练损失

最后一圈：

```text
air_loss       = 4.516e-3
contact_loss   = 6.899e-6
```

`contact_loss=6.899e-6` 对应

```text
sqrt(6.899e-6) * R0 / Δr = 1.313 cell
```

与评估 RMSE 1.304 cell 一致。

---

## 12. 与经验公式对比

脚本：`scripts/compare_empirical.py`。

比较对象是自由空气 TNT 的**峰值入射超压**：

```text
Z = R_s / W^(1/3)
W = (4/3) pi R0^3 rho_TNT
```

R50：`W=0.853466 kg`，`W^(1/3)=0.948554`，`Z=0.1207–1.3376`。

Henrych (1979)，MPa：

```text
0.05 <= Z <= 0.3:
  dp = 1.40717/Z + 0.55397/Z^2 - 0.03572/Z^3 + 0.000625/Z^4
0.3 < Z <= 1:
  dp = 0.61938/Z - 0.03262/Z^2 + 0.21324/Z^3
1 < Z <= 10:
  dp = 0.0662/Z + 0.405/Z^2 + 0.3288/Z^3
```

Kinney–Graham (1985)，Pa：

```text
dp = P0 * 808 * (1+(Z/4.5)^2)
     / [sqrt(1+(Z/0.048)^2)
        * sqrt(1+(Z/0.32)^2)
        * sqrt(1+(Z/1.35)^2)]
```

ALE 峰值取激波后 5 个纯空气单元内的最大压力；模型取 `ζ=1`。

结果：

| 对比 | R50 |
| PINN vs ALE 数据 | 13.82% |
| ALE 数据 vs Henrych | 18.38% |
| ALE 数据 vs Kinney–Graham | 34.21% |

结论：模型与数据的差距（约 14%）小于数据与经验公式的差距（18%/34%）。
也就是说，当前主要的“模型 vs 公式”差异来自 ALE 数据本身与经验公式的差异，
不是 PINN 没拟合数据。

图：

```text
outputs/empirical_comparison_r50/peak_overpressure_vs_Z.png
```

---

## 13. 已知限制

1. 接触标签只有 0 或 1 个单元宽；`alpha=0.5` 界面不是标签，区间中点也不是。
2. 早期接触误差受帧相位影响大；单帧离群可达 20 cell。
3. 标准化压力均方误差衡量相对于训练标准差的偏差。它不能直接解释为逐点相对误差。
4. 激波 `R_s` 和 `D_s` 是数据，不是网络预测；模型是“给定实测激波轨迹求
   空气场和接触面”，不是自主激波预报。
5. `epsilon` 的 200、接触阈值 0.95、激波 prominence 8 都是配置选择，不是
   独立实验验证常数。
6. 产物区用均匀状态 + JWL 等熵线闭合，不解析产物区的粘性、热传导、混合和
   内部激波；真实膨胀存在熵增。
7. 接触分支使用独立的残差计算图。是否改善接触面重构精度仍需在相同
   数据划分下比较。初始位置目标和首帧区间标签来自不同来源，可能存在偏差。

---

## 14. 代码地图与命令

| 模块 | 职责 |
| `one_d.py` | 标准一维格式、接触区间、激波检测、事件对齐 |
| `precursor.py` | CJ、JWL 等熵释放、空气 Hugoniot、`t0/Rc0/Rs0` |
| `geometry.py` | `ShockTrajectory`（PCHIP）、接触区间表、初始几何 |
| `data.py` | 标准源 -> `CaseData`/cache v7、观测、时间输入 |
| `models.py` | ContactNet、AirNet、JWL 闭合、`TimeInput` |
| `mapping.py` | `ζ` 映射、三条球对称 Euler 残差 |
| `losses.py` | PDE、界面、RH、空气数据、接触区间损失 |
| `sampling.py` | 帧优先采样、初值配点、右边界资格、接触标签 |
| `trainer.py` | joint step、优化器、检查点、梯度检查 |
| `cli.py` | `precheck/build-cache/train/predict/evaluate` |

当前保留的自包含配置：

```bash
PYTHONPATH=src python -m spherical_blast_pinn.contact_air.cli train \
  --config configs/contact_air/r50_joint.yaml
```
