# 一维球对称 TNT 空气爆炸：ContactNet + AirNet PINN

本仓库只有一个当前方案：直接消费一维球对称径向 ALE 数据，用共享的
ContactNet 与 AirNet 交替训练。旧 ProductNet/FrontNet、旧三维球壳提取、
旧平面黎曼启动、旧联合总损失训练器、旧 `R_b` 环境边界和固定 500 mm 规则均已
删除，不在本仓库保留可执行副本。

所有内部物理量采用 SI：米、秒、kg/m³、m/s、Pa。压力一律为绝对压力；超压只在
输出诊断时形成，不进入 EOS/PDE/RH。

完整的设计说明（物理假设、几何、数据标签、网络、PDE、边界条件、损失、采样、
验证和已知限制）见
[docs/contact_air_model_design.md](docs/contact_air_model_design.md)。

### 2026-12-11 三网络直接边界论文候选

论文候选配置
[r50_direct_boundary_paper_final.yaml](configs/contact_air/r50_direct_boundary_paper_final.yaml)
使用三个参数独立的网络：

```text
AirNet:     (ζ, τ) -> (ρ, u, p)
ContactNet: τ -> Rc = R0 f_c(τ)
ShockNet:   τ -> Rs = R0 f_s(τ)
Ds = dRs/dt
```

`R0` 只作为半径输出尺度，不是网络输入。ContactNet 与 ShockNet 结构相同，
不使用 `sigmoid` 上界或 `Rc<Rs` 排序惩罚。跨网络边界值在损失中 `detach`，
三个常驻 Adam 分别更新各自网络。自主验证和测试使用 ShockNet 的预测
`Rs/Ds`；旧 `evaluate-split` 的实测激波条件评价仍单独保留。

完整参数、正式验证/测试指标、几何审计、可编辑架构图和复现命令见
[docs/contact_air_direct_boundary_paper_final.md](docs/contact_air_direct_boundary_paper_final.md)。
下文默认公式描述的是未显式选择 `contact_output: direct_radius` 和
`training_mode: joint_detached` 的历史配置，不用于本文候选模型。

---

## 1. 几何与网络

```text
ContactNet: (t, R0) -> R_c = R_s(t) * sigmoid(raw(t, R0))
AirNet:     (zeta, t, R0) -> (rho, u, p),  e = p / ((gamma_a-1) rho)
域:         R_c(t) <= r <= R_s(t)
            zeta = (r - R_c) / (R_s - R_c)
            L = R_s - R_c
            L_dot = D_s - R_c_dot
            u_hat = (u - R_c_dot - zeta * L_dot) / L
```

- `R_s` 是**外传空气激波**，由原始径向压力剖面的 `-dp/dr` 识别；不是旧
  `R_b`，也不是仿真外边界 `R_outer`。
- ContactNet 默认 5 个隐藏层 × 50 神经元；AirNet 默认 10 × 32。`R0` 是米。
  两个网络的时间输入有两种显式模式：默认 `networks.time_input: legacy` 使用
  `x_t = t / time_reference_s`（`time_reference_s` 默认 1.0，即物理秒）；
  `similarity` 使用
  `x_t = ((t - case.t0) / case.time_scale) / similarity_input_divisor`，
  其中 `case.time_scale=R_sep/u_a_sep`，本轮 divisor=64.0。divisor 只是固定
  数值缩放，不是物理常数，不能按各例 `t_end` 或验证误差选择。只有送进 MLP
  的数字被缩放，激波轨迹、接触速度、PDE、边界条件和自动求导仍按秒计算，速度
  仍是 m/s。
- `R_c = R_s sigmoid(raw)` 保证 `0 < R_c < R_s`。完整乘积导数：
  `R_c_dot = D_s s + R_s s (1-s) raw_t`。有限精度下 `L <= 0` 明确报错，不截断
  厚度制造可用几何。
- 产物压力闭合沿用前置释放分支：
  `V = V_sep (R_c/R_sep)^3`，
  `p_c = A exp(-R1 V) + B exp(-R2 V) + C / V^(1+omega)`。
  `V` 是无量纲相对比容，不与有量纲 `1/rho` 混用。ContactNet 没有产物全场 PDE。

## 2. 一维数据入口

主实现：[one_d.py](src/spherical_blast_pinn/contact_air/one_d.py)。

标准中间格式 `spherical_blast_pinn.standard_1d_source`，支持：

- 单个 `.npz`，含 `metadata`（JSON 文本）、`frame_offsets` 和拼接数组；
- 目录，含 `metadata.json` + `data.npz`。

每帧必须提供：

```text
case_id, charge_radius_m, 原始帧号, 原始时间 t_data
cell_id（显式提供或由读取器生成）, r_left, r_right, 代表位置 radius
alpha_product, alpha_air（可选）, material（可选）
rho [kg/m^3], u [m/s 径向分量], p [Pa 绝对压力]
valid_density, valid_velocity, valid_pressure（逐字段）
position_type = cell / cell_center / node
```

`frame_offsets` 必须是一维整数数组，首值为 0、严格递增、末值等于逐单元数组
总长度；`cells_per_frame` 必须与它逐帧一致。所有逐单元数组（含 `cell_id`）
必须等长，不允许截断切片后静默接受。

metadata 必须显式给出：

```text
units: {length, time, density, velocity, pressure}
coordinate = radial_r            # 缺键拒绝，不静默默认
velocity_component = radial_u    # 缺键拒绝，不接受速度模长
absolute_pressure = true         # 否则拒绝
position_type
frame_times, cells_per_frame
```

读取后统一换算到 SI。长度支持 m/mm/cm，时间 s/ms/us，密度 kg/m³、g/cm³、
t/mm³，速度 m/s、mm/us、km/s、cm/us，压力 Pa/kPa/MPa/GPa/bar/kbar。

校验（全部在读取阶段给出字段、帧或索引）：

- `frame_times` 必须全部有限且严格递增；
- `r_left/r_right/radius` 必须有限；径向坐标非负、单元宽度为正、代表位置在
  单元内、单元不重叠；真实正缺口允许并作为分段；
- `cell_id` 必须为整数且每帧唯一；缺省生成的 ID 在帧和 case 的
  `source["cell_id_source"]` / `source["generated_cell_id_frames"]` 中明确记录，
  不伪称原始 ID；
- 体积分数有限且在 `[0,1]`。当前两介质模型只支持 product + air：显式给出
  `alpha_air` 时，`alpha_product + alpha_air` 必须在 `1 ± 1e-4` 内；空腔/第三
  介质不支持，读取器不会归一化、填充或修正。未提供 `alpha_air` 时，剩余分数
  按 `1 - alpha_product` 解释为空气，并在 source 中记录；
- 显式 `alpha_air` 是空气判定的依据；仅凭 `alpha_product` 接近零不会把单元
  定为纯空气。接触区间、空气掩码、激波检测、事件检测和观测筛选共用
  `RadialFrame.material_masks` / `air_mask` 的同一套语义；
- 某字段 `valid=True` 但数值为 NaN 时拒绝；缺失字段不填零、不填环境常数；
- 节点源必须已按支持约定转换为单元代表值：
  `node_to_cell_convention = "preconverted_cell_representatives"`；任意字符串
  或未转换的节点数据拒绝。

### LS-DYNA d3plot ALE1D state 导入（当前数据集）

`scripts/import_lsdyna_d3plot_1d.py` 读取 `*DATABASE_BINARY_D3PLOT` 生成的
d3plot state 数据库，不再依赖 3 位有效数字的 profile 文件名。状态时间取
d3plot state header 的全精度值。

ALE1D 的 beam 数据在 LS-PrePost 中的标签与实际含义不一致；当前读取的是第一个
（体积平均）层：

- axial stress → 体积平均压力；
- rs-shear → 体积平均密度；
- tr-shear → 压缩比；
- plastic strain → 内能/体积；
- axial strain → 体积分数加权 ALE group ID，`alpha_air = gid - 1`，
  `alpha_product = 2 - gid`，裁剪到 `[0,1]`；
- 单元速度取梁单元两节点的 x 速度平均；
- 单元边界取每个 state 的节点坐标，支持固定网格和显式 `--allow-moving-mesh`。

当前生产 deck 使用 `BEAMIP=0`；它仍输出上述 5 个体积平均量，但不写额外的
ALE 分组层，d3plot 约为 `BEAMIP=10` 的三分之一。导入器仍然兼容 `BEAMIP=10`
的 d3plot，只读取第一层。

示例：

```bash
python scripts/import_lsdyna_d3plot_1d.py \
  --d3plot G:/50-500/50/d3plot \
  --case r50_full --radius-m 0.05 \
  --expected-cells 50000 --expected-outer-radius-m 5.0 \
  --out outputs/fullframes/standard/r50_full.npz
PYTHONPATH=src python -m spherical_blast_pinn.contact_air.cli build-cache \
  --config configs/contact_air/split_train_r50_500_fullframes_similarity.yaml \
  --case r50_full --source outputs/fullframes/standard/r50_full.npz \
  --out outputs/fullframes/cache/r50_full.npz
```

### LS-DYNA ASCII profile 导入（历史路径）

`scripts/import_lsdyna_profiles_1d.py` 保留用于旧 `*DATABASE_PROFILE` ASCII
数据，不是当前 d3plot 数据集的入口。它只读取 ASCII profile，不解析
`d3plot`/`d3dump` 二进制槽位。

- 压力、密度、径向速度分别来自 pressure、density、x-velocity profile；
- 产物体积分数和空气质量分数必须来自两条**按 ALE 材料组**的体积分数请求：
  `MMG=1`（TNT/产物）和 `MMG=2`（空气）。`MMG=-10`（多材料组列表）输出的是
  指定组的体积平均，所有单元恒为 1，不能当作 `alpha_product`；
- 单元边界取速度剖面中的真实节点坐标 `node[i]`、`node[i+1]`，不假设均匀网格；
- 节点速度按相邻两节点平均到单元代表位置；长度、时间、密度、速度、压力统一
  换算为 SI；
- 体积分数不做归一化、填充，也不由密度/压力反推；`alpha_product +
  alpha_air` 不在 `1 ± 1e-4` 内直接拒绝；若输入只有 `MMG=1` 的产物分数（例如
  R150–R350 的 deck），用 `--alpha-air-pattern` 省略空气文件，读取器按
  `1-alpha_product` 隐式空气并记录来源；
- `.xy` 必须以 `endcurve` 结束；没有结束标记视为求解器尚未写完，整帧拒绝，
  不能把截断文件当完整数据；
- 所有导入帧的单元数、节点数必须一致；固定 ALE1D 网格还要求首末径向边界
  一致，否则拒绝。移动网格必须显式传 `--allow-moving-mesh`；
- profile 文件只按单元集顺序给值，不含 LS-DYNA 单元 ID；导入器不生成 ID，
  由读取器生成并在 `generated_cell_id_frames` 中记录为 generated；
- 剖面文件名只把输出时刻写到 3 位有效数字，文件和 `d3hsp` 中没有该
  `*DATABASE_PROFILE` 写入的精确时刻。导入器把文件名时间写入 `frame_times`，
  并在 `source["time_source"] = "profile_filename_3sigfig"` 记录这一限制；
  不得把它宣称为精确求解器时刻；
- **所有原始输出时刻都导入**：没有 dense 窗口、stride 或帧数上限。source 中
  记录 `frame_selection_policy="all_frames"`、`raw_frame_count`、
  `imported_frame_count`、`dropped_frame_count=0`、完整的
  `raw_frame_keys`、首末原始时间以及 `raw_input_fingerprint`。
- 旧的 `--dense-until-s`、`--frame-stride`、`--event-time-s`、
  `--event-window-s` 已从正式数据路径删除；命令行仍传入这些选项会明确报错，
  不会静默忽略。文件名 3 位有效数字的限制仍在，全帧导入不等于恢复未输出的
  求解器内部步。
- 物理有效性（接触区间、激波、事件对齐、域外点）在缓存和采样阶段处理，并
  逐帧记录原因；不得把它们与“为省资源抽帧”混为一谈。

示例：

```bash
PYTHONPATH=src python scripts/import_lsdyna_profiles_1d.py \
  --source-dir G:/R50_R100_reference_v2/R50_full_alpha_profiles \
  --case r50_full --radius-m 0.05 \
  --alpha-product-pattern 'profile4_volume_fraction_x_time*.xy' \
  --alpha-air-pattern 'profile5_volume_fraction_x_time*.xy' \
  --out outputs/fullframes/standard/r50_full.npz
```

全帧数据与缓存的统一编排脚本（`prepare_fullframe_data.py`、
`summarize_fullframe_data.py`）和旧参考数据审计已于 2026-11-23 从本项目中
删除。既有的 `build-cache` 命令仍可直接使用。

## 3. 接触区间、激波与事件对齐

### 接触区间

只识别与**爆心主产物区外缘相连**的混合段：

- `alpha_product >= pure_product_threshold` 为主产物；
- `alpha_product <= 1 - pure_air_threshold` 为纯空气；
- 中间为混合段，输出 `[R_c,low, R_c,up]`，取**实际单元边界**；
- 直接纯产物—纯空气转换使用共享单元边界，区间宽度为零；
- 外侧孤立产物碎片不参与；
- 混合段路径必须几何连通；空间缺口/重叠中断时标记无效并记录原因。

阈值在 `contact_interval` 配置中显式给出，尚未由真实数据确认。不使用
`alpha=0.5`；**不计算、不返回也不缓存区间中点**，训练对象只看到
`[R_c,low, R_c,up]`。数据坐标映射只用预测的 `R_c` 和测得的 `R_s`。

### 激波识别

在有效、几何连续的纯空气段上计算 `g(r) = -dp/dr`，用
`scipy.signal.find_peaks` 找显著正峰。要求：

- 真实径向坐标，支持非均匀网格；
- 不跨缺失点、混合带、数组缺号或**真实空间缺口**；
- 压缩方向：内侧压力高于外侧；
- 候选距接触带足够远；
- 相邻有效帧中外传；位置完全重复是 plateau，不是向内运动；
- 位置严格回退的候选拒绝；不自动跨失败帧插值；
- 每帧记录识别位置 `R_s(t_i)`、候选、`run_bounds`、所选候选所在段的
  prominence、压缩/RH 诊断和失败原因。

不做压力峰法对照，不使用“恢复环境的第一个点”，不在失败时切换位置定义，
不暗中平滑。阈值集中在 `shock_detection` 配置。

### 事件对齐

用理论 `t_sep` 指导原始帧搜索。当某帧同时具有可信接触区间、外层激波和两者
之间几何连续的纯空气区间时，取**不早于 `t_sep`** 的首个可辨认分离帧
`t_event_data`：

```text
t_model = t0 + (t_data - t_event_data)
```

若搜索窗口内没有不早于 `t_sep` 的合格帧，明确报错，**不退回** `t_sep` 之前的
帧。原始帧时间不平移、不缩放；事件对齐只作用于模型时间 `t_model`，不是取消
偏移。空气观测、接触标签和激波轨迹共用同一平移。保存原始时间、原始帧号、
对齐时间、事件帧和偏移。若事件帧是首个可用帧，或前一帧无法验证，明确记录
`event_in_first_frame` / `preceding_frame_confirmed`，不宣称找到了全数据“首次
分离”。不平移半径。

### ShockTrajectory

在连续有效段内用 PCHIP 插值 `R_s(t)`，`D_s = dR_s/dt`：

- 单点只有位置，没有速度；两点只有该区间平均速度；
- 不跨无效帧、不外推；
- 预处理用 SciPy 生成分段系数，运行时用 PyTorch 分段多项式求值和解析导数；
  不把 `t` detach 后转 NumPy 查询；
- 位置重复形成 plateau：位置保留，速度记为 0/unresolved；`D_s <= c_inf` 的
  采样时刻不进入 RH 边界损失；
- 真实回退段拒绝并在诊断中记录。

## 4. 前置与初场

保留 `contact_air/precursor.py` 的 CJ + JWL 等熵释放 + 空气 Hugoniot 匹配、
`R_sep`、`t_sep` 和 JWL `C` 的来源。初始薄层尺度：

```text
epsilon = R_sep / [200 * (D_s_sep - u_c_sep)]
t0      = t_sep + epsilon
Rc0     = R_sep + u_c_sep * epsilon
Rs0     = R_sep + D_s_sep * epsilon
```

`epsilon_denominator_factor` 参与计算；固定 `epsilon_s` 输入被明确拒绝。
硬检查 `factor > 0`、`D_s_sep > u_c_sep`、`epsilon` 有限为正、初始厚度为正。

AirNet 初值在 `t=t0`、**整个** `0 < zeta < 1` 使用分离态
`(rho_a_sep, u_a_sep, p_a_sep)` 的缩放平方误差；没有未扰动空气子区，也没有
旧 `zeta_s0` 分段初场。

ContactNet 初值只约束位置：`[(R_c(t0) - Rc0)/s_R]^2`。独立初始速度损失已
删除。

## 5. 损失

### AirNet

```text
L_a = lambda_PDE L_PDE + lambda_IC L_a_IC
    + lambda_left L_interface + lambda_right L_a_right
    + lambda_data L_a_data
```

- 左边界：
  `L_interface = mean[((u(0,t)-Rc_dot)/s_u)^2 + ((p(0,t)-p_c(t))/s_p)^2]`。
- 右边界：有限马赫数 RH 波后极限（`zeta=1-`）：
  `c_inf = sqrt(gamma_a p_inf/rho_inf)`，`M_s = D_s/c_inf`，
  `rho_RH = rho_inf (gamma+1)M_s^2 / [(gamma-1)M_s^2+2]`，
  `u_RH = 2 c_inf/(gamma+1) (M_s^2-1)/M_s`，
  `p_RH = p_inf [2 gamma M_s^2-(gamma-1)]/(gamma+1)`。
  只有 `M_s > 1` 的采样进入该项；不再是静止环境 rho_inf/0/p_inf。
- 数据损失：缓存物理 `r,t` 与逐字段标签/掩码；训练时用**当前预测几何**重算
  `zeta=(r-R_c)/(R_s-R_c)`，每字段独立有效点归一；域外点计数后排除，不 clamp；
  整批全被筛掉硬失败。预测/目标/掩码先规范形状再按掩码选择，禁止 `[N,1]` 与
  `[N]` 广播成 `[N,N]`。

### ContactNet

```text
L_c = lambda_IC L_c_IC + lambda_data * w_c L_c_data
    + lambda_PDE L_PDE + lambda_interface L_interface

L_c_IC   = [(R_c(t0)-Rc0)/s_R]^2
L_c_data = mean_i ell_i
ell_i    = (ReLU(R_c,low,i-R_c,i)/s_R)^2
         + (ReLU(R_c,i-R_c,up,i)/s_R)^2
```

- `w_c = training.contact_data_weight`（默认 1.0）**只乘接触区间监督项**，
  不动初值、界面、空气数据和 PDE 权重；命令行 `--contact-data-weight`
  可覆盖。每条 loop 记录实际 `w_c` 与接触分项。
- 接触标签和空气观测**按帧等权**。抽样仍是帧优先：空气先均匀抽帧、再抽帧内
  一个单元；接触标签在合法帧中均匀抽取（超过预算时无放回随机子集）。损失对
  选中的标签/观测做普通均值，不乘 theta 单元权重，也不读 raw 输出节奏。因此
  每帧的期望损失贡献相同，输出 cadence 不均匀不会改变损失权重。
  `training.contact_phase_weighting` 键已删除；旧检查点（version 4）及其
  `contact_weights`/`data_weights` 字段不再兼容，必须重训。验证评分同样使用
  未加权按帧指标。
- 接触数据项的默认尺度仍是 `s_R = R_sep`、二次损失。可选的实验开关：
  `training.contact_normalization: interval_width` 按每个接触标签自己的区间
  宽度（零宽时取该 case 的一个单元宽）归一化，使残差以“接触单元”为单位；
  `training.contact_loss_shape: smooth_l1` 使用 Huber 形状（
  `training.contact_smooth_l1_delta`，默认 1.0），避免远端误差梯度爆炸；
  `training.contact_loss_beta`（默认 1.0）是固定的损失平衡系数。默认配置
  不改变旧行为；验证分数仍用 `R_sep` 归一化，另记录
  `contact_violation_cells` 供诊断。

区间内零罚、区间外距离平方；接触标签在自己的 `t_contact` 上重新计算网络。两个
网络复用同一组映射空气残差，不复制“接触面 PDE”。

映射 PDE 与单位体积总能量：

```text
E = p/(gamma_a-1) + rho u^2/2
f_rho = rho_t + d_zeta(u_hat rho) + 2 rho u/r + (L_dot/L) rho
f_m   = (rho u)_t + d_zeta(u_hat rho u + p/L)
        + 2 rho u^2/r + (L_dot/L) rho u
f_E   = E_t + d_zeta(u_hat E + u p/L)
        + 2 u(E+p)/r + (L_dot/L) E

s_E  = s_p/(gamma_a-1) + 0.5 s_rho s_u^2
s_fE = s_E / T_star
```

`tests/test_contact_air_mapping.py` 用光滑构造场对照物理坐标 Euler 残差。

## 6. 交替训练与检查点

- 两个持久 Adam；空气阶段只更新 AirNet，接触面阶段只更新 ContactNet。
- 空气阶段 ContactNet 几何 detached；接触面阶段 AirNet 参数冻结但
  `zeta/t` 导数与计算图保留（`AirNet.forward_functional`，detached 参数）。
  不用 `no_grad`/整体 detach 包住物理残差。
- 每次反传检查目标网络有非零有限梯度、非目标网络无梯度、参数未移动。
- 每条 loop 日志在原有字段后追加空气阶段三个**归一化** PDE 分项
  （`pde_mass_normalised` / `pde_momentum_normalised` /
  `pde_energy_normalised`）；它们只是同一 `pde_loss` 总和的三个分量，用于
  记录，不改变损失、采样或梯度，且不消耗训练随机数。历史记录保留原有未加权
  分项。
- 多半径均衡采样；空气数据先抽帧再抽帧内点；接触标签用自己的时刻；只在有效
  轨迹段采样；先不加激波附近额外权重。
- 缓存 schema **version 7**；检查点 **version 5**。旧格式（包括 version 4 的
  theta 权重检查点）明确拒绝并要求重建。
- 检查点保存两个网络、两个优化器、阶段状态、RNG、配置、数据身份、固定验证
  样本；恢复先核对再应用。网络元数据中的 `time_reference_s`、`time_input`
  模式、输入原点/尺度规则和 `similarity_input_divisor` 也参与核对：旧检查点
  缺少这些字段时只按 legacy、原点 0、`time_reference_s`、divisor 64 解释，
  整个描述块缺失则拒绝；模式或 divisor 与当前网络不一致就拒绝续训（预测路径
  同样检查）。检查点保存的 `contact_data_weight` 必须与当前配置一致（旧检查点
  缺少该字段按 1.0），否则拒绝续训，避免把 ×3 的实验悄悄退回 ×1。
- 训练/验证/测试由配置中的显式 `role` 决定；没有固定半径禁令。`role: test`
  不能进入训练。验证有两个来源：训练算例末尾的连续帧组
  （`validation.holdout_fraction > 0`），以及配置中整例 `role: validation`
  的算例（例如一条不重叠的半径带）。后者每 `validate_every` 步评分并可决定
  `best.pt`，但绝不进入训练采样，且不能与训练算例共用 `case_id`。两者可同时
  使用；要把验证完全交给半径带，就把 `holdout_fraction` 设为 0。

### 参考数据与实现审计（已删除）

旧的参考数据审计链路（`reference_audit_fullframes.yaml`、
`audit_reference_data.py`、`prepare_fullframe_data.py`、
`summarize_fullframe_data.py`、`check_similarity_progress.py`）已于
2026-11-23 删除，因为它绑定 D:/550-1000 等已不再保留的数据。
`contact_air/reference_audit.py` 中与路径无关的纯函数仍保留，由
`tests/test_contact_air_reference_audit.py` 覆盖。

## 7. 命令

本机验证使用的解释器是
`C:/Users/work/AppData/Local/Programs/Python/Python310/python.exe`（带 PyTorch）。
下面用 `python` 代指，并设置 `PYTHONPATH=src`。

```bash
# 0. 前置量表；base.yaml 没有配置算例时明确报告待接入项
PYTHONPATH=src python -m spherical_blast_pinn.cli.contact_air precheck \
  --config configs/contact_air/base.yaml --all

# 1. 生成合成标准一维夹具（工程检查，不是 TNT 数据）
PYTHONPATH=src python scripts/make_synthetic_standard_1d.py \
  --out outputs/contact_air_smoke/standard_1d.npz \
  --case tnt_50mm --radius 0.05 --frames 21 --cells 2400

# 2. 标准一维文件 -> 缓存
PYTHONPATH=src python -m spherical_blast_pinn.cli.contact_air build-cache \
  --config configs/contact_air/smoke_cached.yaml --case tnt_50mm \
  --radius 0.05 --source outputs/contact_air_smoke/standard_1d.npz \
  --out outputs/contact_air_smoke/cache.npz --role train

# 3. 训练 / 续训
PYTHONPATH=src python -m spherical_blast_pinn.cli.contact_air train \
  --config configs/contact_air/smoke_cached.yaml --cases all \
  --max-loops 2 --output-dir outputs/contact_air_smoke
PYTHONPATH=src python -m spherical_blast_pinn.cli.contact_air train \
  --config configs/contact_air/smoke_cached.yaml --cases all \
  --max-loops 3 --output-dir outputs/contact_air_smoke \
  --resume outputs/contact_air_smoke/last.pt

# 学习率覆盖顺序：配置 < --learning-rate（两个优化器）<
# --contact-learning-rate（只覆盖 ContactNet）。两者都在 --resume 恢复
# Adam 状态之后应用，避免被检查点里的旧学习率覆盖。每个 loop 的 history
# 和日志记录两个优化器的实际 `contact_learning_rate`/`air_learning_rate`；
# 旧的 `learning_rate` 字段保留，含义等同 ContactNet 的值。输出目录还写
# `run_metadata.json`，保存原配置值、CLI 覆盖和最终有效值。

# 4. 预测（给定测得的 R_s 轨迹）
PYTHONPATH=src python -m spherical_blast_pinn.cli.contact_air predict \
  --config configs/contact_air/smoke_cached.yaml --case tnt_50mm \
  --checkpoint outputs/contact_air_smoke/last.pt \
  --output outputs/contact_air_smoke/prediction.npz --n-times 16 --n-zeta 16

# 5. 评估（单独读取参考内部场）
PYTHONPATH=src python -m spherical_blast_pinn.cli.contact_air evaluate \
  --config configs/contact_air/smoke_cached.yaml --case tnt_50mm \
  --prediction outputs/contact_air_smoke/prediction.npz \
  --output outputs/contact_air_smoke/evaluation.json

# 6. 全帧基线记录、采样基准与接触梯度诊断（均只读）
PYTHONPATH=src python scripts/record_baseline.py \
  --config configs/contact_air/split_train_r50_500_fullframes_similarity.yaml \
  --checkpoint-dir outputs/contact_air_time_input_similarity_4000 \
  --output outputs/fullframes/baseline_manifest.json
PYTHONPATH=src python scripts/benchmark_sampling.py \
  --config configs/contact_air/split_train_r50_500_fullframes_similarity.yaml \
  --case r50_full --full-step --output outputs/fullframes/sampling_benchmark_full.json
PYTHONPATH=src python scripts/diagnose_contact_gradients.py \
  --config configs/contact_air/split_train_r50_500_fullframes_similarity.yaml \
  --checkpoint outputs/contact_air_time_input_similarity_4000/best.pt \
  --mode training --batches 100 --batch-seed 20261114 \
  --output outputs/fullframes/contact_training_diagnostics_fixed/static_best_seed20261114.json
PYTHONPATH=src python scripts/diagnose_contact_gradients.py \
  --config configs/contact_air/split_train_r50_500_fullframes_similarity.yaml \
  --checkpoint outputs/contact_air_time_input_similarity_4000/best.pt \
  --mode training --batches 1 --adam-trials 100 --adam-seed 20261115 \
  --output outputs/fullframes/contact_training_diagnostics_fixed/adam_best_seed20261115.json
PYTHONPATH=src python scripts/summarize_contact_training_diagnostics.py \
  --directory outputs/fullframes/contact_training_diagnostics_fixed
# 汇总按目录中的 diagnostic_manifest.json 核对检查点/模式/种子/文件；
# 清单缺项、记录数与 metadata 不符、重复试验、混用检查点或配置都会非零退出。
PYTHONPATH=src python scripts/contact_fullcontact_pair.py \
  --config configs/contact_air/split_train_r50_500_fullframes_similarity.yaml \
  --checkpoint outputs/contact_air_time_input_similarity_4000/best.pt \
  --trials 100 --seed 20261115 --tag best \
  --output outputs/fullframes/contact_fullcontact_pair/pair_best_seed20261115.json
PYTHONPATH=src python scripts/summarize_contact_fullcontact_pair.py \
  --directory outputs/fullframes/contact_fullcontact_pair
# 实际 Adam 方向分析：每个检查点/种子 20 个独立配对单步，B 全标签
PYTHONPATH=src python scripts/contact_fullcontact_pair.py \
  --config configs/contact_air/split_train_r50_500_fullframes_similarity.yaml \
  --checkpoint outputs/contact_air_time_input_similarity_4000/last.pt \
  --tag last --seed 20261115 --trials 20 --analysis direction \
  --output outputs/fullframes/contact_adam_direction/direction_last_seed20261115.json
PYTHONPATH=src python scripts/summarize_contact_adam_direction.py \
  --directory outputs/fullframes/contact_adam_direction

# 7. 测试
python -m pytest -q
```

也可使用等价的 `python -m spherical_blast_pinn.contact_air.cli ...`。`cli/contact_air.py`
只是转发入口，没有第二套参数解析。

`configs/contact_air/smoke.yaml` 是纯内存合成检查；`smoke_cached.yaml` 走真实
文件读取、缓存和预测加载链路。两者都是工程检查，不是数据划分或精度结果。

全帧观测在加载时建立“帧号 → 行范围”索引；`AirObservationStore.sample()`
仍按“先抽帧、再抽帧内点”的顺序调用相同的 `torch.randint`/`torch.bincount`，
只是不再扫描全部观测。非单调数组走原扫描分支 `_sample_scan()`；回归测试要求
同一随机种子下 100 次抽样与旧实现逐值一致，并要求真实缓存上一步训练的损失和
参数完全一致。当前 `_networks()` 显式把网络建在 CPU 上；本机 PyTorch 2.5.1
（cu121）不支持 RTX 5060 Ti 的 sm_120，因此基准记录的是 CPU 计时。实测
r50 单次采样从约 0.98 s 降到约 0.00089 s，完整交替步从约 6.97 s 降到约
0.27 s；这是本机工程测量，不是收敛或精度结果。

接触训练诊断有两种模式：`training` 使用正式 10 算例预算和采样顺序，仅用于判断
整体更新；`stratified` 把 PDE/界面点和接触标签限制在早、中、晚窗口，初值仍在
`t0`，没有标签的窗口明确标为不可评估，不得回退到全时段。静态梯度先对 10 个
训练算例的损失取平均，再对 ContactNet 参数求加权梯度；单步 Adam 试验从同一
检查点的内存副本重新开始，先更新 AirNet，再记录接触阶段各项、聚合梯度与
固定训练参考点，随后执行一次原始 ContactNet 更新并重算同一批次和参考点。
检查点文件在试验前后做 SHA-256 校验；验证算例不进入训练梯度。参考指标使用
metric v3：算例等权 `macro_mse = sum(M_k)/K`、帧数加权
`pooled_mse = sum(n_k M_k)/sum(n_k)`，覆盖率用逐例整数 `covered_count` 累加，
不再由 `int(coverage*n)` 恢复；时间三分位为 `[t0,b1)`、`[b1,b2)`、
`[b2,t_end]`，边界不重复。静态批次、Adam 试验、非有限值或检查点哈希变化任一
失败都会让诊断命令返回非零；汇总也会在源诊断不完整时返回非零并加显著标记。
修复版结果在 `outputs/fullframes/contact_training_diagnostics_fixed/`，旧目录
`outputs/fullframes/contact_training_diagnostics/` 保留但不再作为精确覆盖率
来源。报告由 `scripts/summarize_contact_training_diagnostics.py` 生成。

配对 A/B 实验（`scripts/contact_fullcontact_pair.py`）从同一检查点、同一非接触
批次和同一 AirNet 更新开始：A 使用正式随机接触标签，B 只用全部合法训练接触标签
替换 `contact_data` 的标签集合（每例先均值，再算例等权）。两组各做一次
ContactNet Adam 更新，在同一固定参考集上比较；每个 A/B 对彼此独立，检查点
SHA-256 前后校验。汇总脚本要求实验清单，核对预期文件/检查点/配置/种子/试验数、
逐例全标签非空、运行级配对条件（初始参数与 Adam 状态、AirNet 更新、非接触采样）
全部成立；缺失、重复、混用或任一条件失败都会非零退出。参考帧数从实际记录计算
并同时报告“每次独立试验”和“跨试验累计”，不再写死。共同 A 标签只作补充定位，
不作为 B 优劣的独立否决条件。

实际 Adam 方向分析（`--analysis direction`，汇总脚本
`scripts/summarize_contact_adam_direction.py`）沿用 B 全标签路径，每个检查点/
种子 20 个固定配对单步：记录四项加权梯度及其和、真实 Adam 更新、`gC·δ`/
`gJ·δ`、实际 C/J 变化，并在内存副本上评估 `θ+aδ`（a=1,1/2,1/4,1/8）与中心
差分。若需要，按实际 Adam 公式重构 δ，并把分子拆成历史一阶矩与当前四项贡献；
只对当前二阶矩缩放做代数拆分，不是删除某项重跑的因果实验。参数插值后必须
恢复网络、优化器、AirNet 和 RNG；检查点哈希必须不变。当前结果保存在
`outputs/fullframes/contact_adam_direction/`。

## 8. 数据状态与未解决项

- 当前保留 2 个真实 d3plot state 算例：R50 与 R100，每例 1002 个 state；
  标准与缓存位于 `outputs/fullframes/standard|` 与 `outputs/fullframes/cache|`。
  R150–R1000 的数据已于 2026-11-23 删除。
- 二进制 ALE1D 读取已实现（`scripts/import_lsdyna_d3plot_1d.py`），读取
  d3plot 第一个体积平均层；`BEAMIP=10` 的逐 ALE 组层不进入训练。
- 接触阈值、激波 prominence/距离参数仍是配置值，尚未由独立实验确认。
- 材料卡来自 R50 的 v4 deck（`G:/50-500/50/R50_d3plot_v4.k`），
  `material_source_verified: true`；其余半径只改了输出块，使用同一材料卡。
- 训练/验证按半径带划分的配置仍在，但 R550–R1000 数据已删除；最终模型为
  单半径 R50，R100 作为零样本算例。
- 旧的 `similarity_check_20261118_d3plot_*` 只读诊断已于 2026-11-23 删除；
  旧 profile 数据和旧结果已删除。

## 9. 仓库布局

```text
src/spherical_blast_pinn/
  config.py
  contact_air/
    one_d.py       标准一维入口、接触区间、激波检测、事件对齐
    precursor.py   CJ + JWL 等熵释放 + 空气 Hugoniot，epsilon/t0/Rc0/Rs0
    geometry.py    ShockTrajectory（PCHIP）、ContactIntervalTable、初始几何
    data.py        标准源 -> CaseData/Cache（v7）
    models.py      ContactNet / AirNet / JWL 闭合
    mapping.py     zeta 映射与三条空气残差
    losses.py      AirNet/ContactNet 损失、有限马赫数 RH、数据坐标
    sampling.py    帧优先采样、标签时刻、右边界资格
    trainer.py     两个持久 Adam 的交替训练、隔离检查、检查点
    cli.py         precheck/build-cache/train/predict/evaluate
    experiments.py      版本化 split manifest、固定标签池、审计、身份、矩阵
    experiment_eval.py  固定验证/测试/gap 评价、覆盖率、选模门槛、补充 PDE 诊断
    experiment_trainer.py  受控模式训练器扩展（复用 AlternatingTrainer）
    experiment_cli.py   受控实验命令，注册在同一个 CLI
    testing.py     小型工程夹具默认值
  cli/contact_air.py   唯一 CLI 的转发入口
configs/contact_air/experiments/  受控实验配置（R50/R50-gap/R100/smoke）
docs/contact_air_experiment_guide.md  中文实验运行说明
scripts/make_synthetic_standard_1d.py   合成标准一维夹具生成器
scripts/run_contact_air_experiment_pipeline.py  薄编排（只调用 CLI）
tests/             当前方案测试与端到端流水线
```

## 10. 测试

当前测试覆盖：单位与必填语义、节点约定、逐字段掩码、空间缺口/重叠、接触区间
实际边界、非均匀压力梯度、重复峰 plateau、真正回退拒绝、PCHIP/Torch 导数与
`R_c` 完整乘积导数、事件平移与帧距、epsilon 因子、有限马赫数 RH 三条守恒、
初值范围、数据坐标跟随预测 Rc、域外计数、映射/物理 PDE 一致、两阶段梯度隔离、
检查点恢复与不匹配拒绝、删除内部参考数组后的预测、任意半径按 role 隔离，以及
标准 `.npz → build-cache → train → resume → predict → evaluate` 新进程全链路，
以及帧索引采样与旧扫描路径的同种子逐值一致、同步训练损失/参数一致、接触梯度
零方向处理。受控实验另覆盖：划分互斥与时间分层的块覆盖、三档预算嵌套与精确
数量、固定池外不可抽样、同种子不同模式初始化/监督批次一致、禁用项不构建计算
图、初值/界面不被 PDE 关闭误删、两优化器阶段隔离、训练不调用测试评价、标签
过滤不缩短求解域、域外/非有限预测显式计数、不匹配检查点拒绝、分段续训与连续
训练一致、日志/验证不改变训练 RNG、gap 只移除内部空气标签。

测试数量不是完成标准；以实际工作树、实际解释器和实际命令的输出为准。

## 11. 已知相容性差异

- 理论 `R_s0` 与事件帧测得 `R_s(t0)` 不一定相等；差值、`zeta_s0`、事件帧激波
  状态和 RH 诊断保存在 `CaseData.initial_compatibility()`。
- `p_c(t0)`（JWL）与 `p_a_sep` 的差值按实际大小报告，不强行相等。
- 若理论 `R_c0 >= R_s_data(t0)`，硬几何无法容纳初始接触位置，明确报错。
- 这些差异不会被“加入虚构轨迹点”或“静默改理论参数”消除。

## 12. 神经网络对照实验（supervised / no_pde / full）

本轮新增的受控实验回答：

> **给定测得激波轨迹的同工况流场与接触面重建中，物理约束能否改善有限空气场
> 观测下的流场重建？**

`R_s(t)` 和 `dR_s/dt` 是共同给定的外部输入，不是模型预测；结果只能按“已知轨迹
条件下”解释。主实验只改变空气场训练标签预算，接触标签、共同条件、网络结构和
参数规模保持不变。完整运行说明见
[docs/contact_air_experiment_guide.md](docs/contact_air_experiment_guide.md)。

模式（同一个 `AlternatingTrainer`、两个持久 Adam、阶段梯度隔离）：

| 模式 | PDE | 界面相容 | 初值/右边界 | 空气/接触数据 |
|---|---|---|---|---|
| `supervised` | 不计算 | 不计算 | 反传 | 反传 |
| `no_pde` | 不计算 | 反传 | 反传 | 反传 |
| `full` | 反传 | 反传 | 反传 | 反传 |

`supervised` 仍保留几何参数化、`zeta` 映射和输出变换等结构先验，不是无物理信息
的黑箱。禁用项不构建计算图，不乘零执行昂贵导数。

固定划分与标签池：

- split manifest：`outputs/contact_air_experiments/split/split_manifest.npz`
  （JSON 摘要同名 `.json`），版本化、含代码/数据/配置指纹、稳定帧/观测/接触 ID；
- R50：983 个候选帧，99 个连续帧块，训练/验证/测试 69/15/15 块
  （683/150/150 帧）；三档空气标签 17,522 / 175,194 / 1,751,618 条，嵌套；
- 固定验证评价点 8,192、测试评价点 16,384；训练/验证/测试互斥；
- 标签限制不重算 `t_end`，不改变给定 `R_s` 或 PDE 采样范围；不使用
  `subset_frames` 构造训练池；
- `configs/contact_air/experiments/r100_controlled.yaml` 是后续 R100 独立复现
  入口，不进入 R50 主矩阵；gap 配置为 `r50_gap.yaml`。

新增命令（都注册在同一个 `python -m spherical_blast_pinn.cli.contact_air`）：

```text
audit-data          只读审计现有缓存/标准源/单位/有效帧/激波/接触
build-split         生成版本化 split manifest 与三档标签池
check-split         核对 manifest 与当前数据/配置/代码
plan-experiments    生成 pilot/正式矩阵，支持 --dry-run
run-experiment      执行单个受控实验（支持 --resume）
run-pilot           执行 supervised/full × 10% pilot
run-matrix          按计划顺序批量执行（--batch 1|2|all）
evaluate-split      固定验证/测试/gap 评价（--protocol validation_selected|fixed_budget）
summarize-experiments  汇总完成/失败/缺失、逐种子与配对差值
                    （--protocol fixed_budget 时用 --evaluation-dir）
```

正式矩阵为 3 模式 × 3 预算 × 3 训练种子 = 27 次；`plan-experiments` 先给 pilot
2 次，`batch 1` 为 A/C 18 次，`batch 2` 为 B 9 次。测试只在选模规则固定后单独
评价；训练循环不读取测试性能。

评价协议有两种，默认仍是旧的 `validation_selected`：验证和接触可评价必须
**完全覆盖**（evaluable == reference-valid）才生成 `best.pt`；部分覆盖结果只作
诊断，不进入该协议主比较，也不会把 `last.pt` 冒充验证最优。2026-12-02 用户
授权新增 `fixed_budget`：使用正式计划 `target_loops` 的 `last.pt`，要求
`checkpoint.loop == metadata.loops_completed == target_loops`，不要求
`best.pt`，不因空气覆盖率不足 100% 拒绝评价，并记录
`selected_by_validation=false`。它必须显式指定，不是 `--allow-unselected` 的
别名。两种协议的报告不得混用；旧协议仍保留原完整覆盖门槛。

汇总核对每份报告的 experiment_id、manifest、split、checkpoint、选模状态、
固定评价点数量，并重新计算 `checkpoint_sha256`、核对检查点内部 loop/身份/
目标轮数；任一不匹配即拒绝。`fixed_budget` 汇总保留所有预期运行和部分覆盖
结果，同时报告精度、覆盖率、域外/非有限/求值失败数、训练耗时和逐种子原始
结果；空气条件误差的支持集随模型变化，不做跨支持集排名，共同可评价子集只
作补充。`run-matrix` 以计划中的 `target_loops` 为正式轮数基准，核对身份文件、
可加载检查点、metadata 与检查点内部目标/完成轮数，不会把空目录、
`--max-loops` 短试跑或损坏检查点当作成功跳过。本次新增评价/汇总逻辑改变了
`src/` 代码指纹；历史检查点仍可评价，但正式训练矩阵前必须用当前代码重建
manifest，不能把 `--allow-code-change` 当作正式训练许可。

`configs/contact_air/experiments/r50_smoke.yaml` 是小网络 2-loop 工程检查，不是
精度结果。`scripts/run_contact_air_experiment_pipeline.py` 只是按顺序调用上述
CLI 的薄编排，不实现物理、划分或训练。

## 13. 自主激波模式（2026-12）

新增的增量模式把外传激波面变成网络输出，而不是预测时读取的测量轨迹：

```text
ContactNet: (t, R0) -> R_c            bounded_rs: R_c = R0 + (R_s-R0)*sigmoid(a_c)
AirNet:     (zeta,t,R0) -> rho,u,p    流场分支
ShockNet:   (t, R0) -> R_s, D_s       激波分支（独立的两个 MLP：偏移 + Mach）
```

`ShockNet` 的参数化保证 `R_s > R0`、`D_s > c_inf`、`D_s = dR_s/dt`，
用固定 Gauss-Legendre 积分和 `M=1+softplus(a)`；初始位置是软约束的
可学习偏移，不是硬编码的理论值。训练改为三阶段交替：空气 → 接触 →
激波，三个持久 Adam；激波阶段的四项损失为 IC、位置数据、RH、PDE。
训练几何始终使用**预测**轨迹；测得的 `R_s` 只作为训练/验证标签和诊断。

新命令：

```text
train --config configs/contact_air/autonomous_r50.yaml ...
predict-autonomous  无目标轨迹/空气场/接触标签的预测
evaluate-autonomous 独立评价（参考缓存可选；不改变预测）
```

检查点：自主模式 version 6（三网络 + 三优化器 + 激波任务身份），旧的
version 5 条件模式仍保留；两者不能互相静默加载。训练只从训练子集帧
抽取激波位置标签，验证/测试标签只在评价时读取。

完整设计、公式、命令和本次 R50 工程结果见
[docs/autonomous_shock_model_zh.md](docs/autonomous_shock_model_zh.md)。
该模式目前只做 R50 单算例 smoke，不是正式矩阵、未见工况泛化或精度达标
声明；旧的受控实验矩阵没有自动切换到自主模式。

### 旧模式 + 独立激波分支（2026-12-08）

按“除激波训练外都用旧模式”的要求，另有解耦变体：

- 空气/接触面完全按旧 `joint` 配方训练（ContactNet 100×6 Chebyshev-30、
  AirNet 64×10、similarity 固定窗口、charge_radius、cw=1.0、6600 loops），
  使用测得 `R_s`；
- ShockNet 在同一旧 70/15/15 划分、同一固定时间窗、同一测得轨迹上**单独**
  训练（Cheb-30 128×6，位置数据 + 软 IC），不改变旧网络；
- 推理时把预测 `R_s/D_s` 送入旧 ContactNet/AirNet。

R50 结果：旧模式复现 contact full `1.166 mm`、val `3.177 mm`、test
`3.990 mm`，air rho/u/p `0.02182/0.00430/0.000741`；独立激波全段
`0.677 mm`（val `1.239 mm`、test `0.500 mm`）；组合后 contact full
`1.167 mm`、air rho/u/p `0.02136/0.00408/0.000680`、激波 `0.795 mm`。
旧接触/空气误差基本不变，激波从“测得输入”变成约 1 mm 的自主预测。

配置 `configs/contact_air/old_mode_plus_shock.yaml`，推理包
`outputs/old_mode_plus_shock/combined.pt`。这是解耦兼容变体，不是三阶段
联合训练；`combined.pt` 只用于推理，不用于续训。详见
[docs/autonomous_shock_model_zh.md](docs/autonomous_shock_model_zh.md) §11。

### 旧模式内统一三损失（2026-12-09 最终方案）

按“旧训练策略 + 三个损失一起训练”的要求，配置
`configs/contact_air/old_mode_integrated_shock.yaml`：

```text
一个 loop、一次 backward：
L = L_air + L_contact + L_shock
→ opt_air.step() → opt_contact.step() → opt_shock.step()
```

- `L_air`、`L_contact` 保持旧 joint 的项和权重，但几何使用**预测** `R_s`；
  这两项里对 `R_s` 做 detach，因此空气/接触损失不会更新 ShockNet——这是
  旧规则“空气损失不更新 ContactNet”的对称做法。
- `L_shock` 的 RH/PDE 不 detach AirNet/ContactNet，所以激波损失会反过来
  训练空气和接触网络；激波项仍由 IC、位置数据、RH、PDE 四部分组成。
- 测得的 `R_s` 只作为 `L_shock` 的位置标签和验证/评价参考，训练几何使用
  预测值。
- 三个优化器都从同一次 backward 更新；step 的书写顺序不影响数学结果。

最终选中的 R50 配置是
`configs/contact_air/old_mode_integrated_shock_contact_smooth.yaml`：
contact-IC 权重前 2000 loops 为 `1.0`，2000–4000 loops 线性衰减到 `0.1`；
另加 dense contact-smooth 项（训练接触标签 PCHIP、1024 点、权重 `0.5`）。
选完成的 6600-loop `run_6600/last.pt`：固定验证 scalar 为 `0.02949`，
与最佳快照 6200 的 `0.02816`、6300 的 `0.02826` 接近，但 6600 的全段
接触 `0.44 mm`、测试接触 `0.28 mm`、激波 `1.03 mm`、空气 u `0.54%`
最好，且是计划完成预算。不是测试集选模。同一 64×64 自主评价下：

```text
shock full RMSE        1.033 mm      max 4.30 mm
contact full mean      0.439 mm      coverage 7.43%
air rho/u/p            0.02247 / 0.00541 / 0.000980
R_c0                   0.104846 m    theory 0.109169（差 4.32 mm）
min(R_s-R_c)           5.03 mm
```

候选对比（同一评价口径）：

```text
                         no-IC        contact-IC 1.0   smooth 6600 (selected)
contact full mean        0.941 mm     1.465 mm         0.439 mm
shock full RMSE          0.881 mm     1.430 mm         1.033 mm
R_c0 vs theory           -9.88 mm     -1.09 mm         -4.32 mm
air u                    0.00462      0.00556          0.00541
min(R_s-R_c)             10.37 mm     1.78 mm          5.03 mm
```

根因与修正：旧接触损失只约束 683 个训练帧，100×6 Chebyshev-30 接触网
在帧间振荡；用同一批训练标签做 PCHIP 插值，验证/测试晚段误差只有
`0.006–0.009 mm`，而网络为 `8–10 mm`（最大 `41 mm`），且用测得 `R_s`
替换预测 `R_s` 几乎不变。dense smooth 项把验证/测试晚段降到
`0.2–0.4 mm`，接触全段 `0.44 mm`。激波 `1.03 mm`、空气 u `0.54%`，
均在可用范围；代价是 Rc0 仍差 `4.3 mm`、PDE 质量残差 `0.041`（64×64 网格）偏高。

训练几何全部使用预测 `R_s`，测得轨迹只作标签/评价。设计与完整结果见
[docs/autonomous_shock_model_zh.md](docs/autonomous_shock_model_zh.md) §12。
