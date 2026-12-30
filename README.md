# 一维球对称 TNT 空气爆炸：ContactNet + AirNet PINN

本项目在给定激波轨迹的条件下重构接触面和空气流场。内部量采用 SI 单位，压力为绝对压力。

三种模型共用同一输出映射。ContactNet 用有界 Sigmoid 将接触半径限制在
`R0` 与给定的 `R_s(t)` 之间。主配置下，AirNet 对密度和压力采用平移 Softplus，
对速度采用线性反标准化。接触面观测仅监督区间外距离，区间项与接触初值项均按
`R0` 归一化。完整定义见[实验指南](docs/contact_air_experiment_guide.md)。

## 1. 选择配置

| 用途 | 配置 | 说明 |
|---|---|---|
| 当前 `radial_air_r50` 联合模型 | [radial_air_r50.yaml](configs/contact_air/radial_air_r50.yaml) | 50 mm TNT、1 mm 球对称 ALE1D 径向场；显式 CUDA |
| 固定物理测点 ANN/no-PDE/完整 PINN 对照 | [controlled.yaml](configs/contact_air/experiments/controlled.yaml) | [唯一实验矩阵与评价协议](docs/contact_air_experiment_guide.md) |

A/B/C 使用训练部分确定的固定物理测点，分别保留基准测点的 100%、50%、10%，
且 `C ⊂ B ⊂ A`。D 使用一个显式固定的物理半径闭区间，在所有训练帧删除同一
区间；正式配置当前没有给出该区间，因此正式 12 组计划会被拒绝，不能从旧 ζ
区间反推。唯一协议为 `controlled_fixed_physical_v4`，输出根为
`outputs/controlled_radial_air_r50_v4`。旧 `contact_air_zeta*`、manifest v3 和
旧实验 checker 不再兼容。

三种模型的数据项统一采用 0.9→0.3、3300 步余弦调度。正式评价只写每个变量、
每个时刻、共同原始行上的 RL2；不报告三场/时间平均、综合分、RMSE 分数、
覆盖率分数或模型排名。

受控配置按时间块划分训练、验证和测试集，目标比例为 70%、15%、15%；验证和
测试标签不参与统计量拟合或参数更新。普通 `train` 不是完整 12 组矩阵入口。
当前生产数据是 `radial_air_r50_standard_1d.npz`，已用新 CJ 后局部
JWL—空气 Hugoniot 前置生成 `radial_air_r50_ale1d.npz` 训练缓存。正式计划仍需
用户明确 D 组的固定物理区间。

主配置显式使用 `networks.device: cuda`，CUDA失败时不会回退CPU。
RTX 50 系列（`sm_120`）需要支持 Blackwell 的 PyTorch CUDA 12.8 构建；
当前验证环境为 PyTorch 2.11.0+cu128。安装示例：

```bash
python -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu128 torch
```

实际设备、CUDA 版本和 GPU 名称写入 `run_metadata.json`。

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
d3plot state 数据库。状态时间取自 state header 的全精度值。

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

导入器兼容 `BEAMIP=0` 和 `BEAMIP=10`，只读取第一层。

示例：

```bash
PYTHONPATH=src python -m spherical_blast_pinn.contact_air.cli build-cache \
  --config configs/contact_air/air2d_r5_joint.yaml \
  --case yue_tnt_r5 --source path/to/current/standard_1d.npz \
  --out outputs/yue_tnt_r5/cache/yue_tnt_r5.npz
```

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

激波前置实现在 `contact_air/prelude.py`。它不再把单个单元中心的离散
`-dp/dr` 峰当作精确波前。对接触外侧几何连续的纯空气压力段，先用离散梯度
找过渡窗口，再拟合局部单调 sigmoid 压力剖面：

```text
p(r) = p_out + (p_in-p_out)/(1+exp((r-R_s)/w))
```

以拟合曲线的拐点 `R_s` 作为亚单元激波位置，解析拐点斜率作为峰值梯度。
要求：

- 真实径向坐标，支持非均匀网格；
- 不跨缺失点、混合带、数组缺号或**真实空间缺口**；
- 压缩方向：内侧压力高于外侧；
- 窗口含至少四个有效压力单元，峰外侧压力低于内侧；
- 相邻有效帧中外传；拟合位置重复才记为 plateau；
- 位置严格回退的候选拒绝；不自动跨失败帧插值；
- 每帧记录识别位置 `R_s(t_i)`、拐点梯度、`run_bounds`、过渡宽度、
  压缩/RH 诊断和失败原因。

不跨缺失压力、混合带或空间缺口拟合，不在失败时切换位置定义。阈值集中在
`shock_detection` 配置。

### 事件对齐

理论前置只提供模型初始参数 `t0, Rc0, Rs0` 和初始场。事件帧采用当前 Yue
模型的出流位置匹配 `outflow_position_match`，选择第一个同时满足以下条件的
帧：

```text
contact_low <= Rc0 <= contact_up
measured Rs >= theoretical Rs0
同时 measured Rs > contact_up
```

它要求测量接触区间包含理论初始接触半径，并要求拟合激波包含理论初始激波。
找到事件帧 `t_event_data` 后，用一个固定偏移映射到模型 `t0`：

```text
t_model = t0 + (t_data - t_event_data)
```

找不到同时包含理论初始接触和激波的帧时明确报错。原始帧时间不平移、不缩放；
事件对齐只作用于模型时间。后续空气观测、接触标签和激波轨迹共用同一偏移，
事件前帧落到 `t_model < t0`，不进入训练。保存原始时间、帧号、接触区间、
拟合激波、事件帧和偏移。不平移半径。

岳军政复现配置使用 `precursor.time_origin: post_cj_release`。此时模型原点取
`tc=t_sep-t_cj` 再加原有 `epsilon`。R5 标准数据在第一个满足出流位置匹配的
第 9 帧对齐到模型 `t0`。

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

生产配置使用 `contact_air/air_shock_emergence.py`：从 CJ 态出发，把药球
最外层JWL产物的局部等熵稀疏波与空气精确Rankine–Hugoniot关系匹配。求解出的
是表面局部状态，不再把整个产物球赋给一个全局相对比容，因此不使用
`R_sep=R0 V_sep^(1/3)`。初始薄层从药球外表面推进：

```text
Rc0 = R0 + u_air epsilon
Rs0 = R0 + D_s epsilon
```

`epsilon_s` 是配置中的小正量。ContactNet 的压力闭合使用从ALE径向场接触
单元提取的压力时程，不再从预测接触半径反算全局JWL比容。

## 5. 工程检查

在已安装依赖的环境中从仓库根目录运行。以下示例使用合成数据，只检查程序链路。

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

# 6. 检查主配置的 AirNet 输入，可用 --checkpoint 指定检查点
python scripts/check_r0_gate_design.py --config configs/contact_air/air2d_r5_joint.yaml

# 7. 测试
python -m pytest -q
```

接触阈值和激波识别参数由配置指定，尚未通过独立实验确认。

交替训练的采样计时工具见 [benchmark_sampling.py](scripts/benchmark_sampling.py)。

## 6. 仓库布局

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
    trainer.py     联合与交替训练、梯度检查、检查点
    cli.py         precheck/build-cache/train/predict/evaluate
    experiment_protocol.py  固定物理测点/区间、manifest v4、身份与审计
    experiment_eval.py  共同原行上的逐变量逐帧 RL2 与逐行证据
    experiment_pairing.py  显式同进程三模型共同有效掩码协调器
    experiment_trainer.py  受控模式训练器扩展（复用 AlternatingTrainer）
    experiment_cli.py   受控实验命令，注册在同一个 CLI
    testing.py     小型工程夹具默认值
  cli/contact_air.py   唯一 CLI 的转发入口
scripts/make_synthetic_standard_1d.py   合成标准一维夹具生成器
tests/             当前方案测试与端到端流水线
```

## 7. 测试范围

当前测试覆盖：单位与必填语义、节点约定、逐字段掩码、空间缺口/重叠、接触区间
实际边界、非均匀压力梯度、重复峰 plateau、真正回退拒绝、PCHIP/Torch 导数与
`R_c` 完整乘积导数、事件平移与帧距、epsilon 因子、有限马赫数 RH 三条守恒、
初值范围、数据坐标跟随预测 Rc、域外计数、映射/物理 PDE 一致、两阶段梯度隔离、
检查点恢复与不匹配拒绝、删除内部参考数组后的预测、任意半径按 role 隔离，以及
标准 `.npz → build-cache → train → resume → predict → evaluate` 新进程全链路。
受控实验另覆盖固定物理测点身份、A/B/C 嵌套、D 固定区间与训练/验证隔离、
6600 步三模式数据权重一致、实际损失与日志一致、同候选原行、动态有效点差异、
三模型共同测试行、逐帧 RL2 独立复算、A/D 同区域配对、12 身份唯一性、续训、
旧产物拒绝、训练统计量无验证泄漏、合成 12 组短训练，以及模型/物理模块字节
不变。测试通过不等于真实 TNT 数据验证。

## 8. 已知相容性差异

- 理论 `R_s0` 与事件帧测得 `R_s(t0)` 不一定相等；差值、`zeta_s0`、事件帧激波
  状态和 RH 诊断保存在 `CaseData.initial_compatibility()`。
- `p_c(t0)`（JWL）与 `p_a_sep` 的差值按实际大小报告，不强行相等。
- 若理论 `R_c0 >= R_s_data(t0)`，硬几何无法容纳初始接触位置，明确报错。
- 正式 D 组固定物理区间尚无用户给定数值；未补齐前不能生成或运行正式 12 组
  矩阵。正式独立进程也不能保证逐轮三模型共同有效训练，身份会明确记录该边界。
