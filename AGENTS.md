# 仓库约定

核心实现位于 `src/spherical_blast_pinn/contact_air/`。当前生产配置是
`radial_air_r50.yaml`，正式对照入口继承该配置；两者均采用联合训练。
当前生产数据来自 50 mm TNT、1 mm 均匀球对称 ALE1D 径向场，不再使用旧二维 R5。
各组共享 `ContactNet(t)->R_c` 与 `AirNet(zeta,t)->(rho,u,p)`，
几何为 `R_c(t) <= r <= R_s(t)`，`R_s` 是压力梯度识别出的外传空气激波。
前置为 CJ + JWL 等熵释放 + 空气 Hugoniot 匹配。

只保留这一套入口，不要重建第二套实现，也不要为兼容旧测试重新提供别名。

`README.md` 是方法、命令、数据状态和已知差异的权威说明。

## 不得改变的物理选择

- 时间 `t` 是物理秒；新前置以 CJ 后局部出流事件定义 `t0`，再对齐到首个
  已分辨的接触面/冲击波帧。
  主配置 `networks.time_input: zscore` 使用训练帧的时间均值和总体标准差。
  其他配置可使用 `legacy` 或 `similarity`。`legacy` 使用
  `x_t = t / time_reference_s`；显式 `similarity` 使用
  `T_star=case.time_scale=R0/u_a_sep`、`theta=(t-case.t0)/T_star`、
  `x_t=theta/similarity_input_divisor`（默认 divisor=64.0，仅作数值缩放，
  不得按各例 `t_end` 或验证误差选择）。缩放必须留在
  自动求导图内，激波轨迹、速度、PDE 和边界条件仍按秒，速度仍是 m/s。
  检查点记录模式、原点规则、尺度规则和 divisor；模式或 divisor 不一致必须
  拒绝续训/预测，旧检查点只能按 legacy 解释。
- 前置从 CJ 后开始，沿 JWL 等熵线计算药球表面局部稀疏波，并与空气精确
  Rankine-Hugoniot 匹配，解出表面压力、速度、密度和冲击 Mach 数。不得恢复
  “整个产物球共用一个比容”的 `R_sep=R0 V_sep^(1/3)` 闭合。
- 初始薄层从装药外表面推进：

  ```text
  Rc0 = R0 + u_air epsilon
  Rs0 = R0 + D_s epsilon
  ```

  `epsilon_s` 是配置中的小正量；`D_s > u_air`、`epsilon > 0`、初始厚度为正
  都是硬检查。
- AirNet 初值只在 `0 < zeta < 1` 使用分离态 `(rho_a_sep,u_a_sep,p_a_sep)`。
- 右边界是有限马赫数 RH 波后状态；`D_s > c_inf`、`M_s > 1` 才能进入该项。
  不恢复静止环境 `rho_inf/0/p_inf`。
- ContactNet 初值只约束位置。
- 接触区间取与爆心主产物区外缘相连混合段的**实际单元边界**；不使用
  `alpha=0.5` 单点。不计算、不返回也不缓存区间中点；训练对象只有
  `[R_c,low, R_c,up]`。
- ContactNet 压力闭合使用从当前 ALE1D 径向场接触单元提取的接触压力时程；
  不再从预测半径反算全局 JWL 比容。
- 材料卡来源和 `material_source_verified` 标记以对应配置为准。
  改动材料卡或换 deck 必须重新核验，不得沿用旧标记。

## 一维数据与几何契约

- 标准中间格式 `spherical_blast_pinn.standard_1d_source`（`.npz` 或目录）。
- 缓存必须记录生成时标准文件的 `standard_data_digest`
  （`sha256(npz member name|crc32|size)`，读 ZIP 目录，不重读数组）。复用
  缓存、`--cache-only`、审计都必须核对它；标准被重建时对应缓存必须重建。
  没有该指纹的旧缓存不得当作 current。
- LS-DYNA 导入必须保留全部原始输出帧：`frame_selection_policy="all_frames"`，
  `raw_frame_count == imported_frame_count`，`dropped_frame_count=0`，并记录
  完整 `raw_frame_keys`、首末时间和 `raw_input_fingerprint`。旧的
  `--dense-until-s`/`--frame-stride`/事件保帧窗口不属于正式数据路径；传入即
  报错。全帧导入不恢复未输出的求解器内部时间。
- metadata 必须显式提供 `units`、`coordinate`、`velocity_component`、
  `absolute_pressure=true`、`position_type`、`frame_times`、`cells_per_frame`。
  `coordinate`/`velocity_component` **没有静默默认**；缺键拒绝。
- `frame_times` 必须全部有限且严格递增；`frame_offsets` 必须是一维整数数组，
  首值 0、严格递增、末值等于总单元数，并与 `cells_per_frame` 一致。所有逐单元
  数组（含 `cell_id`）必须等长；不允许截断切片后静默接受。
- `cell_id` 必须为整数且每帧唯一。缺省生成 ID 时在 frame/case 的
  `source["cell_id_source"]`、`source["generated_cell_id_frames"]` 中记录为
  generated，不能伪称原始 ID。
- 读取后统一 SI；`u` 是径向速度分量，不是速度模长；`p` 是绝对压力。
- 逐字段掩码：`valid=True` 但有 NaN 时拒绝；缺失字段不填零/环境常数/前帧值。
- 两介质材料语义：product + air only。显式 `alpha_air` 时
  `alpha_product + alpha_air = 1 ± 1e-4`；空腔/第三介质不支持，禁止归一化、
  填充或修正。未提供 `alpha_air` 时，剩余分数按 `1-alpha_product` 解释为空气并
  记录来源。显式 `alpha_air` 是空气判定依据，不能仅凭 `alpha_product≈0` 认定
  纯空气。接触区间、空气掩码、激波检测、事件检测、观测筛选必须共用
  `RadialFrame.material_masks` / `air_mask`。
- 单元：`r_left/r_right/radius` 有限、径向坐标非负、`r_right>r_left`、代表位置
  在单元内、径向位置严格递增、单元不重叠。真实正缺口允许并作为分段。
- 节点源必须已经转换为单元代表值：
  `node_to_cell_convention="preconverted_cell_representatives"`。不支持任意
  约定字符串，也不做猜测式节点→单元转换。
- 连续段必须同时满足字段有效、材料连通和**真实单元边界相邻**。不能仅凭数组
  下标连续跨过空间缺口求梯度或统计纯空气区间。
- 数据激波前置实现在 `contact_air/prelude.py`。对纯空气几何连续压力段，在
  离散梯度选出的局部窗口拟合单调 sigmoid；以拐点作为亚单元 `R_s`，以解析
  拐点斜率作为峰值梯度。不跨缺失点、混合带或真实几何缺口拟合，不把单个
  单元中心峰当作精确波前，不暗中跨失败帧补值。
- 事件对齐采用 `outflow_position_match` 与
  `t_model=t0+(t_data-t_event_data)`。选择第一个同时满足
  `contact_low <= Rc0 <= contact_up`、拟合 `Rs >= Rs0` 且 `Rs > contact_up`
  的帧。原始时间/帧号/接触区间/拟合激波/偏移必须保存；不缩放帧距、不平移
  半径。后续数据从事件帧起取，事件前帧映射到 `t_model < t0`。
- 新数据以首个接触面和冲击波都有效的 CJ 后帧作为事件帧；事件前反应传播帧
  不进入物理训练区间。
- `ShockTrajectory` 用 PCHIP；单点无速度，两点只有区间平均速度；不外推。分段
  系数用 SciPy 预处理，运行时用 PyTorch 求值和解析导数；不得 detach `t` 后
  转 NumPy 查询并声称自动微分完整。

## 模型与损失契约

- ContactNet 固定使用有界 Sigmoid 映射
  `R_c = R0 + (R_s(t) - R0) * sigmoid(raw)`。计算速度时保留上界的时间导数。
  AirNet 的密度和压力采用正值变换。工程检查可使用较小的网络。
- 空气 PDE 三条残差在 `mapping.py` 只实现一次；两网络复用。能量尺度是单位体积
  总能量 `s_E=s_p/(gamma-1)+0.5 s_rho s_u^2`，`s_fE=s_E/T_star`。
- 数据坐标在损失时用**当前预测的** `R_c` 与 `R_s` 重算：
  `zeta=(r-R_c)/(R_s-R_c)`。域外点计数后排除，不 clamp；整批全筛掉硬失败。
- 预测/目标/掩码先规范形状再按掩码选择，禁止 `[N,1]` 与 `[N]` 广播成 `[N,N]`。
- 接触标签在自己的 `t_contact` 上重新计算 ContactNet；不借用 PDE 时刻预测。
- 交替训练模式下，空气阶段只更新 AirNet；接触阶段只更新 ContactNet。接触阶段用
  参数冻结、输入导数保留的 functional AirNet，不用 `no_grad`/整体 detach 包住
  物理残差。
  交替训练的每次反传检查目标网络有非零有限梯度、非目标网络无梯度、参数未移动。
- 两个优化器持久存在；不要每轮重建。学习率覆盖顺序：配置 <
  `--learning-rate`（两个优化器）< `--contact-learning-rate`（只覆盖
  ContactNet）；后两者都在 `load()` 恢复 Adam 状态之后应用。每个 loop 的
  history/日志记录两个优化器的实际 `contact_learning_rate` 和
  `air_learning_rate`；输出目录的 `run_metadata.json` 同时记录原配置值、
  CLI 覆盖和最终有效值。学习率必须是有限正数；覆盖不得改变网络参数、
  Adam 矩/step、AirNet 学习率、RNG、loop 或数据划分。
- 正式对照的两个 Adam 优化器共用
  `learning_rate=1e-4` → `min_learning_rate=1e-5`、余弦窗口
  `lr_decay_loops=6600`。三种 `ann/no_pde/full` 模式使用完全相同的日程。
  这与 `n_schedule` 的损失权重调度是独立机制。梯度裁剪在优化器更新前按
  ContactNet/AirNet 分别执行，正式阈值为 `10.0`，裁剪前后范数写入 loop 日志。
- loop 日志包含三个归一化空气 PDE 分项（`pde_*_normalised`）；它们只用于
  记录，不得改变损失、采样或梯度，也不得引入随机数调用。
- 接触区间数据项固定为论文定义：仅对区间外距离平方惩罚，区间内为零；
  按 `R0` 归一化只作数值尺度处理。接触初值偏差也按 `R0` 归一化，权重固定为
  1。不得恢复单元宽度归一化、Huber、实测首帧初值目标或额外独立权重开关。
- 接触标签和空气观测**按帧等权**，不设 theta 单元权重，不读 raw 输出节奏。
  空气先均匀抽帧、再抽帧内一个单元。接触标签在合法帧内无放回抽取，
  必选的首帧计入总预算。损失对选中的标签/观测做普通均值。不得
  再乘 cadence/theta 权重，也不得按权重改抽样概率。初值、界面、PDE、网络、
  优化器、归一化尺度和所有其他损失系数不变。验证评分同样使用未加权按帧指标。
  检查点签名包含完整 raw 时钟，用于核对数据身份，不进入损失。
- `networks.device: auto` 只有在真实 CUDA 分配/内核探测成功后才选择 GPU；显式
  `cuda` 失败必须报错，不得静默回退。ContactNet 与 AirNet 必须同设备，采样批次
  在进入损失前统一搬到该设备。CPU/GPU 是执行设备，不改变模型或实验身份；
  `run_metadata.json` 必须记录实际设备、CUDA 版本和 GPU 名称。RTX 50 系列
  (`sm_120`) 需要支持 Blackwell 的 CUDA 12.8+ PyTorch 构建。

## 硬失败，不是警告

- `t, R0, R_s, D_s` 形状不一致或非有限；`R_c`/`R_c_dot` 非有限。
- `L = R_s - R_c <= 0`；几何退化。
- `D_s <= c_inf` / `M_s <= 1` 的采样进入 RH 边界损失。
- `D_s_sep <= u_c_sep`、`epsilon <= 0`、初始厚度非正。
- 理论 `R_c0 >= R_s_data(t0)`（硬几何无法容纳初始位置）。
- 数据/接触/PDE 采样在零个有效点上求值；总损失或梯度非有限。
- 检查点数据/配置/验证划分/网络结构不匹配；旧缓存/旧检查点版本。网络
  `time_reference_s`、`time_input` 模式、输入原点/尺度规则和
  `similarity_input_divisor` 不一致也必须拒绝续训和预测；模型描述块缺失也
  拒绝。旧 version 4 检查点整体拒绝，不按缺字段默认值解释。
- 一维源缺少必填 metadata、单位未知、掩码覆盖 NaN、节点约定未支持、
  单元重叠、时间非严格递增。

## 采样与命令

- `train --cases all` 或显式 `case_id` 集合；只选配置中 `role: train` 的算例。
  无固定 50/80/100；`role: test` 不得进入训练。
- 通用训练器中整例 `role: validation` 的算例参与验证评分，不进入训练采样，
  不能与训练算例重复 `case_id`。`validation.holdout_fraction: 0` 禁用额外
  尾段留出。受控 A/B/C/D 正式实验只使用 `final_epoch`；启用
  `experiments.split_on_train` 时按清单隔离训练、验证与测试标签。
- `build-cache --source <标准一维文件或目录> --case ... --radius ... --role ... --out ...`。
- 观测采样使用加载时建立的帧索引，但**不得改变抽样分布或随机数调用顺序**：
  仍是先均匀选帧、再均匀选帧内点，重复抽样规则不变；非单调数组走
  `_sample_scan()` 原扫描分支。预测 `R_c` 决定的域内筛选仍在损失阶段执行，
  不能提前缓存成固定掩码。`scripts/benchmark_sampling.py` 只做工程计时。
- `scripts/record_baseline.py` 只读记录代码、配置、缓存、检查点和环境指纹。

- 全帧编排与参考数据审计脚本（`prepare_fullframe_data.py`、
  `audit_reference_data.py`、`summarize_fullframe_data.py`、
  `check_similarity_progress.py`）及 `reference_audit_fullframes.yaml` 已于
  2026-11-23 删除。不要恢复它们。
- `predict/evaluate --case ...`；预测只读 metadata 与 shock 轨迹，评估才读参考
  内部场。500 mm 与其他半径同一接口。
- 空气质量数据先抽帧再抽帧内点；右边界只在 `D_s > c_inf` 时刻采样。
- 预测是“给定测得的 `R_s` 轨迹条件下的预测”，不是无需轨迹的自主跨半径激波
  预测。

## 对照实验合同（fixed-physical-v4）

受控实验只有 `experiment_protocol.py` 中的一套协议。旧的逐帧 ζ 预算、相对
缺测区间、综合分数、RMSE/覆盖率评价和 `r50_gap.yaml` 已删除，不得恢复。
实验命令为 `audit-data`、`build-split`、`check-split`、
`plan-experiments`、`run-experiment`、`run-matrix`、`evaluate-split`。

- 任务始终是“给定测得 `R_s(t)`/`dR_s/dt` 的同工况流场与接触面重建”；轨迹是
  共同外部输入，不是模型预测。
- 三种模型复用同一双网络、联合/交替训练器和物理损失。模式只由 `TermPlan`
  决定允许计算的损失类别。ANN、PINN w/o PDE、Full PINN 的空气与接触数据项
  都使用 `schedule_weights`: 0.9 余弦到 0.3，长度 3300，之后保持 0.3。
  日志保存实际数值系数和逐项贡献；禁用项为 0 且不构图。
- A/B/C 是固定物理测点集合。`station_id` 与 `physical_position_m` 仅由训练
  部分已知的物理位置派生并记录来源；缓存没有原始单元 ID 时不得伪称原始 ID。
  A=100%，B=50% 为 A 的子集，C=10% 为 B 的子集。禁止逐帧重新选点、邻近替代、
  插值、填值或重复原始行。逐帧状态分别记录缺失、原无效、重复歧义和有效。
- 原始观测集是缓存全表；允许集、候选批、各模型实际有效集和共同有效集必须用
  `(case_id, original_row_index)` 配合 cache SHA-256 区分。每轮日志记录候选
  行号、各变量实际行号/数量/摘要与失效原因。判定和损失使用同一掩码。
- 划分采用 70/15/15 连续时间块、三时间层、固定种子且互斥。A/B/C/D 共用
  时间划分、接触标签、结构、初始化、统计量、优化器、学习率、采样预算、训练
  更新数、验证集和测试集。统计量只拟合训练允许集。
- D 使用一个配置显式给出的闭物理半径区间 `gap.physical_interval_m`。同一
  区间对所有训练/验证帧生效；测试参考保留，按固定物理区间分区。未提供区间
  时正式 12 组计划硬拒绝，不得从旧 ζ 区间或测试结果推导数值。
- 独立正式进程不能逐轮知道另外两模型的预测域；身份和计划必须写入这一架构
  冲突，不能把独立训练宣称为强制共同有效训练。显式
  `PairedExperimentTrainer` 在同进程先预览三模型真实掩码、取交集、再更新，
  用于严格锁步场景；不得改变物理损失或伪造有效点。
- 唯一正式身份为 A1/A2/A3、B1/B2/B3、C1/C2/C3、D1/D2/D3；其中 1=Full
  PINN、2=PINN w/o PDE、3=ANN。计划必须恰好 12 个唯一项，一次训练一次。
- 正式评价只输出每变量逐帧
  `100*sqrt(sum((prediction-reference)^2))/sqrt(sum(reference^2))`。不输出
  三场平均、时间平均、综合分数、RMSE、覆盖率分数、排名或验证选模。参考范数
  为零或共同有效集为空时值为空并记录原因。测试只用 6600 轮最终模型。
- 跨模型比较、A1-D1、A2-D2、A3-D3 及 D 的区内/区外/完整区比较均按变量、
  帧和共同原始评价行计算。完整保存逐行预测、参考、掩码、状态、测点、时间和
  区域；逐帧 RL2 写 CSV。图表不得改回综合误差柱状图。
- validation 只做监控，不用验证误差挑选检查点或模型。测试只在固定预算完成后
  单独评价，训练循环不得读取测试。内部随机状态只保证复现与续训，不是实验
  变量；不增加重复种子矩阵或结果平均。
- `run-matrix` 只接受恰好 12 个唯一身份；完成检查必须核对计划轮数、身份、
  最终 checkpoint 版本/loop 和状态文件，短试跑不得冒充正式完成。汇总只按
  帧、变量和共同原始行生成结果，不生成综合评分或排名。
- manifest 版本 4、identity schema 3、checkpoint 版本 7、矩阵 schema 3、
  evaluation rule 5。旧版本产物必须硬拒绝。报告与数据阶段必须区分“源码
  实现”“自动化测试”“合成短训练”“真实数据验证”。

## 检查

```bash
python -m pytest -q
```

必须使用本仓库解释器并核对 `spherical_blast_pinn.__file__`。另需在新进程执行 README 的
标准 `.npz → build-cache → train → resume → predict → evaluate` 全链路。

测试通过不等于真实数据验证。
