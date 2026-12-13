# 仓库约定

核心实现位于 `src/spherical_blast_pinn/contact_air/`。主配置 `r50_joint.yaml` 使用联合训练，
交替训练的受控实验单独配置。两者共享 `ContactNet(t)->R_c` 与 `AirNet(zeta,t)->(rho,u,p)`，
几何为 `R_c(t) <= r <= R_s(t)`，`R_s` 是压力梯度识别出的外传空气激波。
前置为 CJ + JWL 等熵释放 + 空气 Hugoniot 匹配。

只保留这一套入口，不要重建第二套实现，也不要为兼容旧测试重新提供别名。

`README.md` 是方法、命令、数据状态和已知差异的权威说明。

## 不得改变的物理选择

- 时间 `t` 是物理秒；`t0=t_sep+epsilon`。
  主配置 `networks.time_input: zscore` 使用训练帧的时间均值和总体标准差。
  其他配置可使用 `legacy` 或 `similarity`。`legacy` 使用
  `x_t = t / time_reference_s`；显式 `similarity` 使用
  `T_star=case.time_scale=R_sep/u_a_sep`、`theta=(t-case.t0)/T_star`、
  `x_t=theta/similarity_input_divisor`（默认 divisor=64.0，仅作数值缩放，
  不得按各例 `t_end` 或验证误差选择）。缩放必须留在
  自动求导图内，激波轨迹、速度、PDE 和边界条件仍按秒，速度仍是 m/s。
  检查点记录模式、原点规则、尺度规则和 divisor；模式或 divisor 不一致必须
  拒绝续训/预测，旧检查点只能按 legacy 解释。
- 前置保留 CJ 状态、JWL 等熵释律、空气强冲击/精确 Hugoniot 匹配、
  `R_sep=R0 V_sep^(1/3)`、`t_sep` 和 `C` 的来源。不要替换成另一套前置能量。
- 初始薄层：

  ```text
  epsilon = R_sep / [epsilon_denominator_factor * (D_s_sep - u_c_sep)]
  t0      = t_sep + epsilon
  Rc0     = R_sep + u_c_sep * epsilon
  Rs0     = R_sep + D_s_sep * epsilon
  ```

  `epsilon_denominator_factor` 是配置值，参与计算。固定
  `epsilon_s` 输入拒绝。`D_s_sep > u_c_sep`、`epsilon > 0`、初始厚度为正都是
  硬检查。
- AirNet 初值只在 `0 < zeta < 1` 使用分离态 `(rho_a_sep,u_a_sep,p_a_sep)`。
- 右边界是有限马赫数 RH 波后状态；`D_s > c_inf`、`M_s > 1` 才能进入该项。
  不恢复静止环境 `rho_inf/0/p_inf`。
- ContactNet 初值只约束位置。
- 接触区间取与爆心主产物区外缘相连混合段的**实际单元边界**；不使用
  `alpha=0.5` 单点。不计算、不返回也不缓存区间中点；训练对象只有
  `[R_c,low, R_c,up]`。
- ContactNet 压力闭合用与前置一致的相对比容
  `V=V_sep (R_c/R_sep)^3`；不要与有量纲 `1/rho` 混用。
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
- 激波只用 `-dp/dr` 正峰；不跨缺失点/混合带/几何缺口；要求压缩方向、距接触
  带距离、相邻有效帧外传。位置重复是 plateau，不是向内运动；位置严格回退
  拒绝。不自动跨失败帧插值，不暗中平滑。
- 事件对齐：`t_model = t0 + (t_data - t_event_data)`。事件帧必须**不早于**
  理论 `t_sep`；窗口内没有合格后续帧时明确报错，不退回旧帧。搜索窗口只作
  定位指导；原始时间/帧号/偏移必须保存；不缩放帧距、不平移半径。原始时间
  保持不变，模型时间仍执行该事件偏移。
- `ShockTrajectory` 用 PCHIP；单点无速度，两点只有区间平均速度；不外推。分段
  系数用 SciPy 预处理，运行时用 PyTorch 求值和解析导数；不得 detach `t` 后
  转 NumPy 查询并声称自动微分完整。

## 模型与损失契约

- R50 联合训练的网络结构与 `bounded_rs` 映射见 [模型设计](docs/single_radius_r50_design.md)。
  smoke 可显式缩小并标明是工程配置。
- `sigmoid_rs` 配置使用 `R_c = R_s sigmoid(raw)`，
  `R_c_dot = D_s s + R_s s(1-s) raw_t`；`L=R_s-R_c` 必须为正，不 clamp 厚度。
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
- loop 日志包含三个归一化空气 PDE 分项（`pde_*_normalised`）；它们只用于
  记录，不得改变损失、采样或梯度，也不得引入随机数调用。
- 接触区间监督权重 `training.contact_data_weight`（默认 1.0）只乘
  `lambda_data * L_c_data`；初值、界面、空气数据和 PDE 权重不变。历史记录保留
  实际权重。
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
  拒绝。检查点 `contact_data_weight` 与当前配置不一致也必须拒绝续训；旧
  version 4 检查点整体拒绝，不按缺字段默认值解释。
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
- `scripts/record_baseline.py` 和 `scripts/diagnose_contact_gradients.py` 是只读
  工具：前者记录代码/配置/缓存指纹/检查点/环境。后者必须区分
  `--mode training`（正式 10 训练算例预算与采样顺序，用于整体判断）和
  `--mode stratified`（早/中/晚窗口的补充定位；初值仍在 `t0`，空窗口明确
  不可评估，不能回退全时段）。静态梯度先对 10 个算例的损失取平均再求加权
  梯度；`--adam-trials` 从检查点内存副本做独立单步更新，不得改文件。参考指标
  必须同时给出算例等权 `macro_mse/rmse` 与帧数加权 `pooled_mse/rmse`，覆盖率
  用整数 `covered_count` 累加，禁止 `int(coverage*n)`。三分位边界只归入一个
  分段；空算例/分段标为不可评估，不能当零。零梯度方向标为不可定义；非有限
  梯度、静态/Adam 失败、缺少优化器状态或检查点哈希变化必须返回非零。汇总
  脚本同样不得用 None/NaN 参与统计，源诊断失败时汇总必须非零并标记。

- `scripts/contact_fullcontact_pair.py` 是配对单步诊断：A 用正式随机接触标签，
  B 用全部合法训练接触标签（每例均值、算例等权）。A/B 必须从同一检查点、
  同一非接触批次、同一 AirNet 更新开始，只替换 contact_data 标签；全标签
  预先生成，不额外消耗随机数；每个 A/B 对独立恢复检查点，检查点不得改写。
  验证算例不进入梯度或固定参考。A/B 的随机批次损失与全标签损失不能当作同一
  集合的数值比较。汇总按配对差值分种子、合并报告，不得只挑有利种子。
  汇总必须使用实验清单核对预期文件、检查点/配置哈希、种子和试验数，并核对
  requested/completed/failed 与 trials 实际状态、编号唯一性和逐例全标签非空；
  不能只信源文件 `ok=true`。参考帧数从记录计算，分别报告独立集合与累计评估点；
  共同 A 标签只作补充，不作为 B 优劣的独立否决条件。

- `scripts/run_contact_objective_ablation.py` 是诊断专用的 ContactNet 目标
  消融：`contact_update(objective="contact_data_only")` 只把
  `lambda_data * contact_data_weight * L_contact_data` 放入反传目标；
  PDE/IC/interface 仍计算并逐 step 记录，但不参与反传。默认
  `objective="full"` 不变；不得把该模式设为正式训练默认，不得用于模型选择。
  它仍使用正式随机接触采样，不替换成全标签，不取区间中点。`AirNet` 阶段
  完全复用正式实现；ContactNet 阶段保持梯度隔离和两个优化器历史。

- `scripts/contact_fullcontact_pair.py --analysis direction` 是实际 Adam 方向
  诊断（汇总 `scripts/summarize_contact_adam_direction.py`）：每个检查点/种子
  固定 20 个独立配对单步，沿用 B 全标签路径。记录四项加权梯度及总和、真实
  Adam 更新、`gC·δ`/`gJ·δ`、实际 C/J 变化、同方向 `a=1,1/2,1/4,1/8` 的内存
  副本评估和中心差分。若 `gC·δ` 为正，按实际 Adam 公式重构 δ，并在固定本次
  二阶矩分母下把分子拆成历史一阶矩与当前四项贡献；这是代数分解，不是删除
  某项重跑的因果实验。梯度裁剪、非零 weight_decay、AMSGrad、maximize 等
  不支持项必须明确拒绝。参数插值后必须恢复参数、优化器状态、AirNet 和 RNG；
  非目标网络保持冻结；检查点哈希不得变化。
- 全帧编排与参考数据审计脚本（`prepare_fullframe_data.py`、
  `audit_reference_data.py`、`summarize_fullframe_data.py`、
  `check_similarity_progress.py`）及 `reference_audit_fullframes.yaml` 已于
  2026-11-23 删除。不要恢复它们。
- `predict/evaluate --case ...`；预测只读 metadata 与 shock 轨迹，评估才读参考
  内部场。500 mm 与其他半径同一接口。
- 空气质量数据先抽帧再抽帧内点；右边界只在 `D_s > c_inf` 时刻采样。
- 预测是“给定测得的 `R_s` 轨迹条件下的预测”，不是无需轨迹的自主跨半径激波
  预测。

## 对照实验合同（2026-12）

受控 `ann / no_pde / full` 实验接入同一 `AlternatingTrainer` 和同一个
CLI，不新增第二套物理模型、训练器或参数解析。命令：
`audit-data`、`build-split`、`check-split`、`plan-experiments`、
`run-experiment`、`run-matrix`、`evaluate-split`、
`summarize-experiments`。

- 任务始终是“给定测得 `R_s(t)`/`dR_s/dt` 的同工况流场与接触面重建”；轨迹是
  共同外部输入，不是模型预测，不得表述为自主激波预测。
- split manifest 是版本化文件，记录代码/数据/配置指纹、稳定帧/观测/接触 ID、
  求解区间、块划分、固定验证/测试点、100 个固定物理半径传感器和三档嵌套
  子集。A/B/C 的 100/50/10 指传感器数，不指逐帧随机记录数；训练中不得重新
  抽样空间位置。100% 集合必须覆盖每个候选训练空气帧，且不读取验证/测试标签。
- 划分按连续帧块和早/中/晚时间层固定种子生成；训练/验证/测试互斥；`t0`
  帧强制在训练块，共同初始条件记录不作为验证/测试标签。
- 标签限制只替换观测池/接触标签表，**不得**用 `subset_frames` 重算或缩短
  `t_end`；给定 `R_s/D_s`、初始几何和 PDE 采样范围保持不变。
- 三模式只通过 `TermPlan` 关闭项：`ann` 只保留空气 MSE 和接触区间数据项；
  `no_pde` 只关闭 PDE 残差；`full` 保持原语义。禁用项不构建计算图；关闭 PDE
  不得删除初值、右边界或界面约束。三组统一采用主 PINN 架构/映射/归一化/
  优化器/采样预算和 6600 轮训练；ANN 的普通数据项不乘数据/PDE 余弦权重。
- `full` 默认路径必须与旧行为一致：不传 term plan 时仍使用原组合函数和原
  采样调用顺序；按用途分离的 RNG 只在实验模式启用。
- 零梯度要与图断开区分：目标网络有梯度张量但全零时可记录并跳过该阶段
  `step`；梯度全 `None`、非有限、泄漏到非目标网络仍硬失败。不得虚构损失或
  扰动参数制造梯度。
- 验证/测试点由 manifest 固定，不随模型改变；各模型用自身预测 `R_c`
  映射坐标，不用参考区间中点；域外/非有限/求值失败分别计数，不删分母、不填
  零、不 clamp。验证选模 score 只等于 `mean(RL2_rho, RL2_u, RL2_p)`；接触
  误差、命中率、覆盖率和训练耗时只独立报告，不得混入该排名。
- 正式评价只有一个协议 `final_epoch`：每个观测条件与模型组合只训练一次，
  完成计划中的 6600 轮后评价该次最终模型。正式实验只产生一个结果模型；
  中间训练状态仅服务于断点续训。
- 测试只在固定训练预算完成后单独评价；训练循环不得读取测试集。验证与测试
  结果按每个时刻的相对 L2 计算后对时刻取等权平均，逐变量报告。覆盖率、
  域外/非有限/求值失败计数必须与误差同时报告，不能 clamp、填零或静默删除。
- 正式实验不把随机数起点作为实验变量，不比较或报告多起点重复；内部随机状态
  只保证可复现和续训。最终表每个“观测条件 × 模型”组合恰好一行，不输出重复
  训练均值或标准差。
- 汇总必须核对每份报告的 experiment_id、manifest digest、split、checkpoint
  （必须是最终训练状态、`checkpoint_role=final`）、固定评价点数量和 gap
  移除数量；还必须重新计算 `checkpoint_sha256`，核对检查点内部
  loop/身份/目标轮数与报告一致；任一不匹配都拒绝汇总并非零退出，检查点内容
  变化后旧报告必须重新评价。
- `run-matrix` 不能只看 `state=completed`：以计划 `target_loops` 为正式轮数
  基准，要求身份文件、可加载的最终检查点、metadata 与检查点内部目标/完成
  轮数一致，且 `loops_completed == target_loop`；空目录、1 字节/损坏检查点、
  `--max-loops` 短试跑都不得当作完成。否则记录失败或按同一身份续训，不得
  静默跳过。
- 实验检查点包含模式、预算、划分 digest、内部随机状态、网络/权重策略、初始化
  指纹、两个优化器、全部 RNG 和标签访问状态；身份或数据不匹配必须拒绝续训。
  不加载不匹配的检查点。
- gap 实验固定内部**物理半径区间**，所有时刻进入该区间的固定传感器同样从训练
  和验证中移除；缺口外另设固定验证点。固定测试评价点按半径划分为 inside/outside，
  并同时报告 full-test、outside 和缺口内误差；缺口内标签不得进入训练。
  激波轨迹、接触标签、初值/边界仍在，只能称“连续缺失空气观测重建”。
- 新实验输出使用独立根目录；已有目录身份不符时拒绝覆盖。批量汇总必须核对
  预期实验清单、身份、报告完整性和缺失/失败，不能只汇总成功文件。

## 检查

```bash
python -m pytest -q
```

必须使用本仓库解释器并核对 `spherical_blast_pinn.__file__`。另需在新进程执行 README 的
标准 `.npz → build-cache → train → resume → predict → evaluate` 全链路。

测试通过不等于真实数据验证。
