---
name: ariadne-reduction
description: Reduce Bruker or Rigaku single-crystal X-ray diffraction frames through spot curation, geometry checks, reindexing, multi-domain/twin diagnosis, integration and absorption correction to INS/HKL, then hand off to solve-single-crystal. Use for raw-frame reintegration or unmerged-observation rescaling; corrected HKL-only structure solution belongs to solve-single-crystal.
---

# Ariadne 单晶衍射数据还原

用简体中文。先确定用户要解决的结构问题，按输入证据选择起点、算法、对照和停止条件。复用已有合格中间结果，诊断失败时回到最能检验原因的一步。完整解析任务在交接就绪后继续 `solve-single-crystal`。

## 选择路径

在全新工作区保存源文件清单、复制件和派生物，保留原件和权限。按测量内容识别厂商文件、校准帧及扫描顺序，归档在工作区安全解包。

- **连续原始帧**。核对波长、探测器、像素、增益与过载、测角轴与符号、温度、扫描连续性和标定。用 dxtbx 读帧并确认几何后进入指标化与积分。补齐缺失元数据。
- **未合并观测**。依据批次、几何和方向余弦选择重缩放及吸收校正，保留原积分来源。
- **已校正 HKL**。交下游解析。仅有 CIF/RES 时做结构诊断。

[工作区和状态记录](references/workflow.md) 定义脚本契约。用绝对路径执行 `python3 scripts/workflow.py init INPUT JOBS_ROOT --sample NAME`。连接 MCP 时先查 `capabilities` 与 `analyses` 的输入角色，按需使用 `create_job`、`start_operation`、`inspect_job`、`read_artifact`、`record_acceptance`。跟踪 operation id，按实测证据接受结果。也可用 `workflow.py run` 与 `accept` 记录各次尝试。每阶段默认三次，按用户预算调整。

按 [后端](references/backends.md) 和 [源码扩展](references/source-extensions.md) 选择实际可用工具。优先读取 `SCXRD_RUNTIME_CONFIG`，`scxrd-env` 提供原版 DIALS，`ariadne-env` 提供扩展版。明确选择实验算法。按需结合 cctbx、FabIO、Gemmi，或已授权且可用的 APEX/SAINT、SADABS/TWINABS、CrysAlisPro。核实版本、命令和参数。

## 依据观测更新判断

- **寻峰与指标化**。保留全量峰表和帧质量，以可追溯的子集测试低对称起点。记录冰环、信噪、峰宽和剔除原因，用原表复查弱点、小晶畴和卫星点。比较几何、RMSD、强度相关、约化晶胞、未解释点和消光，基变换同步到矩阵与 HKL。用 `dials.python scripts/dials_tools.py` 的 `harvest`、`summary`、`plot`、`scale-audit` 查看数据。按 experiment 映射晶畴，真实倒易层面由像素重建。
- **多晶格**。依据[孪晶证据](references/twins.md)区分取向、孪晶、异相、调制和无序。用[分域工具](references/domain-finder.md)生成候选，逐组在三维残差与独立锚点上检验，保留原点和多归属。限定 `search_domains.py` 时间与索引预算，已有质心方差可用 `q-export --with-covariance`。按[多晶格模型](references/probabilistic-multilattice.md)用 `propose_hypothesis` 记录 parent 和证据，`start_analysis` 比较匹配与精修。统一观察表、几何、标定和留出行，标明留出从哪一步开始。匹配权重表示几何支持。
- **积分**。从静态精修起，连续漂移且覆盖足够时比较 scan-varying，跳变处切段。检查质心、轮廓、背景、过载和跨帧截断。按[算法依据](references/algorithm-upgrades.md)选择单源 EM、位置扰动或计数噪声模型。复合点用[像素联合积分](references/overlap-integration.md)比较局部与 pooled 轮廓。保留 signed-WLS 和负强度，NNLS 或 Poisson 按测量模型选择，Poisson 要求真实计数、增益偏置和零读出噪声证据。保留边界区间、可辨识总量、完整协方差与行映射。
- **校正和输出**。按[全局缩放](references/global-scaling.md)核查吸收、衰减、秩、残差与异常值，按扫描角、壳层和晶畴比较，保留校正前后未合并观测、Friedel 对和拒绝记录。复合观测核实 `partiality_policy=already_full_profile_amplitude`。优先原生导出同名 INS/HKL 和报告，保存 CELL、变换、校正及组成依据。标识待替换的解析占位项。

## 交接

按[交接契约](references/handoff.md)运行 `workflow.py handoff JOB --solution-ins SOLVE.ins --solution-hkl SOLVE.hkl`。非面网孪晶另传 `--refinement-ins TWIN.ins --refinement-hkl TWIN.hkl`。仅在真实观测组、同相证据、`phase_relation=same_phase_supported` 和合格高斯误差成立时用 `export_hklf5.py` 输出精修数据。SHELXT 用可信 HKLF 4。证据不足时保存中间成果和缺项，依据下游反馈在新分支复核。记录每步的命令、版本、输出和接受依据。参见[设计来源](references/sources.md)。
