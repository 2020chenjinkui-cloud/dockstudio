# DockStudio 事件 Schema（events.jsonl）与 audit.zip 结构

每个项目根目录一条 `events.jsonl`（数据目录下 `projects/<pid>/events.jsonl`；受体/配体
准备产生的事件记在伪项目 `_prepared` 下）。每行一个 JSON 对象：

```json
{"ts":"2026-10-11T12:34:56.789+00:00","actor":"user","action":"job.created","subject":{"kind":"job","id":"a1b2c3d4"},"payload":{"engine":"vina","box":{"center":[13.0,22.4,5.5],"size":[22.5,22.5,22.5]},"params":{"exhaustiveness":4},"env":{"python":"3.12.0","rdkit":"2026.03.6","meeko":"0.8.0","openbabel":"3.1.1","platform":"Windows"},"input_sha256":{"receptor":"...","ligand":"..."}}}
```

| 字段 | 说明 |
|---|---|
| `ts` | ISO8601 UTC（毫秒），附加一次性 |
| `actor` | `user`（API 动作）/ `system`（队列/worker 生命周期） |
| `action` | 见下表动作全集 |
| `subject` | `{kind, id}`，产生对象 |
| `payload` | 动作相关全量数据，用于 agent 审计 |

## 动作全集

| action | subject | payload 关键字段 |
|---|---|---|
| `project.create` | project | `name` |
| `project.delete` | project | `name`（记录在 .trash- 副本） |
| `receptor.prepared` | receptor | `filename, original_sha256, n_chains, chains, n_cocrystals, cocrystals[], warnings[]` |
| `receptor.flex_variant` | receptor | `parent_id, flex_residues[]` |
| `ligand.prepared` | ligand | `source, smiles, n_rotatable, name` |
| `library.prepared` | library | `name, n_ligands, n_failed, filename` |
| `job.created` | job | `engine, receptor_id, ligand_id, box, params, batch_id, env(EnvFingerprint), input_sha256{receptor,ligand}` |
| `job.started` | job | `engine`（actor=system） |
| `job.completed` | job | `top_affinity, n_poses`（actor=system） |
| `job.failed` | job | `error`（用户可读中文，actor=system） |
| `job.canceled` | job | 空（actor=system） |
| `batch.created` | batch | `name, total, receptor_id, engine, ligand_ids[]` |
| `batch.canceled` | batch | 空 |
| `batch.completed` | batch | （终态聚合，未单独发，使用 GET /api/batches 查询） |
| `rescore.created` | rescore | `job_id, pose_indices[], msa_server_used` |
| `rescore.completed` | rescore | `n_results, results[]` |
| `rescore.canceled` | rescore | 空 |

文件层保证：同路径 append 走加锁 + O_APPEND，恶意并发行可能被截断（崩溃残留），
消费端必须容忍非 JSON 行（`read()` 自动跳过）。

## audit.zip 结构

`GET /api/jobs/{jid}/audit.zip`，文件名 `audit-<jid>.zip`：

```
audit.zip
├── snapshot.json     # {"job": <job.json 全量，含 env>,"inputs":{"receptor": "<sha256>","ligand":"<sha256>"}}
├── events.jsonl      # 该 job（及其项目）相关事件，按时间顺序
├── engine.log        # 引擎 stdout+stderr 原文
├── receptor.pdbqt    # 进 run 目录中的受体输入（存在才装）
├── ligand.pdbqt      # 配体输入（存在才装）
├── out.pdbqt         # vina 输出全部姿态（存在才装）
└── report.md         # 事理链 Markdown（见下节）
```

## report.md 内容结构（发给 agent 复核）

1. **起始终起**：项目/任务/创建-开始-结束时间/状态/错误。
2. **输入**：receptor_id/ligand_id、各输入 SHA256（如其前缀）。
3. **环境指纹**：python/rdkit/meeko/openbabel/platform（复现对照）。
4. **盒子与参数**：center/size、engine/scoring/exhaustiveness/num_modes/energy_range/cpu/seed。
5. **姿态打分**：全部 pose 的 affinity 与 RMSD 区间。
6. **事件序列**：每条事件的 ts/action/actor/payload 摘要。
7. **免责声明**：打分仅作相对排序，AI 复核为独立预测，不代表实测亲和力。

## 审计建议

- 复现对照：先比 `env` 与 `input_sha256`；不一致=输入/环境已变。
- 争议姿态：用 `GET /api/jobs/{jid}/crystal_rmsd?pose_index=N` 与共晶构象做正交校验
  （重对接 rmsd<2Å 视为高质量，2-4Å 可接受，>4Å 警惕）。
- 侧信道：当 `msa_server_used=true`，上游蛋白序列已发送至公共 ColabFold MSA 服务器。

---

## 五、P0 正确性修复审计扩展（P0a-1..5 / P0b-6..7）

> 本节只追加 P0 新增的交付物、字段与验收纪律，不修改既有章节的历史定义。其中 T5 的 `funnel.csv` `key,value` 两列契约保持不变；化学型留存率由独立表 `funnel_by_chemotype.csv` 承载。下文字段名均以当前代码常量为准。

### 5.1 交付包新增产物与兼容语义

在第三节所列标准交付包之外，P0 运行还会写入或按开关写入以下产物。旧文件名、旧列不删除；`--no-report-all` 是真正的“不产出”开关，不是先写后删。

| 产物 | 层级 / 触发条件 | 审计用途与关键约束 |
| :--- | :--- | :--- |
| `full_library_scores.csv` | 筛选输出目录；`--report-all` 默认开启，`--no-report-all` 跳过 | 每个实际进入 docking 池、且在 checkpoint 中有 tier-1 记录的配体一行，不受 Top-N 漏斗裁剪。没有 tier-1 记录的未运行分子不伪造行，保留在 `funnel.csv` 的 `aborted` 统计中。 |
| `funnel_by_chemotype.csv` | 筛选输出目录；每次 finalize 均尝试写出 | 四类化学型的分层数量与留存率；即使某类为 0 也保留该行。独立于 `funnel.csv`，不改变 T5 既有解析。 |
| `eliminated.jsonl` | 筛选输出目录；首次记录淘汰时创建 | 逐配体淘汰账本，独立于 `checkpoint.jsonl`。不能把淘汰行混入 checkpoint，否则 resume 会把未完成分子误判为已完成。 |
| `export_status.json` | 筛选输出目录；finalize 时写出 | 持久化导出结果：`report_all`、全库表与化学型表的 `ok/path/rows/error`；跳过全库表时另有 `skipped=true`。全库表导出失败是硬失败，CLI 非零退出且 `verify` T5 失败；化学型表失败为告警。 |
| `library.json` | 配体库目录 | `PreparedLibrary` 摘要与 `manifest`，含 pH、大环模式、预处理计数；不复制完整 `ligands` 数组。 |
| `library_manifest.json` | 配体库目录 | 完整逐配体元数据（`ligands[]`），用于恢复 SMILES、`qc_profile`、`parent_ids/parent_names` 等审计信息。 |

`PreparedLibrary.manifest` / `library_manifest.json` 的 P0 相关顶层键：

| 键 | 含义 |
| :--- | :--- |
| `raw`、`desalt`、`dedup`、`chiral_failed`、`prep_failed`、`prep_timeout` | 主条目预处理计数；`dedup` 是数量，策略另见 `dedup_mode`。 |
| `n_derivative_timeout` | 衍生体（aglycone / stereoisomer）Stage 2 watchdog 超时数量；与主条目 `prep_timeout` 分桶，衍生体超时不改变主条目的 ready / 失败计数。 |
| `prep_workers`、`prep_timeout_seconds`、`stage2_watchdog` | 实际并行槽数、单分子超时预算、是否真正启用 fork watchdog。串行或无 fork 回退时 `stage2_watchdog=false`，不能宣称有超时保护。 |
| `dedup_mode` | `inchikey`（默认，独立于 TCM 模式）或 `none`。 |
| `min_heavy`、`max_heavy` | 重原子尺寸过滤边界。 |
| `physiological_ph` | 本次库制备使用的 pH；`null` 表示关闭 pH 校正、保留中性标准态。 |
| `macrocycle_mode` | 本次实际使用的大环模式：`rigid` / `flexible` / `auto-split`。 |
| `n_aglycone_merged` | 跨母体合并为一个苷元而移除的重复衍生物数量。 |
| `n_ligands`、`n_aglycone_generated`、`n_stereoisomer_generated`、`n_ready` | 实际输出配体数、额外进入 docking 池的衍生物数、立体异构体衍生物数、就绪母体数；衍生物不重复计入 `n_ready`。 |

### 5.2 `full_library_scores.csv`：全库打分、正亲和力与 CSV 加固

编码为 **UTF-8 with BOM**，所有字段使用 `csv.QUOTE_ALL`；文本列经过公式注入中和，但**不得**给文本 ID 加 `="..."` 前缀，也不得把数值列改成带前导单引号的文本。读取端使用 `utf-8-sig`，按字符串读取 ID 列。

| 列名（顺序固定） | 语义 |
| :--- | :--- |
| `Ligand_ID` | 配体 ID，始终按文本处理；防止 `40091e33` 被 Excel 改成 `4.01E+37`。 |
| `Name` | 配体名称；元数据缺失时回退为 `Ligand_ID`。 |
| `Derivative_Type` | `original` / `aglycone` / `stereoisomer`。 |
| `Parent_ID` | 向后兼容的首母体 ID；共享苷元为第一个母体。 |
| `Parent_IDs` | **JSON 数组文本**，包含全部母体 ID，按发现顺序去重；原始分子为 `[]`。不得存名称，也不得用空字符串代替 `[]`。 |
| `Tier1_Affinity` | tier-1 对接亲和力；固定三位小数，保留为可解析数值。 |
| `Tier2_Affinity_Mean`、`Tier2_Affinity_Std` | tier-2 多 seed 均值 / 标准差；固定三位小数，缺失为空。 |
| `Tier2_RMSD_Seed` | tier-2 跨 seed 构象 RMSD；固定三位小数，缺失为空。 |
| `Tier2_Converged` | `1` / `0`；无 tier-2 记录时为空。 |
| `Reached_Tier3` | `1` / `0`，按 tier-3 checkpoint 是否存在判定。 |
| `Status` | 仅四种：`dock_failed`、`tier1_only`、`tier2`、`tier3`。 |

**正亲和力契约（P0a-3）**：`affinity > 0` 一律按失败对接处理，和 `900.0` 哨兵 / 缺失姿态走同一 `_mark_dock_failed` 路径；`Status` 为 `dock_failed`，`eliminated_by` 也为 `dock_failed`，明细 `detail.reason="unphysical_positive"`。它不参与 SILE 排名、收敛判定、tier-2 回退池或张力校正均值。**`unphysical_positive` 不再是 `Status` 词**，不得把正值作为有效命中导出。`affinity == 0` 不是正值，仍按代码的物理可用规则处理。

数值单元格由 `_fmt_num` 固定三位小数，**不能**改成 `%g` / `str(float)` 的科学计数法，也不能为了防 Excel 改写而破坏 `float(cell)`。物理有效分数按亲和力升序排在前面，失败 / 正值行排到表尾。

### 5.3 `funnel_by_chemotype.csv`：分层留存率

编码为 UTF-8 BOM + `QUOTE_ALL`，固定四行，顺序为 `plain`、`glycoside`、`aglycone`、`macrocycle`。判定优先级为 **aglycone > glycoside > macrocycle > plain**；`derivative_type="aglycone"` 或 `_aglycone` ID 后缀判为 aglycone，`qc_profile.is_glycoside=true` 或 `_glycoside` 后缀判为糖苷，其余再看 SMILES 中是否存在 `>=12` 元环。元数据缺失时仍用 ID 后缀判定，不丢计数。

| 列名 | 语义 |
| :--- | :--- |
| `Chemotype` | 上述四类之一。 |
| `N_Input` | 输入该化学型的配体数。 |
| `N_Tier1_Scored`、`N_Tier2_Scored`、`N_Tier3_Scored` | checkpoint 中各 tier 的分子数。 |
| `N_Delivered` | 最终交付候选数。 |
| `N_Dock_Failed` | 失败对接数，与 `n_dock_failed` 桶一致。 |
| `N_Eliminated` | 有审计记录的漏斗 / QC 淘汰数；`dock_failed` 不计入此列。 |
| `Retention_Tier1`、`Retention_Tier2`、`Retention_Tier3`、`Retention_Delivered` | 对应 `N_* / N_Input`，固定四位小数；`N_Input=0` 时为空，不制造 `0/0`。 |

`N_Eliminated` 对账必须使用 checkpoint 加 `_eliminated_by` 状态或 `eliminated.jsonl`。直接调用导出函数而不传 `eliminated_by` 会得到 0，**不代表历史淘汰真的为 0**。

### 5.4 `eliminated.jsonl`：八值词表、失败原因与 resume

每行一个 JSON 对象：

```json
{"ligand_id":"a1b2c3d4","eliminated_by":"tier2_strain","detail":{"tier":2},"timestamp":"2026-12-02T05:00:00.000+00:00"}
```

| 字段 | 语义 |
| :--- | :--- |
| `ligand_id` | 字符串配体 ID。 |
| `eliminated_by` | 只能取下面八值之一。 |
| `detail` | 原因明细；可含 `tier`、`reason`、`alert` 等。 |
| `timestamp` | ISO8601 UTC 时间。 |

| `eliminated_by` | 含义 / 典型明细 |
| :--- | :--- |
| `tier1_sile` | tier-1 SILE 排名淘汰。 |
| `tier2_strain` | tier-2 张力能阈值淘汰。 |
| `tier2_convergence` | tier-2 多 seed 收敛判定失败。 |
| `tier2_ratio` | tier-2 比例 / 上限裁剪。 |
| `dock_failed` | 对接失败、哨兵、缺姿态，或正亲和力；正值明细 `reason="unphysical_positive"`。它单独计入 `n_dock_failed`，不是普通漏斗淘汰。 |
| `posecheck_bond_length` | 已测得键长异常，复用既有 **1.9 Å** 单键上限；不是新增 2.5 Å 阈值。 |
| `posecheck_unavailable` | 姿态无法测量：文件缺失、解析 / 还原失败、零构象、`check_pose` 异常等。与“已测得键长失败”严格区分。 |
| `prep_timeout` | Stage 2 单分子 3D 构象生成超时，由 watchdog 终止；不是化学制备失败。 |

`FUNNEL_ELIMINATED_BY` 是上述八值减去 `dock_failed`。`posecheck_gate` 默认 `error`：`posecheck_bond_length` 与 `posecheck_unavailable` 都阻断，候选不进 Tier 3 / 最终表，并写账本；`warn` 只写 `Alerts` 不拦截。其他 PoseBusters 规则仍为告警。空姿态、零构象、resume 时姿态文件缺失均不得静默放行。

**resume 规则**：`run()` 从 `eliminated.jsonl` 读取历史映射并恢复到 `_eliminated_by`，**首条有效记录优先**；同一配体的后续重复记录不覆盖原原因。坏行、缺字段行、未知 `eliminated_by` 行会 warning 后跳过，不能让审计文件破坏运行，也不能擅自扩充词表。账本不进入 checkpoint 的 `by_id`。因此 resume 后 `funnel_by_chemotype.csv` 的 `N_Eliminated` 不会因只读取分数 checkpoint 而丢失。

### 5.5 `prep_timeout`：watchdog 与质量守恒

`prep_timeout` 是独立损失桶，与 `prep_failed` 分开：

```text
n_raw - (n_desalt_fail + n_dedup + n_chiral_fail + n_prep_fail + n_prep_timeout) == n_ready
```

- 仅在 POSIX 且 `prep_workers > 1` 时启用 fork watchdog；`prep_workers <= 1` 或无 fork 时走串行路径，`stage2_watchdog=false`。
- `prep_timeout_seconds <= 0` 关闭 deadline，日志必须明确告警，不能把关闭超时当成保护生效。
- 超时子进程被杀死并回收；部分帧、EOF、崩溃都不能让父进程永久阻塞，也不能被算作成功结果。
- 库级 `funnel.csv` 写入 `prep_timeout,<count>`，`verify` T5 将该桶计入总损失。
- `eliminated_by=prep_timeout` 是审计词表的一部分；当前 runner 的逐分子筛选账本并不为每个库预处理超时伪造 ligand 记录，库级计数与失败明细以 `PreparedLibrary.failed[].bucket="prep_timeout"`、manifest 和 `funnel.csv` 为准。
- 质量守恒使用显式 `PreparationError`，不能依赖会被 `python -O` 剥除的 `assert`。

### 5.6 大环模式、路由审计与 `conf.txt`

大环的化学型定义仍为 **SMILES 最大环尺寸 `>=12`**。`macrocycle_mode` 三态为 `rigid` / `flexible` / `auto-split`：

| 模式 | 准备与路由语义 |
| :--- | :--- |
| `rigid` | 仅对实际含 `>=12` 环的分子启用 `MoleculePreparation(rigid_macrocycles=True)`；大环保留主引擎。7–11 元环不被重新分类或刚性化，仍保持 Meeko 默认准备。 |
| `flexible` | 保留 Meeko 默认开环，**整个筛选所有配体只走 Vina**，不仅是大环。 |
| `auto-split` | 产品默认；非大环保留用户选择的主引擎，大环路由到 Vina 并单独记账。**路由成功不等于下游可用**，`G0/CG0` pose 仍需闭环重建。 |

`ScreeningConfig.macrocycle_mode` 和 CLI 的 `DEFAULT_MACROCYCLE_MODE` 为 `auto-split`。`prep/macrocycle.py` 的 `DEFAULT_MACROCYCLE_MODE="flexible"` 只是保持既有 Python API 调用行为的兼容默认；库制备和 runner 必须显式传入模式，不能把这个 API 兼容默认误写成产品默认。非法模式是配置错误，必须 fail closed，不得静默回退。

`conf.txt` 新增一行，旧解析器宽松兼容：

```text
macrocycle_mode = auto-split
```

checkpoint 的 tier-1 / single-tier 记录新增以下持久化字段，不能只写日志：

| 字段 | 语义 |
| :--- | :--- |
| `macrocycle_mode` | 本次运行模式，取值同上。 |
| `routed_engine` | 该配体**实际**对接使用的引擎；优先采用已发生的实际路由记录。 |
| `is_macrocycle` | `true` 仅表示 SMILES 存在 `>=12` 元环。 |
| `requires_vina` | 实际 prepared PDBQT 含 `G0/CG0` 伪原子，因此只有 Vina 可对接。文件不可读时保守为 `true`。 |
| `separate_macrocycle_accounting` | 仅 `auto-split` 且 `is_macrocycle=true` 时为 `true`。 |

**7–11 元环边界**：它仍可能带 `G0/CG0`，所以 `is_macrocycle=false` 但 `requires_vina=true`，必须走 Vina；不能为了路由方便把 `is_macrocycle` 改成 `true`。任何模式中，只要实际 PDBQT 含 `G0/CG0`，都不能派发到不兼容的 Uni-Dock/GNINA。

### 5.7 G0/CG0 闭环重建与 GNINA `score_only` 验收纪律

- 含 `G0/CG0` 的 pose 优先用 Meeko `PDBQTMolecule(..., skip_typing=True)` + `RDKitMolCreate.from_pdbqt_mol()` 重建闭环，保留真实对接坐标；不得回退到 2D 模板坐标。
- 重建失败或拓扑与配体模板矛盾时，姿态**不可测量**，注入 `POSECHECK_qc_unavailable`，默认 `error` 下记 `posecheck_unavailable`。告警明细可含 `MACROCYCLE_RECONSTRUCTION_FAILED` / `MACROCYCLE_TOPOLOGY_MISMATCH`。
- 闭环重建只恢复拓扑，不修复真实断键。Virginiamycin M1 的约 `19.04 Å` 长键必须保持可测量，再由 `posecheck_bond_length` 门禁拦截，不能因“无法映射”被误报为 `posecheck_unavailable`。
- GNINA 重打分输入优先使用由真实重建姿态写出的闭环 `.sdf`；`VinaEngine._stage_ligand` 在 GNINA 工作目录内生成的 staging 名为 `ligand.sdf`，调用方实际写入的路径形态为 `gnina_ligand_<id>.sdf`（`gnina_cnn_rescore` 二次防御）或 `pose_<id>_gnina.sdf`（tier3 正常路径）。不得把含 `G0/CG0` 的 PDBQT 直接交给 GNINA。
- **GNINA `score_only` 可以重排原子顺序，输出连通性也可能缺键，但坐标集合不变。** 因此验收不得按原子编号逐项比较，也不得把输出键表当作真实拓扑；必须用模板 + 坐标映射（Hungarian 分配、Kabsch 校正，拓扑匹配优先）恢复对应关系，再比较坐标集合 / RMSD。
- GNINA 输出姿态不得取代已经过几何门禁的对接姿态进入交付；`--minimize` 也不能绕过 1.9 Å 键长门禁。解析成功、拓扑一致、几何通过是三个不同结论，必须分别记录。

### 5.8 生理 pH、`qc_profile` 与跨母体苷元溯源

CLI `--physiological-ph` 默认 `7.4`；`--no-ph-correction` 优先并传 `None`，回到中性标准态。pH 必须是 `[0,14]` 内的有限数；`NaN`、`±Inf`、越界值必须在解析 / 创建库目录前失败，不能静默宣称已校正。

当前规则化模型（不是完整 pH 微观物种枚举）：

| 基团 | pKa | 明确越过过渡带时的处理 |
| :--- | :--- | :--- |
| 羧酸 | `4.8` | 去质子化为羧酸根。 |
| 脂肪胺 | `10.0` | 质子化为铵。 |
| 吡啶类芳香 N | `5.2` | 质子化为吡啶鎓。 |

`|pH - pKa| <= 0.7` 的过渡带保持原中性形式；酰胺、磺酰胺、苯胺、硝基、腈、吡咯 / 咪唑 `[nH]`、咖啡因、季铵等不被该模型强行质子化。

`LigandQCProfile` 新增审计字段：

| 字段 | 语义 |
| :--- | :--- |
| `physiological_ph` | 生成该配体所用 pH；`null` = 未做 pH 校正。 |
| `net_charge` | pH 模型后的形式净电荷。 |
| `protonation_changes` | 变更明细数组；每项含 `kind`、`atoms`、`from_charge`、`to_charge`、`pka`、`smiles`。`kind` 当前为 `carboxylate` / `ammonium` / `pyridinium`。 |

这些字段会写入 `library_manifest.json` 的 `ligands[].qc_profile`，并随衍生苷元 / 立体异构体继承来源条目的 pH 上下文。

跨母体苷元按全局 InChIKey 合并，只保留一个 aglycone，但必须保留全部来源：

| 字段 | 语义 |
| :--- | :--- |
| `PreparedLigand.parent_id` | 向后兼容的首母体 ID。 |
| `PreparedLigand.parent_ids` | 全部母体 **ID** 列表，按发现顺序去重；`parent_id ∈ parent_ids`。 |
| `PreparedLigand.parent_names` | 与 `parent_ids` 对应的母体名称列表，不混入 ID 列。 |
| `library_manifest.json` 顶层 `n_aglycone_merged` | 本次跨母体合并次数。 |

同一共享苷元的 `parent_ids/parent_names` 必须在内存对象、`library_manifest.json`、`prepare_registry.json` 和进程重启后的重新加载结果中一致。CSV 的 `Parent_IDs` 统计必须 `json.loads(cell)` 后取长度；字符串 `"[]"` 的布尔值为 `true`，不能用 `bool(cell)` 判断有无母体。

### 5.9 受体正确性溯源字段

`PreparedReceptor` 的 P0 审计字段：

| 字段 | 语义 |
| :--- | :--- |
| `chains` | 最终 PDBQT 实际保留的链，是链选择的权威记录。 |
| `chain_selected` | `--chain` 请求保留的链；`null` 表示未筛选链。 |
| `his_states` | 实际转发给 Meeko `-n` 的组氨酸规格。 |
| `his_states_source` | `explicit`（用户显式指定）、`inferred`（局部氢键网络推断）、`null`（未转发规格）。推断不是化学确证，必须与显式领域判断区分。 |
| `altloc_resolved` | altloc 消歧明细，例如 `GLU:A:352=B`。 |
| `n_polar_h` | 最终 `receptor.pdbqt` 的 `HD` 数量，作为 HD gate 证据。 |
| `warnings` | altloc、组氨酸推断证据 / unresolved、残缺侧链处置、回退与 HD gate 等审计说明。 |

受体默认 strict：Meeko 失败时禁止静默回退 OpenBabel；仅非 strict 才允许回退，且必须使用已加氢的 PDB，并继续接受 `HD=0` 后置门禁。`HD=0` 默认阻断，`--no-strict-receptor` 才降为告警。组氨酸显式 `--his-states` 优先于推断；证据不足者保持 unresolved，不得为通过验收强行猜 HID/HIE/HIP。

### 5.10 交付验收清单

1. `full_library_scores.csv` 数据行数等于 checkpoint 的 tier-1 记录数；ID 按字符串回读不变形，数值列保持定点可解析数值。
2. 正亲和力行全部为 `Status=dock_failed` / `eliminated_by=dock_failed`，不得再出现 `unphysical_positive` 状态，也不得进入收敛或 SILE 排名。
3. 每条实际淘汰均有八值词表内的 `eliminated_by`；resume 后历史原因与 `N_Eliminated` 不丢失，未知词条不能静默纳入。
4. `funnel_by_chemotype.csv` 四类恒在，数量与留存率可由 checkpoint、最终候选集和淘汰账本复算；不能把未传淘汰映射得到的 0 当成真实值。
5. `prep_timeout` 与 `prep_failed` 分桶，T5 质量守恒包含 `prep_timeout`；manifest 如实记录 watchdog 是否启用。
6. `conf.txt` 的 `macrocycle_mode` 与 checkpoint 中每配体的 `routed_engine/is_macrocycle/requires_vina/separate_macrocycle_accounting` 一致；7–11 元环含伪原子时正确走 Vina。
7. 大环重建后的坐标来自真实 pose；GNINA `score_only` 验收按坐标集合而非原子序号，缺键输出由模板恢复拓扑。Virginiamycin M1 的约 `19.04 Å` 断键在交付前被 `posecheck_bond_length` 拦截。
8. pH 为有限 `[0,14]` 数值或显式 `null`；`qc_profile` 的 pH / 净电荷 / 变更明细可追溯，PDBQT 中的形式电荷与该模型一致。
9. 共享苷元只占一个候选席位，但全部母体 ID / 名称在四份持久化视图中一致。
10. `export_status.json` 如实记录导出结果；全库表失败使交付失败，不能以“目录存在”或“进程退出码 0”代替产物验收。
