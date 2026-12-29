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

### 5.4 `eliminated.jsonl`：九值词表、失败原因与 resume

每行一个 JSON 对象：

```json
{"ligand_id":"a1b2c3d4","eliminated_by":"tier2_strain","detail":{"tier":2},"timestamp":"2026-12-02T05:00:00.000+00:00"}
```

| 字段 | 语义 |
| :--- | :--- |
| `ligand_id` | 字符串配体 ID。 |
| `eliminated_by` | 只能取下面九值之一（`tier1_sile` 为只读兼容旧账本）。 |
| `detail` | 原因明细；可含 `tier`、`reason`、`alert` 等。 |
| `timestamp` | ISO8601 UTC 时间。 |

| `eliminated_by` | 含义 / 典型明细 |
| :--- | :--- |
| `tier1_cutoff` | tier-1 晋级裁剪淘汰（P1-9 起为默认写入值）。晋级集合是 `SILE Top X% ∪ Affinity Top Y%` 的并集再受 `tier1_max_candidates` 封顶，因此淘汰原因不再只指向单一指标。明细写 `sile_rank`、`affinity_rank`、`kept_sile`、`kept_affinity`、`n_union`、`n_valid`、`kept`，必要时还有 `capped_by`。 |
| `tier1_sile` | **只读兼容**：P0 账本用它记录所有 tier-1 裁剪。P1-9 起不再写入（改用 `tier1_cutoff`），但必须仍能加载，否则旧 `eliminated.jsonl` 在 resume 时会被整行丢弃、历史淘汰原因凭空消失。 |
| `tier2_strain` | tier-2 张力能淘汰。明细必须能自证**是哪条线否掉了它**：`strain_mode`（`veto`/`penalty`）、`strain_threshold`（该化学型生效的告警阈值）、`strain_hard_cap`（该化学型生效的否决上限）、`chemotype`、`reason`（`strain_above_threshold` / `strain_above_hard_cap`），并保留 P0 的 `strain_energy`、`affinity_corrected`、`max_strain_kcal`。见 §5.11。 |
| `tier2_convergence` | tier-2 多 seed 收敛判定失败。 |
| `tier2_ratio` | tier-2 比例 / 上限裁剪。 |
| `dock_failed` | 对接失败、哨兵、缺姿态，或正亲和力；正值明细 `reason="unphysical_positive"`。它单独计入 `n_dock_failed`，不是普通漏斗淘汰。 |
| `posecheck_bond_length` | 已测得键长异常，复用既有 **1.9 Å** 单键上限；不是新增 2.5 Å 阈值。 |
| `posecheck_unavailable` | 姿态无法测量：文件缺失、解析 / 还原失败、零构象、`check_pose` 异常等。与“已测得键长失败”严格区分。 |
| `prep_timeout` | Stage 2 单分子 3D 构象生成超时，由 watchdog 终止；不是化学制备失败。 |

`FUNNEL_ELIMINATED_BY` 是上述九值减去 `dock_failed`。`posecheck_gate` 默认 `error`：`posecheck_bond_length` 与 `posecheck_unavailable` 都阻断，候选不进 Tier 3 / 最终表，并写账本；`warn` 只写 `Alerts` 不拦截。其他 PoseBusters 规则仍为告警。空姿态、零构象、resume 时姿态文件缺失均不得静默放行。

**resume 规则**：`run()` 从 `eliminated.jsonl` 读取历史映射并恢复到 `_eliminated_by`，**首条有效记录优先**；同一配体的后续重复记录不覆盖原原因。坏行、缺字段行、未知 `eliminated_by` 行会 warning 后跳过，不能让审计文件破坏运行，也不能擅自扩充词表。账本不进入 checkpoint 的 `by_id`。因此 resume 后 `funnel_by_chemotype.csv` 的 `N_Eliminated` 不会因只读取分数 checkpoint 而丢失。

### 5.5 `prep_timeout`：watchdog 与质量守恒

`prep_timeout` 是独立损失桶，与 `prep_failed` 分开：

```text
n_raw - (n_desalt_fail + n_dedup + n_chiral_fail + n_prep_fail + n_prep_timeout) == n_ready
```

- `prep_workers > 1` 时默认启用跨平台线程安全 **`spawn` 子进程池看门狗**（`python -m dockstudio.prep.stage2_worker`，捕获真实 `stdout.buffer` 并将文本 `stdout` 重定向至 `stderr`，macOS/Linux/Windows 均适用，避免多线程进程 `os.fork()` 死锁）；仅在 POSIX 且显式设置 `DOCKSTUDIO_STAGE2_MODE=fork` 或测试 monkeypatch `_stage2_embed`/`_write_frame` 时走旧 `fork` 路径。`prep_workers <= 1` 时走串行路径，`stage2_watchdog=false`。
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
3. 每条实际淘汰均有九值词表内的 `eliminated_by`；resume 后历史原因与 `N_Eliminated` 不丢失，未知词条不能静默纳入。旧账本里的 `tier1_sile` 必须仍被接受。
4. `funnel_by_chemotype.csv` 四类恒在，数量与留存率可由 checkpoint、最终候选集和淘汰账本复算；不能把未传淘汰映射得到的 0 当成真实值。
5. `prep_timeout` 与 `prep_failed` 分桶，T5 质量守恒包含 `prep_timeout`；manifest 如实记录 watchdog 是否启用。
6. `conf.txt` 的 `macrocycle_mode` 与 checkpoint 中每配体的 `routed_engine/is_macrocycle/requires_vina/separate_macrocycle_accounting` 一致；7–11 元环含伪原子时正确走 Vina。
7. 大环重建后的坐标来自真实 pose；GNINA `score_only` 验收按坐标集合而非原子序号，缺键输出由模板恢复拓扑。Virginiamycin M1 的约 `19.04 Å` 断键在交付前被 `posecheck_bond_length` 拦截。
8. pH 为有限 `[0,14]` 数值或显式 `null`；`qc_profile` 的 pH / 净电荷 / 变更明细可追溯，PDBQT 中的形式电荷与该模型一致。
9. 共享苷元只占一个候选席位，但全部母体 ID / 名称在四份持久化视图中一致。
10. `export_status.json` 如实记录导出结果；全库表失败使交付失败，不能以“目录存在”或“进程退出码 0”代替产物验收。
11. 张力判定可自证：每条 `tier2_strain` 明细都带 `strain_mode` / `strain_threshold` / `strain_hard_cap` / `chemotype` / `reason`；`veto` 运行不得被 `strain_hard_cap_kcal` 放宽，`penalty` 运行的 SILE 必须用 `affinity_corrected`（见 §5.11）。
12. Tier-1 搜索深度可自证：`conf.txt` 写 `tier1_exhaustiveness = <n>`，且 `exhaustiveness = 8`（Tier-3 复算参数）不被它改写；`--tier1-fast` 与 `--tier1-exhaustiveness 4` 产生同一份检出（见 §5.12）。
13. PLIP 与 typed 锚点可自证：`--anchor-typed` 的非法残基/类型在解析期报错；`conf.txt` 写 `anchor_mode` / `anchor_typed` / `enable_plip_tier3` / `plip_tier3_top_n`；PLIP 不可用时 `Alerts` 含 `PLIP_UNAVAILABLE`（语义模式另含 `ANCHOR_MODE_DEGRADED`），且 `PLIP_*` 四列为**空**而非 0；正常 PLIP 运行时四列为整数（见 §5.13）。

### 5.11 张力分层：`veto` / `penalty`、硬上限与化学型阈值（P1-9）

P0 只有一条线：`ΔE_strain > max_strain_kcal`（默认 8.0）即否决。P1-9 把它拆成「告警阈值」与「否决上限」两级，由 `ScreeningConfig.strain_mode` 选择是否两级生效。

| 配置 | 语义 |
| :--- | :--- |
| `strain_mode` | `Literal["veto", "penalty"]`，默认 **`penalty`**。`veto` = P0 行为；`penalty` = 阈值线内照常，阈值线到硬上限之间**保留但用 `ΔG_corr` 参与 SILE 排序**，只有超硬上限才否决。非法值在 Pydantic `Literal` 处是配置错误；`analysis.scoring_rigor.resolve_strain_mode` 对无法解析的值 fail-safe 到 `veto`（只会更严，不会静默放宽）。 |
| `strain_hard_cap_kcal` | `penalty` 的绝对否决上限（kcal/mol）。`None` = `2 × max_strain_kcal`（默认 8.0 → **16.0**），在构造时解析成具体数值并落库，不做「每处读者各自重算」。非有限 / 非正数是配置错误。`veto` 下不生效，`StrainVerdict.hard_cap` 折回阈值，账本因此记录**实际生效**的线而不是配置里那个没被用到的数。 |
| `strain_thresholds_by_chemotype` | 按化学型覆盖**阈值**（`plain` / `glycoside` / `aglycone` / `macrocycle`，键集与 `classify_chemotype` 的输出一致）。未列出的化学型回落全局 `max_strain_kcal`。覆盖值在该化学型下同时抬高 `strain_cap_for()` 的下限，否则一条 20 的覆盖会被全局 16 的硬上限架空。键名非法或数值非有限 / 非正数都是配置错误。**默认空**：内置一个糖苷覆盖会让 `veto` 不再复现 P0 行为。 |

`affinity_corrected = ΔG_raw + 0.5 × max(0, ΔE_strain − 3.0)` 在两种模式下都继续作为 SILE 的有效亲和力 —— 否则 `penalty` 等于没生效（只是把否决线推高，却没让惩罚进入排序）。

**默认值依据（实测，非假设）**：971 个 tier-2 候选三 seed 重跑中，66 个 tier-1 通过糖苷有 47 个（71.2%）被 `tier2_strain` 硬否决，strain 区间 8.44–52.17（中位 17.02）；糖苷 strain 中位 16.00 vs 非糖苷 1.57 kcal/mol（10.2×），而 tier-3 最终 100 名里 strain 最大只有 2.96。该量级跟的是尺寸/柔性（N_heavy≈31、多个环外可旋转键），不是构象荒谬，所以 8 kcal/mol 一刀切在系统性删除一个化学型。

**必须与默认值一起报告的反证（不得省略）**：

- ⓐ 取消硬否决**只能救回 1 个**糖苷（`01614001_glycoside`，raw SILE 3.633 > corrected SILE 门槛 3.4497）；其余 7 个 strain-clean 糖苷的 raw SILE 本就低于门槛。
- ⓑ tier-2 双轨反事实零收益：这 8 个 strain-clean 糖苷在单轨与双轨下**都进 0 个** tier-3 名额。
- ⓒ 真正的 tier-2 瓶颈是**张力惩罚之后的 SILE 排序**（SILE 尺寸偏置，`N_heavy≈31` 需要 ΔG≈−11.4 才够），属 P2 决策（方向：张力软惩罚 / 分层，或糖苷独立配额）。

因此本条**不是**「提升糖苷覆盖率」的修复，任何报告不得如此表述。

候选行侧：`penalty` 下被保留但超阈值的分子在最终 `Alerts` 列写 `STRAIN_PENALIZED:` 前缀（含 `ΔE_strain`、阈值、`hard_cap`、`chemotype`），使「保留」与「干净」在交付表里不可混淆。

**resume 语义**：checkpoint 逐字保留 `is_strain_ok`，即保留该分子**被测量时**的判定。用 `penalty` 续跑一个 P0 `veto` 运行**不会**追溯性地放回那些已被否决的分子 —— 不得用新策略重判已记录的证据。

**反事实实测（971 个真实 tier-2 分子，`qa_p1_t5/counterfactual.log`）**：`veto`→`penalty` 使 QC 通过数 666→768，救回 102 个（糖苷 20）、丢失 0（严格单调超集）；但**交付 top-100 100/100 完全相同，糖苷在两种模式下都是 0** —— 被救回者的 corrected SILE 最高仅 2.3877，远低于门槛 3.4497。

### 5.12 Tier 1 搜索深度：`--tier1-exhaustiveness` / `--tier1-fast`（P1-10）

P0 把 Tier-1 的搜索深度硬编码在两处（CPU worker 池与 GPU 批量路径各一个
`DockParams(exhaustiveness=4, num_modes=1)`），所以「第一次粗筛到底跑多深」既不可配置、
也无法从交付包里回答。P1-10 把它变成一个一等配置项，同时给出实测依据决定默认值。

| 配置 | 语义 |
| :--- | :--- |
| `ScreeningConfig.tier1_exhaustiveness` | Tier-1 搜索深度，`1..64`，默认 **4**。CPU 与 GPU 两条路径都从 `ScreeningRunner._tier1_dock_params()` 取，不再各自硬编码。`num_modes=1` 固定（Tier 1 只要最优姿态；要 9 个姿态的是 Tier 2）。 |
| `--tier1-exhaustiveness` | CLI 同名开关；**未给出时保持 `None`** 一直传到解析器，使「显式 4」与「没给」可区分。 |
| `--tier1-fast` | `= --tier1-exhaustiveness 4` 的别名，供百万级库一键退回快速档。**优先级高于显式深度**：`fast` 永远意味着便宜档，否则同一行命令会因参数顺序不同而含义不同。 |
| 默认值单一来源 | `models.TIER1_EXHAUSTIVENESS_DEFAULT`（= `4`）同时供 `ScreeningConfig` 默认值与 CLI 解析器使用。「命令行不给深度」与「程序化构造配置」必须得到同一个数，否则同一条命令在两种入口下含义不同。 |
| 引擎映射 | `engines/unidock.py::search_mode_for_exhaustiveness()`：`<=4 → fast`（Uni-Dock 内部 exh=128 / max_step=20）、`5..16 → balance`（384 / 40）、`>16 → detail`（512 / 40）。单一实现同时供单配体与批量两个命令构造器使用。 |

**为什么默认仍是 4（实测，非拍板）**：计划要求的判据是「在 GPU 上实测 exh=4 与 exh=8 的吞吐，8 超预算则保留 4」。实测见 `docs/bench/2026-12-02-tier1-depth-results.json`（Tesla P4，500 分子确定性抽样，走生产 `_run_tier1`，配对设计、每臂两轮）：exh=8 的单分子墙钟约为 exh=4 的 3 倍，而两臂排名的 Spearman / Top-N 重叠几乎不动（数字见该 JSON 与本任务交付报告）。**用 3 倍预算换一个外部标尺看不见的变化，不构成改默认的理由**，因此默认保持 4，8 作为可选档。

**与 Tier-2 / 交付参数的隔离（三条不变量）**：

1. Tier-2 的 `exhaustiveness=8`（SP Balanced、三 seed）**不受**本开关影响 —— 粗筛变便宜不能连带把确认档也变便宜。测试 `test_tier2_depth_is_independent_of_tier1` 钉死。
2. `conf.txt` 的 `exhaustiveness = 8` 是 **Tier-3 / `/verify` T2 复算**用的参数，**必须继续是 8**；Tier-1 深度另写一行：
   `tier1_exhaustiveness = 4`。旧解析器宽松，多这一行不影响任何已知键。
3. 没有该字段的旧 `ScreeningConfig`（P0 时代对象 / 续跑）回落 **4**，绝不回落 `None`（那会把 `None` 交给 `--exhaustiveness`）；越界值被夹到 `[1,64]` 而不是被转发。

**为什么必须落进 `conf.txt` 而不是只写日志**：两份交付包若 Tier-1 深度不同，它们的漏斗精度不可直接比较；交付物自己必须能回答「这一份的第一次筛选有多深」，否则事后审计只能靠猜。

### 5.13 PLIP 接入 Tier 3 与 typed 锚点（P1-11）

P0 的 `anchor_match_ratio` 只有一种语义：**任意蛋白重原子距任意配体重原子 ≤ 4 Å 即算命中**。这个规则会
把「4 Å 疏水擦边球」当成锚点满足，也无法区分「碰到残基」和「与该残基形成指定类型的相互作用」。P1-11
把锚点判定拆成三种显式语义，并在 Tier 3 对交付 Top-N 候选运行隔离 PLIP 子进程，落四列 typed 计数。

| 配置 | 语义 |
| :--- | :--- |
| `--anchor-mode contact` | **P0 行为（默认）**：4 Å 重原子接触即命中。签名向后兼容，旧调用方（4 个位置参数）结果逐位不变。 |
| `--anchor-mode hbond` | 锚点残基必须出现在一条 `hbond` 相互作用里才算命中；仅有 4 Å 接近**不算**。需要真实相互作用列表（PLIP 或内置几何）。 |
| `--anchor-mode typed` | 每个锚点按 `RES:CHAIN:TYPE` 逐条判定，`TYPE ∈ hbond\|hydrophobic\|pi\|salt\|any`。`any` 仍比 contact 严格：必须有任一类型的真实相互作用，而不是裸接触。 |
| `--anchor-typed` | typed 锚点列表，逗号/分号分隔，如 `"GLU179:A:hbond,MET181:A:any"`。**解析期**校验：非法残基名、非法 TYPE、缺链、空字段、格式不是三段式都直接 `click.BadParameter`（exit 2），不会留到运行时才发现。 |
| `--enable-plip-tier3` / `--no-plip-tier3` | Tier 3 是否对 Top-N 候选运行 PLIP（默认**开启**）。PLIP 走 `analysis/interactions.py` 的隔离子进程 `plip_worker.py`（与 `/dock` 同一条代码路径），不共享 RDKit/OpenBabel 进程。 |
| `--plip-tier3-top-n` | 参与 PLIP 的 Tier-3 候选数上限，默认 **100**。`0` 等价于关闭（四列留空）。PLIP 的成本必须显式有界：它是逐 pose 的独立子进程，不是可忽略的纯函数。 |

**四列语义（固定契约，不得扩展解释）**：

| 列 | 含义 |
| :--- | :--- |
| `PLIP_HBonds` | 该 pose 的**全部**氢键数量（供体两个方向都算）。 |
| `PLIP_Anchor_HBonds` | 仅**锚点残基上**的氢键数量；锚点集合取 `ScreeningConfig.anchor_residues`（typed 锚点会自动把其残基标签并入该集合）。 |
| `PLIP_Hydrophobic` | 疏水接触数量。 |
| `PLIP_Pi_SaltBridge` | **π 堆积 + 盐桥合计**（一个合并计数，不是两列）。 |

**降级纪律（P1-11 最关键的一条）**：

1. PLIP 不可用（未安装 / `DOCKSTUDIO_NO_PLIP=1` / 无 protein PDB / 子进程失败）时，锚点判定**降级为
   contact 4 Å 规则**，并在该候选 `Alerts` 写 `PLIP_UNAVAILABLE:<原因>`；若锚点模式是 `hbond`/`typed`，
   再写 `ANCHOR_MODE_DEGRADED:<原因>`，明说「本次 ratio 不是 typed 语义」。
2. 降级时 **`PLIP_*` 四列留空（`None`）而不是 0**。0 会被下游读成「测到 0 个氢键」，而事实是
   「没有测量」。空单元格是唯一诚实的表示。
3. 内置几何（`analysis.interactions._run_builtin`）产生的是**几何近似相互作用**，与 PLIP 不是同一测量。
   它的结果可以用于 `hbond`/`typed` 的匹配（语义诚实），但**不会**写入 `PLIP_*` 四列（列名就是 PLIP）。
4. 降级原因与 `anchor_mode`/`anchor_typed`/`enable_plip_tier3`/`plip_tier3_top_n` 一并写进 `conf.txt`，
   使交付包自己能够回答「这份表为什么某些行 PLIP 列为空」。

**resume 语义**：checkpoint 行逐字保留它被测量时的四列（旧 P0 checkpoint 没有这四列 → 恢复后为空）。
续跑不会对已记录的行重新跑 PLIP，正如不会用新张力策略重判已记录的 `is_strain_ok`：新证据只能来自新的
测量，不能靠改写旧记录产生。若需要整表 PLIP 列，请从干净目录重跑（或对交付 Top-N 单独复算）。

**实跑成本（本机实测，非估计）**：`tests/fixtures/1HSG.pdb` + 5 个真实 Vina 对接（exhaustiveness=4，
45 个 pose）走生产 `ScreeningRunner._analyse_tier3_interactions` 路径：首次调用（含 PLIP 导入/子进程冷启动）
0.487 s，稳态中位 **0.161 s/pose**，均值 0.168 s/pose，p90 0.206 s/pose，45 pose 合计 7.58 s；按 Top-100
投影约 **16.8 s**，与计划「约 30–60 s」同量级（本机为 CPU 版 PLIP，未计更复杂的受体）。完整数据见
`qa_p1_t7/T7_DELIVERY_REPORT.md` 与 `qa_p1_t7/plip_timing.json`。

**验收清单（P1-11 追加第 13 条）**：typed 解析成功/失败矩阵、contact≠typed 同姿态分数差异、PLIP 缺失降级
路径、`PLIP_*` 降级时为空而非 0、Top ≤100 实跑耗时记录，全部有测试或日志证据。

### 5.14 ECR 权重/sigma、PAINS-Clean 簇代表与覆盖度门禁（P1-12）

#### 1. `--ecr-weights`：指标权重可配置且可解释

`Rank` 是 ECR 复合分，不是亲和力（见 §5.10 与 README）。此前权重硬编码为
`affinity_mean=0.3, sile=0.3, cnn_score=0.2, anchor_match_ratio=0.2`，外部 4,580 化合物标尺
无法在不改源码的前提下检验「换一组权重是否排得更好」。

`--ecr-weights "m=w,..."` 的契约：

| 行为 | 规定 |
| :--- | :--- |
| 归一化 | 解析结果**必须**求和为 1.0；CLI 与 API 共用 `parse_ecr_weights`，不得各自归一化。 |
| 未知指标名 | **告警后忽略**，不静默接受、也不致命。理由：项目锁定权重后若某指标改名，应被告知该权重已失效，而不是让排名被悄悄重新分配。 |
| 负权重/非有限值 | 告警后忽略。ECR 是**基于秩**的公式，负权重会反转指标方向，该形式无法安全表达。 |
| 空/全不可用 | 回落默认权重集。排名不得因权重拼写错误而失败。 |
| 指标在本次运行中缺失 | 在**归一化前**剔除（例如未跑 GNINA → 无 `cnn_score`），而不是给它一个永久 0.2 的空指标。 |
| `affinity_corrected` | **支持但不默认**。它是 `ΔG_raw + 0.5·max(0, ΔE_strain−3)`，即 `affinity_mean` 的张力惩罚形态；同时计入两者等于把同一结合信号算两遍，解析器会告警。想要 ECR 内含张力惩罚，应**替换**而非叠加。 |

#### 2. `--ecr-sigma` / `--ecr-sigma-fraction`：衰减尺度暴露但不预设答案

默认仍是 P0 的 `sigma_r = max(1.0, 0.05·N)`。本任务**不**声称 `0.10·N` 更好：
是否调整由外部标尺实测决定，`ecr_sigma_fraction` 只是把该实验变成可复现的一次运行。
显式 `--ecr-sigma` 优先于系数规则；非法值（≤0、NaN、inf）回落默认规则。

#### 3. 降级锚点行不得计入 anchor 权重（P1-11 交叉约束）

`anchor_match_ratio` 在 `typed`/`hbond` 模式下若 PLIP 缺失，会降级为 P0 的 4 Å 接触判定，
并在 `Alerts` 写 `ANCHOR_MODE_DEGRADED`。此时该比值**不是** typed 语义——它回答的是另一个问题。
若照常计入 `anchor_match_ratio` 权重，一次失败的 PLIP 运行会因为这个"看起来很好"的接触比值而
在它根本没测到的指标上胜出。

**选择（b）**：仅对**非降级**行使用 anchor 权重；降级行的该指标视为**缺失**（只在这一指标上取最差秩，
其余指标照常参与）。理由：这不改变任何一轮正常 typed 运行的公式（无降级行时行为与 P0 逐位相同），
且不需要把 `anchor_mode` 塞进 ECR 的函数签名——降级事实已经由 `Alerts` 自证，ECR 只需要读它。
若全部候选都降级，该指标整体不可用，ECR 回落到其余指标，不会崩溃。

#### 4. `PLIP_*` 四列与 ECR 无关

`PLIP_HBonds` / `PLIP_Anchor_HBonds` / `PLIP_Hydrophobic` / `PLIP_Pi_SaltBridge` 的 `None`
是**未测量**。它们不在 `ECR_METRIC_ALIASES` 内，`parse_ecr_weights` 会拒绝这些名字，
因此未测量的计数**不可能**以 0 的身份进入复合分。

#### 5. `Is_Cluster_Rep` / `Is_Clean_Cluster_Rep`：两个不同的问题

| 列 | 语义 | 是否变化 |
| :--- | :--- | :--- |
| `Is_Cluster_Rep` | 该骨架簇内 **ECR 最高**的成员，与化学无关。每个簇**恒有且仅有一个**，下游数簇的代码不受影响。 | **不变（P0 语义）** |
| `Is_Clean_Cluster_Rep` | 该簇内**PAINS-clean 成员中**最优者。 | 新增 |

- `pains_clean is None`（未做 PAINS 评估，如旧 checkpoint）**不参与** clean 代表竞争：
  一个字段的全部意义是断言"干净"，把"没测过"提升为干净是伪造结论。这类行仍可当选
  `Is_Cluster_Rep`。
- 若某簇**全部成员都不干净**，默认回落为该簇最优成员（`fall_back_to_dirty=True`），
  否则整表 clean 列会空得像功能失效。回落仍可证伪：该行自己的 `PAINS_Clean` 列为 `0`，
  读者看到的是"最优可得，但已标记"。
- 判定优先级：配体 `qc_profile` 优先（那是制备阶段真正跑过的评估），`Alerts` 是旧检查点的兜底；
  已存在的判定值**永不覆盖**。

#### 6. 覆盖度门禁：`funnel_by_chemotype.csv` 的 `Flag` 列

MKK4 交付丢失了整个化学型（糖苷 0/100），而唯一痕迹是留存率列里的一个 `0.0000`——
读者必须自己注意到它"和其他行不一样"。门禁把它变成显式标记。

某化学型某层的**层输入**取上一层存活数（tier-1 的层输入为 `N_Input`），当

```
retention < 5%  且  层输入 >= 30
```

时该层判定为低覆盖，写 `Flag=COVERAGE_LOW` 并 `log.warning`。两个条件都必要：

- 只留比率：小化学型（4 个分子存活 1 个 = 25%）会被误标；
- 只留样本量：任何化学型都"看起来正常"。

阈值以模块常量 `COVERAGE_MIN_STAGE_INPUT` / `COVERAGE_MIN_RETENTION` 暴露，便于项目引用而非重新推导。
`delivered` 层按 `N_Input` 计算（"这个化学型整体有没有走通"），这是评审语境下"交付覆盖"的含义。
层输入为 0 时 `retention` 为 `None`，不判定，避免虚假的 0%。

**契约不变**：`Flag` 是**追加**列，P0 的 12 列名称与顺序不变；`funnel.csv` 仍是 `key,value` 两列，
覆盖度**只**进 `funnel_by_chemotype.csv`。`N_Eliminated` 只统计 `FUNNEL_ELIMINATED_BY`
（9 值减 `dock_failed`），`dock_failed` 有自己的列，不得重复计数。

**验收清单（P1-12 追加第 14 条）**：权重归一化/未知指标忽略/全不可用回落、sigma 默认规则与显式覆盖、
降级锚点行不得在 anchor 指标上胜出、`PLIP_*` 的 `None` 不入 ECR、clean 代表在「有干净成员/全脏/
未评估」三情形下的选择、覆盖度边界（层输入 29 与 30、留存 4.9% 与 5.1%），全部有测试。

---

## 六、P1 排名、张力、锚点与覆盖度审计扩展（P1-8..P1-12）

> 本节是 **P1 交付包的汇总索引与边界声明**，只追加，不修改第五节的任何历史定义。§5.11–§5.14 是各任务自己写入的细节章节；本节把它们与 P1-8（导出层）合并成一张可对账的表，并集中写明**五个必须与结论同读的边界**。
> 文中所有常量均逐字取自当前代码（`models.py` / `core/screen_runner.py` / `analysis/scoring_rigor.py` / `engines/unidock.py`）。

### 6.1 `screening_results.csv` 的 P1 列与序列化契约（P1-8）

列清单的唯一来源是 `screen_runner.SCREENING_RESULTS_CSV_COLUMNS`，共 **35 列**：前 **26 列**是 P0 原列且**名称与顺序不变**，P1 列**全部追加在尾部**。

| P1 追加列 | 类型 / 取值 | 含义与约束 |
| :--- | :--- | :--- |
| `Track` | `parent` \| `aglycone` | 由 `derivative_type` 唯一推导（`candidate_track()` 与 `ScreeningCandidateRow.model_post_init` 同一规则），**不可独立设置**，避免 CSV 标签与排名分区不一致。 |
| `Rank_By_Affinity` | 正整数，`0` = 未排名 | **轨内**亲和力名次（每轨从 1 重新编号）。只有 `_affinity_is_physical()` 通过的行参与；非物理值得 `0`（"未排名"），不伪造名次。 |
| `Rank_By_ECR` | 正整数，`0` = 未排名 | **轨内** ECR 名次，编号规则同上。 |
| `PAINS_Clean` | **三态**：`1` / `0` / 空 | `1` 干净、`0` 命中结构警报、**空 = 未评估**。空不得被下游读成 `0`，`None` 不得参与 clean 代表竞争（见 §6.7）。 |
| `Is_Clean_Cluster_Rep` | `0` / `1` | 该骨架簇内 **PAINS-clean 成员中**的最优者；与 P0 的 `Is_Cluster_Rep`（簇内 ECR 最高，与化学无关）是**两个不同问题**（§5.14 第 5 条）。 |
| `PLIP_HBonds` | 整数或空 | 该 pose 全部氢键数。 |
| `PLIP_Anchor_HBonds` | 整数或空 | 仅**锚点残基上**的氢键数。 |
| `PLIP_Hydrophobic` | 整数或空 | 疏水接触数。 |
| `PLIP_Pi_SaltBridge` | 整数或空 | **π 堆积 + 盐桥合计**（一个合并计数，不是两列）。 |

`PLIP_*` 四列在 PLIP 不可用/降级时留**空**而非 `0`：`0` 会被读成"测到 0 个"，而事实是"没有测量"（§5.13）。

**序列化加固（与 `full_library_scores.csv` 同一契约）**：

- 编码 **UTF-8 with BOM**（`encoding="utf-8-sig"`）+ `csv.QUOTE_ALL`。理由：Excel 会把纯数字外观的 ID（`40091e33`）改写成 `4.01E+37`，摧毁与其余交付表的 join key。读取端必须 `utf-8-sig` 且 ID 列按 `str` 读。
- 文本列走 `_csv_safe()` 中和公式注入；**不使用** `="id"` 前缀——那会让 ID 对 pandas / R / `verify` 不可解析。
- 数值列走 `_fmt_num()` 输出**定点普通数字**，使任何遵守引号规则的读取器都能 `float(cell)`。

**`Rank` 语义（最容易被误读的一条）**：

`Rank` 是 **ECR 复合分**名次（`affinity_mean=0.3 / sile=0.3 / cnn_score=0.2 / anchor_match_ratio=0.2` 的指数共识），**不是亲和力名次**。`Rank` 与 `ECR_Rank` 保持**全局**编号（P0 兼容）；**分轨视角必须读 `Rank_By_Affinity` / `Rank_By_ECR`**。该警告同时出现在模块 docstring、`export_screening_results_csv` docstring 与 README 中英两版——历史列名本身就在诱导这个误读。

### 6.2 `eliminated_by` 九值词表与 `tier1_cutoff`（P1-9 B）

`ELIMINATED_BY_VOCABULARY` 由 8 值**扩为 9 值**，新增 `TIER1_CUTOFF = "tier1_cutoff"`：

| 值 | 读 / 写 | 含义 |
| :--- | :--- | :--- |
| `tier1_cutoff` | **写**（P1 起） | tier-1 双重晋级（`SILE Top X% ∪ Affinity Top Y%`）的截断。原因不再指向单一指标，故用模式中立的名字。 |
| `tier1_sile` | **只读（legacy）** | P1 前的旧账本对每次 tier-1 截断都写这个值。P1 **不再写**它，但**必须继续可加载**，否则旧 `eliminated.jsonl` 无法 resume 并保留原始原因。 |
| `tier2_strain` | 读/写 | tier-2 张力否决（`veto` 超阈值，或 `penalty` 超硬上限）。 |
| `tier2_convergence` | 读/写 | 多 seed 不收敛（σ_ΔG 或 RMSD 超限）。**优先级高于 strain**（见 §6.6 边界 ⓐ）。 |
| `tier2_ratio` | 读/写 | 通过张力+收敛 QC，但被 SILE 名额截断。 |
| `dock_failed` | 读/写 | 真实对接失败（引擎异常 / 空 poses / ≥900 哨兵 / 正亲和力 seed）。 |
| `posecheck_bond_length` | 读/写 | PoseCheck 键长门禁拦截。 |
| `posecheck_unavailable` | 读/写 | PoseCheck 不可用时的 fail-closed 拦截。 |
| `prep_timeout` | 读/写 | 制备阶段 watchdog 超时。 |

**兼容纪律**：`FUNNEL_ELIMINATED_BY = ELIMINATED_BY_VOCABULARY − {dock_failed}`（`dock_failed` 有自己的列，不得重复计数）。`load_eliminated` 遇到词表外的原因**跳过并告警**，不得让审计文件中断运行或发明词表。

### 6.3 tier-1 双轨晋级的 cap 单调规则（P1-9 B）

晋级集合 = **`SILE` 腿 `ceil(n_valid × tier1_keep_ratio)` ∪ `affinity` 腿 `ceil(n_valid × tier1_affinity_ratio)`**，两腿跑在**同一个** `valid` 池上（物理可用分数，正亲和力已由调用方剔除），默认 `0.15 / 0.15`。

**cap 绑定时的优先顺序（必须先读这一段再读数字）**：

1. **SILE 腿胜出者优先填满 cap**。SILE 腿是 P1 之前的旧闸门，它的存活者正是旧代码会晋级的集合；一个"并集"若能把旧闸门保留的分子挤出去，就不是并集——它会一边声称只做加法、一边静默回归 P0 结果。
2. 余量给 **affinity 腿胜出者**，按亲和力名次（最好的结合者优先）。
3. 平局用 ligand id 确定性打破，保证同一输入恒得同一张表。

由此得到**严格单调超集**：`P0 存活者 ⊆ P1 存活者`。该不变量由 `tests/test_p1_tier1_dual_track.py::test_dual_track_is_a_monotone_superset_of_the_p0_survivors` 钉死。

> **文档与实现一致性（已修正，t15）**：`select_tier1_promotions()` 的 docstring 现已写明上述**三级优先级**（SILE 腿胜出者 → affinity 腿胜出者 → ligand id 确定性平局）与**单调超集不变式**，与实现逐条一致。
> 其历史沿革仍值得记入审计：rank-sum 的初版在真实 6,489 分子宇宙上丢掉了 **120 个 P0 原本保留的分子**（SILE 排名 294–944）——一个伪装成"加法"的静默回归。这正是规则 1 存在的理由，也是 `test_dual_track_is_a_monotone_superset_of_the_p0_survivors` 钉死该不变式的原因。

`affinity_ratio <= 0` 精确复现 P1 之前的单轨行为（只留 SILE 腿），旧结果始终可达。

### 6.4 张力分层：`strain_mode` / 硬上限 / 化学型阈值（P1-9 C）

> 细节见 §5.11；此处只列生效常量与默认理由的**读法**。

| 配置 | 常量 / 默认 | 读法 |
| :--- | :--- | :--- |
| `strain_mode` | `Literal["veto","penalty"]`，默认 **`penalty`** | `veto` = P0 行为（`ΔE > max_strain_kcal` 即否决）。`penalty` = 阈值线内照常，阈值线到硬上限之间**保留但用 `ΔG_corr` 参与 SILE 排序**，仅超硬上限才否决。非法值在 `resolve_strain_mode()` fail-safe 到 `veto`（只会更严）。 |
| `strain_hard_cap_kcal` | `None` → 构造期解析为 **`2 × max_strain_kcal` = 16.0** | `veto` 下不生效；此时 `StrainVerdict.hard_cap` **折回阈值**，账本记录的是**实际生效**的线，不谎报 16。 |
| `max_strain_kcal` | `8.0` | 两种模式共用同一告警阈值。 |
| `strain_thresholds_by_chemotype` | 默认 **空** | 键集与 `classify_chemotype()` 输出一致：`STRAIN_CHEMOTYPES = ("plain","glycoside","aglycone","macrocycle")`。覆盖值**同时抬高** `strain_cap_for()` 下限，否则一条 20 的覆盖会被全局 16 的硬上限架空。**默认为空是刻意的**：内置一个糖苷覆盖会让 `veto` 不再复现 P0 行为。 |

`affinity_corrected = ΔG_raw + 0.5 × max(0, ΔE_strain − 3.0)` 在两种模式下**都**继续作为 SILE 的有效亲和力——否则 `penalty` 等于没生效。

**resume 语义**：checkpoint 逐字保留 `is_strain_ok`，即该分子**被测量时**的判定。用 `penalty` 续跑一个 P0 `veto` 运行**不会**追溯性地放回已被否决的分子。

### 6.5 Tier-1 搜索深度、锚点模式与 ECR 参数

| 配置 | 常量 / 默认 | 读法 |
| :--- | :--- | :--- |
| `tier1_exhaustiveness` | `TIER1_EXHAUSTIVENESS_DEFAULT = 4`，范围 `1..64` | Tier-1 唯一构造点是 `_tier1_dock_params()`；`num_modes=1` 固定。**Tier-2 的 `exhaustiveness=8` 不受影响**；`conf.txt` 的 `exhaustiveness = 8`（Tier-3 复算参数）必须继续是 8，Tier-1 深度另写 `tier1_exhaustiveness = <n>`。 |
| `--tier1-fast` | 别名 `= --tier1-exhaustiveness 4` | **优先级高于显式深度**：`fast` 永远意味着便宜档，否则同一行命令会因参数顺序不同而含义不同。 |
| Uni-Dock 映射 | `<=4 → fast`、`5..16 → balance`、`>16 → detail` | `SEARCH_MODE_FAST_MAX_EXHAUSTIVENESS = 4` / `SEARCH_MODE_BALANCE_MAX_EXHAUSTIVENESS = 16`，单一实现 `search_mode_for_exhaustiveness()` 供单配体与批量两个构造器共用。边界**闭区间**（4 得 `fast`，与 `--tier1-fast` 文档一致）。 |
| 默认仍为 4 的依据 | 实测 exh=8 的 GPU 成本约 **3.49×**，而两臂排名 Spearman / Top-N 重叠落在自身重复性噪声内 | 用 3 倍预算换外部标尺看不见的变化，不构成改默认的理由。**不声称 exh=8 无益**，只声称本样本不足以支撑改默认。见 §5.12 与 `docs/bench/2026-12-02-tier1-depth-results.json`。 |
| `anchor_mode` | `Literal["contact","hbond","typed"]`，默认 **`contact`**（= P0） | `contact` = 4 Å 重原子接触即命中，签名向后兼容。`hbond` = 锚点残基必须出现在 `hbond` 相互作用里。`typed` = 每个锚点按 `RES:CHAIN:TYPE` 判定，`TYPE ∈ hbond\|hydrophobic\|pi\|salt\|any`；`any` 仍比 contact 严格（必须有任一类型的真实相互作用，而非裸接触）。 |
| `--anchor-typed` 语法 | `RES:CHAIN:TYPE`，逗号/分号分隔，如 `"GLU179:A:hbond,MET181:A:any"` | **解析期**校验：非法残基名、非法 TYPE、缺链、空字段、非三段式都直接 `click.BadParameter`（exit 2）。typed 锚点的残基标签自动并入 `anchor_residues`。 |
| `enable_plip_tier3` / `plip_tier3_top_n` | `True` / `100` | 仅对交付排名前 N 个候选跑 PLIP（逐 pose 独立子进程，成本必须显式有界）。`0` 等价关闭（四列留空）。 |
| `ecr_weights` | 默认空 = `DEFAULT_ECR_WEIGHTS` | `affinity_mean=0.3, sile=0.3, cnn_score=0.2, anchor_match_ratio=0.2`。经 `parse_ecr_weights()` **归一化**（必须求和 1.0），未知指标名告警后忽略，负/非有限权重告警后忽略，空/全不可用回落默认集。 |
| `ecr_sigma` / `ecr_sigma_fraction` | 空 → `sigma_r = max(ECR_SIGMA_MIN, ECR_SIGMA_FRACTION × N)`，即 **`max(1.0, 0.05N)`** | `ECR_SIGMA_FRACTION = 0.05`、`ECR_SIGMA_MIN = 1.0`。显式 `sigma_r` 优先。**模块不预设 0.10N 答案**；实测不支持改默认（见 §5.14 第 2 条）。 |
| `sile_exponent` | `0.3` | `SILE = -ΔG / N_heavy^exponent`。`analysis.compute_ligand_efficiencies` 对非法值回落 0.3，不抛异常（排名不得因一个旋钮拼错而失败）。 |

### 6.6 外部标尺口径（最终验收门槛）

| 项 | 口径 |
| :--- | :--- |
| **硬门禁** | **纯亲和力榜 Top-100 与公司榜重叠 ≥ 0.53**（`reverse_test_stats.json` N=100 登记值）。该数是**确定性**的（给定同一 checkpoint 与公司表，零随机），故可作硬门槛。 |
| **噪声地板** | **0.605 ± 0.036（1 sd）**，登记值写作 `0.607`。它是**单种子 200 次的点估计**，N=100 的种子间 sd 达 0.036、10 种子极差 0.48–0.74。**仅作参照上限，不可当硬线判"超过/未超过"**；引用时应报均值 ± 离散度。 |
| 宇宙 | **4,580 行**（唯一 CAS 4,577 —— 3 个 CAS 各映射 2 个 ligand 实例）。构造：我方 tier-1 存在且 `affinity > 0`（剔除 999 哨兵与 `unphysical_positive`）且 CAS 可映射且公司也对接过，**排除 `_aglycone`**。 |
| 交集口径 | **按 CAS set 取交**（沿用 `reverse_test.py`）。若改为按 `Ligand_ID` 取交会得到不同分母，**不可与 0.53 直接比较**。 |
| 读取 | CSV 一律 `utf-8-sig`（文件带 BOM）；`Ligand_ID` / `CAS` 一律 `str`。 |
| **checkpoint 来源** | 外部标尺必须由 **P1 代码新跑的 run 产出的 checkpoint** 复算。**旧 checkpoint（`mkk4_8yp5_nblv1005_20261129`）的 0.53 不能冒充 P1 结果**——它只能作为口径模板。若 P1 只改排序层而未重跑对接，纯亲和力榜理论上不变，此时"不倒退"是**平凡成立**，不得当成 P1 的成果。 |

### 6.7 PAINS-Clean 簇代表与覆盖度门禁（P1-12）

- `Is_Cluster_Rep` 保持 P0 语义（簇内 ECR 最高，每簇恒有且仅有一个），**不变**。
- `Is_Clean_Cluster_Rep` 只在 `pains_clean is True` 的行中选。**`None`（未评估）不得升级为 clean**——把"没测过"提升为"干净"是伪造结论。若某簇全部成员都不干净，回落为该簇最优成员，该行自己的 `PAINS_Clean=0` 可证伪。
- 判定优先级：配体 `qc_profile` 优先（制备阶段真正跑过的评估），`Alerts` 是旧 checkpoint 的兜底；**已存在的判定值永不覆盖**。`resolve_pains_clean()` 必须在选代表**之前**调用。
- **覆盖度门禁**：`funnel_by_chemotype.csv` 追加 `Flag` 列（P0 12 列名称与顺序不变）。当 `retention < COVERAGE_MIN_RETENTION (5%)` **且** 层输入 `>= COVERAGE_MIN_STAGE_INPUT (30)` 时写 `Flag=COVERAGE_LOW` 并 `log.warning`。两个条件都必要：只留比率会误标小化学型（4 存 1 = 25%）；只留样本量则任何化学型都"看起来正常"。层输入为 0 时 `retention=None`，**不判定**（避免虚假的 0%）。`delivered` 层按 `N_Input` 计。`funnel.csv` 仍是 `key,value` 两列，覆盖度**只**进 `funnel_by_chemotype.csv`。

### 6.8 五个必须与结论同读的边界（**不得省略**）

P1 有一类修复看起来像"提升了糖苷覆盖率"，实测并非如此。以下五条必须与任何引用 P1 成绩的文字同时出现。

**ⓐ `01614001_glycoside` 从来不是"被张力否决"的分子 —— t2 的原表述需按 t5 复算修正。**

该分子 `strain = 7.36 kcal/mol`，**本来就通过 8.0 的 veto 线，从未被否决过**。它的 `raw SILE = 3.6333 > 门槛 3.4497`，但 `affinity_corrected` 使其 **`corrected SILE = 2.8548 < 3.4497`**。因此：

> **「取消张力硬否决」不是救回它的机制；真正压制它的是张力惩罚进入 SILE 排序。**

t2 报告 §3.2/§4.1 把"取消硬否决即可救回 1 个"列为 not confirmed，方向正确但机制表述不精确；**应以本条的机制表述为准**。这也说明 P1-9 若真想让糖苷复活，必须允许 SILE 不吃张力惩罚（或分层/独立配额），而非只抬高否决线。

**ⓑ tier-2 双轨晋级实测零收益。**

t4 在 t2 的 971 个真实候选上复算：**8 个 strain-clean 糖苷在单轨与双轨下都进入 0 个 tier-3 名额**。与 ⓐ 同一根因——它们的瓶颈是 corrected SILE 排序，而不是名额挤占。**不得把 tier-2 双轨描述为糖苷恢复手段。**

**ⓒ tier-1 双轨只多 56 个名额，且两个口径不可混用。**

P0a-3 口径（6,489 行实测，剔除正亲和力后 `n_valid=6287`）：单轨 944 晋级 / 63 糖苷 → 双轨 1000 晋级 / 93 糖苷，`rescued=56`（糖苷 30），`dropped=0`。

> **口径警告**：t2 报告的 **970 / 65** 用的是**非哨兵分母 6463**（含 176 个正亲和力分子，`ceil(6463×0.15)=970`）；当前代码因 P0a-3 排除正亲和力后为 **6287 → 944 / 63**。**两者都不是错，但不可混用**——引用"tier-1 晋级数"时必须同时说明分母口径。

**ⓓ strain `penalty` 确实救回 102 个（糖苷 20），但交付 top-100 完全不变。**

971 个真实 tier-2 记录、走产品判定函数（不重新对接）：`veto` → `penalty` 使 QC 通过数 **666 → 768**，救回 **102**（糖苷 **20**），丢失 **0**（严格单调超集）。

但：

- **交付 top-100 两种模式 100/100 完全相同，糖苷在两种模式下都是 0**；
- 被救回者的 corrected SILE **最高仅 2.3877**，门槛 3.4497 —— 救回的全是排名靠后的分子，没有一个能进交付 top-100。

> **P1-9 不改变交付 top-100，不得宣传为覆盖率改善。** 任何"P1-9 提升了糖苷留存"的说法都与实测相反。

**ⓔ P2 唯一有实测收益的方向：SILE 改用 raw affinity 排序（本次未实现）。**

把 SILE 改成用 **raw affinity**（完全不吃张力惩罚）排序时，top-100 会出现 **6 个糖苷**（raw 门槛 3.4716，`01614001` raw SILE 3.6333 过线）。

> 这是 **P2 的决策输入**，**不是本次改动的效果**，**不得引用为 P1-9 / P1-12 的收益**。本次交付未实现它。

**一条统计口径附注（避免复算争议）**：t2 与 t5 的日志中"糖苷 strain 中位数"分别打印 **16.00**（标准中位数，n=66 取中间两值均）与 **16.20**（上中位数 `s[n//2]` = 16.1981）。同一份数据、两种取法；引用时须注明取法，不得当成两批不同的测量。

### 6.9 P1 交付验证基线

| 检查 | 结果 |
| :--- | :--- |
| P0 目标 15 文件回归 | **438 passed / 0 failed / 0 skipped**（312+126，与 t1 基线逐位一致） |
| 全库 | 1,155+ passed / 36 skipped / 1 failed（仅已知 `test_cli_agent::test_dock_demo_and_post_dock_actions_end_to_end`，worktree 无 `resources/bin` 致 vina 不可用；设 `DOCKSTUDIO_VINA` 后单跑通过，不在 438 清单内） |
| 外部标尺 | N100 = 0.530，Δ = 0.000（**由 P1 口径复算，非旧 checkpoint 冒充**） |
| 静态检查 | ruff check / ruff format / compileall 全通过 |

**P1 各任务的细节章节**：导出层与双轨排名见 §6.1；`eliminated_by` 与 tier-1 双轨见 §6.2 / §6.3 及 §5.4；张力分层见 §5.11；搜索深度见 §5.12；PLIP 与 typed 锚点见 §5.13；ECR / PAINS-Clean / 覆盖度见 §5.14。

**验收清单（P1 追加第 15 条）**：`screening_results.csv` 35 列且前 26 列逐字不变、BOM+QUOTE_ALL 可回读、`Rank` 与 `Rank_By_*` 语义不混；`tier1_cutoff` 可写而 `tier1_sile` 可读不可写；cap 绑定时 P0 存活者零丢失；`veto` 与 P0 逐位相同、`penalty` 的 SILE 确实吃 `affinity_corrected`；`tier1_exhaustiveness` 写入 `conf.txt` 且不改写 `exhaustiveness=8`；typed 锚点解析期报错、PLIP 降级四列为空；ECR 权重归一化与 sigma 默认规则；`PAINS_Clean` 三态与 clean 代表三情形；`Flag` 列 5%/30 边界。全部有测试或日志证据。

---

## 七、科研级复现闭合与中间小文件风暴治理扩展（Direction 1 & Direction 5）

### 7.1 T1 / T2 确定性复算 100% 闭合契约
- **`inputs_pdbqt/ligand_<cid>.pdbqt`（或 `delivery-*.zip` 内 `raw/inputs_pdbqt/ligand_<cid>.pdbqt`）**：归档最终候选分子在对接前由库制备生成的**原始输入配体 PDBQT**（保留原始原子序号、Meeko 扭转树 `ROOT`/`BRANCH`、Gasteiger 电荷与大环 `G0/CG0` 伪原子拓扑），消除由交付 SDF 反向重生成 PDBQT 导致的轨迹漂移。
- **便携式 `Best_Pose_Path`**：`screening_results.csv` 在 `poses/` 与 `inputs_pdbqt/` 落盘后写出，`Best_Pose_Path` 统一记录相对路径 `poses/pose_<cid>.sdf`（保证目录移动、压缩打包与临时目录清理后 `verify` T6 恒可定位）。
- **全参数透传与模板一致还原**：`conf.txt` 记录实际生效的 `cpu`、`energy_range`、`scoring`、`tier2_seeds`、`max_sigma_dg`、`scratch_policy` 及可选 `flex_pdbqt`；`dockstudio verify --recalculate` 在 T1/T2 复跑时完整透传上述参数，并用与交付层相同的模板拓扑/大环闭环管线还原构象，实测在真实 Vina 1.2.7（MKK4 `8YP5` 与 `1HSG`）上达到 `|ΔAffinity| = 0.00 kcal/mol, RMSD = 0.00 Å`。
- **小样本 T2 分母与统一包支持**：当候选数 $N < 10$ 时，T2 Top-N 重叠分母按 $\min(10, N)$ 计算（避免候选 $<7$ 时出现假阴性失败）；同时原生支持筛选目录、单任务 `delivery-job-<jid>.zip` 与批量 `delivery-batch-<bid>.zip` 的 T1~T6 全量重算验收。

### 7.2 大吞吐中间层流式压缩与小文件风暴治理（`--scratch-policy`）
针对万级至十万级配体筛选在 ExFAT / NFS 文件系统上产生数万个 `tier1/dock_<id>/`、`tier2/dock_<id>/seed_<s>/` 微小目录与簇空间膨胀问题，`ScreeningConfig` 与 `dockstudio screen` 提供 `--scratch-policy compact|keep|purge`（默认 `compact`）：

| 策略 | 中间目录 (`tier1/`, `tier2/`, `tier3/`, `docking/`) | `intermediate_poses.jsonl.gz` | 适用场景与断点恢复 (`--resume`) 语义 |
| :--- | :--- | :--- | :--- |
| `compact`（默认） | Tier 1 逐分子在飞清理（活跃目录数 $\le$ Worker 数）；Tier 2 淘汰分子即时清理；完结且 `n_aborted == 0` 时全量扫除 | 线程安全追加 RFC 1952 拼接 gzip 流，保存每条中间对接的 `MODEL 1` PDBQT 块（崩溃防截断，运行中可实时流式读取） | Tier 1 checkpoint 记录 `scratch_compacted=true`，Tier 3 候选提前落盘 `poses/pose_<id>.pdbqt`；中途或完结后 `--resume` 零重跑、零假失败，且 `dockstudio inspect --ligand-id <ID>` 可随时追溯被淘汰分子的归档中间构象 |
| `keep` | 全量保留原始中间子目录 | 不生成 | 需逐个调试引擎原始多构象 `out.pdbqt`（全部 9 个 mode）的专项排障 |
| `purge` | 与 `compact` 相同节奏即时清理 | 不生成 | 极致磁盘配额受限场景，仅保留最终交付 `poses/`、`inputs_pdbqt/` 与全库打分 CSV/JSONL 账本 |

---

## 八、物理-AI 三维正交精修与主动学习审计表契约（Direction 4 & Direction 3）

所有新增 CSV 均严格遵循 **UTF-8 with BOM (`utf-8-sig`) + `csv.QUOTE_ALL` + 字符串 `Ligand_ID` + 空单元格代表未测量 `null`** 铁律：

1. **`orthogonal_consensus_3d.csv`（`dockstudio refine --boltz-dir`）**：
   - 固定 18 列：`Ligand_ID, Ligand_Name, Vina_Affinity_kcal_mol, AI_Source_File, Alignment_Mode, Matched_CA_Count, Pocket_CA_RMSD_A, Global_CA_RMSD_A, Atom_Mapping_Mode, Consensus_Inplace_RMSD_A, Consensus_Superposed_RMSD_A, Centroid_Shift_A, Consensus_Status, Boltz_Log_IC50, Boltz_Binder_Prob, Boltz_Ligand_ipTM, Boltz_Complex_pLDDT, Aligned_AI_Pose_Path`。
   - **主判据 discipline**：`Consensus_Inplace_RMSD_A`（口袋局部 $C_\alpha$ 对齐坐标系下的图自同构原位重原子 RMSD）是唯一正交结合模式判据；`Consensus_Superposed_RMSD_A` 仅作分子内构象辅助参考。
2. **`pocket_relaxation.csv`（`dockstudio refine`）**：
   - 固定 19 列：`Ligand_ID, Ligand_Name, Backend_Method, Force_Field, Converged, Relax_Heavy_RMSD_A, Clash_Count_Before, Clash_Count_After, Min_Contact_Before_A, Min_Contact_After_A, Strain_Before_kcal_mol, Strain_After_kcal_mol, HBonds_Before, HBonds_After, PoseCheck_OK_Before, PoseCheck_OK_After, Vina_ScoreOnly_Before_kcal_mol, Vina_ScoreOnly_After_kcal_mol, Relaxed_Pose_Path`。
   - **降级透明性**：`--backend auto` 在无 OpenMM 环境下必须将 `Backend_Method` 记为 `rdkit_mmff94s_pocket` 并向 `LEDGER` 写入 `RELAX_BACKEND_FALLBACK`，严禁冒充 `openmm_obc2`；显式请求 `--backend openmm` 而依赖缺失时必须硬报错退出。
3. **`al_rounds_metrics.csv`、`al_surrogate_predictions.csv` 与 `al_manifest.json`（`dockstudio al-screen`）**：
   - `al_surrogate_predictions.csv` 覆盖入池全量配体，`Was_Docked`（`1`/`0`）与 `Docked_Round` 明确区分真实物理对接实测值（`Observed_Affinity_kcal_mol`）与代理模型预测值（`Predicted_Affinity_Mean_kcal_mol ± Predicted_Affinity_Std_kcal_mol`），未实际对接分子的 `Observed_Affinity_kcal_mol` 严格留空。
   - 主动学习合并产出的 `funnel.csv`、`screening_results.csv`、`poses/` 与 `inputs_pdbqt/` 完全满足 `dockstudio verify --recalculate` T1~T6 质量守恒与零残差重算契约。
