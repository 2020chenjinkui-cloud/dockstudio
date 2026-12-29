# Boltz-2 AI 亲和性复核

DockStudio **不内置** Boltz-2（torch + 模型权重合计数十 GB），而是由用户自备安装，
后端通过发现机制调用。AI 复核的语义：把「蛋白序列 + 配体 SMILES」交给 Boltz-2 独立预测
亲和性，作为与对接打分交叉验证的信号。**复核不读取姿态三维坐标**——不同姿态的复核输入相同，
因此通常只需对 top 姿态复核一次（提交时 `pose_indices` 留空=全部姿态，建议手动只选 1 个）。

## 安装方式一：独立 venv（推荐）

```bash
python -m venv boltz-venv
boltz-venv/Scripts/activate        # Windows; Linux/macOS: source boltz-venv/bin/activate
pip install boltz
```

然后告诉 DockStudio 这个 Python 在哪：

```bash
# Windows (PowerShell)
setx DOCKSTUDIO_BOLTZ "C:\path\to\boltz-venv\Scripts\python.exe"
# Linux/macOS
export DOCKSTUDIO_BOLTZ=/path/to/boltz-venv/bin/python
```

DockStudio 每次提交复核任务前会用 `python -c "import boltz"` 验证该环境。

## 安装方式二：conda

```bash
conda create -n boltz python=3.11 -y
conda activate boltz
pip install boltz
# 记录 python 位置：which python / where python，配到 DOCKSTUDIO_BOLTZ
```

## 安装方式三：命令前缀（WSL / Docker / 自定义）

`DOCKSTUDIO_BOLTZ_CMD` 优先级最高，DockStudio 把它当作命令前缀直接拼
`predict input.yaml --out_dir ...`：

```bash
# WSL 里已装好 boltz
export DOCKSTUDIO_BOLTZ_CMD="wsl boltz"
# Docker 镜像
export DOCKSTUDIO_BOLTZ_CMD="docker run --rm --gpus all -v /data:/data ghcr.io/jwohlwend/boltz boltz"
```

（docker 方式需要工作目录已挂载进容器，out_dir 会默认挂在 job 的 ai/<task_id>/ 下。）

## GPU 要求与 CPU 耗时

- Boltz-2 强烈建议 NVIDIA GPU（8GB+ 显存）；CPU 可跑但**单条复合物通常 30 分钟到数小时**，
  且首次需下载数 GB 权重。
- `DOCKSTUDIO_BOLTZ_CMD` 模式可自行追加 `--accelerator gpu` 等参数（拼到前缀末尾）。

## Hugging Face 下载失败

权重/依赖从 huggingface.co 拉取。国内网络失败时 Boltz 会因连接错误报错，
DockStudio 会在错误提示里追加建议：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 隐私说明（MSA 服务器）

复核默认走 **ColabFold 公共 MSA 服务器**（`use_msa_server=true`）：
**蛋白残基序列会上传到公共服务器**。不能用公共服务的场景请：
1. 在提交复核时把 `use_msa_server` 设为 `false`（本地 MSA 慢得多，需自备 mmseqs 数据库）；
2. 或完全在隔离环境用 `DOCKSTUDIO_BOLTZ_CMD` 自定义命令并在前缀中传 boltz 的离线参数。
当 `msa_server_used=true` 时，复核任务结果会带该标记，前端应提示用户。

## 输出字段

Boltz-2 affinity 预测输出 `affinity_*.json`（DockStudio 解析 `affinity_pred_value` 与
`affinity_probability_binary`）：
- `log_ic50`（log10 IC50，μM 基准；越低预测结合越强）
- `binder_probability`（0-1，是否 binder 的概率）

参考：Boltz 官方仓库 README（boltz predict 输入 YAML 与 affinity properties 小节）。


---

# AI Agent 自主操作、实时遥测与自纠错协议（CLI & Delivery Bundle）

## 1. 三端完整数据包交付（`delivery-job-<jid>.zip` / `delivery-batch-<bid>.zip`）

- 顶层 `manifest.json`：包含 `schema_version`、环境指纹、对接参数、`cocrystal_d9` 双口径（`inplace_calc_rms` 原位判据 vs `superposed_best_rms` 辅助叠合）、`degradations` 降级账本、`data_dictionary` 字段语义与包内所有文件的精确 SHA256 清单。
- `report/`：内联本地 `3Dmol-min.js` 的 100% 离线 3D 报告（`report.html` / 批量 `hit_viewer.html`）、便携式相对路径 PyMOL 脚本与 2D SVG 图。
- `tables/`：UTF-8 BOM (`utf-8-sig`) + `csv.QUOTE_ALL` 标准 CSV，**所有 ID 列必须按字符串 (`dtype=str`) 读取**，空单元格代表未测量 `null`（绝非测量值 `0`）。
- `raw/`：零损耗原始输入与输出（`snapshot.json`、`events.jsonl`、`conf.txt`、`reproduce.sh`、引擎日志、受体 PDB/PDBQT/共晶 SDF、配体 PDBQT 及模板还原键级的 `pose_*.sdf`）。

## 2. 服务器大吞吐实时遥测与自主纠错闭环（Observe → Diagnose → Adjust → Rerun）

### 2.1 全命令纯净 JSON 输出与流式遥测
- **环境与算力探针**：`dockstudio engines --json`、`dockstudio doctor --json`
- **无头制备与单分子快测探针**：
  - `dockstudio prep receptor -i 1HSG.pdb --non-interactive --json`
  - `dockstudio prep ligand --smiles "CCO" --name ethanol --non-interactive --json`
  - `dockstudio dock --receptor 1HSG.pdb --autobox-cocrystal --non-interactive --json`（秒级自对接验证盒子与 D9 原位 RMSD）
- **大吞吐筛选**：
  - `dockstudio screen -r rec.pdb -l lib.smi -o run_out --non-interactive --json`（输出完整 `agent_manifest.json`）
  - `--scratch-policy compact|keep|purge`（默认 `compact`：将 Tier 1/2 中间 `MODEL 1` 构象流式归档至 `intermediate_poses.jsonl.gz` 并在飞清理 `tier1/`、`tier2/` 临时小目录，彻底消除 ExFAT/NFS 小文件风暴，同时保持 `--resume` 与单分子追踪完整可用）
  - `--jsonl-events`：向 stdout 逐行流式输出 `run.started`、`tier.progress`、`anomaly.detected`、`tier.completed`、`run.completed`（无 ANSI 转义污染）
  - `--fail-fast-on-anomaly`：当早期样本（≥50）`dock_failed` 比例 > 50% 时自动优雅早停并返回退出码 `3` 与完整纠错处方
  - 运行期间持续原子刷新 `<out_dir>/live_telemetry.json`，完结自动落盘 `<out_dir>/agent_manifest.json` 与 `<out_dir>/inputs_pdbqt/`（供确定性重算）。
- **科研级确定性复算验收（T1~T6 100% 闭合）**：
  - `dockstudio verify <run_dir_or_delivery.zip> --recalculate --json`：基于归档原始输入 `inputs_pdbqt/ligand_<id>.pdbqt` 与 `conf.txt` 全参数对筛选目录、单任务 `delivery-job-<jid>.zip` 或批量 `delivery-batch-<bid>.zip` 执行真实 Vina T1（`|ΔAffinity| ≤ 0.01 kcal/mol, RMSD ≤ 0.5 Å`）与 T2 多随机种子敏感度复算。

### 2.2 毫秒级切片查询与确定性纠错处方（`dockstudio inspect`）
无需直接读取数万行 CSV/JSONL，Agent 可随时（运行中或完结后）调用：

```bash
# 全局概览 + 确定性根因诊断 + 可执行 CLI 参数覆盖处方 (remediation.cli_overrides)
dockstudio inspect <run_dir> --json

# 仅拉取诊断与自动调参建议
dockstudio inspect <run_dir> --view diagnostics --json

# 按化学型 / 淘汰死因排查漏斗损耗样本
dockstudio inspect <run_dir> --view eliminated --chemotype glycoside --limit 15 --json

# 按赛道 / PAINS-Clean / 骨架簇代表筛选候选（或加 --from-full-library 切全库表）
dockstudio inspect <run_dir> --view top --track parent --only-clean --cluster-reps-only --sort affinity --limit 20 --json

# 单配体全生命周期穿透（制备 pH/母体溯源 -> Tier1/2/3 检查点 -> 淘汰明细 -> 姿态路径）
dockstudio inspect <run_dir> --ligand-id <LIGAND_ID> --json
```

> **重跑安全纪律**：当 `remediation.requires_clean_out_dir == true`（如调整盒子坐标、张力阈值、大环模式或生理 pH）时，必须指定全新的 `--out` 目录重跑，严禁在原目录 `--resume` 混用不同物理口径的历史检查点。

## 3. 物理-AI 三维正交构象比对与口袋力场短程弛豫（`dockstudio refine`）

```bash
# 对筛选目录 Top-N 命中执行口袋约束短程力场弛豫 + Vina --score_only 复核 + Boltz-2/AF3 3D 正交共识 RMSD
dockstudio refine <run_dir> --boltz-dir <boltz_predictions_dir> --top-n 10 --rescore-vina --json
```

- **三维正交构象共识（`orthogonal_consensus_3d.csv`）**：对 Boltz-2 / AlphaFold3 输出的 `*.cif` / `*.pdb` 进行口袋局部 $12\text{ Å}$ $C_\alpha$ Kabsch 叠合（消除激酶铰链/结构域开合导致的刚体漂移），基于 RDKit 图自同构对称匹配输出**原位共识判据** `Consensus_Inplace_RMSD_A`（`≤ 2.0 Å` = `HIGH_CONSENSUS`，`2.0–4.0 Å` = `MODERATE_POCKET_AGREEMENT`，`> 4.0 Å` = `DIVERGENT_BINDING_MODE`）、辅助构象相似度 `Consensus_Superposed_RMSD_A`、质心偏移及 `Boltz_Log_IC50` / `Boltz_Ligand_ipTM` / `Boltz_Complex_pLDDT`。
- **口袋约束短程力场弛豫（`pocket_relaxation.csv` & `relaxed_poses/`）**：优先真实调用 `openmm_obc2`（OpenMM/SMIRNOFF + OBC2 隐式溶剂 + 重原子谐振约束 + 口袋排斥势）；未安装 OpenMM 或调用失败时透明记录 `RELAX_BACKEND_FALLBACK`（绝不伪标 `openmm_obc2`），自动降级为内置 `rdkit_mmff94s_pocket`（显式 `--backend openmm` 则 fail-closed 报错）。内置引擎采用 RDKit `MMFF94s` 分子内势 + 口袋 $8\text{ Å}$ 软核 Lennard-Jones 12-6 + $\varepsilon_r=4r$ 距离依赖介电库仑势 + 重原子谐振约束 $k$ 的解析梯度 L-BFGS-B 优化 + 物理帕累托守门，输出弛豫前后重原子碰撞数、最近接触距离、同一确定性基线下的张力能、PoseCheck 及可选 `vina --score_only` 对比。

## 4. 主动学习代理虚拟筛选（`dockstudio al-screen`）与原生 MCP Server（`dockstudio mcp`）

### 4.1 摩根指纹代理模型主动学习筛选（惰性 3D 准备 + Tanimoto GP + 断点续跑 + 节省 60%–95% 算力）
```bash
dockstudio al-screen -r 1HSG.pdb -l large_library.smi --box-center "13.07,22.47,5.56" \
  --init-batch 100 --batch-size 100 --rounds 4 --acquisition ucb \
  --target affinity --surrogate auto --kappa 1.5 -o al_run --json
# 消除高分子量/高脂溶性/PAINS 偏置：
dockstudio al-screen -r 1HSG.pdb -l large_library.smi --box-center "13.07,22.47,5.56" \
  --target penalized --surrogate tanimoto_gp -o al_pen_run --json
# 中断或追加轮次时断点续跑（零重复对接）：
dockstudio al-screen -r 1HSG.pdb -l large_library.smi --box-center "13.07,22.47,5.56" \
  --rounds 6 --resume -o al_run --json
```
- **纯 2D 流式入池 + 惰性 3D 准备**：入库阶段仅做纯 2D 清洗、脱盐、pH 7.4 质子化、InChIKey 去重、可选糖苷双轨衍生与确定性 SHA256 8 位 ID 分配，仅对每轮实际选中的分子执行 ETKDGv3/MMFF94s 与 PDBQT 生成（`lazy_3d_prep=true`，同步记录 `n_3d_prepared` 与 `prep_3d_saved_percent`）。
- **第 0 轮**：确定性 MaxMin Tanimoto 多样性种子抽样，最大化化学骨架空间覆盖。
- **双代理模型与多目标采集**：支持 `--surrogate auto|tanimoto_gp|ridge`（`auto` 在训练集 `<= 2500` 时默认启用纯 NumPy/SciPy 精确 `TanimotoKernelGP`：`0.85*Tanimoto + 0.15*RBF2D` 正定核 + 边际似然噪声选优 + 分块推理，强捕捉活性悬崖并提供解析后验方差 $\sigma(x)$；超大规模时自动切换 16 成员 Bootstrap 岭回归集成）；支持 `--acquisition ucb|ei|greedy` 与 `--target affinity|sile|penalized`（`penalized` 在 $\Delta G$ 基础上叠加 MW>500、cLogP>5 与非 `PAINS_Clean` 惩罚）；每轮原子落盘 `al_checkpoint.jsonl`，`--resume` 可从 `last_round + 1` 无缝续跑且零重复对接；产出 `al_rounds_metrics.csv`、`al_surrogate_predictions.csv`（含 `Observed_SILE`、`Target_Mode`，UTF-8 BOM + `QUOTE_ALL`）与完整可被 `dockstudio verify --recalculate` 100% 复算通过的标准交付目录。

### 4.2 原生标准 MCP Server（`dockstudio mcp`，含异步长任务句柄）
零第三方 SDK 依赖，原生支持 MCP `2024-11-05` / `2025-03-26` JSON-RPC 2.0 `stdio` 传输（自动兼容换行分隔 JSON-RPC 与 `Content-Length` 帧头）：
- **客户端配置**（Claude Code / Cursor / Antigravity `mcpServers`）：
  ```json
  {
    "mcpServers": {
      "dockstudio": {
        "command": "dockstudio",
        "args": ["mcp"]
      }
    }
  }
  ```
- **暴露 16 项科学工具**：
  - 同步工具（11 项）：`dockstudio_engines`、`dockstudio_detect_pockets`、`dockstudio_prep_receptor`（支持 `keep_waters` / `water_max_bfactor`）、`dockstudio_prep_ligand`、`dockstudio_dock`、`dockstudio_screen`、`dockstudio_al_screen`、`dockstudio_ensemble_screen`、`dockstudio_inspect`、`dockstudio_verify`、`dockstudio_refine`。
  - 异步长任务句柄（5 项，避免客户端 60–180s 超时）：`dockstudio_screen_start`、`dockstudio_al_screen_start`、`dockstudio_ensemble_screen_start`（独立进程组后台启动，落盘 `mcp_task.json`/`mcp_task.log`）、`dockstudio_task_status`（聚合 `live_telemetry.json`、`al_checkpoint.jsonl`、`manifest` 与日志尾部）、`dockstudio_task_cancel`（`SIGTERM` → 3s → `SIGKILL` 干净回收进程组）。
  - 资源：`dockstudio://schema/data-dictionary`。

## 5. 保守口袋结构水（`--keep-waters`）与多构象系综筛选（`dockstudio ensemble-screen`）

### 5.1 保守口袋结晶水保留（`dockstudio prep receptor --keep-waters`）
```bash
dockstudio prep receptor -i 1HSG.pdb --box-center "13.07,22.47,5.56" --box-size "22.5,22.5,22.5" \
  --keep-waters pocket --water-max-bfactor 40.0 --water-min-hbonds 2 --non-interactive --json
# 亦支持显式指定：--keep-waters "A:324,A:332" 或全保留：--keep-waters all
```
- **安全门禁顺序**：严格在蛋白 `HD == 0` 极性氢门禁通过**之后**才追加水分子，避免水氢掩盖未质子化蛋白受体。
- **物理表示**：为每个保留水生成确定性 TIP3P 几何（$r_{\text{OH}}=0.9572\text{ Å}$，$\angle\text{HOH}=104.52^\circ$）电中性刚体 PDBQT 记录（`O` `-0.834 OA` + `2×H` `+0.417 HD`），并在 `receptor_cofactors.json` 与 `PreparedReceptor.kept_waters` 完整留痕。

### 5.2 多构象系综筛选一键编排（`dockstudio ensemble-screen`）
```bash
dockstudio ensemble-screen -r DFG_in=8YP5.pdb -r DFG_out=3ALN.pdb \
  -l library.smi --box-center "13.07,22.47,5.56" --mode screen \
  --keep-waters pocket --weights "0.7,0.3" -o ensemble_run --json
```
- **口袋局部 $C_\alpha$ Kabsch 自动盒映射**：基于参考构象口袋 $12\text{ Å}$ 内 $C_\alpha$ 原子执行真旋转（$\det(R)=+1$）Kabsch 叠合，将参考搜索盒中心精确映射到各构象坐标系。
- **统一配体准备与 Boltzmann 融合**：`screen` 模式下仅准备 1 次共享配体库；`al-screen` 模式下每构象独立走惰性 3D 主动学习与 `--resume`。跨构象按 $\Delta G_{\text{ens}} = -RT \ln\left(\sum_i w_i e^{-\Delta G_i / RT}\right)$ 融合打分（缺失/碰撞态贡献 0，产生严格构象选择惩罚），自动划分 `PAN_CONFORMATIONAL` / `MULTI_STATE_MODERATE` / `STATE_SELECTIVE`，产出 `ensemble_results.csv`（UTF-8 BOM + `QUOTE_ALL`）、`best_poses/`、`cross_validation_matrix.csv` 与 `ensemble_manifest.json`。
