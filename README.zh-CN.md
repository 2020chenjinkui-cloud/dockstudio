# DockStudio

**[English](README.md)**

跨平台（**Windows / macOS / Linux**）分子对接平台 —— 新手十分钟出结果，老手批量虚拟筛选也够硬核。

[![Release](https://img.shields.io/github/v/release/2020chenjinkui-cloud/dockstudio)](https://github.com/2020chenjinkui-cloud/dockstudio/releases)
[![CI](https://github.com/2020chenjinkui-cloud/dockstudio/actions/workflows/ci.yml/badge.svg)](https://github.com/2020chenjinkui-cloud/dockstudio/actions/workflows/ci.yml)
[![Platform](https://img.shields.io/badge/平台-Windows%20%7C%20macOS%20%7C%20Linux-blue)](https://github.com/2020chenjinkui-cloud/dockstudio/releases)

## 为什么做 DockStudio

传统分子对接要在命令行工具、格式转换器、散装 Python 脚本之间来回倒腾。DockStudio 把完整流水线 —— 受体/配体准备、口袋预测、对接、相互作用分析、质检 —— 收敛进一个桌面应用，并且**全程可溯源**：每一次运行都可审计、可回放、可复现。

- **简易模式**：五步向导 + 内置一键示例项目（PDB: 1HSG），从零到完整对接结果只要几分钟
- **高级模式**：批量虚拟筛选，任务队列、排行、CSV 导出、柔性残基，并给出等价命令行供脱离 GUI 复现

## 功能总览

### 对接引擎
- **AutoDock Vina 1.2.7** 开箱内置，无需任何安装
- **smina** 引擎（Vinardo 打分 / off-docking 工作流）
- **gnina / Uni-Dock** GPU 引擎可选插拔（Linux + NVIDIA），运行路径自动探测
- 引擎按平台随安装包分发；外部引擎可在设置中注册接入

### 双模式工作流
- 五步向导：受体 → 配体 → 口袋 → 对接 → 分析，每步带校验与明确指引
- 内置**一键示例项目**：HIV-1 蛋白酶（1HSG）受体/配体预置，一键跑通端到端
- 批量虚拟筛选：分子库队列、暂停/取消、亲和性排行、一键 CSV 导出
- **双轨排名**：`screening_results.csv` 把母体分子与中药苷元**分轨**排名（`Track` ∈ `parent|aglycone`，`Rank_By_Affinity` / `Rank_By_ECR` 在各自轨内从 1 开始），并输出 `PAINS_Clean` / `Is_Clean_Cluster_Rep` 与 PLIP 相互作用计数
- **`Rank` 是 ECR 复合分排名，不是亲和力排名**——它由亲和力、SILE、CNN 打分与锚点满足率共识而来；纯结合能榜请看 `Rank_By_Affinity`
- **Tier-1 搜索深度可配置，不再硬编码**：`--tier1-exhaustiveness`（1–64）/ `--tier1-fast`（= 4）。默认仍为 4——Uni-Dock GPU 实测显示 exhaustiveness 8 的单分子墙钟约为 4 的 3 倍，而外部标尺看不到相应的排名改善（见 `docs/bench/2026-12-02-tier1-depth-results.json`）。`conf.txt` 会记录 `tier1_exhaustiveness`，交付包可自证其首层筛选深度
- **Tier 3 PLIP 相互作用计数与 typed 锚点**：`--enable-plip-tier3`（默认对交付 Top-100 开启）复用隔离 PLIP 子进程并写入 `PLIP_HBonds` / `PLIP_Anchor_HBonds` / `PLIP_Hydrophobic` / `PLIP_Pi_SaltBridge` 四列；`--anchor-mode contact|hbond|typed` 把锚点判定从 P0 的 4 Å 接触改为按相互作用类型判定（`--anchor-typed "GLU179:A:hbond,MET181:A:any"`）。PLIP 不可用时降级 contact 并在 `Alerts` 写 `PLIP_UNAVAILABLE`，四列**留空**（绝不以 0 冒充「测到 0 个」）
- 柔性受体残基支持，报错信息说人话
- **等价命令行复现**：每次 GUI 运行都展示其真实执行的 `vina`/`smina` 命令

### 分析与质检
- 受体/口袋/构象 3D 可视化（3Dmol.js）
- **PLIP** 相互作用剖析（氢键、疏水、π 堆积、盐桥……）
- 2D 相互作用示意图、截图导出
- **PoseBusters** 构象合理性质检
- 共晶配体 RMSD 自对接校验

### 可溯源与可复现（2.0 新增）
- 每步运行记录完整**事件流（JSONL）**
- 一键导出 **`audit.zip` 审计包**：输入文件（含 SHA256）、配置、结果、环境指纹（rdkit / meeko / openbabel 版本）、引擎版本
- **`dockstudio audit` CLI** 检查复核审计包 —— 方便 agent / 脚本自动化审计
- 依赖上界锁定（如 `rdkit<2026.4`），保证跨环境可复现

### v2.2.0 核心新增
- **双轨离线结果交付包（`delivery-*.zip`）**：自包含离线 3Dmol.js 审阅报告（`scripts/backend*.spec` 打包离线资源）、`tables/`、`raw/` 完整原始结构与机器可读 `manifest.json`
- **Agent / MCP 生态与实时遥测**：零依赖原生 JSON-RPC 2.0 MCP Server（`dockstudio mcp`，**16 个工具**，含异步 `*_start`、`dockstudio_task_status`、`dockstudio_task_cancel`）、`live_telemetry.json`、`--jsonl-events`、`--fail-fast-on-anomaly`、`dockstudio inspect` 与 `agent_manifest.json`
- **主动学习漏斗筛选（`dockstudio al-screen`）**：纯 2D 惰性加载与按需 3D 制备、`TanimotoKernelGP` 精确核高斯过程代理模型（`--surrogate auto|tanimoto_gp|ridge`）、`--target affinity|sile|penalized` 与 `--resume` 断点续跑
- **保守口袋结晶水（`prep --keep-waters`）与多构象系综筛选（`dockstudio ensemble-screen`）**：支持 `none|pocket|all|CHAIN:RESNUM` 保留中性 TIP3P 水、12 Å 口袋局部 Cα Kabsch 盒子自动映射、共享配体库准备与 Boltzmann 自由能融合（log-sum-exp）
- **3D 正交精修与存算压缩**：`dockstudio refine`、真实 OpenMM-OBC2 诚实回退、中间构象拼接 gzip 归档（`--scratch-policy compact|keep|purge`）、`verify --recalculate` T1/T2 闭环、跨平台 `spawn` Stage-2 并发池及 `core/screen_runner.py` 5 模块解耦重构

### 输入数据从哪来
- 应用内**输入格式规范指引卡**：合法的受体 PDB / 配体 SDF / SMILES 长什么样
- 来源向导直达 **RCSB PDB**、**PubChem**、**ZINC**，含一步步下载指引
- SMILES 即查 + 内置**演示分子库**（10 个真实上市药物）
- 中英双语界面

## 下载安装

到 [Releases](https://github.com/2020chenjinkui-cloud/dockstudio/releases) 页取最新安装包：

| 平台 | 文件 | 说明 |
|---|---|---|
| Windows | `DockStudio_*_x64-setup.exe`（NSIS）/ `*_x64_en-US.msi` | 免管理员安装到用户目录或指定盘；需 WebView2（Win11 自带） |
| macOS（Apple Silicon） | `DockStudio_*_aarch64.dmg` | 首次启动：右键 → 打开（未签名） |
| Linux | `*.AppImage` / `*_amd64.deb` / `*.x86_64.rpm` | AppImage 需 FUSE（新发行版装 `libfuse2`） |

GPU 引擎（gnina / Uni-Dock）目前支持 **Linux + NVIDIA**；安装包全平台内置 CPU 引擎，GPU 引擎从 `PATH` / 引擎设置中自动探测。

## 快速上手

1. 安装并启动 DockStudio
2. 选**简易模式** → 点**加载示例项目（1HSG）**
3. 五步默认参数走完 —— 得到对接构象、亲和性打分、PLIP 相互作用与 PoseBusters 报告
4. 打开**导出 → 审计包**查看溯源档案，或复制**等价命令行**到终端复跑一遍

跑自己的靶点？放入受体 PDB（RCSB 下载）和配体（PubChem 的 SDF，或直接粘 SMILES）—— 每一步的指引卡都会说明接受的格式。

## CLI 与 Agent 操作指南（v2.2.0）

> 提示：若 `--box-center` 坐标以负号开头（例如 `-22.788,-12.161,10.307`），请务必使用等号写法 `--box-center="-22.788,-12.161,10.307"`，避免被 CLI 参数解析器误判为选项标志。

### 1. 三端桌面端：双轨离线结果交付包（`delivery-*.zip`）

完成单分子对接或批量筛选后，既可在桌面端结果页点击导出交付包，也可直接调用本地 REST 端点获取：

- 单任务：`GET /api/jobs/{jid}/delivery.zip`（下载文件名：`delivery-job-{jid}.zip`）
- 批量筛选：`GET /api/batches/{bid}/delivery.zip?top_n=20`（下载文件名：`delivery-batch-{bid}.zip`）

压缩包内同时兼顾人工审阅与 Agent 自动化读取：

```text
delivery-*.zip
├── README.md        # 交付概览与关键指标摘要
├── report.html      # 离线自包含 3D 审阅报告（内置 3Dmol-min.js，断网可用）
├── tables/          # 结构化 CSV 汇总表（排行榜、相互作用、漏斗统计）
├── raw/             # 原始受体/配体/对接构象结构与配置（保留完整数据）
└── manifest.json    # 机器可读清单（SHA256 校验和、参数与环境指纹）
```

### 2. 大吞吐虚拟筛选、实时遥测与自主纠错（`screen` + `inspect`）

```bash
# 大库筛选：开启逐行 JSONL 遥测流、早期高失败率自动优雅早停（退出码 3）与中间构象拼接压缩归档
dockstudio screen \
  -r receptor.pdb \
  -l library.smi \
  --box-center="13.073,22.467,5.557" \
  --box-size="22.5,22.5,22.5" \
  --jsonl-events \
  --fail-fast-on-anomaly \
  --scratch-policy compact \
  -o ./run_out
```

- **实时遥测**：运行期间持续写入 `live_telemetry.json`（含吞吐率、阶段计数、失败率与异常状态），供外部 Agent 或监控脚本实时读取。
- **中间构象治理**：`--scratch-policy compact`（默认）将 `tier1/tier2` 的 `MODEL 1` 流式归档为 `intermediate_poses.jsonl.gz` 并清理海量小文件；另可选 `keep`（全量保留）或 `purge`（直接清理）。
- **切片查询与异常诊断（`inspect`）**：

```bash
# 总览与诊断处方（JSON 输出供 Agent 解析）
dockstudio inspect ./run_out --view overview --json
dockstudio inspect ./run_out --view diagnostics --json

# 过滤洁净 Top 候选 / 查看淘汰死因 / 化学型与骨架簇统计
dockstudio inspect ./run_out --view top --only-clean --sort ecr --limit 20 --json
dockstudio inspect ./run_out --view eliminated --limit 20 --json
dockstudio inspect ./run_out --view chemotypes --json
dockstudio inspect ./run_out --view clusters --json

# 单分子全生命周期穿透追踪
dockstudio inspect ./run_out --view ligand --ligand-id <LIGAND_ID> --json
```

### 3. 主动学习高通量筛选（`dockstudio al-screen`）

使用纯 2D 惰性加载 + 按需 3D 制备，配合代理模型引导分轮采集（仅对高潜力或高不确定性候选执行 3D 制备与真实对接）：

```bash
# 首轮随机多样性种子 + 代理模型迭代采集
dockstudio al-screen \
  -r receptor.pdb \
  -l library.smi \
  --box-center="13.073,22.467,5.557" \
  --box-size="22.5,22.5,22.5" \
  --init-batch 50 \
  --batch-size 50 \
  --rounds 5 \
  --surrogate auto \
  --target penalized \
  --acquisition ucb \
  -c 16 --cpu-per-job 2 --prep-workers 4 \
  -o ./al_out \
  --json

# 从 al_checkpoint.jsonl 断点续跑更多轮次
dockstudio al-screen \
  -r receptor.pdb \
  -l library.smi \
  --box-center="13.073,22.467,5.557" \
  --resume --rounds 8 \
  -o ./al_out \
  --json
```

关键参数：
- `--surrogate auto|tanimoto_gp|ridge`：`auto`（默认）在训练样本 ≤ 2500 时使用精确核高斯过程 `TanimotoKernelGP`，更大规模自动切换 Bootstrap `Ridge`。
- `--target affinity|sile|penalized`：`affinity` 优化结合能 ΔG、`sile` 优化尺寸无关效率 SILE、`penalized` 引入 MW/cLogP/PAINS 去偏置惩罚。
- `--acquisition ucb|ei|greedy`：探索/利用策略（`ucb` 可配合 `--kappa`，默认 `1.5`）。

### 4. 保守口袋结晶水（`prep --keep-waters`）与多构象系综筛选（`ensemble-screen`）

```bash
# 受体预处理：保留口袋内满足 B-factor 与极性氢键接触阈值的中性 TIP3P 结晶水
dockstudio prep receptor \
  -i 1hsg.pdb \
  --box-center="13.073,22.467,5.557" \
  --box-size="22.5,22.5,22.5" \
  --keep-waters pocket \
  --water-max-bfactor 40 \
  --water-min-hbonds 2 \
  --non-interactive --json
# 也支持 --keep-waters none | all | "A:324,A:332"

# 多构象系综一键编排：12 Å 口袋 Cα Kabsch 自动盒子映射 + 共享配体库 3D 准备 + Boltzmann ΔG 融合
dockstudio ensemble-screen \
  -r 8YP5=8yp5.pdb \
  -r 3ALN=3aln.pdb \
  -l library.smi \
  --box-center="-22.788,-12.161,10.307" \
  --box-size="22.5,22.5,22.5" \
  --keep-waters pocket \
  --mode screen \
  --weights "0.5,0.5" \
  -c 16 --cpu-per-job 2 \
  -o ./ensemble_out \
  --json
```

大库可将 `--mode screen` 改为 `--mode al-screen` 并传入 `--init-batch` / `--batch-size` / `--rounds` / `--surrogate` / `--target`。输出包含：`ensemble_results.csv`、`cross_validation_matrix.csv`、`best_poses/` 与 `ensemble_summary.json`。

### 5. 3D 正交精修与确定性重算验收（`refine` + `verify`）

```bash
# 对筛选结果 Top-N 执行口袋约束松弛与 Vina 重打分（无 OpenMM 时诚实回退至 RDKit MMFF94s+软核势）
dockstudio refine ./run_out --top-n 10 --backend auto --rescore-vina --json

# 结合 Boltz-2 / AI 复合物预测目录计算 3D 正交共识
dockstudio refine ./run_out --boltz-dir ./boltz_preds --top-n 10 --json

# 确定性验收闭环（调用本地 Vina 真实重对接验算 T1/T2）
dockstudio verify ./run_out --recalculate --json
```

### 6. 原生 MCP Server（`dockstudio mcp`，16 个工具）

内置零依赖 JSON-RPC 2.0 MCP Server（`stdio` 传输），可直接接入 Claude Desktop、Cursor 或其他兼容 MCP 的 Agent 客户端：

```bash
# 列出全部 16 个工具及 JSON Schema
dockstudio mcp --list-tools --json

# 单次调试调用
dockstudio mcp --call-tool dockstudio_engines --json
```

客户端 `mcpServers` 配置示例（`command` 可填绝对路径，如 conda 环境内的 `bin/dockstudio`）：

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

已注册的 **16 个 MCP 工具**：
- **环境与准备（4）**：`dockstudio_engines`、`dockstudio_detect_pockets`、`dockstudio_prep_receptor`、`dockstudio_prep_ligand`
- **同步对接与筛选（4）**：`dockstudio_dock`、`dockstudio_screen`、`dockstudio_al_screen`、`dockstudio_ensemble_screen`
- **异步长任务句柄（5）**：`dockstudio_screen_start`、`dockstudio_al_screen_start`、`dockstudio_ensemble_screen_start`、`dockstudio_task_status`、`dockstudio_task_cancel`
- **诊断、精修与验收（3）**：`dockstudio_inspect`、`dockstudio_refine`、`dockstudio_verify`

## Docker

```bash
docker compose up --build
# 后端 API：http://127.0.0.1:8000（健康检查 /api/health）
```

镜像为**纯后端服务模式**（API 无界面）—— 通过 REST API / SDK 消费，或作为桌面客户端的算力后端。可选 GPU worker：`docker compose --profile gpu up`，启 gnina / Uni-Dock 实例（需 NVIDIA Container Toolkit）。

## 开发

```bash
# 后端（FastAPI + 核心域 + 引擎插件，包名 dockstudio）
cd server
pip install -e ".[dev]"
uvicorn dockstudio.api.app:create_app --factory --reload

# 前端（React 18 + Vite + TypeScript + 3Dmol.js）
cd apps/web
npm install
npm run dev

# 桌面壳（Tauri 2，Rust + 后端 sidecar）
cd apps/desktop && npm install
npm run tauri dev
```

`pip install -e server` 后提供 CLI：`dockstudio`（含 `dockstudio audit`）与 `dockstudio-server`。

### 仓库结构

```
server/      Python 后端：FastAPI API + 核心域 + 引擎插件
apps/web/    React + Vite 前端（3Dmol.js 查看器）
apps/desktop/ Tauri 2 桌面壳（Rust）
resources/   随安装包分发的引擎二进制（按平台分目录，不入 git）
scripts/     打包、冒烟、发版脚本（fetch_engines.sh、pyinstaller spec……）
docker/      Dockerfile + docker-compose.yml
docs/        开发文档：API 契约、审计包规范、SDK、部署、AI agent 指南
```

## 测试与质控

- **1,248 个后端测试**（pytest，88 个文件，24 skipped，含真实 Vina 端到端）+ ruff 静态检查/格式化
- **98 个前端测试**
- **10 个共晶靶点金标准重对接回归**（自托管 CI 每周自动跑）
- 安装包实测：Windows NSIS 静默安装、Linux 实体机 DEB/AppImage 安装验证
- CI：GitHub Actions（win/mac 走托管 runner，Linux 构建与 GPU 相关 job 走自托管 runner）

## 已知限制

- **Boltz-2 AI 亲和性复核**：作为可选步骤支持，但需自备 `boltz` 安装与 ≥10GB 显存 GPU，真机验证仍在排队
- macOS 安装包已构建并过 CI，但尚未在实体 Mac 上验证
- gnina / Uni-Dock GPU 引擎仅 Linux + NVIDIA

## 文档

- [API 契约](docs/api-contract.md) · [审计包规范](docs/audit-schema.md) · [SDK](docs/sdk.md) · [部署](docs/deploy.md) · [AI agent 指南](docs/ai.md)

## 许可证

尚未声明许可证 —— 保留作者全部权利。如需复用代码，请先开 issue 讨论。
