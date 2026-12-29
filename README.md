# DockStudio

**[中文文档](README.zh-CN.md)**

Cross-platform molecular docking platform for **Windows / macOS / Linux** — friendly enough for first-time users, powerful enough for batch virtual screening veterans.

[![Release](https://img.shields.io/github/v/release/2020chenjinkui-cloud/dockstudio)](https://github.com/2020chenjinkui-cloud/dockstudio/releases)
[![CI](https://github.com/2020chenjinkui-cloud/dockstudio/actions/workflows/ci.yml/badge.svg)](https://github.com/2020chenjinkui-cloud/dockstudio/actions/workflows/ci.yml)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-blue)](https://github.com/2020chenjinkui-cloud/dockstudio/releases)

## Why DockStudio

Molecular docking usually means juggling CLI tools, file-format converters and scattered Python scripts. DockStudio wraps the whole pipeline — receptor/ligand preparation, pocket prediction, docking, interaction analysis and quality control — into one desktop app with **full provenance tracking**: every run can be audited, replayed and reproduced.

- **Simple mode**: a five-step wizard with a one-click built-in example (PDB: 1HSG) that takes you from zero to a finished docking result in minutes.
- **Advanced mode**: batch virtual screening with job queues, ranking, CSV export, flexible residues and an equivalent command line you can copy to reproduce any run outside the GUI.

## Features

### Docking engines
- **AutoDock Vina 1.2.7** bundled out of the box — nothing to install
- **smina** engine for Vinardo scoring & off-docking workflows
- **gnina / Uni-Dock** GPU engines as optional plug-ins (Linux + NVIDIA), with runtime path auto-detection
- Engine binaries ship per-platform in the installer; external engines register via settings

### Two working modes
- Five-step wizard: receptor → ligand → pocket → docking → analysis, each step validated with clear guidance
- Built-in **one-click example project**: ligand/receptor of HIV-1 protease (1HSG) pre-staged for a full end-to-end run
- Batch virtual screening: molecule library queues, pause/cancel, affinity ranking, one-click CSV export
- **Dual-track ranking**: `screening_results.csv` ranks parent molecules and TCM-derived aglycones **separately** (`Track` ∈ `parent|aglycone`, with `Rank_By_Affinity` / `Rank_By_ECR` restarting at 1 in each track), and carries `PAINS_Clean` / `Is_Clean_Cluster_Rep` plus PLIP interaction counts
- **`Rank` is a composite (ECR) rank, not an affinity rank** — it is a consensus of affinity, SILE, CNN score and anchor match. Read `Rank_By_Affinity` for the pure binding-energy leaderboard
- **Tier-1 search depth is configurable, not hard-coded**: `--tier1-exhaustiveness` (1–64) / `--tier1-fast` (= 4). The default stays 4 — the measured Uni-Dock GPU run shows exhaustiveness 8 costs ~3x the wall clock per molecule for a ranking shift the external ruler cannot see (see `docs/bench/2026-12-02-tier1-depth-results.json`). `conf.txt` records `tier1_exhaustiveness` so a delivered run can state its own filter depth
- **PLIP interaction counts on Tier 3 + typed anchors**: `--enable-plip-tier3` (default on for the delivered Top-100) runs the isolated PLIP subprocess and fills `PLIP_HBonds` / `PLIP_Anchor_HBonds` / `PLIP_Hydrophobic` / `PLIP_Pi_SaltBridge`; `--anchor-mode contact|hbond|typed` switches the anchor verdict from the P0 4 Å contact rule to interaction-typed matching (`--anchor-typed "GLU179:A:hbond,MET181:A:any"`). When PLIP is unavailable the run degrades to contact, writes `PLIP_UNAVAILABLE` into `Alerts`, and leaves the four columns **empty** (never 0 = "measured zero")
- Flexible receptor residues support with plain-English validation errors
- **Equivalent CLI reproduction**: every GUI run shows the exact `vina`/`smina` command it executes

### Analysis & quality control
- 3D visualization (3Dmol.js) of receptor, pocket and poses
- **PLIP** interaction profiling (H-bonds, hydrophobic, π-stacking, salt bridges…)
- 2D interaction diagrams, screenshot export
- **PoseBusters** pose sanity checks
- Co-crystal ligand RMSD self-docking validation

### Provenance & reproducibility (v2.0)
- Full **event stream (JSONL)** for every step of a run
- One-click **`audit.zip`** audit bundle: inputs (with SHA256), configs, results, environment fingerprint (rdkit / meeko / openbabel versions), engine versions
- **`dockstudio audit` CLI** to inspect and re-verify audit bundles — agent/script friendly
- Pinned dependency upper bounds (e.g. `rdkit<2026.4`) for cross-environment reproducibility

### What's new in v2.2.0
- **Dual-layer offline delivery bundle (`delivery-*.zip`)**: self-contained offline 3Dmol.js review report (bundled via `scripts/backend*.spec`), `tables/`, full `raw/` structures, and machine-readable `manifest.json`
- **Agent / MCP ecosystem & live telemetry**: native zero-dependency JSON-RPC 2.0 MCP server (`dockstudio mcp`, **16 tools** incl. async `*_start`, `dockstudio_task_status`, `dockstudio_task_cancel`), `live_telemetry.json`, `--jsonl-events`, `--fail-fast-on-anomaly`, `dockstudio inspect`, and `agent_manifest.json`
- **Active learning screening (`dockstudio al-screen`)**: pure-2D lazy pool loading with on-demand 3D prep, exact `TanimotoKernelGP` surrogate (`--surrogate auto|tanimoto_gp|ridge`), `--target affinity|sile|penalized`, and `--resume` checkpointing
- **Conserved pocket waters (`prep --keep-waters`) & multi-conformation ensemble (`dockstudio ensemble-screen`)**: neutral TIP3P crystallographic waters (`none|pocket|all|CHAIN:RESNUM`), pocket-local 12 Å Cα Kabsch box mapping, shared library prep, and log-sum-exp Boltzmann ΔG fusion
- **3D orthogonal refinement & storage compaction**: `dockstudio refine`, honest OpenMM-OBC2 fallback, concatenated gzip pose archives (`--scratch-policy compact|keep|purge`), `verify --recalculate` T1/T2 closure, cross-platform `spawn` Stage-2 pool, and 5-module `core/screen_runner.py` refactor

### Getting the right input data
- In-app **input format guidance cards**: what a valid receptor PDB / ligand SDF / SMILES looks like
- Source wizards pointing to **RCSB PDB**, **PubChem** and **ZINC** with step-by-step download instructions
- SMILES quick lookup + built-in **demo molecule library** (10 real approved drugs)
- Bilingual UI (中文 / English)

## Download & install

Grab the latest installer from [Releases](https://github.com/2020chenjinkui-cloud/dockstudio/releases):

| Platform | File | Notes |
|---|---|---|
| Windows | `DockStudio_*_x64-setup.exe` (NSIS) or `*_x64_en-US.msi` | Per-user install, no admin needed; WebView2 required (preinstalled on Win11) |
| macOS (Apple Silicon) | `DockStudio_*_aarch64.dmg` | First launch: right-click → Open (unsigned) |
| Linux | `*.AppImage` / `*_amd64.deb` / `*.x86_64.rpm` | AppImage needs FUSE (install `libfuse2` on modern distros) |

GPU engines (gnina / Uni-Dock) currently support **Linux + NVIDIA**; the installer ships CPU engines for all platforms, GPU engines are detected from your `PATH` / engine settings.

## Quick start

1. Install & launch DockStudio.
2. Choose **Simple mode** → click **Load example project (1HSG)**.
3. Walk the five steps with defaults — you'll get a docked pose, affinity score, PLIP interactions and a PoseBusters report.
4. Open **Export → audit bundle** to see the provenance package, or copy the **equivalent command line** and re-run it in your terminal.

Running your own targets? Drop a receptor PDB (from RCSB) and a ligand (SDF from PubChem, or paste a SMILES) — the guidance cards in each step explain the accepted formats.

## CLI & Agent Operation Guide (v2.2.0)

> Tip: when `--box-center` starts with a negative coordinate (e.g., `-22.788,-12.161,10.307`), always use the `=` syntax `--box-center="-22.788,-12.161,10.307"` so the CLI parser never treats it as a short flag.

### 1. Desktop app: dual-layer offline delivery bundle (`delivery-*.zip`)

After a single docking job or batch screen finishes, export the delivery archive from the results view or via the local REST API:

- Single job: `GET /api/jobs/{jid}/delivery.zip` (`delivery-job-{jid}.zip`)
- Batch screen: `GET /api/batches/{bid}/delivery.zip?top_n=20` (`delivery-batch-{bid}.zip`)

Archive layout (both human-readable and agent-ready):

```text
delivery-*.zip
├── README.md        # Delivery overview and key summary metrics
├── report.html      # Self-contained offline 3D report (bundled 3Dmol-min.js)
├── tables/          # Structured CSV tables (rankings, interactions, funnel stats)
├── raw/             # Full raw receptor/ligand/pose structures and configs
└── manifest.json    # Machine-readable manifest (SHA256 checksums, params, env fingerprint)
```

### 2. High-throughput screening, live telemetry & diagnostics (`screen` + `inspect`)

```bash
# HTVS with JSONL event stream, early high-failure graceful stop (exit code 3), and pose compaction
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

- **Live telemetry**: continuously writes `live_telemetry.json` (throughput, stage counts, failure rate, anomaly status) for external agents/monitors.
- **Scratch compaction**: `--scratch-policy compact` (default) streams `tier1/tier2` `MODEL 1` poses into `intermediate_poses.jsonl.gz` and cleans up small temporary files. Use `keep` to retain all raw directories or `purge` to delete them without archiving.
- **Slicing & diagnostics (`inspect`)**:

```bash
# Run overview & diagnostic prescriptions (JSON for agents)
dockstudio inspect ./run_out --view overview --json
dockstudio inspect ./run_out --view diagnostics --json

# Filter clean top hits / elimination causes / chemotype & cluster summaries
dockstudio inspect ./run_out --view top --only-clean --sort ecr --limit 20 --json
dockstudio inspect ./run_out --view eliminated --limit 20 --json
dockstudio inspect ./run_out --view chemotypes --json
dockstudio inspect ./run_out --view clusters --json

# Full lifecycle trace for a single ligand
dockstudio inspect ./run_out --view ligand --ligand-id <LIGAND_ID> --json
```

### 3. Active learning screening (`dockstudio al-screen`)

Loads the library lazily in 2D and performs on-demand 3D preparation only for candidates selected by the surrogate model each round:

```bash
# Initial diversity seed batch + surrogate-guided acquisition rounds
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

# Resume from al_checkpoint.jsonl for additional rounds
dockstudio al-screen \
  -r receptor.pdb \
  -l library.smi \
  --box-center="13.073,22.467,5.557" \
  --resume --rounds 8 \
  -o ./al_out \
  --json
```

Key options:
- `--surrogate auto|tanimoto_gp|ridge`: `auto` (default) uses exact `TanimotoKernelGP` up to 2,500 training samples and switches to bootstrap `Ridge` above that.
- `--target affinity|sile|penalized`: optimize ΔG (`affinity`), size-independent ligand efficiency (`sile`), or MW/cLogP/PAINS-debiased score (`penalized`).
- `--acquisition ucb|ei|greedy`: exploration/exploitation rule (`ucb` uses `--kappa`, default `1.5`).

### 4. Conserved pocket waters (`prep --keep-waters`) & ensemble screening (`ensemble-screen`)

```bash
# Keep neutral TIP3P crystallographic waters inside the pocket passing B-factor & H-bond thresholds
dockstudio prep receptor \
  -i 1hsg.pdb \
  --box-center="13.073,22.467,5.557" \
  --box-size="22.5,22.5,22.5" \
  --keep-waters pocket \
  --water-max-bfactor 40 \
  --water-min-hbonds 2 \
  --non-interactive --json
# Also accepts --keep-waters none | all | "A:324,A:332"

# Multi-conformation ensemble: 12 A pocket C-alpha Kabsch box mapping + shared 3D prep + Boltzmann fusion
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

For large libraries, switch `--mode screen` to `--mode al-screen` and pass `--init-batch` / `--batch-size` / `--rounds` / `--surrogate` / `--target`. Outputs include `ensemble_results.csv`, `cross_validation_matrix.csv`, `best_poses/`, and `ensemble_summary.json`.

### 5. 3D orthogonal refinement & deterministic recalculation (`refine` + `verify`)

```bash
# Pocket-restrained relaxation + Vina rescoring (honestly falls back to RDKit MMFF94s if OpenMM is absent)
dockstudio refine ./run_out --top-n 10 --backend auto --rescore-vina --json

# Compute 3D orthogonal consensus against a Boltz-2 / AI prediction directory
dockstudio refine ./run_out --boltz-dir ./boltz_preds --top-n 10 --json

# Deterministic T1/T2 verification via local Vina redocking
dockstudio verify ./run_out --recalculate --json
```

### 6. Native MCP server (`dockstudio mcp`, 16 tools)

Zero-dependency JSON-RPC 2.0 MCP server over `stdio` for Claude Desktop, Cursor, or any MCP-compatible agent client:

```bash
# List all 16 registered tools and JSON Schemas
dockstudio mcp --list-tools --json

# Direct single-call smoke test
dockstudio mcp --call-tool dockstudio_engines --json
```

Client `mcpServers` config snippet (you can use the absolute path to `bin/dockstudio` in your conda/venv):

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

Registered **16 MCP tools**:
- **Environment & prep (4)**: `dockstudio_engines`, `dockstudio_detect_pockets`, `dockstudio_prep_receptor`, `dockstudio_prep_ligand`
- **Synchronous docking & screening (4)**: `dockstudio_dock`, `dockstudio_screen`, `dockstudio_al_screen`, `dockstudio_ensemble_screen`
- **Async long-running task handles (5)**: `dockstudio_screen_start`, `dockstudio_al_screen_start`, `dockstudio_ensemble_screen_start`, `dockstudio_task_status`, `dockstudio_task_cancel`
- **Diagnostics, refinement & verification (3)**: `dockstudio_inspect`, `dockstudio_refine`, `dockstudio_verify`

## Docker

```bash
docker compose up --build
# Backend API at http://127.0.0.1:8000 (health: /api/health)
```

The image ships the backend in **server mode** (API only, no UI) — consume it via the REST API / SDK, or point a desktop client at it. An optional GPU worker profile (`docker compose --profile gpu up`) runs a second instance with gnina / Uni-Dock enabled (requires the NVIDIA Container Toolkit).

## Development

```bash
# Backend (FastAPI + domain core + engine plugins, package name: dockstudio)
cd server
pip install -e ".[dev]"
uvicorn dockstudio.api.app:create_app --factory --reload

# Frontend (React 18 + Vite + TypeScript + 3Dmol.js)
cd apps/web
npm install
npm run dev

# Desktop shell (Tauri 2, Rust + sidecar backend)
cd apps/desktop && npm install
npm run tauri dev
```

CLI entry points after `pip install -e server`: `dockstudio` (incl. `dockstudio audit`) and `dockstudio-server`.

### Repository layout

```
server/      Python backend: FastAPI API + core domain + engine plugins
apps/web/    React + Vite frontend (3Dmol.js viewer)
apps/desktop/ Tauri 2 desktop shell (Rust)
resources/   Engine binaries shipped in installers (per-platform, not in git)
scripts/     Packaging, smoke-test, release scripts (fetch_engines.sh, pyinstaller specs…)
docker/      Dockerfile + docker-compose.yml
docs/        Dev docs: API contract, audit schema, SDK, deploy, AI-agent guide
```

## Testing & QA

- **1,248 backend tests** (pytest, 88 files, 24 skipped, incl. real-Vina end-to-end) + ruff lint/format
- **98 frontend tests**
- **Golden redocking regression** over 10 co-crystal targets (weekly self-hosted CI)
- Installers are smoke-tested for real: silent NSIS install on Windows, DEB/AppImage on physical Linux machines
- CI: GitHub Actions (GitHub-hosted for win/mac, self-hosted runner for Linux builds & GPU-adjacent jobs)

## Known limitations

- **Boltz-2 AI affinity re-scoring** is supported as an optional step but requires your own `boltz` installation and a GPU with ≥10 GB VRAM; verified hardware testing is still pending
- macOS packages are built & CI-tested but have not yet been validated on a physical Mac
- gnina / Uni-Dock GPU engines: Linux + NVIDIA only

## Documentation

- [API contract](docs/api-contract.md) · [Audit bundle schema](docs/audit-schema.md) · [SDK](docs/sdk.md) · [Deployment](docs/deploy.md) · [AI-agent guide](docs/ai.md)

## License

License not yet declared — all rights reserved by the author. If you plan to reuse code, please open an issue to discuss.
