---
name: dockstudio-virtual-screening
description: Run reproducible molecular docking, D9 redocking validation, TCM dual-track HTVS, active learning screening, multi-conformation ensemble docking, orthogonal refinement, MD export/QC, and cryptographic delivery audits via DockStudio CLI or MCP (27 tools).
---

# DockStudio Agent Skill (`v2.3.0`)

Use this skill whenever asked to dock ligands, screen compound libraries, transfer homologous binding sites, validate docking delivery bundles, diagnose failed runs, or prepare/analyze MD trajectories with DockStudio.

## Transport Modes
- **MCP (preferred)**: Connect to `dockstudio mcp` (stdio) or `POST /mcp` (Streamable HTTP with `Authorization: Bearer $DOCKSTUDIO_MCP_TOKEN`).
- **CLI fallback**: Run `dockstudio <subcommand> --json` for structured machine-readable output.

## Key Tool Surface (27 MCP Tools)
- **Discovery & Preflight**: `dockstudio_doctor`, `dockstudio_engines`, `dockstudio_estimate`, `dockstudio_detect_pockets`, `dockstudio_transfer_site`, `dockstudio_evaluate_tier`
- **Preparation**: `dockstudio_prep_receptor`, `dockstudio_prep_ligand`
- **Docking & Screening (sync/async)**: `dockstudio_dock`, `dockstudio_screen`, `dockstudio_screen_start`, `dockstudio_al_screen`, `dockstudio_al_screen_start`, `dockstudio_ensemble_screen`, `dockstudio_ensemble_screen_start`
- **Task Control (SQLite + GPU leases)**: `dockstudio_task_status`, `dockstudio_task_list`, `dockstudio_task_cancel`
- **Analysis, Validation & Delivery**: `dockstudio_inspect`, `dockstudio_refine`, `dockstudio_cross_validate`, `dockstudio_interaction_tanimoto`, `dockstudio_verify`, `dockstudio_audit`, `dockstudio_report`, `dockstudio_export_md`, `dockstudio_md_analyze`

## Prompt Templates (`prompts/list`)
- `kinase_dual_crystal_sop`
- `tcm_dual_track_screening_sop`
- `diagnose_and_recover_sop`
- `homologous_site_transfer_sop`

## Dynamic Resource URIs (`resources/templates/list`)
- `dockstudio://schema/data-dictionary`
- `dockstudio://system/accel-status`
- `dockstudio://tasks/{task_id}/manifest`
- `dockstudio://tasks/{task_id}/top/{n}`
- `dockstudio://tasks/{task_id}/ligand/{ligand_id}`

## Mandatory Safety & Scientific Rules
1. Always run `dockstudio_estimate` before launching large screens.
2. Always pass `gpu_id` (`"0"`, `"1"`, or `"auto"`) when launching async GPU tasks so concurrent agents respect SQLite GPU leases.
3. Never interpret `rmsd_superposed` as the D9 redocking gate; only `rmsd` (in-place symmetry-corrected) `<= 2.0 Å` passes D9.
4. Never interpret null/blank `PLIP_*` or `CNN_*` columns as `0`.
5. Never overwrite a failed run directory when applying `apply_remediation_from`.
6. Always run `dockstudio_verify` and `dockstudio_audit` before declaring a screening run complete.
