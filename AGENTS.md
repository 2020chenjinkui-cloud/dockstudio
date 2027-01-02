# AGENTS.md — DockStudio AI Agent Operational & Scientific Contract

DockStudio (`v2.3.0`) is a reproducible molecular docking, HTVS, active-learning, and ensemble screening platform designed for both human researchers and autonomous AI agents.

## Recommended End-to-End Workflow
1. **Probe environment**: `dockstudio doctor --json` (or MCP `dockstudio_doctor`). Check GPU isolation (`CUDA_VISIBLE_DEVICES`), available engines (`vina`, `unidock`, `gnina`), `PLIP`, `PoseBusters`, and Rust accelerator status.
2. **Preflight estimate**: `dockstudio estimate -l <library> -r <receptor> --json` (or MCP `dockstudio_estimate`). Inspect `blockers`, `warnings`, `effective_pool_estimate`, and `recommended_workflow` (`dock` <= 10, `screen` <= 300, `al-screen` > 300).
3. **Prepare & validate receptor**: `dockstudio prep receptor -i <pdb> --non-interactive --json` (or MCP `dockstudio_prep_receptor`). Preserve catalytic metals (`--keep-metals auto`) and conserved pocket waters (`--keep-waters pocket`) when indicated.
4. **D9 self-redocking gate**: `dockstudio dock -r <rec> --autobox-cocrystal --json`. Require **in-place symmetry-corrected RMSD** (`rmsd`) `<= 2.0 Å`. Never substitute `rmsd_superposed` as the D9 verdict.
5. **Run screening asynchronously**: Use MCP `dockstudio_screen_start`, `dockstudio_al_screen_start`, or `dockstudio_ensemble_screen_start` with explicit `gpu_id` (e.g. `"0"` or `"auto"`) so SQLite GPU lease locking prevents concurrent GPU collisions.
6. **Poll, inspect & diagnose**: Use `dockstudio_task_status`, `dockstudio_task_list`, and `dockstudio_inspect(view="diagnostics")`.
7. **Auto-heal safely**: When applying `apply_remediation_from`, **always write to a new clean `out_dir`**. Never overwrite a failed run directory when `requires_clean_out_dir=true`.
8. **Verify & deliver**: Run `dockstudio_verify`, `dockstudio_audit`, `dockstudio_report` (offline 3Dmol.js + 2D HTML), and `dockstudio_export_md` (gated by PoseCheck and receptor readiness).

## Hard Scientific Guardrails
- **NULL != 0**: If PLIP or GNINA degrades (`PLIP_UNAVAILABLE`, `GNINA_RESCORE_UNAVAILABLE`, `ANCHOR_MODE_DEGRADED`), blank/null columns mean *unmeasured*, NEVER `0`.
- **Scoring noise band**: Differences `< 0.40 kcal/mol` in Vina affinity lie inside the empirical noise band. Do not rank hits solely by tiny Vina deltas; use ECR, multi-seed convergence, PLIP interaction Tanimoto, orthogonal AI/force-field consensus (`dockstudio_refine`), or MD stability (`dockstudio_md_analyze`).
- **TCM dual-track**: Keep `parent` (glycoside) and `aglycone` tracks separated when interpreting `funnel_by_chemotype.csv` and rankings.
- **Homologous site transfer**: Only assign evidence grade `A` when `dockstudio_transfer_site` returns `accepted=true` (pocket Cα RMSD `<= 2.0 Å`, coverage `>= 0.70`).
- **No silent mutations**: Never modify raw input files or pre-existing verified run directories in place.

## MCP & Remote HTTP Security
- **Stdio MCP**: `dockstudio mcp` (supports MCP `2025-03-26` / `2024-11-05`, both newline-delimited and `Content-Length` framing, `prompts/list`, `resources/templates/list`, and `notifications/progress`).
- **Streamable HTTP MCP**: `dockstudio serve --host <host> --port <port>` mounts `POST /mcp`, `GET /mcp` (405), `DELETE /mcp`, and `GET /api/mcp/health`.
- **Auth**: Set `DOCKSTUDIO_MCP_TOKEN=<secret>` to require `Authorization: Bearer <secret>`. Without a token, `/mcp` fails closed (`403`) for non-loopback and forwarded requests.
- **Path sandbox**: Set `DOCKSTUDIO_ALLOWED_ROOTS=/path/to/workspace` to enforce strict directory confinement (blocks traversal, escaping symlinks, and null bytes with `PATH_SANDBOX_VIOLATION`).
- **Persistent task registry**: Backed by SQLite WAL at `$DOCKSTUDIO_DATA_DIR/agent_jobs.db` (survives restarts).
- **Optional Rust accelerator**: `libdockstudio_rs` accelerates Needleman-Wunsch alignment, MaxMin Tanimoto diversity sampling, Tanimoto kernel matrices, and 3D voxel burial counts with exact parity and transparent pure-Python fallback (`DOCKSTUDIO_DISABLE_RUST=1` forces Python).
