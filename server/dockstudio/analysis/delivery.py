"""Unified dual-layer delivery bundle (human-readable offline report + full raw & structured data).

Produces clean, zero-loss ZIP archives for single docking jobs (``delivery-job-<id>.zip``)
and batch screening runs (``delivery-batch-<id>.zip``) delivered from the three-platform
desktop/web application or API:

* ``manifest.json`` — machine/Agent-readable root index with schema version, data dictionary,
  environment fingerprint, parameters, co-crystal D9 metrics, degradation ledger, and per-file
  SHA256 checksums.
* ``README.md`` — concise human-readable summary and archive layout reference.
* ``report/`` — 100% offline self-contained HTML 3D report / Top-Hits 3D workbench, PyMOL
  ``.pml`` session script with portable relative paths, and 2D SVG diagrams.
* ``tables/`` — UTF-8 BOM + ``QUOTE_ALL`` CSV tables (string IDs, formula-safe text, explicit
  empty cells for unmeasured values).
* ``raw/`` — complete provenance and reproducible raw files (``snapshot.json``, ``events.jsonl``,
  ``conf.txt``, ``reproduce.sh``, engine logs, prepared receptor PDB/PDBQT/co-crystal SDF, and
  all ligand PDBQT + template-restored pose SDFs).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import shlex
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import __version__
from ..core.events import env_fingerprint
from ..degradation import LEDGER
from ..logging import get_logger
from ..models import (
    AiRescoreTask,
    BatchRow,
    BatchSummary,
    Box,
    DockParams,
    Job,
    JobStatus,
    PoseAnalysis,
    PreparedLigand,
    PreparedReceptor,
    Project,
)
from .crystal import (
    D9_THRESHOLD_A,
    INPLACE_METRIC,
    METRIC_LABELS_ZH,
    SUPERPOSED_METRIC,
    CrystalPoseRmsd,
    best_pose_rmsd,
    cocrystal_reference,
    pose_rmsd_series,
)
from .diagram import generate_diagram_svg
from .interactions import analyze_job_poses
from .report import build_offline_review_bundle, find_3dmol_bundle, generate_report

log = get_logger("analysis.delivery")

DELIVERY_SCHEMA_VERSION = "1.0.0"

_DISCLAIMER_ZH = (
    "对接打分（kcal/mol）为经验打分函数的相对排序指标，不是实验结合自由能或 Kd 实测值，"
    "不可跨靶点直接比较；0.3–0.4 kcal/mol 以内的微小差异通常处于随机采样噪声带。"
)

DATA_DICTIONARY: dict[str, Any] = {
    "csv_contract": {
        "encoding": "utf-8-sig (UTF-8 with BOM)",
        "quoting": "csv.QUOTE_ALL",
        "id_type": "string (must be loaded with dtype=str to prevent scientific-notation corruption)",
        "empty_cell_semantics": "null / unmeasured (never treat empty string as measured 0)",
    },
    "metrics": {
        "Affinity_kcal_mol": (
            "Empirical docking score (kcal/mol, more negative = stronger predicted rank); "
            "relative ranking metric only, not experimental binding free energy."
        ),
        "pose_order": (
            "Native pose ordering of the engine: 'affinity' for vina/smina/unidock, "
            "'cnn_score' for gnina. Always consult Top_Affinity_kcal_mol for pure energy comparison."
        ),
        "Crystal_Inplace_RMSD_A": (
            f"Criterion metric ({INPLACE_METRIC}, rdMolAlign.CalcRMS without rigid-body alignment). "
            f"Answers D9: whether the docked pose reproduces the co-crystal ligand in place (<= {D9_THRESHOLD_A:.1f} A = PASS)."
        ),
        "Crystal_Superposed_RMSD_A": (
            f"Auxiliary metric ({SUPERPOSED_METRIC}, rdMolAlign.GetBestRMS after optimal superposition). "
            "Measures internal conformer similarity only; blind to pocket drift and never used as D9 verdict."
        ),
        "PoseCheck_OK": (
            "1 = passed all active geometry/PoseBusters checks, 0 = has error/warning issues, "
            "empty = pose check unavailable."
        ),
        "Boltz_Log_IC50": (
            "Optional orthogonal AI prediction (log10 IC50 in uM base from sequence + SMILES; "
            "pose-independent)."
        ),
    },
}

JOB_SCORES_COLUMNS: tuple[str, ...] = (
    "Job_ID",
    "Receptor_ID",
    "Ligand_ID",
    "Ligand_Name",
    "SMILES",
    "Pose_Index",
    "Affinity_kcal_mol",
    "RMSD_LB_A",
    "RMSD_UB_A",
    "CNN_Score",
    "CNN_Affinity",
    "Crystal_Inplace_RMSD_A",
    "Crystal_Superposed_RMSD_A",
    "D9_Status",
    "PoseCheck_OK",
    "PoseCheck_Source",
    "PoseCheck_Issue_Count",
    "Interaction_Source",
    "HBonds_Count",
    "Hydrophobic_Count",
    "Pi_Stacking_Count",
    "Salt_Bridge_Count",
    "Boltz_Log_IC50",
    "Boltz_Binder_Prob",
)

INTERACTIONS_COLUMNS: tuple[str, ...] = (
    "Job_ID",
    "Ligand_ID",
    "Pose_Index",
    "Source",
    "Type",
    "Residue",
    "Distance_A",
    "Angle_Deg",
    "Detail",
    "Protein_Coords",
    "Ligand_Coords",
)

POSECHECK_COLUMNS: tuple[str, ...] = (
    "Job_ID",
    "Ligand_ID",
    "Pose_Index",
    "Source",
    "Overall_OK",
    "Rule",
    "Severity",
    "Message",
)

BATCH_SCORES_COLUMNS: tuple[str, ...] = (
    "Rank",
    "Batch_ID",
    "Job_ID",
    "Ligand_ID",
    "Ligand_Name",
    "SMILES",
    "Status",
    "Top_Affinity_kcal_mol",
    "N_Poses",
    "Pose1_Crystal_Inplace_RMSD_A",
    "Pose1_D9_Status",
    "Pose1_PoseCheck_OK",
    "Pose1_Interaction_Source",
    "Pose1_HBonds_Count",
    "Pose1_Hydrophobic_Count",
    "Error",
)


def _csv_safe(value: Any) -> str:
    s = str(value) if value is not None else ""
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def _fmt_num(val: float | None, digits: int = 3) -> str:
    if val is None:
        return ""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(f):
        return ""
    return f"{f:.{digits}f}"


def _csv_bytes(headers: tuple[str, ...], rows: list[list[Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, quoting=csv.QUOTE_ALL, lineterminator="\n")
    writer.writerow(list(headers))
    for row in rows:
        writer.writerow(["" if cell is None else str(cell) for cell in row])
    return ("\ufeff" + buf.getvalue()).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _BundleWriter:
    """Writes archive entries while recording exact SHA256 & byte size for manifest.json."""

    def __init__(self, zf: zipfile.ZipFile) -> None:
        self._zf = zf
        self._seen: set[str] = set()
        self.files: list[dict[str, Any]] = []

    def add_bytes(self, arcname: str, data: bytes, category: str) -> None:
        if arcname in self._seen:
            return
        self._seen.add(arcname)
        self._zf.writestr(arcname, data)
        self.files.append(
            {
                "path": arcname,
                "sha256": _sha256_bytes(data),
                "bytes": len(data),
                "category": category,
            }
        )

    def add_text(self, arcname: str, text: str, category: str) -> None:
        self.add_bytes(arcname, text.encode("utf-8"), category)

    def add_file(self, arcname: str, path: Path | None, category: str) -> bool:
        if path is None or not Path(path).is_file() or arcname in self._seen:
            return False
        p = Path(path)
        self._seen.add(arcname)
        self._zf.write(p, arcname=arcname)
        self.files.append(
            {
                "path": arcname,
                "sha256": _sha256_path(p),
                "bytes": p.stat().st_size,
                "category": category,
            }
        )
        return True


def _build_conf_txt(box: Box, params: DockParams, *, has_flex: bool = False) -> str:
    lines = [
        f"center_x = {box.center[0]:.3f}",
        f"center_y = {box.center[1]:.3f}",
        f"center_z = {box.center[2]:.3f}",
        f"size_x = {box.size[0]:.3f}",
        f"size_y = {box.size[1]:.3f}",
        f"size_z = {box.size[2]:.3f}",
        f"exhaustiveness = {params.exhaustiveness}",
        f"num_modes = {params.num_modes}",
        f"energy_range = {params.energy_range:g}",
        f"cpu = {params.cpu}",
        f"scoring = {params.scoring}",
    ]
    if params.seed is not None:
        lines.append(f"seed = {params.seed}")
    if has_flex:
        lines.append("flex_pdbqt = flex.pdbqt")
    return "\n".join(lines) + "\n"


def _build_reproduce_sh(engine: str, box: Box, params: DockParams, has_flex: bool = False) -> str:
    bin_name = "vina" if engine == "vina" else engine
    cmd = [
        bin_name,
        "--receptor",
        "raw/receptor/receptor.pdbqt",
        "--ligand",
        "raw/poses/ligand.pdbqt",
        "--center_x",
        f"{box.center[0]:.3f}",
        "--center_y",
        f"{box.center[1]:.3f}",
        "--center_z",
        f"{box.center[2]:.3f}",
        "--size_x",
        f"{box.size[0]:.3f}",
        "--size_y",
        f"{box.size[1]:.3f}",
        "--size_z",
        f"{box.size[2]:.3f}",
        "--exhaustiveness",
        str(params.exhaustiveness),
        "--num_modes",
        str(params.num_modes),
        "--energy_range",
        f"{params.energy_range:g}",
        "--cpu",
        str(params.cpu),
    ]
    if params.seed is not None:
        cmd.extend(["--seed", str(params.seed)])
    if params.scoring and not (bin_name == "vina" and params.scoring == "vina"):
        cmd.extend(["--scoring", params.scoring])
    if has_flex:
        cmd.extend(["--flex", "raw/receptor/flex.pdbqt"])
    cmd.extend(["--out", "reproduced_out.pdbqt"])
    quoted = " ".join(shlex.quote(part) for part in cmd)
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "# Run from the unzipped delivery bundle root directory:\n"
        f"{quoted}\n"
    )


def _merge_ai_rescore(tasks: list[AiRescoreTask]) -> dict[int, dict[str, float | None]]:
    out: dict[int, dict[str, float | None]] = {}
    for task in tasks:
        if task.status != JobStatus.completed:
            continue
        for item in task.results:
            out[int(item.pose_index)] = {
                "log_ic50": float(item.log_ic50) if item.log_ic50 is not None else None,
                "binder_probability": (
                    float(item.binder_probability) if item.binder_probability is not None else None
                ),
            }
    return out


def _resolve_receptor_artifacts(
    receptor: PreparedReceptor | None,
) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if receptor is None:
        return found
    pdbqt = Path(receptor.pdbqt_path)
    if pdbqt.is_file():
        found["receptor.pdbqt"] = pdbqt
    orig = Path(receptor.original_path)
    if orig.is_file():
        found["original.pdb"] = orig
    rec_dir = pdbqt.parent
    for fname in (
        "receptor_protein.pdb",
        "receptor_clean.pdb",
        "cocrystals.json",
        "receptor_cofactors.json",
    ):
        cand = rec_dir / fname
        if cand.is_file():
            found[fname] = cand
    if receptor.flex_pdbqt_path and Path(receptor.flex_pdbqt_path).is_file():
        found["flex.pdbqt"] = Path(receptor.flex_pdbqt_path)
    _, crystal_sdf = cocrystal_reference(rec_dir)
    if crystal_sdf is not None and crystal_sdf.is_file():
        found["crystal_ligand.sdf"] = crystal_sdf
    return found


def _build_job_pml(
    has_protein_pdb: bool,
    has_receptor_pdbqt: bool,
    has_crystal: bool,
    pose_indices: list[int],
    top_interactions: list[Any],
) -> str:
    lines = [
        "# DockStudio Portable PyMOL Session Script",
        "# Usage: pymol report/inspect_poses.pml",
        "bg_color white",
    ]
    if has_protein_pdb:
        lines += [
            "load ../raw/receptor/receptor_protein.pdb, receptor",
            "hide everything, receptor",
            "show cartoon, receptor",
            "color gray80, receptor",
        ]
    elif has_receptor_pdbqt:
        lines += [
            "load ../raw/receptor/receptor.pdbqt, receptor",
            "hide everything, receptor",
            "show cartoon, receptor",
            "color gray80, receptor",
        ]
    if has_crystal:
        lines += [
            "load ../raw/receptor/crystal_ligand.sdf, cocrystal_ref",
            "show sticks, cocrystal_ref",
            "color orange, cocrystal_ref",
        ]
    for idx in pose_indices:
        lines += [
            f"load ../raw/poses/pose_{idx}.sdf, pose_{idx}",
            f"show sticks, pose_{idx}",
        ]
        if idx > 1:
            lines.append(f"disable pose_{idx}")
    residues: list[str] = []
    for it in top_interactions:
        raw_res = str(getattr(it, "residue", "") or "")
        if ":" in raw_res:
            left, chain = raw_res.split(":", 1)
            digits = "".join(ch for ch in left if ch.isdigit() or ch == "-")
            if digits and chain:
                sel = f"(receptor and chain {chain} and resi {digits})"
                if sel not in residues:
                    residues.append(sel)
    if residues:
        joined = " or ".join(residues[:16])
        lines += [
            f"select key_pocket_residues, {joined}",
            "show sticks, key_pocket_residues",
            "color marine, key_pocket_residues and elem C",
        ]
    if pose_indices:
        lines.append("zoom pose_1, 8")
    return "\n".join(lines) + "\n"


def _build_job_readme(
    job: Job,
    project_name: str,
    receptor_name: str,
    ligand_name: str,
    ligand_smiles: str,
    analyses_by_idx: dict[int, PoseAnalysis],
    crystal_ref: str | None,
    crystal_series: dict[int, CrystalPoseRmsd] | None,
    ai_by_pose: dict[int, dict[str, float | None]],
    inlined_3dmol: bool,
) -> str:
    box = job.request.box
    params = job.request.params
    result = job.result
    poses = result.poses if result else []
    offline_note = "已内联 3Dmol.js（断网可直接交互查看 3D 结构）" if inlined_3dmol else "CDN 模式"

    parts = [
        f"# DockStudio 对接结果交付包 — `{job.id}`\n\n",
        "## 1. 任务与参数概览\n\n",
        f"- **项目**: {project_name} (`{job.project_id}`)\n",
        f"- **任务 ID**: `{job.id}` · **状态**: `{job.status.value}`\n",
        f"- **引擎**: `{job.request.engine}`"
        + (f" (`{result.engine_version}`)" if result else "")
        + f" · **打分函数**: `{params.scoring}`\n",
        f"- **受体**: `{receptor_name}` (`{job.request.receptor_id}`)\n",
        f"- **配体**: `{ligand_name}` (`{job.request.ligand_id}`)"
        + (f" · **SMILES**: `{ligand_smiles}`" if ligand_smiles else "")
        + "\n",
        (
            f"- **搜索盒**: 中心 `({box.center[0]:.3f}, {box.center[1]:.3f}, {box.center[2]:.3f})` Å · "
            f"尺寸 `{box.size[0]:.1f} × {box.size[1]:.1f} × {box.size[2]:.1f}` Å\n"
        ),
        (
            f"- **采样参数**: `exhaustiveness={params.exhaustiveness}`, `num_modes={params.num_modes}`, "
            f"`energy_range={params.energy_range:g}`, `cpu={params.cpu}`, `seed={params.seed}`\n"
        ),
        f"- **可视化报告**: `report/report.html`（{offline_note}） · PyMOL 脚本: `report/inspect_poses.pml`\n\n",
        "## 2. 姿态打分与质检速览\n\n",
    ]
    if not poses:
        parts.append("- 当前任务无可用输出姿态。\n\n")
    else:
        parts.append(
            "| Pose | 打分 (kcal/mol) | RMSD l.b./u.b. (Å) | 原位共晶 RMSD (D9) | 质检 (PoseCheck) | 氢键 / 疏水 | Boltz logIC50 |\n"
            "|---|---|---|---|---|---|---|\n"
        )
        for p in poses:
            c_item = (crystal_series or {}).get(p.index)
            d9_cell = (
                f"{c_item.inplace_rmsd:.3f} Å ({c_item.d9_status()})"
                if c_item and c_item.inplace_rmsd is not None
                else "—"
            )
            ana = analyses_by_idx.get(p.index)
            pc_cell = "—"
            if ana and ana.pose_check is not None:
                pc_cell = f"{'PASS' if ana.pose_check.ok else 'ISSUE'} ({ana.pose_check.source})"
            hb = sum(1 for i in (ana.interactions if ana else []) if i.type == "hbond")
            hy = sum(1 for i in (ana.interactions if ana else []) if i.type == "hydrophobic")
            int_cell = f"{hb} / {hy} ({ana.source})" if ana else "—"
            ai_item = ai_by_pose.get(p.index)
            ai_cell = (
                f"{ai_item['log_ic50']:.3f}"
                if (ai_item and ai_item.get("log_ic50") is not None)
                else "—"
            )
            rmsd_pair = (
                f"{p.rmsd_lb:.2f} / {p.rmsd_ub:.2f}"
                if p.rmsd_lb is not None and p.rmsd_ub is not None
                else "—"
            )
            parts.append(
                f"| #{p.index} | **{p.affinity:.2f}** | {rmsd_pair} | {d9_cell} | {pc_cell} | {int_cell} | {ai_cell} |\n"
            )
        if crystal_ref:
            parts.append(
                f"\n> 共晶参考配体: `{crystal_ref}`（D9 判据采用原位 `{INPLACE_METRIC}`，阈值 ≤ {D9_THRESHOLD_A:.1f} Å）。\n"
            )
        parts.append("\n")

    parts.extend(
        [
            "## 3. 数据包目录结构\n\n",
            "- `manifest.json`：全包机器可读总索引（字段数据字典、参数快照、SHA256 文件完整性清单、降级记录）。\n",
            "- `report/`：离线 HTML 3D 报告 (`report.html`)、PyMOL 会话脚本 (`inspect_poses.pml`) 与 2D 互作图 (`diagrams/*.svg`)。\n",
            "- `tables/`：UTF-8 BOM + 全引号标准 CSV 表（`scores.csv`、`interactions.csv`、`posecheck.csv`，所有 ID 为字符串）。\n",
            "- `raw/`：零损耗原始数据（`snapshot.json`、`events.jsonl`、`conf.txt`、`reproduce.sh`、`logs/engine.log`、`receptor/*` 与还原键级的 `poses/pose_*.sdf` + `out.pdbqt`）。\n\n",
            "## 4. 科学边界声明\n\n",
            f"{_DISCLAIMER_ZH}\n",
        ]
    )
    return "".join(parts)


def build_job_delivery_zip(
    job: Job,
    out_path: Path,
    *,
    project: Project | None = None,
    receptor: PreparedReceptor | None = None,
    ligand: PreparedLigand | None = None,
    events: list[dict[str, Any]] | None = None,
    input_hashes: dict[str, str] | None = None,
    rescore_tasks: list[AiRescoreTask] | None = None,
    job_dir: Path | None = None,
) -> Path:
    """Assemble a complete human-readable + raw-data delivery ZIP for a single job."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    project_obj = project or Project(
        id=str(job.project_id),
        name=str(job.project_id),
        path=str(out_path.parent),
        created_at=job.created_at,
    )
    receptor_name = (
        Path(receptor.original_path).name
        if receptor and receptor.original_path
        else str(job.request.receptor_id)
    )
    ligand_name = (
        (ligand.name or str(ligand.id)) if ligand is not None else str(job.request.ligand_id)
    )
    ligand_smiles = (ligand.smiles or "") if ligand is not None else ""

    rec_files = _resolve_receptor_artifacts(receptor)
    protein_pdb = rec_files.get("receptor_protein.pdb") or rec_files.get("receptor_clean.pdb")
    if protein_pdb is None:
        protein_pdb = rec_files.get("original.pdb")

    pose_paths: list[Path] = []
    if job.result is not None:
        pose_paths = [Path(p.file) for p in job.result.poses if p.file and Path(p.file).is_file()]
    run_dir = Path(job.result.run_dir) if (job.result and job.result.run_dir) else None
    work_dir = job_dir or run_dir or out_path.parent

    analyses: list[PoseAnalysis] = []
    if job.result is not None and protein_pdb is not None and pose_paths:
        try:
            analyses = analyze_job_poses(
                protein_pdb,
                pose_paths,
                work_dir,
                pose_indices=list(range(1, len(pose_paths) + 1)),
                box=job.result.box,
            )
        except Exception as exc:  # 降级兜底
            log.warning("pose analysis during delivery assembly failed: %s", exc)
    analyses_by_idx = {a.pose_index: a for a in analyses}

    crystal_ref: str | None = None
    crystal_sdf: Path | None = None
    crystal_series: dict[int, CrystalPoseRmsd] | None = None
    if receptor is not None and pose_paths:
        crystal_ref, crystal_sdf = cocrystal_reference(Path(receptor.pdbqt_path).parent)
        if crystal_sdf is not None:
            try:
                crystal_series = pose_rmsd_series(crystal_sdf, pose_paths)
            except Exception as exc:  # 降级兜底
                log.warning("co-crystal RMSD during delivery assembly failed: %s", exc)

    diagrams: dict[int, str] = {}
    for idx, p_path in enumerate(pose_paths, start=1):
        ana = analyses_by_idx.get(idx)
        try:
            diagrams[idx] = generate_diagram_svg(
                p_path,
                ana.interactions if ana else [],
                title=f"{ligand_name} (pose {idx})",
            )
        except Exception as exc:  # 降级兜底
            log.debug("2D diagram skipped for pose %d: %s", idx, exc)

    ai_tasks = list(rescore_tasks or [])
    ai_by_pose = _merge_ai_rescore(ai_tasks)

    inlined_3dmol = find_3dmol_bundle() is not None
    report_html = ""
    if job.result is not None:
        report_html = generate_report(
            project=project_obj,
            request=job.request,
            result=job.result,
            pose_analyses=analyses,
            receptor_pdb_path=protein_pdb or Path("__missing_receptor__.pdb"),
            pose_sdf_paths=pose_paths,
            receptor_name=receptor_name,
            ligand_name=ligand_name,
            diagram_svg=diagrams.get(1, ""),
            crystal_reference=crystal_ref,
            crystal_rmsd_series=crystal_series,
            crystal_sdf_path=crystal_sdf,
            offline_3dmol=True,
        )

    score_rows: list[list[Any]] = []
    interaction_rows: list[list[Any]] = []
    posecheck_rows: list[list[Any]] = []

    jid_str = str(job.id)
    rid_str = str(job.request.receptor_id)
    lid_str = str(job.request.ligand_id)

    for p in job.result.poses if job.result else []:
        ana = analyses_by_idx.get(p.index)
        c_rmsd = (crystal_series or {}).get(p.index)
        pc = ana.pose_check if ana else None
        ai_item = ai_by_pose.get(p.index)
        ints = ana.interactions if ana else []

        hb_cnt = sum(1 for i in ints if i.type == "hbond") if ana else None
        hy_cnt = sum(1 for i in ints if i.type == "hydrophobic") if ana else None
        pi_cnt = sum(1 for i in ints if i.type == "pi_stacking") if ana else None
        sb_cnt = sum(1 for i in ints if i.type == "salt_bridge") if ana else None

        score_rows.append(
            [
                _csv_safe(jid_str),
                _csv_safe(rid_str),
                _csv_safe(lid_str),
                _csv_safe(ligand_name),
                _csv_safe(ligand_smiles),
                str(p.index),
                _fmt_num(p.affinity, 3),
                _fmt_num(p.rmsd_lb, 3),
                _fmt_num(p.rmsd_ub, 3),
                _fmt_num(p.cnn_score, 4),
                _fmt_num(p.cnn_affinity, 3),
                _fmt_num(c_rmsd.inplace_rmsd, 3) if c_rmsd else "",
                _fmt_num(c_rmsd.superposed_rmsd, 3) if c_rmsd else "",
                c_rmsd.d9_status() if c_rmsd else "SKIP",
                "" if pc is None else ("1" if pc.ok else "0"),
                _csv_safe(pc.source) if pc else "",
                "" if pc is None else str(len(pc.issues)),
                _csv_safe(ana.source) if ana else "",
                "" if hb_cnt is None else str(hb_cnt),
                "" if hy_cnt is None else str(hy_cnt),
                "" if pi_cnt is None else str(pi_cnt),
                "" if sb_cnt is None else str(sb_cnt),
                _fmt_num(ai_item["log_ic50"], 3) if ai_item else "",
                _fmt_num(ai_item["binder_probability"], 4) if ai_item else "",
            ]
        )

        if ana:
            for it in ints:
                interaction_rows.append(
                    [
                        _csv_safe(jid_str),
                        _csv_safe(lid_str),
                        str(p.index),
                        _csv_safe(ana.source),
                        _csv_safe(it.type),
                        _csv_safe(it.residue),
                        _fmt_num(it.distance, 3),
                        _fmt_num(getattr(it, "angle", None), 1),
                        _csv_safe(it.detail),
                        json.dumps(it.protein_coords)
                        if getattr(it, "protein_coords", None)
                        else "",
                        json.dumps(it.ligand_coords) if getattr(it, "ligand_coords", None) else "",
                    ]
                )
            if pc is not None:
                if not pc.issues:
                    posecheck_rows.append(
                        [
                            _csv_safe(jid_str),
                            _csv_safe(lid_str),
                            str(p.index),
                            _csv_safe(pc.source),
                            "1" if pc.ok else "0",
                            "all_passed",
                            "info",
                            "OK",
                        ]
                    )
                else:
                    for issue in pc.issues:
                        posecheck_rows.append(
                            [
                                _csv_safe(jid_str),
                                _csv_safe(lid_str),
                                str(p.index),
                                _csv_safe(pc.source),
                                "1" if pc.ok else "0",
                                _csv_safe(issue.rule),
                                _csv_safe(issue.severity),
                                _csv_safe(issue.message),
                            ]
                        )

    snapshot_payload: dict[str, Any] = {
        "job": json.loads(job.model_dump_json()),
        "inputs": input_hashes or {},
        "prepared": {
            "receptor": receptor.model_dump(mode="json") if receptor is not None else None,
            "ligand": ligand.model_dump(mode="json") if ligand is not None else None,
        },
        "ai_rescore_tasks": [t.model_dump(mode="json") for t in ai_tasks],
    }
    if crystal_series:
        best_c = best_pose_rmsd(crystal_series)
        snapshot_payload["cocrystal_rmsd"] = {
            "reference": crystal_ref,
            "criterion_metric": INPLACE_METRIC,
            "auxiliary_metric": SUPERPOSED_METRIC,
            "threshold_a": D9_THRESHOLD_A,
            "metric_labels": METRIC_LABELS_ZH,
            "best_inplace_rmsd": best_c.inplace_rmsd if best_c else None,
            "best_d9_status": best_c.d9_status() if best_c else "SKIP",
            "poses": {str(idx): r.as_dict() for idx, r in sorted(crystal_series.items())},
        }

    event_list = list(events or [])
    has_flex = "flex.pdbqt" in rec_files
    top_ints = analyses_by_idx[1].interactions if 1 in analyses_by_idx else []
    pml_script = _build_job_pml(
        has_protein_pdb=("receptor_protein.pdb" in rec_files),
        has_receptor_pdbqt=("receptor.pdbqt" in rec_files),
        has_crystal=("crystal_ligand.sdf" in rec_files),
        pose_indices=list(range(1, len(pose_paths) + 1)),
        top_interactions=top_ints,
    )
    readme_md = _build_job_readme(
        job=job,
        project_name=project_obj.name,
        receptor_name=receptor_name,
        ligand_name=ligand_name,
        ligand_smiles=ligand_smiles,
        analyses_by_idx=analyses_by_idx,
        crystal_ref=crystal_ref,
        crystal_series=crystal_series,
        ai_by_pose=ai_by_pose,
        inlined_3dmol=inlined_3dmol,
    )

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        writer = _BundleWriter(zf)
        writer.add_text("README.md", readme_md, "human_summary")
        if report_html:
            writer.add_text("report/report.html", report_html, "human_report")
        writer.add_text("report/inspect_poses.pml", pml_script, "pymol_script")
        for idx, svg in sorted(diagrams.items()):
            writer.add_text(f"report/diagrams/pose_{idx}.svg", svg, "diagram_svg")

        writer.add_bytes("tables/scores.csv", _csv_bytes(JOB_SCORES_COLUMNS, score_rows), "table")
        job_funnel_rows: list[list[Any]] = [
            ["raw", "1"],
            ["dock_failed", "0" if pose_paths else "1"],
            ["docked_success", "1" if pose_paths else "0"],
        ]
        writer.add_bytes(
            "tables/funnel.csv", _csv_bytes(("Stage", "Count"), job_funnel_rows), "table"
        )
        writer.add_bytes(
            "tables/interactions.csv",
            _csv_bytes(INTERACTIONS_COLUMNS, interaction_rows),
            "table",
        )
        writer.add_bytes(
            "tables/posecheck.csv",
            _csv_bytes(POSECHECK_COLUMNS, posecheck_rows),
            "table",
        )

        writer.add_text(
            "raw/snapshot.json",
            json.dumps(snapshot_payload, ensure_ascii=False, indent=2) + "\n",
            "raw_metadata",
        )
        writer.add_text(
            "raw/events.jsonl",
            ("\n".join(json.dumps(e, ensure_ascii=False) for e in event_list) + "\n")
            if event_list
            else "",
            "raw_events",
        )
        writer.add_text(
            "raw/conf.txt",
            _build_conf_txt(job.request.box, job.request.params, has_flex=has_flex),
            "raw_config",
        )
        writer.add_text(
            "raw/reproduce.sh",
            _build_reproduce_sh(
                job.request.engine, job.request.box, job.request.params, has_flex=has_flex
            ),
            "raw_config",
        )
        if job.result and job.result.log:
            writer.add_text("raw/logs/engine.log", job.result.log, "raw_log")

        for arc_tail, src_path in sorted(rec_files.items()):
            writer.add_file(f"raw/receptor/{arc_tail}", src_path, "raw_receptor")
        if run_dir is not None and (run_dir / "receptor.pdbqt").is_file():
            writer.add_file(
                "raw/receptor/receptor.pdbqt", run_dir / "receptor.pdbqt", "raw_receptor"
            )

        lig_pdbqt: Path | None = None
        if run_dir is not None and (run_dir / "ligand.pdbqt").is_file():
            lig_pdbqt = run_dir / "ligand.pdbqt"
        elif ligand is not None and Path(ligand.pdbqt_path).is_file():
            lig_pdbqt = Path(ligand.pdbqt_path)
        writer.add_file("raw/poses/ligand.pdbqt", lig_pdbqt, "raw_ligand")
        writer.add_file(f"raw/inputs_pdbqt/ligand_{lid_str}.pdbqt", lig_pdbqt, "raw_ligand")
        if run_dir is not None and (run_dir / "out.pdbqt").is_file():
            writer.add_file("raw/poses/out.pdbqt", run_dir / "out.pdbqt", "raw_pose")
            writer.add_file(f"raw/poses/pose_{lid_str}.pdbqt", run_dir / "out.pdbqt", "raw_pose")
        for idx, p_path in enumerate(pose_paths, start=1):
            writer.add_file(f"raw/poses/pose_{idx}.sdf", p_path, "raw_pose")
            if idx == 1:
                writer.add_file(f"raw/poses/pose_{lid_str}.sdf", p_path, "raw_pose")
        if work_dir is not None and Path(work_dir).is_dir():
            for opt_csv in ("orthogonal_consensus_3d.csv", "pocket_relaxation.csv"):
                if (Path(work_dir) / opt_csv).is_file():
                    writer.add_file(f"tables/{opt_csv}", Path(work_dir) / opt_csv, "table")
            for opt_sub in ("relaxed_poses", "orthogonal_3d"):
                sub_p = Path(work_dir) / opt_sub
                if sub_p.is_dir():
                    for f_item in sorted(sub_p.glob("*.sdf")):
                        writer.add_file(f"raw/{opt_sub}/{f_item.name}", f_item, "raw_pose")

        analysis_sources = {
            "interaction_sources": sorted({a.source for a in analyses}),
            "posecheck_sources": sorted(
                {a.pose_check.source for a in analyses if a.pose_check is not None}
            ),
        }
        manifest = {
            "schema_version": DELIVERY_SCHEMA_VERSION,
            "kind": "single_job",
            "dockstudio_version": __version__,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "job": {
                "id": jid_str,
                "project_id": str(job.project_id),
                "project_name": project_obj.name,
                "batch_id": str(job.batch_id) if job.batch_id else None,
                "status": job.status.value,
                "engine": job.request.engine,
                "engine_version": job.result.engine_version if job.result else None,
                "pose_order": job.result.pose_order if job.result else "affinity",
                "top_affinity_kcal_mol": job.result.top_affinity if job.result else None,
                "n_poses": len(job.result.poses) if job.result else 0,
                "created_at": job.created_at.isoformat(),
                "started_at": job.started_at.isoformat() if job.started_at else None,
                "finished_at": job.finished_at.isoformat() if job.finished_at else None,
                "error": job.error,
            },
            "env": (job.env or env_fingerprint()).model_dump(mode="json"),
            "inputs": {
                "receptor_id": rid_str,
                "receptor_name": receptor_name,
                "ligand_id": lid_str,
                "ligand_name": ligand_name,
                "smiles": ligand_smiles or None,
                "sha256": input_hashes or {},
            },
            "parameters": {
                "box": job.request.box.model_dump(mode="json"),
                "params": job.request.params.model_dump(mode="json"),
            },
            "cocrystal_d9": snapshot_payload.get("cocrystal_rmsd"),
            "ai_rescore": {
                "n_completed_tasks": sum(1 for t in ai_tasks if t.status == JobStatus.completed),
                "msa_server_used": any(t.msa_server_used for t in ai_tasks),
                "by_pose": {str(k): v for k, v in sorted(ai_by_pose.items())},
            },
            "analysis_sources": analysis_sources,
            "degradations": LEDGER.as_rows(),
            "offline_3dmol_inlined": inlined_3dmol,
            "data_dictionary": DATA_DICTIONARY,
            "disclaimer": _DISCLAIMER_ZH,
            "files": writer.files,
        }
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    return out_path


def build_batch_delivery_zip(
    summary: BatchSummary,
    rows: list[BatchRow],
    jobs_by_id: dict[str, Job],
    out_path: Path,
    *,
    project: Project | None = None,
    receptor: PreparedReceptor | None = None,
    ligands_by_id: dict[str, PreparedLigand] | None = None,
    events: list[dict[str, Any]] | None = None,
    store_job_dir_fn: Any | None = None,
    top_n: int = 20,
) -> Path:
    """Assemble a complete human-readable + raw-data delivery ZIP for a batch screening run."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lig_map = ligands_by_id or {}
    rec_files = _resolve_receptor_artifacts(receptor)
    protein_pdb = rec_files.get("receptor_protein.pdb") or rec_files.get("receptor_clean.pdb")
    if protein_pdb is None:
        protein_pdb = rec_files.get("original.pdb")
    crystal_sdf = rec_files.get("crystal_ligand.sdf")
    crystal_ref: str | None = None
    if receptor is not None:
        crystal_ref, _ = cocrystal_reference(Path(receptor.pdbqt_path).parent)

    sample_job = next(iter(jobs_by_id.values()), None)
    box = (
        sample_job.request.box
        if sample_job
        else Box(center=(0.0, 0.0, 0.0), size=(22.5, 22.5, 22.5))
    )
    params = sample_job.request.params if sample_job else DockParams()

    top_cap = max(1, int(top_n))
    completed_rank = 0
    batch_score_rows: list[list[Any]] = []
    interaction_rows: list[list[Any]] = []
    posecheck_rows: list[list[Any]] = []
    top_hit_entries: list[dict[str, Any]] = []

    for rank_idx, row in enumerate(rows, start=1):
        jid = str(row.job_id)
        lid = str(row.ligand_id)
        job = jobs_by_id.get(jid)
        lig = lig_map.get(lid)
        lname = row.ligand_name or (lig.name if lig and lig.name else lid)
        lsmiles = row.smiles or (lig.smiles if lig and lig.smiles else "")
        n_poses = len(job.result.poses) if (job and job.result) else 0

        pose1_path: Path | None = None
        if job and job.result and job.result.poses:
            first_file = job.result.poses[0].file
            if first_file and Path(first_file).is_file():
                pose1_path = Path(first_file)

        c_inplace: float | None = None
        c_status = "SKIP"
        ana1: PoseAnalysis | None = None

        if row.status == JobStatus.completed and pose1_path is not None:
            completed_rank += 1
            if completed_rank <= top_cap:
                if crystal_sdf is not None:
                    try:
                        c_series = pose_rmsd_series(crystal_sdf, [pose1_path], max_poses=1)
                        if 1 in c_series:
                            c_inplace = c_series[1].inplace_rmsd
                            c_status = c_series[1].d9_status()
                    except Exception:
                        pass
                if protein_pdb is not None:
                    j_dir = (
                        store_job_dir_fn(summary.project_id, jid)
                        if callable(store_job_dir_fn)
                        else pose1_path.parent
                    )
                    try:
                        ana_list = analyze_job_poses(
                            protein_pdb,
                            [pose1_path],
                            Path(j_dir),
                            pose_indices=[1],
                            box=job.result.box if (job and job.result) else box,
                        )
                        ana1 = ana_list[0] if ana_list else None
                    except Exception as exc:
                        log.debug("batch top-hit pose analysis skipped for %s: %s", jid, exc)

                top_hit_entries.append(
                    {
                        "rank": completed_rank,
                        "job_id": jid,
                        "ligand_id": lid,
                        "name": lname,
                        "smiles": lsmiles,
                        "affinity": row.top_affinity,
                        "pose_path": pose1_path,
                        "analysis": ana1,
                    }
                )

                if ana1 is not None:
                    for it in ana1.interactions:
                        interaction_rows.append(
                            [
                                _csv_safe(jid),
                                _csv_safe(lid),
                                "1",
                                _csv_safe(ana1.source),
                                _csv_safe(it.type),
                                _csv_safe(it.residue),
                                _fmt_num(it.distance, 3),
                                _fmt_num(getattr(it, "angle", None), 1),
                                _csv_safe(it.detail),
                                json.dumps(it.protein_coords)
                                if getattr(it, "protein_coords", None)
                                else "",
                                json.dumps(it.ligand_coords)
                                if getattr(it, "ligand_coords", None)
                                else "",
                            ]
                        )
                    if ana1.pose_check is not None:
                        pc = ana1.pose_check
                        if not pc.issues:
                            posecheck_rows.append(
                                [
                                    _csv_safe(jid),
                                    _csv_safe(lid),
                                    "1",
                                    _csv_safe(pc.source),
                                    "1" if pc.ok else "0",
                                    "all_passed",
                                    "info",
                                    "OK",
                                ]
                            )
                        else:
                            for issue in pc.issues:
                                posecheck_rows.append(
                                    [
                                        _csv_safe(jid),
                                        _csv_safe(lid),
                                        "1",
                                        _csv_safe(pc.source),
                                        "1" if pc.ok else "0",
                                        _csv_safe(issue.rule),
                                        _csv_safe(issue.severity),
                                        _csv_safe(issue.message),
                                    ]
                                )

        hb1 = sum(1 for i in ana1.interactions if i.type == "hbond") if ana1 is not None else None
        hy1 = (
            sum(1 for i in ana1.interactions if i.type == "hydrophobic")
            if ana1 is not None
            else None
        )
        pc1 = ana1.pose_check if ana1 is not None else None

        batch_score_rows.append(
            [
                str(rank_idx),
                _csv_safe(str(summary.id)),
                _csv_safe(jid),
                _csv_safe(lid),
                _csv_safe(lname),
                _csv_safe(lsmiles),
                _csv_safe(row.status.value),
                _fmt_num(row.top_affinity, 3),
                str(n_poses),
                _fmt_num(c_inplace, 3),
                c_status if c_inplace is not None else "",
                "" if pc1 is None else ("1" if pc1.ok else "0"),
                _csv_safe(ana1.source) if ana1 else "",
                "" if hb1 is None else str(hb1),
                "" if hy1 is None else str(hy1),
                _csv_safe(row.error or ""),
            ]
        )

    viewer_html_text = ""
    inlined_3dmol = find_3dmol_bundle() is not None
    portable_pml_lines = [
        "# DockStudio Portable Batch Top-Hits PyMOL Script",
        "# Usage: pymol report/inspect_top_hits.pml",
        "bg_color white",
    ]
    if "receptor_protein.pdb" in rec_files:
        portable_pml_lines += [
            "load ../raw/receptor/receptor_protein.pdb, receptor",
            "hide everything, receptor",
            "show cartoon, receptor",
            "color gray80, receptor",
        ]
    elif "receptor.pdbqt" in rec_files:
        portable_pml_lines += [
            "load ../raw/receptor/receptor.pdbqt, receptor",
            "hide everything, receptor",
            "show cartoon, receptor",
            "color gray80, receptor",
        ]
    if crystal_sdf is not None:
        portable_pml_lines += [
            "load ../raw/receptor/crystal_ligand.sdf, cocrystal_ref",
            "show sticks, cocrystal_ref",
            "color orange, cocrystal_ref",
        ]

    if top_hit_entries:
        with tempfile.TemporaryDirectory(prefix="dockstudio_batch_bundle_") as tmp:
            stage = Path(tmp)
            (stage / "poses").mkdir(parents=True, exist_ok=True)
            (stage / "conf.txt").write_text(_build_conf_txt(box, params), encoding="utf-8")
            if protein_pdb is not None and protein_pdb.is_file():
                shutil.copyfile(protein_pdb, stage / "receptor_protein.pdb")
            elif "receptor.pdbqt" in rec_files:
                shutil.copyfile(rec_files["receptor.pdbqt"], stage / "receptor.pdbqt")
            if crystal_sdf is not None and crystal_sdf.is_file():
                shutil.copyfile(crystal_sdf, stage / "crystal_ligand.sdf")

            stage_csv = stage / "screening_results.csv"
            stage_cols = [
                "Rank",
                "Ligand_ID",
                "Ligand_Name",
                "SMILES",
                "Affinity_Mean_kcal_mol",
                "ECR_Score",
                "Best_Pose_Path",
                "PoseBusters_OK",
                "PLIP_HBonds",
                "PLIP_Hydrophobic",
            ]
            with stage_csv.open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=stage_cols, quoting=csv.QUOTE_ALL)
                w.writeheader()
                for entry in top_hit_entries:
                    lid = entry["ligand_id"]
                    jid = entry["job_id"]
                    dest_pose = stage / "poses" / f"pose_{lid}.sdf"
                    shutil.copyfile(entry["pose_path"], dest_pose)
                    ana: PoseAnalysis | None = entry["analysis"]
                    hb_n = (
                        str(sum(1 for i in ana.interactions if i.type == "hbond"))
                        if ana is not None
                        else ""
                    )
                    hy_n = (
                        str(sum(1 for i in ana.interactions if i.type == "hydrophobic"))
                        if ana is not None
                        else ""
                    )
                    pb_ok = (
                        ("1" if ana.pose_check.ok else "0")
                        if (ana is not None and ana.pose_check is not None)
                        else ""
                    )
                    w.writerow(
                        {
                            "Rank": str(entry["rank"]),
                            "Ligand_ID": lid,
                            "Ligand_Name": entry["name"],
                            "SMILES": entry["smiles"],
                            "Affinity_Mean_kcal_mol": _fmt_num(entry["affinity"], 3),
                            "ECR_Score": "",
                            "Best_Pose_Path": f"poses/pose_{lid}.sdf",
                            "PoseBusters_OK": pb_ok,
                            "PLIP_HBonds": hb_n,
                            "PLIP_Hydrophobic": hy_n,
                        }
                    )
                    safe_obj = f"hit_{entry['rank']}_{lid[:12]}"
                    safe_obj = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in safe_obj)
                    portable_pml_lines += [
                        f"load ../raw/jobs/{jid}/pose_1.sdf, {safe_obj}",
                        f"show sticks, {safe_obj}",
                    ]
                    if entry["rank"] > 1:
                        portable_pml_lines.append(f"disable {safe_obj}")
            portable_pml_lines.append("zoom")
            try:
                bundle_info = build_offline_review_bundle(
                    stage,
                    stage / "review_bundle",
                    top_n=top_cap,
                    compute_plip=(protein_pdb is not None),
                    with_2d=True,
                )
                inlined_3dmol = bool(bundle_info.get("inlined_3dmol", inlined_3dmol))
                viewer_path = Path(bundle_info["hit_viewer_html"])
                if viewer_path.is_file():
                    viewer_html_text = viewer_path.read_text(encoding="utf-8")
            except Exception as exc:
                log.warning("batch offline viewer generation failed (non-fatal): %s", exc)

    readme_parts = [
        f"# DockStudio 批量虚拟筛选结果交付包 — `{summary.name}` (`{summary.id}`)\n\n",
        "## 1. 批次运行概览\n\n",
        f"- **项目**: {(project.name if project else summary.project_id)} (`{summary.project_id}`)\n",
        f"- **批次 ID**: `{summary.id}` · **引擎**: `{summary.engine}` · **受体**: `{summary.receptor_id}`\n",
        (
            f"- **任务统计**: 总计 `{summary.total}` · 完成 `{summary.done}` · 失败 `{summary.failed}` · "
            f"取消 `{summary.canceled}` · 终态 `{summary.is_terminal}`\n"
        ),
        (
            f"- **搜索盒**: 中心 `({box.center[0]:.3f}, {box.center[1]:.3f}, {box.center[2]:.3f})` Å · "
            f"尺寸 `{box.size[0]:.1f} × {box.size[1]:.1f} × {box.size[2]:.1f}` Å\n"
        ),
        f"- **离线 3D 审阅工作台**: `report/hit_viewer.html`（Top-{len(top_hit_entries)} 命中，内联 3Dmol + 2D 结构图）\n",
        "- **PyMOL 脚本**: `report/inspect_top_hits.pml`\n\n",
        f"## 2. Top-{min(10, len(top_hit_entries))} 命中分子速览\n\n",
    ]
    if not top_hit_entries:
        readme_parts.append("- 当前批次暂无已完成的有效对接结果。\n\n")
    else:
        readme_parts.append(
            "| Rank | 配体名称 | Ligand_ID | Job_ID | Top 打分 (kcal/mol) | SMILES |\n"
            "|---|---|---|---|---|---|\n"
        )
        for item in top_hit_entries[:10]:
            aff_str = f"**{item['affinity']:.3f}**" if item["affinity"] is not None else "—"
            smi_short = item["smiles"][:48] + "..." if len(item["smiles"]) > 51 else item["smiles"]
            readme_parts.append(
                f"| #{item['rank']} | {item['name']} | `{item['ligand_id']}` | `{item['job_id']}` | "
                f"{aff_str} | `{smi_short}` |\n"
            )
        readme_parts.append("\n")

    readme_parts.extend(
        [
            "## 3. 数据包目录结构\n\n",
            "- `manifest.json`：全包机器可读索引（统计汇总、参数快照、字段数据字典、降级记录与每文件 SHA256）。\n",
            "- `report/hit_viewer.html` & `report/inspect_top_hits.pml`：离线 3D 交互工作台与 PyMOL 脚本。\n",
            "- `tables/batch_scores.csv`：全批次配体排行表（UTF-8 BOM + 全引号，字符串 ID）；`top_interactions.csv` 与 `top_posecheck.csv` 为 Top-N 命中微观互作与质检明细。\n",
            "- `raw/`：`snapshot.json`、`events.jsonl`、`conf.txt`、`receptor/*` 以及每个已完成任务的原始 `jobs/<job_id>/`（`ligand.pdbqt`、`out.pdbqt`、`pose_1.sdf`、`engine.log`）。\n\n",
            "## 4. 科学边界声明\n\n",
            f"{_DISCLAIMER_ZH}\n",
        ]
    )

    snapshot_payload = {
        "batch": summary.model_dump(mode="json"),
        "receptor": receptor.model_dump(mode="json") if receptor is not None else None,
        "box": box.model_dump(mode="json"),
        "params": params.model_dump(mode="json"),
        "jobs": [j.model_dump(mode="json") for j in jobs_by_id.values()],
    }
    event_list = list(events or [])

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        writer = _BundleWriter(zf)
        writer.add_text("README.md", "".join(readme_parts), "human_summary")
        if viewer_html_text:
            writer.add_text("report/hit_viewer.html", viewer_html_text, "human_report")
        writer.add_text(
            "report/inspect_top_hits.pml", "\n".join(portable_pml_lines) + "\n", "pymol_script"
        )

        writer.add_bytes(
            "tables/batch_scores.csv",
            _csv_bytes(BATCH_SCORES_COLUMNS, batch_score_rows),
            "table",
        )
        batch_funnel_rows: list[list[Any]] = [
            ["raw", str(summary.total)],
            ["dock_failed", str(max(0, summary.total - summary.done))],
            ["docked_success", str(summary.done)],
        ]
        writer.add_bytes(
            "tables/funnel.csv",
            _csv_bytes(("Stage", "Count"), batch_funnel_rows),
            "table",
        )
        writer.add_bytes(
            "tables/top_interactions.csv",
            _csv_bytes(INTERACTIONS_COLUMNS, interaction_rows),
            "table",
        )
        writer.add_bytes(
            "tables/top_posecheck.csv",
            _csv_bytes(POSECHECK_COLUMNS, posecheck_rows),
            "table",
        )

        writer.add_text(
            "raw/snapshot.json",
            json.dumps(snapshot_payload, ensure_ascii=False, indent=2) + "\n",
            "raw_metadata",
        )
        writer.add_text(
            "raw/events.jsonl",
            ("\n".join(json.dumps(e, ensure_ascii=False) for e in event_list) + "\n")
            if event_list
            else "",
            "raw_events",
        )
        writer.add_text(
            "raw/conf.txt",
            _build_conf_txt(box, params, has_flex=("flex.pdbqt" in rec_files)),
            "raw_config",
        )

        for arc_tail, src_path in sorted(rec_files.items()):
            writer.add_file(f"raw/receptor/{arc_tail}", src_path, "raw_receptor")

        for jid, job in sorted(jobs_by_id.items()):
            run_dir = Path(job.result.run_dir) if (job.result and job.result.run_dir) else None
            lid = str(job.request.ligand_id)
            lig = lig_map.get(lid)
            src_lig_pdbqt: Path | None = None
            if run_dir is not None and (run_dir / "ligand.pdbqt").is_file():
                src_lig_pdbqt = run_dir / "ligand.pdbqt"
            elif lig is not None and Path(lig.pdbqt_path).is_file():
                src_lig_pdbqt = Path(lig.pdbqt_path)
            if job.result and job.result.log:
                writer.add_text(f"raw/jobs/{jid}/engine.log", job.result.log, "raw_log")
            if src_lig_pdbqt is not None:
                writer.add_file(f"raw/jobs/{jid}/ligand.pdbqt", src_lig_pdbqt, "raw_ligand")
                writer.add_file(f"raw/inputs_pdbqt/ligand_{lid}.pdbqt", src_lig_pdbqt, "raw_ligand")
            if run_dir is not None and (run_dir / "out.pdbqt").is_file():
                writer.add_file(f"raw/jobs/{jid}/out.pdbqt", run_dir / "out.pdbqt", "raw_pose")
                if job.status == JobStatus.completed:
                    writer.add_file(
                        f"raw/poses/pose_{lid}.pdbqt", run_dir / "out.pdbqt", "raw_pose"
                    )
            if job.result and job.result.poses:
                for p in job.result.poses:
                    if p.file and Path(p.file).is_file():
                        writer.add_file(
                            f"raw/jobs/{jid}/pose_{p.index}.sdf", Path(p.file), "raw_pose"
                        )
                        if p.index == 1 and job.status == JobStatus.completed:
                            writer.add_file(f"raw/poses/pose_{lid}.sdf", Path(p.file), "raw_pose")

        manifest = {
            "schema_version": DELIVERY_SCHEMA_VERSION,
            "kind": "batch_screening",
            "dockstudio_version": __version__,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "batch": {
                "id": str(summary.id),
                "name": summary.name,
                "project_id": str(summary.project_id),
                "project_name": project.name if project else str(summary.project_id),
                "receptor_id": str(summary.receptor_id),
                "engine": summary.engine,
                "total": summary.total,
                "done": summary.done,
                "failed": summary.failed,
                "running": summary.running,
                "queued": summary.queued,
                "canceled": summary.canceled,
                "is_terminal": summary.is_terminal,
                "top_n_reviewed": len(top_hit_entries),
            },
            "env": (
                sample_job.env if (sample_job and sample_job.env) else env_fingerprint()
            ).model_dump(mode="json"),
            "parameters": {
                "box": box.model_dump(mode="json"),
                "params": params.model_dump(mode="json"),
            },
            "cocrystal_reference": crystal_ref,
            "degradations": LEDGER.as_rows(),
            "offline_3dmol_inlined": inlined_3dmol,
            "data_dictionary": DATA_DICTIONARY,
            "disclaimer": _DISCLAIMER_ZH,
            "files": writer.files,
        }
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    return out_path
