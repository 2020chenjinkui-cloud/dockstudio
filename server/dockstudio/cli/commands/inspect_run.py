"""High-throughput screening slice query, single-ligand lifecycle trace & diagnostics CLI (`dockstudio inspect`).

Designed so autonomous AI Agents and researchers can query 10k–100k+ molecule runs in milliseconds
without flooding context windows with raw CSV/JSONL dumps, while receiving deterministic root-cause
diagnostics and machine-executable CLI remediation overrides.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from rich.table import Table
from rich.text import Text

from ...analysis.diagnostics import (
    _find_library_manifest,
    _infer_chemotype_from_id,
    _safe_float,
    _safe_int,
    diagnose_screening_run,
    load_run_snapshot,
)
from ...core.pose_archive import ARCHIVE_FILENAME, read_archived_poses
from ..ui import COLOR_ERROR, COLOR_SUCCESS, COLOR_WARNING, console, make_header, make_pane

INSPECT_VIEWS: tuple[str, ...] = (
    "overview",
    "diagnostics",
    "top",
    "eliminated",
    "chemotypes",
    "clusters",
    "ligand",
)


def _load_chemotype_map(run_dir: Path) -> dict[str, str]:
    """Build ligand_id -> chemotype map from library_manifest.json + checkpoint macrocycle flags."""
    mapping: dict[str, str] = {}
    lib_path = _find_library_manifest(run_dir)
    if lib_path is not None:
        try:
            raw = json.loads(lib_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for item in raw.get("ligands") or []:
                    if not isinstance(item, dict):
                        continue
                    lid = str(item.get("id") or "")
                    if not lid:
                        continue
                    dtype = str(item.get("derivative_type") or "original")
                    qcp = item.get("qc_profile") or {}
                    if dtype == "aglycone" or lid.endswith("_aglycone"):
                        mapping[lid] = "aglycone"
                    elif bool(qcp.get("is_glycoside")) or lid.endswith("_glycoside"):
                        mapping[lid] = "glycoside"
                    else:
                        mapping[lid] = "plain"
        except (OSError, json.JSONDecodeError):
            pass

    ckpt = run_dir / "checkpoint.jsonl"
    if ckpt.is_file():
        with ckpt.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and bool(rec.get("is_macrocycle")):
                    lid = str(rec.get("ligand_id") or "")
                    if lid and mapping.get(lid) in (None, "plain"):
                        mapping[lid] = "macrocycle"
    return mapping


def _slice_top_candidates(
    run_dir: Path,
    snap: dict[str, Any],
    *,
    from_full_library: bool = False,
    track: str | None = None,
    chemotype: str | None = None,
    only_clean: bool = False,
    cluster_reps_only: bool = False,
    sort_by: str = "ecr",
    limit: int = 20,
) -> dict[str, Any]:
    ctype_map = _load_chemotype_map(run_dir) if chemotype else {}

    if from_full_library:
        full_path = run_dir / "full_library_scores.csv"
        if not full_path.is_file():
            return {
                "source": "full_library_scores.csv",
                "available": False,
                "total_matched": 0,
                "rows": [],
            }
        matched: list[dict[str, Any]] = []
        with full_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            for raw in csv.DictReader(fh):
                r = {str(k): (v or "").strip() for k, v in raw.items() if k}
                lid = str(r.get("Ligand_ID") or "")
                dtype = r.get("Derivative_Type") or "original"
                r_track = "aglycone" if dtype == "aglycone" else "parent"
                if track and r_track != track.lower():
                    continue
                if chemotype:
                    ct = ctype_map.get(lid) or _infer_chemotype_from_id(lid)
                    if ct != chemotype.lower():
                        continue
                parent_ids_raw = r.get("Parent_IDs") or "[]"
                try:
                    parent_ids = json.loads(parent_ids_raw)
                    if not isinstance(parent_ids, list):
                        parent_ids = []
                except json.JSONDecodeError:
                    parent_ids = []
                matched.append(
                    {
                        "ligand_id": lid,
                        "name": r.get("Name") or lid,
                        "derivative_type": dtype,
                        "track": r_track,
                        "parent_id": r.get("Parent_ID") or None,
                        "parent_ids": [str(x) for x in parent_ids],
                        "tier1_affinity": _safe_float(r.get("Tier1_Affinity")),
                        "tier2_affinity_mean": _safe_float(r.get("Tier2_Affinity_Mean")),
                        "tier2_affinity_std": _safe_float(r.get("Tier2_Affinity_Std")),
                        "tier2_rmsd_seed": _safe_float(r.get("Tier2_RMSD_Seed")),
                        "tier2_converged": (
                            None
                            if r.get("Tier2_Converged", "") == ""
                            else (r.get("Tier2_Converged") == "1")
                        ),
                        "reached_tier3": r.get("Reached_Tier3") == "1",
                        "status": r.get("Status") or "",
                    }
                )
        matched.sort(
            key=lambda x: (
                x["tier2_affinity_mean"] is None and x["tier1_affinity"] is None,
                x["tier2_affinity_mean"]
                if x["tier2_affinity_mean"] is not None
                else (x["tier1_affinity"] if x["tier1_affinity"] is not None else 999.0),
            )
        )
        return {
            "source": "full_library_scores.csv",
            "available": True,
            "total_matched": len(matched),
            "returned": min(limit, len(matched)),
            "rows": matched[: max(1, limit)],
        }

    rows = list(snap["delivered_rows"])
    filtered: list[dict[str, Any]] = []
    for r in rows:
        lid = str(r.get("Ligand_ID") or "")
        r_track = (r.get("Track") or "parent").lower()
        if track and r_track != track.lower():
            continue
        if chemotype:
            ct = ctype_map.get(lid) or _infer_chemotype_from_id(lid)
            if ct != chemotype.lower():
                continue
        pains_val = r.get("PAINS_Clean", "")
        is_clean = pains_val == "1"
        if only_clean and not is_clean:
            continue
        if cluster_reps_only:
            rep_col = "Is_Clean_Cluster_Rep" if only_clean else "Is_Cluster_Rep"
            if r.get(rep_col) != "1":
                continue
        filtered.append(
            {
                "rank": _safe_int(r.get("Rank")),
                "ligand_id": lid,
                "ligand_name": r.get("Ligand_Name") or lid,
                "derivative_type": r.get("Derivative_Type") or "original",
                "track": r_track,
                "rank_by_affinity": _safe_int(r.get("Rank_By_Affinity")),
                "rank_by_ecr": _safe_int(r.get("Rank_By_ECR")),
                "affinity_mean": _safe_float(r.get("Affinity_Mean_kcal_mol")),
                "affinity_std": _safe_float(r.get("Affinity_Std")),
                "pose_rmsd_seed": _safe_float(r.get("Pose_RMSD_Seed_A")),
                "sile": _safe_float(r.get("SILE")),
                "strain_energy": _safe_float(r.get("Strain_Energy_kcal_mol")),
                "ecr_score": _safe_float(r.get("ECR_Score")),
                "cnn_score": _safe_float(r.get("CNN_Score")),
                "anchor_match_ratio": _safe_float(r.get("Anchor_Match_Ratio")),
                "cluster_id": _safe_int(r.get("Cluster_ID")),
                "is_cluster_rep": r.get("Is_Cluster_Rep") == "1",
                "is_clean_cluster_rep": r.get("Is_Clean_Cluster_Rep") == "1",
                "pains_clean": None if pains_val == "" else is_clean,
                "plip_hbonds": (
                    None if r.get("PLIP_HBonds", "") == "" else _safe_int(r.get("PLIP_HBonds"))
                ),
                "plip_anchor_hbonds": (
                    None
                    if r.get("PLIP_Anchor_HBonds", "") == ""
                    else _safe_int(r.get("PLIP_Anchor_HBonds"))
                ),
                "plip_matched_motifs": r.get("PLIP_Matched_Motifs") or "",
                "alerts": [a.strip() for a in (r.get("Alerts") or "").split(";") if a.strip()],
                "smiles": r.get("SMILES") or "",
                "pose_sdf": f"poses/pose_{lid}.sdf",
            }
        )

    sort_key = (sort_by or "ecr").lower()
    if sort_key == "affinity":
        filtered.sort(
            key=lambda x: (
                x["affinity_mean"] is None,
                x["affinity_mean"] if x["affinity_mean"] is not None else 999.0,
            )
        )
    elif sort_key == "sile":
        filtered.sort(
            key=lambda x: -(x["sile"] if x["sile"] is not None else -999.0),
        )
    elif sort_key == "strain":
        filtered.sort(
            key=lambda x: (
                x["strain_energy"] is None,
                x["strain_energy"] if x["strain_energy"] is not None else 999.0,
            )
        )
    else:
        filtered.sort(key=lambda x: (x["rank"] <= 0, x["rank"]))

    return {
        "source": "screening_results.csv",
        "available": (run_dir / "screening_results.csv").is_file(),
        "total_matched": len(filtered),
        "returned": min(limit, len(filtered)),
        "rows": filtered[: max(1, limit)],
    }


def _slice_eliminated(
    run_dir: Path,
    snap: dict[str, Any],
    *,
    eliminated_by: str | None = None,
    chemotype: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    elim_path = run_dir / "eliminated.jsonl"
    ctype_map = _load_chemotype_map(run_dir)
    seen: set[str] = set()
    matched: list[dict[str, Any]] = []
    reason_hist: Counter[str] = Counter()

    if elim_path.is_file():
        with elim_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                lid = str(rec.get("ligand_id") or "")
                reason = str(rec.get("eliminated_by") or "")
                if not lid or not reason or lid in seen:
                    continue
                seen.add(lid)
                detail = rec.get("detail") if isinstance(rec.get("detail"), dict) else {}
                ct = (
                    str(detail.get("chemotype") or "")
                    or ctype_map.get(lid)
                    or _infer_chemotype_from_id(lid)
                )
                if eliminated_by and reason != eliminated_by:
                    continue
                if chemotype and ct != chemotype.lower():
                    continue
                reason_hist[reason] += 1
                if len(matched) < max(1, limit):
                    matched.append(
                        {
                            "ligand_id": lid,
                            "chemotype": ct,
                            "eliminated_by": reason,
                            "detail": detail,
                            "timestamp": rec.get("timestamp"),
                        }
                    )

    return {
        "eliminated_jsonl_present": elim_path.is_file(),
        "global_summary": snap["eliminations"],
        "filtered_total": sum(reason_hist.values()),
        "filtered_by_reason": dict(reason_hist),
        "samples": matched,
    }


def _slice_clusters(snap: dict[str, Any], limit: int = 20) -> dict[str, Any]:
    clusters: dict[int, dict[str, Any]] = {}
    for r in snap["delivered_rows"]:
        cid = _safe_int(r.get("Cluster_ID"), 0)
        lid = str(r.get("Ligand_ID") or "")
        entry = clusters.setdefault(
            cid,
            {
                "cluster_id": cid,
                "size": 0,
                "clean_count": 0,
                "cluster_rep": None,
                "clean_cluster_rep": None,
                "best_affinity": None,
            },
        )
        entry["size"] += 1
        if r.get("PAINS_Clean") == "1":
            entry["clean_count"] += 1
        aff = _safe_float(r.get("Affinity_Mean_kcal_mol"))
        if aff is not None and (entry["best_affinity"] is None or aff < entry["best_affinity"]):
            entry["best_affinity"] = aff
        summary_item = {
            "ligand_id": lid,
            "name": r.get("Ligand_Name") or lid,
            "rank": _safe_int(r.get("Rank")),
            "affinity_mean": aff,
            "ecr_score": _safe_float(r.get("ECR_Score")),
            "pains_clean": (
                None if r.get("PAINS_Clean", "") == "" else (r.get("PAINS_Clean") == "1")
            ),
        }
        if r.get("Is_Cluster_Rep") == "1":
            entry["cluster_rep"] = summary_item
        if r.get("Is_Clean_Cluster_Rep") == "1":
            entry["clean_cluster_rep"] = summary_item

    ordered = sorted(
        clusters.values(),
        key=lambda c: (
            c["cluster_rep"]["rank"] if isinstance(c.get("cluster_rep"), dict) else 999999
        ),
    )
    return {
        "n_clusters": len(ordered),
        "returned": min(limit, len(ordered)),
        "clusters": ordered[: max(1, limit)],
    }


def _trace_single_ligand(run_dir: Path, ligand_id: str) -> dict[str, Any]:
    target_id = str(ligand_id).strip()
    lib_entry: dict[str, Any] | None = None
    lib_path = _find_library_manifest(run_dir)
    if lib_path is not None:
        try:
            raw = json.loads(lib_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for item in raw.get("ligands") or []:
                    if isinstance(item, dict) and str(item.get("id") or "") == target_id:
                        lib_entry = item
                        break
        except (OSError, json.JSONDecodeError):
            pass

    checkpoints: dict[str, Any] = {}
    ckpt_path = run_dir / "checkpoint.jsonl"
    if ckpt_path.is_file():
        with ckpt_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s or target_id not in s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and str(rec.get("ligand_id") or "") == target_id:
                    tier = _safe_int(rec.get("tier"), 1)
                    checkpoints[f"tier{tier}"] = rec

    elimination_records: list[dict[str, Any]] = []
    elim_path = run_dir / "eliminated.jsonl"
    if elim_path.is_file():
        with elim_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s or target_id not in s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(rec, dict) and str(rec.get("ligand_id") or "") == target_id:
                    elimination_records.append(rec)

    full_score_row: dict[str, str] | None = None
    full_path = run_dir / "full_library_scores.csv"
    if full_path.is_file():
        with full_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            for r in csv.DictReader(fh):
                if str((r.get("Ligand_ID") or "").strip()) == target_id:
                    full_score_row = {str(k): (v or "").strip() for k, v in r.items() if k}
                    break

    delivered_row: dict[str, str] | None = None
    res_path = run_dir / "screening_results.csv"
    if res_path.is_file():
        with res_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            for r in csv.DictReader(fh):
                if str((r.get("Ligand_ID") or "").strip()) == target_id:
                    delivered_row = {str(k): (v or "").strip() for k, v in r.items() if k}
                    break

    poses_dir = run_dir / "poses"
    pose_sdf = poses_dir / f"pose_{target_id}.sdf"
    pose_pdbqt = poses_dir / f"pose_{target_id}.pdbqt"
    input_pdbqt = run_dir / "inputs_pdbqt" / f"ligand_{target_id}.pdbqt"
    archived_poses = read_archived_poses(run_dir / ARCHIVE_FILENAME, ligand_id=target_id)

    found = any(
        x is not None and x != {} and x != []
        for x in (
            lib_entry,
            checkpoints,
            elimination_records,
            full_score_row,
            delivered_row,
            archived_poses,
        )
    )
    return {
        "ligand_id": target_id,
        "found": found,
        "prepared_metadata": lib_entry,
        "checkpoints": checkpoints,
        "eliminations": elimination_records,
        "primary_elimination": elimination_records[0] if elimination_records else None,
        "full_library_row": full_score_row,
        "delivered_row": delivered_row,
        "archived_intermediate_poses": archived_poses,
        "pose_files": {
            "pose_sdf": str(pose_sdf) if pose_sdf.is_file() else None,
            "pose_pdbqt": str(pose_pdbqt) if pose_pdbqt.is_file() else None,
            "input_pdbqt": str(input_pdbqt) if input_pdbqt.is_file() else None,
        },
    }


def inspect_screening_run(
    run_dir: Path,
    *,
    view: str = "overview",
    ligand_id: str | None = None,
    chemotype: str | None = None,
    track: str | None = None,
    eliminated_by: str | None = None,
    only_clean: bool = False,
    cluster_reps_only: bool = False,
    from_full_library: bool = False,
    sort_by: str = "ecr",
    limit: int = 20,
    pocket_probe: bool = True,
) -> dict[str, Any]:
    """Programmatic entry point backing ``dockstudio inspect``."""
    root = Path(run_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"筛选目录不存在: {root}")

    effective_view = "ligand" if ligand_id else (view or "overview").lower()
    if effective_view not in INSPECT_VIEWS:
        raise ValueError(f"未知视图 {effective_view!r}，可选: {', '.join(INSPECT_VIEWS)}")

    if effective_view == "ligand":
        if not ligand_id:
            raise ValueError("--view ligand 需要同时提供 --ligand-id")
        return {
            "run_dir": str(root),
            "view": "ligand",
            "trace": _trace_single_ligand(root, ligand_id),
        }

    snap = load_run_snapshot(root)
    if effective_view == "diagnostics":
        return {
            "run_dir": str(root),
            "view": "diagnostics",
            "diagnostics": diagnose_screening_run(root, snapshot=snap, pocket_probe=pocket_probe),
        }
    if effective_view == "top":
        return {
            "run_dir": str(root),
            "view": "top",
            "slice": _slice_top_candidates(
                root,
                snap,
                from_full_library=from_full_library,
                track=track,
                chemotype=chemotype,
                only_clean=only_clean,
                cluster_reps_only=cluster_reps_only,
                sort_by=sort_by,
                limit=limit,
            ),
        }
    if effective_view == "eliminated":
        return {
            "run_dir": str(root),
            "view": "eliminated",
            "slice": _slice_eliminated(
                root,
                snap,
                eliminated_by=eliminated_by,
                chemotype=chemotype,
                limit=limit,
            ),
        }
    if effective_view == "chemotypes":
        return {
            "run_dir": str(root),
            "view": "chemotypes",
            "chemotypes": snap["chemotypes"],
            "eliminations_by_chemotype": snap["eliminations"]["by_chemotype"],
            "rejected_strain_quantiles_by_chemotype": snap["eliminations"][
                "rejected_strain_quantiles_by_chemotype"
            ],
        }
    if effective_view == "clusters":
        return {
            "run_dir": str(root),
            "view": "clusters",
            "slice": _slice_clusters(snap, limit=limit),
        }

    # Default: overview (combines compact summary + top preview + diagnostics)
    diag = diagnose_screening_run(root, snapshot=snap, pocket_probe=pocket_probe)
    top_slice = _slice_top_candidates(
        root,
        snap,
        track=track,
        chemotype=chemotype,
        only_clean=only_clean,
        cluster_reps_only=cluster_reps_only,
        sort_by=sort_by,
        limit=min(limit, 10),
    )
    return {
        "run_dir": str(root),
        "view": "overview",
        "run_state": snap["run_state"],
        "health_status": diag["health_status"],
        "live_telemetry": snap["live_telemetry"],
        "configuration": snap["conf"],
        "funnel": snap["funnel"],
        "checkpoint_tier_counts": snap["checkpoint_tier_counts"],
        "chemotypes": snap["chemotypes"],
        "score_quantiles": snap["score_quantiles"],
        "eliminations_summary": {
            "total_records": snap["eliminations"]["total_records"],
            "by_reason": snap["eliminations"]["by_reason"],
            "unphysical_positive_count": snap["eliminations"]["unphysical_positive_count"],
        },
        "delivered_summary": snap["delivered_summary"],
        "top_preview": top_slice["rows"],
        "diagnostics": diag,
    }


def _render_inspect_rich(payload: dict[str, Any]) -> None:
    view = payload.get("view", "overview")
    console.print(make_header())

    if view == "ligand":
        tr = payload["trace"]
        lid = tr["ligand_id"]
        if not tr["found"]:
            console.print(
                make_pane(
                    f"单分子追踪: {lid}",
                    Text(
                        f"未在 {payload['run_dir']} 中找到配体 {lid} 的任何记录。",
                        style=COLOR_WARNING,
                    ),
                    border_style=COLOR_WARNING,
                )
            )
            return
        body = Text()
        body.append(f"配体 ID: {lid}\n", style="bold #D77757")
        deliv = tr.get("delivered_row")
        elim = tr.get("primary_elimination")
        if deliv:
            body.append(
                f"最终状态: 已交付 (Rank #{deliv.get('Rank')}, Track={deliv.get('Track')}, "
                f"ΔG={deliv.get('Affinity_Mean_kcal_mol')} kcal/mol, ECR={deliv.get('ECR_Score')})\n",
                style=COLOR_SUCCESS,
            )
        elif elim:
            body.append(
                f"最终状态: 已淘汰 (原因={elim.get('eliminated_by')}, 明细={json.dumps(elim.get('detail', {}), ensure_ascii=False)})\n",
                style=COLOR_WARNING,
            )
        else:
            body.append("最终状态: 仅中间层记录或未完成\n", style="#CCCCCC")
        body.append(
            f"Checkpoints: {', '.join(sorted(tr['checkpoints'].keys())) or '无'}\n",
            style="#93A5FF",
        )
        body.append(
            f"姿态文件: SDF={tr['pose_files']['pose_sdf'] or '无'} · "
            f"归档中间构象={len(tr.get('archived_intermediate_poses') or [])} 条\n",
            style="#999999",
        )
        console.print(make_pane(f"配体全生命周期穿透 — {lid}", body))
        return

    diag = payload.get("diagnostics")
    if view == "overview":
        health = payload.get("health_status", "healthy")
        h_color = (
            COLOR_ERROR
            if health == "critical"
            else (COLOR_WARNING if health == "degraded" else COLOR_SUCCESS)
        )
        funnel = payload.get("funnel") or {}
        meta = Text()
        meta.append(f"目录: {payload['run_dir']}\n", style="#CCCCCC")
        meta.append(f"运行态: {payload.get('run_state')} · 健康度: ", style="#CCCCCC")
        meta.append(f"{health.upper()}\n", style=f"bold {h_color}")
        if funnel:
            meta.append(
                f"漏斗: raw={funnel.get('raw', 0)} -> ready={funnel.get('docked_success', 0) + funnel.get('funnel_filtered', 0) + funnel.get('dock_failed', 0) - funnel.get('aglycone_generated', 0)} "
                f"(+aglycone={funnel.get('aglycone_generated', 0)}) -> delivered={funnel.get('docked_success', 0)} "
                f"(filtered={funnel.get('funnel_filtered', 0)}, failed={funnel.get('dock_failed', 0)})\n",
                style="#93A5FF",
            )
        console.print(make_pane("筛选目录概览 (Run Overview)", meta))

    if isinstance(diag, dict):
        findings = diag.get("findings") or []
        if not findings:
            console.print(
                make_pane(
                    "确定性诊断与纠错处方",
                    Text(
                        "✓ 未检测到漏斗失衡、化学型团灭、盒子偏移或静默降级异常。",
                        style=COLOR_SUCCESS,
                    ),
                    border_style=COLOR_SUCCESS,
                )
            )
        else:
            ftable = Table(box=None, show_header=True, header_style="bold #FFFFFF", expand=True)
            ftable.add_column("级别", width=10)
            ftable.add_column("诊断码", width=32, style="bold #D77757")
            ftable.add_column("根因与可执行参数处方 (cli_overrides)", style="#CCCCCC")
            for f in findings:
                sev = f["severity"]
                s_col = (
                    COLOR_ERROR
                    if sev == "critical"
                    else (COLOR_WARNING if sev == "warning" else "#93A5FF")
                )
                overrides = (f.get("remediation") or {}).get("cli_overrides") or {}
                ov_str = (
                    " ".join(
                        f"{k} {v}" if not isinstance(v, bool) else k for k, v in overrides.items()
                    )
                    if overrides
                    else "—"
                )
                clean_note = (
                    " [需新 --out 目录]"
                    if (f.get("remediation") or {}).get("requires_clean_out_dir")
                    else ""
                )
                ftable.add_row(
                    f"[{s_col}]{sev.upper()}[/{s_col}]",
                    f["code"],
                    f"{f['diagnosis']}\n[bold #4EBA65]建议参数:[/bold #4EBA65] {ov_str}{clean_note}",
                )
            console.print(
                make_pane(
                    f"确定性诊断与自动纠错处方 ({len(findings)} 项)",
                    ftable,
                    subtitle="加 --json 获取完整结构化 facts 与 remediation",
                )
            )
        if view == "diagnostics":
            return

    if view in ("overview", "top"):
        rows = payload.get("top_preview") if view == "overview" else payload["slice"]["rows"]
        if rows:
            ttable = Table(box=None, show_header=True, header_style="bold #FFFFFF", expand=True)
            ttable.add_column("Rank", width=6, style="bold #D77757")
            ttable.add_column("Ligand_ID", width=16)
            ttable.add_column("名称", width=18)
            ttable.add_column("Track", width=10)
            ttable.add_column("ΔG (kcal/mol)", justify="right", width=14)
            ttable.add_column("ECR", justify="right", width=9)
            ttable.add_column("Clean", justify="center", width=7)
            for r in rows:
                aff = r.get("affinity_mean")
                if aff is None:
                    aff = r.get("tier2_affinity_mean") or r.get("tier1_affinity")
                ecr = r.get("ecr_score")
                clean_flag = r.get("pains_clean")
                ttable.add_row(
                    str(r.get("rank") or "—"),
                    str(r.get("ligand_id") or ""),
                    str(r.get("ligand_name") or r.get("name") or "")[:17],
                    str(r.get("track") or ""),
                    f"{aff:.2f}" if isinstance(aff, float) else "—",
                    f"{ecr:.3f}" if isinstance(ecr, float) else "—",
                    "✓" if clean_flag is True else ("✗" if clean_flag is False else "—"),
                )
            console.print(make_pane(f"候选分子切片 ({len(rows)} 条)", ttable))
    elif view == "eliminated":
        sl = payload["slice"]
        etable = Table(box=None, show_header=True, header_style="bold #FFFFFF", expand=True)
        etable.add_column("Ligand_ID", width=18)
        etable.add_column("化学型", width=12)
        etable.add_column("淘汰原因", width=22, style="bold #FFC107")
        etable.add_column("审计明细 (detail)", style="#CCCCCC")
        for s in sl["samples"]:
            etable.add_row(
                s["ligand_id"],
                s["chemotype"],
                s["eliminated_by"],
                json.dumps(s["detail"], ensure_ascii=False)[:80],
            )
        console.print(
            make_pane(
                f"淘汰账本切片 (匹配 {sl['filtered_total']} 条，展示 {len(sl['samples'])} 条)",
                etable,
            )
        )
    elif view == "chemotypes":
        ctable = Table(box=None, show_header=True, header_style="bold #FFFFFF", expand=True)
        ctable.add_column("Chemotype", width=12, style="bold #D77757")
        ctable.add_column("Input", justify="right", width=8)
        ctable.add_column("T1", justify="right", width=8)
        ctable.add_column("T2", justify="right", width=8)
        ctable.add_column("Delivered", justify="right", width=10)
        ctable.add_column("Ret_Deliv", justify="right", width=10)
        ctable.add_column("Flag", width=14)
        for c in payload.get("chemotypes") or []:
            ctable.add_row(
                c.get("Chemotype", ""),
                c.get("N_Input", ""),
                c.get("N_Tier1_Scored", ""),
                c.get("N_Tier2_Scored", ""),
                c.get("N_Delivered", ""),
                c.get("Retention_Delivered", ""),
                c.get("Flag", ""),
            )
        console.print(make_pane("化学型分层留存率", ctable))
    elif view == "clusters":
        sl = payload["slice"]
        cltable = Table(box=None, show_header=True, header_style="bold #FFFFFF", expand=True)
        cltable.add_column("Cluster", width=9, style="bold #D77757")
        cltable.add_column("成员数", justify="right", width=8)
        cltable.add_column("Clean数", justify="right", width=8)
        cltable.add_column("簇最优代表", width=24)
        cltable.add_column("PAINS-Clean代表", width=24)
        for cl in sl["clusters"]:
            rep = cl.get("cluster_rep") or {}
            crep = cl.get("clean_cluster_rep") or {}
            cltable.add_row(
                f"#{cl['cluster_id']}",
                str(cl["size"]),
                str(cl["clean_count"]),
                f"{rep.get('name', '—')} (#{rep.get('rank', '—')})",
                f"{crep.get('name', '—')} (#{crep.get('rank', '—')})",
            )
        console.print(make_pane(f"骨架簇摘要 (共 {sl['n_clusters']} 簇)", cltable))


def run_inspect(
    run_dir: Path,
    *,
    view: str = "overview",
    ligand_id: str | None = None,
    chemotype: str | None = None,
    track: str | None = None,
    eliminated_by: str | None = None,
    only_clean: bool = False,
    cluster_reps_only: bool = False,
    from_full_library: bool = False,
    sort_by: str = "ecr",
    limit: int = 20,
    pocket_probe: bool = True,
    json_output: bool = False,
) -> int:
    """CLI handler for ``dockstudio inspect``."""
    import sys

    try:
        payload = inspect_screening_run(
            run_dir,
            view=view,
            ligand_id=ligand_id,
            chemotype=chemotype,
            track=track,
            eliminated_by=eliminated_by,
            only_clean=only_clean,
            cluster_reps_only=cluster_reps_only,
            from_full_library=from_full_library,
            sort_by=sort_by,
            limit=limit,
            pocket_probe=pocket_probe,
        )
    except (FileNotFoundError, ValueError) as exc:
        if json_output:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"inspect 错误: {exc}", file=sys.stderr)
        return 2

    if json_output:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _render_inspect_rich(payload)
    return 0
