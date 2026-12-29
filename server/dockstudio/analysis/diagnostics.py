"""Deterministic screening diagnostics & actionable self-correction prescriptions for AI Agents.

Evaluates an active or completed DockStudio screening directory (``run_dir``) without loading
massive full-library structures into memory, separating:

* ``facts`` — directly observed counts, rates, quantiles, and degradation markers;
* ``diagnosis`` — mechanistic root-cause explanation;
* ``remediation`` — machine-executable ``cli_overrides``, ``requires_clean_out_dir`` safety flag,
  and ready-to-run shell commands so an autonomous Agent can adjust parameters and self-correct.
"""

from __future__ import annotations

import csv
import json
import math
import shlex
from collections import Counter
from pathlib import Path
from typing import Any

from ..degradation import LEDGER
from ..logging import get_logger
from .pockets import detect_pockets

log = get_logger("analysis.diagnostics")

DIAGNOSTICS_SCHEMA_VERSION = "1.0.0"


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _quantiles(values: list[float]) -> dict[str, float] | None:
    clean = sorted(v for v in values if math.isfinite(v))
    if not clean:
        return None
    n = len(clean)

    def _pick(q: float) -> float:
        idx = min(n - 1, max(0, round(q * (n - 1))))
        return round(clean[idx], 3)

    return {
        "count": n,
        "min": round(clean[0], 3),
        "p10": _pick(0.10),
        "p50": _pick(0.50),
        "p80": _pick(0.80),
        "p90": _pick(0.90),
        "max": round(clean[-1], 3),
    }


def parse_conf_dict(conf_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not conf_path.is_file():
        return out
    for line in conf_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _find_library_manifest(run_dir: Path) -> Path | None:
    candidates = [
        run_dir / "library_manifest.json",
        run_dir.parent / "library_manifest.json",
    ]
    for base in (run_dir, run_dir.parent):
        prep_libs = base / "prepared" / "libraries"
        if prep_libs.is_dir():
            candidates.extend(sorted(prep_libs.glob("*/library_manifest.json"), reverse=True))
    for p in candidates:
        if p.is_file():
            return p
    return None


def _infer_chemotype_from_id(ligand_id: str) -> str:
    lid = str(ligand_id or "")
    if lid.endswith("_aglycone"):
        return "aglycone"
    if lid.endswith("_glycoside"):
        return "glycoside"
    return "plain"


def load_run_snapshot(run_dir: Path) -> dict[str, Any]:
    """Stream-scan a screening directory into a compact, memory-bounded diagnostic snapshot."""
    root = Path(run_dir).resolve()
    conf = parse_conf_dict(root / "conf.txt")

    live_telemetry: dict[str, Any] | None = None
    live_path = root / "live_telemetry.json"
    if live_path.is_file():
        try:
            live_telemetry = json.loads(live_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            live_telemetry = None

    export_status: dict[str, Any] | None = None
    exp_path = root / "export_status.json"
    if exp_path.is_file():
        try:
            export_status = json.loads(exp_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            export_status = None

    funnel: dict[str, int] = {}
    funnel_path = root / "funnel.csv"
    if funnel_path.is_file():
        with funnel_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            for row in csv.reader(fh):
                if len(row) >= 2 and row[0].strip().lower() not in ("stage", "step", ""):
                    funnel[row[0].strip()] = _safe_int(row[1].strip())

    chemotypes: list[dict[str, Any]] = []
    chem_path = root / "funnel_by_chemotype.csv"
    if chem_path.is_file():
        with chem_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            for r in csv.DictReader(fh):
                chemotypes.append({str(k): (v or "").strip() for k, v in r.items() if k})

    # Optional chemotype map from library_manifest.json if easily accessible
    id_to_chemotype: dict[str, str] = {}
    lib_manifest_path = _find_library_manifest(root)
    lib_manifest_top: dict[str, Any] = {}
    if lib_manifest_path is not None:
        try:
            raw_lib = json.loads(lib_manifest_path.read_text(encoding="utf-8"))
            if isinstance(raw_lib, dict):
                lib_manifest_top = {
                    k: v for k, v in raw_lib.items() if k not in ("ligands", "failed")
                }
                for item in raw_lib.get("ligands") or []:
                    if not isinstance(item, dict):
                        continue
                    lid = str(item.get("id") or "")
                    if not lid:
                        continue
                    dtype = str(item.get("derivative_type") or "original")
                    qcp = item.get("qc_profile") or {}
                    if dtype == "aglycone" or lid.endswith("_aglycone"):
                        id_to_chemotype[lid] = "aglycone"
                    elif bool(qcp.get("is_glycoside")) or lid.endswith("_glycoside"):
                        id_to_chemotype[lid] = "glycoside"
                    else:
                        id_to_chemotype[lid] = "plain"
        except (OSError, json.JSONDecodeError):
            pass

    # Scan checkpoint.jsonl
    tier_counts: dict[int, int] = {1: 0, 2: 0, 3: 0}
    t1_affinities: list[float] = []
    t2_affinities: list[float] = []
    t2_stds: list[float] = []
    t2_rmsds: list[float] = []
    t2_strains: list[float] = []
    macrocycle_ids: set[str] = set()
    seen_tier_lig: set[tuple[int, str]] = set()

    ckpt_path = root / "checkpoint.jsonl"
    if ckpt_path.is_file():
        with ckpt_path.open("r", encoding="utf-8", errors="replace") as fh:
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
                tier = _safe_int(rec.get("tier"), 1)
                lid = str(rec.get("ligand_id") or "")
                if not lid or (tier, lid) in seen_tier_lig:
                    continue
                seen_tier_lig.add((tier, lid))
                tier_counts[tier] = tier_counts.get(tier, 0) + 1
                if bool(rec.get("is_macrocycle")):
                    macrocycle_ids.add(lid)
                    if id_to_chemotype.get(lid) in (None, "plain"):
                        id_to_chemotype[lid] = "macrocycle"
                if tier == 1:
                    aff = _safe_float(rec.get("affinity"))
                    if aff is not None and aff <= 0.0 and aff < 900.0:
                        t1_affinities.append(aff)
                elif tier == 2:
                    aff2 = _safe_float(rec.get("affinity_mean"))
                    if aff2 is not None and aff2 <= 0.0 and aff2 < 900.0:
                        t2_affinities.append(aff2)
                    std2 = _safe_float(rec.get("affinity_std"))
                    if std2 is not None:
                        t2_stds.append(std2)
                    rmsd2 = _safe_float(rec.get("pose_rmsd_seed"))
                    if rmsd2 is not None:
                        t2_rmsds.append(rmsd2)
                    st2 = _safe_float(rec.get("strain_energy"))
                    if st2 is not None:
                        t2_strains.append(st2)

    # Scan eliminated.jsonl (first reason per ligand wins, matching runner resume rule)
    elim_first: dict[str, dict[str, Any]] = {}
    elim_path = root / "eliminated.jsonl"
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
                if lid and reason and lid not in elim_first:
                    elim_first[lid] = rec

    elim_counts: Counter[str] = Counter()
    elim_by_chemotype: dict[str, Counter[str]] = {
        "plain": Counter(),
        "glycoside": Counter(),
        "aglycone": Counter(),
        "macrocycle": Counter(),
    }
    strain_by_chemotype: dict[str, list[float]] = {
        "plain": [],
        "glycoside": [],
        "aglycone": [],
        "macrocycle": [],
    }
    n_unphysical_positive = 0

    for lid, rec in elim_first.items():
        reason = str(rec.get("eliminated_by") or "")
        detail = rec.get("detail") if isinstance(rec.get("detail"), dict) else {}
        ctype = (
            str(detail.get("chemotype") or "")
            or id_to_chemotype.get(lid)
            or _infer_chemotype_from_id(lid)
        )
        if ctype not in elim_by_chemotype:
            ctype = "plain"
        elim_counts[reason] += 1
        elim_by_chemotype[ctype][reason] += 1
        if reason == "dock_failed" and detail.get("reason") == "unphysical_positive":
            n_unphysical_positive += 1
        if reason == "tier2_strain":
            se = _safe_float(detail.get("strain_energy"))
            if se is not None:
                strain_by_chemotype[ctype].append(se)

    # Read screening_results.csv (delivered candidates)
    delivered_rows: list[dict[str, str]] = []
    res_path = root / "screening_results.csv"
    if res_path.is_file():
        with res_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            for r in csv.DictReader(fh):
                delivered_rows.append({str(k): (v or "").strip() for k, v in r.items() if k})

    alert_prefix_counts: Counter[str] = Counter()
    track_counts: Counter[str] = Counter()
    cluster_ids: set[str] = set()
    n_pains_clean = 0
    delivered_affinities: list[float] = []

    for row in delivered_rows:
        track = row.get("Track") or "parent"
        track_counts[track] += 1
        cid = row.get("Cluster_ID") or ""
        if cid:
            cluster_ids.add(cid)
        if row.get("PAINS_Clean") in ("1", "true", "True"):
            n_pains_clean += 1
        aff = _safe_float(row.get("Affinity_Mean_kcal_mol") or row.get("Affinity"))
        if aff is not None:
            delivered_affinities.append(aff)
        raw_alerts = row.get("Alerts") or ""
        for token in [t.strip() for t in raw_alerts.replace(",", ";").split(";") if t.strip()]:
            prefix = token.split(":", 1)[0].strip()
            if prefix:
                alert_prefix_counts[prefix] += 1

    cofactors_meta: dict[str, Any] | None = None
    for cand in (root / "receptor_cofactors.json", root.parent / "receptor_cofactors.json"):
        if cand.is_file():
            try:
                raw_cf = json.loads(cand.read_text(encoding="utf-8"))
                cofactors_meta = raw_cf if isinstance(raw_cf, dict) else {"items": raw_cf}
                break
            except (OSError, json.JSONDecodeError):
                continue

    if res_path.is_file() and funnel_path.is_file():
        run_state = "truncated" if funnel.get("aborted", 0) > 0 else "completed"
    elif live_telemetry and live_telemetry.get("run_status"):
        run_state = str(live_telemetry["run_status"])
    elif ckpt_path.is_file():
        run_state = "in_progress_or_interrupted"
    else:
        run_state = "empty"

    return {
        "run_dir": str(root),
        "run_state": run_state,
        "conf": conf,
        "live_telemetry": live_telemetry,
        "export_status": export_status,
        "funnel": funnel,
        "chemotypes": chemotypes,
        "checkpoint_tier_counts": {f"tier{k}": v for k, v in sorted(tier_counts.items())},
        "score_quantiles": {
            "tier1_affinity": _quantiles(t1_affinities),
            "tier2_affinity_mean": _quantiles(t2_affinities),
            "tier2_affinity_std": _quantiles(t2_stds),
            "tier2_pose_rmsd": _quantiles(t2_rmsds),
            "tier2_strain": _quantiles(t2_strains),
            "delivered_affinity": _quantiles(delivered_affinities),
        },
        "eliminations": {
            "total_records": len(elim_first),
            "by_reason": dict(elim_counts),
            "unphysical_positive_count": n_unphysical_positive,
            "by_chemotype": {k: dict(v) for k, v in elim_by_chemotype.items()},
            "rejected_strain_quantiles_by_chemotype": {
                k: _quantiles(vals) for k, vals in strain_by_chemotype.items() if vals
            },
        },
        "delivered_summary": {
            "n_delivered": len(delivered_rows),
            "by_track": dict(track_counts),
            "n_clusters": len(cluster_ids),
            "n_pains_clean": n_pains_clean,
            "alert_prefix_counts": dict(alert_prefix_counts),
        },
        "library_manifest_summary": lib_manifest_top,
        "cofactors": cofactors_meta,
        "delivered_rows": delivered_rows,
    }


def _resolve_receptor_for_pocket_probe(run_dir: Path) -> Path | None:
    for base in (run_dir, run_dir.parent):
        for name in (
            "receptor_protein.pdb",
            "receptor_clean.pdb",
            "original.pdb",
            "receptor.pdb",
            "receptor.pdbqt",
        ):
            cand = base / name
            if cand.is_file():
                return cand
    return None


def diagnose_screening_run(
    run_dir: Path,
    *,
    snapshot: dict[str, Any] | None = None,
    pocket_probe: bool = True,
) -> dict[str, Any]:
    """Run deterministic diagnostic rules on ``run_dir`` and emit self-correction prescriptions."""
    root = Path(run_dir).resolve()
    snap = snapshot if snapshot is not None else load_run_snapshot(root)
    conf = snap["conf"]
    funnel = snap["funnel"]
    elims = snap["eliminations"]
    by_reason: dict[str, int] = elims["by_reason"]
    t_counts = snap["checkpoint_tier_counts"]
    exp_status = snap["export_status"]
    deliv_rows: list[dict[str, str]] = snap["delivered_rows"]
    deliv_sum = snap["delivered_summary"]

    findings: list[dict[str, Any]] = []

    # 1. Export integrity check
    if isinstance(exp_status, dict):
        full_st = exp_status.get("full_library_scores")
        if isinstance(full_st, dict) and not full_st.get("ok", True):
            findings.append(
                {
                    "code": "EXPORT_INTEGRITY_FAILURE",
                    "severity": "critical",
                    "facts": {
                        "full_library_scores_ok": False,
                        "error": full_st.get("error"),
                    },
                    "diagnosis": "全库打分表 full_library_scores.csv 导出失败，交付包不满足 P0a-2 完整性要求。",
                    "remediation": {
                        "action_type": "export_fix",
                        "requires_clean_out_dir": False,
                        "cli_overrides": {"--resume": True, "--report-all": True},
                        "suggested_commands": [
                            f"dockstudio verify {shlex.quote(str(root))} --json",
                        ],
                    },
                }
            )

    # 2. High dock failure / unphysical positive affinity / box mismatch
    n_t1 = int(t_counts.get("tier1", 0))
    n_dock_failed = int(funnel.get("dock_failed", by_reason.get("dock_failed", 0)))
    n_pos = int(elims.get("unphysical_positive_count", 0))
    n_evaluated = max(n_t1, n_dock_failed + int(funnel.get("docked_success", 0)))
    t1_q = (snap["score_quantiles"] or {}).get("tier1_affinity")
    t1_p50 = t1_q["p50"] if isinstance(t1_q, dict) else None

    live_tel = snap.get("live_telemetry") if isinstance(snap.get("live_telemetry"), dict) else {}
    triggered_ff = bool(live_tel and live_tel.get("triggered_fail_fast"))
    min_sample_gate = (
        1
        if triggered_ff
        else (5 if snap["run_state"] in ("completed", "truncated", "aborted_on_anomaly") else 20)
    )
    fail_rate = (n_dock_failed / n_evaluated) if n_evaluated > 0 else 0.0
    weak_median = t1_p50 is not None and n_evaluated >= 10 and t1_p50 > -4.0

    if triggered_ff or (n_evaluated >= min_sample_gate and (fail_rate >= 0.30 or weak_median)):
        severity = "critical" if fail_rate >= 0.50 else "warning"
        candidate_pockets: list[dict[str, Any]] = []
        overrides: dict[str, Any] = {}
        suggested_cmds: list[str] = []
        rec_file = _resolve_receptor_for_pocket_probe(root)
        if pocket_probe and rec_file is not None:
            try:
                detected = detect_pockets(rec_file, top_n=3)
                for p in detected:
                    candidate_pockets.append(
                        {
                            "id": p.id,
                            "center": [round(x, 3) for x in p.center],
                            "size": [round(x, 1) for x in p.size],
                            "score": round(float(p.score), 2),
                        }
                    )
                if candidate_pockets:
                    top_p = candidate_pockets[0]
                    c_str = ",".join(f"{v:.2f}" for v in top_p["center"])
                    s_str = ",".join(f"{v:.1f}" for v in top_p["size"])
                    overrides["--box-center"] = c_str
                    overrides["--box-size"] = s_str
                    suggested_cmds.append(
                        f"dockstudio dock --receptor {shlex.quote(str(rec_file))} "
                        f"--box-center {shlex.quote(c_str)} --box-size {shlex.quote(s_str)} "
                        "--non-interactive --json"
                    )
            except Exception as exc:
                log.debug("pocket probe during diagnostics skipped: %s", exc)
        if not overrides:
            overrides["--box-size"] = "24.0,24.0,24.0"

        findings.append(
            {
                "code": "BOX_OR_RECEPTOR_MISMATCH",
                "severity": severity,
                "facts": {
                    "n_evaluated": n_evaluated,
                    "n_dock_failed": n_dock_failed,
                    "unphysical_positive_count": n_pos,
                    "dock_failed_rate": round(fail_rate, 4),
                    "tier1_affinity_p50": t1_p50,
                    "current_box_center": [
                        conf.get("center_x"),
                        conf.get("center_y"),
                        conf.get("center_z"),
                    ],
                    "current_box_size": [
                        conf.get("size_x"),
                        conf.get("size_y"),
                        conf.get("size_z"),
                    ],
                    "candidate_pockets": candidate_pockets,
                },
                "diagnosis": (
                    "对接失败/正亲和力比例过高或整体结合能显著偏弱，通常由搜索盒中心偏离真实结合腔、"
                    "盒子尺寸过小导致大分子立体碰撞，或受体链/辅因子占据口袋引起。"
                ),
                "remediation": {
                    "action_type": "adjust_params_and_rerun",
                    "requires_clean_out_dir": True,
                    "cli_overrides": overrides,
                    "suggested_commands": suggested_cmds,
                },
            }
        )

    # 3 & 4. Chemotype coverage collapse (strain vs SILE/track bias)
    aglycone_delivered = 0
    for crow in snap["chemotypes"]:
        if crow.get("Chemotype") == "aglycone":
            aglycone_delivered = _safe_int(crow.get("N_Delivered"))

    for crow in snap["chemotypes"]:
        ctype = crow.get("Chemotype") or ""
        n_in = _safe_int(crow.get("N_Input"))
        n_deliv = _safe_int(crow.get("N_Delivered"))
        flag = crow.get("Flag") or ""
        c_elims = elims["by_chemotype"].get(ctype, {})
        total_c_elim = sum(c_elims.values())
        if n_in < 10:
            continue
        is_collapsed = flag == "COVERAGE_LOW" or (n_in >= 10 and n_deliv == 0 and total_c_elim >= 8)
        if not is_collapsed:
            continue

        strain_kills = int(c_elims.get("tier2_strain", 0))
        cutoff_kills = int(
            c_elims.get("tier1_cutoff", 0)
            + c_elims.get("tier1_sile", 0)
            + c_elims.get("tier2_ratio", 0)
        )
        strain_q = (elims.get("rejected_strain_quantiles_by_chemotype") or {}).get(ctype)

        if strain_kills > 0 and (total_c_elim > 0 and strain_kills / total_c_elim >= 0.35):
            rec_thresh = 20.0
            if isinstance(strain_q, dict) and strain_q.get("p80"):
                rec_thresh = min(35.0, max(12.0, round(float(strain_q["p80"]) + 1.0, 1)))
            findings.append(
                {
                    "code": "CHEMOTYPE_COVERAGE_LOW_STRAIN",
                    "severity": "warning",
                    "facts": {
                        "chemotype": ctype,
                        "n_input": n_in,
                        "n_delivered": n_deliv,
                        "flag": flag or "ZERO_DELIVERED",
                        "eliminated_by": c_elims,
                        "rejected_strain_quantiles": strain_q,
                        "current_strain_mode": conf.get("strain_mode", "penalty"),
                        "current_strain_solvent": conf.get("strain_solvent", "obc2"),
                    },
                    "diagnosis": (
                        f"化学型 '{ctype}' 留存率严重偏低，且主要淘汰原因为 tier2_strain（柔性/多羟基大分子张力能偏高）；"
                        "注意 resume 不会追溯放回已被否决的分子，必须使用全新输出目录重跑。"
                    ),
                    "remediation": {
                        "action_type": "adjust_params_and_rerun",
                        "requires_clean_out_dir": True,
                        "cli_overrides": {
                            "--strain-mode": "penalty",
                            "--strain-solvent": "soft",
                            "--strain-threshold-chemotype": f"{ctype}={rec_thresh:.1f}",
                        },
                        "suggested_commands": [],
                    },
                }
            )
        elif ctype == "glycoside" and cutoff_kills > 0:
            findings.append(
                {
                    "code": "CHEMOTYPE_COVERAGE_LOW_SILE_BIAS",
                    "severity": "warning",
                    "facts": {
                        "chemotype": ctype,
                        "n_input": n_in,
                        "n_delivered": n_deliv,
                        "aglycone_delivered": aglycone_delivered,
                        "flag": flag or "ZERO_DELIVERED",
                        "eliminated_by": c_elims,
                    },
                    "diagnosis": (
                        "完整糖苷在漏斗比例裁剪（SILE / Tier 晋级线）中被系统性挤出：糖链增大重原子数导致 SILE 吃亏，"
                        "建议启用天然产物 ECR 预设、糖苷独立保底赛道配额及较低的 SILE 尺寸指数。"
                    ),
                    "remediation": {
                        "action_type": "adjust_params_and_rerun",
                        "requires_clean_out_dir": True,
                        "cli_overrides": {
                            "--tcm-track": "dual",
                            "--tcm-track-quota": "0.5",
                            "--ecr-profile": "natural-product",
                            "--sile-exponent": "0.2",
                        },
                        "suggested_commands": [],
                    },
                }
            )

    # 5. Macrocycle ring break or G0/CG0 reconstruction failure
    bond_kills = int(by_reason.get("posecheck_bond_length", 0))
    unavail_kills = int(by_reason.get("posecheck_unavailable", 0))
    macro_elims = elims["by_chemotype"].get("macrocycle", {})
    macro_pose_kills = int(
        macro_elims.get("posecheck_bond_length", 0) + macro_elims.get("posecheck_unavailable", 0)
    )
    curr_macro_mode = conf.get("macrocycle_mode", "auto-split")
    if curr_macro_mode != "rigid" and (macro_pose_kills >= 1 or (bond_kills + unavail_kills) >= 3):
        findings.append(
            {
                "code": "MACROCYCLE_RING_BREAK_OR_RESTORE_FAIL",
                "severity": "warning",
                "facts": {
                    "current_macrocycle_mode": curr_macro_mode,
                    "posecheck_bond_length_count": bond_kills,
                    "posecheck_unavailable_count": unavail_kills,
                    "macrocycle_posecheck_eliminations": macro_pose_kills,
                },
                "diagnosis": (
                    "检测到闭环键长超限（如开环柔性对接产生 >1.9 Å 断键）或 G0/CG0 姿态重建失败被门禁拦截；"
                    "切换为 --macrocycle-mode rigid 可保持大环骨架刚性并兼容 GPU 引擎与 PoseBusters。"
                ),
                "remediation": {
                    "action_type": "adjust_params_and_rerun",
                    "requires_clean_out_dir": True,
                    "cli_overrides": {"--macrocycle-mode": "rigid"},
                    "suggested_commands": [],
                },
            }
        )

    # 6. Stage-2 preparation watchdog timeout storm
    n_raw = int(funnel.get("raw", 0))
    n_prep_timeout = int(funnel.get("prep_timeout", 0))
    if n_prep_timeout >= 5 or (n_raw >= 10 and n_prep_timeout / max(1, n_raw) > 0.10):
        findings.append(
            {
                "code": "PREP_TIMEOUT_HIGH",
                "severity": "warning",
                "facts": {
                    "n_raw": n_raw,
                    "n_prep_timeout": n_prep_timeout,
                    "timeout_rate": round(n_prep_timeout / max(1, n_raw), 4),
                },
                "diagnosis": "配体库 Stage 2 三维构象嵌入超时比例偏高，高柔性/超大重原子分子在当前超时预算内被 watchdog 终止。",
                "remediation": {
                    "action_type": "adjust_params_and_rerun",
                    "requires_clean_out_dir": True,
                    "cli_overrides": {
                        "--prep-timeout": "120",
                        "--max-heavy": "100",
                    },
                    "suggested_commands": [],
                },
            }
        )

    # 7. Poor Tier-2 multi-seed convergence
    n_t2 = int(t_counts.get("tier2", 0))
    n_conv_fail = int(by_reason.get("tier2_convergence", 0))
    if n_t2 >= 10 and (n_conv_fail / n_t2) > 0.40:
        findings.append(
            {
                "code": "MULTISEED_CONVERGENCE_POOR",
                "severity": "warning",
                "facts": {
                    "n_tier2_evaluated": n_t2,
                    "tier2_convergence_rejected": n_conv_fail,
                    "rejection_rate": round(n_conv_fail / n_t2, 4),
                    "current_tier1_exhaustiveness": conf.get("tier1_exhaustiveness", "4"),
                },
                "diagnosis": "Tier 2 多随机种子构象不收敛淘汰率 > 40%，表明搜索盒体积偏大或粗筛构象采样深度不足。",
                "remediation": {
                    "action_type": "adjust_params_and_rerun",
                    "requires_clean_out_dir": True,
                    "cli_overrides": {"--tier1-exhaustiveness": "8"},
                    "suggested_commands": [],
                },
            }
        )

    # 8. Silent capability degradation & stripped metal cofactors
    alert_counts: dict[str, int] = deliv_sum["alert_prefix_counts"]
    degraded_signals: dict[str, int] = {}
    for key in (
        "PLIP_UNAVAILABLE",
        "PLIP_ANALYSIS_FAILED",
        "ANCHOR_MODE_DEGRADED",
        "GNINA_RESCORE_UNAVAILABLE",
        "GNINA_CNN_MISSING",
    ):
        if alert_counts.get(key, 0) > 0:
            degraded_signals[key] = alert_counts[key]

    stripped_metals: list[Any] = []
    if isinstance(snap["cofactors"], dict):
        crit = snap["cofactors"].get("critical_metals") or []
        if crit and snap["cofactors"].get("policy", "none") == "none":
            stripped_metals = list(crit)

    if degraded_signals or stripped_metals or not LEDGER.is_clean():
        unmeasured_cols: list[str] = []
        overrides_deg: dict[str, Any] = {}
        if "PLIP_UNAVAILABLE" in degraded_signals or "PLIP_ANALYSIS_FAILED" in degraded_signals:
            unmeasured_cols.extend(
                ["PLIP_HBonds", "PLIP_Anchor_HBonds", "PLIP_Hydrophobic", "PLIP_Pi_SaltBridge"]
            )
        if "ANCHOR_MODE_DEGRADED" in degraded_signals:
            unmeasured_cols.append("Anchor_Match_Ratio (degraded to 4A contact, excluded from ECR)")
            overrides_deg["--anchor-mode"] = "contact"
        if (
            "GNINA_RESCORE_UNAVAILABLE" in degraded_signals
            or "GNINA_CNN_MISSING" in degraded_signals
        ):
            unmeasured_cols.extend(["CNN_Score", "CNN_Affinity"])
            overrides_deg["--no-gnina-rescore"] = True

        findings.append(
            {
                "code": "CAPABILITY_DEGRADED",
                "severity": "warning"
                if (stripped_metals or "ANCHOR_MODE_DEGRADED" in degraded_signals)
                else "info",
                "facts": {
                    "alert_degradations": degraded_signals,
                    "stripped_critical_metals": stripped_metals,
                    "process_ledger": LEDGER.counts(),
                    "unmeasured_or_degraded_columns": unmeasured_cols,
                },
                "diagnosis": (
                    "部分正交评分/相互作用模块发生降级或受体口袋存在被剥离的催化金属离子；"
                    "Agent 分析时严禁将留空的 PLIP_*/CNN_* 列当作测量值 0。"
                ),
                "remediation": {
                    "action_type": "check_environment",
                    "requires_clean_out_dir": bool(stripped_metals),
                    "cli_overrides": overrides_deg,
                    "suggested_commands": ["dockstudio doctor --json"],
                },
            }
        )

    # 9. Score plateau / empirical noise band on Top-N delivered hits
    deliv_q = (snap["score_quantiles"] or {}).get("delivered_affinity")
    if len(deliv_rows) >= 5 and isinstance(deliv_q, dict):
        top_affs = sorted(
            a
            for r in deliv_rows
            if (a := _safe_float(r.get("Affinity_Mean_kcal_mol") or r.get("Affinity"))) is not None
        )[:10]
        if len(top_affs) >= 5:
            spread = round(top_affs[-1] - top_affs[0], 3)
            if spread < 0.40:
                findings.append(
                    {
                        "code": "TOP_SCORE_NOISE_PLATEAU",
                        "severity": "info",
                        "facts": {
                            "n_top_compared": len(top_affs),
                            "best_affinity_kcal_mol": top_affs[0],
                            "nth_affinity_kcal_mol": top_affs[-1],
                            "affinity_spread_kcal_mol": spread,
                            "vina_noise_band_kcal_mol": 0.40,
                        },
                        "diagnosis": (
                            f"Top-{len(top_affs)} 候选亲和力极差仅 {spread:.3f} kcal/mol（< 0.40 kcal/mol 经验打分噪声带），"
                            "单凭打分微差无法可靠区分优劣，应结合 ECR、双齿锚点氢键、多构象交叉验证或 MD 稳定性决策。"
                        ),
                        "remediation": {
                            "action_type": "orthogonal_validation",
                            "requires_clean_out_dir": False,
                            "cli_overrides": {},
                            "suggested_commands": [
                                f"dockstudio report {shlex.quote(str(root))} --offline-viewer --json",
                                f"dockstudio verify {shlex.quote(str(root))} --json",
                            ],
                        },
                    }
                )

    severities = {f["severity"] for f in findings}
    if "critical" in severities:
        health = "critical"
    elif "warning" in severities:
        health = "degraded"
    else:
        health = "healthy"

    next_cmds = [f"dockstudio verify {shlex.quote(str(root))} --json"]
    if deliv_rows:
        next_cmds.append(f"dockstudio report {shlex.quote(str(root))} --offline-viewer --json")

    return {
        "schema_version": DIAGNOSTICS_SCHEMA_VERSION,
        "run_dir": str(root),
        "run_state": snap["run_state"],
        "health_status": health,
        "n_findings": len(findings),
        "findings": findings,
        "recommended_next_commands": next_cmds,
    }
