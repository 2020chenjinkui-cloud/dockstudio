"""Multi-Conformation Ensemble Virtual Screening with Boltzmann Thermodynamic Fusion (P2-2).

Automates receptor-flexibility-aware screening across ``M >= 2`` receptor conformations
(e.g. DFG-in / DFG-out crystal structures, apo/holo pairs, MD cluster representatives,
or AlphaFold/Boltz conformational ensembles):

1. **Pocket-Local Kabsch Box Mapping**: Aligns each conformation's C-alpha atoms inside
   a 12 Å pocket shell around the reference box center (falling back to global C-alpha
   when fewer than 6 local residues match) with proper ``det(R) = +1`` Kabsch SVD,
   mapping ``ref_box.center`` into each target conformation's coordinate frame.
2. **Unified Preparation & Execution**:
   - In ``mode="screen"``: prepares the ligand library **once** into
     ``<out_dir>/shared_library`` and shares identical ``PreparedLibrary`` /
     ``PreparedLigand`` objects across all ``M`` conformations.
   - In ``mode="al-screen"``: executes Surrogate-Guided Active Learning per
     conformation with lazy 2D->3D preparation, deterministic SHA256 IDs, and
     ``--resume`` checkpoint support.
3. **Boltzmann Thermodynamic Fusion**:
   - ``ΔG_ens = -RT * ln(sum_i w_i * exp(-ΔG_i / RT))`` (log-sum-exp stabilized;
     missing/clashing states contribute ``0`` to the partition sum, imposing the exact
     conformational-selection free-energy penalty).
   - Classifies every molecule into ``PAN_CONFORMATIONAL``, ``MULTI_STATE_MODERATE``,
     or ``STATE_SELECTIVE``.
4. **Unified Delivery**:
   - ``ensemble_results.csv`` (UTF-8 BOM + ``csv.QUOTE_ALL``, dynamic ``Affinity_<label>``
     columns), ``best_poses/``, ``cross_validation_matrix.csv`` +
     ``cross_validation_summary.json`` (reusing :mod:`dockstudio.analysis.cross_validate`),
     and ``ensemble_manifest.json``.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..analysis.cross_validate import build_cross_matrix, load_run_table, write_cross_matrix
from ..analysis.orthogonal_refine import parse_receptor_ca
from ..config import get_settings
from ..engines import DockEngine, get_engine
from ..logging import get_logger
from ..models import Box, PreparedLibrary, PreparedLigand, ScreeningConfig
from ..prep.library import DEFAULT_PHYSIOLOGICAL_PH, prepare_library
from ..prep.receptor import (
    DEFAULT_WATER_MAX_BFACTOR,
    DEFAULT_WATER_MIN_HBONDS,
    prepare_receptor,
)
from ..seeds import derive_tier2_seeds, generate_seed
from .active_learning import (
    DEFAULT_ACQUISITION,
    DEFAULT_SURROGATE,
    DEFAULT_TARGET,
    run_active_learning_screen,
)
from .orchestrator import PrepareRegistry
from .screen_runner import ScreeningRunner

log = get_logger("core.ensemble_screen")

GAS_CONSTANT_KCAL_MOL_K = 0.00198720425864083
DEFAULT_TEMPERATURE_K = 298.15
ENSEMBLE_MODES: tuple[str, ...] = ("screen", "al-screen")

ENSEMBLE_CSV_COLUMNS: tuple[str, ...] = (
    "Rank",
    "Ligand_Key",
    "Ligand_ID",
    "Ligand_Name",
    "InChIKey",
    "Boltzmann_DG_kcal_mol",
    "Best_DG_kcal_mol",
    "Mean_DG_kcal_mol",
    "DG_Spread_kcal_mol",
    "Best_Conformation",
    "N_Conformations_Hit",
    "N_Conformations_Total",
    "Hit_Rate",
    "Selectivity_Class",
    "Best_Pose_Path",
    "SMILES",
)


def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "").strip()).strip("_")
    return slug or "conf"


def _csv_safe(val: Any) -> str:
    s = str(val) if val is not None else ""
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
    return f"{f:.{digits}f}" if math.isfinite(f) else ""


def _write_bom_csv(path: Path, headers: list[str], rows: list[list[Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.writer(buf, quoting=csv.QUOTE_ALL, lineterminator="\n")
    writer.writerow(headers)
    for r in rows:
        writer.writerow(["" if c is None else str(c) for c in r])
    path.write_bytes(("\ufeff" + buf.getvalue()).encode("utf-8"))
    return path


def _kabsch_transform(p_ref: np.ndarray, q_tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve proper rigid transform ``q_tgt ≈ p_ref @ R.T + t`` with ``det(R) = +1``."""
    ref_mean = p_ref.mean(axis=0)
    tgt_mean = q_tgt.mean(axis=0)
    p_c = p_ref - ref_mean
    q_c = q_tgt - tgt_mean
    cov = p_c.T @ q_c
    u, _s, vt = np.linalg.svd(cov)
    rot = vt.T @ u.T
    if float(np.linalg.det(rot)) < 0.0:
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    t_vec = tgt_mean - ref_mean @ rot.T
    fitted = p_ref @ rot.T + t_vec
    rmsd = float(np.sqrt(np.mean(np.sum((fitted - q_tgt) ** 2, axis=1))))
    return rot, t_vec, rmsd


def map_box_between_receptors(
    ref_receptor_path: Path,
    target_receptor_path: Path,
    ref_box: Box,
    *,
    pocket_radius_a: float = 12.0,
) -> dict[str, Any]:
    """Map ``ref_box`` center onto ``target_receptor_path`` via pocket-local Kabsch SVD."""
    ref_ca_list, _ref_ca_map = parse_receptor_ca(Path(ref_receptor_path))
    tgt_ca_list, tgt_ca_map = parse_receptor_ca(Path(target_receptor_path))

    # 1. Match exact (chain, resseq) keys
    common_pairs: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for chain, resseq, ref_xyz in ref_ca_list:
        tgt_xyz = tgt_ca_map.get((chain, resseq))
        if tgt_xyz is not None:
            common_pairs.append((ref_xyz, tgt_xyz))

    # 2. Fallback to resseq-only match when chain IDs differ
    if len(common_pairs) < 6:
        tgt_by_resseq: dict[int, tuple[float, float, float]] = {}
        for _ch, resseq, xyz in tgt_ca_list:
            tgt_by_resseq.setdefault(resseq, xyz)
        resseq_pairs: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        for _ch, resseq, ref_xyz in ref_ca_list:
            if resseq in tgt_by_resseq:
                resseq_pairs.append((ref_xyz, tgt_by_resseq[resseq]))
        if len(resseq_pairs) > len(common_pairs):
            common_pairs = resseq_pairs

    if len(common_pairs) < 3:
        log.warning(
            "Insufficient matched C-alpha atoms (%d) between %s and %s; keeping reference box",
            len(common_pairs),
            ref_receptor_path.name,
            target_receptor_path.name,
        )
        return {
            "box": Box(center=tuple(ref_box.center), size=tuple(ref_box.size)),
            "alignment_mode": "identity_fallback",
            "matched_ca_count": len(common_pairs),
            "ca_rmsd_a": None,
        }

    center_arr = np.array(ref_box.center, dtype=float)
    local_pairs = [
        (r_xyz, t_xyz)
        for r_xyz, t_xyz in common_pairs
        if float(np.linalg.norm(np.array(r_xyz, dtype=float) - center_arr))
        <= float(pocket_radius_a)
    ]
    if len(local_pairs) >= 6:
        used_pairs = local_pairs
        align_mode = "pocket_ca_kabsch"
    else:
        used_pairs = common_pairs
        align_mode = "global_ca_kabsch"

    p_ref = np.array([p[0] for p in used_pairs], dtype=float)
    q_tgt = np.array([p[1] for p in used_pairs], dtype=float)
    rot, t_vec, ca_rmsd = _kabsch_transform(p_ref, q_tgt)
    mapped_center_arr = center_arr @ rot.T + t_vec
    mapped_center = (
        round(float(mapped_center_arr[0]), 3),
        round(float(mapped_center_arr[1]), 3),
        round(float(mapped_center_arr[2]), 3),
    )
    return {
        "box": Box(center=mapped_center, size=tuple(ref_box.size)),
        "alignment_mode": align_mode,
        "matched_ca_count": len(used_pairs),
        "ca_rmsd_a": round(ca_rmsd, 3),
    }


def compute_boltzmann_dg(
    affinities_with_weights: list[tuple[float, float]],
    temperature_k: float = DEFAULT_TEMPERATURE_K,
) -> float:
    """Compute Boltzmann ensemble effective binding free energy ``ΔG_ens`` (kcal/mol).

    Uses numerically stable log-sum-exp over negative physical affinities; missing or
    unphysical conformations contribute ``0`` to the partition sum, imposing the exact
    conformational-selection free-energy penalty when ``sum(w_all) == 1.0``.
    """
    temp = float(temperature_k)
    if temp <= 0.0 or not math.isfinite(temp):
        raise ValueError(f"temperature_k must be finite and > 0, got {temperature_k!r}")
    rt = GAS_CONSTANT_KCAL_MOL_K * temp
    valid = [
        (-float(dg) / rt, float(w))
        for dg, w in affinities_with_weights
        if dg is not None and math.isfinite(float(dg)) and float(dg) < 0.0 and float(w) > 0.0
    ]
    if not valid:
        return 0.0
    m = max(e for e, _w in valid)
    part_sum = sum(w * math.exp(e - m) for e, w in valid)
    if part_sum <= 0.0:
        return 0.0
    return round(-rt * (m + math.log(part_sum)), 4)


def classify_selectivity(
    n_hit: int,
    n_total: int,
    spread: float | None,
    pan_spread_cutoff: float = 1.0,
) -> str:
    """Classify a ligand's binding breadth across ensemble conformations."""
    if n_total > 0 and n_hit == n_total and (spread is None or spread <= float(pan_spread_cutoff)):
        return "PAN_CONFORMATIONAL"
    if n_hit >= 2:
        return "MULTI_STATE_MODERATE"
    return "STATE_SELECTIVE"


def _normalize_weights(n: int, weights: list[float] | None) -> list[float]:
    if not weights:
        return [1.0 / n] * n
    if len(weights) != n:
        raise ValueError(f"weights length ({len(weights)}) must match receptors length ({n})")
    if any(not math.isfinite(float(w)) or float(w) <= 0.0 for w in weights):
        raise ValueError(f"All conformation weights must be finite and > 0, got {weights}")
    total = sum(float(w) for w in weights)
    return [float(w) / total for w in weights]


def _load_conformation_scores(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Harvest per-molecule records from ``screening_results.csv`` + ``full_library_scores.csv``."""
    records: dict[str, dict[str, Any]] = {}

    def _key_of(row: dict[str, str]) -> str:
        ik = str((row.get("InChIKey") or "").strip()).lstrip("'")
        if len(ik) >= 14:
            return ik[:14]
        name = str((row.get("Ligand_Name") or "").strip()).lstrip("'")
        lid = str((row.get("Ligand_ID") or "").strip()).lstrip("'")
        return name or lid

    res_csv = run_dir / "screening_results.csv"
    if res_csv.is_file():
        with res_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                lid = str((row.get("Ligand_ID") or "").strip()).lstrip("'")
                aff_s = (row.get("Affinity_Mean_kcal_mol") or row.get("Affinity") or "").strip()
                if not lid or not aff_s:
                    continue
                try:
                    aff = float(aff_s)
                except ValueError:
                    continue
                if not math.isfinite(aff) or aff >= 0.0:
                    continue
                key = _key_of(row)
                pose_rel = str(
                    (row.get("Best_Pose_Path") or f"poses/pose_{lid}.sdf").strip()
                ).lstrip("'")
                pose_p = Path(pose_rel) if Path(pose_rel).is_absolute() else (run_dir / pose_rel)
                if not pose_p.is_file():
                    cand_sdf = run_dir / "poses" / f"pose_{lid}.sdf"
                    cand_pq = run_dir / "poses" / f"pose_{lid}.pdbqt"
                    pose_p = cand_sdf if cand_sdf.is_file() else cand_pq
                records[key] = {
                    "ligand_key": key,
                    "ligand_id": lid,
                    "ligand_name": str((row.get("Ligand_Name") or lid).strip()).lstrip("'"),
                    "inchikey": str((row.get("InChIKey") or "").strip()).lstrip("'"),
                    "affinity": aff,
                    "smiles": str((row.get("SMILES") or "").strip()).lstrip("'"),
                    "pose_path": pose_p if pose_p.is_file() else None,
                }

    # Supplement with Tier-1/Tier-2 physical scores from full_library_scores.csv
    seen_lids = {r["ligand_id"] for r in records.values()}
    full_csv = run_dir / "full_library_scores.csv"
    if full_csv.is_file():
        with full_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                status = (row.get("Status") or "").strip()
                if status == "dock_failed":
                    continue
                aff_s = (row.get("Tier2_Affinity_Mean") or row.get("Tier1_Affinity") or "").strip()
                if not aff_s:
                    continue
                try:
                    aff = float(aff_s)
                except ValueError:
                    continue
                if not math.isfinite(aff) or aff >= 0.0:
                    continue
                lid = str((row.get("Ligand_ID") or "").strip()).lstrip("'")
                key = _key_of(row)
                if key in records or lid in seen_lids:
                    continue
                seen_lids.add(lid)
                records[key] = {
                    "ligand_key": key,
                    "ligand_id": lid,
                    "ligand_name": str((row.get("Ligand_Name") or lid).strip()).lstrip("'"),
                    "inchikey": str((row.get("InChIKey") or "").strip()).lstrip("'"),
                    "affinity": aff,
                    "smiles": str((row.get("SMILES") or "").strip()).lstrip("'"),
                    "pose_path": None,
                }
    return records


def _resolve_ensemble_receptor(
    idx: int,
    label: str,
    raw_path: Path,
    mapped_box: Box,
    rec_root: Path,
    *,
    keep_waters: str,
    keep_metals: str,
    water_max_bfactor: float,
    water_min_hbonds: int,
) -> tuple[str, Path, Path | None, list[str]]:
    """Return ``(receptor_id, pdbqt_path, protein_pdb_or_none, kept_waters)``."""
    p = Path(raw_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"受体文件不存在 ({label}): {p}")
    if p.suffix.lower() == ".pdbqt":
        sib_pdb: Path | None = None
        for name in ("receptor_protein.pdb", "receptor_clean.pdb", "original.pdb"):
            cand = p.parent / name
            if cand.is_file():
                sib_pdb = cand
                break
        return f"ens_{_safe_slug(label)}", p, sib_pdb, []

    rec_dir = rec_root / f"{idx:02d}_{_safe_slug(label)}"
    rec = prepare_receptor(
        p.read_bytes(),
        p.name,
        rec_dir,
        box=mapped_box,
        keep_metals=keep_metals,
        keep_waters=keep_waters,
        water_max_bfactor=water_max_bfactor,
        water_min_hbonds=water_min_hbonds,
    )
    prot_pdb = Path(rec.pdbqt_path).parent / "receptor_protein.pdb"
    return (
        rec.id,
        Path(rec.pdbqt_path),
        (prot_pdb if prot_pdb.is_file() else None),
        list(rec.kept_waters),
    )


def run_ensemble_screen(
    *,
    receptors: list[tuple[str, Path]],
    library_path: Path,
    ref_box: Box,
    out_dir: Path,
    mode: str = "screen",
    weights: list[float] | None = None,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
    align_receptors: bool = True,
    keep_waters: str = "none",
    keep_metals: str = "none",
    water_max_bfactor: float = DEFAULT_WATER_MAX_BFACTOR,
    water_min_hbonds: int = DEFAULT_WATER_MIN_HBONDS,
    engine: DockEngine | str = "vina",
    seed: int | None = None,
    tcm_mode: bool = True,
    tiered: bool = False,
    cpu: int = 4,
    cpu_per_job: int = 2,
    prep_workers: int = 1,
    physiological_ph: float | None = DEFAULT_PHYSIOLOGICAL_PH,
    posecheck_gate: str = "warn",
    resume: bool = False,
    # AL-specific knobs (used when mode == "al-screen")
    init_batch_size: int = 20,
    batch_per_round: int = 20,
    max_rounds: int = 3,
    acquisition: str = DEFAULT_ACQUISITION,
    target: str = DEFAULT_TARGET,
    surrogate_model: str = DEFAULT_SURROGATE,
    kappa: float = 1.5,
    plateau_patience: int = 2,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run one-command multi-conformation ensemble screening with Boltzmann fusion."""
    if len(receptors) < 2:
        raise ValueError("ensemble-screen 至少需要 2 个受体构象 (-r LABEL=PATH)")
    labels = [str(lbl).strip() for lbl, _p in receptors]
    if any(not lbl for lbl in labels):
        raise ValueError("每个受体构象都必须提供非空标签 (LABEL=PATH)")
    if len(set(labels)) != len(labels):
        raise ValueError(f"受体构象标签必须唯一，收到: {labels}")

    mode_norm = str(mode or "screen").strip().lower()
    if mode_norm not in ENSEMBLE_MODES:
        raise ValueError(f"mode 必须为 {ENSEMBLE_MODES} 之一，收到 {mode!r}")

    norm_weights = _normalize_weights(len(receptors), weights)
    if float(temperature_k) <= 0.0 or not math.isfinite(float(temperature_k)):
        raise ValueError(f"temperature_k 必须为正有限数，收到 {temperature_k!r}")

    lib_path = Path(library_path).expanduser().resolve()
    if not lib_path.is_file():
        raise FileNotFoundError(f"配体库文件不存在: {lib_path}")

    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0_global = time.time()

    explicit_seed = seed is not None
    prev_seed: int | None = None
    prev_manifest_path = out_dir / "ensemble_manifest.json"
    if resume and seed is None and prev_manifest_path.is_file():
        try:
            raw_prev = json.loads(prev_manifest_path.read_text(encoding="utf-8"))
            if isinstance(raw_prev, dict) and raw_prev.get("seed") is not None:
                prev_seed = int(raw_prev["seed"])
        except Exception:
            prev_seed = None
    effective_seed = (
        int(seed)
        if seed is not None
        else (prev_seed if prev_seed is not None else generate_seed())
    )
    ensemble_tier2_seeds = derive_tier2_seeds(effective_seed, explicit=explicit_seed)

    resolved_eng = get_engine(engine) if isinstance(engine, str) else engine
    if resolved_eng is None:
        resolved_eng = get_engine("vina")
    assert resolved_eng is not None

    rec_root = out_dir / "receptors"
    conf_root = out_dir / "conformations"
    best_poses_dir = out_dir / "best_poses"
    rec_root.mkdir(parents=True, exist_ok=True)
    conf_root.mkdir(parents=True, exist_ok=True)
    best_poses_dir.mkdir(parents=True, exist_ok=True)

    # 1. Prepare shared ligand library once in `screen` mode (saves (M-1)/M 3D prep!)
    shared_lib: PreparedLibrary | None = None
    shared_lig_map: dict[str, PreparedLigand] = {}
    if mode_norm == "screen":
        shared_settings = get_settings().model_copy(update={"data_dir": out_dir / "shared_library"})
        shared_reg = PrepareRegistry(shared_settings)
        shared_lib = prepare_library(
            content=lib_path.read_bytes(),
            filename=lib_path.name,
            registry=shared_reg,
            tcm_mode=tcm_mode,
            prep_workers=max(1, int(prep_workers)),
            physiological_ph=physiological_ph,
        )
        shared_lig_map = {
            lid: shared_reg.ligands[lid]
            for lid in shared_lib.ligand_ids
            if lid in shared_reg.ligands
        }

    _ref_label, ref_raw_path = receptors[0]
    ref_raw_resolved = Path(ref_raw_path).expanduser().resolve()
    conf_meta_list: list[dict[str, Any]] = []
    per_conf_records: dict[str, dict[str, dict[str, Any]]] = {}
    cross_val_tables = []

    # 2. Align boxes, prepare receptors, and run screening per conformation
    for idx, ((label, raw_path), weight) in enumerate(zip(receptors, norm_weights, strict=True)):
        raw_p = Path(raw_path).expanduser().resolve()
        if idx == 0 or not align_receptors:
            map_info: dict[str, Any] = {
                "box": Box(center=tuple(ref_box.center), size=tuple(ref_box.size)),
                "alignment_mode": "reference" if idx == 0 else "unaligned_fixed_box",
                "matched_ca_count": 0,
                "ca_rmsd_a": 0.0 if idx == 0 else None,
            }
        else:
            map_info = map_box_between_receptors(ref_raw_resolved, raw_p, ref_box)

        mapped_box: Box = map_info["box"]
        rec_id, rec_pdbqt, prot_pdb, kept_waters = _resolve_ensemble_receptor(
            idx,
            label,
            raw_p,
            mapped_box,
            rec_root,
            keep_waters=keep_waters,
            keep_metals=keep_metals,
            water_max_bfactor=water_max_bfactor,
            water_min_hbonds=water_min_hbonds,
        )

        conf_dir = conf_root / _safe_slug(label)
        t_conf = time.time()
        if mode_norm == "screen":
            assert shared_lib is not None
            cfg = ScreeningConfig(
                receptor_id=rec_id,
                library_id=f"{shared_lib.id}_{_safe_slug(label)}",
                box=mapped_box,
                tcm_mode=tcm_mode,
                tcm_deglycosylation=False,  # already derived in shared_lib
                enable_tiered_funnel=bool(tiered),
                tier1_keep_ratio=0.50 if tiered else 1.0,
                tier2_keep_ratio=0.50 if tiered else 1.0,
                tier1_seed=effective_seed,
                tier2_seeds=list(ensemble_tier2_seeds),
                enable_plip_tier3=False,
                enable_gnina_rescore=False,
                posecheck_gate=posecheck_gate,
                scratch_policy="compact",
                engine=resolved_eng.manifest.name,
                cpu=cpu,
            )
            runner = ScreeningRunner(
                config=cfg,
                receptor_pdbqt=rec_pdbqt,
                protein_pdb=prot_pdb,
                ligands=shared_lig_map,
                out_dir=conf_dir,
                engine=resolved_eng,
                cpu_per_job=cpu_per_job,
                resume=bool(resume),
            )
            runner.run()
        else:
            run_active_learning_screen(
                receptor_pdbqt=rec_pdbqt,
                protein_pdb=prot_pdb,
                receptor_id=rec_id,
                library_path=lib_path,
                box=mapped_box,
                out_dir=conf_dir,
                engine=resolved_eng,
                init_batch_size=init_batch_size,
                batch_per_round=batch_per_round,
                max_rounds=max_rounds,
                acquisition=acquisition,
                target=target,
                surrogate_model=surrogate_model,
                kappa=kappa,
                seed=effective_seed,
                tcm_mode=tcm_mode,
                tiered_per_round=bool(tiered),
                cpu=cpu,
                cpu_per_job=cpu_per_job,
                prep_workers=prep_workers,
                physiological_ph=physiological_ph,
                posecheck_gate=posecheck_gate,
                plateau_patience=plateau_patience,
                resume=bool(resume),
            )

        recs = _load_conformation_scores(conf_dir)
        per_conf_records[label] = recs
        if (conf_dir / "screening_results.csv").is_file():
            try:
                rt = load_run_table(label, conf_dir / "screening_results.csv")
                if rt.rows:
                    cross_val_tables.append(rt)
            except Exception as exc:
                log.warning("Cross-validation skipped for %s: %s", label, exc)

        c_meta = {
            "label": label,
            "input_path": str(raw_p),
            "run_dir": str(conf_dir),
            "weight": round(weight, 6),
            "box_center": list(mapped_box.center),
            "box_size": list(mapped_box.size),
            "alignment_mode": map_info["alignment_mode"],
            "matched_ca_count": map_info["matched_ca_count"],
            "ca_rmsd_a": map_info["ca_rmsd_a"],
            "n_kept_waters": len(kept_waters),
            "kept_waters": kept_waters,
            "n_scored_ligands": len(recs),
            "elapsed_sec": round(time.time() - t_conf, 2),
        }
        conf_meta_list.append(c_meta)
        if progress_callback is not None:
            progress_callback(c_meta)

    # 3. Boltzmann thermodynamic fusion across all conformations
    all_keys: list[str] = []
    seen_keys: set[str] = set()
    for lbl in labels:
        for k in per_conf_records[lbl]:
            if k not in seen_keys:
                seen_keys.add(k)
                all_keys.append(k)

    fused_entries: list[dict[str, Any]] = []
    for key in all_keys:
        aff_by_conf: dict[str, float | None] = {}
        weighted_pairs: list[tuple[float, float]] = []
        hit_affs: list[float] = []
        best_conf = ""
        best_dg: float | None = None
        best_rec: dict[str, Any] | None = None

        for lbl, w in zip(labels, norm_weights, strict=True):
            rec = per_conf_records[lbl].get(key)
            if rec is None:
                aff_by_conf[lbl] = None
                continue
            dg = float(rec["affinity"])
            aff_by_conf[lbl] = dg
            weighted_pairs.append((dg, w))
            hit_affs.append(dg)
            if best_dg is None or dg < best_dg:
                best_dg = dg
                best_conf = lbl
                best_rec = rec

        if not hit_affs or best_rec is None or best_dg is None:
            continue

        boltz_dg = compute_boltzmann_dg(weighted_pairs, temperature_k=temperature_k)
        mean_dg = sum(hit_affs) / len(hit_affs)
        spread = (max(hit_affs) - min(hit_affs)) if len(hit_affs) >= 2 else None
        sel_cls = classify_selectivity(len(hit_affs), len(labels), spread)

        best_pose_rel = ""
        src_pose = best_rec.get("pose_path")
        if src_pose is not None and Path(src_pose).is_file():
            ext = Path(src_pose).suffix or ".sdf"
            dest_name = f"pose_{_safe_slug(best_rec['ligand_id'])}_{_safe_slug(best_conf)}{ext}"
            dest_pose = best_poses_dir / dest_name
            shutil.copyfile(src_pose, dest_pose)
            best_pose_rel = f"best_poses/{dest_name}"

        fused_entries.append(
            {
                "ligand_key": key,
                "ligand_id": best_rec["ligand_id"],
                "ligand_name": best_rec["ligand_name"],
                "inchikey": best_rec["inchikey"],
                "boltzmann_dg": boltz_dg,
                "best_dg": round(best_dg, 3),
                "mean_dg": round(mean_dg, 3),
                "spread": round(spread, 3) if spread is not None else None,
                "best_conf": best_conf,
                "n_hit": len(hit_affs),
                "n_total": len(labels),
                "hit_rate": round(len(hit_affs) / float(len(labels)), 4),
                "selectivity_class": sel_cls,
                "best_pose_path": best_pose_rel,
                "smiles": best_rec["smiles"],
                "aff_by_conf": aff_by_conf,
            }
        )

    fused_entries.sort(key=lambda e: (e["boltzmann_dg"], e["best_dg"], e["ligand_key"]))

    headers = list(ENSEMBLE_CSV_COLUMNS) + [f"Affinity_{_safe_slug(lbl)}" for lbl in labels]
    csv_rows: list[list[Any]] = []
    for rank_idx, item in enumerate(fused_entries, start=1):
        base_row = [
            str(rank_idx),
            _csv_safe(item["ligand_key"]),
            _csv_safe(item["ligand_id"]),
            _csv_safe(item["ligand_name"]),
            _csv_safe(item["inchikey"]),
            _fmt_num(item["boltzmann_dg"], 4),
            _fmt_num(item["best_dg"], 3),
            _fmt_num(item["mean_dg"], 3),
            _fmt_num(item["spread"], 3),
            _csv_safe(item["best_conf"]),
            str(item["n_hit"]),
            str(item["n_total"]),
            _fmt_num(item["hit_rate"], 4),
            _csv_safe(item["selectivity_class"]),
            _csv_safe(item["best_pose_path"]),
            _csv_safe(item["smiles"]),
        ]
        for lbl in labels:
            base_row.append(_fmt_num(item["aff_by_conf"].get(lbl), 3))
        csv_rows.append(base_row)

    ensemble_csv_path = _write_bom_csv(out_dir / "ensemble_results.csv", headers, csv_rows)

    cv_csv_path: Path | None = None
    cv_summary: dict[str, Any] | None = None
    if len(cross_val_tables) >= 2:
        matrix, cv_summary = build_cross_matrix(cross_val_tables, top_n=10, max_affinity_spread=1.0)
        cv_csv_path, _cv_json_path = write_cross_matrix(matrix, cv_summary, out_dir)

    selectivity_counts: dict[str, int] = {}
    for item in fused_entries:
        cls = item["selectivity_class"]
        selectivity_counts[cls] = selectivity_counts.get(cls, 0) + 1

    manifest = {
        "schema_version": "1.0.0",
        "mode": mode_norm,
        "out_dir": str(out_dir),
        "engine": resolved_eng.manifest.name,
        "seed": effective_seed,
        "temperature_k": float(temperature_k),
        "keep_waters": keep_waters,
        "keep_metals": keep_metals,
        "align_receptors": bool(align_receptors),
        "shared_library_id": shared_lib.id if shared_lib is not None else None,
        "n_conformations": len(receptors),
        "n_fused_ligands": len(fused_entries),
        "selectivity_counts": selectivity_counts,
        "conformations": conf_meta_list,
        "cross_validation_summary": cv_summary,
        "elapsed_seconds": round(time.time() - t0_global, 2),
        "artifacts": {
            "ensemble_results_csv": ensemble_csv_path.name,
            "best_poses_dir": "best_poses",
            "cross_validation_matrix_csv": cv_csv_path.name if cv_csv_path else None,
            "conformations_dir": "conformations",
        },
        "top_candidates_preview": [
            {
                "rank": idx,
                "ligand_key": item["ligand_key"],
                "ligand_id": item["ligand_id"],
                "ligand_name": item["ligand_name"],
                "boltzmann_dg_kcal_mol": item["boltzmann_dg"],
                "best_dg_kcal_mol": item["best_dg"],
                "best_conformation": item["best_conf"],
                "selectivity_class": item["selectivity_class"],
            }
            for idx, item in enumerate(fused_entries[:10], start=1)
        ],
    }
    (out_dir / "ensemble_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest
