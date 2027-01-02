"""Fast preflight screening estimator (`dockstudio estimate` / `dockstudio_estimate`).

Performs lightweight 2D-only chemical library profiling, receptor readiness checks,
engine availability probing, and compute/disk/workflow recommendations BEFORE launching
expensive 3D conformer generation or GPU/CPU docking runs.
"""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from ..engines import available_engines
from .receptor_profile import profile_receptor

# Ring oxygen with >= 2 ring/exocyclic hydroxyl substituents (fast 2D glycoside proxy)
_SUGAR_SMARTS = Chem.MolFromSmarts("[#6]1[#6]([OX2H])[#6]([OX2H])[#6][#6][O]1")
_FURANOSE_SMARTS = Chem.MolFromSmarts("[#6]1[#6]([OX2H])[#6]([OX2H])[#6][O]1")


def _quantiles(values: list[float]) -> dict[str, float] | None:
    clean = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not clean:
        return None
    n = len(clean)

    def _pick(q: float) -> float:
        idx = min(n - 1, max(0, round(q * (n - 1))))
        return round(clean[idx], 2)

    return {
        "count": n,
        "min": round(clean[0], 2),
        "p10": _pick(0.10),
        "p50": _pick(0.50),
        "p90": _pick(0.90),
        "max": round(clean[-1], 2),
    }


def _iter_library_records(path: Path) -> tuple[str, list[tuple[str, str | None]]]:
    """Read raw molecule records (smiles_or_molblock, name) from .smi / .csv / .tsv / .sdf."""
    suffix = path.suffix.lower()
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    records: list[tuple[str, str | None]] = []

    if suffix in (".sdf", ".mol"):
        for block in raw.split("$$$$"):
            b = block.strip()
            if not b:
                continue
            name = b.splitlines()[0].strip() or None
            records.append((b + "\n$$$$\n", name))
        return "sdf", records

    if suffix in (".csv", ".tsv"):
        delim = "\t" if suffix == ".tsv" else ","
        reader = csv.DictReader(io.StringIO(raw), delimiter=delim)
        if not reader.fieldnames:
            return suffix.lstrip("."), []
        smi_col = next(
            (c for c in reader.fieldnames if c and c.strip().lower() in ("smiles", "smi", "canonical_smiles")),
            None,
        )
        if smi_col is None:
            return suffix.lstrip("."), []
        name_col = next(
            (c for c in reader.fieldnames if c and c.strip().lower() in ("name", "id", "ligand_id", "title", "compound")),
            None,
        )
        for row in reader:
            smi = (row.get(smi_col) or "").strip()
            if not smi:
                continue
            name = (row.get(name_col) or "").strip() or None if name_col else None
            records.append((smi, name))
        return suffix.lstrip("."), records

    # Default: SMILES file (.smi / .txt / etc.)
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(None, 1)
        if parts[0].lower() in ("smiles", "smi") and len(records) == 0:
            continue
        records.append((parts[0], parts[1].strip() or None if len(parts) > 1 else None))
    return "smi", records


def _parse_box_size(box_size: tuple[float, float, float] | str) -> tuple[float, float, float]:
    if isinstance(box_size, str):
        parts = [float(p.strip()) for p in box_size.split(",") if p.strip()]
        if len(parts) != 3:
            raise ValueError(f"box_size 需要 3 个数字 (sx,sy,sz)，收到 {box_size!r}")
        return (parts[0], parts[1], parts[2])
    return (float(box_size[0]), float(box_size[1]), float(box_size[2]))


def _inspect_receptor(receptor_path: Path) -> tuple[dict[str, Any], list[str], list[str]]:
    blockers: list[str] = []
    warnings: list[str] = []
    suffix = receptor_path.suffix.lower()

    if not receptor_path.is_file():
        return {"exists": False, "path": str(receptor_path)}, [f"受体文件不存在: {receptor_path}"], []

    info: dict[str, Any] = {
        "exists": True,
        "path": str(receptor_path),
        "format": suffix.lstrip(".") or "unknown",
        "size_bytes": receptor_path.stat().st_size,
    }
    if info["size_bytes"] == 0:
        blockers.append(f"受体文件为空: {receptor_path}")
        return info, blockers, warnings

    if suffix == ".pdbqt":
        n_atoms = 0
        n_hd = 0
        for line in receptor_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(("ATOM  ", "HETATM")):
                n_atoms += 1
                tok = line.strip().split()[-1].upper() if line.strip() else ""
                if tok == "HD":
                    n_hd += 1
        info["n_atoms"] = n_atoms
        info["n_polar_h_hd"] = n_hd
        if n_atoms == 0:
            blockers.append(f"PDBQT 受体不包含 ATOM/HETATM 记录: {receptor_path}")
        elif n_hd == 0:
            warnings.append("PDBQT 受体未检测到极性氢 (HD) 原子类型，建议重新运行 prep receptor")
        return info, blockers, warnings

    if suffix in (".pdb", ".ent"):
        try:
            prof = profile_receptor(receptor_path)
            metals = list(prof.get("metals") or [])
            crit_metals = [m for m in metals if m.get("severity") == "critical"]
            cov_hits = list(prof.get("covalent_cys_contacts") or [])
            pocket_breaks = list(prof.get("pocket_breaks") or [])
            pocket_mutations = list(prof.get("pocket_mutations") or [])
            pocket_plddt = prof.get("pocket_mean_plddt")
            info["profile_summary"] = {
                "header": prof.get("header"),
                "severity": prof.get("severity"),
                "n_metals": len(metals),
                "n_critical_metals": len(crit_metals),
                "n_covalent_hits": len(cov_hits),
                "n_links": int(prof.get("n_link_records") or 0),
                "n_ssbonds": int(prof.get("n_ssbond_records") or 0),
                "n_pocket_mutations": len(pocket_mutations),
                "n_pocket_breaks": len(pocket_breaks),
                "pocket_mean_plddt": pocket_plddt,
            }
            for w in prof.get("warnings") or []:
                warnings.append(str(w))
            if crit_metals:
                warnings.append(
                    f"检测到 {len(crit_metals)} 个关键催化/口袋金属离子，建议保留 (--keep-metals auto)"
                )
            if cov_hits and not any("COVALENT" in str(w).upper() for w in (prof.get("warnings") or [])):
                warnings.append(
                    f"检测到 {len(cov_hits)} 个潜在共价结合位点 (CYS-SG 近距接触)"
                )
            if (prof.get("header") or {}).get("is_predicted"):
                warnings.append("输入受体疑似预测结构 (AlphaFold/ESMFold)，请核查口袋区 pLDDT 置信度")
            warnings.append("原始 PDB 输入需在对接前执行受体预处理 (prep receptor)")
        except Exception as exc:
            warnings.append(f"受体结构体检异常 (不影响继续估算): {type(exc).__name__}: {exc}")
        return info, blockers, warnings

    if suffix in (".cif", ".mmcif"):
        warnings.append("mmCIF 受体建议先通过 dockstudio prep receptor 转换为标准 PDBQT")
        return info, blockers, warnings

    warnings.append(f"未识别的受体格式 {suffix!r}，预期 .pdb / .pdbqt / .cif")
    return info, blockers, warnings


def estimate_screening_plan(
    *,
    library_path: Path,
    receptor_path: Path | None = None,
    box_size: tuple[float, float, float] | str = (22.5, 22.5, 22.5),
    engine: str = "auto",
    tcm_mode: bool = True,
    cpu: int = 4,
    sample_limit: int = 2000,
) -> dict[str, Any]:
    """Produce a lightweight preflight screening plan, risk summary, and resource estimate."""
    lib_p = Path(library_path).expanduser().resolve()
    bx, by, bz = _parse_box_size(box_size)
    box_volume = round(bx * by * bz, 1)

    blockers: list[str] = []
    warnings: list[str] = []

    if bx <= 0 or by <= 0 or bz <= 0:
        blockers.append(f"搜索盒尺寸必须全部 > 0，收到 {(bx, by, bz)}")
    elif box_volume > 27000.0:
        warnings.append(
            f"搜索盒体积偏大 ({box_volume:.0f} Å³ > 27,000 Å³)，可能降低构象采样收敛率与速度"
        )

    lib_info: dict[str, Any] = {
        "exists": lib_p.is_file(),
        "path": str(lib_p),
        "format": lib_p.suffix.lstrip(".").lower() or "unknown",
        "n_total_records": 0,
        "n_sampled": 0,
        "n_valid_2d": 0,
        "n_invalid_2d": 0,
        "n_heavy_over_70": 0,
        "n_macrocycles_est": 0,
        "n_glycosides_est": 0,
        "n_chiral_unassigned_gt3": 0,
        "mw_quantiles": None,
        "rotatable_bonds_quantiles": None,
    }

    if not lib_p.is_file():
        blockers.append(f"化合物库文件不存在: {lib_p}")
    else:
        fmt, records = _iter_library_records(lib_p)
        lib_info["format"] = fmt
        lib_info["n_total_records"] = len(records)
        if not records:
            blockers.append(f"化合物库为空或未解析出有效 SMILES/SDF 记录: {lib_p}")
        else:
            sample = records[: max(1, int(sample_limit))]
            lib_info["n_sampled"] = len(sample)
            mws: list[float] = []
            rots: list[float] = []
            n_valid = 0
            n_invalid = 0
            n_heavy70 = 0
            n_macro = 0
            n_glyco = 0
            n_chiral_gt3 = 0

            for payload, _name in sample:
                mol = (
                    Chem.MolFromMolBlock(payload, sanitize=True, removeHs=True)
                    if fmt == "sdf"
                    else Chem.MolFromSmiles(payload)
                )
                if mol is None:
                    n_invalid += 1
                    continue
                n_valid += 1
                mws.append(float(Descriptors.MolWt(mol)))
                rots.append(float(rdMolDescriptors.CalcNumRotatableBonds(mol)))
                if mol.GetNumHeavyAtoms() > 70:
                    n_heavy70 += 1
                try:
                    ring_sizes = [len(r) for r in mol.GetRingInfo().AtomRings()]
                    if any(sz >= 12 for sz in ring_sizes):
                        n_macro += 1
                except Exception:
                    pass
                if (_SUGAR_SMARTS is not None and mol.HasSubstructMatch(_SUGAR_SMARTS)) or (
                    _FURANOSE_SMARTS is not None and mol.HasSubstructMatch(_FURANOSE_SMARTS)
                ):
                    n_glyco += 1
                try:
                    unassigned = sum(
                        1
                        for _idx, tag in Chem.FindMolChiralCenters(mol, includeUnassigned=True)
                        if tag == "?"
                    )
                    if unassigned > 3:
                        n_chiral_gt3 += 1
                except Exception:
                    pass

            lib_info.update(
                {
                    "n_valid_2d": n_valid,
                    "n_invalid_2d": n_invalid,
                    "n_heavy_over_70": n_heavy70,
                    "n_macrocycles_est": n_macro,
                    "n_glycosides_est": n_glyco,
                    "n_chiral_unassigned_gt3": n_chiral_gt3,
                    "mw_quantiles": _quantiles(mws),
                    "rotatable_bonds_quantiles": _quantiles(rots),
                }
            )
            if n_valid == 0:
                blockers.append("采样分子中无任何可通过 RDKit 2D 解析的有效结构")
            elif n_invalid > 0:
                warnings.append(f"采样 {len(sample)} 个条目中有 {n_invalid} 个无法通过 2D 结构解析")
            if n_macro > 0:
                warnings.append(
                    f"检测到约 {n_macro} 个大环分子 (环大小>=12)，建议保持 --macrocycle-mode auto-split"
                )
            if n_glyco > 0 and tcm_mode:
                warnings.append(
                    f"检测到约 {n_glyco} 个潜在糖苷分子，TCM 双轨模式将自动衍生苷元并增加约 20-80% 实际对接条目"
                )
            if n_chiral_gt3 > 0:
                warnings.append(
                    f"检测到 {n_chiral_gt3} 个分子含 >3 个未指定手性中心，可能被手性质控门禁过滤"
                )

    rec_info: dict[str, Any] | None = None
    if receptor_path is not None:
        rec_info, rec_blockers, rec_warnings = _inspect_receptor(
            Path(receptor_path).expanduser().resolve()
        )
        blockers.extend(rec_blockers)
        warnings.extend(rec_warnings)

    engines_available: dict[str, dict[str, Any]] = {}
    for eng in available_engines():
        ok, reason = eng.is_available()
        engines_available[eng.manifest.name] = {
            "available": ok,
            "requires_gpu": eng.manifest.requires_gpu,
            "reason": reason or "",
        }

    unidock_ok = bool((engines_available.get("unidock") or {}).get("available"))
    vina_ok = bool((engines_available.get("vina") or {}).get("available"))

    n_total = int(lib_info["n_total_records"])
    effective_pool = n_total
    if tcm_mode and lib_info["n_sampled"] > 0:
        glyco_frac = lib_info["n_glycosides_est"] / max(1, lib_info["n_sampled"])
        effective_pool = round(n_total * (1.0 + glyco_frac))

    if engine != "auto":
        rec_engine = engine
        if not (engines_available.get(engine) or {}).get("available"):
            warnings.append(f"显式请求的引擎 {engine!r} 当前不可用")
    elif unidock_ok and effective_pool >= 50:
        rec_engine = "unidock"
    elif vina_ok:
        rec_engine = "vina"
    else:
        rec_engine = "vina"
        blockers.append("当前环境未检测到可用 docking 引擎 (vina / unidock)")

    if effective_pool <= 10:
        rec_workflow = "dock"
        savings_pct = 0.0
    elif effective_pool <= 300:
        rec_workflow = "screen"
        savings_pct = 0.0
    else:
        rec_workflow = "al-screen"
        savings_pct = 75.0 if effective_pool >= 1000 else 55.0

    # Heuristic wall-clock runtime estimates (minutes)
    eff_cpu = max(1, int(cpu))
    prep_min = (effective_pool * 0.45) / min(eff_cpu, 8) / 60.0
    if rec_engine == "unidock":
        dock_per_lig_s = 0.25
        parallelism = 1.0
    elif rec_engine == "gnina":
        dock_per_lig_s = 2.0
        parallelism = 1.0
    else:
        dock_per_lig_s = 8.0
        parallelism = max(1.0, eff_cpu / 2.0)

    al_factor = (1.0 - savings_pct / 100.0) if rec_workflow == "al-screen" else 1.0
    dock_min_low = (effective_pool * al_factor * dock_per_lig_s * 0.6) / parallelism / 60.0
    dock_min_high = (effective_pool * al_factor * dock_per_lig_s * 1.8) / parallelism / 60.0
    runtime_min = round(max(0.1, prep_min * 0.6 + dock_min_low), 2)
    runtime_max = round(max(runtime_min + 0.2, prep_min * 1.5 + dock_min_high), 2)

    disk_compact_mb = round(max(2.0, effective_pool * 0.08 + 5.0), 1)
    disk_keep_mb = round(max(5.0, effective_pool * 0.35 + 10.0), 1)

    return {
        "ok": True,
        "ready": len(blockers) == 0,
        "library": lib_info,
        "receptor": rec_info,
        "box_size": [bx, by, bz],
        "box_volume_a3": box_volume,
        "effective_pool_estimate": effective_pool,
        "engines_available": engines_available,
        "recommended_engine": rec_engine,
        "recommended_workflow": rec_workflow,
        "estimated_al_compute_savings_pct": savings_pct,
        "estimated_runtime_minutes": {"min": runtime_min, "max": runtime_max},
        "estimated_disk_mb": {"compact": disk_compact_mb, "keep": disk_keep_mb},
        "blockers": blockers,
        "warnings": warnings,
    }
