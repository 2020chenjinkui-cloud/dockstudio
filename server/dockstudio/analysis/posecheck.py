"""Pose quality checks: PoseBusters when available, builtin geometry fallback."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from rdkit import Chem

from ..degradation import LEDGER
from ..logging import get_logger
from ..models import Box, PoseCheck, PoseCheckIssue

log = get_logger("analysis.posecheck")

_CLASH_DIST = 1.6  # Å: non-bonded heavy-atom pairs closer than this collide
_OUT_OF_BOX_MARGIN = 6.0  # Å beyond the box centroid counts as a warning

_RULE_LABELS = {
    "clash": "存在原子碰撞（非键原子对距离过近）",
    "bond_length": "存在异常键长",
    "aromatic_planarity": "芳香环非平面性几何畸变",
    "out_of_box": "位姿质心超出对接盒过多",
}

_GEOMETRY_DEFECT_PREFIXES: tuple[str, ...] = (
    "posecheck_bond_length",
    "posecheck_bond_lengths",
    "posecheck_clash",
    "posecheck_internal_clash",
    "posecheck_aromatic_planarity",
    "posecheck_flatness",
    "posecheck_unmeasurable",
)


def geometry_defect_gate_status(alerts: list[str] | None) -> Literal["PASS", "FAIL"]:
    """Hard geometry defect gate verdict (P1.5 §9.2.2): PASS or FAIL."""
    for alert in alerts or ():
        lower = str(alert or "").strip().lower()
        if any(lower.startswith(prefix) for prefix in _GEOMETRY_DEFECT_PREFIXES):
            return "FAIL"
    return "PASS"


def _load_pose(pose_sdf: Path) -> Chem.Mol:
    mol = Chem.MolFromMolBlock(pose_sdf.read_text(encoding="utf-8"), sanitize=False, removeHs=False)
    if mol is None:
        raise ValueError(f"RDKit could not read pose {pose_sdf}")
    return mol


# ---------------------------------------------------------------------------
# PoseBusters route
# ---------------------------------------------------------------------------


def _posebusters_available() -> bool:
    try:
        import posebusters  # noqa: F401
    except Exception:  # 降级兜底  # ImportError, or OSError on non-ASCII rdkit paths
        return False
    return True


_POSEBUSTERS_MIN_RULES_DOCK = 18
_POSEBUSTERS_MIN_RULES_MOL = 10


def extract_posebusters_checks(
    values: dict[str, object] | Any,
    *,
    expected_min: int = _POSEBUSTERS_MIN_RULES_DOCK,
) -> dict[str, bool]:
    """Validate PoseBusters boolean outputs strictly.

    Rejects string booleans (e.g. ``"False"``), ``None``/``NaN`` entries, and
    incomplete rule sets so an interrupted or non-applicable PoseBusters run
    cannot silently masquerade as a full pass.
    """
    items = values.items() if hasattr(values, "items") else list(values)
    checks: dict[str, bool] = {}
    missing_or_nan: list[str] = []
    bad_str: list[str] = []
    for k, v in items:
        key = str(k)
        if key.lower().startswith("rmsd"):
            continue
        if isinstance(v, (bool, np.bool_)):
            checks[key] = bool(v)
        elif isinstance(v, str) and v.strip().lower() in ("true", "false"):
            bad_str.append(f"{key}={v!r}")
        elif v is None or (isinstance(v, float) and math.isnan(v)):
            missing_or_nan.append(key)
        else:
            bad_str.append(f"{key}={v!r}")
    if bad_str:
        raise ValueError(
            f"PoseBusters 返回非法非布尔检查值（拒绝按真值解析）：{', '.join(bad_str[:6])}"
        )
    if missing_or_nan:
        raise ValueError(
            f"PoseBusters 存在未完成/NaN 的必需检查项：{', '.join(missing_or_nan[:6])}"
        )
    if len(checks) < expected_min:
        raise ValueError(
            f"PoseBusters 返回的有效布尔检查项不完整（有效 {len(checks)} 项，预期至少 {expected_min} 项）"
        )
    return checks


def _run_posebusters(pose_sdf: Path, pose_index: int, protein_pdb: Path | None = None) -> PoseCheck:
    from posebusters import PoseBusters

    # "redock" requires a crystal reference (mol_true); for a docked pose against
    # a receptor, "dock" is the correct PoseBusters mode.  Without a protein use
    # the molecule-only mode.
    buster = PoseBusters(config="dock" if protein_pdb is not None else "mol")
    # Pass in-memory Mol objects, not paths: RDKit's file suppliers cannot open
    # non-ASCII Windows paths (e.g. C:\Users\灰灰\...), which is common on the
    # target platform.  Parsing from text works regardless of the path encoding.
    pred = Chem.MolFromMolBlock(
        pose_sdf.read_text(encoding="utf-8", errors="replace"),
        sanitize=True,
        removeHs=False,
    )
    if pred is None:
        raise ValueError(f"RDKit could not read pose for PoseBusters: {pose_sdf.name}")
    cond = None
    if protein_pdb is not None and protein_pdb.is_file():
        cond = Chem.MolFromPDBBlock(
            protein_pdb.read_text(encoding="utf-8", errors="replace"),
            sanitize=False,
            removeHs=False,
        )
    # Passing the receptor enables the protein-ligand checks (clashes, volume
    # overlap); without it PoseBusters only validates ligand-internal geometry.
    if cond is not None:
        df = buster.bust(pred, mol_cond=cond)
    else:
        df = buster.bust(pred)
    issues: list[PoseCheckIssue] = []
    ok = True
    if df is None or len(df) == 0 or not len(df.columns):
        raise ValueError("PoseBusters 返回空结果表")
    expected_min = (
        _POSEBUSTERS_MIN_RULES_DOCK if cond is not None else _POSEBUSTERS_MIN_RULES_MOL
    )
    checks = extract_posebusters_checks(df.iloc[0], expected_min=expected_min)
    for rule, passed in checks.items():
        if not passed:
            ok = False
            issues.append(
                PoseCheckIssue(
                    rule=rule,
                    severity="error",
                    message=f"PoseBusters 规则 {rule} 未通过：姿态几何异常，建议检查该姿态。",
                )
            )
    return PoseCheck(pose_index=pose_index, ok=ok, source="posebusters", issues=issues)


# ---------------------------------------------------------------------------
# Builtin fallback
# ---------------------------------------------------------------------------


def _check_clashes(mol: Chem.Mol) -> list[PoseCheckIssue]:
    issues: list[PoseCheckIssue] = []
    conf = mol.GetConformer()
    bonded = {
        (min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        for b in mol.GetBonds()
    }
    # 1,3 (geminal) pairs share a neighbor and sit at ~2.2-2.5 Å legitimately,
    # so they get a relaxed threshold instead of being skipped entirely.
    neighbors: dict[int, set[int]] = {}
    for bond in mol.GetBonds():
        neighbors.setdefault(bond.GetBeginAtomIdx(), set()).add(bond.GetEndAtomIdx())
        neighbors.setdefault(bond.GetEndAtomIdx(), set()).add(bond.GetBeginAtomIdx())
    geminal = set()
    for nbs in neighbors.values():
        for a in nbs:
            for b in nbs:
                if a < b:
                    geminal.add((a, b))
    heavy = [i for i in range(mol.GetNumAtoms()) if mol.GetAtomWithIdx(i).GetSymbol() != "H"]
    pos = [conf.GetAtomPosition(i) for i in range(mol.GetNumAtoms())]
    min_d = math.inf
    clash_pair: tuple[int, int] | None = None
    geminal_threshold = 1.9  # Å: geminal pairs are fine above this
    for a, i in enumerate(heavy):
        for j in heavy[a + 1 :]:
            if (i, j) in bonded:
                continue
            threshold = geminal_threshold if (i, j) in geminal else _CLASH_DIST
            d = math.dist((pos[i].x, pos[i].y, pos[i].z), (pos[j].x, pos[j].y, pos[j].z))
            if d < threshold and d < min_d:
                min_d = d
                clash_pair = (i, j)
    if clash_pair is not None:
        issues.append(
            PoseCheckIssue(
                rule="clash",
                severity="error",
                message=(
                    f"检测到原子碰撞：非键原子 {clash_pair[0]}-{clash_pair[1]} "
                    f"距离仅 {min_d:.2f} Å（<{_CLASH_DIST} Å）。"
                ),
            )
        )
    return issues


def _check_bond_lengths(mol: Chem.Mol) -> list[PoseCheckIssue]:
    issues: list[PoseCheckIssue] = []
    conf = mol.GetConformer()
    crazy: list[tuple[int, int, float]] = []
    # generous sanity band per bond type; only flags physically impossible geometry
    bounds = {1: (0.6, 1.9), 2: (1.0, 1.6), 3: (0.9, 1.4), 12: (1.2, 1.7)}
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        a, b = mol.GetAtomWithIdx(i), mol.GetAtomWithIdx(j)
        if a.GetSymbol() == "H" or b.GetSymbol() == "H":
            continue
        pi = conf.GetAtomPosition(i)
        pj = conf.GetAtomPosition(j)
        d = math.dist((pi.x, pi.y, pi.z), (pj.x, pj.y, pj.z))
        lo, hi = bounds.get(int(bond.GetBondType()), (0.6, 2.2))
        if not (lo <= d <= hi):
            crazy.append((i, j, d))
    if crazy:
        i, j, d = crazy[0]
        issues.append(
            PoseCheckIssue(
                rule="bond_length",
                severity="error",
                message=f"键长异常：原子 {i}-{j} 距离 {d:.2f} Å，超出合理范围。",
            )
        )
    return issues


def _check_aromatic_planarity(mol: Chem.Mol, max_dev: float = 0.15) -> list[PoseCheckIssue]:
    """Check that 5- and 6-membered aromatic rings remain planar within ``max_dev`` Å."""
    if mol.GetNumConformers() == 0:
        return []
    try:
        mol_copy = Chem.Mol(mol)
        mol_copy.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(mol_copy)
        Chem.SetAromaticity(mol_copy)
        rings = mol_copy.GetRingInfo().AtomRings()
    except Exception:
        return []
    conf = mol.GetConformer()
    worst_dev = 0.0
    worst_ring: tuple[int, ...] | None = None
    for ring in rings:
        if len(ring) not in (5, 6):
            continue
        if not all(mol_copy.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring):
            continue
        coords = np.array(
            [
                [
                    conf.GetAtomPosition(idx).x,
                    conf.GetAtomPosition(idx).y,
                    conf.GetAtomPosition(idx).z,
                ]
                for idx in ring
            ],
            dtype=float,
        )
        centroid = coords.mean(axis=0)
        centered = coords - centroid
        try:
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
        except Exception:
            continue
        normal = vh[-1]
        devs = np.abs(centered @ normal)
        dev = float(np.max(devs))
        if dev > max_dev and dev > worst_dev:
            worst_dev = dev
            worst_ring = ring
    if worst_ring is not None:
        return [
            PoseCheckIssue(
                rule="aromatic_planarity",
                severity="error",
                message=(
                    f"芳香环非平面畸变：环原子 {list(worst_ring)} 最大偏离平面 "
                    f"{worst_dev:.3f} Å（> {max_dev:.2f} Å）。"
                ),
            )
        ]
    return []


def _check_out_of_box(mol: Chem.Mol, box: Box | None) -> list[PoseCheckIssue]:
    if box is None:
        return []
    conf = mol.GetConformer()
    heavy = [i for i in range(mol.GetNumAtoms()) if mol.GetAtomWithIdx(i).GetSymbol() != "H"]
    xs = [conf.GetAtomPosition(i) for i in heavy]
    cx = sum(p.x for p in xs) / len(xs)
    cy = sum(p.y for p in xs) / len(xs)
    cz = sum(p.z for p in xs) / len(xs)
    half = tuple(s / 2.0 + _OUT_OF_BOX_MARGIN for s in box.size)
    deltas = (
        abs(cx - box.center[0]),
        abs(cy - box.center[1]),
        abs(cz - box.center[2]),
    )
    if any(d > h for d, h in zip(deltas, half)):
        return [
            PoseCheckIssue(
                rule="out_of_box",
                severity="warning",
                message="位姿质心超出对接盒边界 6 Å 以上，可能采样不足或盒子偏移。",
            )
        ]
    return []


def check_pose(
    pose_sdf: Path,
    box: Box | None = None,
    use_posebusters: bool = True,
    pose_index: int | None = None,
    protein_pdb: Path | None = None,
) -> PoseCheck:
    """Run pose quality checks. Tries PoseBusters; falls back to builtin checks."""
    idx = pose_index
    if idx is None:
        stem = pose_sdf.stem
        idx = (
            int(stem.rsplit("_", 1)[-1]) if "_" in stem and stem.rsplit("_", 1)[-1].isdigit() else 1
        )
    degraded_reason: str | None = None
    if use_posebusters and _posebusters_available():
        try:
            return _run_posebusters(pose_sdf, idx, protein_pdb=protein_pdb)
        except Exception as exc:  # 降级兜底
            # Never let this be silent: "PoseBusters passed" and "PoseBusters crashed
            # so we ran 3 hand-rolled rules" are different claims, and the UI/report
            # must not present the second as the first.
            degraded_reason = f"PoseBusters 执行失败，已降级为内置几何检查（仅 3 条规则）: {exc}"
            log.warning("PoseBusters failed, falling back to builtin: %s", exc)
            LEDGER.record(
                "POSE_CHECK",
                f"PoseBusters 失败，仅跑内置 3 条规则: {exc}",
                origin="analysis.posecheck.check_pose",
            )
    mol = _load_pose(pose_sdf)
    issues = (
        _check_clashes(mol)
        + _check_bond_lengths(mol)
        + _check_aromatic_planarity(mol)
        + _check_out_of_box(mol, box)
    )
    ok = not any(i.severity == "error" for i in issues)
    if degraded_reason is not None:
        issues = [
            *issues,
            PoseCheckIssue(
                rule="posebusters_unavailable",
                severity="warning",
                message=degraded_reason,
            ),
        ]
    return PoseCheck(
        pose_index=idx, ok=ok, source="builtin", issues=issues, degraded_reason=degraded_reason
    )
