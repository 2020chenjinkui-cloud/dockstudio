"""Protein-ligand interaction analysis: PLIP preferred, builtin geometry fallback."""

from __future__ import annotations

import json
import logging
import math
import platform
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# 导入顺序是刻意的：Linux 上 openbabel 的插件/符号解析与 rdkit 存在加载顺序约束，
# 必须 rdkit 先加载；isort 若重排会破坏该约束，故用 isort: off 固定本段顺序。
# isort: off
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize as _rdMolStandardize  # noqa: F401
from openbabel import pybel
# isort: on

from ..logging import get_logger
from ..models import Box, Interaction, PoseAnalysis

log = get_logger("analysis.interactions")


# ---------------------------------------------------------------------------
# PLIP (optional)
# ---------------------------------------------------------------------------


def _plip_available() -> bool:
    try:
        import plip  # noqa: F401
    except ImportError:
        return False
    return True


def plip_available() -> bool:
    """Public PLIP availability probe (P1-11 Tier-3 pass).

    Honours ``DOCKSTUDIO_NO_PLIP=1`` exactly like :func:`analyze_pose`, so a run
    that disables PLIP reports ``PLIP_UNAVAILABLE`` instead of pretending the
    pass ran.  Import failures (missing wheel / broken ABI) return ``False``.
    """
    import os

    if os.environ.get("DOCKSTUDIO_NO_PLIP") == "1":
        return False
    try:
        return _plip_available()
    except Exception:  # 降级兜底 - a broken install must degrade, not crash the run
        return False


def analyze_pose_interactions_only(
    protein_pdb: Path,
    pose_sdf: Path,
    work_dir: Path,
    use_plip: bool = True,
) -> PoseAnalysis:
    """Interaction-only analysis (no PoseCheck) for the P1-11 Tier-3 pass.

    Same PLIP-first / builtin-fallback contract as :func:`analyze_pose`, but the
    caller (``ScreeningRunner._analyse_tier3_interactions``) has already run the
    PoseCheck geometry gate on this exact pose, so paying for it twice would
    double the per-candidate cost for no information.
    """
    return analyze_pose(
        protein_pdb,
        pose_sdf,
        work_dir,
        use_plip=use_plip,
        run_pose_check=False,
    )


def _patch_openbabel_for_plip() -> None:
    """openbabel-wheel ships without the inchikey format; PLIP calls it
    unconditionally. Swallow that one ValueError."""
    orig = pybel.Molecule.write

    def write(self, format="smi", filename=None, overwrite=False, opt=None):
        try:
            return orig(self, format, filename, overwrite, opt)
        except ValueError as exc:
            if "inchikey" in str(exc):
                return ""
            raise

    pybel.Molecule.write = write


def _build_complex_pdb(protein_pdb: Path, pose_sdf: Path, out_path: Path) -> None:
    """Concatenate protein PDB + pose (as LIG HETATM) into one PLIP-readable PDB."""
    mol = Chem.MolFromMolBlock(pose_sdf.read_text(encoding="utf-8"), sanitize=False, removeHs=False)
    if mol is None:
        raise ValueError(f"RDKit could not read pose file {pose_sdf}")
    block = Chem.MolToPDBBlock(mol)
    lig_lines = [
        line[:17] + "LIG" + line[20:22] + "Z" + line[23:] if line.startswith("HETATM") else line
        for line in block.splitlines()
        if line.strip()
    ]
    protein_lines = [
        line
        for line in protein_pdb.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip() not in ("END", "")
    ]
    out_path.write_text("\n".join(protein_lines + lig_lines + ["END", ""]), encoding="utf-8")


def _run_plip_subprocess(protein_pdb: Path, pose_sdf: Path, work_dir: Path) -> list[Interaction]:
    """Run PLIP in an isolated process (Linux manylinux 下 rdkit↔openbabel 共进程会段错误）。"""
    import subprocess
    import sys

    worker = Path(__file__).with_name("plip_worker.py")
    proc = subprocess.run(
        [sys.executable, str(worker), str(protein_pdb), str(pose_sdf), str(work_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"plip worker failed ({proc.returncode}): {proc.stderr.strip()[:300]}")
    raw = json.loads(proc.stdout)
    return [Interaction(**item) for item in raw]


def _run_plip_selected(protein_pdb: Path, pose_sdf: Path, work_dir: Path) -> list[Interaction]:
    """Pick a PLIP execution route that works in source and frozen builds.

    Windows/macOS can run PLIP in-process (the package entrypoint preloads RDKit
    before OpenBabel).  Linux keeps the subprocess isolation because the known
    manylinux RDKit/OpenBabel ABI conflict can segfault a shared process; frozen
    Linux has no Python interpreter for the worker, so it falls back to builtin.
    """
    if platform.system() in ("Windows", "Darwin"):
        return _run_plip(protein_pdb, pose_sdf, work_dir)
    if getattr(sys, "frozen", False):
        raise RuntimeError("PLIP worker is unavailable in the frozen Linux build")
    return _run_plip_subprocess(protein_pdb, pose_sdf, work_dir)


def _coords_of(obj: object) -> list[float] | None:
    """Extract 3D Cartesian coordinates from a PLIP atom/ring/charge object."""
    if obj is None:
        return None
    raw = getattr(obj, "coords", None)
    if raw is None:
        raw = getattr(obj, "center", None)
    if raw is None and isinstance(obj, (tuple, list)) and len(obj) >= 3:
        raw = obj
    if raw is None:
        return None
    try:
        return [round(float(raw[0]), 3), round(float(raw[1]), 3), round(float(raw[2]), 3)]
    except (TypeError, ValueError, IndexError):
        return None


def _run_plip(protein_pdb: Path, pose_sdf: Path, work_dir: Path) -> list[Interaction]:
    _patch_openbabel_for_plip()
    import plip  # noqa: F401
    from plip.structure.preparation import PDBComplex

    logging.disable(logging.CRITICAL)
    try:
        complex_pdb = work_dir / "plip_complex.pdb"
        _build_complex_pdb(protein_pdb, pose_sdf, complex_pdb)
        complex_ = PDBComplex()
        complex_.load_pdb(str(complex_pdb))
        complex_.analyze()
    finally:
        logging.disable(logging.NOTSET)

    interactions: list[Interaction] = []
    for bs in complex_.interaction_sets.values():
        hbonds = list(bs.hbonds_ldon) + list(bs.hbonds_pdon)
        for hb in hbonds:
            role = "蛋白供体" if hb.protisdon else "配体供体"
            part = "侧链" if getattr(hb, "sidechain", False) else "主链"
            angle_val = getattr(hb, "angle", None)
            interactions.append(
                Interaction(
                    type="hbond",
                    residue=f"{hb.restype}{hb.resnr}:{hb.reschain}",
                    distance=float(hb.distance_ad),
                    detail=f"{role}({part})",
                    angle=round(float(angle_val), 1) if angle_val is not None else None,
                    protein_coords=_coords_of(hb.d if hb.protisdon else hb.a),
                    ligand_coords=_coords_of(hb.a if hb.protisdon else hb.d),
                )
            )
        for hc in bs.hydrophobic_contacts:
            interactions.append(
                Interaction(
                    type="hydrophobic",
                    residue=f"{hc.restype}{hc.resnr}:{hc.reschain}",
                    distance=float(hc.distance),
                    protein_coords=_coords_of(getattr(hc, "bsatom", None)),
                    ligand_coords=_coords_of(getattr(hc, "ligatom", None)),
                )
            )
        for pi in bs.pistacking:
            interactions.append(
                Interaction(
                    type="pi_stacking",
                    residue=f"{pi.restype}{pi.resnr}:{pi.reschain}",
                    distance=float(pi.distance),
                    detail=str(getattr(pi, "type", "")),
                    protein_coords=_coords_of(getattr(pi, "proteinring", None)),
                    ligand_coords=_coords_of(getattr(pi, "ligandring", None)),
                )
            )
        for sb in list(bs.saltbridge_lneg) + list(bs.saltbridge_pneg):
            protispos = getattr(sb, "protispos", True)
            p_obj = getattr(sb, "positive", None) if protispos else getattr(sb, "negative", None)
            l_obj = getattr(sb, "negative", None) if protispos else getattr(sb, "positive", None)
            interactions.append(
                Interaction(
                    type="salt_bridge",
                    residue=f"{sb.restype}{sb.resnr}:{sb.reschain}",
                    distance=float(sb.distance),
                    detail="蛋白正电" if protispos else "配体正电",
                    protein_coords=_coords_of(p_obj),
                    ligand_coords=_coords_of(l_obj),
                )
            )
        for pc in list(getattr(bs, "pication_laro", [])) + list(getattr(bs, "pication_paro", [])):
            protcharged = getattr(pc, "protcharged", True)
            p_obj = getattr(pc, "charge", None) if protcharged else getattr(pc, "ring", None)
            l_obj = getattr(pc, "ring", None) if protcharged else getattr(pc, "charge", None)
            interactions.append(
                Interaction(
                    type="pi_cation",
                    residue=f"{pc.restype}{pc.resnr}:{pc.reschain}",
                    distance=float(pc.distance),
                    detail=str(getattr(pc, "type", "")),
                    protein_coords=_coords_of(p_obj),
                    ligand_coords=_coords_of(l_obj),
                )
            )
        for xb in bs.halogen_bonds:
            interactions.append(
                Interaction(
                    type="halogen",
                    residue=f"{xb.restype}{xb.resnr}:{xb.reschain}",
                    distance=float(xb.distance),
                    protein_coords=_coords_of(getattr(xb, "acc", None)),
                    ligand_coords=_coords_of(getattr(xb, "don", None)),
                )
            )
    return interactions


# ---------------------------------------------------------------------------
# Builtin geometric detection
# ---------------------------------------------------------------------------

_DONOR_ACCEPTOR = {"N", "O", "S", "F"}
_POS_RES = {"ARG", "LYS", "HIP"}
_NEG_RES = {"ASP", "GLU"}
_AROMATIC_RES = {"PHE", "TYR", "TRP", "HIS", "HIE", "HID", "HIP"}
_HYDROPHOBIC_RES = {
    "ALA",
    "VAL",
    "LEU",
    "ILE",
    "MET",
    "PHE",
    "TRP",
    "PRO",
    "TYR",
    "HIS",
    "CYS",
}


class _Atom:
    __slots__ = ("chain", "element", "name", "pos", "resname", "resnr")

    def __init__(self, line: str):
        self.element = line[76:78].strip().upper() if len(line) >= 78 else ""
        if not self.element:
            self.element = line[12:16].strip().lstrip("0123456789")[:1].upper()
        self.pos = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        self.resname = line[17:20].strip()
        self.resnr = line[22:26].strip()
        self.chain = line[21:22].strip()
        self.name = line[12:16].strip()


def _dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.dist(a, b)


def _res_label(a: _Atom) -> str:
    return f"{a.resname}{a.resnr}:{a.chain or '_'}"


def _parse_protein_atoms(pdb_path: Path) -> list[_Atom]:
    atoms: list[_Atom] = []
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ATOM  ") and len(line) >= 54:
            atoms.append(_Atom(line))
    return atoms


def _ring_centroid(mof: Chem.Mol, ring: tuple[int, ...]) -> tuple[float, float, float]:
    conf = mof.GetConformer()
    xs = ys = zs = 0.0
    for i in ring:
        p = conf.GetAtomPosition(i)
        xs += p.x
        ys += p.y
        zs += p.z
    n = len(ring)
    return xs / n, ys / n, zs / n


def _run_builtin(protein_pdb: Path, pose_sdf: Path) -> list[Interaction]:
    pose = Chem.MolFromMolBlock(
        pose_sdf.read_text(encoding="utf-8"), sanitize=False, removeHs=False
    )
    if pose is None:
        raise ValueError(f"RDKit could not read pose {pose_sdf}")
    # PDBQT-derived SDF blocks do not carry RDKit's aromatic flags.  Sanitizing
    # here makes GetIsAromatic()/AtomRings() meaningful, which the pi-stacking
    # branch below depends on; keep going with the unsanitized mol if it fails.
    try:
        Chem.SanitizeMol(pose)
    except Exception as exc:  # 降级兜底
        log.warning("could not sanitize pose for builtin analysis: %s", exc)
    protein = _parse_protein_atoms(protein_pdb)
    conf = pose.GetConformer()

    lig_pos = [conf.GetAtomPosition(i) for i in range(pose.GetNumAtoms())]
    lig_elems = [pose.GetAtomWithIdx(i).GetSymbol().upper() for i in range(pose.GetNumAtoms())]
    ring_info = pose.GetRingInfo()
    aromatic_rings = [
        ring
        for ring in ring_info.AtomRings()
        if all(pose.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
    ]

    interactions: list[Interaction] = []
    seen_hb: set[str] = set()
    seen_hydrophobic: set[str] = set()
    seen_pi: set[str] = set()
    seen_sb: set[str] = set()

    for pa in protein:
        if pa.element == "H":
            continue
        for idx, (lp, le) in enumerate(zip(lig_pos, lig_elems)):
            if le == "H":
                continue
            d = _dist(pa.pos, (lp.x, lp.y, lp.z))
            label = _res_label(pa)
            # hydrogen bonds: both atoms must be donor/acceptor types
            if d < 3.5 and pa.element in _DONOR_ACCEPTOR and le in _DONOR_ACCEPTOR:
                if label not in seen_hb:
                    seen_hb.add(label)
                    interactions.append(
                        Interaction(
                            type="hbond",
                            residue=label,
                            distance=round(d, 2),
                            ligand_atom_ids=[idx],
                            protein_coords=[
                                round(pa.pos[0], 3),
                                round(pa.pos[1], 3),
                                round(pa.pos[2], 3),
                            ],
                            ligand_coords=[round(lp.x, 3), round(lp.y, 3), round(lp.z, 3)],
                        )
                    )
            # hydrophobic: carbon-carbon contact with hydrophobic residue
            elif (
                d < 4.0
                and pa.element == "C"
                and le == "C"
                and pa.resname in _HYDROPHOBIC_RES
                and label not in seen_hydrophobic
            ):
                seen_hydrophobic.add(label)
                interactions.append(
                    Interaction(
                        type="hydrophobic",
                        residue=label,
                        distance=round(d, 2),
                        ligand_atom_ids=[idx],
                        protein_coords=[
                            round(pa.pos[0], 3),
                            round(pa.pos[1], 3),
                            round(pa.pos[2], 3),
                        ],
                        ligand_coords=[round(lp.x, 3), round(lp.y, 3), round(lp.z, 3)],
                    )
                )
            # salt bridges: charged groups within 4 Å
            if (
                d < 4.0
                and pa.element in {"N", "O"}
                and le in {"N", "O"}
                and pa.resname in _POS_RES | _NEG_RES
                and label not in seen_sb
            ):
                lig_sym = pose.GetAtomWithIdx(idx).GetSymbol()
                res_charged = (pa.resname in _POS_RES and pa.element == "N") or (
                    pa.resname in _NEG_RES and pa.element == "O"
                )
                if res_charged and lig_sym in {"N", "O"}:
                    seen_sb.add(label)
                    interactions.append(
                        Interaction(
                            type="salt_bridge",
                            residue=label,
                            distance=round(d, 2),
                            ligand_atom_ids=[idx],
                            protein_coords=[
                                round(pa.pos[0], 3),
                                round(pa.pos[1], 3),
                                round(pa.pos[2], 3),
                            ],
                            ligand_coords=[round(lp.x, 3), round(lp.y, 3), round(lp.z, 3)],
                        )
                    )

    # pi stacking: aromatic ring centroid distance < 5.5 Å against aromatic residues
    res_rings: dict[str, list[tuple[float, float, float]]] = {}
    if aromatic_rings:
        # group protein aromatic side-chain carbons by residue
        by_res: dict[str, list[tuple[float, float, float]]] = {}
        for pa in protein:
            if pa.resname in _AROMATIC_RES and pa.element == "C":
                by_res.setdefault(_res_label(pa), []).append(pa.pos)
        for label, coords in by_res.items():
            if len(coords) >= 5:
                n = len(coords)
                cx = sum(c[0] for c in coords) / n
                cy = sum(c[1] for c in coords) / n
                cz = sum(c[2] for c in coords) / n
                res_rings.setdefault(label, []).append((cx, cy, cz))
        for ring in aromatic_rings:
            c = _ring_centroid(pose, ring)
            for label, centroids in res_rings.items():
                for rc in centroids:
                    d = _dist(c, rc)
                    if d < 5.5 and label not in seen_pi:
                        seen_pi.add(label)
                        interactions.append(
                            Interaction(
                                type="pi_stacking",
                                residue=label,
                                distance=round(d, 2),
                                ligand_atom_ids=list(ring),
                                protein_coords=[round(rc[0], 3), round(rc[1], 3), round(rc[2], 3)],
                                ligand_coords=[round(c[0], 3), round(c[1], 3), round(c[2], 3)],
                            )
                        )

    interactions.sort(key=lambda i: (i.type, i.distance or 99.0))
    return interactions


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze_pose(
    protein_pdb: Path,
    pose_sdf: Path,
    work_dir: Path,
    use_plip: bool = True,
    box: Box | None = None,
    run_pose_check: bool = True,
) -> PoseAnalysis:
    """Analyze one pose against the protein. Tries PLIP, falls back to builtin.

    ``run_pose_check=False`` skips the PoseBusters/builtin pose-quality check when
    the caller has already run it (the P1-11 Tier-3 path runs PoseCheck itself and
    only wants the interaction list here).  Default ``True`` keeps the existing
    behaviour for every other caller.
    """
    import os

    if os.environ.get("DOCKSTUDIO_NO_PLIP") == "1":
        use_plip = False
    from .posecheck import check_pose

    pose_idx = 1
    if "_" in pose_sdf.stem:
        tail = pose_sdf.stem.rsplit("_", 1)[-1]
        if tail.isdigit():
            pose_idx = int(tail)
    warnings: list[str] = []
    pose_check = None
    if run_pose_check:
        try:
            pose_check = check_pose(pose_sdf, box=box, pose_index=pose_idx, protein_pdb=protein_pdb)
        except Exception as exc:  # 降级兜底
            log.warning("pose check failed (non-fatal): %s", exc)
            warnings.append(f"姿态质检失败（不影响分析）: {exc}")
        if pose_check is not None and pose_check.source == "builtin":
            warnings.append("PoseBusters 未启用或运行失败，本次使用内置几何检查。")
    if use_plip and _plip_available():
        try:
            interactions = _run_plip_selected(protein_pdb, pose_sdf, work_dir)
            return PoseAnalysis(
                pose_index=pose_idx,
                source="plip",
                interactions=interactions,
                pose_check=pose_check,
                warnings=warnings,
            )
        except Exception as exc:  # 降级兜底
            log.warning("PLIP failed, falling back to builtin: %s", exc)
            warnings.append(f"PLIP 失败，使用内置几何检测: {exc}")
    interactions = _run_builtin(protein_pdb, pose_sdf)
    return PoseAnalysis(
        pose_index=pose_idx,
        source="builtin",
        interactions=interactions,
        warnings=warnings,
        pose_check=pose_check,
    )


def analyze_job_poses(
    protein_pdb: Path,
    pose_paths: list[Path],
    job_dir: Path,
    use_plip: bool = True,
    pose_indices: list[int] | None = None,
    box: Box | None = None,
) -> list[PoseAnalysis]:
    """Analyze (and cache under job_dir/analysis/) the given poses."""
    cache_dir = job_dir / "analysis"
    cache_dir.mkdir(parents=True, exist_ok=True)
    analyses: list[PoseAnalysis] = []
    indices = pose_indices or list(range(1, len(pose_paths) + 1))
    for idx, pose_path in zip(indices, pose_paths):
        cache_path = cache_dir / f"pose_{idx}.json"
        if cache_path.is_file():
            try:
                analyses.append(PoseAnalysis(**json.loads(cache_path.read_text(encoding="utf-8"))))
                continue
            except (json.JSONDecodeError, ValueError):
                pass
        analysis = analyze_pose(protein_pdb, pose_path, job_dir, use_plip=use_plip, box=box)
        cache_path.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
        analyses.append(analysis)
    return analyses


# ---------------------------------------------------------------------------
# Reference-control interaction fingerprint & Tanimoto overlap
# ---------------------------------------------------------------------------


def _norm_residue_key(residue: str) -> str:
    """Normalize residue identifiers like ``ASP25:A`` / ``ASP25A`` / ``ASP 25 A``."""
    raw = str(residue or "").strip().upper()
    if not raw:
        return ""
    m = re.match(r"^([A-Z]{2,4})\s*[:\-]?\s*(-?\d+)\s*(?:[:\-]\s*([A-Z0-9_])|([A-Z]))?$", raw)
    if m:
        resn, rnum = m.group(1), m.group(2)
        ch = m.group(3) or m.group(4)
        return f"{resn}{rnum}:{ch}" if ch else f"{resn}{rnum}"
    return re.sub(r"\s+", "", raw)


def compute_interaction_tanimoto(
    query_interactions: Sequence[Interaction],
    ref_interactions: Sequence[Interaction],
) -> dict[str, Any]:
    """Compute residue-level and typed-interaction Tanimoto overlaps against a reference ligand."""
    q_res = {k for it in query_interactions if (k := _norm_residue_key(it.residue))}
    r_res = {k for it in ref_interactions if (k := _norm_residue_key(it.residue))}
    q_typed = {
        (k, str(it.type or "").strip().lower())
        for it in query_interactions
        if (k := _norm_residue_key(it.residue))
    }
    r_typed = {
        (k, str(it.type or "").strip().lower())
        for it in ref_interactions
        if (k := _norm_residue_key(it.residue))
    }

    if not r_res:
        status = "empty_reference"
        res_tanimoto: float | None = None
        typed_tanimoto: float | None = None
    elif not q_res:
        status = "empty_query"
        res_tanimoto = 0.0
        typed_tanimoto = 0.0
    else:
        status = "ok"
        res_union = len(q_res | r_res)
        typed_union = len(q_typed | r_typed)
        res_tanimoto = round(len(q_res & r_res) / res_union, 4) if res_union else None
        typed_tanimoto = round(len(q_typed & r_typed) / typed_union, 4) if typed_union else None

    shared_res = sorted(q_res & r_res)
    shared_typed = sorted(f"{res}({kind})" for res, kind in (q_typed & r_typed))
    return {
        "status": status,
        "residue_tanimoto": res_tanimoto,
        "typed_tanimoto": typed_tanimoto,
        "n_query_residues": len(q_res),
        "n_ref_residues": len(r_res),
        "n_shared_residues": len(shared_res),
        "shared_residues": shared_res,
        "query_only_residues": sorted(q_res - r_res),
        "ref_only_residues": sorted(r_res - q_res),
        "shared_typed": shared_typed,
    }


def compare_pose_to_reference_interactions(
    protein_pdb: Path,
    pose_sdf: Path,
    ref_sdf: Path,
    work_dir: Path,
    *,
    use_plip: bool = True,
) -> dict[str, Any]:
    """Run interaction analysis on ``pose_sdf`` and ``ref_sdf`` against the same receptor PDB
    and report residue-level and typed PLIP/builtin Tanimoto overlap."""
    wd = Path(work_dir)
    q_dir = wd / "query"
    r_dir = wd / "reference"
    q_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)
    q_res = analyze_pose_interactions_only(protein_pdb, pose_sdf, q_dir, use_plip=use_plip)
    r_res = analyze_pose_interactions_only(protein_pdb, ref_sdf, r_dir, use_plip=use_plip)
    overlap = compute_interaction_tanimoto(q_res.interactions, r_res.interactions)
    return {
        "query_source": q_res.source,
        "ref_source": r_res.source,
        "query_n_interactions": len(q_res.interactions),
        "ref_n_interactions": len(r_res.interactions),
        **overlap,
    }
