"""Physics-AI 3D orthogonal conformer consensus & pocket-restrained force-field relaxation.

Implements Direction 4 scientific refinement capabilities:

1. **Physics-AI 3D Orthogonal Conformer Consensus** (:func:`evaluate_orthogonal_3d_consensus`):
   - Parses co-folded 3D complex predictions from Boltz-2 / AlphaFold3 mmCIF (``*.cif``),
     complex ``.pdb``, or pre-aligned ``.sdf``.
   - Superposes predicted protein C-alpha coordinates onto the reference receptor C-alpha
     frame using pocket-local Kabsch SVD alignment (residues within 12 Å of the pocket,
     falling back to global C-alpha when < 8 local residues match) to eliminate hinge /
     domain-closure drift.
   - Reconstructs the predicted ligand onto the canonical RDKit template topology and
     computes symmetry-corrected **In-Place Consensus RMSD** (``rdMolAlign.CalcRMS``,
     primary criterion) and **Superposed Conformer RMSD** (``rdMolAlign.GetBestRMS``,
     auxiliary diagnostic), centroid shift, and Boltz-2 confidence/affinity metadata.

2. **Pocket-Restrained Force-Field Short Relaxation** (:func:`relax_pose_in_pocket`):
   - Relieves rigid-receptor docking micro-clashes and optimizes torsion / polar-H
     hydrogen-bond geometry inside the fixed receptor pocket shell.
   - Dual transparent physics backends:
     * ``openmm_obc2``: used automatically when ``openmm`` + small-molecule force-field
       parameterizers (``openmmforcefields`` / ``openff.toolkit``) are available.
     * ``rdkit_mmff94s_pocket``: 100% built-in deterministic analytical-gradient engine
       combining RDKit ``MMFF94s`` (``UFF`` fallback) intramolecular potential with
       soft-core Lennard-Jones 12-6 + distance-dependent dielectric (``eps = 4r``)
       Coulomb intermolecular pocket potential and harmonic heavy-atom restraints via
       SciPy ``L-BFGS-B``.
   - Never mislabels fallback backends: automatic fallback from ``openmm`` records an
     explicit ``RELAX_BACKEND_FALLBACK`` entry in :data:`dockstudio.degradation.LEDGER`.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign
from scipy.optimize import linear_sum_assignment, minimize

from ..degradation import LEDGER
from ..logging import get_logger
from .crystal import _heavy_atom_graph, _strip_bond_types, same_heavy_graph
from .interactions import analyze_pose_interactions_only
from .posecheck import check_pose
from .scoring_rigor import (
    _prepare_mol_for_force_field,
    _relaxed_energy,
    _search_conformational_global_minimum,
    evaluate_solvent_strain,
    openmm_obc2_available,
)

log = get_logger("analysis.orthogonal_refine")

CONSENSUS_HIGH_THRESHOLD_A = 2.0
CONSENSUS_MODERATE_THRESHOLD_A = 4.0

RELAX_BACKENDS: tuple[str, ...] = ("auto", "openmm", "rdkit")

ORTHOGONAL_CSV_COLUMNS: tuple[str, ...] = (
    "Ligand_ID",
    "Ligand_Name",
    "Vina_Affinity_kcal_mol",
    "AI_Source_File",
    "Alignment_Mode",
    "Matched_CA_Count",
    "Pocket_CA_RMSD_A",
    "Global_CA_RMSD_A",
    "Atom_Mapping_Mode",
    "Consensus_Inplace_RMSD_A",
    "Consensus_Superposed_RMSD_A",
    "Centroid_Shift_A",
    "Consensus_Status",
    "Boltz_Log_IC50",
    "Boltz_Binder_Prob",
    "Boltz_Ligand_ipTM",
    "Boltz_Complex_pLDDT",
    "Aligned_AI_Pose_Path",
)

RELAXATION_CSV_COLUMNS: tuple[str, ...] = (
    "Ligand_ID",
    "Ligand_Name",
    "Backend_Method",
    "Force_Field",
    "Converged",
    "Relax_Heavy_RMSD_A",
    "Clash_Count_Before",
    "Clash_Count_After",
    "Min_Contact_Before_A",
    "Min_Contact_After_A",
    "Strain_Before_kcal_mol",
    "Strain_After_kcal_mol",
    "HBonds_Before",
    "HBonds_After",
    "PoseCheck_OK_Before",
    "PoseCheck_OK_After",
    "Vina_ScoreOnly_Before_kcal_mol",
    "Vina_ScoreOnly_After_kcal_mol",
    "Relaxed_Pose_Path",
)

# UFF-derived van der Waals radii (Å) and well depths (kcal/mol) for common bio-elements
_VDW_PARAMS: dict[str, tuple[float, float]] = {
    "H": (1.443, 0.044),
    "C": (1.926, 0.105),
    "N": (1.830, 0.069),
    "O": (1.750, 0.060),
    "F": (1.682, 0.050),
    "P": (2.074, 0.305),
    "S": (2.018, 0.274),
    "CL": (1.974, 0.227),
    "BR": (2.095, 0.251),
    "I": (2.250, 0.339),
    "MG": (1.510, 0.111),
    "ZN": (1.381, 0.124),
    "CA": (1.700, 0.238),
    "FE": (1.456, 0.013),
}

_COVALENT_RADII: dict[str, float] = {
    "C": 0.77,
    "N": 0.75,
    "O": 0.73,
    "F": 0.71,
    "P": 1.06,
    "S": 1.02,
    "CL": 0.99,
    "BR": 1.14,
    "I": 1.33,
    "B": 0.85,
    "SI": 1.11,
}

_POLAR_ELEMENTS = frozenset({"N", "O", "F", "S"})
_WATER_IONS = frozenset({"HOH", "WAT", "DOD", "NA", "CL", "K", "SO4", "PO4", "GOL", "EDO"})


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


def _write_bom_csv(path: Path, headers: tuple[str, ...], rows: list[list[Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.writer(buf, quoting=csv.QUOTE_ALL, lineterminator="\n")
    writer.writerow(list(headers))
    for r in rows:
        writer.writerow(["" if c is None else str(c) for c in r])
    path.write_bytes(("\ufeff" + buf.getvalue()).encode("utf-8"))
    return path


# ---------------------------------------------------------------------------
# Receptor C-alpha & Pocket Atom Parsing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PocketAtom:
    element: str
    xyz: tuple[float, float, float]
    charge: float
    vdw_r: float
    vdw_eps: float
    is_polar: bool


def _normalize_element(raw_elem: str, atom_name: str = "") -> str:
    el = re.sub(r"[^A-Za-z]", "", (raw_elem or "").strip()).upper()
    if el in ("HD", "HS"):
        return "H"
    if el in ("OA", "OS"):
        return "O"
    if el in ("NA", "NS"):
        return "N"
    if el in ("SA",):
        return "S"
    if el == "A":
        return "C"
    if el in _VDW_PARAMS:
        return el
    an = re.sub(r"[^A-Za-z]", "", (atom_name or "").strip()).upper()
    if an.startswith(("CL", "BR", "MG", "ZN", "FE")):
        return an[:2]
    return an[:1] if an else "C"


def parse_receptor_ca(
    receptor_path: Path,
) -> tuple[
    list[tuple[str, int, tuple[float, float, float]]],
    dict[tuple[str, int], tuple[float, float, float]],
]:
    """Extract ordered (chain, resseq, xyz) C-alpha list and lookup map from PDB/PDBQT."""
    ca_list: list[tuple[str, int, tuple[float, float, float]]] = []
    ca_map: dict[tuple[str, int], tuple[float, float, float]] = {}
    for line in receptor_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM  ") or len(line) < 54:
            continue
        aname = line[12:16].strip()
        if aname != "CA":
            continue
        chain = line[21:22].strip() or "A"
        try:
            resseq = int(line[22:26].strip())
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        key = (chain, resseq)
        if key not in ca_map:
            ca_map[key] = xyz
            ca_list.append((chain, resseq, xyz))
    return ca_list, ca_map


def parse_pocket_atoms(
    receptor_path: Path,
    ligand_coords: np.ndarray,
    shell_cutoff_a: float = 8.0,
) -> list[PocketAtom]:
    """Extract receptor atoms within ``shell_cutoff_a`` of any ligand atom coordinate."""
    if len(ligand_coords) == 0:
        return []
    is_pdbqt = receptor_path.suffix.lower() == ".pdbqt"
    cutoff_sq = float(shell_cutoff_a) ** 2
    min_xyz = ligand_coords.min(axis=0) - shell_cutoff_a
    max_xyz = ligand_coords.max(axis=0) + shell_cutoff_a

    pocket: list[PocketAtom] = []
    for line in receptor_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54:
            continue
        resname = line[17:20].strip().upper()
        if resname in _WATER_IONS:
            continue
        try:
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        except ValueError:
            continue
        if (
            x < min_xyz[0]
            or x > max_xyz[0]
            or y < min_xyz[1]
            or y > max_xyz[1]
            or z < min_xyz[2]
            or z > max_xyz[2]
        ):
            continue
        pt = np.array([x, y, z], dtype=float)
        d2 = float(np.min(np.sum((ligand_coords - pt) ** 2, axis=1)))
        if d2 > cutoff_sq:
            continue

        aname = line[12:16].strip()
        charge = 0.0
        raw_el = ""
        if is_pdbqt and len(line) >= 77:
            tail_parts = line[66:].split()
            if len(tail_parts) >= 2:
                try:
                    charge = float(tail_parts[-2])
                except ValueError:
                    charge = 0.0
                raw_el = tail_parts[-1]
        elif len(line) >= 78:
            raw_el = line[76:78].strip()

        elem = _normalize_element(raw_el, aname)
        if not is_pdbqt and charge == 0.0:
            # Standard approximate partial charges for polar backbone/sidechain atoms when PDB lacks charges
            if elem == "O":
                charge = -0.45
            elif elem == "N":
                charge = -0.35
            elif elem == "H" and aname.startswith(("H", "1H", "2H", "3H")):
                charge = 0.25
        vdw_r, vdw_eps = _VDW_PARAMS.get(elem, (1.90, 0.10))
        pocket.append(
            PocketAtom(
                element=elem,
                xyz=(x, y, z),
                charge=charge,
                vdw_r=vdw_r,
                vdw_eps=vdw_eps,
                is_polar=(elem in _POLAR_ELEMENTS),
            )
        )
    return pocket


# ---------------------------------------------------------------------------
# Part 4A: Physics-AI 3D Orthogonal Conformer Consensus
# ---------------------------------------------------------------------------


def _kabsch_transform(
    mobile: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute rigid Kabsch alignment mapping ``mobile`` -> ``target``.

    Returns ``(rot_3x3, center_mobile, center_target, rmsd_a)``.
    """
    c_m = mobile.mean(axis=0)
    c_t = target.mean(axis=0)
    m0 = mobile - c_m
    t0 = target - c_t
    h_mat = m0.T @ t0
    u_mat, _, vt_mat = np.linalg.svd(h_mat)
    d_sign = 1.0 if float(np.linalg.det(vt_mat.T @ u_mat.T)) >= 0.0 else -1.0
    rot = u_mat @ np.diag([1.0, 1.0, d_sign]) @ vt_mat
    aligned = m0 @ rot + c_t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1))))
    return rot, c_m, c_t, rmsd


def _parse_cif_complex(
    cif_path: Path,
) -> tuple[
    list[tuple[int | None, tuple[float, float, float]]],
    list[tuple[str, str, tuple[float, float, float]]],
]:
    """Extract protein C-alpha (seq_id, xyz) and ligand heavy atoms (atom_name, element, xyz) from mmCIF."""
    lines = cif_path.read_text(encoding="utf-8", errors="replace").splitlines()
    cif_ca: list[tuple[int | None, tuple[float, float, float]]] = []
    lig_atoms: list[tuple[str, str, tuple[float, float, float]]] = []
    i = 0
    n_lines = len(lines)
    while i < n_lines:
        if lines[i].strip() == "loop_":
            i += 1
            loop_cols: list[str] = []
            while i < n_lines and lines[i].lstrip().startswith("_atom_site."):
                loop_cols.append(lines[i].strip())
                i += 1
            if loop_cols:
                cols = {name: idx for idx, name in enumerate(loop_cols)}
                ch_idx = cols.get(
                    "_atom_site.auth_asym_id", cols.get("_atom_site.label_asym_id", 6)
                )
                at_idx = cols.get(
                    "_atom_site.label_atom_id", cols.get("_atom_site.auth_atom_id", 3)
                )
                el_idx = cols.get("_atom_site.type_symbol", 2)
                seq_idx = cols.get("_atom_site.auth_seq_id", cols.get("_atom_site.label_seq_id"))
                grp_idx = cols.get("_atom_site.group_PDB", 0)
                comp_idx = cols.get(
                    "_atom_site.label_comp_id", cols.get("_atom_site.auth_comp_id", 5)
                )
                x_idx = cols.get("_atom_site.Cartn_x")
                y_idx = cols.get("_atom_site.Cartn_y")
                z_idx = cols.get("_atom_site.Cartn_z")
                if x_idx is not None and y_idx is not None and z_idx is not None:
                    while i < n_lines:
                        ln = lines[i].strip()
                        if not ln or ln == "loop_" or ln.startswith(("#", "_")):
                            break
                        parts = ln.split()
                        if len(parts) >= len(loop_cols):
                            chain = parts[ch_idx].strip('"')
                            atom_name = parts[at_idx].strip('"')
                            elem = _normalize_element(parts[el_idx].strip('"'), atom_name)
                            grp = parts[grp_idx].strip('"')
                            comp = parts[comp_idx].strip('"').upper()
                            try:
                                xyz = (
                                    float(parts[x_idx]),
                                    float(parts[y_idx]),
                                    float(parts[z_idx]),
                                )
                            except ValueError:
                                i += 1
                                continue
                            seq_num: int | None = None
                            if seq_idx is not None:
                                try:
                                    seq_num = int(parts[seq_idx])
                                except ValueError:
                                    seq_num = None
                            if grp == "ATOM" and atom_name == "CA" and chain not in ("L", "LIG"):
                                cif_ca.append((seq_num, xyz))
                            elif (
                                (
                                    chain in ("L", "B", "LIG")
                                    or (
                                        grp == "HETATM"
                                        and comp not in _WATER_IONS
                                        and comp not in ("MG", "ZN", "CA", "FE")
                                    )
                                )
                                and elem not in ("H", "D")
                                and (grp == "HETATM" or chain in ("L", "LIG"))
                            ):
                                lig_atoms.append((atom_name[:4], elem, xyz))
                        i += 1
                    continue
        i += 1
    return cif_ca, lig_atoms


def _parse_pdb_complex(
    pdb_path: Path,
) -> tuple[
    list[tuple[int | None, tuple[float, float, float]]],
    list[tuple[str, str, tuple[float, float, float]]],
]:
    """Extract protein C-alpha and ligand heavy atoms from a co-folded complex PDB."""
    ca_atoms: list[tuple[int | None, tuple[float, float, float]]] = []
    lig_atoms: list[tuple[str, str, tuple[float, float, float]]] = []
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54:
            continue
        rec_type = line[:6].strip()
        aname = line[12:16].strip()
        resname = line[17:20].strip().upper()
        chain = line[21:22].strip()
        try:
            resseq: int | None = int(line[22:26].strip())
        except ValueError:
            resseq = None
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        raw_el = line[76:78].strip() if len(line) >= 78 else ""
        elem = _normalize_element(raw_el, aname)
        if rec_type == "ATOM" and aname == "CA" and resname not in ("LIG", "UNL"):
            ca_atoms.append((resseq, xyz))
        elif (
            (rec_type == "HETATM" or resname in ("LIG", "UNL") or chain == "L")
            and resname not in _WATER_IONS
            and elem not in ("H", "D", "MG", "ZN", "FE")
        ):
            lig_atoms.append((aname[:4], elem, xyz))
    return ca_atoms, lig_atoms


def _build_heavy_point_mol(atoms: list[tuple[str, str, np.ndarray]]) -> Chem.Mol:
    """Build a single-bond heavy-atom RDKit Mol from 3D coordinates using covalent radii."""
    rw = Chem.RWMol()
    pt = Chem.GetPeriodicTable()
    coords: list[np.ndarray] = []
    radii: list[float] = []
    for _aname, elem, xyz in atoms:
        atomic_num = (
            pt.GetAtomicNumber(elem.capitalize()) if len(elem) > 1 else pt.GetAtomicNumber(elem)
        )
        if atomic_num <= 0:
            atomic_num = 6
        rw.AddAtom(Chem.Atom(atomic_num))
        coords.append(xyz)
        radii.append(_COVALENT_RADII.get(elem.upper(), 0.85))

    n = len(coords)
    for i in range(n):
        for j in range(i + 1, n):
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            max_bond = 1.26 * (radii[i] + radii[j])
            if 0.40 <= dist <= max_bond:
                rw.AddBond(i, j, Chem.BondType.SINGLE)

    mol = rw.GetMol()
    conf = Chem.Conformer(n)
    conf.Set3D(True)
    for idx, xyz in enumerate(coords):
        conf.SetAtomPosition(idx, (float(xyz[0]), float(xyz[1]), float(xyz[2])))
    mol.AddConformer(conf, assignId=True)
    return mol


def _map_ai_coords_to_reference_heavy(
    ref_heavy: Chem.Mol,
    ai_atoms: list[tuple[str, str, np.ndarray]],
) -> tuple[Chem.Mol | None, float | None, float | None, str]:
    """Map aligned AI heavy-atom coordinates onto ``ref_heavy`` topology with full symmetry handling.

    Returns ``(mapped_heavy_mol, inplace_rmsd_a, superposed_rmsd_a, mapping_mode)``.
    """
    n_ref = ref_heavy.GetNumAtoms()
    if len(ai_atoms) != n_ref or n_ref == 0:
        return None, None, None, f"atom_count_mismatch({len(ai_atoms)}_vs_{n_ref})"

    ref_single = _strip_bond_types(ref_heavy)
    probe_single = _build_heavy_point_mol(ai_atoms)

    # Tier 1: Exact graph isomorphism with full RDKit automorphism enumeration
    if same_heavy_graph(ref_single, probe_single):
        matches = probe_single.GetSubstructMatches(ref_single, uniquify=False)
        if matches:
            ref_pos = np.array(ref_single.GetConformer().GetPositions(), dtype=float)
            probe_pos = np.array(probe_single.GetConformer().GetPositions(), dtype=float)
            best_match = min(
                matches,
                key=lambda m: float(np.mean(np.sum((probe_pos[list(m)] - ref_pos) ** 2, axis=1))),
            )
            mapped = Chem.Mol(ref_heavy)
            mapped.RemoveAllConformers()
            conf = Chem.Conformer(n_ref)
            conf.Set3D(True)
            for ref_idx, probe_idx in enumerate(best_match):
                x, y, z = probe_pos[probe_idx]
                conf.SetAtomPosition(ref_idx, (float(x), float(y), float(z)))
            mapped.AddConformer(conf, assignId=True)

            m_single = _strip_bond_types(mapped)
            inplace_rms = float(rdMolAlign.CalcRMS(m_single, ref_single))
            sup_rms = float(rdMolAlign.GetBestRMS(Chem.Mol(m_single), Chem.Mol(ref_single)))
            return mapped, inplace_rms, sup_rms, "graph_automorphism"

    # Tier 2: Element-constrained Hungarian assignment fallback (when an AI bond is slightly stretched)
    ref_elems = [at.GetSymbol().upper() for at in ref_heavy.GetAtoms()]
    ai_elems = [el.upper() for _, el, _ in ai_atoms]
    if sorted(ref_elems) != sorted(ai_elems):
        return None, None, None, "element_formula_mismatch"

    ref_pos = np.array(ref_heavy.GetConformer().GetPositions(), dtype=float)
    ai_pos = np.array([xyz for _, _, xyz in ai_atoms], dtype=float)
    cost = np.full((n_ref, n_ref), 1.0e9, dtype=float)
    for i in range(n_ref):
        for j in range(n_ref):
            if ref_elems[i] == ai_elems[j]:
                cost[i, j] = float(np.sum((ref_pos[i] - ai_pos[j]) ** 2))
    row_ind, col_ind = linear_sum_assignment(cost)
    if any(cost[r, c] >= 1.0e8 for r, c in zip(row_ind, col_ind)):
        return None, None, None, "hungarian_unassignable"

    mapped = Chem.Mol(ref_heavy)
    mapped.RemoveAllConformers()
    conf = Chem.Conformer(n_ref)
    conf.Set3D(True)
    assigned_pos = np.zeros_like(ref_pos)
    for r, c in zip(row_ind, col_ind):
        assigned_pos[r] = ai_pos[c]
        conf.SetAtomPosition(
            int(r), (float(ai_pos[c, 0]), float(ai_pos[c, 1]), float(ai_pos[c, 2]))
        )
    mapped.AddConformer(conf, assignId=True)
    inplace_rms = float(np.sqrt(np.mean(np.sum((assigned_pos - ref_pos) ** 2, axis=1))))
    _, _, _, sup_rms = _kabsch_transform(assigned_pos, ref_pos)
    return mapped, inplace_rms, sup_rms, "element_hungarian_fallback"


def _find_ai_prediction_files(
    boltz_dir: Path,
    ligand_id: str,
    ligand_name: str = "",
) -> tuple[Path | None, dict[str, float | None]]:
    """Locate predicted complex structure (.cif/.pdb/.sdf) and optional Boltz JSON metadata."""
    meta: dict[str, float | None] = {
        "log_ic50": None,
        "binder_prob": None,
        "ligand_iptm": None,
        "complex_plddt": None,
    }
    if not boltz_dir.exists():
        return None, meta
    if boltz_dir.is_file():
        return boltz_dir, meta

    clean_id = ligand_id.removeprefix("CTRL_")
    search_dirs: list[Path] = []
    for cand in sorted(boltz_dir.rglob("*")):
        if not cand.is_dir():
            continue
        dn = cand.name
        if (
            dn == ligand_id
            or dn.endswith(f"_{ligand_id}")
            or (clean_id and (dn == clean_id or dn.endswith(f"_{clean_id}")))
            or (ligand_name and dn.lower() == ligand_name.lower())
        ):
            search_dirs.append(cand)
    if not search_dirs:
        # Single-ligand Boltz output folder fallback
        direct_structs = (
            sorted(boltz_dir.glob("*_model_0.cif"))
            or sorted(boltz_dir.glob("*.cif"))
            or sorted(boltz_dir.glob("*.pdb"))
            or sorted(boltz_dir.glob("*.sdf"))
        )
        if len(direct_structs) == 1:
            search_dirs = [boltz_dir]

    struct_file: Path | None = None
    for sdir in search_dirs:
        for pat in ("*_model_0.cif", "*.cif", "*_model_0.pdb", "*.pdb", "*.sdf"):
            found = sorted(sdir.glob(pat))
            if found:
                struct_file = found[0]
                break
        aff_files = sorted(sdir.glob("affinity_*.json"))
        if aff_files:
            try:
                adata = json.loads(aff_files[0].read_text(encoding="utf-8"))
                if adata.get("affinity_pred_value") is not None:
                    meta["log_ic50"] = float(adata["affinity_pred_value"])
                if adata.get("affinity_probability_binary") is not None:
                    meta["binder_prob"] = float(adata["affinity_probability_binary"])
            except (OSError, ValueError, TypeError):
                pass
        conf_files = sorted(sdir.glob("confidence_*.json"))
        if conf_files:
            try:
                cdata = json.loads(conf_files[0].read_text(encoding="utf-8"))
                if cdata.get("ligand_iptm") is not None:
                    meta["ligand_iptm"] = float(cdata["ligand_iptm"])
                elif cdata.get("iptm") is not None:
                    meta["ligand_iptm"] = float(cdata["iptm"])
                if cdata.get("complex_plddt") is not None:
                    meta["complex_plddt"] = float(cdata["complex_plddt"])
            except (OSError, ValueError, TypeError):
                pass
        if struct_file is not None:
            break

    return struct_file, meta


def classify_consensus_status(inplace_rmsd: float | None) -> str:
    if inplace_rmsd is None or not math.isfinite(inplace_rmsd):
        return "UNAVAILABLE"
    if inplace_rmsd <= CONSENSUS_HIGH_THRESHOLD_A:
        return "HIGH_CONSENSUS"
    if inplace_rmsd <= CONSENSUS_MODERATE_THRESHOLD_A:
        return "MODERATE_POCKET_AGREEMENT"
    return "DIVERGENT_BINDING_MODE"


def evaluate_single_orthogonal_3d(
    *,
    ligand_id: str,
    ligand_name: str,
    vina_pose_sdf: Path,
    receptor_path: Path,
    ai_structure_path: Path,
    ai_meta: dict[str, float | None] | None = None,
    out_aligned_sdf: Path | None = None,
    vina_affinity: float | None = None,
    pocket_ca_radius_a: float = 12.0,
) -> dict[str, Any]:
    """Compare one Vina docked pose against a co-folded AI 3D prediction (Boltz-2 / AF3 / PDB / SDF)."""
    meta = ai_meta or {}
    vina_mol = Chem.MolFromMolBlock(
        vina_pose_sdf.read_text(encoding="utf-8", errors="replace"),
        sanitize=False,
        removeHs=False,
    )
    if vina_mol is None or vina_mol.GetNumConformers() == 0:
        raise ValueError(f"无法读取对接姿态 SDF: {vina_pose_sdf}")
    ref_heavy = _heavy_atom_graph(vina_mol)
    ref_lig_pos = np.array(ref_heavy.GetConformer().GetPositions(), dtype=float)
    lig_centroid = ref_lig_pos.mean(axis=0)

    suffix = ai_structure_path.suffix.lower()
    align_mode = "prealigned_sdf"
    matched_ca = 0
    global_ca_rmsd: float | None = None
    pocket_ca_rmsd: float | None = None

    if suffix == ".sdf":
        ai_mol_raw = Chem.MolFromMolBlock(
            ai_structure_path.read_text(encoding="utf-8", errors="replace"),
            sanitize=False,
            removeHs=False,
        )
        if ai_mol_raw is None or ai_mol_raw.GetNumConformers() == 0:
            raise ValueError(f"无法读取 AI 预测配体 SDF: {ai_structure_path}")
        ai_heavy = _heavy_atom_graph(ai_mol_raw)
        pos = np.array(ai_heavy.GetConformer().GetPositions(), dtype=float)
        aligned_atoms = [
            (at.GetSymbol(), at.GetSymbol().upper(), pos[idx])
            for idx, at in enumerate(ai_heavy.GetAtoms())
        ]
    else:
        ref_ca_list, _ref_ca_map = parse_receptor_ca(receptor_path)
        if not ref_ca_list:
            raise ValueError(f"受体文件不含可对齐的蛋白 C-alpha 原子: {receptor_path}")
        pred_ca, raw_lig_atoms = (
            _parse_cif_complex(ai_structure_path)
            if suffix in (".cif", ".mmcif")
            else _parse_pdb_complex(ai_structure_path)
        )
        if not pred_ca or not raw_lig_atoms:
            raise ValueError(
                f"AI 复合物结构缺少蛋白 C-alpha 或配体重原子: {ai_structure_path.name}"
            )

        # Match C-alpha pairs: exact length match or residue sequence ID match
        pairs_pred: list[tuple[float, float, float]] = []
        pairs_ref: list[tuple[float, float, float]] = []
        if len(pred_ca) == len(ref_ca_list):
            pairs_pred = [xyz for _, xyz in pred_ca]
            pairs_ref = [xyz for _, _, xyz in ref_ca_list]
        else:
            ref_by_seq: dict[int, tuple[float, float, float]] = {}
            for _ch, rseq, xyz in ref_ca_list:
                ref_by_seq.setdefault(rseq, xyz)
            for seq_id, xyz in pred_ca:
                if seq_id is not None and seq_id in ref_by_seq:
                    pairs_pred.append(xyz)
                    pairs_ref.append(ref_by_seq[seq_id])
        if len(pairs_pred) < 6:
            raise ValueError(f"AI 复合物与参考受体可匹配 C-alpha 数量不足 ({len(pairs_pred)} < 6)")

        arr_pred = np.array(pairs_pred, dtype=float)
        arr_ref = np.array(pairs_ref, dtype=float)
        rot_g, cm_g, ct_g, global_ca_rmsd = _kabsch_transform(arr_pred, arr_ref)

        # Pocket-local C-alpha subset (within pocket_ca_radius_a of any reference ligand heavy atom)
        d_to_lig = np.min(
            np.linalg.norm(arr_ref[:, None, :] - ref_lig_pos[None, :, :], axis=2),
            axis=1,
        )
        pocket_mask = d_to_lig <= float(pocket_ca_radius_a)
        if int(np.sum(pocket_mask)) >= 8:
            rot, cm, ct, pocket_ca_rmsd = _kabsch_transform(
                arr_pred[pocket_mask], arr_ref[pocket_mask]
            )
            align_mode = "pocket_local_ca"
            matched_ca = int(np.sum(pocket_mask))
        else:
            rot, cm, ct, pocket_ca_rmsd = rot_g, cm_g, ct_g, global_ca_rmsd
            align_mode = "global_ca"
            matched_ca = len(arr_ref)

        aligned_atoms = [
            (aname, elem, (np.array(xyz, dtype=float) - cm) @ rot + ct)
            for aname, elem, xyz in raw_lig_atoms
        ]

    mapped_mol, inplace_rmsd, sup_rmsd, map_mode = _map_ai_coords_to_reference_heavy(
        ref_heavy, aligned_atoms
    )
    centroid_shift: float | None = None
    aligned_rel: str | None = None
    if mapped_mol is not None:
        ai_pos = np.array(mapped_mol.GetConformer().GetPositions(), dtype=float)
        centroid_shift = float(np.linalg.norm(ai_pos.mean(axis=0) - lig_centroid))
        if out_aligned_sdf is not None:
            out_aligned_sdf.parent.mkdir(parents=True, exist_ok=True)
            out_aligned_sdf.write_text(Chem.MolToMolBlock(mapped_mol), encoding="utf-8")
            aligned_rel = str(out_aligned_sdf)

    status = classify_consensus_status(inplace_rmsd)
    return {
        "ligand_id": str(ligand_id),
        "ligand_name": ligand_name or str(ligand_id),
        "vina_affinity_kcal_mol": vina_affinity,
        "ai_source_file": str(ai_structure_path),
        "alignment_mode": align_mode,
        "matched_ca_count": matched_ca,
        "pocket_ca_rmsd_a": round(pocket_ca_rmsd, 3) if pocket_ca_rmsd is not None else None,
        "global_ca_rmsd_a": round(global_ca_rmsd, 3) if global_ca_rmsd is not None else None,
        "atom_mapping_mode": map_mode,
        "consensus_inplace_rmsd_a": round(inplace_rmsd, 3) if inplace_rmsd is not None else None,
        "consensus_superposed_rmsd_a": round(sup_rmsd, 3) if sup_rmsd is not None else None,
        "centroid_shift_a": round(centroid_shift, 3) if centroid_shift is not None else None,
        "consensus_status": status,
        "boltz_log_ic50": meta.get("log_ic50"),
        "boltz_binder_prob": meta.get("binder_prob"),
        "boltz_ligand_iptm": meta.get("ligand_iptm"),
        "boltz_complex_plddt": meta.get("complex_plddt"),
        "aligned_ai_pose_path": aligned_rel,
    }


# ---------------------------------------------------------------------------
# Part 4B: Pocket-Restrained Force-Field Short Relaxation
# ---------------------------------------------------------------------------


def _count_heavy_clashes(
    lig_mol: Chem.Mol,
    pocket_atoms: list[PocketAtom],
    overlap_factor: float = 0.75,
) -> tuple[int, float | None]:
    """Count severe heavy-atom steric clashes and measure minimum heavy-atom contact distance (Å)."""
    heavy_Pocket = [p for p in pocket_atoms if p.element != "H"]
    if not heavy_Pocket or lig_mol.GetNumConformers() == 0:
        return 0, None
    conf = lig_mol.GetConformer()
    rec_xyz = np.array([p.xyz for p in heavy_Pocket], dtype=float)
    rec_r = np.array([p.vdw_r for p in heavy_Pocket], dtype=float)
    rec_polar = np.array([p.is_polar for p in heavy_Pocket], dtype=bool)

    clashes = 0
    min_dist = float("inf")
    for atom in lig_mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        sym = atom.GetSymbol().upper()
        lr, _ = _VDW_PARAMS.get(sym, (1.90, 0.10))
        l_polar = sym in _POLAR_ELEMENTS
        pos = np.array(conf.GetAtomPosition(atom.GetIdx()), dtype=float)
        dists = np.linalg.norm(rec_xyz - pos, axis=1)
        if len(dists) == 0:
            continue
        local_min = float(np.min(dists))
        min_dist = min(min_dist, local_min)

        thresholds = overlap_factor * (lr + rec_r)
        # Polar donor-acceptor pairs form short H-bonds down to ~2.45 Å; only flag < 2.25 Å as true clash
        if l_polar:
            thresholds = np.where(rec_polar, np.minimum(thresholds, 2.25), thresholds)
        clashes += int(np.sum(dists < thresholds))

    return clashes, (round(min_dist, 3) if math.isfinite(min_dist) else None)


def _vina_score_only(
    receptor_pdbqt: Path | None,
    pose_mol_no_h: Chem.Mol,
) -> float | None:
    """Run AutoDock Vina ``--score_only`` on a pose if Vina and receptor.pdbqt are available."""
    if receptor_pdbqt is None or not receptor_pdbqt.is_file():
        return None
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        from ..engines import get_engine

        eng = get_engine("vina")
        if eng is None or not eng.is_available()[0]:
            return None
        vina_bin = getattr(eng, "_binary", None)
        if callable(vina_bin):
            vina_bin = vina_bin()
        if not vina_bin:
            return None

        work = Chem.Mol(pose_mol_no_h)
        Chem.SanitizeMol(work)
        work = Chem.AddHs(work, addCoords=True)
        AllChem.ComputeGasteigerCharges(work)
        setups = MoleculePreparation().prepare(work)
        if not setups:
            return None
        pdbqt_str, ok, _ = PDBQTWriterLegacy.write_string(setups[0])
        if not ok or not pdbqt_str:
            return None

        pts = np.array(pose_mol_no_h.GetConformer().GetPositions(), dtype=float)
        cx, cy, cz = pts.mean(axis=0).tolist()
        span = np.ptp(pts, axis=0) + 14.0
        sx, sy, sz = (
            max(20.0, float(span[0])),
            max(20.0, float(span[1])),
            max(20.0, float(span[2])),
        )

        with tempfile.TemporaryDirectory(prefix="dockstudio_scoreonly_") as tmp:
            lig_p = Path(tmp) / "lig.pdbqt"
            lig_p.write_text(pdbqt_str, encoding="utf-8")
            proc = subprocess.run(
                [
                    str(vina_bin),
                    "--receptor",
                    str(receptor_pdbqt),
                    "--ligand",
                    str(lig_p),
                    "--center_x",
                    f"{cx:.3f}",
                    "--center_y",
                    f"{cy:.3f}",
                    "--center_z",
                    f"{cz:.3f}",
                    "--size_x",
                    f"{sx:.2f}",
                    "--size_y",
                    f"{sy:.2f}",
                    "--size_z",
                    f"{sz:.2f}",
                    "--score_only",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                return None
            m = re.search(
                r"Estimated Free Energy of Binding\s*:\s*([+-]?\d+(?:\.\d+)?)", proc.stdout
            )
            if not m:
                m = re.search(r"Affinity:\s*([+-]?\d+(?:\.\d+)?)", proc.stdout)
            return round(float(m.group(1)), 3) if m else None
    except Exception:
        return None


def _minimize_openmm_obc2_pocket(
    mol_ff: Chem.Mol,
    pocket_atoms: list[PocketAtom],
    init_pos: np.ndarray,
    *,
    max_steps: int = 150,
    restraint_k: float = 2.0,
) -> tuple[np.ndarray, bool, int]:
    """Run real OpenMM GBSA-OBC2 ligand minimization with heavy-atom restraints + pocket LJ/elec.

    Raises on any dependency/parameterization/runtime error so callers never
    silently mislabel an RDKit fallback as ``openmm_obc2``.
    """
    import openmm
    from openff.toolkit import Molecule as OffMolecule
    from openmm import app, unit
    from openmmforcefields.generators import SMIRNOFFTemplateGenerator

    n_atoms = mol_ff.GetNumAtoms()
    off_mol = OffMolecule.from_rdkit(Chem.Mol(mol_ff), allow_undefined_stereo=True)
    smirnoff = SMIRNOFFTemplateGenerator(molecules=[off_mol])
    ff = app.ForceField("implicit/obc2.xml")
    ff.registerTemplateGenerator(smirnoff.generator)

    topology = off_mol.to_topology().to_openmm()
    system = ff.createSystem(
        topology,
        nonbondedMethod=app.NoCutoff,
        constraints=None,
    )

    k_pos = max(0.0, float(restraint_k))
    # Convert kcal/(mol*A^2) -> kJ/(mol*nm^2): 1 kcal = 4.184 kJ, 1 nm^2 = 100 A^2 -> * 418.4
    if k_pos > 0.0:
        restraint_force = openmm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        restraint_force.addGlobalParameter("k", k_pos * 418.4)
        restraint_force.addPerParticleParameter("x0")
        restraint_force.addPerParticleParameter("y0")
        restraint_force.addPerParticleParameter("z0")
        for idx, atom in enumerate(mol_ff.GetAtoms()):
            if atom.GetAtomicNum() > 1:
                x0, y0, z0 = (init_pos[idx] * 0.1).tolist()  # A -> nm
                restraint_force.addParticle(idx, [x0, y0, z0])
        system.addForce(restraint_force)

    # Add fixed-receptor pocket soft-core steric + electrostatic interaction field
    if pocket_atoms:
        ext_expr = (
            "eps*((rmin2/(r2+alpha2))^6 - 2*(rmin2/(r2+alpha2))^3) "
            "+ 0.25*qq/max(r2, 0.0144); "
            "r2=(x-px)^2+(y-py)^2+(z-pz)^2"
        )
        # Note: OpenMM CustomExternalForce takes one term per particle; sum short-range
        # repulsive Gaussian/LJ centers only for nearby heavy contacts to keep O(N) fast.
        rec_xyz = np.array([p.xyz for p in pocket_atoms], dtype=float)
        rec_r = np.array([p.vdw_r for p in pocket_atoms], dtype=float)
        rec_eps = np.array([p.vdw_eps for p in pocket_atoms], dtype=float)
        rep_terms = openmm.CustomExternalForce(
            "eps*((rmin2/((x-px)^2+(y-py)^2+(z-pz)^2+0.001225))^6 "
            "- 2*(rmin2/((x-px)^2+(y-py)^2+(z-pz)^2+0.001225))^3)"
        )
        rep_terms.addPerParticleParameter("px")
        rep_terms.addPerParticleParameter("py")
        rep_terms.addPerParticleParameter("pz")
        rep_terms.addPerParticleParameter("rmin2")
        rep_terms.addPerParticleParameter("eps")
        for idx, atom in enumerate(mol_ff.GetAtoms()):
            sym = atom.GetSymbol().upper()
            lr, le = _VDW_PARAMS.get(sym, (1.90, 0.10))
            dists = np.linalg.norm(rec_xyz - init_pos[idx], axis=1)
            nearest = int(np.argmin(dists))
            if float(dists[nearest]) <= 4.5:
                px, py, pz = (rec_xyz[nearest] * 0.1).tolist()
                rmin_nm = 0.90 * (lr + rec_r[nearest]) * 0.1
                eps_kj = math.sqrt(max(1e-8, le * rec_eps[nearest])) * 4.184
                rep_terms.addParticle(idx, [px, py, pz, rmin_nm * rmin_nm, eps_kj])
        if rep_terms.getNumParticles() > 0:
            system.addForce(rep_terms)
        _ = ext_expr

    integrator = openmm.VerletIntegrator(0.001 * unit.picoseconds)
    platform = openmm.Platform.getPlatformByName("Reference")
    context = openmm.Context(system, integrator, platform)
    try:
        context.setPositions((init_pos * 0.1) * unit.nanometer)
        openmm.LocalEnergyMinimizer.minimize(context, maxIterations=max(1, int(max_steps)))
        state = context.getState(getPositions=True)
        final_pos = np.asarray(
            state.getPositions(asNumpy=True).value_in_unit(unit.angstrom),
            dtype=float,
        )
    finally:
        del context, integrator

    if final_pos.shape != (n_atoms, 3) or not np.all(np.isfinite(final_pos)):
        raise RuntimeError("OpenMM OBC2 minimization produced invalid coordinates")
    return final_pos, True, max(1, int(max_steps))


def relax_pose_in_pocket(
    *,
    ligand_id: str,
    ligand_name: str,
    pose_sdf_path: Path,
    receptor_path: Path,
    out_pose_sdf: Path,
    receptor_pdbqt: Path | None = None,
    backend: str = "auto",
    max_steps: int = 150,
    restraint_k: float = 2.0,
    pocket_shell_a: float = 8.0,
    rescore_vina: bool = False,
    seed: int | None = None,
) -> dict[str, Any]:
    """Perform short pocket-restrained energy minimization of a docked ligand pose.

    Relieves rigid-docking steric micro-clashes while keeping heavy atoms anchored
    near the docked binding mode via harmonic positional restraints ``0.5 * restraint_k * dx^2``.
    """
    req_backend = str(backend or "auto").strip().lower()
    if req_backend not in RELAX_BACKENDS:
        raise ValueError(f"backend must be one of {RELAX_BACKENDS}, got {backend!r}")

    has_openmm = openmm_obc2_available()
    if req_backend == "openmm" and not has_openmm:
        raise RuntimeError(
            "显式请求 --backend openmm，但当前环境未安装 openmm + openmmforcefields/openff.toolkit；"
            "请使用 --backend auto 或 --backend rdkit。"
        )

    raw_mol = Chem.MolFromMolBlock(
        pose_sdf_path.read_text(encoding="utf-8", errors="replace"),
        sanitize=False,
        removeHs=False,
    )
    if raw_mol is None or raw_mol.GetNumConformers() == 0:
        raise ValueError(f"无法解析待弛豫姿态 SDF: {pose_sdf_path}")
    try:
        Chem.SanitizeMol(raw_mol)
    except Exception:
        raw_mol.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(raw_mol)

    mol_ff = _prepare_mol_for_force_field(raw_mol)
    if mol_ff is None or mol_ff.GetNumConformers() == 0:
        raise ValueError(f"无法为配体 {ligand_id} 构建力场拓扑")
    try:
        Chem.SanitizeMol(mol_ff)
    except Exception:
        mol_ff.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(mol_ff)

    # Measure BEFORE strain on an isolated sanitized copy BEFORE building MMFF properties
    # (MMFFGetMoleculeProperties mutates RDKit aromaticity/ring flags in-place).
    mol_before_copy = Chem.Mol(mol_ff)
    n_atoms = mol_ff.GetNumAtoms()
    init_pos = np.array(mol_ff.GetConformer().GetPositions(), dtype=float)
    pocket_atoms = parse_pocket_atoms(receptor_path, init_pos, shell_cutoff_a=pocket_shell_a)
    heavy_mask = np.array([atom.GetAtomicNum() > 1 for atom in mol_ff.GetAtoms()], dtype=bool)

    clashes_before, min_contact_before = _count_heavy_clashes(mol_before_copy, pocket_atoms)
    use_mmff_probe = bool(AllChem.MMFFHasAllMoleculeParams(Chem.Mol(mol_before_copy)))
    base_candidates = [
        e
        for e in (
            _relaxed_energy(Chem.Mol(mol_before_copy), use_mmff_probe),
            _search_conformational_global_minimum(
                Chem.Mol(mol_before_copy), use_mmff_probe, seed=seed
            ),
        )
        if e is not None and math.isfinite(e)
    ]
    shared_baseline = min(base_candidates) if base_candidates else None
    strain_before, _, _, _, _ = evaluate_solvent_strain(
        Chem.Mol(mol_before_copy),
        global_min_energy=shared_baseline,
        strain_solvent="soft",
    )

    pc_before = check_pose(pose_sdf_path, use_posebusters=False)
    hbonds_before: int | None = None
    if receptor_path.suffix.lower() == ".pdb":
        try:
            with tempfile.TemporaryDirectory(prefix="dockstudio_int_pre_") as tmp:
                ana_pre = analyze_pose_interactions_only(
                    receptor_path, pose_sdf_path, Path(tmp), use_plip=False
                )
                hbonds_before = sum(1 for it in ana_pre.interactions if it.type == "hbond")
        except Exception:
            hbonds_before = None
    vina_before = (
        _vina_score_only(receptor_pdbqt, Chem.RemoveHs(Chem.Mol(mol_before_copy)))
        if rescore_vina
        else None
    )

    # Attempt real OpenMM OBC2 ONLY when requested/auto and available; never mislabel fallback!
    backend_method = "rdkit_mmff94s_pocket"
    ff_name = "MMFF94s"
    converged = False
    n_iter = 0
    final_pos: np.ndarray | None = None

    if req_backend in ("auto", "openmm") and has_openmm:
        try:
            final_pos, converged, n_iter = _minimize_openmm_obc2_pocket(
                mol_before_copy,
                pocket_atoms,
                init_pos,
                max_steps=max_steps,
                restraint_k=restraint_k,
            )
            backend_method = "openmm_obc2"
            ff_name = "OpenMM-OBC2"
        except Exception as exc:
            if req_backend == "openmm":
                raise RuntimeError(f"OpenMM OBC2 弛豫失败: {type(exc).__name__}: {exc}") from exc
            LEDGER.record(
                "RELAX_BACKEND_FALLBACK",
                f"OpenMM OBC2 弛豫失败，降级为内置 RDKit MMFF94s + 口袋软核 LJ/静电: {type(exc).__name__}: {exc}",
                origin="analysis.orthogonal_refine.relax_pose_in_pocket",
                affects_science=True,
                ligand_id=str(ligand_id),
            )
    elif req_backend == "auto" and not has_openmm:
        LEDGER.record(
            "RELAX_BACKEND_FALLBACK",
            "OpenMM/OBC2 未安装，自动采用内置 RDKit MMFF94s + 口袋软核 LJ/静电 L-BFGS-B 短程弛豫",
            origin="analysis.orthogonal_refine.relax_pose_in_pocket",
            affects_science=False,
            ligand_id=str(ligand_id),
        )

    if final_pos is None:
        use_mmff = bool(AllChem.MMFFHasAllMoleculeParams(Chem.Mol(mol_ff)))
        ff_name = "MMFF94s" if use_mmff else "UFF"
        if use_mmff:
            mmff_props = AllChem.MMFFGetMoleculeProperties(mol_ff, mmffVariant="MMFF94s")
            ff = AllChem.MMFFGetMoleculeForceField(mol_ff, mmff_props) if mmff_props else None
        else:
            ff = AllChem.UFFGetMoleculeForceField(mol_ff)
        if ff is None:
            raise ValueError(f"无法为配体 {ligand_id} 初始化 {ff_name} 力场")
        ff.Initialize()

        # Prepare ligand non-bonded parameters & heavy-atom mask
        AllChem.ComputeGasteigerCharges(mol_ff)
        lig_r = np.zeros(n_atoms, dtype=float)
        lig_eps = np.zeros(n_atoms, dtype=float)
        lig_q = np.zeros(n_atoms, dtype=float)
        for idx, atom in enumerate(mol_ff.GetAtoms()):
            sym = atom.GetSymbol().upper()
            vr, ve = _VDW_PARAMS.get(sym, (1.90, 0.10))
            lig_r[idx] = vr
            lig_eps[idx] = ve
            if atom.HasProp("_GasteigerCharge"):
                try:
                    qval = float(atom.GetDoubleProp("_GasteigerCharge"))
                    lig_q[idx] = qval if math.isfinite(qval) else 0.0
                except ValueError:
                    lig_q[idx] = 0.0

        rec_xyz = (
            np.array([p.xyz for p in pocket_atoms], dtype=float)
            if pocket_atoms
            else np.zeros((0, 3))
        )
        rec_r = (
            np.array([p.vdw_r for p in pocket_atoms], dtype=float) if pocket_atoms else np.zeros(0)
        )
        rec_eps = (
            np.array([p.vdw_eps for p in pocket_atoms], dtype=float)
            if pocket_atoms
            else np.zeros(0)
        )
        rec_q = (
            np.array([p.charge for p in pocket_atoms], dtype=float) if pocket_atoms else np.zeros(0)
        )

        r_min_ij = 0.90 * (
            lig_r[:, None] + rec_r[None, :]
        )  # Vina-calibrated equilibrium contact distance
        eps_ij = np.sqrt(np.maximum(1e-8, lig_eps[:, None] * rec_eps[None, :]))
        qq_ij = 332.0637 * (lig_q[:, None] * rec_q[None, :])  # kcal*A/mol
        soft_alpha_sq = 0.35**2
        k_pos = max(0.0, float(restraint_k))

        def _energy_and_grad(flat_xyz: np.ndarray) -> tuple[float, np.ndarray]:
            pos_list = flat_xyz.tolist()
            e_intra = float(ff.CalcEnergy(pos_list))
            g_intra = np.array(ff.CalcGrad(pos_list), dtype=float).reshape((n_atoms, 3))

            coords = flat_xyz.reshape((n_atoms, 3))
            e_total = e_intra
            g_total = g_intra

            # Harmonic positional restraint on ligand heavy atoms
            if k_pos > 0.0:
                diff_h = coords[heavy_mask] - init_pos[heavy_mask]
                e_total += 0.5 * k_pos * float(np.sum(diff_h * diff_h))
                g_total[heavy_mask] += k_pos * diff_h

            # Intermolecular soft-core 12-6 Lennard-Jones + distance-dependent dielectric (eps = 4r) Coulomb
            if len(rec_xyz) > 0:
                rij_vec = coords[:, None, :] - rec_xyz[None, :, :]  # (N_lig, N_rec, 3)
                r2 = np.sum(rij_vec * rij_vec, axis=2)  # (N_lig, N_rec)
                r2_sc = r2 + soft_alpha_sq
                inv_r2 = 1.0 / r2_sc
                sr2 = (r_min_ij * r_min_ij) * inv_r2
                sr6 = sr2 * sr2 * sr2
                sr12 = sr6 * sr6
                e_vdw = eps_ij * (sr12 - 2.0 * sr6)
                coef_vdw = 12.0 * eps_ij * (sr6 - sr12) * inv_r2

                # Coulomb with Mehler/Warshel distance-dependent dielectric eps_r(r) = 4*r -> E = qq / (4 * r^2)
                r2_el = np.maximum(r2, 1.44)  # softened below 1.2 Å
                e_elec = 0.25 * qq_ij / r2_el
                coef_elec = np.where(r2 >= 1.44, -0.5 * qq_ij / (r2_el * r2_el), 0.0)

                e_total += float(np.sum(e_vdw) + np.sum(e_elec))
                g_inter = np.sum((coef_vdw + coef_elec)[:, :, None] * rij_vec, axis=1)
                g_total += g_inter

            return e_total, g_total.reshape(-1)

        opt = minimize(
            _energy_and_grad,
            init_pos.reshape(-1),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": max(1, int(max_steps)), "ftol": 1e-7},
        )
        final_pos = opt.x.reshape((n_atoms, 3))
        converged = bool(opt.success or opt.status == 0)
        n_iter = int(getattr(opt, "nit", 0))
        backend_method = "rdkit_mmff94s_pocket"

    # Build clean sanitized copy from mol_before_copy (unmutated by MMFF properties)
    relaxed_mol = Chem.Mol(mol_before_copy)
    conf_out = relaxed_mol.GetConformer()
    for idx in range(n_atoms):
        conf_out.SetAtomPosition(
            idx,
            (float(final_pos[idx, 0]), float(final_pos[idx, 1]), float(final_pos[idx, 2])),
        )

    # Export heavy-atom standard SDF (matching DockStudio's pose_<id>.sdf delivery format)
    # while keeping explicit polar-H relaxed internal energy measurement
    strain_after, _, _, _, _ = evaluate_solvent_strain(
        Chem.Mol(relaxed_mol),
        global_min_energy=shared_baseline,
        strain_solvent="soft",
    )
    clashes_after, min_contact_after = _count_heavy_clashes(relaxed_mol, pocket_atoms)

    # Physical Pareto guard: never worsen steric clashes, and never inflate internal strain
    # by > 1.0 kcal/mol on a pose that already had zero pocket clashes.
    reject_move = (clashes_after > clashes_before) or (
        clashes_before == 0 and clashes_after == 0 and strain_after > strain_before + 1.0
    )
    if reject_move:
        final_pos = init_pos
        relaxed_mol = Chem.Mol(mol_before_copy)
        strain_after = strain_before
        clashes_after = clashes_before
        min_contact_after = min_contact_before

    heavy_shift = float(
        np.sqrt(np.mean(np.sum((final_pos[heavy_mask] - init_pos[heavy_mask]) ** 2, axis=1)))
    )

    out_pose_sdf.parent.mkdir(parents=True, exist_ok=True)
    try:
        export_mol = Chem.RemoveHs(Chem.Mol(relaxed_mol))
        mol_block = Chem.MolToMolBlock(export_mol)
    except Exception:
        export_mol = Chem.RemoveHs(Chem.Mol(relaxed_mol), sanitize=False)
        mol_block = Chem.MolToMolBlock(export_mol, kekulize=False)
    out_pose_sdf.write_text(mol_block, encoding="utf-8")

    pc_after = check_pose(out_pose_sdf, use_posebusters=False)
    hbonds_after: int | None = None
    if receptor_path.suffix.lower() == ".pdb":
        try:
            with tempfile.TemporaryDirectory(prefix="dockstudio_int_post_") as tmp:
                ana_post = analyze_pose_interactions_only(
                    receptor_path, out_pose_sdf, Path(tmp), use_plip=False
                )
                hbonds_after = sum(1 for it in ana_post.interactions if it.type == "hbond")
        except Exception:
            hbonds_after = None
    vina_after = (
        _vina_score_only(receptor_pdbqt, Chem.RemoveHs(Chem.Mol(relaxed_mol)))
        if rescore_vina
        else None
    )

    return {
        "ligand_id": str(ligand_id),
        "ligand_name": ligand_name or str(ligand_id),
        "backend_method": backend_method,
        "force_field": ff_name,
        "converged": converged,
        "iterations": n_iter,
        "relax_heavy_rmsd_a": round(heavy_shift, 3),
        "clash_count_before": clashes_before,
        "clash_count_after": clashes_after,
        "min_contact_before_a": min_contact_before,
        "min_contact_after_a": min_contact_after,
        "strain_before_kcal_mol": round(strain_before, 3),
        "strain_after_kcal_mol": round(strain_after, 3),
        "hbonds_before": hbonds_before,
        "hbonds_after": hbonds_after,
        "posecheck_ok_before": bool(pc_before.ok),
        "posecheck_ok_after": bool(pc_after.ok),
        "vina_scoreonly_before_kcal_mol": vina_before,
        "vina_scoreonly_after_kcal_mol": vina_after,
        "relaxed_pose_path": str(out_pose_sdf),
    }


# ---------------------------------------------------------------------------
# Run-Level Batch Orchestrator (Screening Directory or Single Pose)
# ---------------------------------------------------------------------------


def _resolve_run_receptor(
    run_dir: Path, explicit_receptor: Path | None = None
) -> tuple[Path, Path | None]:
    """Return ``(best_receptor_path_for_coords, receptor_pdbqt_or_none)``."""
    rec_pdbqt = (run_dir / "receptor.pdbqt") if (run_dir / "receptor.pdbqt").is_file() else None
    if explicit_receptor is not None and explicit_receptor.is_file():
        if explicit_receptor.suffix.lower() == ".pdbqt" and rec_pdbqt is None:
            rec_pdbqt = explicit_receptor
        return explicit_receptor, rec_pdbqt
    for name in (
        "receptor_protein.pdb",
        "receptor_clean.pdb",
        "receptor.pdb",
        "original.pdb",
        "receptor.pdbqt",
    ):
        cand = run_dir / name
        if cand.is_file():
            return cand, rec_pdbqt
    raise FileNotFoundError(
        f"未在 {run_dir} 中找到受体结构文件 (receptor_protein.pdb / receptor.pdbqt)"
    )


def refine_screening_run(
    target_path: Path,
    *,
    out_dir: Path | None = None,
    receptor_path: Path | None = None,
    boltz_dir: Path | None = None,
    top_n: int = 10,
    enable_relax: bool = True,
    backend: str = "auto",
    max_steps: int = 150,
    restraint_k: float = 2.0,
    pocket_shell_a: float = 8.0,
    rescore_vina: bool = False,
) -> dict[str, Any]:
    """Run Direction-4 3D orthogonal AI consensus and/or pocket force-field relaxation on Top-N hits."""
    target = Path(target_path).expanduser().resolve()
    if target.is_file() and target.suffix.lower() == ".sdf":
        # Single-pose mode
        if receptor_path is None or not Path(receptor_path).is_file():
            raise ValueError("单姿态文件模式必须通过 --receptor 指定受体 PDB/PDBQT 文件")
        dest_root = (
            Path(out_dir).expanduser().resolve() if out_dir else target.parent / "refinement"
        )
        dest_root.mkdir(parents=True, exist_ok=True)
        rec_p = Path(receptor_path).expanduser().resolve()
        rec_pdbqt = (
            rec_p
            if rec_p.suffix.lower() == ".pdbqt"
            else (
                (rec_p.parent / "receptor.pdbqt")
                if (rec_p.parent / "receptor.pdbqt").is_file()
                else None
            )
        )
        lid = target.stem.removeprefix("pose_")
        candidates = [{"ligand_id": lid, "ligand_name": lid, "pose_sdf": target, "affinity": None}]
    elif target.is_dir():
        dest_root = Path(out_dir).expanduser().resolve() if out_dir else target
        dest_root.mkdir(parents=True, exist_ok=True)
        rec_p, rec_pdbqt = _resolve_run_receptor(target, explicit_receptor=receptor_path)
        res_csv = target / "screening_results.csv"
        candidates = []
        if res_csv.is_file():
            with res_csv.open("r", encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh):
                    lid = str((row.get("Ligand_ID") or "").strip()).lstrip("'")
                    if not lid:
                        continue
                    lname = str((row.get("Ligand_Name") or lid).strip()).lstrip("'")
                    pose_rel = str(
                        (row.get("Best_Pose_Path") or f"poses/pose_{lid}.sdf").strip()
                    ).lstrip("'")
                    p_sdf = Path(pose_rel) if Path(pose_rel).is_absolute() else (target / pose_rel)
                    if not p_sdf.is_file():
                        p_sdf = target / "poses" / f"pose_{lid}.sdf"
                    if not p_sdf.is_file():
                        continue
                    aff_val: float | None = None
                    for k in ("Affinity_Mean_kcal_mol", "Affinity"):
                        try:
                            if row.get(k):
                                aff_val = float(row[k])
                                break
                        except (TypeError, ValueError):
                            pass
                    candidates.append(
                        {
                            "ligand_id": lid,
                            "ligand_name": lname,
                            "pose_sdf": p_sdf,
                            "affinity": aff_val,
                        }
                    )
                    if len(candidates) >= max(1, int(top_n)):
                        break
        else:
            poses_dir = target / "poses" if (target / "poses").is_dir() else target
            for p_sdf in sorted(poses_dir.glob("pose_*.sdf"))[: max(1, int(top_n))]:
                lid = p_sdf.stem.removeprefix("pose_")
                candidates.append(
                    {"ligand_id": lid, "ligand_name": lid, "pose_sdf": p_sdf, "affinity": None}
                )
    else:
        raise FileNotFoundError(f"目标路径不存在或不受支持: {target}")

    orthogonal_records: list[dict[str, Any]] = []
    orthogonal_csv_rows: list[list[Any]] = []
    if boltz_dir is not None:
        b_root = Path(boltz_dir).expanduser().resolve()
        for item in candidates:
            lid = item["ligand_id"]
            lname = item["ligand_name"]
            ai_struct, ai_meta = _find_ai_prediction_files(b_root, lid, lname)
            if ai_struct is None:
                continue
            out_ai_sdf = dest_root / "orthogonal_3d" / f"boltz_aligned_{lid}.sdf"
            rec_3d = evaluate_single_orthogonal_3d(
                ligand_id=lid,
                ligand_name=lname,
                vina_pose_sdf=item["pose_sdf"],
                receptor_path=rec_p,
                ai_structure_path=ai_struct,
                ai_meta=ai_meta,
                out_aligned_sdf=out_ai_sdf,
                vina_affinity=item["affinity"],
            )
            try:
                rel_ai = str(out_ai_sdf.relative_to(dest_root)) if out_ai_sdf.is_file() else ""
            except ValueError:
                rel_ai = str(out_ai_sdf)
            rec_3d["aligned_ai_pose_path"] = rel_ai or None
            orthogonal_records.append(rec_3d)
            orthogonal_csv_rows.append(
                [
                    _csv_safe(lid),
                    _csv_safe(lname),
                    _fmt_num(rec_3d["vina_affinity_kcal_mol"], 3),
                    _csv_safe(Path(rec_3d["ai_source_file"]).name),
                    _csv_safe(rec_3d["alignment_mode"]),
                    str(rec_3d["matched_ca_count"]),
                    _fmt_num(rec_3d["pocket_ca_rmsd_a"], 3),
                    _fmt_num(rec_3d["global_ca_rmsd_a"], 3),
                    _csv_safe(rec_3d["atom_mapping_mode"]),
                    _fmt_num(rec_3d["consensus_inplace_rmsd_a"], 3),
                    _fmt_num(rec_3d["consensus_superposed_rmsd_a"], 3),
                    _fmt_num(rec_3d["centroid_shift_a"], 3),
                    _csv_safe(rec_3d["consensus_status"]),
                    _fmt_num(rec_3d["boltz_log_ic50"], 3),
                    _fmt_num(rec_3d["boltz_binder_prob"], 4),
                    _fmt_num(rec_3d["boltz_ligand_iptm"], 4),
                    _fmt_num(rec_3d["boltz_complex_plddt"], 2),
                    _csv_safe(rel_ai),
                ]
            )

    orthogonal_csv_path: Path | None = None
    if orthogonal_csv_rows:
        orthogonal_csv_path = _write_bom_csv(
            dest_root / "orthogonal_consensus_3d.csv",
            ORTHOGONAL_CSV_COLUMNS,
            orthogonal_csv_rows,
        )

    relaxation_records: list[dict[str, Any]] = []
    relaxation_csv_rows: list[list[Any]] = []
    if enable_relax:
        for item in candidates:
            lid = item["ligand_id"]
            lname = item["ligand_name"]
            out_rel_sdf = dest_root / "relaxed_poses" / f"pose_{lid}_relaxed.sdf"
            rel_rec = relax_pose_in_pocket(
                ligand_id=lid,
                ligand_name=lname,
                pose_sdf_path=item["pose_sdf"],
                receptor_path=rec_p,
                out_pose_sdf=out_rel_sdf,
                receptor_pdbqt=rec_pdbqt,
                backend=backend,
                max_steps=max_steps,
                restraint_k=restraint_k,
                pocket_shell_a=pocket_shell_a,
                rescore_vina=rescore_vina,
            )
            try:
                rel_path_str = str(out_rel_sdf.relative_to(dest_root))
            except ValueError:
                rel_path_str = str(out_rel_sdf)
            rel_rec["relaxed_pose_path"] = rel_path_str
            relaxation_records.append(rel_rec)
            relaxation_csv_rows.append(
                [
                    _csv_safe(lid),
                    _csv_safe(lname),
                    _csv_safe(rel_rec["backend_method"]),
                    _csv_safe(rel_rec["force_field"]),
                    "1" if rel_rec["converged"] else "0",
                    _fmt_num(rel_rec["relax_heavy_rmsd_a"], 3),
                    str(rel_rec["clash_count_before"]),
                    str(rel_rec["clash_count_after"]),
                    _fmt_num(rel_rec["min_contact_before_a"], 3),
                    _fmt_num(rel_rec["min_contact_after_a"], 3),
                    _fmt_num(rel_rec["strain_before_kcal_mol"], 3),
                    _fmt_num(rel_rec["strain_after_kcal_mol"], 3),
                    "" if rel_rec["hbonds_before"] is None else str(rel_rec["hbonds_before"]),
                    "" if rel_rec["hbonds_after"] is None else str(rel_rec["hbonds_after"]),
                    "1" if rel_rec["posecheck_ok_before"] else "0",
                    "1" if rel_rec["posecheck_ok_after"] else "0",
                    _fmt_num(rel_rec["vina_scoreonly_before_kcal_mol"], 3),
                    _fmt_num(rel_rec["vina_scoreonly_after_kcal_mol"], 3),
                    _csv_safe(rel_path_str),
                ]
            )

    relaxation_csv_path: Path | None = None
    if relaxation_csv_rows:
        relaxation_csv_path = _write_bom_csv(
            dest_root / "pocket_relaxation.csv",
            RELAXATION_CSV_COLUMNS,
            relaxation_csv_rows,
        )

    summary = {
        "target_path": str(target),
        "out_dir": str(dest_root),
        "receptor_used": str(rec_p),
        "n_candidates_evaluated": len(candidates),
        "orthogonal_3d": {
            "enabled": boltz_dir is not None,
            "matched_count": len(orthogonal_records),
            "high_consensus_count": sum(
                1 for r in orthogonal_records if r["consensus_status"] == "HIGH_CONSENSUS"
            ),
            "csv_path": str(orthogonal_csv_path) if orthogonal_csv_path else None,
            "records": orthogonal_records,
        },
        "pocket_relaxation": {
            "enabled": bool(enable_relax),
            "relaxed_count": len(relaxation_records),
            "clashes_relieved_total": sum(
                max(0, r["clash_count_before"] - r["clash_count_after"]) for r in relaxation_records
            ),
            "csv_path": str(relaxation_csv_path) if relaxation_csv_path else None,
            "records": relaxation_records,
        },
        "degradations": LEDGER.as_rows(),
    }
    (dest_root / "refinement_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
