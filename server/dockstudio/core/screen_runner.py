"""3-Tier Hierarchical High-Throughput Virtual Screening (HTVS) Runner.

Implements:
1. 3-Tier Funnel Scheduling:
   - Tier 1: HTVS Fast (exhaustiveness=4 / GPU fast pass, SILE top 15% filter).
     Depth is configurable (P1-10 ``ScreeningConfig.tier1_exhaustiveness`` /
     ``--tier1-exhaustiveness``; ``--tier1-fast`` pins it back to 4).  The
     default stays 4: on Uni-Dock, 8 maps to ``--search_mode balance`` and costs
     ~3x the GPU time per molecule for a ranking change the external ruler
     cannot see (``docs/bench/2026-12-02-tier1-depth-results.json``).
   - Tier 2: SP Balanced (exhaustiveness=8/16, 3-seed convergence QC, top 2% filter)
   - Tier 3: XP Rescoring & Rigor (MMFF94s strain energy, GNINA CNN score, IFP anchor matching,
             ECR consensus ranking, and Murcko scaffold Butina clustering)
2. Multi-Core Concurrency & GPU Batch Dispatch:
   - Worker pool W = max(1, floor(C_total / cpu_per_job)) for CPU execution, capped at molecule count
   - Native dock_batch() dispatch for GPU Uni-Dock execution
3. Checkpoint & Resume:
   - Incremental streaming JSONL checkpoint (checkpoint.jsonl)
   - Zero-loss continuation on restart with resume=True
4. Funnel Stage Accounting:
   - Complete loss tracking strictly matching /verify T5 mass conservation
   - Formula-safe screening_results.csv and standard funnel.csv export

``screening_results.csv`` column contract (P1-8):

* The legacy 26 columns keep their names and order; P1 columns are appended.
* **``Rank`` is the ECR composite rank, NOT the affinity rank.**  ECR blends
  affinity, SILE, CNN score and anchor match, so a molecule can top the composite
  leaderboard while ranking lower on pure binding energy.  Use
  ``Rank_By_Affinity`` for the affinity leaderboard.
* Ranking is **dual-track**: ``Track`` is ``parent`` or ``aglycone`` and
  ``Rank_By_Affinity`` / ``Rank_By_ECR`` restart at 1 inside each track, so TCM
  aglycones never push parent glycosides out of the visible top of the table.
* The file is UTF-8 **with BOM** and fully quoted (``csv.QUOTE_ALL``): Excel would
  otherwise turn a numeric-looking id (``40091e33``) into ``4.01E+37`` and break
  the join key.  Text ids are still formula-injection neutralised by
  :func:`_csv_safe`; the ``="id"`` trick is deliberately not used.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from rdkit import Chem
from rdkit.Chem import AllChem

from ..analysis.interactions import (
    analyze_pose_interactions_only,
    plip_available,
)
from ..analysis.posecheck import check_pose, geometry_defect_gate_status
from ..analysis.scoring_rigor import (
    STRAIN_MODE_VETO,
    assign_clusters_to_candidates,
    compute_exponential_consensus_ranking,
    compute_ligand_efficiencies,
    compute_multiseed_convergence,
    evaluate_anchor_motifs,
    evaluate_solvent_strain,
    evaluate_strain_verdict,
    resolve_ecr_profile_weights,
    resolve_ecr_sigma,
)
from ..engines import DockEngine, get_engine
from ..engines.base import (
    GNINA_CNN_MISSING,
    GNINA_RESCORE_UNAVAILABLE,
    BaseEngine,
    marker,
)
from ..engines.cuda_env import apply_gpu_id
from ..engines.unidock import search_mode_for_exhaustiveness
from ..engines.vina import VinaEngine
from ..logging import get_logger
from ..models import (
    ANCHOR_KIND_TO_INTERACTION_TYPES,
    TCM_TRACK_AGLYCONE,
    TCM_TRACK_DUAL,
    TCM_TRACK_GLYCOSIDE,
    TCM_TRACK_NON_GLYCOSIDE,
    Box,
    DockParams,
    DockResult,
    PreparedLibrary,
    PreparedLigand,
    PreparedReceptor,
    ScreeningCandidateRow,
    ScreeningConfig,
    ScreeningFunnelReport,
    parse_flex_residues,
    parse_typed_anchor,
)
from ..prep.macrocycle import (
    TEMPLATE_MAP_ATOM_COUNT,
    TEMPLATE_MAP_NO_GEOMETRY,
    TEMPLATE_MAP_NOT_UNIQUE,
    decide_macrocycle_pose_restore,
    engine_for_ligand,
    is_macrocycle,
    mode_uses_vina_only,
    normalize_macrocycle_mode,
    pdbqt_has_glue_atoms,
    restore_with_template_connectivity,
    routing_audit_fields,
    routing_explanation,
    write_closed_ring_sdf,
)
from ..seeds import generate_seed, generate_seeds

log = get_logger("core.screen_runner")


# ---------------------------------------------------------------------------
# Worker Pool Allocation
# ---------------------------------------------------------------------------


def calculate_worker_pool_size(
    total_cpus: int,
    cpu_per_job: int = 2,
    num_molecules: int | None = None,
) -> int:
    """Calculates worker pool size W = max(1, floor(C_total / cpu_per_job)),
    capped at molecule count and safely handling non-positive inputs."""
    if total_cpus <= 0 or cpu_per_job <= 0:
        return 1
    workers = max(1, total_cpus // cpu_per_job)
    if num_molecules is not None and num_molecules > 0:
        workers = min(workers, num_molecules)
    return workers


def calculate_cpu_workers(
    total_cpus: int,
    cpu_per_job: int = 2,
    num_molecules: int | None = None,
) -> tuple[int, int]:
    """Allocates worker count and CPU per job tuple (workers, cpu_per_job)."""
    c_total = max(1, total_cpus)
    cpu_job = max(1, cpu_per_job)
    workers = calculate_worker_pool_size(total_cpus, cpu_per_job, num_molecules)
    return workers, min(c_total, cpu_job)


class _CooperativeCancel(Exception):
    """Internal signal: the *caller* asked to stop, wrap up gracefully.

    Deliberately a plain ``Exception`` and deliberately **not** the same thing
    as a hard abort: a cooperative cancel returns the partial report, while a
    hard abort (KeyboardInterrupt / SystemExit / GeneratorExit) must propagate
    out of :meth:`ScreeningRunner.run` (see docs/fixes/abort-signal-2026-11-18.md).
    """


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _csv_safe(value: Any) -> str:
    """Neutralize spreadsheet formula injection in exported text cells."""
    s = str(value) if value is not None else ""
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


#: Alert prefix written when the Tier-3 PLIP pass could not run for a candidate.
#: Operational (non-structural) for PAINS_Clean purposes - see
#: :data:`_NON_STRUCTURAL_ALERT_PREFIXES`.
#: Typed-anchor kinds (P1-11) -> the ``Interaction.type`` values that satisfy
#: them.  Single-sourced from :data:`dockstudio.models.ANCHOR_KIND_TO_INTERACTION_TYPES`
#: so the parser's accepted tokens and the matcher's allow-lists cannot drift.
_ANCHOR_KIND_TYPES: dict[str, tuple[str, ...]] = dict(ANCHOR_KIND_TO_INTERACTION_TYPES)


def _normalise_interaction_type(raw: Any) -> str:
    """Normalise a PLIP/builtin interaction type for typed-anchor matching."""
    text = str(raw or "").strip().lower()
    aliases = {
        "halogen_bond": "halogen",
        "saltbridge": "salt_bridge",
        "salt": "salt_bridge",
        "pistacking": "pi_stacking",
        "pi": "pi_stacking",
        "h_bond": "hbond",
        "hydrogen_bond": "hbond",
    }
    return aliases.get(text, text)


PLIP_UNAVAILABLE = "PLIP_UNAVAILABLE"
#: Alert written when PLIP itself is importable but a specific pose fails.
PLIP_ANALYSIS_FAILED = "PLIP_ANALYSIS_FAILED"
#: Alert written when the analysed interactions come from the builtin geometry
#: fallback while the requested anchor mode needs a real interaction list.
ANCHOR_MODE_DEGRADED = "ANCHOR_MODE_DEGRADED"


def count_plip_interactions(
    interactions: list[Any],
    anchor_residues: list[str] | None = None,
) -> dict[str, int]:
    """Aggregate a pose's interactions into the four P1-11 ``PLIP_*`` counters.

    Semantics (fixed by the P1-11 contract; the CSV/docstrings repeat them):

    * ``hbonds``: **every** hydrogen bond in the pose (both donor directions);
    * ``anchor_hbonds``: hydrogen bonds whose residue is one of the *anchor*
      residues (the P0 ``anchor_residues`` labels - typed anchors contribute
      their residue labels through ``ScreeningConfig._resolve_anchor_policy``);
    * ``hydrophobic``: hydrophobic contacts;
    * ``pi_salt_bridge``: π-stacking **plus** salt bridges, one combined count.

    The counters are derived from whichever analysis produced the interactions:
    PLIP when it ran, builtin geometry when PLIP degraded.  A degradation is
    recorded in ``Alerts`` by the caller, and the four CSV columns are left
    *empty* rather than zero in that case - a measured ``0`` and "never measured"
    are different claims and must not be conflated.
    """
    anchors = {str(a).strip().upper() for a in (anchor_residues or []) if str(a).strip()}
    counts = {"hbonds": 0, "anchor_hbonds": 0, "hydrophobic": 0, "pi_salt_bridge": 0}
    for interaction in interactions or ():
        kind = _normalise_interaction_type(getattr(interaction, "type", ""))
        residue = str(getattr(interaction, "residue", "") or "").strip().upper()
        if kind == "hbond":
            counts["hbonds"] += 1
            if residue in anchors:
                counts["anchor_hbonds"] += 1
        elif kind == "hydrophobic":
            counts["hydrophobic"] += 1
        elif kind in ("pi_stacking", "salt_bridge"):
            counts["pi_salt_bridge"] += 1
    return counts


# ---------------------------------------------------------------------------
# PDBQT-aware pose parsing & template-based bond-order restoration
# ---------------------------------------------------------------------------
#
# AutoDock PDBQT stores its atom type in columns 78-79 and the partial charge in
# columns 71-76.  The AutoDock types ``A`` (aromatic carbon), ``OA``, ``NA``,
# ``SA`` and ``HD`` are *not* PDB elements; feeding such a record straight into
# ``Chem.MolFromPDBBlock`` makes RDKit read ``NA`` (hydrogen-bond acceptor
# nitrogen) as elemental sodium ``Na`` or fail outright, which silently corrupts
# every conformer delivered by the screening funnel.  The reader below rebuilds a
# strictly legal PDB block (element symbol in columns 77-78) before parsing.

#: AutoDock atom type (PDBQT columns 78-79) -> real chemical element symbol.
_AUTODOCK_TYPE_TO_ELEMENT: dict[str, str] = {
    # carbons
    "C": "C",
    "A": "C",  # aromatic carbon
    "CG": "C",
    "CG0": "C",
    "CG1": "C",
    "CG2": "C",
    "G": "C",  # generic/gluconic carbon
    # nitrogens
    "N": "N",
    "NA": "N",  # hydrogen-bond acceptor N (never elemental sodium!)
    "NS": "N",
    "NP": "N",
    # oxygens
    "O": "O",
    "OA": "O",
    "OS": "O",
    "OW": "O",
    "W": "O",  # water oxygen
    # sulfur / phosphorus / halogens
    "S": "S",
    "SA": "S",
    "S1": "S",
    "S2": "S",
    "P": "P",
    "F": "F",
    "CL": "Cl",
    "BR": "Br",
    "I": "I",
    # hydrogens (polar hydrogens are kept explicitly in PDBQT)
    "H": "H",
    "HD": "H",  # hydrogen-bond donor H
    "HS": "H",
    "HO": "H",
    "H1": "H",
    "H2": "H",
    "H3": "H",
    # metals occasionally present in TCM mineral/salt entries
    "MG": "Mg",
    "ZN": "Zn",
    "CA": "Ca",
    "MN": "Mn",
    "FE": "Fe",
    "CU": "Cu",
    "NI": "Ni",
    "CO": "Co",
}

#: Two-letter element symbols that may legitimately appear in a PDB atom name.
_PDB_TWO_LETTER_ELEMENTS = frozenset(
    {
        "CL",
        "BR",
        "NA",
        "MG",
        "ZN",
        "FE",
        "CA",
        "MN",
        "CU",
        "NI",
        "CO",
        "SI",
        "SE",
        "LI",
        "AL",
        "CD",
        "HG",
        "PT",
        "AU",
        "AG",
    }
)

#: Keywords that only ever appear in AutoDock PDBQT output (never in plain PDB).
_PDBQT_KEYWORDS = ("ROOT", "ENDROOT", "BRANCH", "TORSDOF", "ATOMTYPES", "HETATM_")


def _first_model_text(text: str) -> str:
    """Returns the text of the first MODEL block of a multi-MODEL docking result."""
    if "ENDMDL" in text:
        text = text.split("ENDMDL")[0]
    return "\n".join(line for line in text.splitlines() if not line.startswith("MODEL"))


def _record_autodock_type(raw_line: str) -> str:
    """Extracts the AutoDock atom type from PDBQT columns 78-79 (empty if absent)."""
    if len(raw_line) <= 76:
        return ""
    tail = raw_line[76:].strip()
    if not tail:
        return ""
    return tail.split()[-1]


def _looks_like_pdbqt_records(text: str) -> bool:
    """True when ``text`` is AutoDock PDBQT (types/charges) rather than plain PDB."""
    for raw in text.splitlines():
        stripped = raw.strip()
        if stripped.startswith(("ROOT", "ENDROOT", "BRANCH", "TORSDOF", "ATOMTYPES")):
            return True
    for raw in text.splitlines():
        if not raw.startswith(("ATOM  ", "HETATM")):
            continue
        # PDBQT always carries a partial charge in columns 71-76 plus a type in 78-79.
        if len(raw) < 78:
            continue
        try:
            float(raw[70:76])
        except ValueError:
            continue
        if _record_autodock_type(raw):
            return True
    return False


def _element_from_atom_name(name_field: str) -> str:
    """Best-effort element symbol from a PDB atom name (used only as a last resort)."""
    letters = "".join(ch for ch in name_field.strip() if ch.isalpha())
    if not letters:
        return ""
    upper = letters.upper()
    if len(upper) >= 2 and upper[:2] in _PDB_TWO_LETTER_ELEMENTS:
        return upper[:2].capitalize()
    return upper[0].upper()


def _pdbqt_record_to_pdb(raw_line: str) -> str | None:
    """Converts one PDBQT ``ATOM``/``HETATM`` record into a legal 80-column PDB record.

    Columns 1-66 (coordinates, occupancy, B-factor) are kept verbatim so the real
    docking coordinates survive untouched; the AutoDock atom type is translated
    into a genuine element symbol written to columns 77-78.
    """
    if len(raw_line) < 54:
        return None
    try:
        float(raw_line[30:38])
        float(raw_line[38:46])
        float(raw_line[46:54])
    except ValueError:
        return None

    ad_type = _record_autodock_type(raw_line)
    element = _AUTODOCK_TYPE_TO_ELEMENT.get(ad_type.upper(), "")
    if not element:
        element = _element_from_atom_name(raw_line[12:16])
    if not element:
        return None
    return f"{raw_line[:66]:<66s}{'':<10s}{element:>2s}"


def _pdbqt_text_to_pdb_block(text: str) -> str:
    """Rebuilds a legal PDB block from AutoDock PDBQT ``ATOM``/``HETATM`` records."""
    lines: list[str] = []
    for raw in text.splitlines():
        if not raw.startswith(("ATOM  ", "HETATM")):
            continue
        converted = _pdbqt_record_to_pdb(raw)
        if converted is not None:
            lines.append(converted)
    if not lines:
        return ""
    return "\n".join(lines) + "\nEND\n"


def _finalize_pose_mol(mol: Chem.Mol | None) -> Chem.Mol | None:
    """Initialises property cache/ring info so downstream RDKit calls never trip.

    Poses parsed with ``sanitize=False`` have no ring info; RDKit raises a
    ``RingInfo not initialized`` pre-condition violation as soon as a force field
    or substructure query touches them, which previously turned every strain /
    symmetry-RMSD computation into a silent no-op.
    """
    if mol is None:
        return None
    try:
        mol.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    try:
        Chem.FastFindRings(mol)
    except Exception:
        pass
    return mol


def _load_pose_mol_with_openbabel(chunk: str) -> Chem.Mol | None:
    """Fallback PDBQT reader via OpenBabel (handles exotic AutoDock atom types)."""
    try:
        from openbabel import pybel

        ob_mol = pybel.readstring("pdbqt", chunk)
        sdf_text = ob_mol.write("sdf")
        mol = Chem.MolFromMolBlock(sdf_text, sanitize=False, removeHs=False)
        if mol is not None and mol.GetNumConformers() > 0:
            return mol
    except Exception as exc:  # 降级兜底 - OpenBabel is an optional fallback
        log.debug("OpenBabel PDBQT fallback failed: %s", exc)
    return None


def load_pose_mol(pose_path_or_text: Path | str) -> Chem.Mol | None:
    """Safely loads an RDKit Mol from a pose file/text, AutoDock-PDBQT aware.

    PDBQT records are re-interpreted element-by-element (``A``->C, ``OA``->O,
    ``NA``->N, ``SA``->S, ``HD``->H, plain ``C/N/O/S/P/F/Cl/Br/I`` kept as-is)
    before being handed to RDKit, so no phantom sodium atoms are produced and the
    three-dimensional docking coordinates are preserved byte-for-byte.
    """
    if isinstance(pose_path_or_text, Path):
        if not pose_path_or_text.is_file():
            return None
        try:
            text = pose_path_or_text.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        suffix = pose_path_or_text.suffix.lower()
    else:
        text = pose_path_or_text
        suffix = ".sdf" if "$$$$" in text or "M  END" in text else ".pdbqt"

    if not text.strip():
        return None

    # 1. Try SDF/Mol Block
    if suffix in (".sdf", ".mol") or "$$$$" in text or "M  END" in text:
        mol = Chem.MolFromMolBlock(text, sanitize=False, removeHs=False)
        if mol is not None and mol.GetNumConformers() > 0:
            return _finalize_pose_mol(mol)

    # 2. PDB / PDBQT Block (first MODEL chunk only: pose #1 is the best mode)
    chunk = _first_model_text(text)
    atom_lines = [l for l in chunk.splitlines() if l.startswith(("ATOM  ", "HETATM"))]
    if not atom_lines:
        return None

    is_pdbqt = _looks_like_pdbqt_records(chunk)
    block = _pdbqt_text_to_pdb_block(chunk) if is_pdbqt else "\n".join(atom_lines) + "\n"
    if block:
        try:
            mol = Chem.MolFromPDBBlock(block, sanitize=False, removeHs=False)
        except Exception:
            mol = None
        if mol is not None and mol.GetNumConformers() > 0:
            return _finalize_pose_mol(mol)

    # 3. OpenBabel pdbqt reader fallback
    if is_pdbqt:
        mol = _load_pose_mol_with_openbabel(chunk)
        if mol is not None and mol.GetNumConformers() > 0:
            return _finalize_pose_mol(mol)

    return None


def _mol_has_explicit_hydrogens(mol: Chem.Mol) -> bool:
    try:
        return any(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms())
    except Exception:
        return False


def _generic_query_mol(ref_mol: Chem.Mol) -> Chem.Mol:
    """Bond-order-agnostic query copy of ``ref_mol`` (AutoDock poses are all-single-bond)."""
    try:
        params = Chem.AdjustQueryParameters()
        params.makeBondsGeneric = True
        params.makeAtomsGeneric = False
        params.adjustDegree = False
        return Chem.AdjustQueryProperties(ref_mol, params)
    except Exception:
        return ref_mol


def _sync_stereo_from_template(mol: Chem.Mol, ref_mol: Chem.Mol) -> None:
    """Copies the template's defined stereo tags onto the matching pose atoms.

    The docked 3D geometry is authoritative for the *coordinates*, but the input
    SMILES is authoritative for the chemical identity, so a pose whose geometry is
    slightly distorted must still deliver the reference stereoisomer (T3 check).
    """
    try:
        match = mol.GetSubstructMatch(_generic_query_mol(ref_mol))
    except Exception:
        match = ()
    if not match:
        return
    for ref_idx, mol_idx in enumerate(match):
        try:
            ref_atom = ref_mol.GetAtomWithIdx(ref_idx)
            if ref_atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
                continue
            mol.GetAtomWithIdx(mol_idx).SetChiralTag(ref_atom.GetChiralTag())
        except Exception:
            continue
    for ref_bond in ref_mol.GetBonds():
        try:
            stereo = ref_bond.GetStereo()
            if stereo == Chem.BondStereo.STEREONONE:
                continue
            begin = match[ref_bond.GetBeginAtomIdx()]
            end = match[ref_bond.GetEndAtomIdx()]
            mol_bond = mol.GetBondBetweenAtoms(begin, end)
            if mol_bond is not None:
                mol_bond.SetStereo(stereo)
        except Exception:
            continue


#: Private mol property marking that the conformer really came from the docked pose.
_REAL_POSE_COORDS_PROP = "_dsh_real_pose_coords"


def _mark_real_pose_coords(mol: Chem.Mol, is_real: bool = True) -> Chem.Mol:
    """Tags a restored molecule with whether its conformer holds real docking coordinates."""
    try:
        mol.SetBoolProp(_REAL_POSE_COORDS_PROP, bool(is_real))
    except Exception:
        pass
    return mol


def pose_coords_are_real(mol: Chem.Mol | None) -> bool:
    """True when ``mol``'s conformer was restored onto the ligand template.

    Conformational strain energy is only physically meaningful when the pose atoms
    really are the ligand atoms.  For a chemically incompatible placeholder pose the
    geometry is anchored by definition, so its strain value is reported but must
    never veto a candidate (it would be a bogus high-strain rejection).

    ``GetBoolProp`` has **no** default-argument overload in RDKit (the two-argument
    call raises ``ArgumentError``); the previous ``GetBoolProp(key, False)`` inside
    a bare ``except`` therefore returned ``False`` for *every* molecule, silently
    disabling the "only real coordinates may veto" guard.  Check ``HasProp`` first.
    """
    if mol is None:
        return False
    try:
        if not mol.HasProp(_REAL_POSE_COORDS_PROP):
            return False
        return bool(mol.GetBoolProp(_REAL_POSE_COORDS_PROP))
    except Exception:  # pragma: no cover - defensive
        return False


def _restore_bond_orders_from_template(ref_no_h: Chem.Mol, pose_no_h: Chem.Mol) -> Chem.Mol | None:
    """Transfers bond orders/aromaticity from the template onto the docked pose."""
    try:
        assigned = AllChem.AssignBondOrdersFromTemplate(ref_no_h, pose_no_h)
    except Exception as exc:  # 降级兜底 - RDKit raises ValueError on mismatch
        log.debug("AssignBondOrdersFromTemplate failed: %s", exc)
        return None
    if assigned is None:
        return None
    try:
        Chem.SanitizeMol(assigned)
    except Exception:
        try:
            Chem.SanitizeMol(
                assigned,
                Chem.SanitizeFlags.SANITIZE_ALL
                ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
                ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
            )
        except Exception:
            return None
    # 1) perceive stereo from the real docked 3D geometry, 2) prefer template tags
    try:
        Chem.AssignStereochemistryFrom3D(assigned)
    except Exception:
        pass
    _sync_stereo_from_template(assigned, ref_no_h)
    try:
        assigned = Chem.AddHs(assigned, addCoords=True)
    except Exception:
        pass
    try:
        Chem.AssignStereochemistry(assigned, cleanIt=False, force=True)
    except Exception:
        pass
    return _mark_real_pose_coords(assigned, True)


def _restore_by_substructure_coords(ref_no_h: Chem.Mol, pose_no_h: Chem.Mol) -> Chem.Mol | None:
    """Builds the template molecule on the real docked coordinates (substructure copy)."""
    try:
        match = pose_no_h.GetSubstructMatch(_generic_query_mol(ref_no_h))
    except Exception:
        match = ()
    if not match or len(match) != ref_no_h.GetNumAtoms():
        return None
    try:
        pose_conf = pose_no_h.GetConformer()
    except Exception:
        return None
    mol = Chem.Mol(ref_no_h)
    if mol.GetNumConformers() > 0:
        mol.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for ref_idx, pose_idx in enumerate(match):
        conf.SetAtomPosition(ref_idx, pose_conf.GetAtomPosition(pose_idx))
    conf.Set3D(True)
    mol.AddConformer(conf, assignId=True)
    try:
        mol = Chem.AddHs(mol, addCoords=True)
    except Exception:
        pass
    return _mark_real_pose_coords(mol, True)


def _conformer_centroid(mol: Chem.Mol) -> tuple[float, float, float] | None:
    """Heavy-atom centroid of a molecule's first conformer."""
    try:
        conformer = mol.GetConformer()
    except Exception:
        return None
    points = [
        conformer.GetAtomPosition(i)
        for i in range(mol.GetNumAtoms())
        if mol.GetAtomWithIdx(i).GetAtomicNum() > 1
    ]
    if not points:
        points = [conformer.GetAtomPosition(i) for i in range(mol.GetNumAtoms())]
    if not points:
        return None
    n = len(points)
    return (
        sum(p.x for p in points) / n,
        sum(p.y for p in points) / n,
        sum(p.z for p in points) / n,
    )


def _translate_conformer_to(mol: Chem.Mol, target: tuple[float, float, float]) -> None:
    """Rigidly translates the molecule so its heavy-atom centroid hits ``target``."""
    centroid = _conformer_centroid(mol)
    if centroid is None:
        return
    conformer = mol.GetConformer()
    dx = target[0] - centroid[0]
    dy = target[1] - centroid[1]
    dz = target[2] - centroid[2]
    for idx in range(mol.GetNumAtoms()):
        point = conformer.GetAtomPosition(idx)
        conformer.SetAtomPosition(idx, (point.x + dx, point.y + dy, point.z + dz))


def _template_mol_anchored_at_pose(
    ref_no_h: Chem.Mol,
    pose_no_h: Chem.Mol,
    reference_pose_path: Path | str | None = None,
) -> Chem.Mol:
    """Last resort used only when the engine pose is chemically incompatible.

    Two strategies, best first:

    1. **Geometry donor** - the ligand's *own prepared 3D conformer* (path supplied
       by the runner) is rebuilt on the template chemistry and rigidly translated
       onto the real pose centroid.  This keeps a genuine 3D structure (correct
       bond lengths and stereochemistry, so the delivered InChIKey still matches
       the reference) and the docked location, without ever re-embedding.
    2. **2D depiction** - when no donor exists the deterministic 2D layout is
       placed at the pose's x/y centroid (z kept at 0 so RDKit/InChI keep treating
       the molecule as 2D and preserve the parity-derived stereo layer).

    The coordinate origin is never used as a fallback location (P0-1.3).
    """
    pose_centroid = _conformer_centroid(pose_no_h) or (0.0, 0.0, 0.0)

    # --- 1) donor: the ligand's own prepared 3D conformer ---------------------
    if reference_pose_path is not None:
        try:
            donor_pose = load_pose_mol(Path(reference_pose_path))
        except (TypeError, ValueError):
            donor_pose = None
        if donor_pose is not None and donor_pose.GetNumConformers() > 0:
            donor_no_h = _finalize_pose_mol(Chem.RemoveHs(donor_pose, sanitize=False))
            if donor_no_h is not None and donor_no_h.GetNumConformers() > 0:
                donor = _restore_by_substructure_coords(ref_no_h, donor_no_h)
                if donor is not None and donor.GetNumConformers() > 0:
                    _sync_stereo_from_template(donor, ref_no_h)
                    _translate_conformer_to(donor, pose_centroid)
                    try:
                        donor.GetConformer().Set3D(True)
                        Chem.AssignStereochemistry(donor, cleanIt=False, force=True)
                    except Exception:
                        pass
                    return _mark_real_pose_coords(donor, False)

    # --- 2) deterministic 2D depiction in the pose plane ----------------------
    mol = Chem.Mol(ref_no_h)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    try:
        AllChem.Compute2DCoords(mol)
    except Exception:
        pass
    if mol.GetNumConformers() > 0 and mol.GetNumAtoms() > 0:
        conformer = mol.GetConformer()
        centroid = _conformer_centroid(mol) or (0.0, 0.0, 0.0)
        # Keep z at 0: a non-zero z makes RDKit re-tag the block as 3D on read,
        # which would let InChI perceive (flat) geometry and drop the stereo layer.
        for idx in range(mol.GetNumAtoms()):
            point = conformer.GetAtomPosition(idx)
            conformer.SetAtomPosition(
                idx,
                (
                    point.x - centroid[0] + pose_centroid[0],
                    point.y - centroid[1] + pose_centroid[1],
                    0.0,
                ),
            )
        conformer.Set3D(False)

    try:
        mol = Chem.AddHs(mol, addCoords=True)
    except Exception:
        pass
    return _mark_real_pose_coords(mol, False)


def restore_pose_mol_with_template(
    pose_mol: Chem.Mol | None,
    smiles: str | None,
    reference_pose_path: Path | str | None = None,
) -> Chem.Mol | None:
    """Restores bond orders / aromaticity / stereo of a docked pose from its SMILES.

    Contract (P0-1.3): the *real* docking 3D coordinates must survive untouched.
    Only bond orders and stereo perception are taken from the reference template -
    the conformer is never re-embedded and never moved back to the origin.

    Args:
        pose_mol: Pose molecule parsed by :func:`load_pose_mol` (PDBQT-aware).
        smiles: Reference ligand SMILES used as the bond-order template.
        reference_pose_path: Optional path to the ligand's own prepared 3D
            structure, used only as a *geometry donor* when the engine pose is
            chemically incompatible with the template (keeps a genuine 3D
            structure anchored at the docked location).

    Returns:
        A sanitized molecule carrying the pose's 3D conformer, or ``None`` when
        no usable pose was supplied.
    """
    if pose_mol is None:
        return None
    if pose_mol.GetNumConformers() == 0:
        log.warning("restore_pose_mol_with_template: pose has no 3D conformer")
        return None

    pose = _finalize_pose_mol(Chem.Mol(pose_mol))
    if pose is None:
        return None

    ref: Chem.Mol | None = None
    if smiles:
        try:
            ref = Chem.MolFromSmiles(smiles)
        except Exception:
            ref = None
    if ref is None or ref.GetNumAtoms() == 0:
        # No template: coordinates are real but bond orders are unknown, so the
        # force-field strain QC is not meaningful (callers check pose_coords_are_real).
        return _mark_real_pose_coords(pose, False)

    ref_no_h = Chem.RemoveHs(ref) if _mol_has_explicit_hydrogens(ref) else Chem.Mol(ref)
    try:
        pose_no_h = Chem.RemoveHs(pose, sanitize=False)
    except Exception:
        pose_no_h = Chem.Mol(pose)
    pose_no_h = _finalize_pose_mol(pose_no_h)
    if pose_no_h is None:
        return _mark_real_pose_coords(pose, False)

    n_ref = ref_no_h.GetNumAtoms()
    n_pose = pose_no_h.GetNumAtoms()

    # A. identical heavy-atom topology -> transfer bond orders onto the real coords
    if n_ref == n_pose and n_ref > 0:
        restored = _restore_bond_orders_from_template(ref_no_h, pose_no_h)
        if restored is not None:
            return restored

    # B. template is a substructure of the pose -> copy the real docked coordinates
    if 0 < n_ref <= n_pose:
        restored = _restore_by_substructure_coords(ref_no_h, pose_no_h)
        if restored is not None:
            return restored

    # C. irreconcilable pose/template: keep chemistry, anchor at the pose location
    log.warning(
        "Pose/template atom-count mismatch (%d pose heavy atoms vs %d template heavy "
        "atoms); keeping template chemistry anchored at the real pose centroid",
        n_pose,
        n_ref,
    )
    return _template_mol_anchored_at_pose(
        ref_no_h, pose_no_h, reference_pose_path=reference_pose_path
    )


def gnina_cnn_rescore(
    engine: DockEngine,
    receptor_pdbqt: Path,
    ligand_id: str,
    top_pose_file: Path | None,
    box: Box | None,
    run_dir: Path,
    reference_smiles: str | None = None,
) -> tuple[float | None, float | None, str | None]:
    """In-place GNINA CNN rescore of one verified pose; never degrades silently.

    Returns ``(cnn_score, cnn_affinity, degradation_marker)``.  The marker is
    ``None`` only when plausible CNN numbers were actually obtained; otherwise it
    is a :func:`dockstudio.engines.base.marker` marker the caller must surface on
    the candidate row (``Alerts`` column / CLI / run log).

    History: this call used to live inline behind ``except Exception: pass``.  The
    adapter renamed the pose to ``ligand.pdbqt``, gnina's PDBQT reader rejected it
    (``Parse error ... Unknown or inappropriate tag``), and the exception vanished —
    the CNN columns stayed empty for every screen with no trace anywhere
    (GN-08, see docs/qa/gnina-real-machine-2026-11-18.md).
    """
    if top_pose_file is None or not top_pose_file.is_file():
        return (
            None,
            None,
            marker(GNINA_RESCORE_UNAVAILABLE, f"{ligand_id} 没有可用的对接构象文件"),
        )
    # GNINA cannot read Meeko's G0/CG0 pseudo atoms ("Element 'G'").  A caller
    # normally hands over the closed-ring SDF already; this is the second line of
    # defence so a raw G0 PDBQT can never reach the parser.  The pose GNINA
    # returns is only mined for CNN numbers - it is never adopted as the
    # delivered pose (it re-orders atoms and can drop a ring bond).
    ligand_for_gnina = top_pose_file
    try:
        pose_text = top_pose_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        pose_text = ""
    if pdbqt_has_glue_atoms(pose_text):
        if not reference_smiles:
            return (
                None,
                None,
                marker(
                    GNINA_RESCORE_UNAVAILABLE,
                    f"{ligand_id} 的姿态含 G0/CG0 伪原子且没有配体模板，无法交给 GNINA",
                ),
            )
        decision = decide_macrocycle_pose_restore(pose_text, reference_smiles, ligand_id)
        if not decision.measurable or decision.mol is None:
            return (
                None,
                None,
                marker(
                    GNINA_RESCORE_UNAVAILABLE,
                    decision.alert or f"{ligand_id} 的大环姿态无法闭环重建",
                ),
            )
        ligand_for_gnina = write_closed_ring_sdf(
            decision.mol, Path(run_dir) / f"gnina_ligand_{ligand_id}.sdf"
        )
    try:
        gnina_res = engine.dock(
            receptor_pdbqt,
            ligand_for_gnina,
            box or Box(center=(0, 0, 0), size=(20, 20, 20)),
            DockParams(
                exhaustiveness=1,
                num_modes=1,
                minimize=True,
                score_only=False,
            ),
            run_dir / "gnina_rescore",
        )
    except Exception as exc:  # 降级兜底 - 引擎不可用时必须留痕，不得静默跳过
        reason = str(exc).strip() or type(exc).__name__
        log.warning("GNINA CNN rescore failed for %s: %s", ligand_id, reason)
        return None, None, marker(GNINA_RESCORE_UNAVAILABLE, reason)

    if not gnina_res.poses:
        return (
            None,
            None,
            marker(GNINA_RESCORE_UNAVAILABLE, "gnina 重打分未返回任何 pose"),
        )
    best = gnina_res.poses[0]
    if best.cnn_score is None or best.cnn_affinity is None:
        log.warning(
            "GNINA CNN rescore for %s returned a pose without CNN values "
            "(cnn_score=%r, cnn_affinity=%r)",
            ligand_id,
            best.cnn_score,
            best.cnn_affinity,
        )
        return (
            best.cnn_score,
            best.cnn_affinity,
            marker(GNINA_CNN_MISSING, "gnina 重打分的 pose 未携带 CNN 打分"),
        )
    return best.cnn_score, best.cnn_affinity, None


def _find_pose_file_in_dir(run_dir: Path | str | None, ligand_id: str) -> Path | None:
    """Locates a docked pose inside one engine run directory.

    Understands the unified ``<run_dir>/out.pdbqt`` layout as well as Uni-Dock's
    native batch naming ``<run_dir>/{ligand_id}_out.pdbqt`` (P1-4).
    """
    if run_dir is None:
        return None
    try:
        directory = Path(run_dir)
    except (TypeError, ValueError):
        return None
    if not directory.is_dir():
        return None
    for name in ("out.pdbqt", f"{ligand_id}_out.pdbqt", f"{ligand_id}.pdbqt"):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    patterns = (
        f"*{ligand_id}*out*.pdbqt",
        f"{ligand_id}*.pdbqt",
        "*_out.pdbqt",
        "out.pdbqt",
    )
    for pattern in patterns:
        try:
            hits = sorted(p for p in directory.glob(pattern) if p.is_file())
        except (OSError, ValueError):
            continue
        if hits:
            return hits[0]
    return None


def _read_library_manifest(
    lib_dir: Path,
) -> tuple[dict[str, PreparedLigand], dict[str, Any]]:
    """Reads ``library_manifest.json`` written by :mod:`dockstudio.prep.library`.

    Contract §3.2: the persisted top-level object is
    ``{"ligands": [...], "n_raw": …, "n_ready": …, "n_aglycone_generated": …}``.
    A bare ``ligands`` list is accepted as well for forward compatibility.
    """
    path = lib_dir / "library_manifest.json"
    if not path.is_file():
        return {}, {}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError) as exc:
        log.warning("Could not read library manifest %s: %s", path, exc)
        return {}, {}

    meta: dict[str, Any] = data if isinstance(data, dict) else {}
    entries = data.get("ligands") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        return {}, meta

    ligands: dict[str, PreparedLigand] = {}
    for item in entries:
        if not isinstance(item, dict):
            continue
        try:
            ligand = PreparedLigand.model_validate(item)
        except Exception:
            continue
        if not ligand.id:
            continue
        pdbqt_path = Path(ligand.pdbqt_path) if ligand.pdbqt_path else None
        if pdbqt_path is not None and not pdbqt_path.is_absolute():
            pdbqt_path = lib_dir / pdbqt_path
        if pdbqt_path is None or not pdbqt_path.is_file():
            for candidate in (
                lib_dir / ligand.id / "ligand.pdbqt",
                lib_dir / f"{ligand.id}.pdbqt",
                lib_dir.parent / ligand.id / "ligand.pdbqt",
            ):
                if candidate.is_file():
                    pdbqt_path = candidate
                    break
        if pdbqt_path is None or not pdbqt_path.is_file():
            continue
        ligands[ligand.id] = ligand.model_copy(update={"pdbqt_path": str(pdbqt_path)})
    return ligands, meta


def _anchor_label_matches(label: str, r_name: str, r_chain: str, r_num: int) -> bool:
    """True when ``label`` names this residue (P0 label grammar, upper-cased)."""
    cand_keys = [
        f"{r_name}{r_num}:{r_chain}",
        f"{r_name}{r_num}",
        f"{r_chain}:{r_num}",
        f"{r_num}:{r_chain}",
        f"{r_name}:{r_num}",
        str(r_num),
    ]
    return label in cand_keys


def evaluate_anchor_match(
    receptor_pdb_or_pdbqt: Path,
    pose_mol: Chem.Mol | None,
    anchor_residues: list[str],
    cutoff_dist: float = 4.0,
    mode: str = "contact",
    interactions: list[Any] | None = None,
    typed_anchors: list[str] | None = None,
) -> float:
    """Fraction of user-designated pocket anchors satisfied by the pose.

    Modes (P1-11):

    ``contact`` (default, the *P0 behaviour*)
        Any protein heavy atom of the residue within ``cutoff_dist`` (4 Å) of a
        ligand heavy atom.  This is the only mode that can run without an
        interaction analysis, and it is what the pre-P1 code did - the signature
        is backward compatible, so every existing caller keeps its exact result.

    ``hbond``
        The residue must carry an ``hbond`` interaction in ``interactions``.  A
        bare 4 Å approach no longer counts.  When ``interactions`` is ``None``
        (analysis unavailable) *no anchor matches* - it never silently falls back
        to contact; the caller is responsible for surfacing the degradation.

    ``typed``
        Each entry of ``typed_anchors`` is ``RES:CHAIN:TYPE`` and must carry an
        interaction of that PLIP type on that residue (``any`` = any interaction
        type).  Residues are counted individually, exactly like contact anchors,
        so a pose that touches a residue without the required chemistry scores
        lower than under contact - that is the point of the mode.

    ``interactions`` are :class:`dockstudio.models.Interaction` objects (PLIP or
    builtin); both spellings of the interaction types are normalised so a
    degraded-to-builtin run scores the same semantics as far as it can.
    """
    if mode not in ("contact", "hbond", "typed"):
        # An unknown mode must not silently fall through to contact: that is
        # exactly the "contact result labelled typed" failure this mode forbids.
        raise ValueError(f"anchor mode must be one of ('contact', 'hbond', 'typed'), got {mode!r}")
    typed_entries: list[tuple[str, str, str]] = []
    if mode == "typed":
        for spec in typed_anchors or []:
            label, chain, kind = parse_typed_anchor(spec)
            typed_entries.append((label, chain, kind))
        if not typed_entries:
            # Typed mode without typed anchors has no defined semantics; fail
            # closed rather than reporting a vacuous 1.0 ("everything matched").
            return 0.0
        anchors = [label for label, _chain, _kind in typed_entries]
    else:
        anchors = [str(a).strip().upper() for a in (anchor_residues or []) if str(a).strip()]

    if not anchors:
        return 1.0
    if pose_mol is None or pose_mol.GetNumConformers() == 0:
        return 0.0

    if mode in ("hbond", "typed"):
        # Semantic modes need a real interaction list.  ``None`` means "not
        # analysed" -> 0.0 (fail closed), never a contact fallback that would
        # label contact results as hbond/typed.
        if interactions is None:
            return 0.0
        hits = 0
        if mode == "hbond":
            for anchor in anchors:
                if any(
                    _normalise_interaction_type(getattr(i, "type", "")) == "hbond"
                    and str(getattr(i, "residue", "") or "").strip().upper() == anchor
                    for i in interactions
                ):
                    hits += 1
        else:
            for label, _chain, kind in typed_entries:
                allowed = set(_ANCHOR_KIND_TYPES[kind])
                if any(
                    _normalise_interaction_type(getattr(i, "type", "")) in allowed
                    and str(getattr(i, "residue", "") or "").strip().upper() == label
                    for i in interactions
                ):
                    hits += 1
        return round(hits / len(anchors), 3)

    # --- contact mode: the P0 geometric rule, unchanged ---
    if not receptor_pdb_or_pdbqt.is_file():
        return 0.0

    try:
        rec_text = receptor_pdb_or_pdbqt.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0.0

    rec_atoms: list[tuple[str, str, int, tuple[float, float, float]]] = []
    for line in rec_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            resname = line[17:20].strip().upper()
            chain = line[21:22].strip().upper() or "_"
            try:
                resnr = int(line[22:26])
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                rec_atoms.append((resname, chain, resnr, (x, y, z)))
            except ValueError:
                continue

    if not rec_atoms:
        return 0.0

    conf = pose_mol.GetConformer()
    lig_coords: list[tuple[float, float, float]] = []
    for i in range(pose_mol.GetNumAtoms()):
        atom = pose_mol.GetAtomWithIdx(i)
        if atom.GetAtomicNum() > 1:
            p = conf.GetAtomPosition(i)
            lig_coords.append((p.x, p.y, p.z))

    if not lig_coords:
        return 0.0

    cutoff_sq = cutoff_dist * cutoff_dist
    matched_anchors = 0

    for norm_anchor in anchors:
        matching_coords: list[tuple[float, float, float]] = []
        for r_name, r_chain, r_num, coords in rec_atoms:
            if _anchor_label_matches(norm_anchor, r_name, r_chain, r_num):
                matching_coords.append(coords)

        is_hit = False
        for lx, ly, lz in lig_coords:
            for rx, ry, rz in matching_coords:
                dist_sq = (lx - rx) ** 2 + (ly - ry) ** 2 + (lz - rz) ** 2
                if dist_sq <= cutoff_sq:
                    is_hit = True
                    break
            if is_hit:
                break

        if is_hit:
            matched_anchors += 1

    return round(matched_anchors / len(anchors), 3)


# ---------------------------------------------------------------------------
# Progress Event & Checkpoint Manager
# ---------------------------------------------------------------------------


class ScreeningProgressEvent(BaseModel):
    """Event emitted periodically to notify UI or CLI of screening progress."""

    tier: int
    stage_name: str
    current: int
    total: int
    current_ligand_id: str = ""
    speed_mol_per_sec: float = 0.0
    eta_seconds: float = 0.0
    message: str = ""


class CheckpointState(dict):
    """Container holding checkpoint data by tier and flat by ligand ID."""

    def __init__(
        self, by_tier: dict[int, dict[str, dict[str, Any]]], by_id: dict[str, dict[str, Any]]
    ):
        super().__init__(by_tier)
        self.by_id = by_id


class CheckpointManager:
    """Manages streaming JSONL checkpoint and zero-loss restart reconstruction."""

    def __init__(self, checkpoint_path: Path):
        self.path = checkpoint_path
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record_single(
        self,
        ligand_id: str,
        affinity: float,
        sile: float = 0.0,
        le: float = 0.0,
        lle: float = 0.0,
        run_dir: str = "",
        n_modes: int = 1,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Records a single-pass docking result for single-tier runs.

        ``extra`` carries the P0b-6 routing audit fields (``macrocycle_mode`` /
        ``routed_engine`` / ...) so the checkpoint - not only the log - explains
        which engine produced each score.
        """
        row = {
            "ligand_id": ligand_id,
            "affinity": affinity,
            "sile": sile,
            "le": le,
            "lle": lle,
            "run_dir": run_dir,
            "n_modes": n_modes,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            row.update(extra)
        self._write_line(row)

    def record_tier1(
        self,
        ligand_id: str,
        affinity: float,
        sile: float,
        le: float,
        lle: float,
        run_dir: str,
        n_modes: int = 1,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Records a tier-1 result with the P0b-6 routing audit fields.

        ``extra`` is merged into the row (``macrocycle_mode``, ``routed_engine``,
        ``is_macrocycle``, ``separate_macrocycle_accounting``) so ``--resume`` and
        the post-mortem know which engine docked each ligand.
        """
        row = {
            "tier": 1,
            "ligand_id": ligand_id,
            "affinity": affinity,
            "sile": sile,
            "le": le,
            "lle": lle,
            "run_dir": run_dir,
            "n_modes": n_modes,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            row.update(extra)
        self._write_line(row)

    def record_tier2(
        self,
        ligand_id: str,
        affinity_mean: float,
        affinity_std: float,
        pose_rmsd_seed: float,
        is_converged: bool,
        seed_affinities: list[float],
        seed_run_dirs: list[str],
        strain_energy: float | None = None,
        affinity_corrected: float | None = None,
        is_strain_ok: bool | None = None,
        sile: float | None = None,
        le: float | None = None,
        n_heavy: int | None = None,
        has_unphysical_seed: bool | None = None,
        chemotype: str | None = None,
        strain_mode: str | None = None,
        strain_threshold: float | None = None,
        strain_hard_cap: float | None = None,
    ) -> None:
        """Records a tier-2 multi-seed result **with its audit fields** (P0a-3).

        The MKK4 post-mortem could not say *why* the 65 tier-2 glycosides vanished
        because this record only held ``affinity_mean/std/rmsd/is_converged``: the
        strain energy, the strain-corrected affinity, the strain verdict and the
        SILE/LE/heavy-atom count the cut-off used were never persisted.  They are
        written now (``None`` when not applicable) so the elimination can be
        reconstructed from the checkpoint alone.
        """
        row = {
            "tier": 2,
            "ligand_id": ligand_id,
            "affinity_mean": affinity_mean,
            "affinity_std": affinity_std,
            "pose_rmsd_seed": pose_rmsd_seed,
            "is_converged": is_converged,
            "seed_affinities": seed_affinities,
            "seed_run_dirs": seed_run_dirs,
            # P0a-3 audit fields: the values the tier-2 QC/cut-off actually used.
            "strain_energy": strain_energy,
            "affinity_corrected": affinity_corrected,
            "is_strain_ok": is_strain_ok,
            "sile": sile,
            "le": le,
            "n_heavy": n_heavy,
            # True when at least one seed produced a positive affinity: the whole
            # ligand is a failed dock, and a resume must reach the same verdict
            # even though the surviving seeds' mean looks physical.
            "has_unphysical_seed": has_unphysical_seed,
            # P1-9 tiering audit: the mode and the chemotype-resolved lines that
            # produced ``is_strain_ok``.  Without them a resumed run (and a later
            # post-mortem) cannot tell "8 kcal/mol veto" from "16 kcal/mol cap"
            # and would re-derive a different verdict from the same numbers.
            "chemotype": chemotype,
            "strain_mode": strain_mode,
            "strain_threshold": strain_threshold,
            "strain_hard_cap": strain_hard_cap,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._write_line(row)

    def record_tier3(self, ligand_id: str, candidate_dict: dict[str, Any]) -> None:
        row = {
            "tier": 3,
            "ligand_id": ligand_id,
            "candidate": candidate_dict,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._write_line(row)

    def record_eliminated(
        self,
        ligand_id: str,
        eliminated_by: str,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """Append a per-ligand elimination record to the ``eliminated.jsonl`` ledger.

        Deliberately a *separate* file from ``checkpoint.jsonl``: the checkpoint
        is the resume source of truth and ``load_completed`` indexes every line
        by ``ligand_id``, so an elimination line there would make a rejected
        molecule look "completed" on resume.  The ledger is audit-only
        (``eliminated_by`` vocabulary, P0a-3) and never feeds the funnel counts.
        """
        row = {
            "ligand_id": str(ligand_id),
            "eliminated_by": eliminated_by,
            "detail": dict(detail or {}),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            ledger = self.path.parent / "eliminated.jsonl"
            with open(ledger, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def load_eliminated(self) -> dict[str, str]:
        """Read ``eliminated.jsonl`` as ``ligand_id -> eliminated_by`` (first wins).

        The ledger is append-only across resumes and a ligand may be written more
        than once (a resumed run re-deciding the same cut-off).  The *first*
        recorded reason is the one that removed the molecule, so later duplicates
        are ignored.  Lines that do not parse, lack the two required fields, or
        carry a reason outside :data:`ELIMINATED_BY_VOCABULARY` are skipped with a
        warning - an audit file must never break a run or invent a vocabulary.

        Deliberately *not* folded into :meth:`load_completed`: an elimination line
        in ``by_id`` would make a rejected molecule look "completed" on resume.
        """
        ledger = self.path.parent / "eliminated.jsonl"
        result: dict[str, str] = {}
        if not ledger.is_file():
            return result
        try:
            lines = ledger.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            log.warning("Could not read %s: %s", ledger, exc)
            return result
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                log.warning("Skipping corrupt eliminated.jsonl line: %.120s", line)
                continue
            if not isinstance(row, dict):
                log.warning("Skipping non-object eliminated.jsonl line: %.120s", line)
                continue
            lig_id = str(row.get("ligand_id", "") or "")
            reason = str(row.get("eliminated_by", "") or "")
            if not lig_id or not reason:
                log.warning("Skipping eliminated.jsonl line without ligand_id/eliminated_by")
                continue
            if reason not in ELIMINATED_BY_VOCABULARY:
                log.warning("Skipping unknown eliminated_by=%r for %s", reason, lig_id)
                continue
            result.setdefault(lig_id, reason)
        return result

    def _write_line(self, data: dict[str, Any]) -> None:
        line = json.dumps(data, ensure_ascii=False)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    def load_completed(self) -> CheckpointState:
        """Loads completed records grouped by tier and by ligand_id."""
        by_tier: dict[int, dict[str, dict[str, Any]]] = {1: {}, 2: {}, 3: {}}
        by_id: dict[str, dict[str, Any]] = {}
        if not self.path.is_file():
            return CheckpointState(by_tier, by_id)

        with open(self.path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    if not isinstance(data, dict):
                        continue
                    lig_id = str(data.get("ligand_id", ""))
                    if not lig_id:
                        continue
                    by_id[lig_id] = data
                    tier = int(data.get("tier", 1))
                    if tier in by_tier:
                        by_tier[tier][lig_id] = data
                except (json.JSONDecodeError, ValueError):
                    continue

        return CheckpointState(by_tier, by_id)


# ---------------------------------------------------------------------------
# CSV Exporters
# ---------------------------------------------------------------------------


def export_funnel_csv(report: ScreeningFunnelReport, csv_path: Path) -> Path:
    """Exports stage loss accounting CSV strictly matching /verify T5 expectations."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for stage, count in report.to_funnel_rows():
            writer.writerow([stage, count])
    return csv_path


#: ``screening_results.csv`` header (P1-8).  The first 26 columns are the
#: pre-P1 layout **in the same order** - they are consumed by ``verify`` and by
#: external spreadsheet workflows, so they are never renamed or reordered.  The
#: P1-8 / P1-11 / P1-12 columns are appended after them.
SCREENING_RESULTS_CSV_COLUMNS: tuple[str, ...] = (
    # --- legacy columns (unchanged names and order) ---
    "Rank",  # ECR composite rank - NOT the affinity rank; see the module note
    "Ligand_ID",
    "Ligand_Name",
    "Derivative_Type",
    "Parent_ID",
    "Affinity_Mean_kcal_mol",
    "Affinity_Std",
    "Affinity",
    "Pose_RMSD_Seed_A",
    "SILE",
    "LE",
    "LLE",
    "Strain_Energy_kcal_mol",
    "CNN_Score",
    "CNN_Affinity",
    "Anchor_Match_Ratio",
    "PoseBusters_OK",
    "ECR_Score",
    "ECR_Rank",
    "Cluster_ID",
    "Is_Cluster_Rep",
    "Alerts",
    "InChIKey",
    "SMILES",
    "Affinity_Corrected",
    "Best_Pose_Path",
    # --- P1-8 dual-track ranking ---
    "Track",
    "Rank_By_Affinity",
    "Rank_By_ECR",
    # --- P1-12 PAINS-clean cluster representation ---
    "PAINS_Clean",
    "Is_Clean_Cluster_Rep",
    # --- P1-11 PLIP typed interaction counts ---
    "PLIP_HBonds",
    "PLIP_Anchor_HBonds",
    "PLIP_Hydrophobic",
    "PLIP_Pi_SaltBridge",
    # --- P1.5 MD-feedback columns (§9.2) ---
    "Strain_Method",
    "Geometry_Defect_Gate",
    "PLIP_Motif_Score",
    "PLIP_Bidentate_Hit",
    "PLIP_Matched_Motifs",
    "TCM_Track",
    "Track_Rank",
    "Is_Track_Rep",
)

#: Operational (non-structural) alert prefixes: these describe *analysis
#: machinery*, not the molecule, so they must not make a chemically clean
#: candidate look "not clean" in ``PAINS_Clean``.
_NON_STRUCTURAL_ALERT_PREFIXES: tuple[str, ...] = (
    "posecheck_",
    "gnina_",
    "plip_",
    "anchor_mode_degraded",
    "high_strain_unconverged_fallback",
    "strain_energy_soft",
    "strain_penalized",
)


def candidate_track(candidate: ScreeningCandidateRow) -> str:
    """``parent`` or ``aglycone`` track for one candidate (P1-8).

    The track is a function of ``derivative_type`` and of nothing else: TCM
    hydrolysis products are the only aglycone rows, and every ``original`` /
    ``stereoisomer`` row belongs to the parent track.  Keeping one definition
    makes the CSV label and the ranking partition impossible to disagree.
    """
    return (
        "aglycone"
        if str(getattr(candidate, "derivative_type", "") or "") == "aglycone"
        else "parent"
    )


def resolve_pains_clean(
    candidates: list[ScreeningCandidateRow],
    ligand_dict: dict[str, PreparedLigand] | None = None,
) -> list[ScreeningCandidateRow]:
    """Fill ``pains_clean`` on every row that does not have a verdict yet (P1-12).

    Must run **before** :func:`select_cluster_representatives`: the clean-
    representative pick reads this field, and a row whose verdict is still
    ``None`` cannot compete for ``is_clean_cluster_rep``.

    Precedence: the ligand's QC profile is authoritative (it is the assessment
    the preparation stage actually ran); the ``Alerts`` cell is the documented
    fallback for rows restored from an older checkpoint.  A pre-set value is never
    overwritten - a caller that already decided must win.

    ``None`` (not ``False``) is preserved when no assessment exists at all: the
    CSV writes an empty cell, because "we never checked" and "we checked and it is
    dirty" are different facts about a molecule.
    """
    ligs = ligand_dict or {}
    for candidate in candidates:
        if getattr(candidate, "pains_clean", None) is not None:
            continue
        lig = ligs.get(candidate.ligand_id)
        verdict = pains_clean_from_profile(getattr(lig, "qc_profile", None) if lig else None)
        if verdict is None:
            # No QC profile: fall back to the alerts we do have.  An old row with
            # no alerts at all still has a (possibly empty) list; treat that as
            # "no structural warning recorded" - the documented heuristic.
            verdict = pains_clean_from_alerts(candidate.alerts)
        candidate.pains_clean = verdict
    return candidates


def select_cluster_representatives(
    candidates: list[ScreeningCandidateRow],
    *,
    fall_back_to_dirty: bool = True,
) -> None:
    """Designate one representative per Murcko/Butina cluster (P1-12).

    Two verdicts are written, and they answer different questions:

    * ``is_cluster_rep`` - **unchanged P0 semantics**: the highest-ECR member of
      the cluster, regardless of chemistry.  Every cluster always has exactly one
      such flag, so downstream code that counts clusters keeps working.
    * ``is_clean_cluster_rep`` - the cluster's representative *among its
      PAINS-clean members*.  This is what a chemist wants in a hit list: the best
      molecule of a scaffold that is not a known assay interferent.

    The clean pick requires an explicit clean verdict.  ``pains_clean is None``
    means "no PAINS assessment was recorded" (an old checkpoint, or a ligand that
    never went through QC); treating that as clean would promote unassessed
    molecules into a column whose entire purpose is to assert cleanliness.  Those
    rows therefore compete only for ``is_cluster_rep``.

    ``fall_back_to_dirty=True`` makes a cluster with *no* clean member fall back to
    its best member (by ECR) for ``is_clean_cluster_rep`` - otherwise a run where
    every cluster is dirty would deliver an empty clean column that reads
    identically to "the feature is broken".  The fallback is still falsifiable:
    the row's own ``PAINS_Clean`` column says 0, so a reader sees "best available,
    but flagged".  Set ``False`` to require a genuinely clean pick.

    Rows are mutated in place; the caller keeps ownership of the list.
    """
    if not candidates:
        return
    clusters: dict[int, list[ScreeningCandidateRow]] = {}
    for cand in candidates:
        cand.is_cluster_rep = False
        cand.is_clean_cluster_rep = False
        clusters.setdefault(cand.cluster_id, []).append(cand)

    def _rank_key(x: ScreeningCandidateRow) -> tuple[int, float, float, str]:
        return (
            x.ecr_rank if x.ecr_rank > 0 else 999999,
            -float(x.ecr_score or 0.0),
            float(x.affinity_mean or 0.0),
            str(x.ligand_id),
        )

    for members in clusters.values():
        ordered = sorted(members, key=_rank_key)
        # P0 semantics: the cluster always has exactly one representative.
        ordered[0].is_cluster_rep = True
        clean = [c for c in ordered if getattr(c, "pains_clean", None) is True]
        if clean:
            clean[0].is_clean_cluster_rep = True
        elif fall_back_to_dirty:
            ordered[0].is_clean_cluster_rep = True


def pains_clean_from_alerts(alerts: list[str] | None) -> bool:
    """Conservative PAINS/TCM-clean verdict derived from the ``Alerts`` cell.

    Clean means: no structural warning at all.  Structural alerts (PAINS / Brenk
    descriptions such as ``phenol_ester`` and the TCM warnings such as
    ``Catechol_Polyphenol``) are the ones that matter; operational diagnostics
    (PoseCheck findings, GNINA degradation markers, PLIP availability notes) say
    nothing about the chemistry and are ignored.  An *unrecognised* alert is
    treated as "not proven clean" - a candidate is never declared clean just
    because the classifier failed to recognise a warning.
    """
    for alert in alerts or ():
        text = str(alert or "").strip()
        if not text:
            continue
        lower = text.lower()
        if any(lower.startswith(prefix) for prefix in _NON_STRUCTURAL_ALERT_PREFIXES):
            continue
        return False
    return True


def pains_clean_from_profile(qc_profile: Any) -> bool | None:
    """Exact PAINS/TCM-clean verdict from the ligand QC profile (``None`` if absent)."""
    if qc_profile is None:
        return None
    try:
        return not bool(
            getattr(qc_profile, "has_pains", False)
            or getattr(qc_profile, "has_brenk", False)
            or getattr(qc_profile, "tcm_alerts", None)
            or getattr(qc_profile, "tcm_warnings", None)
        )
    except Exception:  # 降级兜底 - an unusable profile falls back to the alert heuristic
        return None


def assign_dual_track_ranks(
    candidates: list[ScreeningCandidateRow],
    ligand_dict: dict[str, PreparedLigand] | None = None,
) -> list[ScreeningCandidateRow]:
    """Populate P1-8 track + per-track ``Rank_By_Affinity`` / ``Rank_By_ECR``.

    The two tracks are ranked **independently**: the parent leaderboard numbers
    1..N_parent and the aglycone leaderboard numbers 1..N_aglycone.  Merging them
    into one list (the old behaviour) let the 797 TCM aglycones push every parent
    glycoside out of the visible top of the table even when the glycoside was the
    better binder.

    Ranking rules:

    * only *physically usable* affinities (``dG <= 0`` and below the sentinel) are
      ranked; anything else gets ``0`` = "unranked" rather than a fake position;
    * ranks are **ordinal and consecutive** (ties never skip a number) with a
      deterministic tie-break (affinity, then ECR score, then ligand id) so the
      same input always produces the same table.

    Also fills ``pains_clean`` when it is still unknown (old checkpoint / hand-built
    row): the ligand QC profile is authoritative; the ``Alerts`` cell is the
    documented fallback.  ``pains_clean`` is never overwritten when already set.
    """
    if not candidates:
        return candidates
    ligs = ligand_dict or {}

    resolve_pains_clean(candidates, ligs)
    for candidate in candidates:
        candidate.track = candidate_track(candidate)

    for track in ("parent", "aglycone"):
        rows = [c for c in candidates if c.track == track]
        if not rows:
            continue
        # Rank_By_Affinity: lower (more negative) is better, physical values only.
        physical = [c for c in rows if _affinity_is_physical(c.affinity_mean)]
        physical.sort(
            key=lambda c: (float(c.affinity_mean), -float(c.ecr_score or 0.0), c.ligand_id)
        )
        for position, candidate in enumerate(physical, start=1):
            candidate.rank_by_affinity = position
        for candidate in rows:
            if not _affinity_is_physical(candidate.affinity_mean):
                candidate.rank_by_affinity = 0
        # Rank_By_ECR: higher composite score is better.
        by_ecr = sorted(
            rows,
            key=lambda c: (-float(c.ecr_score or 0.0), float(c.affinity_mean), c.ligand_id),
        )
        for position, candidate in enumerate(by_ecr, start=1):
            candidate.rank_by_ecr = position

    return candidates


def classify_tcm_track(
    lig: PreparedLigand | None,
    ligand_id: str = "",
    derivative_type: str = "original",
) -> str:
    """Bucket one molecule into ``glycoside | aglycone | non_glycoside`` (P1.5 §9.2.5)."""
    lid = str(ligand_id or "")
    deriv = str(
        getattr(lig, "derivative_type", derivative_type) if lig is not None else derivative_type
    )
    if deriv == "aglycone" or lid.endswith("_aglycone"):
        return TCM_TRACK_AGLYCONE
    if classify_chemotype(lig, lid) == CHEMOTYPE_GLYCOSIDE:
        return TCM_TRACK_GLYCOSIDE
    return TCM_TRACK_NON_GLYCOSIDE


def assign_tcm_track_ranks(
    candidates: list[ScreeningCandidateRow],
    ligand_dict: dict[str, PreparedLigand] | None = None,
    track_rep_ids: set[str] | None = None,
) -> list[ScreeningCandidateRow]:
    """Populate ``tcm_track``, ``track_rank`` and ``is_track_rep`` (P1.5 §9.2.5)."""
    if not candidates:
        return candidates
    ligs = ligand_dict or {}
    reps = set(track_rep_ids or ())
    buckets: dict[str, list[ScreeningCandidateRow]] = {}
    for cand in candidates:
        lig = ligs.get(cand.ligand_id)
        track = classify_tcm_track(lig, cand.ligand_id, cand.derivative_type)
        cand.tcm_track = track
        buckets.setdefault(track, []).append(cand)

    for track_rows in buckets.values():
        ordered = sorted(
            track_rows,
            key=lambda c: (-float(c.ecr_score or 0.0), float(c.affinity_mean or 0.0), c.ligand_id),
        )
        for pos, cand in enumerate(ordered, start=1):
            cand.track_rank = pos
            cand.is_track_rep = bool(cand.ligand_id in reps or pos == 1)
    return candidates


def select_with_tcm_track_quota(
    rows: list[dict[str, Any]],
    k: int,
    *,
    tcm_track: str = TCM_TRACK_DUAL,
    quota: float = 0.5,
    affinity_key: str = "affinity_mean",
    sile_key: str = "sile",
) -> tuple[list[dict[str, Any]], set[str]]:
    """Select top-``k`` rows with TCM glycoside/aglycone track quota (P1.5 §9.2.5).

    Returns ``(selected_rows, quota_representative_ids)``.
    """
    if not rows or k <= 0:
        return [], set()

    def _aff(row: dict[str, Any]) -> float:
        val = row.get(affinity_key)
        if val is None:
            val = row.get("affinity_mean", row.get("affinity", 0.0))
        return float(val if val is not None else 0.0)

    def _sile(row: dict[str, Any]) -> float:
        return float(row.get(sile_key, 0.0) or 0.0)

    def _track_of(row: dict[str, Any]) -> str:
        lig = row.get("ligand")
        lid = str(getattr(lig, "id", "") or row.get("ligand_id", ""))
        return classify_tcm_track(lig, lid)

    mode = str(tcm_track or TCM_TRACK_DUAL).strip().lower()
    if mode == TCM_TRACK_GLYCOSIDE:
        gly = [r for r in rows if _track_of(r) == TCM_TRACK_GLYCOSIDE]
        gly.sort(key=lambda r: (_aff(r), -_sile(r), r["ligand"].id))
        selected = gly[:k]
        return selected, {r["ligand"].id for r in selected[:1]}
    if mode == TCM_TRACK_AGLYCONE:
        agly = [r for r in rows if _track_of(r) == TCM_TRACK_AGLYCONE]
        agly.sort(key=lambda r: (-_sile(r), _aff(r), r["ligand"].id))
        selected = agly[:k]
        return selected, {r["ligand"].id for r in selected[:1]}

    gly_bucket = sorted(
        (r for r in rows if _track_of(r) == TCM_TRACK_GLYCOSIDE),
        key=lambda r: (_aff(r), -_sile(r), r["ligand"].id),
    )
    other_bucket = sorted(
        (r for r in rows if _track_of(r) != TCM_TRACK_GLYCOSIDE),
        key=lambda r: (-_sile(r), _aff(r), r["ligand"].id),
    )
    q = max(0.0, min(1.0, float(quota)))
    if len(rows) <= k or q <= 0.0:
        ordered = sorted(rows, key=lambda r: (-_sile(r), _aff(r), r["ligand"].id))[:k]
        reps: set[str] = set()
        if gly_bucket:
            reps.add(gly_bucket[0]["ligand"].id)
        if other_bucket:
            reps.add(other_bucket[0]["ligand"].id)
        return ordered, reps

    if q <= 0.5:
        reserve_gly = min(
            len(gly_bucket), max(1 if gly_bucket and k >= 2 else 0, math.floor(k * q))
        )
        reserve_other = min(
            len(other_bucket), max(1 if other_bucket and k >= 2 else 0, math.floor(k * q))
        )
    else:
        reserve_gly = min(len(gly_bucket), math.floor(k * q))
        reserve_other = min(len(other_bucket), max(0, k - reserve_gly))

    picked: list[dict[str, Any]] = []
    picked_ids: set[str] = set()
    for r in gly_bucket[:reserve_gly] + other_bucket[:reserve_other]:
        lid = r["ligand"].id
        if lid not in picked_ids:
            picked.append(r)
            picked_ids.add(lid)
    quota_reps = set(picked_ids)

    if len(picked) < k:
        remainder = sorted(
            (r for r in rows if r["ligand"].id not in picked_ids),
            key=lambda r: (-_sile(r), _aff(r), r["ligand"].id),
        )
        for r in remainder:
            if len(picked) >= k:
                break
            picked.append(r)
            picked_ids.add(r["ligand"].id)
    return picked[:k], quota_reps


def export_screening_results_csv(candidates: list[ScreeningCandidateRow], csv_path: Path) -> Path:
    """Exports the final candidate table (P1-8 export layer).

    ``Rank`` is the **ECR composite rank** (a consensus of affinity, SILE, CNN
    score and anchor match), *not* the affinity rank.  A molecule ranked #1 here
    can be #7 by pure binding energy; read ``Rank_By_Affinity`` for the affinity
    leaderboard.  This caveat is repeated in the README because the historical
    column name invites exactly that misreading.

    Ranking is **dual-track**: ``Track`` is ``parent`` or ``aglycone`` and
    ``Rank_By_Affinity`` / ``Rank_By_ECR`` restart at 1 inside each track (see
    :func:`assign_dual_track_ranks`).  ``ECR_Rank`` / ``Rank`` stay global for
    backward compatibility with older tooling.

    The ``Affinity`` compatibility column carries the **primary-seed** single-run
    docking score (``affinity_seed0``) so that /verify T1 - which re-docks with
    ``seed = tier2_seeds[0]`` from conf.txt - reproduces it bit-for-bit; the
    multi-seed mean stays available in ``Affinity_Mean_kcal_mol``.

    Serialisation hardening (P1-8, same contract as ``full_library_scores.csv``):

    * UTF-8 **with BOM** and ``csv.QUOTE_ALL`` - Excel otherwise rewrites a
      purely numeric-looking id (``40091e33`` -> ``4.01E+37``) and destroys the
      join key to every other delivery table;
    * text cells still pass through :func:`_csv_safe` (formula-injection
      neutralisation); the ``="id"`` trick is deliberately **not** used because
      it makes ids unparseable for pandas / R / ``verify``;
    * numeric cells are fixed-decimal plain numbers (``_fmt_num``) so
      ``float(cell)`` works in every reader that honours the quoting.

    Existing columns are never removed or reordered - P1 columns are appended.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    # Recompute defensively: the exporter is a public function and is also called
    # directly (tests, ad-hoc replays) with rows that never went through finalize.
    assign_dual_track_ranks(candidates)
    assign_tcm_track_ranks(candidates)

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(list(SCREENING_RESULTS_CSV_COLUMNS))
        for position, c in enumerate(candidates, start=1):
            inchikey = getattr(c, "inchikey", "") or ""
            if not inchikey and c.smiles:
                try:
                    m = Chem.MolFromSmiles(c.smiles)
                    if m is not None:
                        inchikey = Chem.MolToInchiKey(m)
                except Exception:
                    pass
            affinity_compat = c.affinity_seed0 if c.affinity_seed0 is not None else c.affinity_mean
            # ``Rank`` is the global ECR composite rank (legacy semantics); the
            # per-track ranks live in the appended Rank_By_* columns.
            overall_rank = c.ecr_rank if c.ecr_rank and c.ecr_rank > 0 else position
            pains_clean = getattr(c, "pains_clean", None)
            writer.writerow(
                [
                    overall_rank,
                    _csv_safe(c.ligand_id),
                    _csv_safe(c.ligand_name or ""),
                    _csv_safe(c.derivative_type),
                    _csv_safe(c.parent_id or ""),
                    _fmt_num(c.affinity_mean, 3),
                    _fmt_num(c.affinity_std, 3),
                    _fmt_num(affinity_compat, 3),  # Affinity alias mirrors the primary seed
                    _fmt_num(c.pose_rmsd_seed, 3),
                    _fmt_num(c.sile, 4),
                    _fmt_num(c.le, 4),
                    _fmt_num(c.lle, 4),
                    _fmt_num(c.strain_energy, 3),
                    _fmt_num(c.cnn_score, 4),
                    _fmt_num(c.cnn_affinity, 4),
                    _fmt_num(c.anchor_match_ratio, 2),
                    1 if c.posebusters_ok else 0,
                    _fmt_num(c.ecr_score, 5),
                    int(c.ecr_rank or 0),
                    int(c.cluster_id or 0),
                    1 if c.is_cluster_rep else 0,
                    _csv_safe(";".join(c.alerts)),
                    _csv_safe(inchikey),
                    _csv_safe(c.smiles or ""),
                    _fmt_num(c.affinity_corrected, 3),
                    _csv_safe(c.best_pose_path or ""),
                    # --- P1-8 appended columns ---
                    c.track,
                    int(c.rank_by_affinity or 0),
                    int(c.rank_by_ecr or 0),
                    # Unknown PAINS status (very old checkpoint without alerts) is
                    # written as an empty cell, never as a false "clean".
                    ("" if pains_clean is None else (1 if pains_clean else 0)),
                    1 if getattr(c, "is_clean_cluster_rep", False) else 0,
                    "" if c.plip_hbonds is None else int(c.plip_hbonds),
                    "" if c.plip_anchor_hbonds is None else int(c.plip_anchor_hbonds),
                    "" if c.plip_hydrophobic is None else int(c.plip_hydrophobic),
                    "" if c.plip_pi_salt_bridge is None else int(c.plip_pi_salt_bridge),
                    # --- P1.5 MD-feedback columns ---
                    _csv_safe(getattr(c, "strain_method", "") or ""),
                    _csv_safe(getattr(c, "geometry_defect_gate", "PASS") or "PASS"),
                    _fmt_num(getattr(c, "plip_motif_score", None), 4),
                    (
                        ""
                        if getattr(c, "plip_bidentate_hit", None) is None
                        else (1 if c.plip_bidentate_hit else 0)
                    ),
                    _csv_safe(getattr(c, "plip_matched_motifs", "") or ""),
                    _csv_safe(getattr(c, "tcm_track", TCM_TRACK_NON_GLYCOSIDE)),
                    int(getattr(c, "track_rank", 0) or 0),
                    1 if getattr(c, "is_track_rep", False) else 0,
                ]
            )
    return csv_path


#: Sentinel affinity used by the docking engines / runner for "no usable pose"
#: (see ``_run_tier1_workers``).  Anything at or above this value is a failed dock,
#: never a score.
FULL_LIBRARY_AFFINITY_SENTINEL = 900.0

#: Column header of ``full_library_scores.csv`` (P0a-2).  One row per ligand that
#: entered the docking pool, regardless of how the funnel trimmed it - the
#: delivered ``screening_results.csv`` only carries the survivors, which for the
#: MKK4 run was 100 of 6,489 scored molecules.
FULL_LIBRARY_CSV_COLUMNS: tuple[str, ...] = (
    "Ligand_ID",
    "Name",
    "Derivative_Type",
    "Parent_ID",
    # JSON array of *all* parents (P0b-7): one aglycone can be hydrolysed from
    # several glycosides, and a single Parent_ID column silently drops the rest.
    "Parent_IDs",
    "Tier1_Affinity",
    "Tier2_Affinity_Mean",
    "Tier2_Affinity_Std",
    "Tier2_RMSD_Seed",
    "Tier2_Converged",
    "Reached_Tier3",
    "Status",
)

#: ``Status`` vocabulary of ``full_library_scores.csv``.
#:
#: ``dock_failed`` absorbs every molecule without a *physically usable* score:
#: the 900 sentinel / missing pose (engine failure) **and** a positive binding
#: free energy.  The plan's contract (§三 / §4.3 ②) is explicit that a positive
#: affinity is a failed dock - it used to be exported as ``unphysical_positive``,
#: which kept a +349.6 kcal/mol "hit" visible as a scored molecule.
STATUS_DOCK_FAILED = "dock_failed"
STATUS_TIER1_ONLY = "tier1_only"
STATUS_TIER2 = "tier2"
STATUS_TIER3 = "tier3"

#: Highest affinity (kcal/mol) that can still be a real binding score.  Vina-style
#: scoring is negative for a favourable pose; ``0 < dG < 900`` is numerically
#: finite but physically meaningless, so it must never rank or converge.
FULL_LIBRARY_AFFINITY_MAX = 0.0


def _tier1_affinity_is_valid(affinity: float | None) -> bool:
    """A tier-1 affinity is a *recorded* score only below the 900 sentinel."""
    return affinity is not None and affinity < FULL_LIBRARY_AFFINITY_SENTINEL


def _affinity_is_physical(affinity: float | None) -> bool:
    """Is this a usable binding score (``dG <= 0`` and below the sentinel)?

    Positive affinities are excluded here rather than only in the CSV: they must
    not enter SILE ranking, multi-seed convergence, the strain-corrected mean or
    the tier-2 fallback pool.  ``0.0`` stays physical (it is not positive).
    """
    if affinity is None:
        return False
    try:
        value = float(affinity)
    except (TypeError, ValueError):
        return False
    return value <= FULL_LIBRARY_AFFINITY_MAX and value < FULL_LIBRARY_AFFINITY_SENTINEL


#: ``eliminated_by`` reason for a molecule dropped by the tier-1 cut-off.
#:
#: P1-9 replaced the single SILE ranking with ``SILE Top X% ∪ Affinity Top Y%``,
#: so "dropped by tier 1" is no longer synonymous with "lost on SILE".  Writing
#: ``tier1_sile`` for a molecule that lost the affinity leg would be a false
#: audit trail, hence the new, mode-neutral reason.  ``tier1_sile`` stays in the
#: vocabulary (read-only) so ledgers written by a pre-P1 run still load.
TIER1_CUTOFF = "tier1_cutoff"


def select_tier1_promotions(
    valid: list[dict[str, Any]],
    keep_ratio: float,
    affinity_ratio: float,
    max_candidates: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """``SILE Top X% ∪ Affinity Top Y%`` tier-1 promotion (P1-9).

    Pure SILE (``-dG / N_heavy^0.3``) is size-biased: a 420-550 Da inhibitor with
    a far better binding energy still loses to a small fragment on efficiency.
    The MKK4 run lost whole chemotypes that way.  Taking the **union** of an
    efficiency leaderboard and a raw-affinity leaderboard keeps both signals.

    Contract:

    * both legs are computed over the *same* ``valid`` pool (physically usable
      scores only - the caller filters positive affinities out beforehand);
    * each leg keeps ``ceil(len(valid) * ratio)`` molecules, at least 1;
    * the union is then capped at ``max_candidates``.  When the cap actually
      binds, survivors are filled in **three ordered tiers** (see the note below
      for why the SILE leg comes first);
    * ``affinity_ratio <= 0`` reproduces the pre-P1 single-track behaviour
      exactly (SILE leg only), so the old result stays reachable.

    Cap-binding priority (the cap binds when ``len(union) > max_candidates``):

    1. **SILE-leg winners first**, ordered by SILE rank.  The SILE leg *is* the
       pre-P1 gate, so its survivors are exactly what the old cut-off promoted.
    2. **Then affinity-leg winners**, ordered by affinity rank (best binder
       first) - the signal the new leg exists to contribute.
    3. **Ligand id as the final deterministic tie-break**, so the same input
       always yields the same table.

    Rule 1 is not a preference, it is an invariant: filling the cap any other
    way (e.g. by rank-sum across the two legs) silently drops molecules the P0
    cut-off kept - measured at **120 of 944 P0 survivors** on the real
    6,489-molecule MKK4 universe - which would be a regression disguised as an
    "additive" dual-track promotion.  Ordering SILE winners first makes the
    result a **monotone superset of the P0 survivors: zero P0 losses**, pinned
    by ``test_dual_track_is_a_monotone_superset_of_the_p0_survivors``.

    Args:
        valid: tier-1 rows, each a dict with ``ligand``/``affinity``/``sile``.
        keep_ratio: SILE-leg fraction (``tier1_keep_ratio``, default 0.15).
        affinity_ratio: affinity-leg fraction (``tier1_affinity_ratio``).
        max_candidates: hard cap (``tier1_max_candidates``).

    Returns:
        ``(promoted_rows, detail_by_ligand_id, stats)``.  ``detail`` carries the
        numbers the decision used (``sile_rank`` / ``affinity_rank`` /
        ``kept_sile`` / ``kept_affinity`` / ``n_union`` / ``n_valid``) for the
        audit ledger; ``stats`` carries the same aggregate counts for logging.
    """
    n_valid = len(valid)
    if n_valid == 0:
        return [], {}, {"n_valid": 0, "n_union": 0, "kept_sile": 0, "kept_affinity": 0, "kept": 0}

    # --- leg 1: efficiency (higher SILE is better) ---
    by_sile = sorted(
        valid,
        key=lambda r: (
            -float(r.get("sile") or 0.0),
            float(r.get("affinity") or 0.0),
            r["ligand"].id,
        ),
    )
    k_sile = max(1, min(n_valid, math.ceil(n_valid * keep_ratio)))

    # --- leg 2: raw affinity (more negative is better) ---
    dual = float(affinity_ratio) > 0.0
    if dual:
        by_affinity = sorted(
            valid,
            key=lambda r: (
                float(r.get("affinity") or 0.0),
                -float(r.get("sile") or 0.0),
                r["ligand"].id,
            ),
        )
        k_affinity = max(1, min(n_valid, math.ceil(n_valid * float(affinity_ratio))))
    else:
        by_affinity = []
        k_affinity = 0

    sile_ids = [r["ligand"].id for r in by_sile[:k_sile]]
    affinity_ids = [r["ligand"].id for r in by_affinity[:k_affinity]]
    kept_sile = set(sile_ids)
    kept_affinity = set(affinity_ids)
    union_ids = kept_sile | kept_affinity

    # Per-ligand rank detail is needed for both the cap decision and the ledger.
    sile_rank = {r["ligand"].id: i for i, r in enumerate(by_sile, start=1)}
    affinity_rank = {r["ligand"].id: i for i, r in enumerate(by_affinity, start=1)}
    row_by_id = {r["ligand"].id: r for r in valid}

    if len(union_ids) > max_candidates:
        # The cap binds.  Priority order, and the reason for each rule:
        #
        # 1. SILE-leg winners first.  The SILE leg is the pre-P1 gate, so its
        #    survivors are exactly what the old code would have promoted.  A
        #    "union" that could push a molecule out of a set the old cut-off kept
        #    is not a union - it would silently regress the P0 result while
        #    claiming to only add molecules.  This keeps the change monotone:
        #    every P0 survivor survives.
        # 2. Then affinity-leg winners, ordered by affinity rank (best binder
        #    first), which is the signal the new leg exists to contribute.
        # 3. Deterministic tie-break on ligand id so the same input always
        #    yields the same table.
        def _cap_key(lig_id: str) -> tuple[int, float, str]:
            in_sile = lig_id in kept_sile
            if in_sile:
                return (0, float(sile_rank.get(lig_id, n_valid + 1)), lig_id)
            return (1, float(affinity_rank.get(lig_id, n_valid + 1)), lig_id)

        promoted_ids = sorted(union_ids, key=_cap_key)[:max_candidates]
    else:
        promoted_ids = sorted(union_ids, key=lambda lid: (sile_rank.get(lid, n_valid + 1), lid))

    # Keep the historical output ordering (SILE descending) so downstream tiers
    # and every existing test see the same sequence they always did.
    promoted_ids = sorted(promoted_ids, key=lambda lid: sile_rank.get(lid, n_valid + 1))
    promoted = [row_by_id[lid] for lid in promoted_ids]

    detail: dict[str, dict[str, Any]] = {}
    for lig_id in union_ids - set(promoted_ids):
        # In the union but cut by the cap: still a tier-1 cut-off elimination.
        detail[lig_id] = {
            "sile": round(float(row_by_id[lig_id].get("sile") or 0.0), 6),
            "sile_rank": sile_rank.get(lig_id, 0),
            "affinity_rank": affinity_rank.get(lig_id, 0),
            "kept_sile": lig_id in kept_sile,
            "kept_affinity": lig_id in kept_affinity,
            "n_union": len(union_ids),
            "n_valid": n_valid,
            "kept": len(promoted_ids),
            "capped_by": max_candidates,
        }
    for lig_id, row in row_by_id.items():
        if lig_id in union_ids:
            continue
        detail[lig_id] = {
            "sile": round(float(row.get("sile") or 0.0), 6),
            "sile_rank": sile_rank.get(lig_id, 0),
            "affinity_rank": affinity_rank.get(lig_id, 0),
            "kept_sile": False,
            "kept_affinity": False,
            "n_union": len(union_ids),
            "n_valid": n_valid,
            "kept": len(promoted_ids),
        }
    stats = {
        "n_valid": n_valid,
        "n_union": len(union_ids),
        "kept_sile": len(kept_sile),
        "kept_affinity": len(kept_affinity),
        "kept": len(promoted_ids),
        "capped": len(union_ids) > max_candidates,
    }
    return promoted, detail, stats


def _fmt_num(value: float | None, digits: int = 3) -> str:
    """Fixed-decimal rendering of a numeric cell; empty string for missing.

    Numeric cells deliberately bypass :func:`_csv_safe`: it would prefix a
    negative affinity (``-8.5``) with an apostrophe and turn the column into
    text for every downstream consumer.
    """
    if value is None:
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return ""


def classify_full_library_status(
    ligand_id: str,
    tier1_affinity: float | None,
    has_tier2: bool,
    has_tier3: bool,
    dock_failed_ids: set[str] | frozenset[str] = frozenset(),
) -> str:
    """Derive the per-ligand ``Status`` cell (priority order).

    * ``dock_failed``          - tier-1 affinity missing / >= 900 sentinel, the
                                  runner flagged the ligand as a failed dock, or
                                  the affinity is positive (``> 0 kcal/mol``): a
                                  positive binding free energy is not a score and
                                  is routed to ``dock_failed`` at runtime, so the
                                  export must not present it as a molecule that
                                  merely "reached tier 1".
    * ``tier3`` / ``tier2`` / ``tier1_only`` - deepest tier the ligand reached.
    """
    if not _tier1_affinity_is_valid(tier1_affinity) or str(ligand_id) in dock_failed_ids:
        return STATUS_DOCK_FAILED
    if not _affinity_is_physical(tier1_affinity):
        return STATUS_DOCK_FAILED
    if has_tier3:
        return STATUS_TIER3
    if has_tier2:
        return STATUS_TIER2
    return STATUS_TIER1_ONLY


def export_full_library_csv(
    checkpoint_state: CheckpointState | dict[int, dict[str, dict[str, Any]]],
    ligand_dict: dict[str, PreparedLigand] | None,
    out_path: Path,
    dock_failed_ids: set[str] | frozenset[str] = frozenset(),
) -> tuple[Path, int]:
    """Export one row per docked ligand (``full_library_scores.csv``, P0a-2).

    The row set is exactly the tier-1 checkpoint records - i.e. every molecule
    that was actually docked, which is what /verify T5 and the P0a acceptance
    rule ("rows == checkpoint tier-1 records") expect.  Ligands without a tier-1
    record (run aborted before docking them) are *not* invented here; they stay
    in ``funnel.csv`` as the ``aborted`` bucket.

    Tier-2 / tier-3 columns come from the respective checkpoint tiers so a
    molecule eliminated by the tier-2 ratio cut still carries its multi-seed
    score.  Text columns go through :func:`_csv_safe`; numeric columns do not.

    File encoding is UTF-8 **with BOM** and every field is quoted
    (``csv.QUOTE_ALL``): Excel would otherwise rewrite a purely numeric-looking
    ligand id (``40091e33`` -> ``4.01E+37``) and silently destroy the join key to
    the delivery tables.  Quoting the text id columns is the plan's prescribed
    defence; it deliberately does *not* use the ``="id"`` trick, which would make
    every id unparseable for pandas/R/``verify``.  Numeric cells stay fixed-decimal
    plain numbers (``_fmt_num``), so ``float(cell)`` still works for every reader
    that honours the quoting (the BOM is consumed by ``encoding="utf-8-sig"``).
    """
    by_tier = checkpoint_state if isinstance(checkpoint_state, dict) else {}
    tier1: dict[str, dict[str, Any]] = dict(by_tier.get(1, {}) or {})
    tier2: dict[str, dict[str, Any]] = dict(by_tier.get(2, {}) or {})
    tier3: dict[str, dict[str, Any]] = dict(by_tier.get(3, {}) or {})
    ligs = ligand_dict or {}
    failed_ids = {str(x) for x in (dock_failed_ids or ())}

    rows: list[tuple[tuple[int, float, str], list[str]]] = []
    for lig_id in sorted(tier1):
        rec = tier1[lig_id] or {}
        raw_aff = rec.get("affinity")
        try:
            aff1: float | None = float(raw_aff) if raw_aff is not None else None
        except (TypeError, ValueError):
            aff1 = None
        rec2 = tier2.get(lig_id) or {}
        rec3_present = lig_id in tier3
        status = classify_full_library_status(lig_id, aff1, bool(rec2), rec3_present, failed_ids)

        lig = ligs.get(lig_id)
        if lig is None:
            name, dtype, parent_id, parent_ids = lig_id, "original", None, []
        else:
            name = getattr(lig, "name", None) or lig_id
            dtype = getattr(lig, "derivative_type", "original") or "original"
            parent_id = getattr(lig, "parent_id", None)
            # ``parent_ids`` is added by P0b-7; until then a ligand has at most its
            # single ``parent_id``.  Always a JSON array so the cell is machine
            # parseable (``[]`` for an original molecule, never an empty string).
            parent_ids = list(getattr(lig, "parent_ids", None) or [])
            if not parent_ids and parent_id:
                parent_ids = [str(parent_id)]

        aff2_mean = rec2.get("affinity_mean")
        aff2_std = rec2.get("affinity_std")
        rmsd = rec2.get("pose_rmsd_seed")
        converged = rec2.get("is_converged")

        row = [
            _csv_safe(lig_id),
            _csv_safe(name or ""),
            _csv_safe(dtype or "original"),
            _csv_safe(parent_id or ""),
            _csv_safe(json.dumps([str(x) for x in parent_ids], ensure_ascii=False)),
            _fmt_num(aff1),
            _fmt_num(aff2_mean),
            _fmt_num(aff2_std),
            _fmt_num(rmsd),
            "" if converged is None else (1 if converged else 0),
            1 if rec3_present else 0,
            _csv_safe(status),
        ]
        # Sort: physical scores ascending (best first); failed / positive "scores"
        # go to the bottom (they are not results, so they must not outrank one).
        sort_aff = aff1 if _affinity_is_physical(aff1) else float("inf")
        rows.append(((0 if sort_aff != float("inf") else 1, sort_aff, lig_id), row))

    rows.sort(key=lambda item: item[0])

    n_missing_meta = sum(1 for lid in tier1 if lid not in ligs)
    if n_missing_meta:
        log.warning(
            "full_library_scores.csv: %d tier-1 ligand(s) have no PreparedLigand metadata "
            "(Name/Derivative_Type fall back to the ligand id / 'original')",
            n_missing_meta,
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # UTF-8 BOM + QUOTE_ALL: see the docstring - the BOM is what makes Excel read
    # the file as UTF-8, QUOTE_ALL keeps every text id in one quoted cell.
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(list(FULL_LIBRARY_CSV_COLUMNS))
        for _, row in rows:
            writer.writerow(row)
    log.info(
        "full_library_scores.csv: exported %d row(s) from %d tier-1 checkpoint record(s) -> %s",
        len(rows),
        len(tier1),
        out_path,
    )
    return out_path, len(rows)


# ---------------------------------------------------------------------------
# Chemotype-stratified funnel retention (P0a-3, plan v2 §4.3 ④)
# ---------------------------------------------------------------------------

CHEMOTYPE_PLAIN = "plain"
CHEMOTYPE_GLYCOSIDE = "glycoside"
CHEMOTYPE_AGLYCONE = "aglycone"
CHEMOTYPE_MACROCYCLE = "macrocycle"

#: Reporting order of the chemotype table (one row per class, always present so a
#: zero-retention class is visible instead of silently missing).
CHEMOTYPE_ORDER: tuple[str, ...] = (
    CHEMOTYPE_PLAIN,
    CHEMOTYPE_GLYCOSIDE,
    CHEMOTYPE_AGLYCONE,
    CHEMOTYPE_MACROCYCLE,
)

#: A ring with at least this many atoms is a macrocycle (the MKK4 run's 101
#: ``>= 12``-membered rings were the ones Meeko broke and the engines mangled).
MACROCYCLE_MIN_RING_SIZE = 12

#: ``funnel_by_chemotype.csv`` header (P0a-3).  ``N_*`` are molecule counts,
#: ``Retention_*`` are ``N_x / N_Input`` as fixed-decimal numbers (empty when
#: ``N_Input == 0`` so the cell never becomes a bogus 0/0).
FUNNEL_BY_CHEMOTYPE_COLUMNS: tuple[str, ...] = (
    "Chemotype",
    "N_Input",
    "N_Tier1_Scored",
    "N_Tier2_Scored",
    "N_Tier3_Scored",
    "N_Delivered",
    "N_Dock_Failed",
    "N_Eliminated",
    "Retention_Tier1",
    "Retention_Tier2",
    "Retention_Tier3",
    "Retention_Delivered",
    # P1-12 coverage gate (appended - the 12 columns above are unchanged).
    "Flag",
)

#: P1-12 coverage gate: a chemotype losing more than ``1 - 5%`` of a stage's input
#: is reported, but only once the stage's input is large enough for the rate to
#: mean anything.  Both numbers are deliberately explicit rather than "tuned":
#: at ``n = 30`` a 5% rate is 1.5 molecules, so below that a single elimination
#: flips the verdict between 0% and 3.3% and the flag would be noise.
COVERAGE_MIN_STAGE_INPUT = 30
COVERAGE_MIN_RETENTION = 0.05
#: ``Flag`` cell values.  Empty = nothing to report (the common case), which keeps
#: the column quiet and greppable.
COVERAGE_FLAG_OK = ""
COVERAGE_FLAG_LOW = "COVERAGE_LOW"

#: Complete ``eliminated_by`` vocabulary written to ``eliminated.jsonl``.  A
#: resume only accepts these values back from the ledger: an unknown reason is a
#: corrupt/hand-edited line, and inventing vocabulary from it would silently widen
#: the audit contract.
ELIMINATED_BY_VOCABULARY: frozenset[str] = frozenset(
    {
        # Read-only legacy reason: a pre-P1 ledger wrote ``tier1_sile`` for every
        # tier-1 cut-off.  P1-9 no longer *writes* it (the cut-off is the
        # mode-neutral ``tier1_cutoff``), but it must stay loadable so an old
        # ``eliminated.jsonl`` still resumes with its original reasons.
        "tier1_sile",
        # P1-9: tier-1 promotion is ``SILE Top X% ∪ Affinity Top Y%``, so the
        # reason no longer names a single metric.
        "tier1_cutoff",
        "tier2_strain",
        "tier2_convergence",
        "tier2_ratio",
        "dock_failed",
        "posecheck_bond_length",
        "posecheck_unavailable",
        "prep_timeout",
    }
)

#: ``eliminated_by`` values that describe a funnel / QC elimination.  A
#: ``dock_failed`` molecule is *not* an elimination: it was never scored, and it
#: already has its own column + funnel bucket.
FUNNEL_ELIMINATED_BY: frozenset[str] = ELIMINATED_BY_VOCABULARY - {"dock_failed"}


@lru_cache(maxsize=8192)
def _largest_ring_size(smiles: str) -> int:
    """Size of the largest ring in ``smiles`` (0 when it cannot be parsed)."""
    if not smiles:
        return 0
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:  # 降级兜底 - chemotype reporting must never break a run
        return 0
    if mol is None:
        return 0
    rings = mol.GetRingInfo().AtomRings()
    return max((len(ring) for ring in rings), default=0)


def classify_chemotype(lig: PreparedLigand | None, ligand_id: str = "") -> str:
    """Bucket one ligand into ``plain / glycoside / aglycone / macrocycle``.

    Precedence is ``aglycone > glycoside > macrocycle > plain``, and each level
    consults both the metadata and the id suffix the library writes
    (``<hex>_glycoside`` / ``<hex>_aglycone``): the derivative marker is
    authoritative for aglycones (they are derived *from* a glycoside and would
    otherwise be double-counted), a sugar-bearing ligand stays a glycoside, and a
    large ring without either feature is a macrocycle.  A molecule with two
    features is counted exactly once, so the class counts always sum to the input.
    """
    lid = str(ligand_id or "")
    derivative = getattr(lig, "derivative_type", "original") if lig is not None else "original"
    profile = getattr(lig, "qc_profile", None) if lig is not None else None

    # Each level consults *both* the metadata and the id suffix the library
    # writes (``<hex>_glycoside`` / ``<hex>_aglycone``): a manifest can be
    # metadata-light or carry a stale ``is_glycoside`` flag, and the suffix is
    # the only signal that survives that gap.  The suffix tests must therefore
    # sit *before* the ring test - that test returns, and used to swallow every
    # suffix signal for macrocyclic ligands (P0b-6 / t7).
    if derivative == "aglycone" or lid.endswith("_aglycone"):
        return CHEMOTYPE_AGLYCONE
    if bool(getattr(profile, "is_glycoside", False)) or lid.endswith("_glycoside"):
        return CHEMOTYPE_GLYCOSIDE
    if lig is not None and (
        _largest_ring_size(getattr(lig, "smiles", None) or "") >= MACROCYCLE_MIN_RING_SIZE
    ):
        return CHEMOTYPE_MACROCYCLE
    return CHEMOTYPE_PLAIN


def _fmt_rate(numerator: int, denominator: int, digits: int = 4) -> str:
    if denominator <= 0:
        return ""
    return f"{numerator / denominator:.{digits}f}"


def evaluate_coverage_gate(
    counts_by_chemotype: dict[str, dict[str, int]],
) -> dict[str, dict[str, Any]]:
    """Per-chemotype per-stage coverage verdict (P1-12).

    The MKK4 delivery lost an entire chemotype (0/100 glycosides) and the only
    artefacts recorded it as a *retention number*, not as a finding - a reader had
    to notice that ``glycoside 0.0000`` was unlike the other rows.  This gate turns
    that into an explicit flag.

    For each chemotype and each stage, the *stage input* is the previous stage's
    survivor count (tier-1 input = ``N_Input``).  The stage is flagged when

        ``retention < COVERAGE_MIN_RETENTION`` **and** ``stage_input >= COVERAGE_MIN_STAGE_INPUT``

    Both halves matter: without the rate test every small chemotype looks broken,
    and without the input test a chemotype of 4 molecules where 1 survives to
    tier-3 would be flagged at 25%-of-nothing.  The thresholds are exposed as
    module constants so a project can point at them instead of re-deriving them.

    Delivered coverage is measured against ``N_Input`` (the whole chemotype), which
    is what a reviewer means by "did any of this chemotype make it through".

    Args:
        counts_by_chemotype: ``{chemotype: {...counts...}}`` as built by
            :func:`export_funnel_by_chemotype_csv`.

    Returns:
        ``{chemotype: {"flag": str, "stages": {stage: {...}}}}`` where ``stages``
        carries ``input``/``kept``/``retention``/``flagged`` for every stage.
    """
    # (label, numerator key, denominator key, denominator fallback key)
    stages: tuple[tuple[str, str], ...] = (
        ("tier1", "input"),
        ("tier2", "tier1"),
        ("tier3", "tier2"),
        ("delivered", "input"),
    )
    verdicts: dict[str, dict[str, Any]] = {}
    for name, c in counts_by_chemotype.items():
        stage_info: dict[str, dict[str, Any]] = {}
        flagged_stages: list[str] = []
        for stage, denom_key in stages:
            kept = int(c.get(stage, 0))
            denom = int(c.get(denom_key, 0))
            retention = (kept / denom) if denom > 0 else None
            low = (
                retention is not None
                and denom >= COVERAGE_MIN_STAGE_INPUT
                and retention < COVERAGE_MIN_RETENTION
            )
            stage_info[stage] = {
                "input": denom,
                "kept": kept,
                "retention": retention,
                "flagged": low,
            }
            if low:
                flagged_stages.append(stage)
        verdicts[name] = {
            "flag": COVERAGE_FLAG_LOW if flagged_stages else COVERAGE_FLAG_OK,
            "stages": stage_info,
            "flagged_stages": flagged_stages,
        }
    return verdicts


def export_funnel_by_chemotype_csv(
    checkpoint_state: CheckpointState | dict[int, dict[str, dict[str, Any]]],
    ligand_dict: dict[str, PreparedLigand] | None,
    out_path: Path,
    delivered_ids: set[str] | frozenset[str] | None = None,
    dock_failed_ids: set[str] | frozenset[str] | None = None,
    eliminated_by: dict[str, str] | None = None,
) -> tuple[Path, int]:
    """Write per-chemotype retention rates (``funnel_by_chemotype.csv``, P0a-3).

    The table answers the question the MKK4 post-mortem could not: *at which
    stage does each chemotype disappear?*  For that run the answer was "完整糖苷
    Top 100 存活 0/100", but with no chemotype-stratified ledger the cause could
    only be inferred.  One row per chemotype (all four always present), counts from
    the checkpoint + the elimination ledger, rates as ``count / N_Input``.
    """
    by_tier = checkpoint_state if isinstance(checkpoint_state, dict) else {}
    tier1: dict[str, dict[str, Any]] = dict(by_tier.get(1, {}) or {})
    tier2: dict[str, dict[str, Any]] = dict(by_tier.get(2, {}) or {})
    tier3: dict[str, dict[str, Any]] = dict(by_tier.get(3, {}) or {})
    ligs = ligand_dict or {}
    delivered = {str(x) for x in (delivered_ids or ())}
    failed = {str(x) for x in (dock_failed_ids or ())}
    eliminated = dict(eliminated_by or {})

    chemotype_of: dict[str, str] = {
        str(lid): classify_chemotype(lig, str(lid)) for lid, lig in ligs.items()
    }

    def _bucket(ligand_id: str) -> str:
        # A tier-1 record without PreparedLigand metadata (manifest gap) is still
        # counted: classify from the id suffix instead of dropping the row.
        return chemotype_of.get(str(ligand_id)) or classify_chemotype(None, str(ligand_id))

    counts: dict[str, dict[str, int]] = {
        name: {
            "input": 0,
            "tier1": 0,
            "tier2": 0,
            "tier3": 0,
            "delivered": 0,
            "failed": 0,
            "eliminated": 0,
        }
        for name in CHEMOTYPE_ORDER
    }
    for lid in ligs:
        counts[_bucket(lid)]["input"] += 1
    for lid in tier1:
        counts[_bucket(lid)]["tier1"] += 1
    for lid in tier2:
        counts[_bucket(lid)]["tier2"] += 1
    for lid in tier3:
        counts[_bucket(lid)]["tier3"] += 1
    for lid in delivered:
        counts[_bucket(lid)]["delivered"] += 1
    for lid in failed:
        counts[_bucket(lid)]["failed"] += 1
    for lid, reason in eliminated.items():
        if reason in FUNNEL_ELIMINATED_BY:
            counts[_bucket(lid)]["eliminated"] += 1

    # P1-12 coverage gate: flag a chemotype that a stage nearly wiped out.
    coverage = evaluate_coverage_gate(counts)

    rows: list[list[str]] = []
    for name in CHEMOTYPE_ORDER:
        c = counts[name]
        rows.append(
            [
                name,
                str(c["input"]),
                str(c["tier1"]),
                str(c["tier2"]),
                str(c["tier3"]),
                str(c["delivered"]),
                str(c["failed"]),
                str(c["eliminated"]),
                _fmt_rate(c["tier1"], c["input"]),
                _fmt_rate(c["tier2"], c["input"]),
                _fmt_rate(c["tier3"], c["input"]),
                _fmt_rate(c["delivered"], c["input"]),
                coverage[name]["flag"],
            ]
        )

    for name in CHEMOTYPE_ORDER:
        verdict = coverage[name]
        if verdict["flag"] != COVERAGE_FLAG_LOW:
            continue
        detail = ", ".join(
            f"{stage} {verdict['stages'][stage]['kept']}/{verdict['stages'][stage]['input']}"
            f" = {verdict['stages'][stage]['retention']:.4f}"
            for stage in verdict["flagged_stages"]
        )
        log.warning(
            "COVERAGE_LOW: chemotype %r loses more than %.0f%% of a stage with "
            "input >= %d (%s). This is a coverage finding, not just a low number - "
            "check whether the chemotype is being systematically excluded.",
            name,
            (1.0 - COVERAGE_MIN_RETENTION) * 100,
            COVERAGE_MIN_STAGE_INPUT,
            detail,
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(list(FUNNEL_BY_CHEMOTYPE_COLUMNS))
        writer.writerows(rows)
    log.info("funnel_by_chemotype.csv: %d chemotype row(s) -> %s", len(rows), out_path)
    return out_path, len(rows)


# ---------------------------------------------------------------------------
# Main ScreeningRunner
# ---------------------------------------------------------------------------


class ScreeningRunner:
    """3-Tier Hierarchical High-Throughput Virtual Screening Runner."""

    def __init__(
        self,
        config: ScreeningConfig | None = None,
        receptor_pdbqt: Path | str | None = None,
        ligands: list[PreparedLigand]
        | dict[str, PreparedLigand]
        | PreparedLibrary
        | list[Path]
        | None = None,
        out_dir: Path | str | None = None,
        engine: DockEngine | str | None = None,
        protein_pdb: Path | str | None = None,
        resume: bool = False,
        cpu_per_job: int = 2,
        batch_size: int = 500,
        callback: Callable[[ScreeningProgressEvent], None] | None = None,
        prepared_library: PreparedLibrary | None = None,
        **kwargs: Any,
    ):
        self.config = config or ScreeningConfig()
        rec_path = receptor_pdbqt or kwargs.get("receptor") or ""
        self.receptor_pdbqt = Path(rec_path)
        out_path = out_dir or kwargs.get("out_dir") or Path.cwd() / "dock_screen_out"
        self.out_dir = Path(out_path)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.protein_pdb = Path(protein_pdb) if protein_pdb else None
        raw_flex = kwargs.get("flex_pdbqt")
        self.flex_pdbqt: Path | None = Path(raw_flex) if raw_flex else None
        self.resume = resume
        self.cpu_per_job = max(1, cpu_per_job)
        self.batch_size = max(1, batch_size)
        self.callback = callback
        if getattr(self.config, "gpu_id", None) is not None:
            apply_gpu_id(self.config.gpu_id)
        # Cooperative cancellation (``cancel()``): graceful early wrap-up, the
        # report is returned normally so the caller keeps the partial results.
        self._cancel_requested = False
        # Hard abort (KeyboardInterrupt / SystemExit / GeneratorExit, i.e. a
        # BaseException raised inside a worker): MUST propagate out of run().
        # Kept in a *separate* field because "stop asking for more work" and
        # "the process is going down" are different things - sharing one flag
        # is what silently turned crashes into successful truncated reports
        # (see docs/fixes/abort-signal-2026-11-18.md).
        self._hard_abort: BaseException | None = None
        # Ligands abandoned because of a hard abort (never scored, never
        # checkpointed): reported so an aborted run cannot look complete.
        self._aborted_ids: set[str] = set()
        # Per-tier failure attribution: how many dock failures happened *inside*
        # each tier.  A failed ligand has no usable affinity and therefore also
        # drops out of that tier's output count, so deriving the tier loss from
        # (in - out) alone would count it twice - once in dock_failed, again in
        # tier1/tier2_filtered - and make a completed run report is_conserved=False
        # and /verify T5 FAIL (t15-F1).
        self._tier_failed: dict[int, int] = {1: 0, 2: 0, 3: 0}
        # Per-tier truncation: tier -> ligand ids that *entered* that tier but
        # were never evaluated because a cooperative cancel cut it short.  They
        # already carry a checkpoint record from an earlier tier, so
        # _abandoned_ligand_ids() cannot see them - and without this the report
        # absorbed them into n_funnel_filtered and closed (T12-F2).
        self._tier_truncated: dict[int, set[str]] = {1: set(), 2: set(), 3: set()}

        # Tracking state
        self.tier1_passed_ids: list[str] = []
        self.tier2_passed_ids: list[str] = []
        # Real (cross-tier) docking failure accounting for the funnel report: engine
        # crash, missing pose file or a >=900 sentinel affinity.  A set keeps the
        # count idempotent when a ligand is retried in a later tier.
        self._dock_failed_ids: set[str] = set()
        # PoseCheck bond-length gate (P0a-4): candidates removed from the final
        # table because the pose carried a bond-length issue.  A set keeps the
        # count idempotent on resume; it feeds ``n_posecheck_gated`` and is
        # *included in* ``n_funnel_filtered`` so the mass balance still closes.
        self._posecheck_gated_ids: set[str] = set()
        # P0b-6 macrocycle bookkeeping.
        # * ``_pose_restore_notes``: ligand_id -> fail-closed reason for a
        #   ``G0``/``CG0`` pose that could not be reconstructed (or whose rebuilt
        #   topology contradicts the template).  It is surfaced on the
        #   ``POSECHECK_qc_unavailable`` alert so the elimination says *why*.
        # * ``_meeko_reconstructed_ids``: poses whose delivered molecule came
        #   from the Meeko closed-ring rebuild; their GNINA ligand must be the
        #   closed-ring SDF, never the ``G0`` PDBQT.
        # * ``_routed_engine``: ligand_id -> engine that actually docked it, so
        #   the routing decision is auditable per molecule.
        self._pose_restore_notes: dict[str, str] = {}
        self._meeko_reconstructed_ids: set[str] = set()
        self._routed_engine: dict[str, str] = {}
        self._vina_engine: DockEngine | None = None
        #: ligand_id -> does its prepared PDBQT actually carry G0/CG0?  Meeko only
        #: closes rings >= 12, so a 7-11-membered ring keeps its pseudo atoms and
        #: must be docked by Vina even though it is not a macrocycle.
        self._requires_vina_cache: dict[str, bool] = {}
        # P0a-3 elimination ledger (ligand_id -> eliminated_by).  First reason wins
        # so a molecule appears in exactly one elimination bucket; it backs the
        # chemotype retention table and is mirrored into ``eliminated.jsonl``.
        self._eliminated_by: dict[str, str] = {}
        self._library_manifest_meta: dict[str, Any] = {}
        self._track_rep_ids: set[str] = set()

        # Resolve engine
        if engine is None or isinstance(engine, str):
            engine_name = engine or self.config.engine or "vina"
            found_engine = get_engine(engine_name)
            self.engine = found_engine if found_engine is not None else VinaEngine()
        else:
            self.engine = engine

        self._init_flex_receptor()

        # Checkpoint manager
        self.checkpoint = CheckpointManager(self.out_dir / "checkpoint.jsonl")

        # Catalogue ligands and loss tracking baseline
        self.prepared_lib: PreparedLibrary | None = prepared_library
        self.ligand_dict: dict[str, PreparedLigand] = {}

        raw_ligands = ligands if ligands is not None else prepared_library
        # An empty in-memory dict means "no ligands supplied": fall back to the
        # persistent PreparedLibrary so the runner never silently screens 0 molecules.
        if isinstance(raw_ligands, dict) and not raw_ligands and prepared_library is not None:
            raw_ligands = prepared_library
        if isinstance(raw_ligands, PreparedLibrary):
            self.prepared_lib = raw_ligands
            lib_path = Path(raw_ligands.path)
            # Restore the full PreparedLigand metadata (SMILES, QC profile, global
            # minimum energy) persisted by prep.library (contract §3.2 / P1-6.3)
            # instead of degrading every heavy-atom count to a blind constant.
            manifest_ligands, manifest_meta = _read_library_manifest(lib_path)
            self._library_manifest_meta = manifest_meta
            if manifest_ligands:
                wanted = set(raw_ligands.ligand_ids) if raw_ligands.ligand_ids else None
                for lid, ligand in manifest_ligands.items():
                    if wanted is None or lid in wanted:
                        self.ligand_dict[lid] = ligand
                log.info(
                    "Recovered %d prepared ligand(s) from %s",
                    len(self.ligand_dict),
                    lib_path / "library_manifest.json",
                )
            for lid in raw_ligands.ligand_ids:
                if lid in self.ligand_dict:
                    continue
                p_file = lib_path / lid / "ligand.pdbqt"
                if not p_file.is_file() and (lib_path.parent / lid / "ligand.pdbqt").is_file():
                    p_file = lib_path.parent / lid / "ligand.pdbqt"
                dtype = "aglycone" if lid.endswith("_aglycone") else "original"
                self.ligand_dict[lid] = PreparedLigand(
                    id=lid,
                    source="file",
                    pdbqt_path=str(p_file),
                    name=lid,
                    derivative_type=dtype,
                )
        elif isinstance(raw_ligands, dict):
            self.ligand_dict = dict(raw_ligands)
        elif isinstance(raw_ligands, list):
            for item in raw_ligands:
                if isinstance(item, PreparedLigand):
                    self.ligand_dict[item.id] = item
                elif isinstance(item, Path):
                    self.ligand_dict[item.stem] = PreparedLigand(
                        id=item.stem,
                        source="file",
                        pdbqt_path=str(item),
                        name=item.stem,
                    )
                elif isinstance(item, tuple) and len(item) == 2:
                    lid, p = item
                    self.ligand_dict[str(lid)] = PreparedLigand(
                        id=str(lid),
                        source="file",
                        pdbqt_path=str(p),
                        name=str(lid),
                    )

    def cancel(self) -> None:
        """Signal runner to terminate early gracefully."""
        self._cancel_requested = True

    # -----------------------------------------------------------------------
    # Execution helpers: failure accounting, batch capability, pose QC
    # -----------------------------------------------------------------------

    def _record_hard_abort(self, exc: BaseException, ligand_id: str | None = None) -> None:
        """Remember a hard abort (BaseException) raised inside a worker.

        The *first* abort wins: it is the one that explains the run.  A separate
        field (not ``_cancel_requested``) is what makes propagation independent
        of the order in which the consumer happens to read its Futures.
        """
        if self._hard_abort is None:
            self._hard_abort = exc
        if ligand_id is not None:
            self._aborted_ids.add(str(ligand_id))
        log.warning("Hard abort captured (%s) on %s", type(exc).__name__, ligand_id or "<run>")
        # T12-F3: reusing --out after a crash must not leave the previous run's
        # delivery package behind - a stale funnel.csv / screening_results.csv next
        # to an aborted run reads as "this run finished".
        # (P0a-2) full_library_scores.csv belongs to the same delivery set.
        # (P0a-3) funnel_by_chemotype.csv is part of the same delivery set too.
        for stale in (
            self.out_dir / "funnel.csv",
            self.out_dir / "screening_results.csv",
            self.out_dir / "full_library_scores.csv",
            self.out_dir / "funnel_by_chemotype.csv",
        ):
            try:
                stale.unlink(missing_ok=True)
            except OSError as unlink_exc:  # read-only dir: the abort itself still wins
                log.warning("Could not remove stale delivery file %s: %s", stale, unlink_exc)

    def _raise_pending_abort(self) -> None:
        """Re-raise a captured hard abort (order-independent), else return.

        Every worker-pool consumer calls this *after* its ``as_completed`` loop
        and *before* finalising.  A crash that landed in a Future the consumer
        never got around to reading therefore still leaves the function as an
        exception instead of being dropped on the floor.
        """
        exc = self._hard_abort
        if exc is None:
            return
        raise exc

    def _abort_gate(self) -> None:
        """Worker-side gate: stop starting work once the run is going down.

        Two distinct outcomes, matching the two distinct signals:

        * hard abort known  -> re-raise (a copy of) the original BaseException;
        * cooperative cancel -> raise :class:`_CooperativeCancel`, which the
          consumer treats as a graceful stop, not as a failure.

        Without the gate, already-submitted tasks keep docking molecules after
        the crash (measured on the tiered path: 10 dock calls for a crash on
        molecule #5), burning GPU time on a run that is discarded anyway.
        """
        exc = self._hard_abort
        if exc is not None:
            try:
                raise type(exc)(*getattr(exc, "args", ()))
            except TypeError:
                raise KeyboardInterrupt(str(getattr(exc, "args", ("aborted",))[0])) from None
        if self._cancel_requested:
            raise _CooperativeCancel()

    def _record_tier_truncation(
        self, tier: int, pending_ids: list[str], completed_ids: set[str]
    ) -> None:
        """Remember ligands ``tier`` never evaluated because a cancel cut it short.

        Only meaningful when ``_cancel_requested`` is set.  The molecules usually
        already have a checkpoint record from an *earlier* tier, so
        ``_abandoned_ligand_ids()`` counts them as "processed" and the truncation
        used to disappear into ``n_funnel_filtered`` - i.e. the report closed and
        looked complete (T12-F2).  Recording it per tier is what lets the funnel
        rows attribute the loss to the right stage instead of inventing
        "threshold rejections" that never happened.
        """
        if not self._cancel_requested:
            return
        missing = {str(i) for i in pending_ids if str(i) not in completed_ids}
        if not missing:
            return
        self._tier_truncated.setdefault(tier, set()).update(missing)
        log.warning(
            "Cooperative cancel left %d ligand(s) unevaluated in tier %d: %s%s",
            len(missing),
            tier,
            ", ".join(sorted(missing)[:5]),
            ", ..." if len(missing) > 5 else "",
        )

    def abort_accounting(self) -> dict[str, list[str]]:
        """The truncation / failure buckets as *ids*, not counts.

        A scalar ``is_conserved`` cannot express "these two buckets are disjoint",
        yet a molecule occupying both is exactly the double-counting bug class this
        area keeps producing (t12-F2, t15-F1).  Exposing the ids lets a caller (and
        the tests) assert the stronger invariant.  Deliberately kept off
        ``ScreeningFunnelReport`` so the report schema does not change for a
        diagnostic aid.
        """
        return {
            "aborted": sorted(self._aborted_ids),
            "failed": sorted(self._dock_failed_ids),
            "posecheck_gated": sorted(self._posecheck_gated_ids),
        }

    def _abandoned_ligand_ids(self) -> list[str]:
        """Ligands that were never docked and never checkpointed.

        A truncated run must not look complete: these ids are the difference
        between "screened everything" and "gave up halfway" and are written to
        ``funnel.csv`` as an explicit ``aborted`` stage row.
        """
        processed: set[str] = set(self._dock_failed_ids)
        try:
            processed.update(self.checkpoint.load_completed().by_id)
        except Exception as exc:  # corrupt checkpoint must not hide the abort
            log.warning("Could not read checkpoint while accounting aborts: %s", exc)
        return [lid for lid in self.ligand_dict if lid not in processed]

    def _mark_dock_failed(self, ligand_id: str, reason: str | None = None) -> None:
        """Records a genuine docking failure (engine crash / no pose / 999 sentinel).

        Deliberately separate from funnel ratio cut-offs and QC rejections: those
        are counted as ``n_funnel_filtered`` so "正常淘汰" never masquerades as
        "对接程序失败" (report P1-6.1).

        ``reason`` documents *why* inside the elimination ledger.  The plan's
        ``unphysical_positive`` case goes through here with
        ``reason="unphysical_positive"``: a positive binding free energy is a
        failed dock (contract §三), not a molecule that merely reached tier 1, and
        it must therefore leave convergence/SILE/the tier-2 fallback pool too - not
        only the exported ``Status`` cell.
        """
        lig_id = str(ligand_id)
        already = lig_id in self._dock_failed_ids
        self._dock_failed_ids.add(lig_id)
        if not already:
            detail: dict[str, Any] = {"reason": reason} if reason else {}
            self._record_eliminated(lig_id, "dock_failed", detail)

    def _reject_unphysical_affinity(self, ligand_id: str, affinity: float | None) -> bool:
        """Route a non-physical affinity into ``dock_failed`` (P0a-3). Returns True
        when the value is not a usable score, so the caller must keep the molecule
        out of ranking/convergence.

        One helper for every path - fresh dock, GPU batch, checkpoint resume,
        single-tier - so "positive affinity = failed dock" (contract §三) cannot
        drift between the workers and the resume path.  The MKK4 tier-1 ledger held
        176 records with ``0 < affinity < 900`` (max +349.6 kcal/mol) that used to
        participate in convergence, SILE ranking and statistics.
        """
        if _affinity_is_physical(affinity):
            return False
        reason = "sentinel_or_missing_pose"
        try:
            if affinity is not None and float(affinity) > FULL_LIBRARY_AFFINITY_MAX:
                reason = "unphysical_positive"
        except (TypeError, ValueError):
            reason = "unreadable_affinity"
        self._mark_dock_failed(ligand_id, reason=reason)
        return True

    def _record_eliminated(
        self,
        ligand_id: str,
        eliminated_by: str,
        detail: dict[str, Any] | None = None,
        tier: int | None = None,
    ) -> None:
        """Record one per-ligand elimination (P0a-3) - first reason wins.

        The ledger is the only place the MKK4 run could have answered "was the
        glycoside rejected by strain, SILE or convergence?".  Writing it must never
        break a screening run, so every failure path is swallowed with a warning.
        """
        lig_id = str(ligand_id)
        ledger = getattr(self, "_eliminated_by", None)
        if ledger is None:
            ledger = {}
            self._eliminated_by = ledger
        if lig_id in ledger:
            return
        ledger[lig_id] = str(eliminated_by)
        checkpoint = getattr(self, "checkpoint", None)
        if checkpoint is None:
            return
        payload = dict(detail or {})
        if tier is not None:
            payload.setdefault("tier", tier)
        try:
            checkpoint.record_eliminated(lig_id, eliminated_by, payload)
        except Exception as exc:  # 降级兜底 - the ledger must never break the run
            log.warning("Could not write eliminated ledger for %s: %s", lig_id, exc)

    # ------------------------------------------------------------------
    # P0b-6 macrocycle routing
    # ------------------------------------------------------------------

    def _ensure_macrocycle_state(self) -> None:
        """Initialise the P0b-6 bookkeeping if this runner skipped ``__init__``.

        ``__init__`` always sets these; focused unit tests build a runner with
        ``object.__new__`` and set only the attributes they need, so the accessors
        must not explode on the missing ones.
        """
        if not hasattr(self, "_pose_restore_notes"):
            self._pose_restore_notes = {}
        if not hasattr(self, "_meeko_reconstructed_ids"):
            self._meeko_reconstructed_ids = set()
        if not hasattr(self, "_routed_engine"):
            self._routed_engine = {}
        if not hasattr(self, "_requires_vina_cache"):
            self._requires_vina_cache = {}
        if not hasattr(self, "_vina_engine"):
            self._vina_engine = None

    def _macrocycle_mode(self) -> str:
        """Validated ``--macrocycle-mode`` of this run (fail closed on bad values)."""
        return normalize_macrocycle_mode(getattr(self.config, "macrocycle_mode", None))

    def _tier1_exhaustiveness(self) -> int:
        """Effective Tier-1 search depth (P1-10), clamped into the legal range.

        ``ScreeningConfig`` already declares the field with ``ge=1, le=64``, so
        this only defends the *programmatic* path where an older config object
        (or a caller that bypassed validation) carries no value at all.  A missing
        attribute falls back to the historical 4 - never to ``None``, which would
        hand ``None`` to ``--exhaustiveness``.
        """
        raw = getattr(self.config, "tier1_exhaustiveness", 4)
        try:
            depth = int(raw if raw is not None else 4)
        except (TypeError, ValueError):
            depth = 4
        return max(1, min(64, depth))

    def _ligand_is_macrocycle(self, lig: PreparedLigand) -> bool:
        """``largest_ring_size(smiles) >= 12`` (the project's macrocycle definition)."""
        return is_macrocycle(getattr(lig, "smiles", None))

    def _ligand_requires_vina(self, lig: PreparedLigand) -> bool:
        """True when the prepared PDBQT carries a ``G0``/``CG0`` pseudo atom.

        This is the *actual* compatibility fact, which the ring-size test cannot
        see: Meeko opens every ring in its 7-33 window, so a cycloheptane ligand
        is ``is_macrocycle=False`` yet still only Vina-dockable.  Unreadable file
        -> conservatively True (Vina reads both forms; Uni-Dock does not).
        """
        self._ensure_macrocycle_state()
        cached = self._requires_vina_cache.get(lig.id)
        if cached is not None:
            return cached
        path = getattr(lig, "pdbqt_path", None)
        if not path:
            self._requires_vina_cache[lig.id] = True
            return True
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            log.warning("Could not inspect %s for G0/CG0 (%s); assuming Vina-only", path, exc)
            self._requires_vina_cache[lig.id] = True
            return True
        requires = pdbqt_has_glue_atoms(text)
        self._requires_vina_cache[lig.id] = requires
        return requires

    def _engine_name_for_ligand(self, lig: PreparedLigand) -> str:
        """Engine name that must dock ``lig`` under the configured mode.

        ``flexible`` -> Vina for **every** ligand (the ring-opened poses are only
        Vina-dockable); ``auto-split`` -> Vina for macrocycles; ``rigid`` -> the
        user's primary engine.  In every mode a ligand whose PDBQT still carries
        ``G0``/``CG0`` goes to Vina.  Never derive this from
        ``mode_routes_macrocycles_to_vina`` alone: that predicate answers only the
        macrocycle question and would send a ``flexible`` run's non-macrocycles to
        the GPU engine.
        """
        return engine_for_ligand(
            self._macrocycle_mode(),
            self._ligand_is_macrocycle(lig),
            self.engine.manifest.name,
            self._ligand_requires_vina(lig),
        )

    def _vina_fallback_engine(self) -> DockEngine:
        """The Vina adapter used when a ligand is routed off the primary engine."""
        self._ensure_macrocycle_state()
        if self._vina_engine is None:
            found = get_engine("vina")
            self._vina_engine = found if found is not None else VinaEngine()
        return self._vina_engine

    def _engine_for_ligand(self, lig: PreparedLigand) -> DockEngine:
        name = self._engine_name_for_ligand(lig)
        if name == self.engine.manifest.name:
            return self.engine
        return self._vina_fallback_engine()

    def _use_native_batch(self) -> bool:
        """Native GPU batching, except in ``flexible`` mode (Vina only)."""
        return self._engine_has_native_batch() and not mode_uses_vina_only(self._macrocycle_mode())

    def _partition_by_engine(
        self, items: list[PreparedLigand]
    ) -> tuple[list[PreparedLigand], list[PreparedLigand]]:
        """Split items into (primary-engine, routed-to-Vina) lists."""
        primary: list[PreparedLigand] = []
        routed: list[PreparedLigand] = []
        for lig in items:
            if self._engine_name_for_ligand(lig) == self.engine.manifest.name:
                primary.append(lig)
            else:
                routed.append(lig)
        return primary, routed

    def _routing_audit_for(self, lig: PreparedLigand) -> dict[str, Any]:
        """Persistent per-ligand routing fields (P0b-6 hard rule 3)."""
        self._ensure_macrocycle_state()
        fields = routing_audit_fields(
            self._macrocycle_mode(),
            self._ligand_is_macrocycle(lig),
            self.engine.manifest.name,
            self._ligand_requires_vina(lig),
        )
        actual = self._routed_engine.get(lig.id)
        if actual:
            fields["routed_engine"] = actual
        return fields

    def _dock_batch_routed(
        self,
        items: list[PreparedLigand],
        work_dir: Path,
        box: Box,
        params: DockParams,
    ) -> dict[str, DockResult]:
        """Batch-dock ``items`` on the engine each one is routed to.

        ``auto-split`` keeps the primary (GPU) engine for non-macrocycles and docks
        macrocycles on Vina **separately**; ``flexible`` sends everything to Vina
        (the primary list is then empty).  A GPU batch failure propagates so the
        caller's existing salvage/worker fallback still applies.
        """
        self._ensure_macrocycle_state()
        primary, routed = self._partition_by_engine(items)
        results: dict[str, DockResult] = {}
        if primary:
            primary_tuples = [(lig.id, Path(lig.pdbqt_path)) for lig in primary]
            try:
                batch_res = self.engine.dock_batch(
                    self.receptor_pdbqt,
                    primary_tuples,
                    box,
                    params,
                    work_dir,
                )
            except Exception as exc:
                # A crash in the primary (GPU) batch must not take the routed
                # macrocycles down with it: they are docked by a different engine
                # and are independently runnable.  Salvage whatever the primary
                # already wrote (same semantics as the single-engine paths), then
                # continue with the routed list.  Ligands with no salvaged pose
                # stay missing and are marked dock_failed by the caller - the
                # primary failure itself is not swallowed, it is logged.
                batch_res = self._salvage_batch_results(primary_tuples, work_dir, box, params)
                log.warning(
                    "Primary batch failed (%s); salvaged %d/%d pose(s) and continuing "
                    "with %d ligand(s) routed to Vina",
                    exc,
                    len(batch_res),
                    len(primary),
                    len(routed),
                )
            for lig in primary:
                # Which engine was asked to dock it - the audit trail needs the
                # attempt even when the batch crashed before writing a pose.
                self._routed_engine[lig.id] = self.engine.manifest.name
            results.update(batch_res)
        if routed:
            engine = self._vina_fallback_engine()
            log.info(
                "P0b-6: %d ligand(s) routed to %s (macrocycle-mode=%s)",
                len(routed),
                engine.manifest.name,
                self._macrocycle_mode(),
            )
            failed_routed: list[PreparedLigand] = []
            for lig in routed:
                sub_dir = Path(work_dir) / f"dock_{lig.id}"
                sub_dir.mkdir(parents=True, exist_ok=True)
                self._routed_engine[lig.id] = engine.manifest.name
                try:
                    results[lig.id] = engine.dock(
                        self.receptor_pdbqt,
                        Path(lig.pdbqt_path),
                        box,
                        params,
                        sub_dir,
                        flex_pdbqt=self.flex_pdbqt,
                    )
                except Exception as exc:  # one routed ligand must not kill the batch
                    log.warning("Routed docking failed for %s: %s", lig.id, exc)
                    failed_routed.append(lig)
            if failed_routed:
                # Same salvage semantics as the primary path, but the recovered
                # DockResult must carry the *routed* engine (Vina), never the GPU.
                salvaged = self._salvage_batch_results(
                    [(lig.id, Path(lig.pdbqt_path)) for lig in failed_routed],
                    Path(work_dir),
                    box,
                    params,
                    engine_name=engine.manifest.name,
                )
                for lig_id, dock_res in salvaged.items():
                    self._routed_engine[lig_id] = dock_res.engine
                    results[lig_id] = dock_res
        return results

    def _engine_has_native_batch(self) -> bool:
        """True only for engines with a *native* ``dock_batch`` implementation.

        ``BaseEngine.dock_batch`` is merely a sequential fallback that also breaks
        incremental checkpointing (a crash would discard every completed ligand of
        the chunk), so CPU engines keep using the thread pool.  Uni-Dock (GPU) and
        any adapter that really implements batching are dispatched through
        ``dock_batch`` in ``self.batch_size`` chunks (P1-4).
        """
        if not getattr(self.engine.manifest, "supports_batch_ligands", False):
            return False
        if getattr(self, "flex_pdbqt", None) is not None:
            return False
        if not hasattr(self.engine, "dock_batch"):
            return False
        instance_impl = getattr(self.engine, "__dict__", {}).get("dock_batch")
        if instance_impl is not None:
            return True
        type_impl = getattr(type(self.engine), "dock_batch", None)
        return type_impl is not None and type_impl is not BaseEngine.dock_batch

    def _restore_pose_for_ligand(
        self, lig: PreparedLigand, pose_path: Path | str | None
    ) -> tuple[Chem.Mol | None, Path | None]:
        """Loads a docked pose and restores bond orders from the ligand template.

        P0b-6: a pose carrying Meeko's ``G0``/``CG0`` pseudo atoms is rebuilt with
        Meeko's native closed-ring reconstruction (``PDBQTMolecule(skip_typing=
        True)`` + ``RDKitMolCreate``), which keeps the docked coordinates and
        closes the opened ring.  That is what removes the old 2-D fallback (which
        fabricated coplanar coordinates and produced fake internal clashes).

        The fallback is **fail-closed**: when reconstruction fails or its topology
        contradicts the ligand template, no substitute molecule is returned and the
        reason is recorded for the PoseCheck alert.  A broken *geometry* is not a
        broken topology - the 19.040 Å Virginiamycin pose still comes back
        measurable and is rejected by the P0a-4 bond-length gate.
        """
        self._ensure_macrocycle_state()
        if pose_path is None:
            return None, None
        pose_file = Path(pose_path)
        if not pose_file.is_file():
            return None, None
        try:
            pose_text = pose_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None, None

        if pdbqt_has_glue_atoms(pose_text):
            decision = decide_macrocycle_pose_restore(pose_text, lig.smiles, lig.id)
            if decision.measurable and decision.mol is not None:
                self._pose_restore_notes.pop(lig.id, None)
                self._meeko_reconstructed_ids.add(lig.id)
                log.debug(
                    "pose for %s rebuilt from G0/CG0 with Meeko (%d atoms, max bond %.2f A)",
                    lig.id,
                    decision.mol.GetNumAtoms(),
                    decision.reconstruction.max_heavy_bond,
                )
                return _mark_real_pose_coords(decision.mol, True), pose_file
            self._pose_restore_notes[lig.id] = decision.alert or (
                f"MACROCYCLE_RECONSTRUCTION_FAILED {lig.id}: 大环 pose 无法闭环重建"
            )
            log.warning(
                "Macrocycle pose for %s is unmeasurable (%s); not falling back to a "
                "2-D template depiction",
                lig.id,
                decision.reason,
            )
            return None, pose_file

        if is_macrocycle(getattr(lig, "smiles", None)):
            # P0b-6 (t24): a *closed-ring* macrocycle pose carries no ``G0``/``CG0``
            # (rigid preparation, or a GNINA output), so it used to fall through to
            # ``restore_pose_mol_with_template`` below - whose 2-D template fallback
            # rebuilt the molecule without the ring-closing bond and reported
            # ``coords_are_real=False``.  That silently *repaired* the defect the
            # gate exists to catch: the real Virginiamycin M1 break measured
            # 2.0116 Å through that path instead of its true 19.0401 Å.
            #
            # A macrocycle pose is therefore always rebuilt on the template's
            # connectivity from the engine's own coordinates (never from output
            # atom order or output bonds), matching ``analysis.export``.
            return self._restore_macrocycle_pose_from_template(lig, pose_file, pose_text)

        pose_mol = load_pose_mol(pose_file)
        restored = restore_pose_mol_with_template(
            pose_mol,
            lig.smiles,
            reference_pose_path=lig.pdbqt_path,
        )
        return restored, pose_file

    def _restore_macrocycle_pose_from_template(
        self, lig: PreparedLigand, pose_file: Path, pose_text: str
    ) -> tuple[Chem.Mol | None, Path | None]:
        """Rebuild a closed-ring macrocycle pose onto the ligand template (t24).

        Same order as ``analysis.export._build_export_pose``: parse the engine
        output, then map its coordinates onto the template's bonds.  Success
        yields a molecule whose conformer *is* the docked geometry (so the
        bond-length gate can measure a genuine 19.040 Å break); failure is
        fail-closed - ``None`` plus a specific reason for the
        ``POSECHECK_qc_unavailable`` gate - never a 2-D depiction.
        """
        pose_mol = None
        try:
            pose_mol = load_pose_mol(pose_text)
        except Exception as exc:  # pragma: no cover - defensive
            log.debug("macrocycle pose %s could not be parsed: %s", lig.id, exc)
        if pose_mol is None or pose_mol.GetNumConformers() == 0:
            self._pose_restore_notes[lig.id] = (
                f"MACROCYCLE_TOPOLOGY_MISMATCH {lig.id}: 大环闭环输出无法解析为 3D 分子，"
                "不得回退 2D 模板坐标"
            )
            log.warning(
                "Macrocycle pose for %s is unparseable; refusing the 2-D template fallback",
                lig.id,
            )
            return None, pose_file

        try:
            mapping = restore_with_template_connectivity(pose_mol, lig.smiles, lig.pdbqt_path)
        except Exception as exc:  # pragma: no cover - defensive
            mapping = None
            reason = f"unexpected error: {exc}"
        else:
            reason = mapping.reason
        if mapping is not None and mapping.ok and mapping.mol is not None:
            self._pose_restore_notes.pop(lig.id, None)
            log.debug(
                "macrocycle pose for %s restored onto the template (%s mapping, max bond %.2f A)",
                lig.id,
                mapping.method,
                mapping.max_bond_length,
            )
            return _mark_real_pose_coords(mapping.mol, True), pose_file

        # Distinguish "the template geometry itself is unusable" (the caller's
        # input problem) from "this pose does not match the template" (the
        # engine's output problem).  Both are unmeasurable, but the audit trail
        # should say which.
        if reason in (TEMPLATE_MAP_NO_GEOMETRY, TEMPLATE_MAP_ATOM_COUNT, TEMPLATE_MAP_NOT_UNIQUE):
            detail = f"模板拓扑映射失败（{reason}）"
        else:
            detail = f"模板映射失败（{reason or 'unknown error'}）"
        self._pose_restore_notes[lig.id] = (
            f"MACROCYCLE_TOPOLOGY_MISMATCH {lig.id}: {detail}；"
            "大环闭环姿态坐标不可用于几何判定，不得回退 2D 模板坐标"
        )
        log.warning(
            "Macrocycle pose for %s could not be mapped onto the template (%s); "
            "failing closed instead of falling back to a 2-D depiction",
            lig.id,
            reason,
        )
        return None, pose_file

    def _pose_geometry_qc(
        self,
        ligand_id: str,
        pose_mol: Chem.Mol | None,
        work_dir: Path | str | None,
    ) -> tuple[bool, list[str]]:
        """Exports the pose to SDF and runs the real ``check_pose`` QC (P1-5).

        Returns ``(posebusters_ok, alerts)``.  Failures never abort the run: the
        reason is surfaced through the candidate ``Alerts`` column instead of the
        previous hard-coded "always pass" verdict.

        An unreadable pose / a crashed ``check_pose`` is *not* a pass: it returns
        ``False`` with a ``POSECHECK_qc_unavailable`` alert, and
        :meth:`_posecheck_gate_blocks` turns that into a rejection under
        ``posecheck_gate="error"`` (fail closed - "could not check" must never
        silently release a pose the bond-length gate never saw).  ``"warn"`` keeps
        the candidate and only logs, which is the documented degradation.
        """
        self._ensure_macrocycle_state()
        if pose_mol is None:
            # Fail closed: a pose that could not be restored (missing file, parse
            # failure, template mismatch) was never measured, so "error" must not
            # release it.  The alert is a qc_unavailable marker, not a bond_length
            # finding - the caller gates it identically (task t17).
            log.warning("Pose geometry QC unavailable for %s: no usable pose molecule", ligand_id)
            # P0b-6: name the actual reason (reconstruction failed / topology
            # mismatch) instead of a generic "no pose molecule", so the
            # eliminated_by detail explains itself.
            reason = self._pose_restore_notes.pop(ligand_id, None) or (
                "姿态分子不可用（还原失败或缺少姿态文件）"
            )
            return False, [self._pose_qc_unavailable_alert(reason)]
        if pose_mol.GetNumConformers() == 0:
            log.warning("Pose geometry QC unavailable for %s: pose has no 3D conformer", ligand_id)
            return False, [self._pose_qc_unavailable_alert("姿态分子没有 3D 构象")]
        try:
            base_dir = Path(work_dir) if work_dir is not None else self.out_dir
        except (TypeError, ValueError):
            base_dir = self.out_dir
        pose_sdf = base_dir / f"pose_{ligand_id}.sdf"
        try:
            pose_sdf.parent.mkdir(parents=True, exist_ok=True)
            pose_sdf.write_text(Chem.MolToMolBlock(pose_mol), encoding="utf-8")
        except Exception as exc:  # QC unavailable: reported, and gated by the caller
            log.warning("Could not export pose SDF for %s: %s", ligand_id, exc)
            return False, [self._pose_qc_unavailable_alert(f"无法写出姿态 SDF: {exc}")]
        try:
            pose_chk = check_pose(
                pose_sdf,
                box=self.config.box,
                protein_pdb=getattr(self, "protein_pdb", None),
            )
        except Exception as exc:  # QC unavailable: reported, and gated by the caller
            log.warning("check_pose failed for %s: %s", ligand_id, exc)
            return False, [self._pose_qc_unavailable_alert(f"check_pose 执行失败: {exc}")]
        if pose_chk.ok:
            return True, []
        alerts = [f"POSECHECK_{issue.rule}: {issue.message}" for issue in pose_chk.issues]
        if self._alerts_have_bond_length_issue(alerts):
            # PoseBusters reports "bond_lengths failed" without the offending pair;
            # re-run the builtin rule (same 1.9 Å ceiling) to name the atoms and the
            # measured distance, so the rejection explains itself (P0a-4 acceptance:
            # "19.05 Å 断键 ... 写明原因").
            alerts.extend(self._builtin_bond_length_details(pose_sdf))
        return False, alerts

    def _builtin_bond_length_details(self, pose_sdf: Path) -> list[str]:
        """The builtin bond-length findings for one pose (atoms + distance)."""
        try:
            builtin = check_pose(pose_sdf, use_posebusters=False)
        except Exception as exc:  # 降级兜底 - the PoseBusters verdict still stands
            log.warning("Builtin bond-length detail check failed for %s: %s", pose_sdf, exc)
            return []
        details: list[str] = []
        for issue in builtin.issues:
            if "bond_length" not in str(issue.rule).lower():
                continue
            alert = f"POSECHECK_{issue.rule}: {issue.message}"
            if alert not in details:
                details.append(alert)
        return details

    def _pose_qc_unavailable_alert(self, reason: str) -> str:
        """Alert for "the pose check could not run" - never silently a pass.

        Kept as its own rule (not ``bond_length``): the pose was not measured, and
        calling it a bond-length finding would misreport the reason.  The gate
        treats it as blocking under ``error`` and as a warning under ``warn``.
        """
        return f"{self.POSECHECK_UNAVAILABLE_PREFIX}: 姿态几何检查不可用 ({reason})"

    # ------------------------------------------------------------------
    # P1-11 Tier-3 PLIP pass
    # ------------------------------------------------------------------
    def _plip_tier3_enabled(self) -> bool:
        """Whether this run should attempt the Tier-3 PLIP pass at all."""
        return bool(getattr(self.config, "enable_plip_tier3", False))

    def _analyse_tier3_interactions(
        self,
        ligand_id: str,
        pose_mol: Chem.Mol | None,
        run_dir: Path | str | None,
    ) -> Any | None:
        """Run the isolated PLIP analysis for one Tier-3 candidate pose.

        ``pose_mol`` is the *restored* docked conformer (bond orders from the
        ligand template, docked 3D coordinates) - the same molecule the pose gate
        measured.  It is exported to ``<run_dir>/plip/pose_<id>.sdf`` so PLIP
        reads a real SDF rather than the engine's PDBQT (whose AutoDock atom
        types are not PDB elements).

        Returns a :class:`dockstudio.models.PoseAnalysis` (PLIP or, on failure,
        builtin) or ``None`` when the analysis could not run at all.  This helper
        never raises - one broken PLIP install must not cost the run its Tier-3
        table; the caller turns ``None``/``source != "plip"`` into an explicit
        ``PLIP_UNAVAILABLE`` alert.

        The PLIP pass reuses ``analysis.interactions.analyze_pose``, which on
        Linux runs ``plip_worker.py`` in an isolated subprocess (the RDKit /
        OpenBabel ABI conflict makes an in-process import unsafe there).  That is
        the same code path ``/dock`` uses, so a delivered screening table and a
        single-pose inspection cannot disagree about what PLIP reported.
        """
        if not self._plip_tier3_enabled():
            return None
        if pose_mol is None or pose_mol.GetNumConformers() == 0:
            return None
        if not plip_available():
            log.warning("Tier 3: PLIP requested but unavailable for %s", ligand_id)
            return None
        # PLIP reads a *protein PDB*, not a PDBQT: AutoDock atom types are not PDB
        # elements and PLIP aborts (SystemExit) on such a file.  Without a protein
        # PDB the pass is honestly unavailable rather than a crash.
        protein = self.protein_pdb
        if protein is None or not Path(protein).is_file():
            log.warning("Tier 3: no protein PDB for PLIP analysis of %s", ligand_id)
            return None
        base_dir = Path(run_dir) if run_dir is not None else self.out_dir
        work_dir = base_dir / "plip"
        pose_sdf = work_dir / f"pose_{ligand_id}.sdf"
        try:
            work_dir.mkdir(parents=True, exist_ok=True)
            pose_sdf.write_text(Chem.MolToMolBlock(pose_mol), encoding="utf-8")
        except Exception as exc:  # 降级兜底 - reportable, never fatal
            log.warning("Tier 3: could not export pose for PLIP (%s): %s", ligand_id, exc)
            return None
        try:
            return analyze_pose_interactions_only(Path(protein), pose_sdf, work_dir, use_plip=True)
        except KeyboardInterrupt:  # pragma: no cover - never swallow a user abort
            raise
        except BaseException as exc:  # 降级兜底 - PLIP calls sys.exit() on bad input
            log.warning("Tier 3: PLIP analysis failed for %s: %s", ligand_id, exc)
            return None

    # ------------------------------------------------------------------
    # PoseCheck bond-length gate (P0a-4, plan v2 §三)
    # ------------------------------------------------------------------

    #: ``Alerts`` prefix of a PoseCheck issue; the rule name follows it.
    POSECHECK_ALERT_PREFIX = "POSECHECK_"
    #: ``eliminated_by`` value written for a bond-length gate rejection.
    POSECHECK_ELIMINATED_BY = "posecheck_bond_length"
    #: Alert rule written when the pose check itself could not run (unreadable
    #: pose, crashed ``check_pose``).  Under ``gate="error"`` this blocks: a pose
    #: the gate never measured must not be released as "passed".
    POSECHECK_UNAVAILABLE_PREFIX = "POSECHECK_qc_unavailable"
    #: ``eliminated_by`` value for a fail-closed "pose could not be measured"
    #: rejection (kept distinct from a measured bond-length failure; t17).
    POSECHECK_UNAVAILABLE_ELIMINATED_BY = "posecheck_unavailable"

    @staticmethod
    def _alerts_with_bond_length_issue(alerts: list[str]) -> list[str]:
        """Every bond-length PoseCheck alert (order preserved).

        Only this *class* of PoseCheck issue is ever a gate.  The rule name is
        matched case-insensitively on ``bond_length`` so it covers the builtin
        ``bond_length`` rule and PoseBusters' ``bond_lengths`` /
        ``mol-bond_lengths-*`` columns alike; every other rule (clash,
        out_of_box, ``mol-inchi_...``, ...) stays an ``Alerts``-only warning.
        """
        found: list[str] = []
        for alert in alerts or []:
            if not isinstance(alert, str):
                continue
            if not alert.startswith(ScreeningRunner.POSECHECK_ALERT_PREFIX):
                continue
            rule = alert[len(ScreeningRunner.POSECHECK_ALERT_PREFIX) :].split(":", 1)[0]
            if "bond_length" in rule.lower():
                found.append(alert)
        return found

    @staticmethod
    def _alerts_have_bond_length_issue(alerts: list[str]) -> str | None:
        """The first bond-length PoseCheck alert, or ``None``."""
        found = ScreeningRunner._alerts_with_bond_length_issue(alerts)
        return found[0] if found else None

    def _posecheck_gate_blocks(self, alerts: list[str]) -> str | None:
        """Gate decision for one candidate: the blocking alert, or ``None``.

        ``posecheck_gate="error"`` (default) blocks a candidate whose pose
        carries a bond-length issue - the "Virginiamycin M1 19.05 Å broken bond"
        failure mode must never reach Tier 3, the final table or an MD export.
        It also blocks when the pose check itself could not run
        (``POSECHECK_qc_unavailable``): "could not check" is not "passed".
        ``"warn"`` restores the previous behaviour (alert only).  An unknown
        value is treated as the strict default: a gate must fail closed.
        """
        gate = str(getattr(self.config, "posecheck_gate", "error") or "error").lower()
        warn = gate == "warn"
        if gate not in ("error", "warn"):
            log.warning("Unknown posecheck_gate=%r; treating as 'error'", gate)
        for alert in alerts or []:
            if isinstance(alert, str) and alert.startswith(self.POSECHECK_UNAVAILABLE_PREFIX):
                return None if warn else alert
        bond_alerts = self._alerts_with_bond_length_issue(alerts)
        if not bond_alerts:
            return None
        if warn:
            return None
        # Join every finding: the PoseBusters verdict plus the builtin detail that
        # names the atom pair and the measured distance.
        return " | ".join(bond_alerts)

    def _gate_resumed_candidate(
        self, lig: PreparedLigand, candidate: ScreeningCandidateRow
    ) -> str | None:
        """Re-run the pose gate for a candidate restored from the checkpoint (P0a-4).

        Resume used to trust the stored row: ``_run_tier3`` appended it without
        re-checking the pose, so a broken-bond candidate produced before the gate
        existed (or under ``--posecheck-gate warn``) slipped into the final table
        on ``--resume``.  The pose is reloaded from ``best_pose_path`` and passed
        through the *same* ``_pose_geometry_qc`` + ``_posecheck_gate_blocks`` pair;
        under ``warn`` the alerts are attached to the row and it is kept.

        A candidate whose pose file is gone is *not* waved through: the same
        fail-closed rule applies (``_pose_geometry_qc`` returns a
        ``POSECHECK_qc_unavailable`` alert for an unrestorable pose), so under
        ``error`` it is recorded as eliminated and stays out of the final table,
        while ``warn`` keeps it with the alert attached (task t17).
        """
        pose_mol, pose_file = self._restore_pose_for_ligand(lig, candidate.best_pose_path)
        if pose_mol is None:
            log.warning(
                "Tier 3 resume: no usable pose for %s (%s); gating as qc_unavailable",
                candidate.ligand_id,
                candidate.best_pose_path,
            )
        work_dir = pose_file.parent if pose_file is not None else self.out_dir
        _, qc_alerts = self._pose_geometry_qc(candidate.ligand_id, pose_mol, work_dir)
        for alert in qc_alerts:
            if alert not in candidate.alerts:
                candidate.alerts.append(alert)
        return self._posecheck_gate_blocks(qc_alerts)

    def _record_posecheck_gated(
        self,
        ligand_id: str,
        blocking_alert: str,
        tier: int,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """Audit a PoseCheck gate rejection.

        The ligand is counted in ``n_posecheck_gated`` (inside
        ``n_funnel_filtered``) and written to the ``eliminated.jsonl`` ledger
        through the shared :meth:`_record_eliminated` helper (P0a-3), so the gate
        and the funnel share one ledger and one vocabulary.

        ``eliminated_by`` distinguishes the two rejection classes: a measured
        bond-length failure (``posecheck_bond_length``) versus a pose the gate
        could not measure at all (``posecheck_unavailable``).  Both are fail-closed
        rejections under ``error``; only the audit reason differs.
        """
        lig_id = str(ligand_id)
        already = lig_id in self._posecheck_gated_ids
        self._posecheck_gated_ids.add(lig_id)
        unavailable = str(blocking_alert).startswith(self.POSECHECK_UNAVAILABLE_PREFIX)
        eliminated_by = (
            self.POSECHECK_UNAVAILABLE_ELIMINATED_BY
            if unavailable
            else self.POSECHECK_ELIMINATED_BY
        )
        log.warning(
            "PoseCheck gate removed %s (tier %s, %s): %s",
            lig_id,
            tier,
            eliminated_by,
            blocking_alert,
        )
        if not already:
            self._record_eliminated(
                lig_id,
                eliminated_by,
                {"alert": blocking_alert, **(detail or {})},
                tier=tier,
            )

    def _emit_progress(
        self,
        tier: int,
        stage_name: str,
        current: int,
        total: int,
        current_ligand_id: str,
        start_time: float,
        message: str = "",
    ) -> None:
        if self.callback is None:
            return
        elapsed = max(0.001, time.time() - start_time)
        speed = current / elapsed
        rem = max(0, total - current)
        eta = rem / max(0.001, speed)
        event = ScreeningProgressEvent(
            tier=tier,
            stage_name=stage_name,
            current=current,
            total=total,
            current_ligand_id=current_ligand_id,
            speed_mol_per_sec=round(speed, 2),
            eta_seconds=round(eta, 1),
            message=message,
        )
        try:
            self.callback(event)
        except Exception:
            pass

    def run(self, resume: bool | None = None) -> ScreeningFunnelReport:
        """Executes the screening workflow (hierarchical 3-tier or direct single-tier)."""
        if resume is not None:
            self.resume = resume
        self._cancel_requested = False
        self._hard_abort = None
        self._aborted_ids.clear()
        self._tier_truncated = {1: set(), 2: set(), 3: set()}
        self._tier_failed = {1: 0, 2: 0, 3: 0}
        self._posecheck_gated_ids.clear()
        self._eliminated_by.clear()

        # P0a-2: ``--no-report-all`` means "do not produce this artefact", so a
        # reused --out directory must not keep a previous run's table.  Removing the
        # stale file here (before any docking) is what makes the flag a real export
        # switch instead of a write-then-delete on this run's own product.
        if not bool(getattr(self.config, "report_all", True)):
            stale_full = self.out_dir / "full_library_scores.csv"
            try:
                stale_full.unlink(missing_ok=True)
            except OSError as exc:
                log.warning("Could not remove stale %s: %s", stale_full, exc)

        log.info(
            "Starting screening run in %s (engine=%s, resume=%s, tiered=%s)",
            self.out_dir,
            self.engine.manifest.name,
            self.resume,
            self.config.enable_tiered_funnel,
        )
        # P0b-6: state the routing policy up front, including "routing is not
        # downstream usability" for auto-split/flexible - the plan requires that
        # distinction to be visible rather than implied.
        log.info("P0b-6 %s", routing_explanation(self._macrocycle_mode()))

        # Baseline loss accounting from prepared library if available
        if self.prepared_lib is not None:
            n_raw = self.prepared_lib.n_raw
            n_desalt = self.prepared_lib.n_desalt_fail
            n_dedup = self.prepared_lib.n_dedup
            n_chiral = self.prepared_lib.n_chiral_fail
            n_prep = self.prepared_lib.n_prep_fail
            n_ready = self.prepared_lib.n_ready
        else:
            n_ready = len(self.ligand_dict)
            n_raw = n_ready
            n_desalt = 0
            n_dedup = 0
            n_chiral = 0
            n_prep = 0

        # Load completed checkpoint states if resuming
        checkpoint_state = (
            self.checkpoint.load_completed()
            if self.resume
            else CheckpointState({1: {}, 2: {}, 3: {}}, {})
        )

        # P0a-3 / t17: the elimination ledger is append-only across resumes.  The
        # checkpoint only carries scores, so without re-reading ``eliminated.jsonl``
        # every earlier elimination would vanish from the chemotype retention table
        # on a resumed run.  First reason wins (same rule as the in-memory ledger);
        # the records stay out of ``checkpoint_state.by_id`` on purpose.
        if self.resume:
            try:
                prior_eliminated = self.checkpoint.load_eliminated()
            except Exception as exc:  # 降级兜底 - the ledger must never break a run
                log.warning("Could not read eliminated.jsonl on resume: %s", exc)
                prior_eliminated = {}
            for lig_id, reason in prior_eliminated.items():
                self._eliminated_by.setdefault(lig_id, reason)
            if prior_eliminated:
                log.info(
                    "Resume: restored %d elimination record(s) from eliminated.jsonl",
                    len(prior_eliminated),
                )

        # Branch: Single-tier standard docking
        if not self.config.enable_tiered_funnel:
            return self._run_single_tier(
                n_raw, n_desalt, n_dedup, n_chiral, n_prep, n_ready, checkpoint_state
            )

        # -------------------------------------------------------------------
        # TIER 1: HTVS Fast Docking & SILE Cutoff
        # -------------------------------------------------------------------
        tier1_candidates = self._run_tier1(checkpoint_state.get(1, {}))
        self.tier1_passed_ids = [r["ligand"].id for r in tier1_candidates]
        n_tier1_in = len(self.ligand_dict)
        n_tier1_out = len(tier1_candidates)

        if not tier1_candidates or self._cancel_requested:
            # A cancel here also truncates tier 2: these survivors were selected but
            # never evaluated.  Record it so the funnel cannot claim they were
            # "filtered" (T12-F2).
            self._record_tier_truncation(2, self.tier1_passed_ids, set())
            return self._finalize_report(
                n_raw,
                n_desalt,
                n_dedup,
                n_chiral,
                n_prep,
                n_ready,
                n_tier1_in,
                n_tier1_out,
                0,
                0,
                0,
                0,
                [],
            )

        # -------------------------------------------------------------------
        # TIER 2: SP Balanced Multi-Seed Convergence
        # -------------------------------------------------------------------
        tier2_candidates = self._run_tier2(tier1_candidates, checkpoint_state.get(2, {}))
        self.tier2_passed_ids = [r["ligand"].id for r in tier2_candidates]
        n_tier2_in = n_tier1_out
        n_tier2_out = len(tier2_candidates)

        if not tier2_candidates or self._cancel_requested:
            self._record_tier_truncation(3, self.tier2_passed_ids, set())
            return self._finalize_report(
                n_raw,
                n_desalt,
                n_dedup,
                n_chiral,
                n_prep,
                n_ready,
                n_tier1_in,
                n_tier1_out,
                n_tier2_in,
                n_tier2_out,
                0,
                0,
                [],
            )

        # -------------------------------------------------------------------
        # TIER 3: XP Rescoring, ECR Consensus & Butina Clustering
        # -------------------------------------------------------------------
        final_candidates = self._run_tier3(tier2_candidates, checkpoint_state.get(3, {}))
        n_tier3_in = n_tier2_out
        n_tier3_out = len(final_candidates)

        return self._finalize_report(
            n_raw,
            n_desalt,
            n_dedup,
            n_chiral,
            n_prep,
            n_ready,
            n_tier1_in,
            n_tier1_out,
            n_tier2_in,
            n_tier2_out,
            n_tier3_in,
            n_tier3_out,
            final_candidates,
        )

    # -----------------------------------------------------------------------
    # Single-Tier Fallback
    # -----------------------------------------------------------------------

    def _run_single_tier(
        self,
        n_raw: int,
        n_desalt: int,
        n_dedup: int,
        n_chiral: int,
        n_prep: int,
        n_ready: int,
        checkpoint_state: CheckpointState,
    ) -> ScreeningFunnelReport:
        """Executes a direct single-pass docking without hierarchical funnel reduction."""
        dock_dir = self.out_dir / "docking"
        dock_dir.mkdir(parents=True, exist_ok=True)
        items = list(self.ligand_dict.values())
        total = len(items)
        t_start = time.time()

        completed_by_id = checkpoint_state.by_id
        results_by_id: dict[str, dict[str, Any]] = {}
        pending_items: list[PreparedLigand] = []

        for lig in items:
            if lig.id in completed_by_id:
                rec = completed_by_id[lig.id]
                run_dir = rec.get("run_dir", str(dock_dir / f"dock_{lig.id}"))
                pose_file = _find_pose_file_in_dir(run_dir, lig.id)
                affinity = float(rec.get("affinity", rec.get("affinity_mean", 0.0)))
                # P0a-3: a resumed record can carry a positive "score" from an older
                # run; it must land in dock_failed, not in the ranking.
                self._reject_unphysical_affinity(lig.id, affinity)
                results_by_id[lig.id] = {
                    "ligand": lig,
                    "affinity": affinity,
                    "sile": float(rec.get("sile", 0.0)),
                    "le": float(rec.get("le", 0.0)),
                    "lle": float(rec.get("lle", 0.0)),
                    "run_dir": run_dir,
                    "pose_file": str(pose_file) if pose_file is not None else None,
                }
            else:
                pending_items.append(lig)

        log.info(
            "Single-tier: %d completed from checkpoint, %d pending",
            len(results_by_id),
            len(pending_items),
        )

        if pending_items and not self._cancel_requested:
            workers, cpu_per_job = calculate_cpu_workers(
                self.config.cpu, self.cpu_per_job, len(pending_items)
            )
            box = self.config.box or Box(center=(0, 0, 0), size=(20, 20, 20))
            single_seed = (
                self.config.tier2_seeds[0]
                if self.config.tier2_seeds
                else self.config.tier1_seed
            )
            params = DockParams(
                exhaustiveness=8, num_modes=9, cpu=cpu_per_job, scoring="vina", seed=single_seed
            )

            if self._use_native_batch():
                # GPU engines: chunked native dock_batch() dispatch (P1-4), never a
                # per-molecule serial dock() loop on the GPU adapter.
                self._run_single_tier_batch(
                    pending_items, dock_dir, results_by_id, total, t_start, box, params
                )
            else:

                def _do_single_dock(lig: PreparedLigand) -> dict[str, Any]:
                    self._abort_gate()  # hard abort re-raises; cancel -> _CooperativeCancel
                    sub_dir = dock_dir / f"dock_{lig.id}"
                    sub_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        res = self._dock_single_safe(lig, box, params, sub_dir)
                    except BaseException as exc:
                        # Hard abort (Ctrl-C, SystemExit, ...): record it in its
                        # own slot *and* stop handing out further work.
                        self._record_hard_abort(exc, lig.id)
                        self._cancel_requested = True
                        raise
                    return self._collect_single_tier_result(lig, res, sub_dir)

                with ThreadPoolExecutor(max_workers=workers) as executor:
                    future_to_lig = {
                        executor.submit(_do_single_dock, lig): lig for lig in pending_items
                    }
                    for fut in as_completed(future_to_lig):
                        lig = future_to_lig[fut]
                        try:
                            res_dict = fut.result()
                            results_by_id[lig.id] = res_dict
                        except (KeyboardInterrupt, SystemExit, GeneratorExit) as exc:
                            # Hard abort: remember it first, then stop the pool so
                            # no further molecule is docked; the loop tail re-raise
                            # below is what actually leaves _run_single_tier.
                            self._record_hard_abort(exc, lig.id)
                            self._cancel_requested = True
                            self._mark_dock_failed(lig.id)
                            executor.shutdown(wait=False, cancel_futures=True)
                            break
                        except _CooperativeCancel:
                            # The caller asked to stop: graceful wrap-up, the
                            # partial report is still returned (no exception).
                            self._cancel_requested = True
                            break
                        except Exception as exc:  # one ligand failed, the run lives on
                            self._mark_dock_failed(lig.id)
                            log.warning("Single-tier worker error on %s: %s", lig.id, exc)
                        if self._cancel_requested:
                            break
                        self._emit_progress(
                            1, "Single-tier Docking", len(results_by_id), total, lig.id, t_start
                        )
                self._raise_pending_abort()

        # Build candidate rows for successful docks
        candidates: list[ScreeningCandidateRow] = []
        for lig in items:
            if lig.id not in results_by_id:
                continue
            r = results_by_id[lig.id]
            # P0a-3: only a physical (dG <= 0) score may become a candidate row;
            # a positive value is a failed dock, not a hit.
            if self._reject_unphysical_affinity(lig.id, r["affinity"]):
                continue
            n_heavy = self._get_heavy_atom_count(lig)
            clogp = getattr(lig.qc_profile, "clogp", None) if lig.qc_profile else None
            effs = self._ligand_efficiencies(r["affinity"], n_heavy, clogp)
            run_dir = r.get("run_dir") or str(dock_dir / f"dock_{lig.id}")

            alerts: list[str] = []
            if lig.qc_profile:
                alerts.extend(lig.qc_profile.pains_alerts)
                alerts.extend(lig.qc_profile.tcm_warnings)

            # Restore the real docked conformer (bond orders from SMILES, 3D kept)
            pose_path = r.get("pose_file")
            if pose_path is None:
                pose_path = _find_pose_file_in_dir(run_dir, lig.id)
            restored_mol, pose_file = self._restore_pose_for_ligand(lig, pose_path)

            smi = lig.smiles or ""
            if not smi and restored_mol is not None:
                try:
                    smi = Chem.MolToSmiles(Chem.RemoveHs(restored_mol))
                except Exception:
                    smi = ""

            # Real PoseBusters / builtin geometry QC instead of a hard-coded True
            posebusters_ok, qc_alerts = self._pose_geometry_qc(lig.id, restored_mol, run_dir)
            alerts.extend(qc_alerts)
            # P0a-4 bond-length gate: a physically broken pose never enters the
            # final table (posecheck_gate="warn" keeps it as an alert only).
            blocking_alert = self._posecheck_gate_blocks(qc_alerts)
            if blocking_alert is not None:
                self._record_posecheck_gated(
                    lig.id,
                    blocking_alert,
                    tier=1,
                    detail={"affinity": round(float(r["affinity"]), 3)},
                )
                continue

            cand = ScreeningCandidateRow(
                rank=0,
                ligand_id=lig.id,
                ligand_name=lig.name or lig.id,
                derivative_type=getattr(lig, "derivative_type", "original"),
                parent_id=getattr(lig, "parent_id", None),
                smiles=smi,
                affinity_mean=round(r["affinity"], 3),
                affinity_std=0.0,
                affinity_seed0=round(r["affinity"], 3),
                pose_rmsd_seed=None,
                le=float(effs["le"] or 0.0),
                sile=float(effs["sile"] or 0.0),
                lle=float(effs["lle"] or 0.0),
                strain_energy=0.0,
                affinity_corrected=None,
                cnn_score=None,
                cnn_affinity=None,
                anchor_match_ratio=1.0,
                posebusters_ok=posebusters_ok,
                ecr_score=0.0,
                ecr_rank=0,
                cluster_id=0,
                is_cluster_rep=False,
                best_pose_path=str(pose_file) if pose_file is not None else None,
                alerts=alerts,
            )
            candidates.append(cand)

        # Apply ECR and Murcko-Butina clustering on final candidates
        if candidates:
            self._apply_ecr(candidates)
            mols = [Chem.MolFromSmiles(c.smiles) if c.smiles else None for c in candidates]
            assign_clusters_to_candidates(candidates, mols, cutoff=0.4)

            # P1-12: same helper as the tier-3 path - one P0 representative plus
            # the PAINS-clean representative per cluster (needs the verdict first).
            resolve_pains_clean(candidates, self.ligand_dict)
            select_cluster_representatives(candidates)

        n_success = len(candidates)
        return self._finalize_report(
            n_raw,
            n_desalt,
            n_dedup,
            n_chiral,
            n_prep,
            n_ready,
            n_ready,
            n_ready,
            n_ready,
            n_ready,
            n_ready,
            n_success,
            candidates,
        )

    def _collect_single_tier_result(
        self, lig: PreparedLigand, dock_res: DockResult, fallback_run_dir: Path
    ) -> dict[str, Any]:
        """Normalises one single-tier docking result (effs + checkpoint + pose path)."""
        top_aff = float(dock_res.top_affinity) if dock_res.top_affinity is not None else 999.0
        run_dir = str(dock_res.run_dir) if dock_res.run_dir else str(fallback_run_dir)
        pose_file = _find_pose_file_in_dir(run_dir, lig.id)
        if pose_file is None:
            pose_file = _find_pose_file_in_dir(fallback_run_dir, lig.id)
        if not dock_res.poses or top_aff >= 900.0:
            self._mark_dock_failed(lig.id, reason="sentinel_or_missing_pose")
        else:
            # P0a-3: positive affinity = failed dock (contract §三), same as the
            # 999 sentinel path; it must not enter SILE or the candidate table.
            self._reject_unphysical_affinity(lig.id, top_aff)
        n_heavy = self._get_heavy_atom_count(lig)
        clogp = getattr(lig.qc_profile, "clogp", None) if lig.qc_profile else None
        effs = self._ligand_efficiencies(top_aff, n_heavy, clogp)
        self.checkpoint.record_single(
            ligand_id=lig.id,
            affinity=top_aff,
            sile=float(effs["sile"] or 0.0),
            le=float(effs["le"] or 0.0),
            lle=float(effs["lle"] or 0.0),
            run_dir=run_dir,
            n_modes=len(dock_res.poses),
            extra=self._routing_audit_for(lig),
        )
        return {
            "ligand": lig,
            "affinity": top_aff,
            "sile": float(effs["sile"] or 0.0),
            "le": float(effs["le"] or 0.0),
            "lle": float(effs["lle"] or 0.0),
            "run_dir": run_dir,
            "pose_file": str(pose_file) if pose_file is not None else None,
        }

    def _salvage_batch_results(
        self,
        batch_tuples: list[tuple[str, Path]],
        batch_dir: Path,
        box: Box,
        params: DockParams,
        engine_name: str | None = None,
    ) -> dict[str, DockResult]:
        """Recover per-ligand results a batch left behind when it crashed mid-chunk.

        ``dock_batch`` writes ``dock_<id>/out.pdbqt`` per ligand as it goes, so a
        crash after ligand 3 of 10 still leaves three usable poses on disk.  Reading
        them back keeps the funnel honest (those molecules really were docked) and
        spares a resume from redoing them.

        Only files that actually parse are returned; anything else is left to the
        normal ``_mark_dock_failed`` path.

        ``engine_name`` names the engine that wrote those poses.  It defaults to
        this runner's primary engine, but a caller salvaging **routed** output
        (Vina) must pass the routed engine so the result - and the
        ``routed_engine`` audit field - never claims the GPU produced it.
        """
        actual_engine = engine_name or self.engine.manifest.name
        salvaged: dict[str, DockResult] = {}
        for lig_id, _ in batch_tuples:
            pose_dir = batch_dir / f"dock_{lig_id}"
            out_file = pose_dir / "out.pdbqt"
            if not out_file.is_file() or out_file.stat().st_size == 0:
                continue
            try:
                from ..engines.vina import parse_vina_out

                poses = parse_vina_out(out_file)
            except Exception as exc:  # 降级兜底
                log.warning(
                    "salvaged pose for %s did not parse (%s); treating as failed", lig_id, exc
                )
                continue
            if not poses:
                continue
            salvaged[lig_id] = DockResult(
                engine=actual_engine,
                engine_version=getattr(self.engine, "version", "unknown"),
                params=params,
                box=box,
                poses=poses,
                log=f"salvaged after dock_batch failure ({out_file})",
                run_dir=str(pose_dir),
            )
        if salvaged:
            log.info(
                "salvaged %d/%d ligand(s) from a failed batch chunk",
                len(salvaged),
                len(batch_tuples),
            )
        return salvaged

    def _run_single_tier_batch(
        self,
        pending: list[PreparedLigand],
        work_dir: Path,
        results: dict[str, dict[str, Any]],
        total: int,
        t_start: float,
        box: Box,
        params: DockParams,
    ) -> None:
        """Chunked native ``dock_batch()`` dispatch for single-tier GPU screening (P1-4)."""
        for chunk_idx in range(0, len(pending), self.batch_size):
            if self._cancel_requested:
                break
            chunk = pending[chunk_idx : chunk_idx + self.batch_size]
            batch_dir = work_dir / f"batch_{chunk_idx // self.batch_size}"
            batch_dir.mkdir(parents=True, exist_ok=True)
            batch_tuples = [(lig.id, Path(lig.pdbqt_path)) for lig in chunk]
            try:
                # P0b-6: route each ligand to its engine (auto-split/flexible).
                batch_res = self._dock_batch_routed(chunk, batch_dir, box, params)
            except Exception as exc:  # 降级兜底 - engine failure must not abort it all
                log.warning("Single-tier dock_batch failed (%s); isolating per ligand", exc)
                # A chunk can die *after* some ligands already finished, and the
                # exception path used to drop every one of them on the floor: the
                # whole chunk was marked dock_failed, so completed work was silently
                # discarded and re-docked on resume.  Salvage whatever the engine
                # already wrote to disk before falling back.
                batch_res = self._salvage_batch_results(batch_tuples, batch_dir, box, params)
            for lig in chunk:
                if self._cancel_requested:
                    break
                dock_res = batch_res.get(lig.id)
                if dock_res is None:
                    self._mark_dock_failed(lig.id)
                    continue
                results[lig.id] = self._collect_single_tier_result(
                    lig, dock_res, batch_dir / f"dock_{lig.id}"
                )
                self._emit_progress(
                    1, "Single-tier GPU Batch", len(results), total, lig.id, t_start
                )

    # -----------------------------------------------------------------------
    # Tier 1 Implementation
    # -----------------------------------------------------------------------

    def _run_tier1(self, completed: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        """Tier 1: Fast HTVS docking pass with SILE ranking."""
        tier1_dir = self.out_dir / "tier1"
        tier1_dir.mkdir(parents=True, exist_ok=True)
        items = list(self.ligand_dict.values())
        total = len(items)
        t_start = time.time()

        tier1_results: list[dict[str, Any]] = []
        pending_items: list[PreparedLigand] = []

        # 1. Recover completed from checkpoint
        for lig in items:
            if lig.id in completed:
                rec = completed[lig.id]
                run_dir = rec.get("run_dir", str(tier1_dir / f"dock_{lig.id}"))
                affinity = float(rec.get("affinity", 0.0))
                if _find_pose_file_in_dir(run_dir, lig.id) is None:
                    self._mark_dock_failed(lig.id, reason="missing_pose_file")
                else:
                    # P0a-3: sentinel *and* positive affinities from an older
                    # checkpoint are failed docks on resume too.
                    self._reject_unphysical_affinity(lig.id, affinity)
                tier1_results.append(
                    {
                        "ligand": lig,
                        "affinity": affinity,
                        "sile": float(rec.get("sile", 0.0)),
                        "le": float(rec.get("le", 0.0)),
                        "lle": float(rec.get("lle", 0.0)),
                        "run_dir": run_dir,
                    }
                )
            else:
                pending_items.append(lig)

        log.info(
            "Tier 1: %d completed from checkpoint, %d pending",
            len(tier1_results),
            len(pending_items),
        )
        # P1-10: state the effective search depth once, up front.  Without it a
        # log cannot distinguish a "fast pass" run from a "balance" one, and the
        # whole point of making depth configurable is that the two are no longer
        # interchangeable pieces of evidence.
        #
        # ``self.engine`` is read defensively: some callers build a runner via
        # ``__new__`` and stub the tier-1 worker (the ratio/cap log assertions do
        # exactly that), and an audit log line must never be the reason a run
        # fails.  ``getattr`` also keeps this honest for the engine-less case -
        # the depth is still reported, only the Uni-Dock translation is "n/a".
        _engine_name = getattr(getattr(self, "engine", None), "manifest", None)
        log.info(
            "Tier 1 search depth: exhaustiveness=%d (engine=%s, --search_mode=%s)",
            self._tier1_exhaustiveness(),
            getattr(_engine_name, "name", "unknown"),
            search_mode_for_exhaustiveness(self._tier1_exhaustiveness())
            if getattr(_engine_name, "name", "") == "unidock"
            else "n/a",
        )

        # 2. Dock pending items
        pending_ids = [lig.id for lig in pending_items]
        if pending_items and not self._cancel_requested:
            if self._use_native_batch():
                self._run_tier1_batch(pending_items, tier1_dir, tier1_results, total, t_start)
            else:
                self._run_tier1_workers(pending_items, tier1_dir, tier1_results, total, t_start)
        self._record_tier_truncation(1, pending_ids, {r["ligand"].id for r in tier1_results})
        self._tier_failed[1] = len(self._dock_failed_ids)

        # 3. Filter to physically usable scores (P0a-3: positives never rank)
        valid = [r for r in tier1_results if _affinity_is_physical(r["affinity"])]
        valid.sort(key=lambda x: x["sile"], reverse=True)

        if not self.config.enable_tiered_funnel:
            return valid

        # Apply the P1-9 dual-track promotion: SILE Top X% ∪ Affinity Top Y%,
        # then the tier1_max_candidates cap.  ``tier1_affinity_ratio = 0``
        # reproduces the pre-P1 SILE-only cut-off exactly.
        keep_ratio = self.config.tier1_keep_ratio
        affinity_ratio = float(getattr(self.config, "tier1_affinity_ratio", 0.0) or 0.0)
        tcm_mode = bool(getattr(self.config, "tcm_mode", False))
        tcm_track = str(getattr(self.config, "tcm_track", TCM_TRACK_DUAL) or TCM_TRACK_DUAL)
        tcm_quota = float(getattr(self.config, "tcm_track_quota", 0.0) or 0.0)
        use_tcm_quota = tcm_mode and (tcm_track != TCM_TRACK_DUAL or tcm_quota > 0.0)
        if use_tcm_quota:
            passed_union, _, _ = select_tier1_promotions(
                valid,
                keep_ratio=keep_ratio,
                affinity_ratio=affinity_ratio,
                max_candidates=self.config.tier1_max_candidates,
            )
            k_budget = min(
                self.config.tier1_max_candidates,
                max(
                    len(passed_union),
                    max(1, min(len(valid), math.ceil(len(valid) * keep_ratio))),
                ),
            )
            passed, _ = select_with_tcm_track_quota(
                valid,
                k_budget,
                tcm_track=tcm_track,
                quota=tcm_quota,
                affinity_key="affinity",
            )
            passed_ids = {r["ligand"].id for r in passed}
            cut_detail = {
                r["ligand"].id: {
                    "sile": round(float(r.get("sile") or 0.0), 6),
                    "affinity": round(float(r.get("affinity") or 0.0), 6),
                    "tcm_track": tcm_track,
                    "tcm_track_quota": tcm_quota,
                    "n_valid": len(valid),
                }
                for r in valid
                if r["ligand"].id not in passed_ids
            }
            promo_stats = {
                "n_valid": len(valid),
                "kept_sile": len(passed),
                "kept_affinity": 0,
                "n_union": len(passed),
                "capped": len(valid) > k_budget,
            }
        else:
            passed, cut_detail, promo_stats = select_tier1_promotions(
                valid,
                keep_ratio=keep_ratio,
                affinity_ratio=affinity_ratio,
                max_candidates=self.config.tier1_max_candidates,
            )
        k = len(passed)
        if keep_ratio >= 1.0 and len(valid) > self.config.tier1_max_candidates:
            log.warning(
                "tier1 ratio 1.0 requested but %d candidates > max_candidates %d; "
                "raise --tier1-max or rely on --report-all",
                len(valid),
                self.config.tier1_max_candidates,
            )
        # P0a-3 / P1-9: every molecule the cut-off dropped gets an explicit
        # reason.  ``tier1_cutoff`` is mode-neutral: the survivor set is now a
        # *union* of two leaderboards, so claiming "tier1_sile" would be a false
        # audit trail for a molecule that lost the affinity leg.
        for lig_id, detail in cut_detail.items():
            detail = dict(detail)
            detail["tier1_keep_ratio"] = keep_ratio
            detail["tier1_affinity_ratio"] = affinity_ratio
            detail["tier1_max_candidates"] = self.config.tier1_max_candidates
            self._record_eliminated(lig_id, TIER1_CUTOFF, detail, tier=1)
        log.info(
            "Tier 1 complete: %d/%d passed cutoff (dual-track=%s, n_valid=%d, "
            "kept_sile=%d, kept_affinity=%d, union=%d, capped=%s, k=%d)",
            len(passed),
            total,
            affinity_ratio > 0.0,
            promo_stats["n_valid"],
            promo_stats["kept_sile"],
            promo_stats["kept_affinity"],
            promo_stats["n_union"],
            promo_stats.get("capped", False),
            k,
        )
        return passed

    def _tier1_dock_params(self, *, cpu: int | None = None) -> DockParams:
        """``DockParams`` for the Tier-1 cheap pass (P1-10 search depth).

        Single source of truth: the CPU worker pool and the GPU batch path used
        to hard-code ``exhaustiveness=4`` in two separate places, so a depth
        change could silently apply to one of them.  The depth comes from
        :attr:`ScreeningConfig.tier1_exhaustiveness`; ``num_modes=1`` stays
        because Tier 1 only needs the best pose (Tier 2 is what asks for 9).

        ``cpu`` is only meaningful for the CPU pool (the GPU adapter does not
        forward ``--cpu``); passing ``None`` for the batch path is deliberate.
        """
        depth = self._tier1_exhaustiveness()
        kwargs: dict[str, Any] = {
            "exhaustiveness": depth,
            "num_modes": 1,
            "scoring": "vina",
            "seed": self.config.tier1_seed,
        }
        if cpu is not None:
            kwargs["cpu"] = cpu
        return DockParams(**kwargs)

    def _run_tier1_workers(
        self,
        pending: list[PreparedLigand],
        work_dir: Path,
        results: list[dict[str, Any]],
        total: int,
        t_start: float,
    ) -> None:
        """Executes Tier 1 single docks across multi-core worker thread pool."""
        workers, cpu_per_job = calculate_cpu_workers(
            self.config.cpu, self.cpu_per_job, len(pending)
        )
        box = self.config.box or Box(center=(0, 0, 0), size=(20, 20, 20))
        params = self._tier1_dock_params(cpu=cpu_per_job)

        def _do_dock(lig: PreparedLigand) -> dict[str, Any]:
            # Hard abort re-raises; cooperative cancel raises _CooperativeCancel.
            self._abort_gate()
            sub_dir = work_dir / f"dock_{lig.id}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            try:
                res = self._dock_single_safe(lig, box, params, sub_dir)
            except BaseException as exc:
                self._record_hard_abort(exc, lig.id)
                self._cancel_requested = True
                raise
            top_aff = res.top_affinity if res.top_affinity is not None else 999.0
            run_dir = str(res.run_dir) if res.run_dir else str(sub_dir)
            if not res.poses or top_aff >= FULL_LIBRARY_AFFINITY_SENTINEL:
                self._mark_dock_failed(lig.id, reason="sentinel_or_missing_pose")
            else:
                # P0a-3: positive affinity = failed dock, never a tier-1 score.
                self._reject_unphysical_affinity(lig.id, top_aff)
            n_heavy = self._get_heavy_atom_count(lig)
            clogp = getattr(lig.qc_profile, "clogp", None) if lig.qc_profile else None
            effs = self._ligand_efficiencies(top_aff, n_heavy, clogp)
            self.checkpoint.record_tier1(
                ligand_id=lig.id,
                affinity=top_aff,
                sile=float(effs["sile"] or 0.0),
                le=float(effs["le"] or 0.0),
                lle=float(effs["lle"] or 0.0),
                run_dir=run_dir,
                n_modes=len(res.poses),
                extra=self._routing_audit_for(lig),
            )
            return {
                "ligand": lig,
                "affinity": top_aff,
                "sile": float(effs["sile"] or 0.0),
                "le": float(effs["le"] or 0.0),
                "lle": float(effs["lle"] or 0.0),
                "run_dir": run_dir,
            }

        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_lig = {executor.submit(_do_dock, lig): lig for lig in pending}
            for fut in as_completed(future_to_lig):
                lig = future_to_lig[fut]
                try:
                    res_dict = fut.result()
                    results.append(res_dict)
                except (KeyboardInterrupt, SystemExit, GeneratorExit) as exc:
                    self._record_hard_abort(exc, lig.id)
                    self._cancel_requested = True
                    self._mark_dock_failed(lig.id)
                    executor.shutdown(wait=False, cancel_futures=True)
                    break
                except _CooperativeCancel:
                    self._cancel_requested = True
                    break
                except Exception as exc:
                    self._mark_dock_failed(lig.id)
                    log.warning("Tier 1 worker error on %s: %s", lig.id, exc)
                if self._cancel_requested:
                    break
                self._emit_progress(
                    1, "Tier 1: HTVS Fast Docking", len(results), total, lig.id, t_start
                )
        self._raise_pending_abort()

    def _run_tier1_batch(
        self,
        pending: list[PreparedLigand],
        work_dir: Path,
        results: list[dict[str, Any]],
        total: int,
        t_start: float,
    ) -> None:
        """Executes Tier 1 GPU batch docking via engine.dock_batch()."""
        box = self.config.box or Box(center=(0, 0, 0), size=(20, 20, 20))
        params = self._tier1_dock_params()

        for chunk_idx in range(0, len(pending), self.batch_size):
            if self._cancel_requested:
                break
            chunk = pending[chunk_idx : chunk_idx + self.batch_size]
            batch_work_dir = work_dir / f"batch_{chunk_idx // self.batch_size}"
            batch_work_dir.mkdir(parents=True, exist_ok=True)

            try:
                # P0b-6: auto-split routes macrocycles to Vina here; flexible
                # sends the whole chunk to Vina (primary list empty).
                batch_res = self._dock_batch_routed(chunk, batch_work_dir, box, params)
            except Exception as exc:
                log.warning("Tier 1 dock_batch failed: %s; falling back to worker pool", exc)
                self._run_tier1_workers(chunk, work_dir, results, total, t_start)
                continue

            for lig in chunk:
                dock_res = batch_res.get(lig.id)
                top_aff = (
                    dock_res.top_affinity
                    if dock_res and dock_res.top_affinity is not None
                    else 999.0
                )
                # Unified per-ligand run directory: DockResult.run_dir (Uni-Dock now
                # guarantees <run_dir>/out.pdbqt) with the documented layout fallback.
                run_dir = (
                    str(dock_res.run_dir)
                    if dock_res is not None and dock_res.run_dir
                    else str(batch_work_dir / f"dock_{lig.id}")
                )
                pose_file = _find_pose_file_in_dir(run_dir, lig.id)
                if pose_file is None:
                    pose_file = _find_pose_file_in_dir(batch_work_dir / f"dock_{lig.id}", lig.id)
                if not dock_res or not dock_res.poses or top_aff >= FULL_LIBRARY_AFFINITY_SENTINEL:
                    self._mark_dock_failed(lig.id, reason="sentinel_or_missing_pose")
                else:
                    # P0a-3: GPU-batch path applies the same positive-affinity rule.
                    self._reject_unphysical_affinity(lig.id, top_aff)
                n_heavy = self._get_heavy_atom_count(lig)
                clogp = getattr(lig.qc_profile, "clogp", None) if lig.qc_profile else None
                effs = self._ligand_efficiencies(top_aff, n_heavy, clogp)
                self.checkpoint.record_tier1(
                    ligand_id=lig.id,
                    affinity=top_aff,
                    sile=float(effs["sile"] or 0.0),
                    le=float(effs["le"] or 0.0),
                    lle=float(effs["lle"] or 0.0),
                    run_dir=run_dir,
                    n_modes=len(dock_res.poses) if dock_res else 0,
                    extra=self._routing_audit_for(lig),
                )
                results.append(
                    {
                        "ligand": lig,
                        "affinity": top_aff,
                        "sile": float(effs["sile"] or 0.0),
                        "le": float(effs["le"] or 0.0),
                        "lle": float(effs["lle"] or 0.0),
                        "run_dir": run_dir,
                    }
                )
                self._emit_progress(
                    1, "Tier 1: HTVS Fast GPU Batch", len(results), total, lig.id, t_start
                )

    # -----------------------------------------------------------------------
    # Tier 2 Implementation
    # -----------------------------------------------------------------------

    def _run_tier2(
        self,
        tier1_passed: list[dict[str, Any]],
        completed: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Tier 2: SP Balanced multi-seed docking & physical convergence filtering."""
        tier2_dir = self.out_dir / "tier2"
        tier2_dir.mkdir(parents=True, exist_ok=True)
        total = len(tier1_passed)
        t_start = time.time()
        if not self.config.tier2_seeds:
            self.config.tier2_seeds = generate_seeds(3)
        seeds = self.config.tier2_seeds
        box = self.config.box or Box(center=(0, 0, 0), size=(20, 20, 20))

        tier2_results: list[dict[str, Any]] = []
        pending_items: list[dict[str, Any]] = []

        # 1. Recover completed from checkpoint
        for r in tier1_passed:
            lig = r["ligand"]
            if lig.id in completed:
                rec = completed[lig.id]
                mean_aff = float(rec.get("affinity_mean", r["affinity"]))
                if rec.get("has_unphysical_seed"):
                    # Resume parity with the fresh path: one positive seed made the
                    # whole ligand a failed dock, even though the surviving-seed
                    # mean below is physical.
                    self._mark_dock_failed(lig.id, reason="unphysical_positive")
                    continue
                if not _affinity_is_physical(mean_aff):
                    # P0a-3: a resumed tier-2 record whose mean is positive (or the
                    # 999 sentinel) is a failed dock, not a result to converge on.
                    self._reject_unphysical_affinity(lig.id, mean_aff)
                    continue
                seed_dirs = [
                    str(d) for d in (rec.get("seed_run_dirs") or [r.get("run_dir", "")]) if d
                ]
                seed_affs = [float(a) for a in (rec.get("seed_affinities") or []) if a is not None]
                best_pose: Path | None = None
                for seed_dir in seed_dirs:
                    best_pose = _find_pose_file_in_dir(seed_dir, lig.id)
                    if best_pose is not None:
                        break
                tier2_results.append(
                    {
                        "ligand": lig,
                        "affinity_mean": mean_aff,
                        "affinity_std": float(rec.get("affinity_std", 0.0)),
                        "pose_rmsd_seed": rec.get("pose_rmsd_seed"),
                        "is_converged": bool(rec.get("is_converged", True)),
                        "sile": float(rec.get("sile", r["sile"]) or 0.0),
                        "le": float(rec.get("le", r.get("le", 0.0)) or 0.0),
                        "n_heavy": rec.get("n_heavy"),
                        "run_dir": seed_dirs[0]
                        if seed_dirs
                        else r.get("run_dir", str(tier2_dir / f"dock_{lig.id}")),
                        "seed_run_dirs": seed_dirs,
                        "seed_affinities": seed_affs,
                        "affinity_seed0": seed_affs[0] if seed_affs else None,
                        # P0a-3 audit fields restored from the checkpoint so a resumed
                        # run classifies its eliminations from the same evidence.
                        "affinity_corrected": rec.get("affinity_corrected"),
                        "strain_energy": float(rec.get("strain_energy", 0.0) or 0.0),
                        "best_pose_path": str(best_pose) if best_pose is not None else None,
                        "is_strain_ok": bool(rec.get("is_strain_ok", True)),
                        # P1-9 tiering: a P0 checkpoint has none of these keys, so
                        # the ledger falls back to the live policy it reads from the
                        # config (see the eliminated_by block below).
                        "chemotype": rec.get("chemotype"),
                        "strain_mode": rec.get("strain_mode"),
                        "strain_threshold": rec.get("strain_threshold"),
                        "strain_hard_cap": rec.get("strain_hard_cap"),
                    }
                )
            else:
                pending_items.append(r)

        log.info(
            "Tier 2: %d completed from checkpoint, %d pending",
            len(tier2_results),
            len(pending_items),
        )

        # 2. Multi-seed docking for pending items (native GPU batching or CPU pool)
        pending_ids = [row["ligand"].id for row in pending_items]
        if pending_items and not self._cancel_requested:
            if self._use_native_batch():
                self._run_tier2_batch(
                    pending_items, tier2_dir, tier2_results, total, t_start, box, seeds
                )
            else:
                _, cpu_per_job = calculate_cpu_workers(
                    self.config.cpu, self.cpu_per_job, len(pending_items)
                )
                self._run_tier2_workers(
                    pending_items, tier2_dir, tier2_results, total, t_start, box, seeds, cpu_per_job
                )

        self._record_tier_truncation(2, pending_ids, {r["ligand"].id for r in tier2_results})
        # Failures attributable to tier 2 = total so far minus tier 1's own count.
        self._tier_failed[2] = len(self._dock_failed_ids) - self._tier_failed[1]

        # 3. Convergence & Strain QC filtering (strict: no "pad up to 3" back door)
        # P0a-3: only a usable row may converge - a physical (dG <= 0) mean *and* no
        # failed-dock flag.  A ligand with one positive seed has a physical surviving
        # mean but is still a failed dock, and used to slip through here.
        converged = [
            r
            for r in tier2_results
            if self._tier2_row_is_usable(r) and r["is_converged"] and r.get("is_strain_ok", True)
        ]
        if not converged and tier2_results:
            # Only when *nothing* passed the strict QC: keep the single best penalised
            # candidate and flag it loudly instead of silently waiving the thresholds
            # (report P0-2.2 / Task Fix 3.2.2).
            # Only results with a *real* affinity may be resurrected.  The 999.0
            # sentinel marks a failed dock; promoting one would put the same
            # molecule in both the dock_failed and docked_success buckets and make
            # the funnel claim a candidate it never measured (T18-F1).
            fallback_pool = [r for r in tier2_results if self._tier2_row_is_usable(r)]
            if not fallback_pool:
                # Nothing usable at all: do not manufacture a candidate.  The funnel
                # must report this honestly (dock_failed + filtered, no success).
                log.error(
                    "Tier 2: every candidate failed to dock (all affinity >= 900); "
                    "refusing to promote a failed result — reporting 0 candidates",
                )
                converged = []
            else:
                fallback_pool.sort(key=lambda x: x.get("sile", 0.0), reverse=True)
                fallback = fallback_pool[0]
                fallback["qc_fallback_warning"] = "UNCONVERGED_OR_HIGH_STRAIN"
                converged = [fallback]
                log.warning(
                    "Tier 2: no candidate passed convergence/strain QC; degrading to best "
                    "SILE candidate %s with HIGH_STRAIN_UNCONVERGED_FALLBACK warning",
                    fallback["ligand"].id,
                )

        converged.sort(key=lambda x: x["sile"], reverse=True)

        # P0a-3: give every molecule tier 2 dropped an explicit ``eliminated_by``.
        # Before this, the 65 MKK4 glycosides vanished between tier 2 and the final
        # table with no way to tell strain from convergence from the ratio cut.
        # A molecule without a physical mean is already ``dock_failed`` (recorded
        # once at evaluation time), so it is not counted a second time here.
        converged_ids = {r["ligand"].id for r in converged}
        for row in tier2_results:
            lig_id = row["ligand"].id
            if lig_id in converged_ids or not self._tier2_row_is_usable(row):
                # Already a failed dock (sentinel / positive seed): recorded once in
                # the ``dock_failed`` bucket, never re-labelled as a QC elimination.
                continue
            if not row.get("is_converged", True):
                self._record_eliminated(
                    lig_id,
                    "tier2_convergence",
                    {
                        "affinity_mean": round(float(row["affinity_mean"]), 6),
                        "affinity_std": round(float(row.get("affinity_std", 0.0)), 6),
                        "pose_rmsd_seed": row.get("pose_rmsd_seed"),
                        "max_sigma_dG": self.config.max_sigma_dG,
                        "max_rmsd_seed": self.config.max_rmsd_seed,
                    },
                    tier=2,
                )
            elif not row.get("is_strain_ok", True):
                lig = row.get("ligand")
                chemotype = row.get("chemotype") or classify_chemotype(
                    lig, getattr(lig, "id", "") or ""
                )
                self._record_eliminated(
                    lig_id,
                    "tier2_strain",
                    {
                        "strain_energy": round(float(row.get("strain_energy", 0.0) or 0.0), 6),
                        "affinity_corrected": row.get("affinity_corrected"),
                        # P1-9 tiering: the P0 field stays (readers and old
                        # post-mortems key on it) and the mode/threshold/cap that
                        # actually rejected this molecule are added next to it.
                        "max_strain_kcal": self.config.max_strain_kcal,
                        "strain_mode": row.get("strain_mode") or self.config.strain_mode,
                        "strain_threshold": row.get("strain_threshold")
                        if row.get("strain_threshold") is not None
                        else self.config.strain_threshold_for(chemotype),
                        "strain_hard_cap": row.get("strain_hard_cap")
                        if row.get("strain_hard_cap") is not None
                        else self.config.strain_cap_for(chemotype),
                        "chemotype": chemotype,
                        "reason": row.get("strain_reject_reason") or "strain_above_threshold",
                    },
                    tier=2,
                )

        if not self.config.enable_tiered_funnel:
            return converged

        # Apply Tier 2 keep ratio (default 2% of original ready library)
        n_base = len(self.ligand_dict)
        keep_ratio = self.config.tier2_keep_ratio
        k = max(1, min(len(converged), math.ceil(n_base * keep_ratio)))
        k = min(k, self.config.tier2_max_candidates)
        if keep_ratio >= 1.0 and len(converged) > self.config.tier2_max_candidates:
            log.warning(
                "tier2 ratio 1.0 requested but %d candidates > max_candidates %d; "
                "raise --tier2-max or rely on --report-all",
                len(converged),
                self.config.tier2_max_candidates,
            )
        passed = converged[:k]
        tcm_mode = bool(getattr(self.config, "tcm_mode", False))
        tcm_track = str(getattr(self.config, "tcm_track", TCM_TRACK_DUAL) or TCM_TRACK_DUAL)
        tcm_quota = float(getattr(self.config, "tcm_track_quota", 0.0) or 0.0)
        if tcm_mode and (tcm_track != TCM_TRACK_DUAL or tcm_quota > 0.0):
            passed, track_reps = select_with_tcm_track_quota(
                converged,
                k,
                tcm_track=tcm_track,
                quota=tcm_quota,
                affinity_key="affinity_mean",
            )
            self._track_rep_ids = track_reps
        # P0a-3: the ratio/max-cap survivors cut here are ``tier2_ratio`` losses.
        passed_ids = {r["ligand"].id for r in passed}
        for rank, row in enumerate(converged, start=1):
            lig_id = row["ligand"].id
            if lig_id in passed_ids:
                continue
            self._record_eliminated(
                lig_id,
                "tier2_ratio",
                {
                    "sile": round(float(row.get("sile", 0.0)), 6),
                    "rank": rank,
                    "kept": k,
                    "n_converged": len(converged),
                    "tier2_keep_ratio": keep_ratio,
                    "tier2_max_candidates": self.config.tier2_max_candidates,
                },
                tier=2,
            )
        log.info("Tier 2 complete: %d/%d passed convergence & cutoff (k=%d)", len(passed), total, k)
        return passed

    # --- Tier 2 helpers -----------------------------------------------------

    def _tier2_row_is_usable(self, row: dict[str, Any]) -> bool:
        """May this tier-2 row be ranked/converged at all?

        Requires a physical mean (``dG <= 0``) **and** that the ligand is not in
        ``_dock_failed_ids``.  The second half matters for mixed-seed results: a
        ligand whose seeds were ``[-8.0, +2.0, -8.1]`` keeps a physical mean, but
        the positive seed already made it a failed dock (contract §三), so it must
        not converge, rank by SILE, or be resurrected by the fallback pool.
        """
        lig_id = str(row["ligand"].id)
        return (
            _affinity_is_physical(row.get("affinity_mean")) and lig_id not in self._dock_failed_ids
        )

    def _tier2_seed_from_dock_result(
        self,
        lig: PreparedLigand,
        dock_res: DockResult | None,
        fallback_dir: Path,
    ) -> tuple[float, Chem.Mol | None, Path | None]:
        """Converts one seed's DockResult into (affinity, restored pose, pose path)."""
        if dock_res is None or not dock_res.poses:
            return 999.0, None, None
        affinity = float(dock_res.top_affinity)
        run_dir = Path(dock_res.run_dir) if dock_res.run_dir else fallback_dir
        pose_file = _find_pose_file_in_dir(run_dir, lig.id)
        if pose_file is None:
            pose_file = _find_pose_file_in_dir(fallback_dir, lig.id)
        pose_mol = load_pose_mol(pose_file) if pose_file is not None else None
        # Restore bond orders/aromaticity *before* RMSD & strain evaluation so both
        # the docked energy and the global-minimum baseline share one force field
        # (Task Fix 3.2.1 / P1-3).
        restored = restore_pose_mol_with_template(pose_mol, lig.smiles)
        return affinity, restored, pose_file

    def _evaluate_tier2_ligand(
        self,
        lig: PreparedLigand,
        tier1_row: dict[str, Any],
        lig_t2_dir: Path,
        seed_dirs: list[str],
        affinities: list[float],
        poses_mols: list[Chem.Mol | None],
        pose_files: list[Path | None],
    ) -> dict[str, Any]:
        """Computes convergence, strain-corrected affinity and efficiencies for Tier 2."""
        # P0a-3: a positive seed affinity is a failed dock - it must not enter the
        # multi-seed mean/std, the convergence test or the strain-corrected SILE.
        valid_pairs = [
            (orig_idx, a, m, sd)
            for orig_idx, (a, m, sd) in enumerate(zip(affinities, poses_mols, seed_dirs))
            if _affinity_is_physical(a)
        ]
        valid_affs = [a for _idx, a, _m, _sd in valid_pairs]
        # Poses are paired with their own affinity, so the strain is measured on a
        # *physical* seed instead of whichever pose happens to be seed 0.
        valid_mols = [m for _idx, _a, m, _sd in valid_pairs if m is not None]
        configured_seeds = list(getattr(self.config, "tier2_seeds", []) or [])
        distinct_configured_seeds = len({int(s) for s in configured_seeds if s is not None})
        valid_seed_labels: list[int] | None = None
        parsed_seeds: list[int] = []
        for orig_idx, _a, m, _sd in valid_pairs:
            if m is None:
                continue
            if orig_idx < len(configured_seeds):
                parsed_seeds.append(int(configured_seeds[orig_idx]))
            else:
                parsed_seeds.append(orig_idx)
        if len(parsed_seeds) == len(valid_mols):
            valid_seed_labels = parsed_seeds

        # "Positive affinity = failed dock" applies to the *ligand*, not only to
        # the seeds it is averaged over: one unphysical seed means the engine
        # produced a non-result for this molecule, so it must not converge, rank
        # by SILE or be resurrected by the tier-2 fallback (contract §三).
        positive_seeds = [
            a
            for a in affinities
            if a is not None and _tier1_affinity_is_valid(a) and a > FULL_LIBRARY_AFFINITY_MAX
        ]
        has_unphysical_seed = bool(positive_seeds)
        if has_unphysical_seed:
            self._mark_dock_failed(lig.id, reason="unphysical_positive")
            log.warning(
                "Tier 2: %s produced %d/%d positive seed affinity(ies) (max %.3f); "
                "recorded as dock_failed and excluded from convergence/SILE",
                lig.id,
                len(positive_seeds),
                len(affinities),
                max(positive_seeds),
            )

        if valid_affs:
            conv_kwargs: dict[str, Any] = {
                "max_sigma_dG": self.config.max_sigma_dG,
                "max_rmsd_seed": self.config.max_rmsd_seed,
            }
            if distinct_configured_seeds >= 2:
                conv_kwargs["min_distinct_seeds"] = distinct_configured_seeds
                if valid_seed_labels is not None:
                    conv_kwargs["seeds"] = valid_seed_labels
            mean_aff, std_aff, mean_rmsd, is_conv = compute_multiseed_convergence(
                valid_mols,
                valid_affs,
                **conv_kwargs,
            )
        else:
            mean_aff, std_aff, mean_rmsd, is_conv = 999.0, 0.0, 999.0, False
            self._mark_dock_failed(
                lig.id,
                reason="unphysical_positive" if has_unphysical_seed else "sentinel_or_missing_pose",
            )

        # Conformational strain & strain-corrected affinity (Task Fix 3.2.1).
        # P1-9 tiers the decision instead of vetoing at the advisory line: the
        # chemotype-resolved threshold/cap and the mode decide whether the pose
        # leaves the funnel, while ``corr_aff`` stays the affinity SILE consumes in
        # *both* modes (a penalty mode that stopped feeding the corrected affinity
        # into SILE would be a no-op wearing a new flag).
        #
        # Measured basis and the counter-evidence that must travel with the
        # ``penalty`` default ("a hard strain veto deletes a whole chemotype" is a
        # size/flexibility artefact, but removing the veto rescues exactly ONE
        # glycoside and the real bottleneck is the SILE size bias) are documented
        # on ``ScreeningConfig.strain_mode`` and in
        # ``scoring_rigor.evaluate_strain_verdict``.
        chemotype = classify_chemotype(lig, lig.id)
        strain_threshold = self.config.strain_threshold_for(chemotype)
        strain_cap = self.config.strain_cap_for(chemotype)
        is_strain_ok = True
        strain_e = 0.0
        corr_aff: float | None = None
        strain_reject_reason: str | None = None
        strain_above_threshold = False
        # The cap that was actually in force for this decision.  In ``veto`` mode
        # the verdict collapses it onto the threshold, so reporting the configured
        # 16 kcal/mol there would describe a bound the run never used.
        strain_cap_effective = strain_cap
        if valid_mols:
            top_mol = valid_mols[0]
            min_e = lig.min_energy_kcal or (
                lig.qc_profile.min_energy_kcal if lig.qc_profile else None
            )
            try:
                strain_solvent = str(getattr(self.config, "strain_solvent", "obc2") or "obc2")
                strain_e, corr_aff, is_high_strain, _strain_method, soft_exempt = (
                    evaluate_solvent_strain(
                        top_mol,
                        global_min_energy=min_e,
                        affinity=mean_aff,
                        high_strain_threshold=strain_threshold,
                        strain_solvent=strain_solvent,
                        strain_mode=self.config.strain_mode,
                        chemotype=chemotype,
                    )
                )
                # Only a pose whose atoms really are the ligand atoms may *reject*
                # a candidate on strain grounds: a chemically incompatible
                # placeholder pose would otherwise produce a bogus high-strain veto.
                pose_real = pose_coords_are_real(top_mol)
                verdict = evaluate_strain_verdict(
                    strain_e,
                    mode=self.config.strain_mode,
                    threshold=strain_threshold,
                    hard_cap=strain_cap,
                    pose_is_real=pose_real,
                    soft_exempt=soft_exempt,
                )
                # ``is_high_strain`` is kept in the picture so the P0 veto path
                # stays bit-identical: in ``veto`` mode it is the same predicate,
                # and a future threshold source that disagrees with the returned
                # flag must not silently stop vetoing.
                is_strain_ok = verdict.is_strain_ok and not (
                    verdict.mode == STRAIN_MODE_VETO and pose_real and is_high_strain
                )
                strain_reject_reason = verdict.reason
                strain_above_threshold = verdict.above_threshold
                strain_cap_effective = verdict.hard_cap
                if not is_strain_ok:
                    log.info(
                        "Tier 2: %s rejected on strain (ΔE=%.2f, mode=%s, "
                        "threshold=%.2f, hard_cap=%.2f, chemotype=%s)",
                        lig.id,
                        strain_e,
                        verdict.mode,
                        strain_threshold,
                        strain_cap,
                        chemotype,
                    )
                elif strain_above_threshold:
                    log.info(
                        "Tier 2: %s kept with a strain penalty (ΔE=%.2f > threshold "
                        "%.2f, hard_cap %.2f, chemotype=%s)",
                        lig.id,
                        strain_e,
                        strain_threshold,
                        strain_cap,
                        chemotype,
                    )
            except Exception as exc:  # 降级兜底 - strain QC is best effort
                log.warning("Strain energy calculation failed for %s: %s", lig.id, exc)

        # The strain penalty must actually drive the SILE ranking (P0-2.1).
        eff_affinity = corr_aff if corr_aff is not None else mean_aff
        n_heavy = self._get_heavy_atom_count(lig)
        clogp = getattr(lig.qc_profile, "clogp", None) if lig.qc_profile else None
        effs = self._ligand_efficiencies(eff_affinity, n_heavy, clogp)
        new_sile = float(effs["sile"] or tier1_row.get("sile", 0.0))

        best_pose_path: str | None = None
        for pose_file in pose_files:  # seed[0] is the primary seed: preferred delivery
            if pose_file is not None:
                best_pose_path = str(pose_file)
                break
        affinity_seed0 = (
            affinities[0] if affinities and _affinity_is_physical(affinities[0]) else None
        )

        # P0a-3: persist the values the tier-2 decision used (strain, corrected
        # affinity, strain verdict, SILE/LE/n_heavy) - without them the MKK4
        # post-mortem could not tell strain from convergence from the ratio cut.
        self.checkpoint.record_tier2(
            ligand_id=lig.id,
            affinity_mean=mean_aff,
            affinity_std=std_aff,
            pose_rmsd_seed=mean_rmsd,
            is_converged=is_conv,
            seed_affinities=affinities,
            seed_run_dirs=seed_dirs,
            strain_energy=strain_e,
            affinity_corrected=corr_aff,
            is_strain_ok=is_strain_ok,
            sile=new_sile,
            le=float(effs["le"] or 0.0),
            n_heavy=n_heavy,
            has_unphysical_seed=has_unphysical_seed,
            # P1-9: persist the resolved strain policy so a resume reproduces the
            # same tier-2 verdict instead of re-deriving it from the live config.
            chemotype=chemotype,
            strain_mode=self.config.strain_mode,
            strain_threshold=strain_threshold,
            strain_hard_cap=strain_cap_effective,
        )

        return {
            "ligand": lig,
            "affinity_mean": mean_aff,
            "affinity_std": std_aff,
            "pose_rmsd_seed": mean_rmsd,
            "is_converged": is_conv,
            "is_strain_ok": is_strain_ok,
            "strain_energy": strain_e,
            # P1-9: persist *why* the strain decision went the way it did, so the
            # ledger, the report and a later audit all see the threshold/cap/mode
            # that actually applied to this chemotype.
            "chemotype": chemotype,
            "strain_mode": self.config.strain_mode,
            "strain_threshold": strain_threshold,
            "strain_hard_cap": strain_cap_effective,
            "strain_reject_reason": strain_reject_reason,
            "strain_above_threshold": strain_above_threshold,
            "affinity_corrected": corr_aff,
            "affinity_seed0": affinity_seed0,
            "seed_affinities": affinities,
            "seed_run_dirs": seed_dirs,
            "sile": new_sile,
            "le": float(effs["le"] or 0.0),
            "lle": float(effs["lle"] or 0.0),
            "run_dir": seed_dirs[0] if seed_dirs else str(lig_t2_dir),
            "best_pose_path": best_pose_path,
        }

    def _run_tier2_workers(
        self,
        pending: list[dict[str, Any]],
        tier2_dir: Path,
        results: list[dict[str, Any]],
        total: int,
        t_start: float,
        box: Box,
        seeds: list[int],
        cpu_per_job: int,
    ) -> None:
        """CPU path: per-ligand multi-seed docking across the worker thread pool."""
        workers = calculate_cpu_workers(self.config.cpu, self.cpu_per_job, len(pending))[0]

        def _do_multiseed(row: dict[str, Any]) -> dict[str, Any]:
            lig = row["ligand"]
            self._abort_gate()  # hard abort re-raises; cancel -> _CooperativeCancel
            lig_t2_dir = tier2_dir / f"dock_{lig.id}"
            lig_t2_dir.mkdir(parents=True, exist_ok=True)
            affinities: list[float] = []
            poses_mols: list[Chem.Mol | None] = []
            seed_dirs: list[str] = []
            pose_files: list[Path | None] = []
            for seed in seeds:
                self._abort_gate()
                seed_dir = lig_t2_dir / f"seed_{seed}"
                seed_dir.mkdir(parents=True, exist_ok=True)
                seed_dirs.append(str(seed_dir))
                params = DockParams(
                    exhaustiveness=8, num_modes=9, cpu=cpu_per_job, scoring="vina", seed=seed
                )
                try:
                    dock_res = self._dock_single_safe(lig, box, params, seed_dir)
                except BaseException as exc:
                    self._record_hard_abort(exc, lig.id)
                    self._cancel_requested = True
                    raise
                affinity, pose_mol, pose_file = self._tier2_seed_from_dock_result(
                    lig, dock_res, seed_dir
                )
                affinities.append(affinity)
                poses_mols.append(pose_mol)
                pose_files.append(pose_file)
            return self._evaluate_tier2_ligand(
                lig, row, lig_t2_dir, seed_dirs, affinities, poses_mols, pose_files
            )

        with ThreadPoolExecutor(max_workers=workers) as executor:
            fut_map = {executor.submit(_do_multiseed, r): r for r in pending}
            for fut in as_completed(fut_map):
                row = fut_map[fut]
                try:
                    results.append(fut.result())
                except (KeyboardInterrupt, SystemExit, GeneratorExit) as exc:
                    self._record_hard_abort(exc, row["ligand"].id)
                    self._cancel_requested = True
                    self._mark_dock_failed(row["ligand"].id)
                    executor.shutdown(wait=False, cancel_futures=True)
                    break
                except _CooperativeCancel:
                    self._cancel_requested = True
                    break
                except Exception as exc:  # 降级兜底 - isolate one ligand's failure
                    self._mark_dock_failed(row["ligand"].id)
                    log.warning("Tier 2 error on %s: %s", row["ligand"].id, exc)
                if self._cancel_requested:
                    break
                self._emit_progress(
                    2,
                    "Tier 2: SP Balanced Multi-Seed",
                    len(results),
                    total,
                    row["ligand"].id,
                    t_start,
                )
        self._raise_pending_abort()

    def _run_tier2_batch(
        self,
        pending: list[dict[str, Any]],
        tier2_dir: Path,
        results: list[dict[str, Any]],
        total: int,
        t_start: float,
        box: Box,
        seeds: list[int],
    ) -> None:
        """GPU path: one chunked native ``dock_batch()`` call per random seed (P1-4)."""
        accumulated: dict[str, dict[str, Any]] = {
            row["ligand"].id: {
                "row": row,
                "lig_t2_dir": tier2_dir / f"dock_{row['ligand'].id}",
                "affinities": [],
                "poses_mols": [],
                "seed_dirs": [],
                "pose_files": [],
            }
            for row in pending
        }

        for seed in seeds:
            for chunk_idx in range(0, len(pending), self.batch_size):
                if self._cancel_requested:
                    break
                chunk = pending[chunk_idx : chunk_idx + self.batch_size]
                batch_dir = tier2_dir / f"seed_{seed}" / f"batch_{chunk_idx // self.batch_size}"
                batch_dir.mkdir(parents=True, exist_ok=True)
                batch_tuples = [(row["ligand"].id, Path(row["ligand"].pdbqt_path)) for row in chunk]
                params = DockParams(exhaustiveness=8, num_modes=9, scoring="vina", seed=seed)
                try:
                    # P0b-6: same routing as tier 1, per seed.
                    batch_res = self._dock_batch_routed(
                        [row["ligand"] for row in chunk], batch_dir, box, params
                    )
                except Exception as exc:  # 降级兜底 - isolate batch failure per seed
                    log.warning("Tier 2 dock_batch (seed=%s) failed: %s", seed, exc)
                    batch_res = self._salvage_batch_results(batch_tuples, batch_dir, box, params)
                for row in chunk:
                    lig = row["ligand"]
                    bucket = accumulated[lig.id]
                    seed_dir = batch_dir / f"dock_{lig.id}"
                    seed_dir.mkdir(parents=True, exist_ok=True)
                    bucket["seed_dirs"].append(str(seed_dir))
                    affinity, pose_mol, pose_file = self._tier2_seed_from_dock_result(
                        lig, batch_res.get(lig.id), batch_dir
                    )
                    bucket["affinities"].append(affinity)
                    bucket["poses_mols"].append(pose_mol)
                    bucket["pose_files"].append(pose_file)

        for bucket in accumulated.values():
            if self._cancel_requested:
                break
            lig = bucket["row"]["ligand"]
            try:
                results.append(
                    self._evaluate_tier2_ligand(
                        lig,
                        bucket["row"],
                        bucket["lig_t2_dir"],
                        bucket["seed_dirs"],
                        bucket["affinities"],
                        bucket["poses_mols"],
                        bucket["pose_files"],
                    )
                )
            except Exception as exc:  # 降级兜底 - isolate one ligand's failure
                self._mark_dock_failed(lig.id)
                log.warning("Tier 2 (batch) error on %s: %s", lig.id, exc)
            self._emit_progress(
                2, "Tier 2: SP Balanced GPU Batch", len(results), total, lig.id, t_start
            )

    # -----------------------------------------------------------------------
    # Tier 3 Implementation
    # -----------------------------------------------------------------------

    def _run_tier3(
        self,
        tier2_passed: list[dict[str, Any]],
        completed: dict[str, dict[str, Any]],
    ) -> list[ScreeningCandidateRow]:
        """Tier 3: XP Rescoring, MMFF94s strain, GNINA CNN score, ECR ranking & clustering."""
        tier3_dir = self.out_dir / "tier3"
        tier3_dir.mkdir(parents=True, exist_ok=True)
        total = len(tier2_passed)
        t_start = time.time()

        candidates: list[ScreeningCandidateRow] = []
        pending_items: list[dict[str, Any]] = []

        # 1. Recover completed from checkpoint
        for r in tier2_passed:
            lig = r["ligand"]
            if lig.id in completed:
                c_data = completed[lig.id].get("candidate", {})
                try:
                    recovered = ScreeningCandidateRow(**c_data)
                except Exception:
                    pending_items.append(r)
                    continue
                # P0a-3: a candidate restored from an older checkpoint with a
                # positive affinity is a failed dock; it must not re-enter the
                # final table just because the checkpoint says tier 3.
                if self._reject_unphysical_affinity(lig.id, recovered.affinity_mean):
                    continue
                # P0a-4: re-run the pose gate on resume.  A checkpoint written by an
                # older run (or under --posecheck-gate warn) must not let a broken
                # pose bypass the gate just because it is already "a candidate".
                blocking_alert = self._gate_resumed_candidate(lig, recovered)
                if blocking_alert is not None:
                    self._record_posecheck_gated(
                        lig.id,
                        blocking_alert,
                        tier=3,
                        detail={
                            "resumed": True,
                            "affinity_mean": round(float(recovered.affinity_mean), 3),
                        },
                    )
                    continue
                candidates.append(recovered)
            else:
                pending_items.append(r)

        log.info(
            "Tier 3: %d completed from checkpoint, %d pending", len(candidates), len(pending_items)
        )
        # P1-11: the PLIP budget is a *run-level* Top-N, not a per-resume-session
        # count.  Candidates restored from the checkpoint already occupy their
        # slots (their PLIP columns are whatever the checkpoint recorded - a
        # resume never re-runs PLIP, same rule as re-adjudicating strain), so the
        # pending items start counting after them.
        n_recovered = len(candidates)

        # Check GNINA availability once. The probe itself may fail (broken install,
        # missing GPU): that is a *configuration* fact the user can see through
        # /api/engines, so it is logged once instead of being stamped on every
        # candidate row. Per-row GNINA_RESCORE_UNAVAILABLE / GNINA_CNN_MISSING
        # markers are reserved for runs that were actually attempted (GN-08/GN-03).
        gnina_eng: DockEngine | None = None
        if self.config.enable_gnina_rescore:
            try:
                g = get_engine("gnina")
                if g is not None:
                    ok, why = g.is_available()
                    if ok:
                        gnina_eng = g
                    else:
                        log.warning(
                            "Tier 3: GNINA CNN rescore enabled but engine unavailable: %s", why
                        )
                else:
                    log.warning("Tier 3: GNINA CNN rescore enabled but no gnina engine registered")
            except Exception as exc:  # 降级兜底 - 探测失败必须留痕，不得静默跳过
                log.warning("Tier 3: GNINA availability probe failed: %s", exc)

        # 2. Evaluate rigor properties on pending items
        pending_ids = [r["ligand"].id for r in pending_items]
        for item_index, r in enumerate(pending_items):
            if self._cancel_requested:
                break
            lig = r["ligand"]
            run_dir = Path(r.get("run_dir") or self.out_dir / "tier3" / f"dock_{lig.id}")
            top_pose_file = (
                Path(r["best_pose_path"])
                if r.get("best_pose_path")
                else _find_pose_file_in_dir(run_dir, lig.id)
            )
            pose_mol, top_pose_file = self._restore_pose_for_ligand(lig, top_pose_file)

            # A. Strain energy (bond orders restored above: one force field for both
            #    the docked pose and the relaxed global-minimum baseline)
            min_energy = lig.min_energy_kcal
            if min_energy is None and lig.qc_profile:
                min_energy = lig.qc_profile.min_energy_kcal

            strain_e = 0.0
            corr_aff: float | None = None
            strain_method = ""
            strain_tiering_alert: str | None = None
            tier3_chemotype = classify_chemotype(lig, lig.id)
            tier3_threshold = self.config.strain_threshold_for(tier3_chemotype)
            if pose_mol is not None:
                soft_exempt = False
                strain_solvent = str(getattr(self.config, "strain_solvent", "obc2") or "obc2")
                try:
                    strain_e, corr_aff, _, strain_method, soft_exempt = evaluate_solvent_strain(
                        pose_mol,
                        global_min_energy=min_energy,
                        affinity=r["affinity_mean"],
                        high_strain_threshold=tier3_threshold,
                        strain_solvent=strain_solvent,
                        strain_mode=self.config.strain_mode,
                        chemotype=tier3_chemotype,
                    )
                except Exception as exc:
                    log.warning("Strain energy calculation failed for %s: %s", lig.id, exc)
                pose_real = pose_coords_are_real(pose_mol)
                if not pose_real:
                    log.debug(
                        "Tier 3 strain for %s computed on a template-anchored conformer "
                        "(pose was not template-restorable); reporting only, no veto",
                        lig.id,
                    )
                # P1-9: a candidate that only survived because the strain was
                # penalised instead of vetoed must say so in the delivered table.
                # Otherwise "kept" and "clean" would look identical to a reader.
                tier3_verdict = evaluate_strain_verdict(
                    strain_e,
                    mode=self.config.strain_mode,
                    threshold=tier3_threshold,
                    hard_cap=self.config.strain_cap_for(tier3_chemotype),
                    pose_is_real=pose_real,
                    soft_exempt=soft_exempt,
                )
                if soft_exempt and strain_e > tier3_threshold:
                    strain_tiering_alert = (
                        "STRAIN_ENERGY_SOFT: ΔE_strain="
                        f"{strain_e:.2f} kcal/mol（{strain_method} 糖苷/多羟基软豁免，"
                        f"chemotype={tier3_chemotype}）"
                    )
                elif tier3_verdict.above_threshold:
                    _tier3_cap = tier3_verdict.hard_cap
                    strain_tiering_alert = (
                        "STRAIN_PENALIZED: ΔE_strain="
                        f"{strain_e:.2f} kcal/mol 超过阈值 {tier3_threshold:.2f}，"
                        "已按张力修正后亲和力参与 SILE 排序但未否决"
                        f"（strain_mode=penalty，hard_cap={_tier3_cap:.2f}，"
                        f"chemotype={tier3_chemotype}）"
                    )

            # B. Ligand efficiencies on the strain-corrected affinity (P0-2.1)
            eff_affinity = corr_aff if corr_aff is not None else r["affinity_mean"]
            n_heavy = self._get_heavy_atom_count(lig)
            clogp = getattr(lig.qc_profile, "clogp", None) if lig.qc_profile else None
            effs = self._ligand_efficiencies(eff_affinity, n_heavy, clogp)

            # C. Anchor residues match (P1-11: contact / hbond / typed)
            #
            # Deferred to step G below: the interaction analysis must only run for
            # a pose that already passed the PoseCheck gate (F), otherwise a
            # rejected pose would pay for a multi-second PLIP subprocess.  The
            # variables are declared here so the row assembly sees one definition.
            plip_counts: dict[str, int] | None = None
            plip_motif_score: float | None = None
            plip_bidentate_hit: bool | None = None
            plip_matched_motifs = ""
            analysis = None
            analysis_degraded: str | None = None
            anchor_degraded: str | None = None
            anchor_ratio = 1.0
            anchor_mode = str(getattr(self.config, "anchor_mode", "contact") or "contact")
            typed_anchors = list(getattr(self.config, "anchor_typed", None) or [])
            try:
                _plip_top_n = int(getattr(self.config, "plip_tier3_top_n", 100) or 0)
            except (TypeError, ValueError):
                _plip_top_n = 100
            # Cost bound: only the first ``plip_tier3_top_n`` Tier-3 candidates
            # (already the top ``tier2_max_candidates`` by SILE) get the PLIP
            # subprocess.  With the production default (tier2_max=100,
            # plip_tier3_top_n=100) that is exactly "Top <= 100".
            plip_requested = self._plip_tier3_enabled() and (n_recovered + item_index) < _plip_top_n

            # D. GNINA CNN score rescore: in-place refinement of the *verified* Tier 2
            #    pose (--minimize) instead of a fresh low-exhaustiveness global search.
            #    A failed rescore is a scientific degradation, never a silent skip:
            #    gnina_cnn_rescore() hands back a marker that lands in the candidate
            #    Alerts column (GN-08/GN-03).
            #
            #    P0b-6: GNINA cannot read a `G0`/`CG0` PDBQT, so a Meeko-rebuilt
            #    pose is handed over as the closed-ring SDF (the staging rule keeps
            #    the `.sdf` extension).  GNINA's *output* pose is deliberately NOT
            #    adopted: it re-orders atoms and can drop a ring bond, so the
            #    delivered pose stays the docked one that the P0a-4 gate measured.
            #    Adopting it would require the template coordinate mapping first.
            cnn_score: float | None = None
            cnn_affinity: float | None = None
            gnina_degraded: str | None = None
            gnina_ligand = top_pose_file
            if lig.id in self._meeko_reconstructed_ids and pose_mol is not None:
                gnina_ligand = write_closed_ring_sdf(pose_mol, run_dir / f"pose_{lig.id}_gnina.sdf")
            if gnina_eng is not None and pose_mol is not None:
                # An unmeasurable pose is not worth a GPU rescore: the gate rejects
                # it either way, and GNINA must never be handed a G0 PDBQT.
                cnn_score, cnn_affinity, gnina_degraded = gnina_cnn_rescore(
                    gnina_eng,
                    self.receptor_pdbqt,
                    lig.id,
                    gnina_ligand,
                    self.config.box,
                    run_dir,
                    reference_smiles=getattr(lig, "smiles", None),
                )

            # E. Assemble Candidate Row
            alerts: list[str] = []
            if lig.qc_profile:
                alerts.extend(lig.qc_profile.pains_alerts)
                alerts.extend(lig.qc_profile.tcm_warnings)
            if gnina_degraded:
                alerts.append(gnina_degraded)
            if r.get("qc_fallback_warning"):
                alerts.append(
                    "HIGH_STRAIN_UNCONVERGED_FALLBACK: 无任何分子通过多 seed 收敛/张力能 "
                    "QC，已按惩罚后 SILE 降级保留该分子，请人工复核构象真实性"
                )
            if strain_tiering_alert:
                alerts.append(strain_tiering_alert)

            smi = lig.smiles or ""
            if not smi and pose_mol is not None:
                try:
                    smi = Chem.MolToSmiles(Chem.RemoveHs(pose_mol))
                except Exception:
                    smi = ""

            # F. Real PoseBusters / builtin geometry QC (P1-5)
            posebusters_ok, qc_alerts = self._pose_geometry_qc(lig.id, pose_mol, run_dir)
            alerts.extend(qc_alerts)
            # P0a-4 bond-length gate: a broken pose is eliminated here, before
            # ECR/clustering and before the final table (posecheck_gate="warn"
            # keeps the previous alert-only behaviour).
            blocking_alert = self._posecheck_gate_blocks(qc_alerts)
            if blocking_alert is not None:
                self._record_posecheck_gated(
                    lig.id,
                    blocking_alert,
                    tier=3,
                    detail={
                        "affinity_mean": round(float(r["affinity_mean"]), 3),
                        "strain_energy": round(strain_e, 3),
                    },
                )
                continue

            # G. Interaction analysis + anchor verdict (P1-11), after the pose gate.
            #
            # The analysis runs *once* per surviving candidate and serves both the
            # anchor verdict and the four PLIP_* counters.  Failure policy:
            #
            #   * PLIP unavailable/failed -> the anchor verdict degrades to the P0
            #     ``contact`` rule and the degradation is written to ``Alerts``;
            #     contact results are NEVER labelled hbond/typed.
            #   * the four ``PLIP_*`` columns stay ``None`` (empty CSV cells) in
            #     every degraded case - a measured 0 and "not measured" differ.
            if pose_mol is not None and plip_requested:
                analysis = self._analyse_tier3_interactions(lig.id, pose_mol, run_dir)
                if analysis is None:
                    analysis_degraded = marker(PLIP_UNAVAILABLE, "PLIP 分析未产生结果")
                elif str(getattr(analysis, "source", "builtin")) != "plip":
                    # Builtin geometry ran instead of PLIP: usable as a geometric
                    # interaction list, but it is not a PLIP measurement, so the
                    # four columns stay empty.
                    detail = "; ".join(getattr(analysis, "warnings", None) or []) or "PLIP 不可用"
                    analysis_degraded = marker(PLIP_UNAVAILABLE, detail[:240])
                else:
                    plip_interactions = list(getattr(analysis, "interactions", []) or [])
                    plip_counts = count_plip_interactions(
                        plip_interactions,
                        self.config.anchor_residues,
                    )
                    motif_specs = getattr(self.config, "anchor_motifs", None) or []
                    if motif_specs:
                        plip_motif_score, plip_bidentate_hit, plip_matched_motifs = (
                            evaluate_anchor_motifs(plip_interactions, motif_specs)
                        )

            # Effective anchor mode.  A semantic mode (``hbond`` / ``typed``)
            # promises *interaction-typed* evidence; when that evidence is missing
            # the verdict must fall back to the P0 4 Å contact rule and say so.
            # Contact results are never relabelled as hbond/typed.
            #
            # "Missing" covers three cases, all of them explicit in Alerts:
            #   * the PLIP pass was out of scope (after ``plip_tier3_top_n`` /
            #     disabled) -> no interaction list at all;
            #   * PLIP failed and no builtin analysis exists -> no list;
            #   * PLIP failed and the builtin geometry fallback produced a list.
            #     That list is a *geometric approximation*, not PLIP chemistry -
            #     the contract says a degraded run must degrade to contact for a
            #     semantic mode, so the builtin list is deliberately NOT used to
            #     certify a typed verdict either.
            effective_anchor_mode = anchor_mode
            semantic_degraded = anchor_mode in ("hbond", "typed") and (
                not plip_requested or analysis_degraded is not None
            )
            if semantic_degraded:
                effective_anchor_mode = "contact"
                if not plip_requested:
                    reason = (
                        "PLIP 未运行（本候选不在 PLIP Top-N 内 "
                        f"plip_tier3_top_n={_plip_top_n}，或 --no-plip-tier3 关闭）"
                    )
                else:
                    reason = f"PLIP 不可用或分析失败（{analysis_degraded}）"
                anchor_degraded = marker(
                    ANCHOR_MODE_DEGRADED,
                    f"anchor_mode={anchor_mode} 降级为 contact 4Å 接触判定：{reason}；"
                    "本次 anchor_match_ratio 不是 typed 语义",
                )
            anchor_ratio = evaluate_anchor_match(
                self.protein_pdb or self.receptor_pdbqt,
                pose_mol,
                self.config.anchor_residues,
                mode=effective_anchor_mode,
                interactions=(
                    list(getattr(analysis, "interactions", []) or [])
                    if analysis is not None
                    else None
                ),
                typed_anchors=typed_anchors,
            )
            # P1-11: a degraded PLIP analysis is visible on every affected row.
            # "PLIP_* columns empty" alone would not tell a reader *why*.
            if analysis_degraded:
                alerts.append(analysis_degraded)
            if anchor_degraded:
                alerts.append(anchor_degraded)

            cand = ScreeningCandidateRow(
                rank=0,
                ligand_id=lig.id,
                ligand_name=lig.name or lig.id,
                derivative_type=getattr(lig, "derivative_type", "original"),
                parent_id=getattr(lig, "parent_id", None),
                smiles=smi,
                affinity_mean=round(r["affinity_mean"], 3),
                affinity_std=round(r["affinity_std"], 3),
                affinity_seed0=(
                    round(r["affinity_seed0"], 3) if r.get("affinity_seed0") is not None else None
                ),
                pose_rmsd_seed=round(r["pose_rmsd_seed"], 3)
                if r["pose_rmsd_seed"] is not None
                else None,
                le=float(effs["le"] or 0.0),
                sile=float(effs["sile"] or 0.0),
                lle=float(effs["lle"] or 0.0),
                strain_energy=round(strain_e, 3),
                affinity_corrected=round(corr_aff, 3) if corr_aff is not None else None,
                cnn_score=cnn_score,
                cnn_affinity=cnn_affinity,
                anchor_match_ratio=anchor_ratio,
                posebusters_ok=posebusters_ok,
                # P1-11: ``None`` (not 0) when PLIP never measured this pose - the
                # exporter writes an empty cell and the reader must not see a fake
                # "0 hydrogen bonds".
                plip_hbonds=None if plip_counts is None else plip_counts["hbonds"],
                plip_anchor_hbonds=None if plip_counts is None else plip_counts["anchor_hbonds"],
                plip_hydrophobic=None if plip_counts is None else plip_counts["hydrophobic"],
                plip_pi_salt_bridge=None if plip_counts is None else plip_counts["pi_salt_bridge"],
                strain_method=strain_method,
                geometry_defect_gate=geometry_defect_gate_status(alerts),
                plip_motif_score=plip_motif_score,
                plip_bidentate_hit=plip_bidentate_hit,
                plip_matched_motifs=plip_matched_motifs,
                tcm_track=classify_tcm_track(
                    lig, lig.id, getattr(lig, "derivative_type", "original")
                ),
                ecr_score=0.0,
                ecr_rank=0,
                cluster_id=0,
                is_cluster_rep=False,
                best_pose_path=str(top_pose_file) if top_pose_file is not None else None,
                alerts=alerts,
            )
            candidates.append(cand)
            self.checkpoint.record_tier3(lig.id, cand.model_dump())
            self._emit_progress(
                3, "Tier 3: XP Rescoring & Rigor", len(candidates), total, lig.id, t_start
            )

        # A gated ligand *was* evaluated (and eliminated) in tier 3, so it must not
        # be reported as truncated/abandoned when a cancel hits the same run.
        self._record_tier_truncation(
            3, pending_ids, {c.ligand_id for c in candidates} | set(self._posecheck_gated_ids)
        )

        if not candidates:
            return []

        # 3. Exponential Consensus Ranking (ECR)
        self._apply_ecr(candidates)

        # 4. Murcko Scaffold Butina Diversity Clustering
        mols = [Chem.MolFromSmiles(c.smiles) if c.smiles else None for c in candidates]
        assign_clusters_to_candidates(candidates, mols, cutoff=0.4)

        # P1-12: ``is_cluster_rep`` keeps the P0 "best member by ECR" meaning; the
        # new ``is_clean_cluster_rep`` additionally requires a PAINS-clean verdict,
        # so the verdict must be resolved first.
        resolve_pains_clean(candidates, self.ligand_dict)
        select_cluster_representatives(candidates)
        assign_tcm_track_ranks(candidates, self.ligand_dict, getattr(self, "_track_rep_ids", None))

        log.info("Tier 3 complete: %d candidates ranked and clustered", len(candidates))
        return candidates

    # -----------------------------------------------------------------------
    # Execution Helpers
    # -----------------------------------------------------------------------

    def _init_flex_receptor(self) -> None:
        """Prepare a flexible-residue PDBQT variant when ``config.flex_residues`` is set."""
        raw_specs = list(getattr(self.config, "flex_residues", None) or [])
        if not raw_specs or self.flex_pdbqt is not None:
            return
        parsed_specs = parse_flex_residues(raw_specs)
        if not parsed_specs:
            return

        candidate_protein = self.receptor_pdbqt.parent / "receptor_protein.pdb"
        source_pdb: Path | None = None
        if candidate_protein.is_file():
            source_pdb = candidate_protein
        elif self.protein_pdb is not None and self.protein_pdb.is_file():
            source_pdb = self.protein_pdb
        else:
            raise ValueError(
                "启用 --flex-residues 需要蛋白 PDB (receptor_protein.pdb 或 --protein-pdb)；"
                f"当前受体目录缺少: {candidate_protein}"
            )

        base_dir = source_pdb.parent
        orig_pdb = base_dir / "original.pdb"
        if not candidate_protein.is_file() or not orig_pdb.is_file():
            staged = self.out_dir / "_flex_base"
            staged.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_pdb, staged / "original.pdb")
            shutil.copy2(source_pdb, staged / "receptor_protein.pdb")
            base_dir = staged

        text = (base_dir / "receptor_protein.pdb").read_text(encoding="utf-8", errors="replace")
        chains = sorted(
            {
                (line[21:22].strip() or "_")
                for line in text.splitlines()
                if line.startswith("ATOM  ") and len(line) >= 22
            }
        )
        base_rec = PreparedReceptor(
            id="screen_base",
            pdbqt_path=str(self.receptor_pdbqt),
            original_path=str(base_dir / "original.pdb"),
            chains=chains or ["A"],
        )
        from ..prep.receptor import prepare_flex_variant

        variant = prepare_flex_variant(base_rec, parsed_specs, self.out_dir / "_flex_variant")
        self.receptor_pdbqt = Path(variant.pdbqt_path)
        self.flex_pdbqt = Path(variant.flex_pdbqt_path) if variant.flex_pdbqt_path else None
        log.info(
            "Prepared flexible receptor variant %s for residues=%s",
            variant.id,
            ",".join(parsed_specs),
        )

    def _dock_single_safe(
        self,
        lig: PreparedLigand,
        box: Box,
        params: DockParams,
        work_dir: Path,
    ) -> DockResult:
        """Safely invokes engine.dock() catching all exceptions without crashing."""
        lig_path = Path(lig.pdbqt_path)
        if not lig_path.is_file():
            return DockResult(
                engine=self.engine.manifest.name,
                engine_version="unknown",
                params=params,
                box=box,
                poses=[],
                log=f"Ligand file not found: {lig_path}",
                run_dir=str(work_dir),
            )
        self._ensure_macrocycle_state()
        engine = self._engine_for_ligand(lig)
        self._routed_engine[lig.id] = engine.manifest.name
        try:
            return engine.dock(
                self.receptor_pdbqt,
                lig_path,
                box,
                params,
                work_dir,
                flex_pdbqt=self.flex_pdbqt,
            )
        except Exception as exc:
            return DockResult(
                engine=engine.manifest.name,
                engine_version="unknown",
                params=params,
                box=box,
                poses=[],
                log=f"Docking error: {exc}",
                run_dir=str(work_dir),
            )

    @staticmethod
    def _count_heavy_atoms_in_pdbqt(pdbqt_path: str | None) -> int:
        """Counts non-hydrogen atoms in a prepared ligand PDBQT (AutoDock-type aware)."""
        if not pdbqt_path:
            return 0
        path = Path(pdbqt_path)
        if not path.is_file():
            return 0
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return 0
        count = 0
        for line in text.splitlines():
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            ad_type = _record_autodock_type(line).upper()
            element = _AUTODOCK_TYPE_TO_ELEMENT.get(ad_type, "") or _element_from_atom_name(
                line[12:16]
            )
            if not element:
                count += 1
                continue
            if element.upper() == "H":
                continue
            count += 1
        return count

    def _ecr_weights(self) -> dict[str, float]:
        """Configured ECR metric weights (P1-10 / P1.5 §9.2.3), normalised.

        Empty/absent -> profile preset (``default`` reproduces P0). Read through
        ``getattr`` so a runner built by focused tests (``object.__new__`` with a
        partial config) still ranks instead of raising.
        """
        raw = getattr(self.config, "ecr_weights", None)
        if isinstance(raw, dict) and not raw:
            raw = None
        profile = getattr(self.config, "ecr_profile", "default")
        _, weights = resolve_ecr_profile_weights(profile, raw, log=log)
        return weights

    def _ecr_sigma(self, n_candidates: int) -> float:
        """Configured ECR decay scale (P1-10), defaulting to the P0 0.05·N rule."""
        sigma_r = getattr(self.config, "ecr_sigma", None)
        fraction = getattr(self.config, "ecr_sigma_fraction", None)
        return resolve_ecr_sigma(sigma_r, n_candidates, fraction)

    def _apply_ecr(self, candidates: list[ScreeningCandidateRow]) -> list[ScreeningCandidateRow]:
        """Run ECR with the run's configured weights and decay scale (P1-10)."""
        return compute_exponential_consensus_ranking(
            candidates,
            weights=self._ecr_weights(),
            sigma_r=self._ecr_sigma(len(candidates)),
        )

    def _sile_exponent(self) -> float:
        """Configured SILE size-correction exponent (P1-9, default 0.3).

        Read through ``getattr`` because focused tests build a runner with
        ``object.__new__`` and a config that predates the field; a missing value
        must fall back to the historical 0.3, never to 0.
        """
        try:
            return float(getattr(self.config, "sile_exponent", 0.3))
        except (AttributeError, TypeError, ValueError):
            return 0.3

    def _ligand_efficiencies(
        self,
        affinity: float,
        n_heavy: int,
        clogp: float | None,
    ) -> dict[str, float | None]:
        """``compute_ligand_efficiencies`` with the run's configured SILE exponent."""
        return compute_ligand_efficiencies(
            affinity, n_heavy, clogp, sile_exponent=self._sile_exponent()
        )

    def _get_heavy_atom_count(self, lig: PreparedLigand) -> int:
        """Real heavy-atom count: QC profile -> SMILES -> prepared PDBQT.

        Never returns the historical blind constant ``20`` that silently corrupted
        every SILE/LE ranking for ligands without an in-memory QC profile (P1-6.3).
        """
        if lig.qc_profile and lig.qc_profile.heavy_atoms > 0:
            return lig.qc_profile.heavy_atoms
        if lig.smiles:
            try:
                mol = Chem.MolFromSmiles(lig.smiles)
            except Exception:
                mol = None
            if mol is not None and mol.GetNumAtoms() > 0:
                return mol.GetNumHeavyAtoms()
        counted = self._count_heavy_atoms_in_pdbqt(lig.pdbqt_path)
        return counted if counted > 0 else 1

    def _conf_text(self, *, box: Box, seed_val: int, workers_val: int) -> str:
        """``conf.txt`` content (P0b-6 adds the run-level routing audit line).

        ``macrocycle_mode`` is written here so a delivered run states which
        routing policy produced it.  ``/verify``'s parser is lenient - it
        collects every ``key = value`` pair and reads only known keys with
        defaults - so the extra line stays backward compatible.

        P1-9 adds the strain tiering policy for the same reason: "which line
        rejected this molecule" must be answerable from the delivered run, not
        from whichever config happened to be in memory.  ``veto``/``penalty`` and
        the cap are written as plain scalars; the per-chemotype overrides use a
        comma list so the line stays one ``key = value`` pair.
        """
        overrides = ",".join(
            f"{name}={value:g}"
            for name, value in sorted(self.config.strain_thresholds_by_chemotype.items())
        )
        return (
            f"center_x = {box.center[0]:.3f}\n"
            f"center_y = {box.center[1]:.3f}\n"
            f"center_z = {box.center[2]:.3f}\n"
            f"size_x = {box.size[0]:.3f}\n"
            f"size_y = {box.size[1]:.3f}\n"
            f"size_z = {box.size[2]:.3f}\n"
            f"seed = {seed_val}\n"
            f"exhaustiveness = 8\n"
            f"num_modes = 9\n"
            f"energy_range = 3.0\n"
            f"cpu = {workers_val}\n"
            f"scoring = vina\n"
            # P1-10: ``exhaustiveness`` above is the Tier-3 delivery parameter
            # (what /verify T2 re-docks with), so it must stay 8.  The cheap
            # Tier-1 pass has its own depth and is recorded here explicitly -
            # otherwise a delivered run could not say how deep its own first
            # filter was, and two runs with different funnel precision would look
            # identical in the audit trail.
            f"tier1_exhaustiveness = {self._tier1_exhaustiveness()}\n"
            f"macrocycle_mode = {self._macrocycle_mode()}\n"
            f"strain_mode = {self.config.strain_mode}\n"
            f"max_strain_kcal = {self.config.max_strain_kcal:g}\n"
            f"strain_hard_cap_kcal = {float(self.config.strain_hard_cap_kcal or 0.0):g}\n"
            f"strain_thresholds_by_chemotype = {overrides}\n"
            # P1-11: the anchor semantics and the PLIP pass are part of what makes
            # two delivered runs comparable - an empty PLIP_* column must be
            # explainable from the package itself.
            f"anchor_mode = {getattr(self.config, 'anchor_mode', 'contact')}\n"
            f"anchor_typed = {','.join(getattr(self.config, 'anchor_typed', None) or [])}\n"
            f"anchor_motifs = {';'.join(getattr(self.config, 'anchor_motifs', None) or [])}\n"
            f"strain_solvent = {getattr(self.config, 'strain_solvent', 'obc2')}\n"
            f"ecr_profile = {getattr(self.config, 'ecr_profile', 'default')}\n"
            f"ecr_weights = {json.dumps(self._ecr_weights(), sort_keys=True)}\n"
            f"tcm_track = {getattr(self.config, 'tcm_track', 'dual')}\n"
            f"tcm_track_quota = {float(getattr(self.config, 'tcm_track_quota', 0.0) or 0.0):g}\n"
            f"enable_plip_tier3 = {1 if getattr(self.config, 'enable_plip_tier3', False) else 0}\n"
            f"plip_tier3_top_n = {int(getattr(self.config, 'plip_tier3_top_n', 0) or 0)}\n"
            f"gpu_id = {getattr(self.config, 'gpu_id', None) or ''}\n"
            f"flex_residues = {','.join(getattr(self.config, 'flex_residues', None) or [])}\n"
        )

    def _finalize_report(
        self,
        n_raw: int,
        n_desalt: int,
        n_dedup: int,
        n_chiral: int,
        n_prep: int,
        n_ready: int,
        n_t1_in: int,
        n_t1_out: int,
        n_t2_in: int,
        n_t2_out: int,
        n_t3_in: int,
        n_t3_out: int,
        candidates: list[ScreeningCandidateRow],
    ) -> ScreeningFunnelReport:
        """Exports funnel.csv, screening_results.csv, conf.txt, receptor.pdbqt,
        and poses/ directory, ensuring strict /verify T1~T5 compliance."""
        # Last line of defence: a captured hard abort must never be turned into
        # a report that looks like a normal (if short) completed run.
        self._raise_pending_abort()
        n_docked_success = len(candidates)
        # Funnel mass-conservation (report P1-6.1): aglycone derivatives actually
        # added to the docking pool, genuinely failed docks and funnel threshold
        # rejections are three *distinct* quantities - never a single fudge factor.
        n_aglycone_generated = max(0, len(self.ligand_dict) - n_ready)
        n_dock_failed = len(self._dock_failed_ids)
        n_docking_pool = n_ready + n_aglycone_generated
        # Molecules the run never got to (hard abort tore it down, or the caller
        # asked us to stop), plus molecules that *entered* a tier but never left
        # it because a cooperative cancel cut that tier short.  Neither is
        # "filtered by a threshold": laundering them into n_funnel_filtered is
        # exactly how a truncated run closed the T5 identity and looked complete
        # (T12-F2).  Attribution is explicit per tier - no residual guessing,
        # because a residual would relabel legitimate tier-3 QC rejections as
        # "aborted" and make a complete run look cancelled.
        truncated_ids: set[str] = set()
        for ids in self._tier_truncated.values():
            truncated_ids.update(ids)
        abandoned_ids = list(
            dict.fromkeys(list(self._abandoned_ligand_ids()) + sorted(truncated_ids))
        )
        self._aborted_ids.update(abandoned_ids)
        n_abandoned = len(abandoned_ids)
        # P0a-4: candidates the bond-length gate removed from the final table.  They
        # are a funnel elimination (QC rejection, not a docking failure) and are
        # therefore *inside* n_funnel_filtered in both modes, so the mass balance
        # still closes; n_posecheck_gated is only the audit sub-count.
        n_posecheck_gated = len(self._posecheck_gated_ids)
        # P0a-5: Stage-2 watchdog kills are a preparation loss bucket of their own.
        n_prep_timeout = int(getattr(self.prepared_lib, "n_prep_timeout", 0) or 0)
        tiered = bool(self.config.enable_tiered_funnel)
        if tiered:
            # Each tier's loss = (entered - left) - truncation - *failures that
            # happened inside this tier*.  The failure term is what keeps a failed
            # molecule from being counted both here and in n_dock_failed (t15-F1);
            # without it a perfectly normal completed run reports is_conserved=False
            # and /verify T5 FAILs.
            n_tier1_filtered = max(
                0,
                n_t1_in
                - n_t1_out
                - len(self._tier_truncated.get(1, ()))
                - self._tier_failed.get(1, 0),
            )
            n_tier2_filtered = max(
                0,
                n_t2_in
                - n_t2_out
                - len(self._tier_truncated.get(2, ()))
                - self._tier_failed.get(2, 0),
            )
            n_funnel_filtered = n_tier1_filtered + n_tier2_filtered + n_posecheck_gated
            # Guard the disjointness invariant explicitly: filtered + failed +
            # aborted + success must never exceed the pool.  A violation means a
            # molecule sits in two buckets, which is exactly the bug class this
            # area keeps producing, so say so loudly instead of shipping a report
            # that merely looks plausible.
            accounted = n_funnel_filtered + n_dock_failed + n_abandoned + n_docked_success
            if accounted > n_docking_pool:
                log.error(
                    "Funnel buckets overlap: filtered=%d + failed=%d + aborted=%d + "
                    "success=%d = %d > pool=%d",
                    n_funnel_filtered,
                    n_dock_failed,
                    n_abandoned,
                    n_docked_success,
                    accounted,
                    n_docking_pool,
                )
        else:
            # Single-tier mode performs no ratio cut-off: nothing may be reported as
            # funnel-filtered (keeps dock_failed=1 / docked_success=9 semantics) -
            # except the P0a-4 bond-length gate, which is a QC rejection and would
            # otherwise leave the mass balance one molecule short.
            n_funnel_filtered = n_posecheck_gated
            n_tier1_filtered = 0
            n_tier2_filtered = 0

        funnel_csv = self.out_dir / "funnel.csv"
        results_csv = self.out_dir / "screening_results.csv"

        # 1. Export funnel.csv & screening_results.csv
        report = ScreeningFunnelReport(
            n_raw=n_raw,
            n_aglycone_generated=n_aglycone_generated,
            n_desalt_fail=n_desalt,
            n_dedup=n_dedup,
            n_chiral_fail=n_chiral,
            n_prep_fail=n_prep,
            n_ready=n_ready,
            n_tier1_in=n_t1_in,
            n_tier1_out=n_t1_out,
            n_tier2_in=n_t2_in,
            n_tier2_out=n_t2_out,
            n_tier3_in=n_t3_in,
            n_tier3_out=n_t3_out,
            n_tier1_filtered=n_tier1_filtered,
            n_tier2_filtered=n_tier2_filtered,
            n_funnel_filtered=n_funnel_filtered,
            n_dock_failed=n_dock_failed,
            n_docked_success=n_docked_success,
            n_aborted=n_abandoned,
            n_prep_timeout=n_prep_timeout,
            n_posecheck_gated=n_posecheck_gated,
            funnel_csv_path=str(funnel_csv),
            checkpoint_path=str(self.checkpoint.path),
            results_csv_path=str(results_csv),
            candidates=candidates,
        )

        export_funnel_csv(report, funnel_csv)
        # Explicit "how many molecules were never processed" stage.  It is kept
        # *outside* the model fields on purpose: /verify T5 closes its identity
        # only over real loss buckets, so a truncated package fails T5 instead
        # of looking conserved.  This row is the caller-visible landing point
        # (docs/fixes/abort-signal-2026-11-18.md §5).
        abandoned = list(abandoned_ids)
        if abandoned:
            with open(funnel_csv, "a", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(["aborted", len(abandoned)])
            log.warning(
                "RUN TRUNCATED: %d ligand(s) were never docked (%s%s). funnel.csv records "
                "them as the 'aborted' stage; the package must not be treated as complete.",
                len(abandoned),
                ", ".join(abandoned[:5]),
                ", ..." if len(abandoned) > 5 else "",
            )
        # P1-8: dual-track ranking is computed here (not only inside the exporter)
        # so ``ScreeningFunnelReport.candidates`` carries the same Track /
        # Rank_By_Affinity / Rank_By_ECR / PAINS_Clean values the CSV shows.  The
        # exporter recomputes idempotently for callers that bypass finalize.
        assign_dual_track_ranks(candidates, self.ligand_dict)
        assign_tcm_track_ranks(candidates, self.ligand_dict, getattr(self, "_track_rep_ids", None))
        export_screening_results_csv(candidates, results_csv)

        # 2. Export conf.txt for /verify T1, T2, T4, D5
        conf_path = self.out_dir / "conf.txt"
        box = self.config.box or Box(center=(0.0, 0.0, 0.0), size=(20.0, 20.0, 20.0))
        seed_val = (
            self.config.tier2_seeds[0]
            if (self.config and self.config.tier2_seeds)
            else (self.config.tier1_seed if self.config else generate_seed())
        )
        workers_val = getattr(self, "_effective_dock_cpu", None) or self.cpu_per_job or 2
        conf_path.write_text(
            self._conf_text(box=box, seed_val=seed_val, workers_val=workers_val),
            encoding="utf-8",
        )

        # 3. Copy receptor.pdbqt into out_dir for /verify T1, D1
        rec_dest = self.out_dir / "receptor.pdbqt"
        if self.receptor_pdbqt and Path(self.receptor_pdbqt).is_file():
            try:
                if rec_dest.resolve() != Path(self.receptor_pdbqt).resolve():
                    shutil.copyfile(self.receptor_pdbqt, rec_dest)
            except (OSError, ValueError):
                pass

        # 4. Assemble poses/ directory for /verify T1, T3, D7
        poses_dir = self.out_dir / "poses"
        poses_dir.mkdir(parents=True, exist_ok=True)
        for c in candidates:
            cid = c.ligand_id
            pose_dest_pdbqt = poses_dir / f"pose_{cid}.pdbqt"
            pose_dest_sdf = poses_dir / f"pose_{cid}.sdf"

            # Locate the *real* docked out.pdbqt: candidate best_pose_path first,
            # then the documented Tier-2/Tier-1 scratch layouts, then a per-ligand
            # search (also understands Uni-Dock's "<cid>_out.pdbqt" naming).
            found_pdbqt: Path | None = None
            if c.best_pose_path:
                candidate_path = Path(c.best_pose_path)
                if candidate_path.is_file():
                    found_pdbqt = candidate_path
            if found_pdbqt is None:
                scratch_candidates: list[Path] = []
                for seed in self.config.tier2_seeds or [seed_val]:
                    scratch_candidates.append(
                        self.out_dir / "tier2" / f"dock_{cid}" / f"seed_{seed}" / "out.pdbqt"
                    )
                    scratch_candidates.append(
                        self.out_dir / "tier2" / f"dock_{cid}" / f"seed_{seed}" / f"{cid}_out.pdbqt"
                    )
                scratch_candidates.append(self.out_dir / "tier2" / f"dock_{cid}" / "out.pdbqt")
                scratch_candidates.append(self.out_dir / "tier1" / f"dock_{cid}" / "out.pdbqt")
                scratch_candidates.append(self.out_dir / "docking" / f"dock_{cid}" / "out.pdbqt")
                scratch_candidates.append(self.out_dir / f"dock_{cid}" / "out.pdbqt")
                for p in scratch_candidates:
                    if p.is_file():
                        found_pdbqt = p
                        break
            if found_pdbqt is None:
                try:
                    candidate_dirs = sorted(self.out_dir.glob(f"**/*{cid}*/"))
                except (OSError, ValueError):
                    candidate_dirs = []
                for run_dir in candidate_dirs:
                    if not run_dir.is_dir():
                        continue
                    found_pdbqt = _find_pose_file_in_dir(run_dir, cid)
                    if found_pdbqt is not None:
                        break
            if found_pdbqt is None:
                log.warning(
                    "No docked out.pdbqt found for %s; refusing to substitute the "
                    "un-docked input ligand as the delivered conformer (P0-1)",
                    cid,
                )

            if found_pdbqt is not None and found_pdbqt.is_file():
                try:
                    shutil.copyfile(found_pdbqt, pose_dest_pdbqt)
                except OSError:
                    pass
                c.best_pose_path = str(found_pdbqt)

            # Write pose_<cid>.sdf from the REAL docked coordinates.  Bond orders and
            # stereo come from the reference SMILES; the conformer itself is never
            # re-embedded (the historical "embed a fresh random conformer at the
            # coordinate origin" fallback is gone - P0-1.3).
            try:
                pose_mol = load_pose_mol(found_pdbqt) if found_pdbqt is not None else None
                lig_item = self.ligand_dict.get(cid)
                restored = restore_pose_mol_with_template(
                    pose_mol,
                    c.smiles or None,
                    reference_pose_path=(lig_item.pdbqt_path if lig_item is not None else None),
                )
                if restored is not None and restored.GetNumConformers() > 0:
                    pose_dest_sdf.write_text(Chem.MolToMolBlock(restored), encoding="utf-8")
                else:
                    log.warning("Could not write a conformer for %s (no usable pose)", cid)
            except Exception as exc:  # 降级兜底 - delivery is best effort
                log.warning("Failed to export pose SDF for %s: %s", cid, exc)

        # 5. Full-library score table (P0a-2): every docked ligand, one row each,
        #    read back from the checkpoint so the file reflects what was actually
        #    scored in this run (not only the funnel survivors above).  The
        #    checkpoint is re-read rather than passed in because the run() call
        #    may have recorded tiers after the resume snapshot was taken.
        #    ``report_all=False`` means "do not produce the artefact": the export is
        #    skipped entirely here (the stale-file cleanup already happened at the
        #    start of run()), never written and then deleted.
        checkpoint_state = self.checkpoint.load_completed()
        full_csv = self.out_dir / "full_library_scores.csv"
        report_all = bool(getattr(self.config, "report_all", True))
        export_status: dict[str, Any] = {"report_all": report_all}
        full_error: str | None = None
        if report_all:
            try:
                _, n_full_rows = export_full_library_csv(
                    checkpoint_state,
                    self.ligand_dict,
                    full_csv,
                    dock_failed_ids=self._dock_failed_ids,
                )
                export_status["full_library_scores"] = {
                    "ok": True,
                    "path": full_csv.name,
                    "rows": n_full_rows,
                    "error": None,
                }
            except Exception as exc:
                # NOT a soft failure: swallowing this used to return a "successful"
                # report while silently dropping the full-library table (98.5% of the
                # MKK4 scores).  Surface it in the report *and* on disk so the CLI can
                # exit non-zero and /verify can fail the package.
                full_error = f"{type(exc).__name__}: {exc}"
                export_status["full_library_scores"] = {
                    "ok": False,
                    "path": full_csv.name,
                    "rows": 0,
                    "error": full_error,
                }
                log.error("Could not write %s: %s", full_csv, exc)
        else:
            log.info("--no-report-all: skipping full_library_scores.csv export")
            export_status["full_library_scores"] = {
                "ok": True,
                "skipped": True,
                "path": full_csv.name,
                "rows": 0,
                "error": None,
            }

        # 5b. Chemotype-stratified retention (P0a-3): where does each chemotype
        #     disappear?  Written on every run so a zero-retention class (the MKK4
        #     "glycosides 0/100 in the Top 100" failure) is visible, not inferred.
        chemotype_csv = self.out_dir / "funnel_by_chemotype.csv"
        chem_error: str | None = None
        try:
            _, n_chem_rows = export_funnel_by_chemotype_csv(
                checkpoint_state,
                self.ligand_dict,
                chemotype_csv,
                delivered_ids={c.ligand_id for c in candidates},
                dock_failed_ids=self._dock_failed_ids,
                eliminated_by=getattr(self, "_eliminated_by", {}),
            )
            export_status["funnel_by_chemotype"] = {
                "ok": True,
                "path": chemotype_csv.name,
                "rows": n_chem_rows,
                "error": None,
            }
        except Exception as exc:
            # Advisory artefact: record it loudly, but the hard failure above is the
            # full-library table (the plan's P0a-2 requirement).
            chem_error = f"{type(exc).__name__}: {exc}"
            export_status["funnel_by_chemotype"] = {
                "ok": False,
                "path": chemotype_csv.name,
                "rows": 0,
                "error": chem_error,
            }
            log.error("Could not write %s: %s", chemotype_csv, exc)

        report.full_library_export_error = full_error
        report.chemotype_export_error = chem_error
        # Machine-readable sidecar: the report object dies with the process, so the
        # export verdict must survive for /verify and for a human re-checking a
        # delivery directory later.
        try:
            (self.out_dir / "export_status.json").write_text(
                json.dumps(export_status, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except Exception as exc:  # 降级兜底 - the report fields still carry the verdict
            log.error("Could not write export_status.json: %s", exc)

        log.info(
            "Screening report finalized: %d final candidates. Conserved: %s. Output: %s",
            len(candidates),
            report.is_conserved,
            self.out_dir,
        )
        return report
