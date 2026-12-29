"""Pose loading, PDBQT->RDKit template restoration, GNINA rescore, and anchor matching.

Extracted from :mod:`dockstudio.core.screen_runner` (P1-2 modular split).
Uses logger ``dockstudio.core.screen_runner`` for full ``caplog`` compatibility.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem

from ..engines import DockEngine
from ..engines.base import GNINA_CNN_MISSING, GNINA_RESCORE_UNAVAILABLE, marker
from ..logging import get_logger
from ..models import (
    ANCHOR_KIND_TO_INTERACTION_TYPES,
    Box,
    DockParams,
    PreparedLigand,
    parse_typed_anchor,
)
from ..prep.macrocycle import (
    decide_macrocycle_pose_restore,
    pdbqt_has_glue_atoms,
    write_closed_ring_sdf,
)

log = get_logger("core.screen_runner")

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
