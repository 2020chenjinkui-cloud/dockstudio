"""Macrocycle handling: ring-size classification, three-mode preparation, and
Meeko-native reconstruction of ``G0``/``CG0`` poses (P0b-6 core).

Why this module exists
----------------------
Meeko's default preparation *opens* every ring in its macrocycle window
(``min_ring_size=7`` .. ``max_ring_size=33``) and closes it with two pseudo atoms
typed ``G0`` (a "glue" atom) / ``CG0`` (the carbon it hangs off).  That is fine
for AutoDock Vina, which understands the pseudo types, but every downstream
consumer in this pipeline does not:

* Uni-Dock v1.2.0 writes a 0-byte output file for such a ligand;
* GNINA's PDBQT reader aborts with ``Unknown or inappropriate tag`` / ``Element
  'G'``;
* PoseBusters/RDKit see an element ``G`` and reject the pose;
* the old conformation-restore path could not match the extra pseudo atoms
  against the ligand template, silently fell back to a **2-D depiction**, and
  that coplanar structure then produced fake internal clashes and strain
  energies of hundreds to thousands of kcal/mol (see the lab evidence in
  ``lab_p0b6/``: 21/21 MKK4 macrocycle poses, PoseBusters 0/21, recomputed
  strain 463.529-5406.872 kcal/mol; the run's own stored values span
  463.529-5361.842, and Virginiamycin M1 is 1865.672 recomputed vs 1863.401
  stored - the two sources must not be mixed).

The three modes (plan v2 §三, P0b-6)
------------------------------------
``rigid``
    ``MoleculePreparation(rigid_macrocycles=True)``: rings are kept closed, so
    no ``G0``/``CG0`` atom is written and Uni-Dock / GNINA / PoseBusters can all
    read the file.  The ring conformation comes from the input 3-D structure and
    is not sampled during docking (that is the documented trade-off of a rigid
    macrocycle).
``flexible``
    Legacy Meeko default: the ring is opened into ``G0``/``CG0``.  Only Vina can
    dock the result, so **the entire screening run goes to Vina** - not just the
    macrocycles (:func:`mode_uses_vina_only`); the downstream parsers cannot read
    these poses either.
``auto-split``
    Legacy flexible preparation, but the runner keeps the user's GPU engine for
    non-macrocycles and routes macrocycles to Vina **with their own accounting**
    (:func:`engine_for_ligand`, :func:`needs_separate_accounting`).  **Routing is
    not downstream usability**: the ``G0`` atoms are still in the pose, so this
    mode only makes the macrocycles *score*, it does not make them *deliverable*.

Engine routing is decided by :func:`engine_for_ligand` and nothing else;
:func:`mode_routes_macrocycles_to_vina` only answers "does a macrocycle need
Vina" and must not be used to route the non-macrocycle population.

``DEFAULT_MACROCYCLE_MODE`` is the *legacy* default kept for existing API
callers.  The CLI/config path must pass an explicit mode (the product default is
``auto-split``); code must not rely on the API default to pick a mode.

Reconstruction only restores topology
-------------------------------------
:func:`reconstruct_pose_from_pdbqt` rebuilds a closed-bond RDKit molecule from a
docked PDBQT (including one that still carries ``G0``/``CG0``) with Meeko's
``PDBQTMolecule(..., skip_typing=True)`` + ``RDKitMolCreate.from_pdbqt_mol()``.
The docked coordinates are kept **verbatim**.  That fixes the fake-clash path
(the molecule is no longer replaced by a 2-D depiction), but it does **not**
repair a genuinely broken pose: the MKK4 ``Virginiamycin M1`` pose keeps its
19.040 Å ring bond (and ``Filipin`` its 18.674 Å one) after reconstruction, and
must be rejected by the P0a-4 bond-length gate.  Parseability and geometric
validity are separate verdicts and this module never conflates them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from meeko import MoleculePreparation, PDBQTMolecule, PDBQTWriterLegacy, RDKitMolCreate
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import linear_sum_assignment

from ..logging import get_logger
from ..models import PreparationError
from ..seeds import generate_seed

log = get_logger("prep.macrocycle")

#: A ring with at least this many atoms is a macrocycle.  Matches the MKK4
#: post-mortem ("101 ``>= 12``-membered rings") and ``screen_runner``'s
#: chemotype classifier.
MACROCYCLE_MIN_RING_SIZE = 12

MacrocycleMode = Literal["rigid", "flexible", "auto-split"]

#: The three documented ``--macrocycle-mode`` values.
MACROCYCLE_MODES: tuple[str, ...] = ("rigid", "flexible", "auto-split")

#: Default when the caller does not pass a mode.  Kept at the historical
#: (flexible) behaviour so adding this module changes nothing by itself; the
#: screening CLI/config passes an explicit mode (P0b-6).
DEFAULT_MACROCYCLE_MODE: MacrocycleMode = "flexible"

#: AutoDock atom types Meeko uses for an opened macrocycle ring.
GLUE_ATOM_TYPES: frozenset[str] = frozenset({"G0", "CG0"})

#: ``--macrocycle-mode`` value accepted for a *rigid* ring-closed preparation.
_RIGID_MODES: frozenset[str] = frozenset({"rigid"})

#: Modes whose poses still contain ``G0``/``CG0`` and therefore need the
#: macrocycle/Vina routing split.
_SPLIT_MODES: frozenset[str] = frozenset({"flexible", "auto-split"})


# ---------------------------------------------------------------------------
# Mode parsing / routing decisions
# ---------------------------------------------------------------------------


def normalize_macrocycle_mode(mode: str | None) -> str:
    """Validate ``--macrocycle-mode`` and return the canonical string.

    An unknown value is a **configuration error, not a warning**: silently
    falling back would either ship ``G0`` poses to a parser that cannot read
    them (flexible) or rigidify rings the user asked to sample (rigid), and both
    failures are invisible in the output.  So this fails closed.
    """
    if mode is None:
        return DEFAULT_MACROCYCLE_MODE
    value = str(mode).strip().lower()
    if not value:
        return DEFAULT_MACROCYCLE_MODE
    if value not in MACROCYCLE_MODES:
        raise PreparationError(
            f"未知的大环模式 {mode!r}；只接受 {' / '.join(MACROCYCLE_MODES)}。"
            "（rigid=闭环刚性大环，flexible=Meeko 默认开环仅 Vina，"
            "auto-split=非大环 GPU + 大环单独记账）"
        )
    return value


def mode_uses_rigid_preparation(mode: str | None) -> bool:
    """True when ``mode`` asks for a ring-closed macrocycle preparation."""
    return normalize_macrocycle_mode(mode) in _RIGID_MODES


def rigid_macrocycles_applies(mode: str | None, mol: Chem.Mol | None) -> bool:
    """Should ``rigid_macrocycles=True`` be passed *for this molecule*?

    Meeko's ``rigid_macrocycles`` flag is **not** scoped by ``min_ring_size``: it
    rigidifies every ring inside its 7-33 window, so passing it for a plain
    7/8/11-membered-ring ligand would silently change that ligand's PDBQT (the
    captain's boundary probe: a 7-ring goes from 12 BRANCH + ``G0`` to 0 BRANCH).
    The project defines a macrocycle as ``>= 12`` atoms, so the flag is only
    enabled when the molecule really has such a ring; everything else keeps
    Meeko's default, byte-identical output.

    ``mol is None`` (structure unavailable) means "cannot classify", and the
    conservative answer is ``False``: never rigidify a molecule we could not
    inspect.

    Known limitation, by design: a molecule that has *both* a 7-11 ring and a
    ``>= 12`` ring gets the flag for the whole molecule (Meeko offers no per-ring
    control), so its small rings are rigidified too.
    """
    if normalize_macrocycle_mode(mode) not in _RIGID_MODES:
        return False
    if mol is None:
        return False
    return is_macrocycle(mol)


def mode_routes_macrocycles_to_vina(mode: str | None) -> bool:
    """True when a **macrocycle** must be docked on Vina under ``mode``.

    This answers only "does a macrocycle need Vina", never "which engine does a
    non-macrocycle use".  ``flexible`` sends the *whole* run to Vina
    (:func:`mode_uses_vina_only`), while ``auto-split`` keeps the user's GPU
    engine for everything else (:func:`engine_for_ligand`).  Using this
    predicate to route the non-macrocycle part of a ``flexible`` run would send
    it to Uni-Dock, which is exactly what the mode is meant to avoid.
    """
    return normalize_macrocycle_mode(mode) in _SPLIT_MODES


def mode_uses_vina_only(mode: str | None) -> bool:
    """True when the **entire** screening must run on Vina (``flexible``).

    Plan v2 §三: ``flexible`` means "仅走 Vina" - the ring-opened ``G0``/``CG0``
    poses are only dockable by Vina, so no ligand (macrocycle or not) may be
    dispatched to Uni-Dock/GNINA in that mode.
    """
    return normalize_macrocycle_mode(mode) == "flexible"


def mode_splits_macrocycles(mode: str | None) -> bool:
    """True when macrocycles are docked and accounted for separately (``auto-split``)."""
    return normalize_macrocycle_mode(mode) == "auto-split"


def engine_for_ligand(
    mode: str | None,
    ligand_is_macrocycle: bool,
    primary_engine: str = "vina",
    requires_vina: bool = False,
) -> str:
    """Engine that must dock one ligand under ``mode`` (P0b-6 routing contract).

    * ``rigid``     - the ring is closed, so the user's primary engine docks
      every ligand, macrocycles included.
    * ``flexible``  - **Vina only, for every ligand**: the opened ring poses are
      not readable by Uni-Dock/GNINA, so a non-macrocycle must not be sent to
      the GPU engine either.
    * ``auto-split`` - non-macrocycles keep ``primary_engine``; macrocycles are
      routed to Vina and accounted for separately.

    ``requires_vina`` overrides the ring-size reasoning for any ligand whose
    **prepared PDBQT actually carries ``G0``/``CG0``**.  That happens in
    ``rigid`` mode too: Meeko only closes rings ``>= 12``, so a 7-11-membered
    ring keeps its pseudo atoms and can only be docked by Vina.  Callers must
    pass ``pdbqt_has_glue_atoms(ligand.pdbqt_path)`` instead of widening
    ``is_macrocycle`` - the chemotype definition stays ``>= 12``.

    Args:
        mode: ``--macrocycle-mode`` value (validated; unknown values raise).
        ligand_is_macrocycle: ``largest_ring_size(smiles) >= 12``.
        primary_engine: the engine the user selected (``unidock``/``gnina``/
            ``vina``).  Returned unchanged whenever ``mode`` does not redirect.
        requires_vina: the prepared PDBQT contains a ``G0``/``CG0`` pseudo atom,
            so only Vina can read it.

    Returns:
        The engine name the runner must use for this ligand.
    """
    value = normalize_macrocycle_mode(mode)
    if value == "flexible":
        return "vina"
    if requires_vina:
        return "vina"
    if value == "rigid":
        return primary_engine
    return "vina" if ligand_is_macrocycle else primary_engine


def needs_separate_accounting(mode: str | None, ligand_is_macrocycle: bool) -> bool:
    """True when this ligand must be booked in its own macrocycle ledger row.

    Only ``auto-split`` has two engine populations to keep apart.  ``rigid``
    docks everything on one engine, and ``flexible`` is a single Vina run, so
    neither has anything to separate.
    """
    return mode_splits_macrocycles(mode) and bool(ligand_is_macrocycle)


def routing_explanation(mode: str | None) -> str:
    """One-line, user-facing statement of what the mode does and does not fix.

    The plan explicitly requires "routing ≠ downstream usable" to be visible
    instead of implied, so the runner can print this verbatim.
    """
    value = normalize_macrocycle_mode(mode)
    if value == "rigid":
        return (
            "macrocycle-mode=rigid：大环按闭环刚性准备（rigid_macrocycles=True），"
            "PDBQT 不含 G0/CG0，Uni-Dock/GNINA/PoseBusters 均可解析；"
            "大环随用户选择的主引擎对接。环构象取自输入 3D。"
        )
    if value == "flexible":
        return (
            "macrocycle-mode=flexible：大环按 Meeko 默认开环准备，PDBQT 含 G0/CG0，"
            "整个筛选只走 Vina（不仅大环，非大环也不派发到 GPU 引擎）；"
            "GNINA/PoseBusters 仍无法直接解析这些 pose。"
        )
    return (
        "macrocycle-mode=auto-split：非大环保留用户选择的 GPU 引擎，大环单独路由 Vina "
        "并单独记账；注意路由 ≠ 下游可用——大环 pose 仍含 G0/CG0，需 Meeko 重建后才能交给 "
        "GNINA/PoseBusters，且重建只恢复拓扑、不修复断键。"
    )


# ---------------------------------------------------------------------------
# Ring-size classification
# ---------------------------------------------------------------------------


def _as_mol(smiles_or_mol: str | Chem.Mol | None) -> Chem.Mol | None:
    """Coerce a SMILES string / Mol / None into a Mol (``None`` when unusable)."""
    if smiles_or_mol is None:
        return None
    if isinstance(smiles_or_mol, Chem.Mol):
        return smiles_or_mol
    try:
        return Chem.MolFromSmiles(str(smiles_or_mol))
    except Exception:  # 降级兜底 - classification must never break a run
        return None


@dataclass(frozen=True)
class MacrocycleInfo:
    """Ring-size classification of one ligand.

    ``largest_ring_size`` is ``0`` for an unparseable/empty structure, which
    makes ``is_macrocycle`` False instead of raising: a metadata gap must not
    abort a screening run.
    """

    largest_ring_size: int
    n_macrocycle_rings: int
    is_macrocycle: bool


def macrocycle_info(smiles_or_mol: str | Chem.Mol | None) -> MacrocycleInfo:
    """Ring-size classification (``>= 12`` atoms = macrocycle)."""
    mol = _as_mol(smiles_or_mol)
    if mol is None:
        return MacrocycleInfo(largest_ring_size=0, n_macrocycle_rings=0, is_macrocycle=False)
    try:
        sizes = [len(ring) for ring in mol.GetRingInfo().AtomRings()]
    except Exception:  # 降级兜底 - ring info not initialised
        return MacrocycleInfo(largest_ring_size=0, n_macrocycle_rings=0, is_macrocycle=False)
    largest = max(sizes, default=0)
    n_macro = sum(1 for size in sizes if size >= MACROCYCLE_MIN_RING_SIZE)
    return MacrocycleInfo(
        largest_ring_size=largest,
        n_macrocycle_rings=n_macro,
        is_macrocycle=largest >= MACROCYCLE_MIN_RING_SIZE,
    )


def largest_ring_size(smiles_or_mol: str | Chem.Mol | None) -> int:
    """Size of the largest ring (``0`` when it cannot be determined)."""
    return macrocycle_info(smiles_or_mol).largest_ring_size


def is_macrocycle(smiles_or_mol: str | Chem.Mol | None) -> bool:
    """True when the molecule has a ring of ``MACROCYCLE_MIN_RING_SIZE`` or more."""
    return macrocycle_info(smiles_or_mol).is_macrocycle


# ---------------------------------------------------------------------------
# PDBQT inspection
# ---------------------------------------------------------------------------


def _record_autodock_type(raw_line: str) -> str:
    """AutoDock atom type from PDBQT columns 78-79 (empty string when absent)."""
    if len(raw_line) <= 76:
        return ""
    tail = raw_line[76:].strip()
    if not tail:
        return ""
    return tail.split()[-1].upper()


def pdbqt_glue_atom_types(text: str | None) -> list[str]:
    """Every ``G0``/``CG0`` atom type present in a PDBQT text (empty when none).

    Only the atom-type column is inspected, so a ligand *name* containing "G0"
    or a ``REMARK SMILES`` string cannot produce a false positive.
    """
    if not text:
        return []
    found: list[str] = []
    for line in text.splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        atom_type = _record_autodock_type(line)
        if atom_type in GLUE_ATOM_TYPES and atom_type not in found:
            found.append(atom_type)
    return found


def pdbqt_has_glue_atoms(text: str | None) -> bool:
    """True when the PDBQT carries a ``G0``/``CG0`` pseudo atom."""
    return bool(pdbqt_glue_atom_types(text))


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------


def molecule_preparation_for_mode(mode: str | None, mol: Chem.Mol | None) -> MoleculePreparation:
    """A :class:`MoleculePreparation` configured for ``mode`` **and** ``mol``.

    ``rigid_macrocycles=True`` is passed only when the molecule really carries a
    ``>= 12``-membered ring (:func:`rigid_macrocycles_applies`), because Meeko's
    flag rigidifies every ring in its 7-33 window and would otherwise change a
    7/8/11-membered-ring ligand that the project does not call a macrocycle.
    ``mol`` is therefore a required argument: a caller that cannot supply the
    structure must decide explicitly instead of silently rigidifying rings.

    ``flexible``/``auto-split`` always keep Meeko's default (ring opened with
    ``G0``/``CG0``).
    """
    return MoleculePreparation(rigid_macrocycles=rigid_macrocycles_applies(mode, mol))


def write_pdbqt_for_mode(mol: Chem.Mol, mode: str | None = None, name: str | None = None) -> str:
    """Prepare ``mol`` under ``mode`` and return the PDBQT text.

    Raises :class:`PreparationError` when Meeko cannot prepare or write the
    molecule.  In ``rigid`` mode a ``G0``/``CG0`` atom in the *output* is treated
    as a hard error: the whole point of the mode is that downstream parsers can
    read the file, so silently emitting a pseudo atom would recreate the bug this
    module exists to fix.
    """
    value = normalize_macrocycle_mode(mode)
    rigid = rigid_macrocycles_applies(value, mol)
    try:
        setups = molecule_preparation_for_mode(value, mol).prepare(mol)
    except PreparationError:
        raise
    except Exception as exc:  # meeko raises many unrelated types
        raise PreparationError(f"meeko failed to prepare ligand: {exc}") from exc
    if not setups:
        raise PreparationError("meeko produced no molecule setup for ligand")
    try:
        pdbqt, ok, err = PDBQTWriterLegacy.write_string(setups[0])
    except Exception as exc:  # pragma: no cover - defensive
        raise PreparationError(f"meeko PDBQT writing failed: {exc}") from exc
    if not ok or not pdbqt:
        raise PreparationError(f"meeko PDBQT writing failed: {err}")
    if rigid:
        glue = pdbqt_glue_atom_types(pdbqt)
        if glue:
            raise PreparationError(
                "rigid 大环准备仍产生伪原子 "
                f"{'/'.join(glue)}；该 PDBQT 无法被 GNINA/PoseBusters 解析"
                "（请检查 Meeko 版本或环尺寸是否超出 7–33 窗口）"
            )
    return pdbqt


# ---------------------------------------------------------------------------
# Native reconstruction of a docked PDBQT pose
# ---------------------------------------------------------------------------


def first_model_text(text: str) -> str:
    """Text of the first ``MODEL`` block of a multi-model docking result.

    ``MODEL``/``ENDMDL`` records are dropped so Meeko reads exactly one pose
    (pose #1 is the best mode).  Keeping the ``MODEL`` line makes Meeko's parser
    fail with ``'NoneType' object has no attribute 'shape'``.
    """
    if not text:
        return ""
    if "ENDMDL" in text:
        text = text.split("ENDMDL")[0]
    return "\n".join(line for line in text.splitlines() if not line.startswith("MODEL"))


#: Reason code for a pose that cannot be mapped onto the template.
TEMPLATE_MAP_FAILED = "template_mapping_failed"
TEMPLATE_MAP_NO_GEOMETRY = "reference_geometry_unavailable"
TEMPLATE_MAP_ATOM_COUNT = "heavy_atom_count_mismatch"
TEMPLATE_MAP_NOT_UNIQUE = "mapping_not_unique"


@dataclass(frozen=True)
class TemplateMapping:
    """Result of mapping a docked pose's atoms onto the ligand template.

    A GNINA ``score_only``/``minimize`` PDBQT re-orders its atoms **and** can drop
    a ring-closing bond (Virginiamycin M1: 38 heavy atoms, 39 bonds vs the
    template's 40), so neither the output indices nor the output connectivity may
    be trusted.  The coordinates, however, are the same set (captain's probe:
    38/38 atoms match with max move = 0 for ``score_only``), which is what this
    mapping uses: a permutation found from interatomic distances, refined by
    rigid alignment, never by atom number.
    """

    mol: Chem.Mol | None
    atom_map: tuple[tuple[int, int], ...]
    rmsd: float
    max_distance: float
    max_bond_length: float
    iterations: int
    reason: str | None = None
    #: ``"topology"`` (pose graph matched to the template, preferred) or
    #: ``"coordinates"`` (Hungarian + Kabsch fallback).  Recorded so an audit can
    #: tell a topology-backed restoration from a purely geometric one.
    method: str = ""

    @property
    def ok(self) -> bool:
        return self.mol is not None and self.reason is None


def _heavy_indices_and_coords(mol: Chem.Mol) -> tuple[list[int], np.ndarray]:
    """Heavy-atom indices and their coordinates (first conformer)."""
    conformer = mol.GetConformer()
    indices = [i for i in range(mol.GetNumAtoms()) if mol.GetAtomWithIdx(i).GetAtomicNum() > 1]
    coords = np.array(
        [
            [
                conformer.GetAtomPosition(i).x,
                conformer.GetAtomPosition(i).y,
                conformer.GetAtomPosition(i).z,
            ]
            for i in indices
        ],
        dtype=float,
    )
    return indices, coords


def _kabsch(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigid transform ``(R, t)`` mapping ``source`` onto ``target``."""
    source_centroid = source.mean(axis=0)
    target_centroid = target.mean(axis=0)
    covariance = (source - source_centroid).T @ (target - target_centroid)
    u, _, vt = np.linalg.svd(covariance)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    translation = target_centroid - rotation @ source_centroid
    return rotation, translation


def _template_with_reference_geometry(
    reference_smiles: str, reference_pose_path: Path | str | None
) -> Chem.Mol | None:
    """Template molecule carrying a 3-D conformer for coordinate mapping.

    The geometry donor is the ligand's own prepared structure (same molecule, so
    the correspondence is meaningful).  Without one the template is embedded,
    which is only useful for a pose that happens to share that conformer.
    """
    template = Chem.MolFromSmiles(reference_smiles)
    if template is None:
        return None
    if reference_pose_path is not None:
        try:
            text = Path(reference_pose_path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        reference = reconstruct_pose_from_pdbqt(text).mol if text else None
        if reference is not None and reference.GetNumConformers() > 0:
            reference_heavy = Chem.RemoveHs(reference)
            match = reference_heavy.GetSubstructMatch(_generic_query(template))
            if len(match) == template.GetNumAtoms():
                conformer = Chem.Conformer(template.GetNumAtoms())
                source = reference_heavy.GetConformer()
                for template_idx, reference_idx in enumerate(match):
                    conformer.SetAtomPosition(template_idx, source.GetAtomPosition(reference_idx))
                conformer.Set3D(True)
                mapped = Chem.Mol(template)
                mapped.RemoveAllConformers()
                mapped.AddConformer(conformer, assignId=True)
                return mapped
    try:
        embedded = Chem.AddHs(template)
        if AllChem.EmbedMolecule(embedded, randomSeed=generate_seed()) == 0:
            return Chem.RemoveHs(embedded)
    except Exception:  # 降级兜底 - mapping will simply fail below
        pass
    return None


def _generic_query(mol: Chem.Mol) -> Chem.Mol:
    """Bond-order-agnostic query copy (mirrors screen_runner's helper)."""
    try:
        params = Chem.AdjustQueryParameters()
        params.makeBondsGeneric = True
        params.makeAtomsGeneric = False
        params.adjustDegree = False
        return Chem.AdjustQueryProperties(mol, params)
    except Exception:
        return mol


def restore_with_template_connectivity(
    pose_mol: Chem.Mol | None,
    reference_smiles: str | None,
    reference_pose_path: Path | str | None = None,
    *,
    max_distance: float = 1.0,
    max_iterations: int = 3,
) -> TemplateMapping:
    """Rebuild a pose on the **template's** bonds using a coordinate mapping.

    This is the path for a GNINA (or any engine) output whose connectivity cannot
    be trusted: the atoms are matched to the template by coordinates (Hungarian
    assignment + Kabsch refinement, never by output index or output bonds), the
    template's bonds are then written onto the pose's coordinates.

    The point is that the delivered molecule carries the template's ring-closing
    bond, so a 19.040 Å break is *measurable* and the P0a-4 gate can reject it -
    an output that silently dropped that bond would otherwise look clean.

    Returns :class:`TemplateMapping`; on any failure ``mol is None`` and
    ``reason`` says why (the caller decides error/warn).
    """
    if pose_mol is None or pose_mol.GetNumConformers() == 0:
        return TemplateMapping(None, (), 0.0, 0.0, 0.0, 0, TEMPLATE_MAP_FAILED)
    if not reference_smiles:
        return TemplateMapping(None, (), 0.0, 0.0, 0.0, 0, TEMPLATE_MAP_NO_GEOMETRY)

    template = _template_with_reference_geometry(reference_smiles, reference_pose_path)
    if template is None or template.GetNumConformers() == 0:
        return TemplateMapping(None, (), 0.0, 0.0, 0.0, 0, TEMPLATE_MAP_NO_GEOMETRY)

    pose_heavy_idx, pose_coords = _heavy_indices_and_coords(pose_mol)
    template_idx, template_coords = _heavy_indices_and_coords(template)
    if len(pose_heavy_idx) != len(template_idx):
        return TemplateMapping(
            None,
            (),
            0.0,
            0.0,
            0.0,
            0,
            f"{TEMPLATE_MAP_ATOM_COUNT}: pose {len(pose_heavy_idx)} vs template "
            f"{len(template_idx)}",
        )

    # 1) Topology-backed mapping: the pose's own bond graph is used only as a
    #    *query* against the template (generic bonds, degree not enforced), so a
    #    GNINA output that dropped one ring bond still matches the full template.
    #    Output bonds never define the result - the template's do.
    mapping: np.ndarray | None = None
    method = "topology"
    # The pose comes from an untrusted engine output: OpenBabel/RDKit may leave
    # impossible valences (GNINA 04feed6a: "Explicit valence for atom #14 N, 4"),
    # so every step here is guarded and a failure just falls through to the
    # coordinate mapping.  An exception must never escape this function.
    try:
        pose_heavy = Chem.RemoveHs(pose_mol, sanitize=False)
        match = template.GetSubstructMatch(_generic_query(pose_heavy))
    except Exception as exc:
        log.debug("topology mapping unavailable for this pose (%s); using coordinates", exc)
        match = ()
        pose_heavy = None
    if pose_heavy is not None and len(match) == template.GetNumAtoms() == pose_heavy.GetNumAtoms():
        # ``match`` maps query (pose) atom order -> template atom order.
        mapping = np.asarray(match, dtype=int)
        if len(set(mapping.tolist())) != len(mapping):
            mapping = None

    # 2) Coordinate fallback: Hungarian assignment + Kabsch refinement, used only
    #    when the pose graph cannot be trusted (extra/wrong bonds).
    iterations = 0
    if mapping is None:
        method = "coordinates"
        working = pose_coords.copy()
        assignment: np.ndarray | None = None
        for iterations in range(1, max_iterations + 1):
            cost = np.linalg.norm(working[:, None, :] - template_coords[None, :, :], axis=2)
            rows, cols = linear_sum_assignment(cost)
            new_assignment = cols[np.argsort(rows)]
            rotation, translation = _kabsch(working, template_coords[new_assignment])
            working = (rotation @ working.T).T + translation
            if assignment is not None and np.array_equal(new_assignment, assignment):
                assignment = new_assignment
                break
            assignment = new_assignment
        if assignment is None or len(set(assignment.tolist())) != len(assignment):
            return TemplateMapping(None, (), 0.0, 0.0, 0.0, iterations, TEMPLATE_MAP_NOT_UNIQUE)
        mapping = assignment
        aligned = working
        distances = np.linalg.norm(aligned - template_coords[mapping], axis=1)
        max_distance_measured = float(distances.max())
        rmsd = float(np.sqrt((distances**2).mean()))
        if max_distance_measured > max_distance:
            return TemplateMapping(
                None,
                (),
                rmsd,
                max_distance_measured,
                0.0,
                iterations,
                f"{TEMPLATE_MAP_FAILED}: 最大映射距离 {max_distance_measured:.2f} Å "
                f"> {max_distance:.2f} Å",
            )
    else:
        # Report the geometry of a topology-backed mapping without rejecting it:
        # a genuinely broken pose is *expected* to have a large RMSD, and hiding
        # that behind a mapping failure is exactly the bug this guards against.
        rotation, translation = _kabsch(pose_coords, template_coords[mapping])
        aligned = (rotation @ pose_coords.T).T + translation
        distances = np.linalg.norm(aligned - template_coords[mapping], axis=1)
        max_distance_measured = float(distances.max())
        rmsd = float(np.sqrt((distances**2).mean()))

    # Build the template with the *pose* coordinates, in template atom order.
    mol = Chem.Mol(template)
    mol.RemoveAllConformers()
    conformer = Chem.Conformer(mol.GetNumAtoms())
    pose_conformer = pose_mol.GetConformer()
    for pose_pos, template_pos in enumerate(mapping):
        conformer.SetAtomPosition(
            template_idx[template_pos], pose_conformer.GetAtomPosition(pose_heavy_idx[pose_pos])
        )
    conformer.Set3D(True)
    mol.AddConformer(conformer, assignId=True)
    try:
        mol = Chem.AddHs(mol, addCoords=True)
    except Exception:  # pragma: no cover - defensive
        pass
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    distance, _ = max_heavy_bond_length(mol)
    atom_map = tuple(
        (template_idx[template_pos], pose_heavy_idx[pose_pos])
        for pose_pos, template_pos in enumerate(mapping)
    )
    return TemplateMapping(
        mol=mol,
        atom_map=atom_map,
        rmsd=rmsd,
        max_distance=max_distance_measured,
        max_bond_length=distance,
        iterations=iterations,
        method=method,
    )


def write_closed_ring_sdf(mol: Chem.Mol, path: Path | str) -> Path:
    """Write a reconstructed pose as a GNINA-readable, closed-ring SDF.

    Why SDF and not PDBQT (P0b-6 / t7 GNINA rescore):

    * GNINA dispatches its ligand parser on the **file extension**, and
      ``VinaEngine._stage_ligand`` mirrors the input suffix
      (``SUPPORTED_LIGAND_SUFFIXES`` contains ``.sdf``), so an ``.sdf`` written
      from the reconstructed molecule reaches GNINA as ``ligand.sdf`` instead of
      being renamed to ``ligand.pdbqt`` and dying on ``Element 'G'``;
    * re-preparing a pose whose ring bond is 19 Å long (Virginiamycin M1) would
      either fail inside Meeko or write a bond Meeko considers impossible, while
      an SDF carries the docked coordinates verbatim.

    The caller owns the file name; keep the ``.sdf`` suffix so the staging rule
    keeps working.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(Chem.MolToMolBlock(mol), encoding="utf-8")
    return target


def write_gnina_pose_ligand(reconstruction: PoseReconstruction, path: Path | str) -> Path | None:
    """Convenience wrapper: reconstructed pose -> GNINA ligand path (``None`` if unparsed).

    Returns ``None`` rather than raising so a caller can fall back to its own
    degradation marker (GNINA must never be handed a file it cannot parse).
    """
    if not reconstruction.parsed or reconstruction.mol is None:
        return None
    return write_closed_ring_sdf(reconstruction.mol, path)


#: Machine-readable reason codes for :func:`decide_macrocycle_pose_restore`.
POSE_RESTORE_OK = "ok"
POSE_RESTORE_UNPARSEABLE = "reconstruction_failed"
POSE_RESTORE_TOPOLOGY_MISMATCH = "topology_mismatch"


@dataclass(frozen=True)
class PoseRestoreDecision:
    """Fail-closed verdict for restoring a ``G0``/``CG0`` pose (P0b-6).

    A macrocycle pose has exactly one acceptable outcome: a parseable
    reconstruction whose topology matches the ligand template.  Everything else
    is **unmeasurable**, and an unmeasurable pose must not be replaced by a 2-D
    template depiction - that fallback is what produced the 463.529-5406.872
    kcal/mol fake-clash numbers in the first place.
    """

    mol: Chem.Mol | None
    measurable: bool
    coords_are_real: bool
    topology_matches: bool | None
    reason: str
    alert: str | None
    reconstruction: PoseReconstruction

    @property
    def ok(self) -> bool:
        return self.measurable


def decide_macrocycle_pose_restore(
    pdbqt_text: str | None,
    reference_smiles: str | None,
    ligand_id: str = "",
) -> PoseRestoreDecision:
    """Decide what a ``G0``/``CG0`` pose may be used for (hard rule 1 of t7).

    Contract:
      * reconstruction parsed **and** ``topology_matches is not False`` -> usable,
        real docked coordinates, the caller may run geometry/strain QC;
      * reconstruction failed, or the rebuilt topology contradicts the template
        -> **unmeasurable**: no 2-D fallback, no strain number, no geometry
        verdict.  The caller must fail closed (block under
        ``posecheck_gate="error"``, alert under ``"warn"``) and record
        ``reason``/``alert`` on the candidate or in the elimination detail.

    ``topology_matches is None`` (no reference SMILES supplied) is treated as
    acceptable *for geometry only*: the coordinates are real, so the bond-length
    gate still applies; the caller cannot claim bond-order fidelity.
    """
    recon = reconstruct_pose_from_pdbqt(pdbqt_text, reference_smiles)
    label = f" {ligand_id}" if ligand_id else ""
    if not recon.parsed:
        return PoseRestoreDecision(
            mol=None,
            measurable=False,
            coords_are_real=False,
            topology_matches=None,
            reason=POSE_RESTORE_UNPARSEABLE,
            alert=(
                f"MACROCYCLE_RECONSTRUCTION_FAILED{label}: 大环 pose 无法用 Meeko 闭环重建"
                f"（{recon.error or 'unknown error'}）；按姿态不可测量处理，不得回退 2D 模板坐标"
            ),
            reconstruction=recon,
        )
    if recon.topology_matches is False:
        return PoseRestoreDecision(
            mol=None,
            measurable=False,
            coords_are_real=False,
            topology_matches=False,
            reason=POSE_RESTORE_TOPOLOGY_MISMATCH,
            alert=(
                f"MACROCYCLE_TOPOLOGY_MISMATCH{label}: 重建拓扑与配体模板不一致；"
                "坐标不属于该模板，不得用于键级还原/张力/几何判定"
            ),
            reconstruction=recon,
        )
    return PoseRestoreDecision(
        mol=recon.mol,
        measurable=True,
        coords_are_real=True,
        topology_matches=recon.topology_matches,
        reason=POSE_RESTORE_OK,
        alert=None,
        reconstruction=recon,
    )


def routing_audit_fields(
    mode: str | None,
    ligand_is_macrocycle: bool,
    primary_engine: str = "vina",
    requires_vina: bool = False,
) -> dict[str, object]:
    """Auditable routing fields to persist per ligand (hard rule 3 of t7).

    ``auto-split`` books macrocycles separately, and that accounting has to
    survive in a **persistent** artifact (checkpoint record, run manifest or the
    conf file) - not only in the log or ``eliminated.jsonl``.  These keys are
    the minimum set that makes a delivered row explainable after the fact:
    which mode ran, which engine actually docked it, whether it is a
    macrocycle, and whether it carried its own ledger row.
    """
    value = normalize_macrocycle_mode(mode)
    return {
        "macrocycle_mode": value,
        "routed_engine": engine_for_ligand(
            value, ligand_is_macrocycle, primary_engine, requires_vina
        ),
        "is_macrocycle": bool(ligand_is_macrocycle),
        # A 7-11-membered ring is not a macrocycle by the project definition but
        # still carries G0/CG0 under Meeko's default preparation, so it must be
        # routed to Vina without being reclassified.
        "requires_vina": bool(requires_vina),
        "separate_macrocycle_accounting": needs_separate_accounting(value, ligand_is_macrocycle),
    }


def max_heavy_bond_length(mol: Chem.Mol) -> tuple[float, tuple[int, int] | None]:
    """Longest heavy-atom bond ``(distance, (i, j))`` in the first conformer.

    A *measurement*, not a gate: the gate is P0a-4's
    ``posecheck._check_bond_lengths`` (1.9 Å ceiling) reached through
    ``ScreeningRunner._pose_geometry_qc``.  This helper exists so evidence and
    tests can name the exact atom pair and distance (e.g. the 19.040 Å
    Virginiamycin M1 ring bond).
    """
    if mol is None or mol.GetNumConformers() == 0:
        return 0.0, None
    conformer = mol.GetConformer()
    worst = 0.0
    worst_pair: tuple[int, int] | None = None
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if mol.GetAtomWithIdx(i).GetAtomicNum() <= 1 or mol.GetAtomWithIdx(j).GetAtomicNum() <= 1:
            continue
        pi = conformer.GetAtomPosition(i)
        pj = conformer.GetAtomPosition(j)
        distance = ((pi.x - pj.x) ** 2 + (pi.y - pj.y) ** 2 + (pi.z - pj.z) ** 2) ** 0.5
        if distance > worst:
            worst = distance
            worst_pair = (i, j)
    return worst, worst_pair


def canonical_smiles_no_h(mol: Chem.Mol | None) -> str:
    """Canonical heavy-atom SMILES (``""`` when it cannot be computed)."""
    if mol is None:
        return ""
    try:
        return Chem.MolToSmiles(Chem.RemoveHs(mol))
    except Exception:  # 降级兜底 - topology comparison is best effort
        return ""


@dataclass(frozen=True)
class PoseReconstruction:
    """Outcome of reconstructing one docked PDBQT pose.

    Two verdicts are kept apart on purpose:

    * ``mol is not None`` - the PDBQT was **parseable** and a closed-bond
      molecule was rebuilt (``topology_matches`` says whether it agrees with the
      ligand template).
    * ``coords_are_real`` - the conformer holds the **docked** coordinates, so
      strain/geometry numbers are physically meaningful.

    ``max_heavy_bond`` is reported so a caller can log a broken pose, but the
    *decision* to reject belongs to the P0a-4 bond-length gate.
    """

    mol: Chem.Mol | None
    coords_are_real: bool
    topology_matches: bool | None
    had_glue_atoms: bool
    glue_atom_types: tuple[str, ...]
    n_conformers: int
    max_heavy_bond: float
    max_heavy_bond_atoms: tuple[int, int] | None
    error: str | None = None

    @property
    def parsed(self) -> bool:
        """The PDBQT was readable and produced a molecule."""
        return self.mol is not None and self.error is None


def reconstruct_pose_from_pdbqt(
    pdbqt_text: str | None,
    reference_smiles: str | None = None,
) -> PoseReconstruction:
    """Rebuild a closed-bond molecule (real docked coordinates) from a PDBQT pose.

    Uses Meeko's ``PDBQTMolecule(skip_typing=True)`` + ``RDKitMolCreate`` - the
    same route the MKK4 post-mortem used by hand - which understands ``G0``/
    ``CG0`` pseudo atoms, closes the opened ring and keeps every coordinate.

    Args:
        pdbqt_text: PDBQT text of a docked pose (multi-model accepted; pose #1
            is used).
        reference_smiles: Optional ligand-template SMILES.  When given, the
            reconstructed topology is compared against it and
            ``topology_matches`` reports the verdict.  A mismatch means the
            coordinates do not belong to the template, so callers must not use
            them for strain or bond-order restoration.

    Returns:
        :class:`PoseReconstruction`.  Failures are reported, never raised: the
        caller decides whether an unreadable pose is a failed dock.
    """
    if not pdbqt_text or not pdbqt_text.strip():
        return PoseReconstruction(
            mol=None,
            coords_are_real=False,
            topology_matches=None,
            had_glue_atoms=False,
            glue_atom_types=(),
            n_conformers=0,
            max_heavy_bond=0.0,
            max_heavy_bond_atoms=None,
            error="empty PDBQT text",
        )

    glue = tuple(pdbqt_glue_atom_types(pdbqt_text))
    single = first_model_text(pdbqt_text)
    try:
        pdbqt_mol = PDBQTMolecule(single, skip_typing=True)
        created = RDKitMolCreate.from_pdbqt_mol(pdbqt_mol)
    except Exception as exc:
        log.warning("Meeko native reconstruction failed: %s", exc)
        return PoseReconstruction(
            mol=None,
            coords_are_real=False,
            topology_matches=None,
            had_glue_atoms=bool(glue),
            glue_atom_types=glue,
            n_conformers=0,
            max_heavy_bond=0.0,
            max_heavy_bond_atoms=None,
            error=f"{type(exc).__name__}: {exc}",
        )

    mol = created[0] if created else None
    if mol is None or mol.GetNumConformers() == 0:
        return PoseReconstruction(
            mol=None,
            coords_are_real=False,
            topology_matches=None,
            had_glue_atoms=bool(glue),
            glue_atom_types=glue,
            n_conformers=0,
            max_heavy_bond=0.0,
            max_heavy_bond_atoms=None,
            error="RDKitMolCreate produced no molecule with a conformer",
        )

    topology_matches: bool | None = None
    if reference_smiles:
        template = canonical_smiles_no_h(_as_mol(reference_smiles))
        rebuilt = canonical_smiles_no_h(mol)
        if template and rebuilt:
            topology_matches = template == rebuilt
            if not topology_matches:
                log.warning(
                    "Meeko reconstruction topology differs from the ligand template "
                    "(rebuilt=%s template=%s)",
                    rebuilt[:80],
                    template[:80],
                )

    distance, pair = max_heavy_bond_length(mol)
    return PoseReconstruction(
        mol=mol,
        coords_are_real=True,
        topology_matches=topology_matches,
        had_glue_atoms=bool(glue),
        glue_atom_types=glue,
        n_conformers=mol.GetNumConformers(),
        max_heavy_bond=distance,
        max_heavy_bond_atoms=pair,
    )
