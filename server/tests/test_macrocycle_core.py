"""P0b-6 core regressions: macrocycle ring classification, rigid/flexible/auto-split
preparation, and Meeko-native reconstruction of ``G0``/``CG0`` docked poses.

The two verdicts this file keeps apart on purpose:

* **parseable** - the PDBQT/pose can be read at all (no ``Element 'G'``);
* **geometrically valid** - every heavy-atom bond is physically plausible
  (P0a-4's 1.9 Å gate).

Meeko reconstruction only restores *topology*; it does not repair a genuinely
broken pose.  The MKK4 Virginiamycin M1 pose keeps its 19.040 Å ring bond after
reconstruction and must be rejected by the bond-length gate - never reported as
"fixed" by the reconstruction itself.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from dockstudio.analysis.posecheck import check_pose
from dockstudio.engines.base import SUPPORTED_LIGAND_SUFFIXES
from dockstudio.engines.gnina import GninaEngine
from dockstudio.engines.vina import VinaEngine
from dockstudio.models import PreparationError
from dockstudio.prep.macrocycle import (
    DEFAULT_MACROCYCLE_MODE,
    MACROCYCLE_MIN_RING_SIZE,
    MACROCYCLE_MODES,
    POSE_RESTORE_OK,
    POSE_RESTORE_TOPOLOGY_MISMATCH,
    POSE_RESTORE_UNPARSEABLE,
    decide_macrocycle_pose_restore,
    engine_for_ligand,
    first_model_text,
    is_macrocycle,
    largest_ring_size,
    macrocycle_info,
    mode_routes_macrocycles_to_vina,
    mode_splits_macrocycles,
    mode_uses_rigid_preparation,
    mode_uses_vina_only,
    needs_separate_accounting,
    normalize_macrocycle_mode,
    pdbqt_glue_atom_types,
    pdbqt_has_glue_atoms,
    reconstruct_pose_from_pdbqt,
    restore_with_template_connectivity,
    rigid_macrocycles_applies,
    routing_audit_fields,
    routing_explanation,
    write_closed_ring_sdf,
    write_gnina_pose_ligand,
    write_pdbqt_for_mode,
)

#: The real MKK4 run that exposed the bug (21 ``>= 12``-membered macrocycles).
MKK4_MACROCYCLE_RUN = Path(
    os.environ.get(
        "DOCKSTUDIO_MKK4_MACROCYCLE_RUN",
        "/Users/kui/Documents/虚拟筛选/mkk4/results/mkk4_8yp5_nblv1005_macrocycles_20261129",
    )
)

#: Virginiamycin M1 - the pose with the 19.040 Å ring bond.
VIRGINIAMYCIN_SMILES = (
    "CC1=C\\[C@@H](O)CC(=O)Cc2nc(co2)C(=O)N2CCC=C2C(=O)O[C@H](C(C)C)[C@H](C)/C=C/C(=O)NC\\C=C\\1"
)


def _embedded(smiles: str, seed: int = 42) -> Chem.Mol:
    """A deterministic 3-D molecule with explicit hydrogens."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
    return mol


@pytest.fixture(scope="module")
def cyclododecane_pdbqt() -> dict[str, str]:
    """12-membered ring prepared under every mode (the cheapest macrocycle)."""
    mol = _embedded("C1CCCCCCCCCCC1")
    assert is_macrocycle(mol)
    return {mode: write_pdbqt_for_mode(mol, mode, "cyclododecane") for mode in MACROCYCLE_MODES}


@pytest.fixture(scope="module")
def virginiamycin_pdbqts() -> dict[str, str]:
    mol = _embedded(VIRGINIAMYCIN_SMILES)
    return {mode: write_pdbqt_for_mode(mol, mode, "virginiamycin_m1") for mode in MACROCYCLE_MODES}


# ---------------------------------------------------------------------------
# Mode parsing / routing contract
# ---------------------------------------------------------------------------


def test_mode_parsing_accepts_the_three_documented_values() -> None:
    assert normalize_macrocycle_mode("rigid") == "rigid"
    assert normalize_macrocycle_mode(" FLEXIBLE ") == "flexible"
    assert normalize_macrocycle_mode("auto-split") == "auto-split"
    # No explicit mode keeps the historical behaviour: adding this module must
    # not change any existing caller.
    assert DEFAULT_MACROCYCLE_MODE == "flexible"
    assert normalize_macrocycle_mode(None) == DEFAULT_MACROCYCLE_MODE
    assert normalize_macrocycle_mode("") == DEFAULT_MACROCYCLE_MODE


def test_unknown_mode_fails_closed() -> None:
    """An unknown mode must raise, never silently pick rigid or flexible."""
    with pytest.raises(PreparationError) as excinfo:
        normalize_macrocycle_mode("semi-rigid")
    message = str(excinfo.value)
    assert "rigid" in message and "flexible" in message and "auto-split" in message


def test_rigid_needs_no_gpu_split_but_flexible_and_auto_split_do() -> None:
    assert mode_uses_rigid_preparation("rigid") is True
    assert mode_uses_rigid_preparation("flexible") is False
    assert mode_uses_rigid_preparation("auto-split") is False
    # rigid closes the ring, so the same GPU engine can dock it.
    assert mode_routes_macrocycles_to_vina("rigid") is False
    assert mode_routes_macrocycles_to_vina("flexible") is True
    assert mode_routes_macrocycles_to_vina("auto-split") is True


def test_flexible_is_a_vina_only_run_not_just_macrocycle_routing() -> None:
    """``flexible`` = the whole screening on Vina (plan v2 §三 "仅走 Vina")."""
    assert mode_uses_vina_only("flexible") is True
    assert mode_uses_vina_only("auto-split") is False
    assert mode_uses_vina_only("rigid") is False
    # Only auto-split has two engine populations to keep apart.
    assert mode_splits_macrocycles("auto-split") is True
    assert mode_splits_macrocycles("flexible") is False
    assert mode_splits_macrocycles("rigid") is False


@pytest.mark.parametrize("primary", ["unidock", "gnina", "vina"])
def test_engine_routing_for_the_three_modes(primary: str) -> None:
    """Per-ligand engine decision, including the non-macrocycle halves.

    The regression this pins: a ``flexible`` run must **not** dispatch its
    non-macrocycle ligands to Uni-Dock - ``mode_routes_macrocycles_to_vina``
    answers only the macrocycle question and cannot be used for this.
    """
    # rigid: the user's engine docks everything (ring is closed).
    assert engine_for_ligand("rigid", ligand_is_macrocycle=True, primary_engine=primary) == primary
    assert engine_for_ligand("rigid", ligand_is_macrocycle=False, primary_engine=primary) == primary
    # flexible: Vina only, macrocycle AND non-macrocycle.
    assert (
        engine_for_ligand("flexible", ligand_is_macrocycle=True, primary_engine=primary) == "vina"
    )
    assert (
        engine_for_ligand("flexible", ligand_is_macrocycle=False, primary_engine=primary) == "vina"
    ), "flexible must not send a non-macrocycle to the GPU engine"
    # auto-split: only macrocycles are redirected.
    assert (
        engine_for_ligand("auto-split", ligand_is_macrocycle=True, primary_engine=primary) == "vina"
    )
    assert (
        engine_for_ligand("auto-split", ligand_is_macrocycle=False, primary_engine=primary)
        == primary
    )
    # requires_vina (actual G0/CG0 in the prepared PDBQT) overrides everything
    # except the flexible rule, which is already Vina-only.
    assert (
        engine_for_ligand(
            "auto-split", ligand_is_macrocycle=False, primary_engine=primary, requires_vina=True
        )
        == "vina"
    )
    assert (
        engine_for_ligand(
            "rigid", ligand_is_macrocycle=False, primary_engine=primary, requires_vina=True
        )
        == "vina"
    )
    assert (
        engine_for_ligand(
            "flexible", ligand_is_macrocycle=True, primary_engine=primary, requires_vina=False
        )
        == "vina"
    )


def test_separate_macrocycle_accounting_is_auto_split_only() -> None:
    assert needs_separate_accounting("auto-split", True) is True
    assert needs_separate_accounting("auto-split", False) is False
    # rigid and flexible are single-engine runs: nothing to separate.
    assert needs_separate_accounting("rigid", True) is False
    assert needs_separate_accounting("flexible", True) is False


def test_routing_helpers_fail_closed_on_an_unknown_mode() -> None:
    for call in (
        lambda: engine_for_ligand("semi-rigid", True),
        lambda: mode_uses_vina_only("semi-rigid"),
        lambda: mode_splits_macrocycles("semi-rigid"),
        lambda: needs_separate_accounting("semi-rigid", True),
    ):
        with pytest.raises(PreparationError):
            call()


def test_routing_explanation_states_that_routing_is_not_downstream_usable() -> None:
    """The plan requires this distinction to be explicit, not implied."""
    auto_split = routing_explanation("auto-split")
    assert "路由 ≠ 下游可用" in auto_split
    assert "G0" in auto_split
    assert "rigid" in routing_explanation("rigid")
    assert "Vina" in routing_explanation("flexible")


# ---------------------------------------------------------------------------
# Ring-size classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("smiles", "largest", "expected"),
    [
        ("C1CCCCCCCCCCC1", 12, True),  # cyclododecane == the documented threshold
        ("C1CCCCCCCCCC1", 11, False),  # 11-membered: still a plain ring
        ("c1ccccc1", 6, False),
        ("C1CCCCCCCCCCCCC1", 14, True),
    ],
)
def test_ring_size_classification(smiles: str, largest: int, expected: bool) -> None:
    info = macrocycle_info(smiles)
    assert info.largest_ring_size == largest
    assert info.is_macrocycle is expected
    assert info.n_macrocycle_rings == (1 if expected else 0)
    assert MACROCYCLE_MIN_RING_SIZE == 12


def test_classification_never_raises_on_garbage() -> None:
    for bad in (None, "", "not-a-smiles", "C1CC"):
        info = macrocycle_info(bad)
        assert info.is_macrocycle is False
        assert info.largest_ring_size == 0
        assert largest_ring_size(bad) == 0


# ---------------------------------------------------------------------------
# Preparation: rigid closes the ring, flexible keeps the pseudo atoms
# ---------------------------------------------------------------------------


def test_rigid_preparation_has_no_glue_atoms_and_no_ring_branch(
    cyclododecane_pdbqt: dict[str, str],
) -> None:
    """Acceptance: a rigid macrocycle PDBQT contains no ``G0``/``CG0``/``BRANCH``.

    Cyclododecane has no exocyclic rotatable bond, so a closed ring is a single
    ROOT and every BRANCH line in the flexible output exists only because Meeko
    opened the ring.
    """
    rigid = cyclododecane_pdbqt["rigid"]
    assert pdbqt_glue_atom_types(rigid) == []
    assert "BRANCH" not in rigid
    assert "ROOT" in rigid and "TORSDOF" in rigid

    flexible = cyclododecane_pdbqt["flexible"]
    assert pdbqt_glue_atom_types(flexible) == ["CG0", "G0"]
    assert flexible.count("BRANCH") > 0


def test_flexible_and_auto_split_keep_the_legacy_ring_opening(
    cyclododecane_pdbqt: dict[str, str],
) -> None:
    """Both non-rigid modes must still produce the G0 pose (legacy preserved)."""
    for mode in ("flexible", "auto-split"):
        assert pdbqt_has_glue_atoms(cyclododecane_pdbqt[mode]) is True


def test_rigid_preparation_keeps_non_macrocycle_ligands_byte_identical(
    indinavir_smiles: str,
) -> None:
    """A molecule with no ``>= 12`` ring must not change under ``rigid``.

    This is the "非大环默认行为不变" half of the contract: ``rigid_macrocycles``
    may only alter rings inside Meeko's 7-33 window, so a plain drug-like
    molecule must produce the exact same PDBQT as the historical preparation.
    """
    mol = _embedded(indinavir_smiles)
    assert is_macrocycle(mol) is False
    rigid = write_pdbqt_for_mode(mol, "rigid", "indinavir")
    flexible = write_pdbqt_for_mode(mol, "flexible", "indinavir")
    assert rigid == flexible


@pytest.mark.parametrize(
    ("label", "smiles", "ring_size"),
    [
        ("cycloheptane", "C1CCCCCC1", 7),
        ("cyclooctane", "C1CCCCCCC1", 8),
        ("cycloundecane", "C1CCCCCCCCCC1", 11),
    ],
)
def test_rigid_mode_does_not_touch_7_to_11_membered_rings(
    label: str, smiles: str, ring_size: int
) -> None:
    """Boundary probe: 7-11 rings must keep Meeko's default output byte-for-byte.

    ``MoleculePreparation(rigid_macrocycles=True)`` is *not* scoped by
    ``min_ring_size``: it rigidifies every ring in Meeko's 7-33 window.  Passing
    it for a ligand the project does not call a macrocycle (``< 12``) would
    silently change that ligand's search space - a 7-ring loses its 12 BRANCH
    torsions and its ``G0`` pose.  :func:`rigid_macrocycles_applies` therefore
    gates the flag on a real ``>= 12`` ring.
    """
    mol = _embedded(smiles)
    info = macrocycle_info(mol)
    assert info.largest_ring_size == ring_size
    assert info.is_macrocycle is False, f"{label} must not be classified as a macrocycle"

    rigid = write_pdbqt_for_mode(mol, "rigid", label)
    flexible = write_pdbqt_for_mode(mol, "flexible", label)
    # The gate is what makes this true; without it rigid != flexible.
    assert rigid_macrocycles_applies("rigid", mol) is False
    assert rigid == flexible, f"{label}: rigid mode changed a non-macrocycle ligand"
    # And the legacy ring opening is still there, i.e. nothing was rigidified.
    assert pdbqt_has_glue_atoms(rigid) is True
    assert rigid.count("BRANCH") > 0


def test_rigid_preparation_closes_a_real_macrocycle_but_keeps_side_chain_branches(
    virginiamycin_pdbqts: dict[str, str],
) -> None:
    """Virginiamycin M1: rigid removes every pseudo atom; side chains still rotate."""
    rigid = virginiamycin_pdbqts["rigid"]
    flexible = virginiamycin_pdbqts["flexible"]
    assert pdbqt_glue_atom_types(rigid) == []
    assert pdbqt_glue_atom_types(flexible) == ["CG0", "G0"]
    # The ring is no longer opened: reconstruction from the rigid file finds a
    # closed topology and a physically plausible ring.
    rebuilt = reconstruct_pose_from_pdbqt(rigid, reference_smiles=VIRGINIAMYCIN_SMILES)
    assert rebuilt.parsed
    assert rebuilt.had_glue_atoms is False
    assert rebuilt.topology_matches is True
    assert rebuilt.max_heavy_bond < 1.9


# ---------------------------------------------------------------------------
# Native reconstruction of G0/CG0 poses
# ---------------------------------------------------------------------------


def test_reconstruction_closes_the_ring_and_keeps_real_coordinates(
    virginiamycin_pdbqts: dict[str, str],
) -> None:
    """A ``G0`` pose becomes a closed, template-consistent molecule."""
    flexible = virginiamycin_pdbqts["flexible"]
    assert pdbqt_has_glue_atoms(flexible)
    rebuilt = reconstruct_pose_from_pdbqt(flexible, reference_smiles=VIRGINIAMYCIN_SMILES)
    assert rebuilt.parsed
    assert rebuilt.had_glue_atoms is True
    assert set(rebuilt.glue_atom_types) == {"G0", "CG0"}
    assert rebuilt.coords_are_real is True
    assert rebuilt.topology_matches is True
    assert rebuilt.n_conformers == 1
    # Closed topology: no dummy atom survives in the rebuilt molecule.
    assert all(atom.GetAtomicNum() > 0 for atom in rebuilt.mol.GetAtoms())
    assert (
        rebuilt.mol.GetNumAtoms()
        == Chem.AddHs(Chem.MolFromSmiles(VIRGINIAMYCIN_SMILES)).GetNumAtoms()
    )


def test_reconstruction_reports_a_broken_ring_bond_instead_of_hiding_it(tmp_path: Path) -> None:
    """The 19 Å failure mode: topology restored, geometry still broken.

    A docked macrocycle whose two ring halves drift apart keeps that distance
    after reconstruction.  The reconstruction must report it (``max_heavy_bond``)
    and the P0a-4 gate must reject the pose - reconstruction is not a repair.
    """
    good = _embedded(VIRGINIAMYCIN_SMILES)
    broken = Chem.Mol(good)
    conformer = broken.GetConformer()
    # Move one atom of a ring bond 18 Å away: after reconstruction the ring bond
    # measures ~19 Å, exactly the Virginiamycin M1 failure mode.
    ring_bonds = [
        b for b in broken.GetBonds() if b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE
    ]
    assert ring_bonds, "expected single bonds in the macrocycle"
    moved = ring_bonds[0].GetEndAtomIdx()
    point = conformer.GetAtomPosition(moved)
    conformer.SetAtomPosition(moved, (point.x + 18.0, point.y, point.z))

    broken_pdbqt = write_pdbqt_for_mode(broken, "flexible", "virginiamycin_broken")
    assert pdbqt_has_glue_atoms(broken_pdbqt)  # a real flexible macrocycle pose

    rebuilt = reconstruct_pose_from_pdbqt(broken_pdbqt, reference_smiles=VIRGINIAMYCIN_SMILES)
    assert rebuilt.parsed, "a broken pose must still be parseable"
    assert rebuilt.topology_matches is True
    assert rebuilt.max_heavy_bond > 1.9
    assert rebuilt.max_heavy_bond_atoms is not None

    # A broken *geometry* is not a broken *topology*: the pose stays measurable
    # and the P0a-4 bond-length gate is what rejects it. Conflating the two would
    # let a "reconstruction failed" path hide a real 19 A defect.
    decision = decide_macrocycle_pose_restore(
        broken_pdbqt, VIRGINIAMYCIN_SMILES, "virginiamycin_broken"
    )
    assert decision.measurable is True
    assert decision.reason == POSE_RESTORE_OK

    # The gate contract (P0a-4) rejects it on the measured geometry.
    sdf = tmp_path / "p0b6_broken_pose.sdf"
    sdf.write_text(Chem.MolToMolBlock(rebuilt.mol), encoding="utf-8")
    try:
        verdict = check_pose(sdf, use_posebusters=False)
        rules = [issue.rule for issue in verdict.issues]
        assert "bond_length" in rules, rules
        assert verdict.ok is False
    finally:
        sdf.unlink(missing_ok=True)


def test_reconstruction_rejects_unusable_input_without_raising() -> None:
    for bad in ("", "   ", "not a pdbqt at all", "ATOM"):
        rebuilt = reconstruct_pose_from_pdbqt(bad)
        assert rebuilt.parsed is False
        assert rebuilt.coords_are_real is False
        assert rebuilt.error


def test_first_model_text_keeps_exactly_one_pose(
    virginiamycin_pdbqts: dict[str, str],
) -> None:
    """A multi-MODEL pose must be reduced to pose #1 before Meeko reads it.

    Keeping the ``MODEL`` line makes ``PDBQTMolecule`` fail with
    ``'NoneType' object has no attribute 'shape'``, so this helper is load-bearing.
    """
    flexible = virginiamycin_pdbqts["flexible"]
    two_models = "MODEL 1\n" + flexible + "ENDMDL\nMODEL 2\n" + flexible + "ENDMDL\n"
    single = first_model_text(two_models)
    assert "MODEL" not in single and "ENDMDL" not in single
    rebuilt = reconstruct_pose_from_pdbqt(two_models, reference_smiles=VIRGINIAMYCIN_SMILES)
    assert rebuilt.parsed and rebuilt.n_conformers == 1


# ---------------------------------------------------------------------------
# Template-connectivity restoration (GNINA reorders atoms / drops a ring bond)
# ---------------------------------------------------------------------------


def _virginiamycin_rigid_pdbqt() -> str:
    mol = _embedded(VIRGINIAMYCIN_SMILES)
    return write_pdbqt_for_mode(mol, "rigid", "virginiamycin_m1")


def test_template_mapping_recovers_a_dropped_ring_bond_from_a_reordered_output() -> None:
    """GNINA's ``score_only`` output: same coordinates, reordered, 39/40 bonds.

    The mapping must not trust the output's atom order or its bond list; the
    result must carry the template's ring-closing bond so the geometry gate can
    see it.
    """
    rigid = _virginiamycin_rigid_pdbqt()
    reference = reconstruct_pose_from_pdbqt(rigid, VIRGINIAMYCIN_SMILES).mol
    assert reference is not None
    reference_heavy = Chem.RemoveHs(reference)

    # Simulate the GNINA output: one ring bond dropped + atom order reversed.
    pose = Chem.RWMol(reference_heavy)
    ring_bond = next(b for b in pose.GetBonds() if b.IsInRing())
    dropped = (ring_bond.GetBeginAtomIdx(), ring_bond.GetEndAtomIdx())
    pose.RemoveBond(*dropped)
    shuffled = Chem.RenumberAtoms(pose.GetMol(), list(range(pose.GetNumAtoms()))[::-1])
    assert shuffled.GetNumBonds() == reference_heavy.GetNumBonds() - 1

    result = restore_with_template_connectivity(
        shuffled, VIRGINIAMYCIN_SMILES, reference_pose_path=rigid
    )
    assert result.ok, result.reason
    assert result.method == "topology", "a dropped bond must not force a coordinate guess"
    assert result.mol is not None
    # The template's connectivity is back (same heavy-atom bond count as the template).
    template_heavy = Chem.MolFromSmiles(VIRGINIAMYCIN_SMILES)
    assert result.mol.GetNumBonds() >= template_heavy.GetNumBonds()
    assert result.max_bond_length < 1.9


def test_template_mapping_keeps_a_broken_pose_measurable() -> None:
    """A genuinely broken pose must come back with the 19 Å bond, not rejected.

    Rejecting it as "unmappable" would hide the defect; the gate has to see it.
    """
    rigid = _virginiamycin_rigid_pdbqt()
    poses_dir = MKK4_MACROCYCLE_RUN / "poses" / "pose_0563f6e0.pdbqt"
    if not poses_dir.is_file():
        pytest.skip("real MKK4 Virginiamycin pose not available on this host")
    broken = reconstruct_pose_from_pdbqt(
        poses_dir.read_text(encoding="utf-8"), VIRGINIAMYCIN_SMILES
    ).mol
    assert broken is not None
    shuffled = Chem.RenumberAtoms(broken, list(range(broken.GetNumAtoms()))[::-1])

    result = restore_with_template_connectivity(
        shuffled, VIRGINIAMYCIN_SMILES, reference_pose_path=rigid
    )
    assert result.ok, result.reason
    assert result.max_bond_length == pytest.approx(19.040, abs=0.01)


def test_template_mapping_rejects_an_atom_count_mismatch() -> None:
    rigid = _virginiamycin_rigid_pdbqt()
    reference = reconstruct_pose_from_pdbqt(rigid, VIRGINIAMYCIN_SMILES).mol
    smaller = Chem.RWMol(Chem.RemoveHs(reference))
    smaller.RemoveAtom(smaller.GetNumAtoms() - 1)
    result = restore_with_template_connectivity(
        smaller.GetMol(), VIRGINIAMYCIN_SMILES, reference_pose_path=rigid
    )
    assert result.ok is False
    assert result.mol is None
    assert "heavy_atom_count_mismatch" in (result.reason or "")


# ---------------------------------------------------------------------------
# Fail-closed restore decision (t7 hard rule 1)
# ---------------------------------------------------------------------------


def test_restore_decision_accepts_a_parseable_matching_pose(
    virginiamycin_pdbqts: dict[str, str],
) -> None:
    decision = decide_macrocycle_pose_restore(
        virginiamycin_pdbqts["flexible"], VIRGINIAMYCIN_SMILES, "0563f6e0"
    )
    assert decision.ok is True
    assert decision.measurable is True
    assert decision.coords_are_real is True
    assert decision.topology_matches is True
    assert decision.reason == POSE_RESTORE_OK
    assert decision.alert is None
    assert decision.mol is not None


def test_restore_decision_fails_closed_when_reconstruction_fails() -> None:
    """No 2-D fallback: an unparseable macrocycle pose is *unmeasurable*."""
    decision = decide_macrocycle_pose_restore("not a pdbqt at all", VIRGINIAMYCIN_SMILES, "x")
    assert decision.ok is False
    assert decision.measurable is False
    assert decision.coords_are_real is False
    assert decision.mol is None, "a failed reconstruction must not hand back a substitute mol"
    assert decision.reason == POSE_RESTORE_UNPARSEABLE
    assert decision.alert and "MACROCYCLE_RECONSTRUCTION_FAILED" in decision.alert
    assert "不得回退 2D" in decision.alert


def test_restore_decision_fails_closed_on_topology_mismatch(
    virginiamycin_pdbqts: dict[str, str],
) -> None:
    """A pose rebuilt against the wrong template must not be measured."""
    decision = decide_macrocycle_pose_restore(
        virginiamycin_pdbqts["flexible"],
        "C1CCCCCCCCCCC1",  # cyclododecane: wrong molecule for this pose
        "0563f6e0",
    )
    assert decision.ok is False
    assert decision.measurable is False
    assert decision.mol is None
    assert decision.topology_matches is False
    assert decision.reason == POSE_RESTORE_TOPOLOGY_MISMATCH
    assert decision.alert and "MACROCYCLE_TOPOLOGY_MISMATCH" in decision.alert


def test_restore_decision_without_a_template_still_measures_geometry(
    virginiamycin_pdbqts: dict[str, str],
) -> None:
    """No template -> coordinates are real (gate still applies), fidelity unknown."""
    decision = decide_macrocycle_pose_restore(virginiamycin_pdbqts["flexible"], None)
    assert decision.ok is True
    assert decision.measurable is True
    assert decision.topology_matches is None
    assert decision.mol is not None


# ---------------------------------------------------------------------------
# Persistent routing audit fields (t7 hard rule 3)
# ---------------------------------------------------------------------------


def test_routing_audit_fields_persist_engine_and_mode() -> None:
    rigid = routing_audit_fields("rigid", True, "unidock")
    assert rigid == {
        "macrocycle_mode": "rigid",
        "routed_engine": "unidock",
        "is_macrocycle": True,
        "requires_vina": False,
        "separate_macrocycle_accounting": False,
    }

    flexible = routing_audit_fields("flexible", False, "unidock")
    assert flexible["routed_engine"] == "vina", "flexible routes everything to Vina"
    assert flexible["macrocycle_mode"] == "flexible"

    auto_macro = routing_audit_fields("auto-split", True, "unidock")
    assert auto_macro["routed_engine"] == "vina"
    assert auto_macro["separate_macrocycle_accounting"] is True

    auto_plain = routing_audit_fields("auto-split", False, "unidock")
    assert auto_plain["routed_engine"] == "unidock"
    assert auto_plain["separate_macrocycle_accounting"] is False

    # A 7-11-membered ring is NOT a macrocycle but its PDBQT still carries
    # G0/CG0, so it must be routed to Vina without being reclassified.
    small_ring = routing_audit_fields("auto-split", False, "unidock", requires_vina=True)
    assert small_ring["routed_engine"] == "vina"
    assert small_ring["is_macrocycle"] is False
    assert small_ring["requires_vina"] is True
    assert small_ring["separate_macrocycle_accounting"] is False
    assert (
        routing_audit_fields("rigid", False, "unidock", requires_vina=True)["routed_engine"]
        == "vina"
    )

    with pytest.raises(PreparationError):
        routing_audit_fields("nope", True)


# ---------------------------------------------------------------------------
# GNINA in-place rescore ligand (closed-ring SDF, suffix preserved)
# ---------------------------------------------------------------------------


def test_closed_ring_sdf_is_a_gnina_readable_ligand(
    virginiamycin_pdbqts: dict[str, str], tmp_path: Path
) -> None:
    """The pose handed to GNINA must be a closed-ring SDF, not a ``G0`` PDBQT.

    GNINA 1.3.3 aborts on ``Element 'G'`` in a PDBQT, so the reconstructed
    molecule is written as ``.sdf``: the extension survives
    ``VinaEngine._stage_ligand`` (it mirrors the input suffix) and GNINA's
    parser dispatches on the extension, so it reaches GNINA as ``ligand.sdf``.
    """
    rebuilt = reconstruct_pose_from_pdbqt(
        virginiamycin_pdbqts["flexible"], reference_smiles=VIRGINIAMYCIN_SMILES
    )
    assert rebuilt.parsed
    sdf = write_closed_ring_sdf(rebuilt.mol, tmp_path / "pose_0563f6e0.sdf")

    assert sdf.suffix == ".sdf"
    assert ".sdf" in SUPPORTED_LIGAND_SUFFIXES

    parsed = Chem.MolFromMolBlock(sdf.read_text(encoding="utf-8"), sanitize=True, removeHs=False)
    assert parsed is not None and parsed.GetNumConformers() == 1
    # Closed ring: same heavy-atom bond count as the ligand template.
    template = Chem.MolFromSmiles(VIRGINIAMYCIN_SMILES)
    assert parsed.GetNumBonds() >= template.GetNumBonds()
    assert all(atom.GetAtomicNum() > 0 for atom in parsed.GetAtoms())


def test_staging_keeps_the_sdf_extension_for_gnina(
    virginiamycin_pdbqts: dict[str, str], tmp_path: Path
) -> None:
    """``VinaEngine._stage_ligand`` must not rename the SDF to ``ligand.pdbqt``.

    The GN-08 regression was exactly this: a correct SDF pose was renamed to
    ``ligand.pdbqt`` and died in GNINA's PDBQT reader.
    """
    rebuilt = reconstruct_pose_from_pdbqt(
        virginiamycin_pdbqts["flexible"], reference_smiles=VIRGINIAMYCIN_SMILES
    )
    sdf = write_closed_ring_sdf(rebuilt.mol, tmp_path / "pose_0563f6e0.sdf")

    # `dock()` creates work_dir before staging; mirror that contract here.
    (tmp_path / "vina_work").mkdir()
    (tmp_path / "gnina_work").mkdir()
    staged_vina = VinaEngine()._stage_ligand(sdf, tmp_path / "vina_work")
    assert staged_vina.name == "ligand.sdf"

    staged_gnina = GninaEngine()._stage_ligand(sdf, tmp_path / "gnina_work")
    assert staged_gnina.name == "ligand.sdf"
    # gnina's hook must leave a non-PDBQT input untouched.
    assert staged_gnina.read_text(encoding="utf-8") == sdf.read_text(encoding="utf-8")


def test_gnina_pose_ligand_writer_refuses_an_unparsed_reconstruction(tmp_path: Path) -> None:
    broken = reconstruct_pose_from_pdbqt("not a pdbqt")
    assert broken.parsed is False
    assert write_gnina_pose_ligand(broken, tmp_path / "pose.sdf") is None


# ---------------------------------------------------------------------------
# Real MKK4 macrocycle regression (21 poses)
# ---------------------------------------------------------------------------


def _mkk4_poses() -> list[Path]:
    poses = MKK4_MACROCYCLE_RUN / "poses"
    if not poses.is_dir():
        return []
    return sorted(poses.glob("pose_*.pdbqt"))


@pytest.mark.skipif(
    not _mkk4_poses(),
    reason="real MKK4 macrocycle run not available on this host",
)
def test_real_mkk4_macrocycle_poses_parse_but_two_stay_broken() -> None:
    """The acceptance split: 21/21 parse, 19/21 pass the 1.9 Å bond check.

    Pins the exact numbers from the lab evidence (``lab_p0b6/``):
    ``0563f6e0`` (Virginiamycin M1) = 19.040 Å, ``51be143b`` (Filipin) = 18.674 Å.
    Both are genuine docked-pose defects that Meeko reconstruction cannot repair.
    """
    poses = _mkk4_poses()
    assert len(poses) == 21, f"expected the 21 MKK4 macrocycle poses, found {len(poses)}"

    parsed = 0
    within_1_9 = 0
    broken: dict[str, float] = {}
    for pose in poses:
        rebuilt = reconstruct_pose_from_pdbqt(pose.read_text(encoding="utf-8", errors="replace"))
        assert rebuilt.parsed, f"{pose.name} must be parseable after reconstruction"
        assert rebuilt.had_glue_atoms, f"{pose.name} is expected to carry G0/CG0"
        assert rebuilt.coords_are_real is True
        parsed += 1
        if rebuilt.max_heavy_bond <= 1.9:
            within_1_9 += 1
        else:
            broken[pose.stem.removeprefix("pose_")] = round(rebuilt.max_heavy_bond, 3)

    assert parsed == 21
    assert within_1_9 == 19
    assert broken == {"0563f6e0": 19.040, "51be143b": 18.674}
