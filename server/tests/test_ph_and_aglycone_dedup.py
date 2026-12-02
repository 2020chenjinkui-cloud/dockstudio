"""P0b-7: physiological-pH protonation model and cross-parent aglycone dedup.

Two contracts, both from the MKK4 post-mortem:

1. **pH 7.4 is the default** (plan §P0b-7, issue #9).  The reference run this
   project is compared against docks the *ionised* form, so ``rhein-8-glc`` and
   ``Sodium 17β-estradiol 17-glucosiduronate`` must reach docking as ``-COO-``.
   ``--no-ph-correction`` (``physiological_ph=None``) restores the neutral
   standard state.  The change list is recorded in ``qc_profile`` so a delivered
   ligand can be traced back to the neutral form it came from.

2. **A shared aglycone occupies one slot** (issue #10).  Several glycosides can
   hydrolyse to the same aglycone (quercetin from both isoquercitrin and rutin;
   the estradiol glucosides in the real library).  Before P0b-7 each parent wrote
   its own copy, so the same molecule occupied several Top-100 slots.  Now one
   aglycone is kept per canonical InChIKey and every parent lands in
   ``parent_ids``.

Chemistry is checked on **real molecules**, not toy SMILES, and the negative
cases matter as much as the positive ones: amides, sulfonamides, anilines,
nitriles, pyrrole-type ``[nH]`` and quaternary ammonium must all stay untouched,
because charging them would be a chemistry error rather than a pH model.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rdkit import Chem

from dockstudio.core.orchestrator import PrepareRegistry
from dockstudio.models import LigandQCProfile, PreparationError
from dockstudio.prep.library import DEFAULT_PHYSIOLOGICAL_PH, prepare_library
from dockstudio.prep.tcm import (
    _apply_physiological_ph,
    _protonation_plan,
    standardize_tautomer_and_charge,
    validate_physiological_ph,
)

# --- real molecules named in the plan / a natural-product screening library ----

# --- real molecules from the production library -------------------------------
#
# Every SMILES below is the **canonical neutral form of the actual record** in
# ``NB-LV1005_Natural_Product_Library_Plus.sdf`` (the library the MKK4 run used),
# extracted by SD title and re-protonated to its neutral state.  Golden-table
# ligand ids are quoted next to each so a reviewer can join by string.
#
# The point of using the real records rather than hand-written SMILES is that
# the plan's acceptance ③ names these exact compounds; a synthetic stand-in
# could pass while the production input still failed.

#: Rhein 8-O-β-D-glucopyranoside — golden ``9c68c9a2_glycoside``
#: (its aglycone ``9c68c9a2_aglycone``; a separately supplied Rhein is ``6a974670``).
RHEIN_8_GLC = "O=C(O)c1cc(O)c2c(c1)C(=O)c1cccc(O[C@@H]3O[C@H](CO)[C@@H](O)[C@H](O)[C@H]3O)c1C2=O"
#: Rhein itself — golden ``6a974670``.
RHEIN = "O=C(O)c1cc(O)c2c(c1)C(=O)c1cccc(O)c1C2=O"
#: Sodium 17β-estradiol 17-glucosiduronate — golden ``c11b8c6f_glycoside``
#: (aglycone ``c11b8c6f_aglycone``).  Stored in the SDF as the sodium salt; this
#: is the neutral glucuronide acid the desalter produces from it.
ESTRADIOL_GLUCURONIDE = (
    "C[C@]12CC[C@@H]3c4ccc(O)cc4CC[C@H]3[C@@H]1CC[C@@H]2O"
    "[C@@H]1O[C@H](C(=O)O)[C@@H](O)[C@H](O)[C@H]1O"
)
#: Baicalin — golden ``f62e9fe7_glycoside``.  A glucuronide, so it also carries
#: a carboxylic acid; included because it is the TCM dual-track fixture.
BAICALIN = "O=C(O)[C@H]1O[C@@H](Oc2cc3oc(-c4ccccc4)cc(=O)c3c(O)c2O)[C@H](O)[C@@H](O)[C@@H]1O"
#: Two glycosides that hydrolyse to the SAME aglycone (quercetin).
ISOQUERCITRIN = (
    "OC[C@H]1O[C@@H](Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)[C@H](O)[C@@H](O)[C@@H]1O"
)
RUTIN = "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O"
#: Two glycosides that hydrolyse to the SAME aglycone (quercetin).
ISOQUERCITRIN = (
    "OC[C@H]1O[C@@H](Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)[C@H](O)[C@@H](O)[C@@H]1O"
)
RUTIN = "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O"

#: Molecules whose nitrogen/oxygen is NOT basic at pH 7.4 and must be left alone.
NOT_PROTONATED = {
    "acetamide": "CC(N)=O",
    "sulfonamide": "CS(=O)(=O)N",
    "aniline": "Nc1ccccc1",
    "nitrile": "N#CC",
    "pyrrole": "c1cc[nH]c1",
    "imidazole": "c1c[nH]cn1",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "quaternary_choline": "C[N+](C)(C)CCO",
}


def _net_charge(mol: Chem.Mol) -> int:
    return sum(atom.GetFormalCharge() for atom in mol.GetAtoms())


def _registry(settings) -> PrepareRegistry:
    return PrepareRegistry(settings)


def _only_aglycone(ligands) -> object:
    """The single aglycone among ``ligands`` (fails loudly if the merge broke)."""
    aglycones = [lig for lig in ligands if lig.derivative_type == "aglycone"]
    assert len(aglycones) == 1, f"expected exactly one aglycone, found {len(aglycones)}"
    return aglycones[0]


# ---------------------------------------------------------------------------
# 1. The pH model itself
# ---------------------------------------------------------------------------


def test_default_ph_is_74() -> None:
    """Plan §P0b-7: ``--physiological-ph`` defaults to 7.4."""
    assert DEFAULT_PHYSIOLOGICAL_PH == 7.4


# ---------------------------------------------------------------------------
# 1b. Invalid pH must be rejected, not turned into fabricated chemistry
# ---------------------------------------------------------------------------
#
# The failure mode these tests lock down is subtle and was measured before the
# fix: ``abs(nan - pka) <= band`` is False *and* ``nan > pka`` is False, so
# ``_band`` fell through to "reverse" and **every basic group was protonated**
# for a value the caller never supplied.  ``+Inf``/``-Inf`` went the other way
# and silently applied no correction at all - while the run still reported a
# pH-corrected library.  Both are worse than an error.

#: pH values that must never reach the chemistry.
INVALID_PH = [
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="pos_inf"),
    pytest.param(float("-inf"), id="neg_inf"),
    pytest.param(-0.1, id="below_zero"),
    pytest.param(14.1, id="above_fourteen"),
    pytest.param(-1.0, id="minus_one"),
    pytest.param(15.0, id="fifteen"),
]

#: A molecule with one aliphatic amine: NaN used to protonate it here.
_AMINE_SMILES = "CCN(CC)CC"
_ACID_SMILES = "O=C(O)c1ccccc1"


@pytest.mark.parametrize("ph", INVALID_PH)
def test_protonation_plan_rejects_invalid_ph(ph: float) -> None:
    """A non-finite or out-of-range pH raises instead of returning a plan."""
    mol = Chem.MolFromSmiles(_AMINE_SMILES)
    with pytest.raises((PreparationError, ValueError)):
        _protonation_plan(mol, ph)


@pytest.mark.parametrize("ph", INVALID_PH)
def test_apply_physiological_ph_rejects_invalid_ph(ph: float) -> None:
    """The chemistry entry point must not swallow the validation error either.

    ``_apply_physiological_ph`` has a defensive ``except Exception`` for
    chemistry failures; validation therefore runs *before* that block, so an
    invalid pH cannot be quietly downgraded to "returned the neutral molecule".
    """
    mol = Chem.MolFromSmiles(_AMINE_SMILES)
    with pytest.raises((PreparationError, ValueError)):
        _apply_physiological_ph(mol, ph)


def test_nan_no_longer_fabricates_a_protonation_plan() -> None:
    """The exact regression: NaN must not silently protonate basic groups."""
    amine = Chem.MolFromSmiles(_AMINE_SMILES)
    with pytest.raises((PreparationError, ValueError), match="有限|finite|pH|physiological"):
        _protonation_plan(amine, float("nan"))
    # ...and the same molecule at a *legal* pH still gets its expected plan.
    assert [c["kind"] for c in _protonation_plan(amine, 7.4)] == ["ammonium"]


@pytest.mark.parametrize("ph", INVALID_PH)
def test_prepare_library_rejects_invalid_ph_without_side_effects(ph: float, settings) -> None:
    """An invalid pH must fail *before* any directory or registry entry is created.

    A half-built ``lib_*`` directory or a partially written
    ``prepare_registry.json`` would be worse than the error itself: the next run
    (or ``/verify``) would see a library that was never valid.
    """
    registry = _registry(settings)
    prepared_before = sorted(p.name for p in settings.prepared_dir.iterdir())

    with pytest.raises(PreparationError):
        prepare_library(b"CCO ethanol\n", "x.smi", registry, physiological_ph=ph)

    # No library directory was created...
    assert sorted(p.name for p in settings.prepared_dir.iterdir()) == prepared_before
    assert not any(name.startswith("lib_") for name in prepared_before)
    # ...and nothing was registered.
    assert registry.ligands == {}
    assert not (settings.prepared_dir / "prepare_registry.json").exists()


@pytest.mark.parametrize(
    ("name", "smiles"),
    [("rhein_8_glc", RHEIN_8_GLC), ("estradiol_glucuronide", ESTRADIOL_GLUCURONIDE)],
)
def test_plan_acceptance_molecules_are_deprotonated(name: str, smiles: str) -> None:
    """The two molecules the plan names must dock as ``-COO-`` (acceptance ③)."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, name
    neutral = standardize_tautomer_and_charge(mol)
    corrected = standardize_tautomer_and_charge(mol, physiological_ph=7.4)

    assert _net_charge(neutral) == 0
    assert _net_charge(corrected) == -1, f"{name} was not deprotonated at pH 7.4"
    # The carboxylate is what changed, and the InChIKey must say so.
    plan = _protonation_plan(neutral, 7.4)
    assert [c["kind"] for c in plan] == ["carboxylate"]
    assert plan[0]["to_charge"] == -1
    assert Chem.MolToInchiKey(neutral) != Chem.MolToInchiKey(corrected)
    # -M is the InChIKey protonation flag for a single negative charge.
    assert Chem.MolToInchiKey(corrected).endswith("-M"), Chem.MolToInchiKey(corrected)


def test_carboxylic_acid_stays_neutral_at_low_ph() -> None:
    """At pH 2 an acid (pKa 4.8) is protonated: the model must not over-ionise."""
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")  # aspirin
    assert _net_charge(_apply_physiological_ph(mol, 2.0)) == 0
    assert _net_charge(_apply_physiological_ph(mol, 7.4)) == -1


def test_ph_inside_transition_band_is_left_alone() -> None:
    """pH within ±0.7 of a pKa is genuinely mixed: picking a form would be arbitrary."""
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    # pKa 4.8 ± 0.7 -> [4.1, 5.5] must stay neutral.
    for ph in (4.2, 4.8, 5.4):
        assert _net_charge(_apply_physiological_ph(mol, ph)) == 0, ph


def test_aliphatic_amine_is_protonated_at_74() -> None:
    """Plan §P0b-7: "同步处理常见叔胺...碱性基团"."""
    triethylamine = Chem.MolFromSmiles("CCN(CC)CC")
    corrected = _apply_physiological_ph(triethylamine, 7.4)
    assert _net_charge(corrected) == 1
    assert "[NH+]" in Chem.MolToSmiles(corrected)
    # Secondary/primary aliphatic amines too.
    for smi in ("CCNCC", "c1ccccc1CN"):
        assert _net_charge(_apply_physiological_ph(Chem.MolFromSmiles(smi), 7.4)) == 1, smi


def test_pyridine_is_neutral_at_74_but_protonated_at_acidic_ph() -> None:
    """Pyridine pKa ~5.2: neutral at 7.4, pyridinium at pH 3.

    This is the case that catches a naive "protonate every aromatic N" rule.
    """
    pyridine = Chem.MolFromSmiles("c1ccncc1")
    assert _net_charge(_apply_physiological_ph(pyridine, 7.4)) == 0
    acidic = _apply_physiological_ph(pyridine, 3.0)
    assert _net_charge(acidic) == 1
    assert "[nH+]" in Chem.MolToSmiles(acidic)


@pytest.mark.parametrize(("name", "smiles"), sorted(NOT_PROTONATED.items()))
def test_non_basic_groups_are_never_charged(name: str, smiles: str) -> None:
    """Amide/sulfonamide/aniline/nitrile/pyrrole/[nH]/quaternary N stay as they are.

    Their lone pair is delocalised, so protonating them at pH 7.4 would be a
    chemistry error dressed up as a pH model.
    """
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, name
    before = _net_charge(mol)
    after = _apply_physiological_ph(mol, 7.4)
    assert _net_charge(after) == before, f"{name} gained/lost charge at pH 7.4"
    assert _protonation_plan(mol, 7.4) == [], f"{name} was scheduled for correction"


def test_amino_acid_becomes_the_expected_zwitterion() -> None:
    """A neutral amino acid gets BOTH corrections (acid -, amine +) -> net 0."""
    alanine = Chem.MolFromSmiles("CC(N)C(=O)O")
    plan = _protonation_plan(alanine, 7.4)
    assert sorted(c["kind"] for c in plan) == ["ammonium", "carboxylate"]
    corrected = _apply_physiological_ph(alanine, 7.4)
    assert _net_charge(corrected) == 0
    assert "[NH3+]" in Chem.MolToSmiles(corrected)
    assert "[O-]" in Chem.MolToSmiles(corrected)


def test_legal_boundary_ph_values_still_work(settings) -> None:
    """The new validation must not narrow the *legal* range: 0 and 14 stay valid.

    ``[0, 14]`` is the aqueous scale and both ends are physically meaningful
    (strong acid / strong base).  Boundary behaviour is unchanged from before
    the validation was added: pH 0 keeps every group neutral, pH 14 deprotonates
    acids and leaves bases neutral.
    """
    acid = Chem.MolFromSmiles(_ACID_SMILES)
    amine = Chem.MolFromSmiles(_AMINE_SMILES)

    # pH 0: unchanged legacy semantics - no corrections at all.
    assert _protonation_plan(acid, 0) == []
    assert _protonation_plan(amine, 0) == []
    assert _protonation_plan(acid, 0.0) == []

    # pH 14: acids fully deprotonated, bases neutral (they are already free base).
    assert [c["kind"] for c in _protonation_plan(acid, 14)] == ["carboxylate"]
    assert _protonation_plan(amine, 14) == []
    assert [c["kind"] for c in _protonation_plan(acid, 14.0)] == ["carboxylate"]

    # Both boundaries are accepted end-to-end by the library entry point.
    for boundary in (0, 14):
        lib = prepare_library(
            b"O=C(O)c1ccccc1 acid\n", "b.smi", _registry(settings), physiological_ph=boundary
        )
        assert lib.n_ready == 1
        assert lib.manifest["physiological_ph"] == float(boundary)


def test_ph_validation_accepts_ints_and_float_like_values(settings) -> None:
    """``0`` / ``14`` / ``7.4`` and numeric strings' equivalents are fine.

    The validator coerces to ``float`` but must not reject an ``int`` that a CLI
    may pass through as ``int``.
    """
    assert validate_physiological_ph(0) == 0.0
    assert validate_physiological_ph(14) == 14.0
    assert validate_physiological_ph(7) == 7.0
    assert validate_physiological_ph(7.4) == 7.4
    assert validate_physiological_ph(None) is None
    # Non-numeric input is rejected rather than crashing deeper down.
    with pytest.raises((PreparationError, ValueError)):
        validate_physiological_ph("seven point four")  # type: ignore[arg-type]


def test_no_ph_correction_is_an_explicit_opt_out(settings) -> None:
    """``physiological_ph=None`` reproduces the pre-P0b-7 neutral standard state."""
    reg = _registry(settings)
    content = f"{RHEIN_8_GLC} rhein_8_glc\n".encode()

    neutral = prepare_library(content, "x.smi", reg, physiological_ph=None)
    default = prepare_library(content, "x.smi", reg)

    neutral_lig = reg.ligands[neutral.ligand_ids[0]]
    default_lig = reg.ligands[default.ligand_ids[0]]

    assert neutral_lig.qc_profile.physiological_ph is None
    assert neutral_lig.qc_profile.net_charge == 0
    assert neutral_lig.qc_profile.protonation_changes == []
    assert "O=C(O)" in Chem.MolToSmiles(Chem.MolFromSmiles(neutral_lig.smiles))

    assert default_lig.qc_profile.physiological_ph == 7.4
    assert default_lig.qc_profile.net_charge == -1
    assert [c["kind"] for c in default_lig.qc_profile.protonation_changes] == ["carboxylate"]
    assert "[O-]" in Chem.MolToSmiles(Chem.MolFromSmiles(default_lig.smiles))


def test_protonation_details_reach_qc_profile_and_library_json(settings) -> None:
    """Plan §P0b-7: "质子化变更明细写入 ligand 的 qc_profile".

    The two persisted files carry different things and the test asserts each
    where it actually lives (they are *not* interchangeable):

    * ``library.json`` = the ``PreparedLibrary`` summary: ``ligand_ids`` + the
      funnel ``manifest``.  It has no per-ligand objects.
    * ``library_manifest.json`` = ``ligands``: the full ``PreparedLigand``
      records, including ``qc_profile``.
    """
    reg = _registry(settings)
    lib = prepare_library(f"{ESTRADIOL_GLUCURONIDE} estradiol_gluc\n".encode(), "x.smi", reg)
    ligand = reg.ligands[lib.ligand_ids[0]]
    qc = ligand.qc_profile

    # --- the in-memory qc_profile carries the full change record -------------
    assert qc.physiological_ph == 7.4
    assert qc.net_charge == -1
    assert len(qc.protonation_changes) == 1
    change = qc.protonation_changes[0]
    assert change["kind"] == "carboxylate"
    assert change["from_charge"] == 0 and change["to_charge"] == -1
    assert change["pka"] == pytest.approx(4.8)
    assert change["smiles"], "the matched group must be recorded for the audit trail"

    # --- library.json: the summary names the ligand and records the pH model --
    summary = json.loads((Path(lib.path) / "library.json").read_text(encoding="utf-8"))
    assert ligand.id in summary["ligand_ids"]
    assert summary["manifest"]["physiological_ph"] == 7.4
    assert "ligands" not in summary, (
        "library.json is the PreparedLibrary summary; duplicating every ligand "
        "record into it would double the delivery size for no contract benefit"
    )

    # --- library_manifest.json: the per-ligand qc_profile detail -------------
    persisted = json.loads((Path(lib.path) / "library_manifest.json").read_text(encoding="utf-8"))
    saved = next(lig for lig in persisted["ligands"] if lig["id"] == ligand.id)
    assert saved["qc_profile"]["physiological_ph"] == 7.4
    assert saved["qc_profile"]["net_charge"] == -1
    assert saved["qc_profile"]["protonation_changes"][0]["kind"] == "carboxylate"


def test_ph_is_recorded_in_the_library_manifest(settings) -> None:
    """The delivered manifest must state which protonation model produced it."""
    reg = _registry(settings)
    lib = prepare_library(b"CCO ethanol\n", "x.smi", reg)
    assert lib.manifest["physiological_ph"] == 7.4
    persisted = json.loads((Path(lib.path) / "library_manifest.json").read_text(encoding="utf-8"))
    assert persisted["physiological_ph"] == 7.4

    neutral = prepare_library(b"CCO ethanol\n", "x.smi", reg, physiological_ph=None)
    assert neutral.manifest["physiological_ph"] is None


def test_ph_correction_keeps_salt_forms_collapsing(settings) -> None:
    """A sodium carboxylate and its free acid must still be ONE library entry.

    Desalting runs before standardisation, so both reach dedup as the same core;
    the pH model must not split them into two InChIKeys.
    """
    reg = _registry(settings)
    content = (
        b"CC(=O)Oc1ccccc1C(=O)O aspirin_free_acid\n"
        b"CC(=O)Oc1ccccc1C(=O)[O-].[Na+] aspirin_sodium\n"
    )
    lib = prepare_library(content, "salts.smi", reg)

    assert lib.n_raw == 2
    assert lib.n_dedup == 1, (lib.n_dedup, lib.source_herbs)
    assert lib.n_ready == 1
    assert lib.n_raw - lib.n_dedup == lib.n_ready


def test_charged_species_still_embed_in_3d(settings) -> None:
    """A pH-corrected (charged) molecule must still reach a real 3D conformer.

    Meeko/RDKit have to handle the formal charge; if embedding broke, every
    acidic natural product would land in ``n_prep_fail`` under the new default.
    """
    reg = _registry(settings)
    lib = prepare_library(
        f"{RHEIN_8_GLC} rhein_8_glc\n{ESTRADIOL_GLUCURONIDE} estradiol_gluc\n".encode(),
        "charged.smi",
        reg,
    )
    assert lib.n_prep_fail == 0, lib.failed
    assert lib.n_ready == 2
    for ligand_id in lib.ligand_ids:
        ligand = reg.ligands[ligand_id]
        assert Path(ligand.pdbqt_path).is_file()
        assert Path(ligand.pdbqt_path).stat().st_size > 0


# --- the charge must survive into the delivered PDBQT, not just the SMILES ----
#
# Asserting "[O-]" in a SMILES string proves nothing about what Meeko writes:
# the PDBQT writer re-perceives hydrogens and could re-protonate the acid.  The
# tests below read the *actual* PDBQT: an AutoDock "OA" (acceptor oxygen) with
# no "HD" (polar hydrogen) bonded to it and a symmetric Gasteiger charge of
# ~-0.545 is a carboxylate; a -COOH instead shows one HD and two asymmetric
# charges (-0.246 / -0.478), which is what the neutral control produces.


def _pdbqt_atoms(ligand) -> list[dict]:
    """Parse a PDBQT into atoms with coordinates, partial charge and AD4 type."""
    atoms = []
    for line in Path(ligand.pdbqt_path).read_text(encoding="utf-8").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atoms.append(
            {
                "idx": line.split()[1],
                "name": line.split()[2],
                "xyz": (float(line[30:38]), float(line[38:46]), float(line[46:54])),
                "charge": float(line[70:76]),
                "type": line.split()[-1],
            }
        )
    return atoms


def _distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return sum((a[i] - b[i]) ** 2 for i in range(3)) ** 0.5


def _unprotonated_oxygens(atoms: list[dict]) -> list[dict]:
    """Acceptor oxygens with no polar hydrogen within 1.3 A -> deprotonated."""
    hydrogens = [a for a in atoms if a["type"] == "HD"]
    return [
        a
        for a in atoms
        if a["type"] == "OA"
        and all(_distance(a["xyz"], h["xyz"]) > 1.3 for h in hydrogens)
    ]


def test_carboxylate_survives_into_the_pdbqt(settings) -> None:
    """The -COO- charge must reach the PDBQT Meeko writes, not just the SMILES.

    Benzoic acid is the cleanest control: exactly two oxygens, so "2 OA / 0 HD /
    both -0.545" is unambiguous evidence of a carboxylate.
    """
    reg = _registry(settings)
    lib = prepare_library(b"O=C(O)c1ccccc1 benzoic\n", "acid.smi", reg)
    ligand = reg.ligands[lib.ligand_ids[0]]

    atoms = _pdbqt_atoms(ligand)
    oxygens = [a for a in atoms if a["type"] == "OA"]
    hydrogens = [a for a in atoms if a["type"] == "HD"]

    assert ligand.qc_profile.net_charge == -1
    assert len(oxygens) == 2
    assert hydrogens == [], "a polar H survived on the carboxylate: Meeko re-protonated it"
    # Symmetric carboxylate charges; a -COOH would be asymmetric (-0.246/-0.478).
    for oxygen in oxygens:
        assert oxygen["charge"] == pytest.approx(-0.545, abs=0.01), oxygen


def test_neutral_control_keeps_its_carboxylic_acid_proton(settings) -> None:
    """``physiological_ph=None`` must still produce a real -COOH in the PDBQT.

    Without this control, the test above could pass simply because Meeko drops
    every polar hydrogen.
    """
    reg = _registry(settings)
    lib = prepare_library(b"O=C(O)c1ccccc1 benzoic\n", "acid.smi", reg, physiological_ph=None)
    ligand = reg.ligands[lib.ligand_ids[0]]

    atoms = _pdbqt_atoms(ligand)
    oxygens = [a for a in atoms if a["type"] == "OA"]
    hydrogens = [a for a in atoms if a["type"] == "HD"]

    assert ligand.qc_profile.net_charge == 0
    assert len(hydrogens) == 1, "the neutral acid lost its proton"
    # The proton sits on one oxygen, and the two charges are now asymmetric.
    protonated = [o for o in oxygens if _distance(o["xyz"], hydrogens[0]["xyz"]) <= 1.3]
    assert len(protonated) == 1
    assert sorted(round(o["charge"], 3) for o in oxygens) == pytest.approx([-0.478, -0.246])


@pytest.mark.parametrize(
    ("name", "smiles"),
    [
        ("rhein_8_glc", RHEIN_8_GLC),
        ("estradiol_glucuronide", ESTRADIOL_GLUCURONIDE),
        ("baicalin", BAICALIN),
    ],
)
def test_real_acceptance_molecules_carry_a_deprotonated_carboxylate(
    name: str, smiles: str, settings
) -> None:
    """The plan's acceptance molecules must reach the PDBQT as -COO-.

    Each carries exactly one carboxylic acid, so at least one unprotonated
    acceptor oxygen at the carboxylate charge is required, and no polar hydrogen
    may sit on the acid pair.
    """
    reg = _registry(settings)
    lib = prepare_library(f"{smiles} {name}\n".encode(), "real.smi", reg)
    assert lib.n_prep_fail == 0, lib.failed
    ligand = reg.ligands[lib.ligand_ids[0]]

    atoms = _pdbqt_atoms(ligand)
    assert ligand.qc_profile.net_charge == -1
    free = _unprotonated_oxygens(atoms)
    carboxylate = [o for o in free if o["charge"] == pytest.approx(-0.545, abs=0.02)]
    assert len(carboxylate) >= 1, (
        f"{name}: no -0.545 acceptor oxygen without a polar H; "
        f"charges={[o['charge'] for o in atoms if o['type'] == 'OA']}"
    )


def test_amine_cation_survives_into_the_pdbqt(settings) -> None:
    """A protonated aliphatic amine must appear as N with a polar H in the PDBQT."""
    reg = _registry(settings)
    lib = prepare_library(b"CCN(CC)CC triethylamine\n", "amine.smi", reg)
    ligand = reg.ligands[lib.ligand_ids[0]]

    atoms = _pdbqt_atoms(ligand)
    assert ligand.qc_profile.net_charge == 1
    nitrogens = [a for a in atoms if a["type"] == "N"]
    assert len(nitrogens) == 1
    assert any(
        _distance(nitrogens[0]["xyz"], h["xyz"]) <= 1.3 for h in atoms if h["type"] == "HD"
    ), "the ammonium lost its proton on the way to PDBQT"


# --- negative controls: what must NOT be charged ------------------------------
#
# The exclusion pattern is anchored on the N-C(=O) bond.  These cases prove the
# gap the reviewer asked about is covered: amides, ureas, carbamates, lactams
# and beta-lactams are all left alone, while a genuinely basic amine that merely
# *sits near* a carbonyl (beta/gamma) is still protonated.

AMIDE_LIKE = {
    "acetamide": "CC(N)=O",
    "n_methylacetamide": "CC(=O)NC",
    "urea": "NC(N)=O",
    "carbamate": "CCOC(N)=O",
    "lactam_2_pyrrolidone": "O=C1CCCN1",
    "beta_lactam_n": "O=C1N(C2CC2)C(=O)C1",
    "n_acetyl_ethyl": "CC(=O)NCC",
}


@pytest.mark.parametrize(("name", "smiles"), sorted(AMIDE_LIKE.items()))
def test_amide_like_nitrogen_is_never_protonated(name: str, smiles: str) -> None:
    """An amide N has a delocalised lone pair: it is not basic at pH 7.4."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, name
    assert _protonation_plan(mol, 7.4) == [], f"{name} was scheduled for protonation"


@pytest.mark.parametrize(
    ("name", "smiles"),
    [
        ("amine_beta_to_carbonyl", "NCCC=O"),
        ("amine_gamma_to_carbonyl", "NCCCC=O"),
        ("benzylamine", "c1ccccc1CN"),
        ("phenethylamine", "c1ccccc1CCN"),
    ],
)
def test_basic_amine_near_a_carbonyl_is_still_protonated(name: str, smiles: str) -> None:
    """The exclusion must not swallow a real amine that merely sits near a C=O."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, name
    plan = [c["kind"] for c in _protonation_plan(mol, 7.4)]
    assert "ammonium" in plan, f"{name} was wrongly left neutral: {plan}"


@pytest.mark.parametrize(
    ("name", "smiles"),
    [
        ("nitro", "C[N+](=O)[O-]"),
        ("nitrile", "N#CC"),
        ("pyrrole", "c1cc[nH]c1"),
        ("imidazole", "c1c[nH]cn1"),
        ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        ("choline_quaternary", "C[N+](C)(C)CCO"),
        ("aniline", "Nc1ccccc1"),
    ],
)
def test_other_non_basic_groups_are_untouched(name: str, smiles: str) -> None:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, name
    assert _protonation_plan(mol, 7.4) == [], f"{name} was scheduled for correction"


# ---------------------------------------------------------------------------
# 2. Cross-parent aglycone dedup
# ---------------------------------------------------------------------------


def test_shared_aglycone_is_kept_once_with_all_parents(settings) -> None:
    """Isoquercitrin + rutin -> ONE quercetin aglycone carrying both parents.

    This is the plan's acceptance ④: "跨母体苷元不重复占榜且 parent_ids 完整".

    ``parent_ids`` holds parent **IDs** (``<base_id>_glycoside``), not names: it
    is a join key against ``Parent_ID`` in the delivery table, so mixing labels
    into it would break the join.  Names live in ``parent_names``.
    """
    reg = _registry(settings)
    content = f"{ISOQUERCITRIN} Isoquercitrin\n{RUTIN} Rutin\n".encode()
    lib = prepare_library(content, "shared.smi", reg, "共享苷元库", tcm_mode=True)

    aglycones = [
        reg.ligands[lid] for lid in lib.ligand_ids if reg.ligands[lid].derivative_type == "aglycone"
    ]
    assert len(aglycones) == 1, f"shared aglycone was written {len(aglycones)} times"

    aglycone = aglycones[0]
    glycoside_ids = sorted(
        lid for lid in lib.ligand_ids if lid.endswith("_glycoside")
    )
    assert len(glycoside_ids) == 2

    # Every parent ID is present, complete, deduplicated and *is* an ID.
    assert sorted(aglycone.parent_ids) == glycoside_ids
    assert len(aglycone.parent_ids) == len(set(aglycone.parent_ids)), "parent_ids has duplicates"
    for parent_id in aglycone.parent_ids:
        assert parent_id in reg.ligands, f"{parent_id} is not a real ligand id"
        assert parent_id.endswith("_glycoside")

    # ``parent_id`` stays the canonical FIRST parent and is always in parent_ids.
    assert aglycone.parent_id in aglycone.parent_ids

    # Names are kept separately and line up with the ids.
    assert sorted(aglycone.parent_names) == ["Isoquercitrin", "Rutin"]

    # The merge is disclosed, not silent.
    assert lib.manifest["n_aglycone_merged"] == 1
    assert lib.manifest["n_aglycone_generated"] == 1


def test_distinct_aglycones_are_not_merged(settings) -> None:
    """Different aglycones must keep separate rows (no over-merging)."""
    reg = _registry(settings)
    # Isoquercitrin -> quercetin; genistin -> genistein.  Different molecules.
    genistin = "O=c1c(-c2ccc(O)cc2)coc2cc(O[C@@H]3O[C@H](CO)[C@@H](O)[C@H](O)[C@H]3O)cc(O)c12"
    content = f"{ISOQUERCITRIN} Isoquercitrin\n{genistin} Genistin\n".encode()
    lib = prepare_library(content, "distinct.smi", reg, tcm_mode=True)

    aglycones = [
        reg.ligands[lid] for lid in lib.ligand_ids if reg.ligands[lid].derivative_type == "aglycone"
    ]
    assert len(aglycones) == 2
    assert lib.manifest["n_aglycone_merged"] == 0
    assert lib.manifest["n_aglycone_generated"] == 2
    for aglycone in aglycones:
        assert len(aglycone.parent_ids) == 1


def test_aglycone_merge_preserves_mass_conservation(settings) -> None:
    """Merging derivatives must not move any preparation loss bucket.

    ``n_ready`` counts *primaries* only, so a merged aglycone changes
    ``n_aglycone_generated`` but never the preparation identity.
    """
    reg = _registry(settings)
    content = f"{ISOQUERCITRIN} Isoquercitrin\n{RUTIN} Rutin\n".encode()
    lib = prepare_library(content, "shared.smi", reg, tcm_mode=True)

    losses = (
        lib.n_desalt_fail
        + lib.n_dedup
        + lib.n_chiral_fail
        + lib.n_prep_fail
        + lib.n_prep_timeout
    )
    assert lib.n_raw - losses == lib.n_ready
    assert lib.n_ready == 2  # both glycosides survive as primaries
    # 2 primaries + 1 shared aglycone (not 2)
    assert len(lib.ligand_ids) == 3
    assert lib.n_raw - losses == lib.manifest["ready"]


def test_shared_aglycone_is_not_duplicated_without_tcm_mode(settings) -> None:
    """Non-TCM mode never produces aglycones at all (dual track is TCM-only)."""
    reg = _registry(settings)
    content = f"{ISOQUERCITRIN} Isoquercitrin\n{RUTIN} Rutin\n".encode()
    lib = prepare_library(content, "shared.smi", reg, tcm_mode=False)

    assert all(
        reg.ligands[lid].derivative_type == "original" for lid in lib.ligand_ids
    )
    assert lib.manifest["n_aglycone_merged"] == 0


def test_parent_ids_survive_into_the_manifest(settings) -> None:
    """The delivery table reads ``parent_ids`` off the persisted ligand JSON.

    Entries are parent **IDs**; ``parent_names`` carries the labels.
    """
    reg = _registry(settings)
    content = f"{ISOQUERCITRIN} Isoquercitrin\n{RUTIN} Rutin\n".encode()
    lib = prepare_library(content, "shared.smi", reg, tcm_mode=True)

    persisted = json.loads((Path(lib.path) / "library_manifest.json").read_text(encoding="utf-8"))
    aglycone_rows = [lig for lig in persisted["ligands"] if lig["derivative_type"] == "aglycone"]
    assert len(aglycone_rows) == 1
    row = aglycone_rows[0]

    glycoside_ids = sorted(lid for lid in lib.ligand_ids if lid.endswith("_glycoside"))
    assert sorted(row["parent_ids"]) == glycoside_ids
    assert row["parent_id"] in row["parent_ids"]
    assert sorted(row["parent_names"]) == ["Isoquercitrin", "Rutin"]


def test_shared_aglycone_provenance_reaches_the_persisted_registry(settings) -> None:
    """All four views of the merge must agree, including a fresh reload from disk.

    Regression for a real defect: ``registry.add_ligand`` saves on every call, but
    a merged aglycone is created once and then only mutated in place as further
    parents are found.  Nothing wrote that mutation back, so
    ``prepare_registry.json`` kept only the *first* parent while
    ``library_manifest.json`` (serialized at the end) had both.  Measured before
    the fix: in-memory ``['<a>_glycoside', '<b>_glycoside']`` vs registry on disk
    ``['<a>_glycoside']`` - a restart silently lost the second parent.

    The four views checked here are exactly the ones a reviewer or a downstream
    consumer can see:

    1. the in-memory ``PrepareRegistry``,
    2. ``library_manifest.json`` (the delivery file),
    3. ``prepare_registry.json`` (what a restart reads),
    4. a freshly constructed ``PrepareRegistry(settings)``.
    """
    reg = _registry(settings)
    content = f"{ISOQUERCITRIN} Isoquercitrin\n{RUTIN} Rutin\n".encode()
    lib = prepare_library(content, "shared.smi", reg, tcm_mode=True)

    in_memory = _only_aglycone(reg.ligands.values())
    expected_ids = sorted(in_memory.parent_ids)
    assert len(expected_ids) == 2, "fixture must actually exercise the merge"

    # 2. delivery manifest
    manifest = json.loads((Path(lib.path) / "library_manifest.json").read_text(encoding="utf-8"))
    manifest_row = next(lig for lig in manifest["ligands"] if lig["derivative_type"] == "aglycone")
    assert sorted(manifest_row["parent_ids"]) == expected_ids

    # 3. the registry file on disk - the view the defect corrupted
    registry_path = settings.prepared_dir / "prepare_registry.json"
    assert registry_path.is_file(), "prepare_library must persist the registry"
    on_disk = json.loads(registry_path.read_text(encoding="utf-8"))
    disk_row = next(lig for lig in on_disk["ligands"] if lig["derivative_type"] == "aglycone")
    assert sorted(disk_row["parent_ids"]) == expected_ids, (
        "prepare_registry.json lost parent(s) of the shared aglycone: "
        f"disk={disk_row['parent_ids']} vs expected={expected_ids}"
    )
    assert sorted(disk_row["parent_names"]) == ["Isoquercitrin", "Rutin"]

    # 4. a restart: reload the registry from the same directory
    reloaded = PrepareRegistry(settings)
    reloaded_aglycone = _only_aglycone(reloaded.ligands.values())
    assert sorted(reloaded_aglycone.parent_ids) == expected_ids
    assert sorted(reloaded_aglycone.parent_names) == ["Isoquercitrin", "Rutin"]
    assert reloaded_aglycone.parent_id in reloaded_aglycone.parent_ids
    # The first-parent semantics survive the round trip unchanged.
    assert reloaded_aglycone.parent_id == in_memory.parent_id

    # Counting semantics must not shift because of the extra save.
    assert lib.n_ready == 2
    assert lib.manifest["n_aglycone_generated"] == 1
    assert lib.manifest["n_aglycone_merged"] == 1


def test_registry_save_happens_once_not_per_merge(settings, monkeypatch) -> None:
    """The fix must not rewrite the whole registry once per merged parent.

    ``registry.save()`` serializes every receptor and ligand; calling it inside
    the merge loop would turn a 5,772-molecule library into O(n) full-table
    rewrites.  The accounting loop is the only place that may save.
    """
    reg = _registry(settings)
    calls = {"n": 0}
    original_save = reg.save

    def counting_save() -> None:
        calls["n"] += 1
        original_save()

    monkeypatch.setattr(reg, "save", counting_save)

    content = f"{ISOQUERCITRIN} Isoquercitrin\n{RUTIN} Rutin\n".encode()
    prepare_library(content, "shared.smi", reg, tcm_mode=True)

    # 2 primaries + 1 shared aglycone -> add_ligand saves 3 times, plus exactly
    # one final save that captures the merged provenance.
    assert calls["n"] == 4, (
        f"expected 3 add_ligand saves + 1 final save, saw {calls['n']} "
        "(a per-merge save would make this grow with the library size)"
    )


def test_original_ligands_have_no_parents(settings) -> None:
    """An original molecule carries an empty ``parent_ids``, never a stray parent."""
    reg = _registry(settings)
    lib = prepare_library(b"CCO ethanol\n", "x.smi", reg)
    ligand = reg.ligands[lib.ligand_ids[0]]
    assert ligand.parent_ids == []
    assert ligand.parent_id is None


def test_qc_profile_defaults_are_backward_compatible() -> None:
    """Old serialized ligands (no pH fields) must still validate."""
    qc = LigandQCProfile(heavy_atoms=10)
    assert qc.physiological_ph is None
    assert qc.net_charge == 0
    assert qc.protonation_changes == []
