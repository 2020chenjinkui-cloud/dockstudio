"""P1.5 §9.2.2: Geometry defect hard gate & implicit-solvent strain decoupling."""

from __future__ import annotations

from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from dockstudio.analysis.posecheck import check_pose, geometry_defect_gate_status
from dockstudio.analysis.scoring_rigor import (
    STRAIN_MODE_PENALTY,
    STRAIN_MODE_VETO,
    evaluate_solvent_strain,
    evaluate_strain_verdict,
    is_polyhydroxy_or_sugar,
)
from dockstudio.models import (
    STRAIN_METHOD_SOFT,
    STRAIN_METHOD_VACUUM,
    STRAIN_SOLVENT_NONE,
    STRAIN_SOLVENT_OBC2,
    STRAIN_SOLVENT_SOFT,
)

QUERCETIN_7_RHA = (
    "C[C@@H]1O[C@@H](Oc2cc(O)c3c(=O)c(O)c(-c4ccc(O)c(O)c4)oc3c2)[C@H](O)[C@H](O)[C@H]1O"
)
KAEMPFEROL_7_RHA = "C[C@@H]1O[C@@H](Oc2cc(O)c3c(=O)c(O)c(-c4ccc(O)cc4)oc3c2)[C@H](O)[C@H](O)[C@H]1O"
IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
VIRGINIAMYCIN_M1 = (
    "CC1=C\\[C@@H](O)CC(=O)Cc2nc(co2)C(=O)N2CCC=C2C(=O)O[C@H](C(C)C)[C@H](C)/C=C/C(=O)NC\\C=C\\1"
)


def _embed(smiles: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    return mol


def test_sugar_and_polyhydroxy_detection_distinguishes_glycosides_from_ibuprofen() -> None:
    q_mol = Chem.MolFromSmiles(QUERCETIN_7_RHA)
    k_mol = Chem.MolFromSmiles(KAEMPFEROL_7_RHA)
    ibu_mol = Chem.MolFromSmiles(IBUPROFEN)

    assert is_polyhydroxy_or_sugar(q_mol, "glycoside") is True
    assert is_polyhydroxy_or_sugar(k_mol, "glycoside") is True
    assert is_polyhydroxy_or_sugar(ibu_mol, "glycoside") is False
    assert is_polyhydroxy_or_sugar(None, "glycoside") is False


def test_glycosides_survive_under_obc2_or_soft_without_affinity_penalty() -> None:
    for smiles in (QUERCETIN_7_RHA, KAEMPFEROL_7_RHA):
        mol = _embed(smiles)
        strain_e, corr_aff, _, method, soft_exempt = evaluate_solvent_strain(
            mol,
            global_min_energy=-99999.0,  # force large vacuum delta if not soft-exempt
            affinity=-10.44,
            high_strain_threshold=8.0,
            strain_solvent=STRAIN_SOLVENT_OBC2,
            strain_mode=STRAIN_MODE_PENALTY,
            chemotype="glycoside",
        )
        assert method in (STRAIN_METHOD_SOFT, "obc2")
        if method == STRAIN_METHOD_SOFT:
            assert soft_exempt is True
            assert corr_aff == pytest.approx(-10.44)
        verdict = evaluate_strain_verdict(
            strain_e,
            mode=STRAIN_MODE_PENALTY,
            threshold=8.0,
            hard_cap=16.0,
            soft_exempt=soft_exempt,
        )
        assert verdict.is_strain_ok is True
        assert verdict.reason is None


def test_strain_solvent_none_and_veto_preserve_legacy_behavior() -> None:
    mol = _embed(KAEMPFEROL_7_RHA)
    # Explicit none -> vacuum method, no soft exemption.
    strain_e, corr_aff, is_high, method, soft_exempt = evaluate_solvent_strain(
        mol,
        global_min_energy=-100.0,
        affinity=-10.0,
        high_strain_threshold=8.0,
        strain_solvent=STRAIN_SOLVENT_NONE,
        strain_mode=STRAIN_MODE_PENALTY,
        chemotype="glycoside",
    )
    assert method == STRAIN_METHOD_VACUUM
    assert soft_exempt is False
    assert is_high is True
    assert strain_e > 8.0
    assert corr_aff > -10.0

    # Veto mode stays strict even with strain_solvent=soft.
    _, _, _, _, veto_exempt = evaluate_solvent_strain(
        mol,
        global_min_energy=-100.0,
        affinity=-10.0,
        high_strain_threshold=8.0,
        strain_solvent=STRAIN_SOLVENT_SOFT,
        strain_mode=STRAIN_MODE_VETO,
        chemotype="glycoside",
    )
    assert veto_exempt is False


def test_broken_bond_and_aromatic_nonplanarity_are_caught_by_geometry_gate(tmp_path: Path) -> None:
    # 1. Broken bond (> 1.9 Å) on Virginiamycin M1 analog / chain
    mol_broken = _embed("CCCC")
    conf = mol_broken.GetConformer()
    conf.SetAtomPosition(0, (0.0, 0.0, 0.0))
    conf.SetAtomPosition(1, (19.04, 0.0, 0.0))
    sdf_broken = tmp_path / "broken.sdf"
    sdf_broken.write_text(Chem.MolToMolBlock(mol_broken), encoding="utf-8")
    chk_broken = check_pose(sdf_broken, use_posebusters=False)
    assert chk_broken.ok is False
    alerts_broken = [f"POSECHECK_{i.rule}: {i.message}" for i in chk_broken.issues]
    assert any("bond_length" in a for a in alerts_broken)
    assert geometry_defect_gate_status(alerts_broken) == "FAIL"

    # 2. Non-planar aromatic ring (> 0.15 Å deviation)
    mol_benz = _embed("c1ccccc1")
    conf_b = mol_benz.GetConformer()
    p0 = conf_b.GetAtomPosition(0)
    conf_b.SetAtomPosition(0, (p0.x, p0.y, p0.z + 0.6))
    sdf_benz = tmp_path / "distorted_ring.sdf"
    sdf_benz.write_text(Chem.MolToMolBlock(mol_benz), encoding="utf-8")
    chk_benz = check_pose(sdf_benz, use_posebusters=False)
    alerts_benz = [f"POSECHECK_{i.rule}: {i.message}" for i in chk_benz.issues]
    assert any("aromatic_planarity" in a for a in alerts_benz), alerts_benz
    assert geometry_defect_gate_status(alerts_benz) == "FAIL"

    # 3. Healthy pose passes
    assert geometry_defect_gate_status(["STRAIN_ENERGY_SOFT: deltaE=12.5"]) == "PASS"
