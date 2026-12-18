"""Comprehensive unit & real-data tests for QC/algorithm upgrades migrated from 网药一键化."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from dockstudio.analysis.crystal import crystal_pose_rmsd, same_heavy_graph
from dockstudio.analysis.interactions import (
    compare_pose_to_reference_interactions,
    compute_interaction_tanimoto,
)
from dockstudio.analysis.md_export import (
    check_ligand_for_md,
    check_receptor_for_md,
    export_md_bundle,
)
from dockstudio.analysis.md_qc import (
    aggregate_replicas,
    analyze_md,
    detect_equilibration,
)
from dockstudio.analysis.pockets import evaluate_docking_tier, transfer_site_from_reference
from dockstudio.analysis.posecheck import check_pose, extract_posebusters_checks
from dockstudio.analysis.receptor_profile import profile_receptor
from dockstudio.analysis.scoring_rigor import (
    compute_multiseed_convergence,
    evaluate_multiseed_convergence,
)
from dockstudio.models import DockingError, Interaction
from dockstudio.prep.ligand import prepare_ring_conformer_ligands
from dockstudio.prep.tcm import (
    _apply_physiological_ph,
    _protonation_plan,
    generate_ring_conformers,
    scan_pains_and_tcm_alerts,
)

GOLDEN_DIR = Path(__file__).resolve().parent / "fixtures" / "golden"
REAL_MKK4_MD_DIR = Path(
    "/Users/kui/Documents/虚拟筛选/mkk4/results/mkk4_vendor_flavonoids_md_20261202/systems/kaempferol_7_rha/analysis"
)


# ---------------------------------------------------------------------------
# P0-1: PoseBusters strict boolean & NaN guard
# ---------------------------------------------------------------------------


def test_extract_posebusters_checks_rejects_nan_string_and_incomplete() -> None:
    good = {f"rule_{i}": True for i in range(18)}
    good["rmsd_within_threshold"] = float("nan")  # rmsd columns are skipped
    parsed = extract_posebusters_checks(good, expected_min=18)
    assert len(parsed) == 18 and all(parsed.values())

    with_nan = dict(good)
    with_nan["bond_lengths"] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        extract_posebusters_checks(with_nan, expected_min=18)

    with_str_false = dict(good)
    with_str_false["internal_clash"] = "False"
    with pytest.raises(ValueError, match="非布尔"):
        extract_posebusters_checks(with_str_false, expected_min=18)

    too_few = {f"rule_{i}": True for i in range(5)}
    with pytest.raises(ValueError, match="不完整"):
        extract_posebusters_checks(too_few, expected_min=18)


def test_check_pose_degrades_loudly_when_posebusters_returns_nan(tmp_path: Path) -> None:
    import pandas as pd

    sdf = tmp_path / "pose_1.sdf"
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    sdf.write_text(Chem.MolToMolBlock(mol) + "\n$$$$\n", encoding="utf-8")

    bad_df = pd.DataFrame([{"mol_pred_loaded": True, "bond_lengths": float("nan")}])
    with patch("posebusters.PoseBusters.bust", return_value=bad_df):
        res = check_pose(sdf, use_posebusters=True)
    assert res.source == "builtin"
    assert res.degraded_reason is not None
    assert "NaN" in res.degraded_reason


# ---------------------------------------------------------------------------
# P0-2: RMSD heavy-graph isomorphism + strict multi-seed convergence
# ---------------------------------------------------------------------------


def test_same_heavy_graph_blocks_substructure_zero_rmsd(tmp_path: Path) -> None:
    aspirin = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    benzene = Chem.MolFromSmiles("c1ccccc1")
    AllChem.EmbedMolecule(aspirin, randomSeed=42)
    # Extract benzene coordinates matching aspirin's ring atoms
    ring = aspirin.GetSubstructMatch(benzene)
    conf_b = Chem.Conformer(len(ring))
    conf_a = aspirin.GetConformer()
    for i, aidx in enumerate(ring):
        conf_b.SetAtomPosition(i, conf_a.GetAtomPosition(aidx))
    benzene.AddConformer(conf_b, assignId=True)

    assert not same_heavy_graph(aspirin, benzene)
    crys_p = tmp_path / "crystal.sdf"
    probe_p = tmp_path / "probe.sdf"
    crys_p.write_text(Chem.MolToMolBlock(aspirin) + "\n$$$$\n", encoding="utf-8")
    probe_p.write_text(Chem.MolToMolBlock(benzene) + "\n$$$$\n", encoding="utf-8")

    res = crystal_pose_rmsd(crys_p, probe_p)
    assert res.inplace_rmsd is None
    assert res.superposed_rmsd is None


def test_multiseed_convergence_rejects_outlier_and_duplicate_seeds() -> None:
    mol = Chem.RemoveHs(Chem.AddHs(Chem.MolFromSmiles("c1ccccc1")))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    pts = mol.GetConformer().GetPositions()

    # 2 poses overlap (0 Å), 3rd pose shifted by 2.5 Å -> pairwise mean = 1.667 < 2.0, max = 2.5 > 2.0
    m_far = Chem.Mol(mol)
    for i, pt in enumerate(pts + np.array([2.5, 0.0, 0.0])):
        m_far.GetConformer().SetAtomPosition(i, pt)

    _mean_aff, _std_aff, mean_rmsd, is_conv = compute_multiseed_convergence(
        [mol, Chem.Mol(mol), m_far], [-7.5, -7.5, -7.5], max_rmsd_seed=2.0
    )
    assert mean_rmsd < 2.0
    assert is_conv is False  # caught by max_rmsd > 2.0

    # Duplicate seeds [42, 42, 42] must fail when seeds are supplied
    _ma, _sa, _mr, conv_dup = compute_multiseed_convergence(
        [mol, Chem.Mol(mol), Chem.Mol(mol)],
        [-7.5, -7.5, -7.5],
        seeds=[42, 42, 42],
        min_distinct_seeds=3,
    )
    assert conv_dup is False

    # Single seed cannot pass strict evaluate_multiseed_convergence
    strict_single = evaluate_multiseed_convergence([mol], [-7.5], min_distinct_seeds=2)
    assert strict_single["is_converged"] is False
    assert "insufficient" in strict_single["reason"]


# ---------------------------------------------------------------------------
# P0-3 & P1-4 & P2: Vicinal diamine pH, invariant guard, ring conformers, warheads
# ---------------------------------------------------------------------------


def test_vicinal_diamine_single_protonation_and_long_diamine_double() -> None:
    ethylenediamine = Chem.MolFromSmiles("NCCN")
    plan_en = _protonation_plan(ethylenediamine, 7.4)
    assert len(plan_en) == 1
    assert Chem.GetFormalCharge(_apply_physiological_ph(ethylenediamine, 7.4)) == 1

    piperazine = Chem.MolFromSmiles("C1CNCCN1")
    assert Chem.GetFormalCharge(_apply_physiological_ph(piperazine, 7.4)) == 1

    hexanediamine = Chem.MolFromSmiles("NCCCCCCN")
    plan_hex = _protonation_plan(hexanediamine, 7.4)
    assert len(plan_hex) == 2
    assert Chem.GetFormalCharge(_apply_physiological_ph(hexanediamine, 7.4)) == 2


def test_covalent_warhead_peptide_alerts_and_ring_conformers(tmp_path: Path) -> None:
    ibrutinib_like = Chem.MolFromSmiles("C=CC(=O)N1CCCC(n2nc(-c3ccc(Oc4ccccc4)cc3)c3c(N)ncnc32)C1")
    prof = scan_pains_and_tcm_alerts(ibrutinib_like)
    assert any("丙烯酰胺" in w for w in prof.covalent_warheads)
    assert prof.is_peptide is False

    tetrapeptide = Chem.MolFromSmiles("CC(N)C(=O)NC(C)C(=O)NC(C)C(=O)NC(C)C(=O)O")
    prof_pep = scan_pains_and_tcm_alerts(tetrapeptide)
    assert prof_pep.is_peptide is True

    # Non-aromatic ring conformer diversity on a sugar-bearing natural product (salicin)
    salicin_smi = "OC[C@H]1O[C@@H](Oc2ccccc2CO)[C@H](O)[C@@H](O)[C@@H]1O"
    confs, rel_e, _note = generate_ring_conformers(
        Chem.MolFromSmiles(salicin_smi), max_confs=3, n_try=30, e_window=5.0, rmsd_cut=0.1, seed=42
    )
    assert len(confs) >= 1
    assert rel_e[0] == 0.0

    # Cyclohexane-substituted scaffold reliably yields multiple ring puckers within 3 kcal/mol
    ring_smi = "O=C(O)C1CCCCC1c1ccccc1"
    prepped = prepare_ring_conformer_ligands(
        ring_smi, "cy_benz", tmp_path / "rc", max_ring_confs=3, rmsd_cut=0.15, seed=42
    )
    assert len(prepped) >= 2
    assert prepped[0].derivative_type == "original"
    assert all(Path(p.pdbqt_path).is_file() for p in prepped)
    assert all("G0" not in Path(p.pdbqt_path).read_text(encoding="utf-8") for p in prepped)


# ---------------------------------------------------------------------------
# P1-5: Homologous binding site transfer (real HIV-1 protease PDBs) & tier rules
# ---------------------------------------------------------------------------


def _het_center(pdb_path: Path, resname: str) -> tuple[float, float, float]:
    pts = []
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("HETATM") and line[17:20].strip() == resname:
            pts.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    arr = np.asarray(pts, dtype=float)
    return tuple(float(v) for v in arr.mean(axis=0))


def test_real_homologous_site_transfer_and_tier_rules() -> None:
    p_1hsg = GOLDEN_DIR / "1HSG.pdb"
    p_1hvr = GOLDEN_DIR / "1HVR.pdb"
    p_4dfr = GOLDEN_DIR / "4DFR.pdb"
    if not (p_1hsg.is_file() and p_1hvr.is_file() and p_4dfr.is_file()):
        pytest.skip("golden PDB fixtures missing")

    mk1_center = _het_center(p_1hsg, "MK1")
    xk2_center = _het_center(p_1hvr, "XK2")

    res = transfer_site_from_reference(p_1hvr, p_1hsg, mk1_center, max_ca_rmsd=2.0, min_coverage=0.7)
    assert res["accepted"] is True
    assert res["evidence"] == "A"
    assert res["pocket_ca_rmsd_A"] < 1.5
    assert res["pocket_coverage"] >= 0.9
    dist_to_true_xk2 = math.dist(res["box"].center, xk2_center)
    assert dist_to_true_xk2 < 2.0

    # Non-homologous protein must be rejected
    bad = transfer_site_from_reference(p_4dfr, p_1hsg, mk1_center)
    assert bad["accepted"] is False

    tier_a_high = evaluate_docking_tier(
        "A",
        {"protocol_rmsd": 1.1, "seed_max_rmsd": 0.8, "cross_score_rmsd": 1.4, "pose_valid": True},
    )
    assert tier_a_high["tier"] == "高"

    tier_c_med = evaluate_docking_tier(
        "C",
        {
            "protocol_rmsd": 1.5,
            "seed_max_rmsd": 1.1,
            "cross_score_rmsd": 1.8,
            "pose_valid": True,
            "pocket_best_is_rank1": True,
            "pocket_lead_kcal": 1.4,
        },
    )
    assert tier_c_med["tier"] == "中"

    tier_d = evaluate_docking_tier("D", {})
    assert tier_d["tier"] == "仅探索"


# ---------------------------------------------------------------------------
# P1-6: Receptor pocket-level checks (mutation, backbone break, AlphaFold pLDDT)
# ---------------------------------------------------------------------------


def test_receptor_profile_detects_mutations_breaks_and_low_plddt(tmp_path: Path) -> None:
    pdb_text = "TITLE     ALPHAFOLD MONOMER V2.0 PREDICTION FOR KINASE\nEXPDTA    THEORETICAL MODEL\nSEQADV TEST ALA A   12  UNP  P00000    GLY    12 ENGINEERED MUTATION\nREMARK 465     GLY A    14\nATOM      1  N   ALA A  12      10.000  10.000  10.000  1.00 42.00           N\nATOM      2  CA  ALA A  12      11.400  10.000  10.000  1.00 42.00           C\nATOM      3  C   ALA A  12      12.000  11.300  10.000  1.00 42.00           C\nATOM      4  N   SER A  13      12.800  11.800  10.000  1.00 45.00           N\nATOM      5  CA  SER A  13      13.600  12.400  10.000  1.00 45.00           C\nATOM      6  C   SER A  13      14.200  13.200  10.000  1.00 45.00           C\nATOM      7  N   VAL A  15      18.500  13.200  10.000  1.00 48.00           N\nATOM      8  CA  VAL A  15      19.800  13.200  10.000  1.00 48.00           C\nEND"
    p = tmp_path / "af_mut_break.pdb"
    p.write_text(pdb_text, encoding="utf-8")
    prof = profile_receptor(p, box_center=(13.5, 12.0, 10.0), box_size=(16.0, 16.0, 16.0))
    assert prof["header"]["is_predicted"] is True
    assert len(prof["pocket_mutations"]) == 1
    assert len(prof["pocket_breaks"]) == 1
    assert prof["pocket_mean_plddt"] is not None and prof["pocket_mean_plddt"] < 50.0
    assert prof["severity"] == "critical"
    assert any("POCKET_MUTATION" in w for w in prof["warnings"])
    assert any("POCKET_BACKBONE_BREAK" in w for w in prof["warnings"])
    assert any("CRITICAL_LOW_POCKET_PLDDT" in w for w in prof["warnings"])


# ---------------------------------------------------------------------------
# P1-7: Interaction Tanimoto overlap (synthetic + real 1HSG PLIP)
# ---------------------------------------------------------------------------


def test_compute_interaction_tanimoto_exact_and_real_1hsg(tmp_path: Path) -> None:
    q = [
        Interaction(type="hydrogen_bond", residue="ASP25:A", distance=2.8),
        Interaction(type="hydrophobic", residue="ILE50:A", distance=3.6),
    ]
    r = [
        Interaction(type="hydrogen_bond", residue="ASP25A", distance=2.9),
        Interaction(type="salt_bridge", residue="ARG8:A", distance=3.4),
    ]
    ov = compute_interaction_tanimoto(q, r)
    assert ov["status"] == "ok"
    assert ov["residue_tanimoto"] == pytest.approx(1 / 3, abs=1e-4)
    assert ov["typed_tanimoto"] == pytest.approx(1 / 3, abs=1e-4)
    assert ov["shared_residues"] == ["ASP25:A"]

    empty = compute_interaction_tanimoto(q, [])
    assert empty["status"] == "empty_reference"
    assert empty["residue_tanimoto"] is None

    # Real 1HSG self-comparison via PLIP/builtin
    p_1hsg = GOLDEN_DIR / "1HSG.pdb"
    if p_1hsg.is_file():
        mk1_lines = [
            l
            for l in p_1hsg.read_text(encoding="utf-8", errors="replace").splitlines()
            if l.startswith("HETATM") and l[17:20].strip() == "MK1"
        ]
        lig_pdb = tmp_path / "mk1.pdb"
        lig_pdb.write_text("\n".join(mk1_lines) + "\nEND\n", encoding="utf-8")
        mk1_mol = Chem.MolFromPDBBlock(lig_pdb.read_text(encoding="utf-8"), sanitize=False)
        mk1_sdf = tmp_path / "mk1.sdf"
        mk1_sdf.write_text(Chem.MolToMolBlock(mk1_mol) + "\n$$$$\n", encoding="utf-8")
        real_ov = compare_pose_to_reference_interactions(
            p_1hsg, mk1_sdf, mk1_sdf, tmp_path / "plip_cmp", use_plip=True
        )
        if real_ov["status"] == "ok":
            assert real_ov["residue_tanimoto"] == 1.0


# ---------------------------------------------------------------------------
# P1-8: MD receptor prerequisite check + Chodera equilibration + real MKK4 CSV
# ---------------------------------------------------------------------------


def test_md_receptor_and_ligand_gates(tmp_path: Path) -> None:
    pdb_text = "TITLE     TRANSMEMBRANE CHANNEL PROTEIN WITH HEME AND LONG GAP\nATOM      1  N   MET A   1      10.000  10.000  10.000  1.00 20.00           N\nATOM      2  CA  MET A   1      11.400  10.000  10.000  1.00 20.00           C\nATOM      3  C   MET A   1      12.000  11.300  10.000  1.00 20.00           C\nATOM      4  N   ALA A  30      25.000  11.300  10.000  1.00 20.00           N\nATOM      5  CA  ALA A  30      26.400  11.300  10.000  1.00 20.00           C\nHETATM    6 FE   HEM A 200      15.000  15.000  15.000  1.00 20.00          FE\nEND"
    rec = tmp_path / "membrane_heme.pdb"
    rec.write_text(pdb_text, encoding="utf-8")
    readiness = check_receptor_for_md(rec)
    assert readiness["ready"] is False
    assert readiness["membrane_suspected"] is True
    assert len(readiness["long_gaps"]) == 1
    assert any("HEM" in b for b in readiness["blockers"])

    boron = Chem.AddHs(Chem.MolFromSmiles("OB(O)c1ccccc1"))
    AllChem.EmbedMolecule(boron, randomSeed=42)
    b_sdf = tmp_path / "boron.sdf"
    b_sdf.write_text(Chem.MolToMolBlock(boron) + "\n$$$$\n", encoding="utf-8")
    _m, probs = check_ligand_for_md(b_sdf, gate="warn")
    assert any("OpenFF" in p for p in probs)

    with pytest.raises(DockingError, match="MD 受体前置检查"):
        export_md_bundle(rec, [b_sdf], tmp_path / "md_blocked", gate="warn", strict_receptor_gate=True)


def test_chodera_equilibration_synthetic_and_real_mkk4() -> None:
    # Transient drift [0..49] followed by stationary AR(1) around 2.0
    rng = np.random.default_rng(20261218)
    drift = np.linspace(0.2, 2.0, 50)
    stat = [2.0]
    for _ in range(249):
        stat.append(2.0 + 0.6 * (stat[-1] - 2.0) + 0.1 * float(rng.normal()))
    series = np.concatenate([drift, np.asarray(stat)])
    times = np.arange(len(series)) * 0.05

    eq = detect_equilibration(series, times)
    assert eq["status"] == "estimated"
    assert 35 <= eq["t0_idx"] <= 80
    assert eq["g"] > 1.5
    assert eq["neff"] < len(series)
    assert abs(eq["mean"] - 2.0) < 0.15

    # Cross-replica t-distribution 95% CI
    agg = aggregate_replicas([1.95, 2.02, 2.08])
    assert agg["n_replicas"] == 3
    assert agg["ci95_low"] < agg["mean"] < agg["ci95_high"]

    # Degenerate constant sequence must refuse g/Neff fabrication
    const_eq = detect_equilibration(np.ones(30))
    assert const_eq["status"] == "descriptive_only"

    # Real MKK4 20ns kaempferol_7_rha trajectory
    rmsf_csv = REAL_MKK4_MD_DIR / "ca_rmsf.csv"
    ts_csv = REAL_MKK4_MD_DIR / "timeseries.csv"
    if rmsf_csv.is_file() and ts_csv.is_file():
        report = analyze_md(rmsf_csv, ts_csv)
        assert "equilibration" in report
        assert report["equilibration"]["lig_rmsd_A"]["status"] == "estimated"
        assert report["equilibration"]["lig_rmsd_A"]["neff"] > 1
