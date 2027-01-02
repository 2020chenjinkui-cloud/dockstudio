"""Tests for rebuilt v2.3.0 interactive offline HTML delivery pages."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from dockstudio.analysis.report import build_offline_review_bundle, generate_report
from dockstudio.models import Box, DockJobRequest, DockParams, DockResult, Pose, Project

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_htvs_viewer_extracts_contacts_from_pdbqt_even_without_plip_and_finds_cocrystal(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "screen_run"
    poses_dir = run_dir / "poses"
    prep_dir = tmp_path / "prep_1hsg" / "deadbeef"
    poses_dir.mkdir(parents=True)
    prep_dir.mkdir(parents=True)

    # Place a real protein + fake PDBQT with matching coordinates
    pdb_text = (FIXTURES / "1HSG.pdb").read_text(encoding="utf-8")
    pdbqt_lines = [
        f"{ln[:54]:<54s}    0.000 {ln[76:78].strip() or ln[12:16].strip()[0]:>2s}"
        for ln in pdb_text.splitlines()
        if ln.startswith("ATOM  ") and len(ln) >= 54
    ]
    (run_dir / "receptor.pdbqt").write_text("\n".join(pdbqt_lines) + "\n", encoding="utf-8")

    # Place co-crystal SDF inside sibling prep_*/*/ directory (mirrors real DockStudio layout)
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccc(O)cc1"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    # Translate phenol near ASP25:A coordinates from 1HSG
    atom_line = next(ln for ln in pdb_text.splitlines() if ln.startswith("ATOM  ") and "ASP" in ln)
    tx, ty, tz = float(atom_line[30:38]) + 2.8, float(atom_line[38:46]), float(atom_line[46:54])
    conf = mol.GetConformer()
    c0 = conf.GetAtomPosition(0)
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x - c0.x + tx, p.y - c0.y + ty, p.z - c0.z + tz))
    sdf_block = Chem.MolToMolBlock(Chem.RemoveHs(mol)) + "$$$$\n"
    (poses_dir / "pose_lig1.sdf").write_text(sdf_block, encoding="utf-8")
    (prep_dir / "cocrystal_MK1_B.sdf").write_text(sdf_block, encoding="utf-8")

    (run_dir / "screening_results.csv").write_text(
        "Rank,Ligand_ID,Ligand_Name,Affinity_Mean_kcal_mol,ECR_Score,SMILES,Best_Pose_Path\n"
        "1,lig1,Phenol,-6.5,0.8,Oc1ccccc1,poses/pose_lig1.sdf\n",
        encoding="utf-8-sig",
    )

    info = build_offline_review_bundle(run_dir, top_n=5, compute_plip=False, with_2d=True)
    assert info["has_cocrystal"] is True
    html_text = Path(info["hit_viewer_html"]).read_text(encoding="utf-8")
    meta = json.loads(
        re.search(r'<script type="application/json" id="hitsMeta">(.*?)</script>', html_text, re.DOTALL).group(1)
    )
    hit = meta["hits"][0]
    assert len(hit["contacts"]) >= 1, "Expected geometric contacts even with PDBQT + compute_plip=False"
    assert any(c.get("p_coords") and c.get("l_coords") for c in hit["contacts"])
    assert "btnLoadCocrystal" in html_text
    assert "scatterModal" in html_text
    assert "addDashedCylinder" in html_text


def test_single_report_inlines_all_poses_and_interactive_hud(tmp_path: Path) -> None:
    rec = tmp_path / "rec.pdb"
    rec.write_text(
        "ATOM      1  CA  ALA A   1       1.0   2.0   3.0  1.00  0.00           C\nEND\n",
        encoding="utf-8",
    )
    p1 = tmp_path / "pose_1.sdf"
    p2 = tmp_path / "pose_2.sdf"
    cryst = tmp_path / "crystal.sdf"
    for p in (p1, p2, cryst):
        p.write_text("p\n  DockStudio\n\n  0  0  0\nM  END\n$$$$\n", encoding="utf-8")

    html = generate_report(
        project=Project(id="p", name="TestProj", path=str(tmp_path), created_at=datetime.now()),
        request=DockJobRequest(receptor_id="r", ligand_id="l", box=Box(center=(0, 0, 0), size=(20, 20, 20))),
        result=DockResult(
            engine="vina",
            engine_version="1.2.7",
            params=DockParams(exhaustiveness=8, num_modes=2, seed=42),
            box=Box(center=(0, 0, 0), size=(20, 20, 20)),
            poses=[Pose(index=1, affinity=-9.5), Pose(index=2, affinity=-8.8)],
            run_dir=str(tmp_path),
        ),
        pose_analyses=[],
        receptor_pdb_path=rec,
        pose_sdf_paths=[p1, p2],
        receptor_name="1HSG",
        ligand_name="MK1",
        crystal_sdf_path=cryst,
    )
    for token in (
        "posePills",
        "rShowDocked",
        "rShowRef",
        "rContacts",
        "rLabels",
        "rShowPocket",
        "rRecStyle",
        "rTheme",
        "rPng",
        "crystalSDF",
        "allPoses",
        "addDashedCylinder",
    ):
        assert token in html, f"missing {token}"
    assert "data-pose-idx=\"1\"" in html and "data-pose-idx=\"2\"" in html
