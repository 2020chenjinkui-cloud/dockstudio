"""Tests for P2-15 & §9.2.6: export-md, md-analyze dual-scope QC, and receptor cofactors."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from dockstudio.analysis.md_export import export_md_bundle
from dockstudio.analysis.md_qc import analyze_md, format_md_report
from dockstudio.cli import main as cli_main
from dockstudio.models import Box, DockingError
from dockstudio.prep.receptor import prepare_receptor

_SYNTHETIC_MG_CYS_PDB = """\
ATOM      1  N   MET A  80      10.000  10.000  10.000  1.00 20.00           N
ATOM      2  CA  MET A  80      11.400  10.000  10.000  1.00 20.00           C
ATOM      3  C   MET A  80      12.000  11.300  10.000  1.00 20.00           C
ATOM      4  O   MET A  80      11.400  12.400  10.000  1.00 20.00           O
ATOM      5  N   CYS A  81      25.000  20.000  20.000  1.00 20.00           N
ATOM      6  CA  CYS A  81      26.200  20.000  20.000  1.00 20.00           C
ATOM      7  SG  CYS A  81      27.000  21.200  20.000  1.00 20.00           S
ATOM      8  N   ASP A  82      20.000  20.000  20.000  1.00 20.00           N
ATOM      9  CA  ASP A  82      21.400  20.000  20.000  1.00 20.00           C
ATOM     10  OD1 ASP A  82      22.000  21.000  20.000  1.00 20.00           O
HETATM   11 MG    MG A 502      22.200  21.200  20.000  1.00 20.00          MG
HETATM   12  C1  ATP A 501      23.500  21.400  20.000  1.00 20.00           C
HETATM   13  C2  ATP A 501      25.200  21.300  20.000  1.00 20.00           C
HETATM   14  C3  ATP A 501      26.000  21.200  20.000  1.00 20.00           C
HETATM   15  C4  ATP A 501      23.500  22.800  20.000  1.00 20.00           C
HETATM   16  C5  ATP A 501      24.900  22.800  20.000  1.00 20.00           C
END
"""


def _write_good_and_broken_sdfs(tmp_path: Path) -> tuple[Path, Path]:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D

    good = Chem.MolFromSmiles("CCO")
    good = Chem.AddHs(good)
    AllChem.EmbedMolecule(good, randomSeed=42)
    good_p = tmp_path / "good.sdf"
    good_p.write_text(Chem.MolToMolBlock(good) + "\n$$$$\n", encoding="utf-8")

    # Stretched C-C bond (19.04 Å) triggers PoseCheck POSECHECK_GATE_ERROR
    bad = Chem.MolFromSmiles("CC")
    AllChem.EmbedMolecule(bad, randomSeed=42)
    conf = bad.GetConformer()
    conf.SetAtomPosition(0, Point3D(0.0, 0.0, 0.0))
    conf.SetAtomPosition(1, Point3D(19.04, 0.0, 0.0))
    bad_p = tmp_path / "stretched_19A.sdf"
    bad_p.write_text(Chem.MolToMolBlock(bad) + "\n$$$$\n", encoding="utf-8")
    return good_p, bad_p


def test_export_md_bundle_blocks_stretched_bond_and_writes_mapping(tmp_path: Path) -> None:
    rec_pdb = tmp_path / "mkk4_8yp5.pdb"
    rec_pdb.write_text(_SYNTHETIC_MG_CYS_PDB, encoding="utf-8")
    good_p, bad_p = _write_good_and_broken_sdfs(tmp_path)

    with pytest.raises(DockingError, match="MD 导出拦截"):
        export_md_bundle(rec_pdb, [good_p, bad_p], tmp_path / "md_err", gate="error")

    rc_err = cli_main(
        [
            "export-md",
            "--receptor",
            str(rec_pdb),
            "--ligands",
            str(good_p),
            str(bad_p),
            "--out",
            str(tmp_path / "md_cli_err"),
            "--posecheck-gate",
            "error",
        ]
    )
    assert rc_err == 1

    out_warn = tmp_path / "md_warn"
    rc_ok = cli_main(
        [
            "export-md",
            "--receptor",
            str(rec_pdb),
            "--ligands",
            str(good_p),
            str(bad_p),
            "--out",
            str(out_warn),
            "--posecheck-gate",
            "warn",
            "--json",
        ]
    )
    assert rc_ok == 0
    mapping = json.loads((out_warn / "residue_mapping.json").read_text(encoding="utf-8"))
    assert mapping["offset"] == 79
    assert (out_warn / "gmx_pbc_prep.sh").is_file()
    assert (out_warn / "mmpbsa.in").is_file()
    manifest = json.loads((out_warn / "md_bundle_manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_ligands_ok"] == 1
    assert manifest["n_ligands_blocked"] == 1


def test_md_analyze_dual_scope_synthetic_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rmsf_csv = tmp_path / "ca_rmsf.csv"
    with rmsf_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tpr_resid", "uniprot_resid", "resname", "rmsf_A"])
        w.writerow([1, 80, "MET", 4.00])  # N-terminus flexible
        w.writerow([99, 178, "GLU", 0.50])  # hinge
        w.writerow([102, 181, "MET", 0.50])  # hinge + core
        w.writerow([180, 259, "SER", 2.50])  # excluded loop
        w.writerow([221, 300, "ALA", 0.80])  # core
    ts_csv = tmp_path / "timeseries.csv"
    with ts_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_ns", "prot_bb_rmsd_A", "lig_rmsd_A", "prot_rg_A"])
        w.writerow([1, 5.0, 9.0, 9.0, 20.0])  # outside 10-20 ns window
        w.writerow([2, 12.0, 2.0, 1.5, 19.5])
        w.writerow([3, 18.0, 2.2, 1.7, 19.7])

    report = analyze_md(rmsf_csv, ts_csv)
    assert report["core_domain_rmsf_A"] < report["full_ca_rmsf_A"]
    assert report["hinge_rmsf_A"] == 0.5
    assert report["residue_offset"]["offset"] == 79
    assert report["full_bb_rmsd_A"] == 2.1
    assert "core_domain_rmsf_A" in format_md_report(report)

    rc = cli_main(["md-analyze", "--rmsf", str(rmsf_csv), "--timeseries", str(ts_csv), "--json"])
    assert rc == 0
    cli_report = json.loads(capsys.readouterr().out)
    assert cli_report["residue_offset"]["offset"] == 79


def test_md_analyze_real_mkk4_kaempferol_if_present() -> None:
    base = Path(
        "/Users/kui/Documents/虚拟筛选/mkk4/results/mkk4_vendor_flavonoids_md_20261202/systems/kaempferol_7_rha/analysis"
    )
    rmsf_csv = base / "ca_rmsf.csv"
    ts_csv = base / "timeseries.csv"
    if not rmsf_csv.is_file():
        pytest.skip("local MKK4 20ns MD analysis CSV not present on this host")
    report = analyze_md(rmsf_csv, ts_csv)
    assert report["core_domain_rmsf_A"] == pytest.approx(0.76, abs=0.01)
    assert report["residue_offset"]["offset"] == 79


def test_prepare_receptor_cofactor_warnings_and_keep_metals(tmp_path: Path) -> None:
    def _fake_meeko(_addh, out_pdbqt, *args, **kwargs):
        out_pdbqt.write_text(
            "ATOM      1  H   MET A  80      10.000  10.000  10.000  1.00  0.00     0.300 HD\nEND\n",
            encoding="utf-8",
        )

    def _fake_obabel(_clean, addh):
        addh.write_text(_SYNTHETIC_MG_CYS_PDB, encoding="utf-8")

    with (
        patch("dockstudio.prep.receptor._add_hydrogens", side_effect=_fake_obabel),
        patch("dockstudio.prep.receptor._run_meeko_receptor", side_effect=_fake_meeko),
    ):
        rec = prepare_receptor(
            _SYNTHETIC_MG_CYS_PDB.encode("utf-8"),
            "8yp5_like.pdb",
            tmp_path / "rec_out",
            box=Box(center=(23.5, 21.4, 20.0), size=(20.0, 20.0, 20.0)),
            allow_bad_res=True,
            keep_metals="auto",
        )

    assert rec.warnings
    assert any("CRITICAL_METAL" in w for w in rec.warnings)
    assert any("CRITICAL_COVALENT" in w for w in rec.warnings)
    assert any("KEEP_METALS" in w for w in rec.warnings)
    cof_json = Path(rec.pdbqt_path).parent / "receptor_cofactors.json"
    assert cof_json.is_file()
    cof = json.loads(cof_json.read_text(encoding="utf-8"))
    assert cof["severity"] == "critical"
    assert "MG A 502" in cof["kept_metals"]
    assert "HETATM" in Path(rec.pdbqt_path).read_text(encoding="utf-8")
