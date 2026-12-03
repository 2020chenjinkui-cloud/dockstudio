"""Tests for P2-13: cross-validate matrix & --flex-residues / --gpu-id screen wiring."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from dockstudio.analysis.cross_validate import (
    build_cross_matrix,
    load_run_table,
    write_cross_matrix,
)
from dockstudio.cli import main as cli_main
from dockstudio.core.screen_runner import SCREENING_RESULTS_CSV_COLUMNS, ScreeningRunner
from dockstudio.models import (
    Box,
    DockParams,
    DockResult,
    Pose,
    PreparedLigand,
    PreparedReceptor,
    ScreeningConfig,
    parse_flex_residues,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _write_screening_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SCREENING_RESULTS_CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            full = {col: "" for col in SCREENING_RESULTS_CSV_COLUMNS}
            full.update(row)
            writer.writerow(full)


def test_cross_validate_matrix_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_a = tmp_path / "run_8yp5"
    run_b = tmp_path / "run_3aln"
    common_rows_a = [
        {
            "Rank": "1",
            "Ligand_ID": "MOL_1",
            "Ligand_Name": "Kaempferol-7-rha",
            "Affinity_Mean_kcal_mol": "-9.2",
            "CNN_Score": "0.85",
            "Anchor_Match_Ratio": "1.0",
            "PLIP_Anchor_HBonds": "2",
            "PLIP_Motif_Score": "1.0",
            "PLIP_Bidentate_Hit": "1",
            "ECR_Rank": "1",
            "InChIKey": "AAAAAAAAAAAAAA-BBBBBBBBBB-N",
        },
        {
            "Rank": "2",
            "Ligand_ID": "MOL_2",
            "Ligand_Name": "Quercetin",
            "Affinity_Mean_kcal_mol": "-8.1",
            "CNN_Score": "0.62",
            "Anchor_Match_Ratio": "0.5",
            "PLIP_Anchor_HBonds": "1",
            "PLIP_Motif_Score": "0.5",
            "PLIP_Bidentate_Hit": "0",
            "ECR_Rank": "2",
            "InChIKey": "CCCCCCCCCCCCCC-DDDDDDDDDD-N",
        },
    ]
    common_rows_b = [
        {
            "Rank": "1",
            "Ligand_ID": "MOL_1",
            "Ligand_Name": "Kaempferol-7-rha",
            "Affinity_Mean_kcal_mol": "-8.9",
            "CNN_Score": "0.82",
            "Anchor_Match_Ratio": "1.0",
            "PLIP_Anchor_HBonds": "2",
            "PLIP_Motif_Score": "1.0",
            "PLIP_Bidentate_Hit": "1",
            "ECR_Rank": "1",
            "InChIKey": "AAAAAAAAAAAAAA-ZZZZZZZZZZ-N",
        },
        {
            "Rank": "2",
            "Ligand_ID": "MOL_2",
            "Ligand_Name": "Quercetin",
            "Affinity_Mean_kcal_mol": "-6.2",
            "CNN_Score": "0.45",
            "Anchor_Match_Ratio": "0.0",
            "PLIP_Anchor_HBonds": "0",
            "PLIP_Motif_Score": "0.0",
            "PLIP_Bidentate_Hit": "0",
            "ECR_Rank": "2",
            "InChIKey": "CCCCCCCCCCCCCC-YYYYYYYYYY-N",
        },
    ]
    _write_screening_csv(run_a / "screening_results.csv", common_rows_a)
    _write_screening_csv(run_b / "screening_results.csv", common_rows_b)

    t1 = load_run_table("8YP5", run_a)
    t2 = load_run_table("3ALN", run_b)
    matrix, summary = build_cross_matrix([t1, t2], top_n=2, max_affinity_spread=0.5)
    by_name = {r["name"]: r for r in matrix}
    assert by_name["Kaempferol-7-rha"]["consistent"] is True
    assert by_name["Quercetin"]["consistent"] is False
    assert summary["bidentate_retention"] == 1.0

    out_dir = tmp_path / "cv_out"
    csv_p, json_p = write_cross_matrix(matrix, summary, out_dir)
    assert csv_p.is_file() and json_p.is_file()

    rc = cli_main(
        [
            "cross-validate",
            "--run",
            f"8YP5={run_a}",
            "--run",
            f"3ALN={run_b}",
            "--out",
            str(out_dir / "cli"),
            "--top-n",
            "2",
            "--json",
        ]
    )
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["summary"]["n_union"] == 2


def test_parse_flex_residues_validation() -> None:
    assert parse_flex_residues("A:181, A:247") == ["A:181", "A:247"]
    assert parse_flex_residues(["a:42", "B:99A"]) == ["A:42", "B:99A"]
    assert parse_flex_residues("") == []
    with pytest.raises(ValueError):
        parse_flex_residues("BADSPEC")
    with pytest.raises(ValueError):
        parse_flex_residues([f"A:{i}" for i in range(1, 12)])


def test_screening_runner_flex_residues_and_gpu_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    rec_pdb = FIXTURES / "1HSG.pdb"
    protein_pdb = rec_dir / "receptor_protein.pdb"
    protein_pdb.write_text(
        "\n".join(l for l in rec_pdb.read_text().splitlines() if l.startswith("ATOM  "))
        + "\nEND\n",
        encoding="utf-8",
    )
    (rec_dir / "original.pdb").write_bytes(rec_pdb.read_bytes())
    rec_pdbqt = rec_dir / "receptor.pdbqt"
    rec_pdbqt.write_text(
        "ATOM      1  N   PRO A   1       1.000   1.000   1.000  1.00  0.00     0.000 N \n",
        encoding="utf-8",
    )

    flex_out_pdbqt = rec_dir / "variant_rigid.pdbqt"
    flex_out_flex = rec_dir / "variant_flex.pdbqt"
    flex_out_pdbqt.write_text(rec_pdbqt.read_text(), encoding="utf-8")
    flex_out_flex.write_text("BEGIN_RES ARG A 8\nEND_RES ARG A 8\n", encoding="utf-8")

    lig_pdbqt = tmp_path / "lig1.pdbqt"
    lig_pdbqt.write_text(
        "ROOT\nATOM      1  C   LIG A   1       1.000   1.000   1.000  0.000 C \nENDROOT\nTORSDOF 0\n",
        encoding="utf-8",
    )

    class _FakeEngine:
        class _M:
            name = "vina"
            supports_batch_ligands = False

        manifest = _M()

        def __init__(self):
            self.dock_calls: list[dict] = []

        def is_available(self):
            return True, "ok"

        def dock(self, receptor_pdbqt, ligand_pdbqt, box, params, work_dir, flex_pdbqt=None):
            self.dock_calls.append({"receptor": str(receptor_pdbqt), "flex": str(flex_pdbqt)})
            work_dir.mkdir(parents=True, exist_ok=True)
            out_file = work_dir / "out.pdbqt"
            out_file.write_text("MODEL 1\nENDMDL\n", encoding="utf-8")
            return DockResult(
                engine="vina",
                engine_version="1.2.7",
                params=params,
                box=box,
                poses=[Pose(index=1, affinity=-8.0, rmsd_lb=0.0, rmsd_ub=0.0, file=str(out_file))],
                run_dir=str(work_dir),
            )

    fake_engine = _FakeEngine()
    variant = PreparedReceptor(
        id="var1",
        pdbqt_path=str(flex_out_pdbqt),
        original_path=str(rec_dir / "original.pdb"),
        chains=["A"],
        flex_residues=["A:8"],
        flex_pdbqt_path=str(flex_out_flex),
    )
    cfg = ScreeningConfig(
        receptor_id="1HSG",
        library_id="test",
        box=Box(center=(16.0, 25.0, 4.0), size=(22.5, 22.5, 22.5)),
        gpu_id="0",
        flex_residues=["A:8"],
    )
    with patch("dockstudio.prep.receptor.prepare_flex_variant", return_value=variant) as mock_flex:
        runner = ScreeningRunner(
            config=cfg,
            receptor_pdbqt=rec_pdbqt,
            protein_pdb=protein_pdb,
            ligands=[
                PreparedLigand(id="L1", source="smiles", pdbqt_path=str(lig_pdbqt), name="L1")
            ],
            out_dir=tmp_path / "run_out",
            engine=fake_engine,
        )
    assert mock_flex.called
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    assert runner.flex_pdbqt == flex_out_flex

    res = runner._dock_single_safe(runner.ligand_dict["L1"], cfg.box, DockParams(), tmp_path / "d1")
    assert res.poses
    assert fake_engine.dock_calls[-1]["flex"] == str(flex_out_flex)
    conf_txt = runner._conf_text(box=cfg.box, seed_val=42, workers_val=4)
    assert "gpu_id = 0" in conf_txt
    assert "flex_residues = A:8" in conf_txt
