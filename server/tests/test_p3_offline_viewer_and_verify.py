"""Tests for P3-16 (offline 3D viewer + PyMOL script + WebGL probe) & P3-17 (verify T6)."""

from __future__ import annotations

import csv
import json
import sys
import types
from datetime import datetime
from pathlib import Path

import pytest

from dockstudio.analysis.report import (
    build_offline_review_bundle,
    find_3dmol_bundle,
    generate_report,
)
from dockstudio.cli import main as cli_main
from dockstudio.cli.commands.verify import run_verify
from dockstudio.cli.commands.view import build_viewer_html
from dockstudio.core.screen_runner import SCREENING_RESULTS_CSV_COLUMNS
from dockstudio.models import Box, DockJobRequest, DockParams, DockResult, Pose, Project
from tests.test_verify_adversarial import _build_valid_package

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_find_3dmol_and_webgl_probe_in_report_and_view(tmp_path: Path) -> None:
    bundle = find_3dmol_bundle()
    assert bundle is not None and bundle.is_file()

    rec = FIXTURES / "1HSG.pdb"
    pose = tmp_path / "pose1.sdf"
    pose.write_text("", encoding="utf-8")
    box = Box(center=(0.0, 0.0, 0.0), size=(20.0, 20.0, 20.0))
    page = generate_report(
        project=Project(id="p1", name="Test", path=str(tmp_path), created_at=datetime.now()),
        request=DockJobRequest(project_id="p1", receptor_id="r1", ligand_id="l1", box=box),
        result=DockResult(
            engine="vina",
            engine_version="1.2.7",
            params=DockParams(),
            box=box,
            poses=[Pose(index=1, affinity=-8.5, rmsd_lb=0.0, rmsd_ub=0.0, file=str(pose))],
            run_dir=str(tmp_path),
        ),
        pose_analyses=[],
        receptor_pdb_path=rec,
        pose_sdf_paths=[pose],
        receptor_name="1HSG",
        ligand_name="IND",
        offline_3dmol=True,
    )
    assert "https://3Dmol.org" not in page
    assert "webgl2" in page
    assert "未检测到可用的 WebGL" in page

    viewer_html = build_viewer_html("ATOM 1 N PRO A 1", ["MODEL 1\nENDMDL\n"])
    assert "webgl2" in viewer_html
    assert "https://cdnjs.cloudflare.com" not in viewer_html


def test_build_offline_review_bundle_and_cli_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = tmp_path / "screen_run"
    poses_dir = run_dir / "poses"
    poses_dir.mkdir(parents=True)
    (run_dir / "receptor_protein.pdb").write_text(
        "ATOM      1  CA  MET A 181      10.000  10.000  10.000  1.00 20.00           C\nEND\n",
        encoding="utf-8",
    )
    (run_dir / "crystal_ligand.sdf").write_text("crystal\n", encoding="utf-8")
    (poses_dir / "HIT_1.sdf").write_text("hit1\n", encoding="utf-8")
    (poses_dir / "HIT_2.sdf").write_text("hit2\n", encoding="utf-8")

    csv_path = run_dir / "screening_results.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(SCREENING_RESULTS_CSV_COLUMNS))
        w.writeheader()
        for rank, lid, clean, pose in (
            ("1", "HIT_1", "1", "poses/HIT_1.sdf"),
            ("2", "HIT_2", "0", "poses/HIT_2.sdf"),
        ):
            row = {c: "" for c in SCREENING_RESULTS_CSV_COLUMNS}
            row.update(
                {
                    "Rank": rank,
                    "Ligand_ID": lid,
                    "Ligand_Name": lid,
                    "Affinity_Mean_kcal_mol": "-9.1",
                    "ECR_Score": "0.95",
                    "Best_Pose_Path": pose,
                    "PAINS_Clean": clean,
                    "PLIP_Anchor_HBonds": "2",
                    "PLIP_Matched_Motifs": "MET181:A",
                }
            )
            w.writerow(row)

    info = build_offline_review_bundle(run_dir, top_n=10)
    viewer = Path(info["hit_viewer_html"])
    pml = Path(info["pymol_script"])
    assert viewer.is_file() and pml.is_file()
    assert info["inlined_3dmol"] is True
    html_text = viewer.read_text(encoding="utf-8")
    assert "仅看 PAINS-Clean" in html_text
    assert "共晶对照" in html_text
    assert "webgl2" in html_text
    assert "MET181:A" in html_text
    assert "https://3Dmol.org" not in html_text
    assert "load " in pml.read_text(encoding="utf-8")

    rc = cli_main(["report", str(run_dir), "--offline-viewer", "--top-n", "5", "--json"])
    assert rc == 0
    cli_info = json.loads(capsys.readouterr().out)
    assert cli_info["n_hits"] == 2


def test_verify_t6_catches_vendor_delivery_defects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 0. Clean valid package still passes all T1~T6
    ok_pkg = tmp_path / "pkg_ok"
    ok_pkg.mkdir()
    _build_valid_package(ok_pkg)
    assert run_verify(ok_pkg) == 0

    # 1. Missing pose file (< energy table rows)
    miss_pkg = tmp_path / "pkg_missing_pose"
    miss_pkg.mkdir()
    _build_valid_package(miss_pkg)
    first_pose = min((miss_pkg / "poses").iterdir())
    first_pose.unlink()
    assert run_verify(miss_pkg) == 1

    # 2. Excel scientific-notation mangled ID
    sci_pkg = tmp_path / "pkg_sci_id"
    sci_pkg.mkdir()
    _build_valid_package(sci_pkg)
    text = (sci_pkg / "energy.csv").read_text(encoding="utf-8").replace("MOL_1,", "4.01E+37,", 1)
    (sci_pkg / "energy.csv").write_text(text, encoding="utf-8")
    assert run_verify(sci_pkg) == 1

    # 3. Text-stored numeric affinity cell in .xlsx
    xlsx_pkg = tmp_path / "pkg_xlsx_text"
    xlsx_pkg.mkdir()
    _build_valid_package(xlsx_pkg)
    csv_lines = list(csv.reader((xlsx_pkg / "energy.csv").open("r", encoding="utf-8")))
    (xlsx_pkg / "energy.csv").unlink()
    (xlsx_pkg / "energy.xlsx").write_bytes(b"PK\x03\x04fake_xlsx")

    class _Cell:
        def __init__(self, value):
            self.value = value

    class _Sheet:
        def __getitem__(self, idx):
            if idx == 1:
                return [_Cell(h) for h in csv_lines[0]]
            raise KeyError(idx)

        def iter_rows(self, min_row=1, values_only=False):
            for idx, r in enumerate(csv_lines[min_row - 1 :]):
                vals = [r[0], str(r[1]) if idx == 0 else float(r[1]), r[2], r[3]]
                yield tuple(vals) if values_only else [_Cell(v) for v in vals]

    fake_openpyxl = types.SimpleNamespace(
        load_workbook=lambda *args, **kwargs: types.SimpleNamespace(active=_Sheet())
    )
    monkeypatch.setitem(sys.modules, "openpyxl", fake_openpyxl)
    assert run_verify(xlsx_pkg) == 1

    # 4. PDBQT pose mixing ATOM and HETATM records
    mix_pkg = tmp_path / "pkg_atom_hetatm"
    mix_pkg.mkdir()
    _build_valid_package(mix_pkg)
    (mix_pkg / "poses" / "pose_mixed.pdbqt").write_text(
        "ATOM      1  C   LIG A   1       1.000   1.000   1.000  0.000 C \n"
        "HETATM    2  O   LIG A   1       2.000   1.000   1.000  0.000 OA\n",
        encoding="utf-8",
    )
    assert run_verify(mix_pkg) == 1
