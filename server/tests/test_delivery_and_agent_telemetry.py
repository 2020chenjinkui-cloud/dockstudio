"""Comprehensive tests for Dual-Layer Delivery Bundles (Part 1) & CLI Agent Telemetry/Inspect/Self-Correction (Part 2)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from dockstudio.analysis import report as report_mod
from dockstudio.analysis.delivery import build_batch_delivery_zip, build_job_delivery_zip
from dockstudio.analysis.diagnostics import diagnose_screening_run
from dockstudio.analysis.telemetry import write_agent_manifest
from dockstudio.api.app import create_app
from dockstudio.cli import main as cli_main
from dockstudio.cli.agent import _dispatch_command
from dockstudio.cli.commands.inspect_run import inspect_screening_run
from dockstudio.config import Settings
from dockstudio.core.screen_runner import (
    FULL_LIBRARY_CSV_COLUMNS,
    FUNNEL_BY_CHEMOTYPE_COLUMNS,
    SCREENING_RESULTS_CSV_COLUMNS,
    ScreeningRunner,
)
from dockstudio.engines.base import EngineManifest
from dockstudio.models import (
    AiRescorePoseResult,
    AiRescoreTask,
    BatchRow,
    BatchSummary,
    Box,
    DockJobRequest,
    DockParams,
    DockResult,
    Job,
    JobStatus,
    Pose,
    PreparedLigand,
    PreparedReceptor,
    Project,
    ScreeningConfig,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class _FakeEngine:
    """Deterministic in-memory docking engine for fast telemetry & anomaly tests."""

    def __init__(self, fail_ratio: float = 0.0) -> None:
        self.fail_ratio = fail_ratio
        self.call_count = 0
        self.manifest = EngineManifest(
            name="vina",
            version="1.2.7-fake",
            scoring_functions=["vina"],
            supports_flex_residues=True,
            supports_batch_ligands=False,
            requires_gpu=False,
            platforms=["darwin", "linux", "win32"],
        )

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    def dock(
        self,
        receptor_pdbqt: Path,
        ligand_pdbqt: Path,
        box: Box,
        params: DockParams,
        work_dir: Path,
        flex_pdbqt: Path | None = None,
    ) -> DockResult:
        self.call_count += 1
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        # Fail fraction deterministically
        if self.fail_ratio > 0.0 and ((self.call_count - 1) % 10) < round(self.fail_ratio * 10):
            return DockResult(
                engine="vina",
                engine_version="1.2.7-fake",
                params=params,
                box=box,
                poses=[],
                log="simulated dock failure",
                run_dir=str(work_dir),
            )
        out_pdbqt = work_dir / "out.pdbqt"
        out_pdbqt.write_text(
            "MODEL 1\n"
            "REMARK VINA RESULT:    -8.400      0.000      0.000\n"
            "HETATM    1  C1  UNL     1      16.000  25.000   4.000  1.00  0.00     0.000 C \n"
            "HETATM    2  O1  UNL     1      17.420  25.000   4.000  1.00  0.00     0.000 OA\n"
            "ENDMDL\n",
            encoding="utf-8",
        )
        return DockResult(
            engine="vina",
            engine_version="1.2.7-fake",
            params=params,
            box=box,
            poses=[Pose(index=1, affinity=-8.4 - 0.01 * self.call_count, rmsd_lb=0.0, rmsd_ub=0.0)],
            log="mode | affinity\n   1 | -8.4\n",
            run_dir=str(work_dir),
        )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ===========================================================================
# Part 1: PyInstaller Frozen Asset Resolution & Dual-Layer Delivery Bundles
# ===========================================================================


def test_pyinstaller_meipass_resolution_for_3dmol_and_viewer_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_meipass = tmp_path / "_meipass"
    js_dir = fake_meipass / "resources" / "js"
    js_dir.mkdir(parents=True)
    fake_3dmol = js_dir / "3Dmol-min.js"
    fake_3dmol.write_text("/* frozen 3dmol */", encoding="utf-8")

    assets_dir = fake_meipass / "dockstudio" / "analysis" / "report_assets"
    assets_dir.mkdir(parents=True)
    (assets_dir / "viewer.html").write_text("<html>__VIEWER_CSS____VIEWER_JS__</html>", encoding="utf-8")
    (assets_dir / "viewer.css").write_text("body{}", encoding="utf-8")
    (assets_dir / "viewer.js").write_text("window.ok=1;", encoding="utf-8")

    monkeypatch.delenv("DOCKSTUDIO_3DMOL_JS", raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(fake_meipass), raising=False)
    found = report_mod.find_3dmol_bundle()
    assert found == fake_3dmol

    import importlib.resources as ir

    monkeypatch.setattr(ir, "files", lambda *_a, **_k: (_ for _ in ()).throw(FileNotFoundError()))
    assert report_mod._read_viewer_asset("viewer.css") == "body{}"


def test_single_job_delivery_zip_integrity_and_string_ids(tmp_path: Path) -> None:
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    orig_pdb = rec_dir / "original.pdb"
    prot_pdb = rec_dir / "receptor_protein.pdb"
    rec_pdbqt = rec_dir / "receptor.pdbqt"
    pdb_body = (
        "ATOM      1  N   ASP A  25      15.200  24.800   3.800  1.00 20.00           N\n"
        "ATOM      2  CA  ASP A  25      16.100  25.100   4.100  1.00 20.00           C\n"
        "ATOM      3  OD1 ASP A  25      16.200  25.000   2.800  1.00 20.00           O\n"
        "END\n"
    )
    orig_pdb.write_text(pdb_body, encoding="utf-8")
    prot_pdb.write_text(pdb_body, encoding="utf-8")
    rec_pdbqt.write_text(pdb_body, encoding="utf-8")

    run_dir = tmp_path / "run_01"
    run_dir.mkdir()
    lig_pdbqt = run_dir / "ligand.pdbqt"
    out_pdbqt = run_dir / "out.pdbqt"
    pose1_sdf = run_dir / "pose_1.sdf"
    sdf_body = (
        "ethanol\n  DockStudio\n\n"
        "  3  2  0  0  0  0  0  0  0  0999 V2000\n"
        "   16.0000   25.0000    4.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "   17.4000   25.0000    4.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "   18.1000   25.9000    4.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0\n"
        "  2  3  1  0\n"
        "M  END\n$$$$\n"
    )
    lig_pdbqt.write_text("REMARK ligand\n", encoding="utf-8")
    out_pdbqt.write_text("MODEL 1\nENDMDL\n", encoding="utf-8")
    pose1_sdf.write_text(sdf_body, encoding="utf-8")

    # Numeric-looking hex ID that Excel would corrupt without BOM + QUOTE_ALL
    tricky_lig_id = "40091e33"
    receptor = PreparedReceptor(
        id="88001e12",
        pdbqt_path=str(rec_pdbqt),
        original_path=str(orig_pdb),
        chains=["A"],
    )
    ligand = PreparedLigand(
        id=tricky_lig_id,
        source="smiles",
        pdbqt_path=str(lig_pdbqt),
        smiles="CCO",
        name="=Ethanol_FormulaTest",
    )
    box = Box(center=(16.0, 25.0, 4.0), size=(22.5, 22.5, 22.5))
    params = DockParams(exhaustiveness=4, num_modes=3, seed=42, cpu=2)
    job = Job(
        id="10023e09",
        project_id="proj01",
        status=JobStatus.completed,
        request=DockJobRequest(
            engine="vina",
            receptor_id=receptor.id,
            ligand_id=ligand.id,
            box=box,
            params=params,
        ),
        result=DockResult(
            engine="vina",
            engine_version="1.2.7",
            params=params,
            box=box,
            poses=[Pose(index=1, affinity=-7.65, rmsd_lb=0.0, rmsd_ub=0.0, file=str(pose1_sdf))],
            log="vina stdout log\n",
            run_dir=str(run_dir),
        ),
        created_at=datetime.now(),
    )
    ai_task = AiRescoreTask(
        id="ai01",
        job_id=job.id,
        status=JobStatus.completed,
        pose_indices=[1],
        results=[AiRescorePoseResult(pose_index=1, log_ic50=-1.25, binder_probability=0.88)],
        created_at=datetime.now(),
        msa_server_used=False,
    )

    zip_path = tmp_path / "delivery-job.zip"
    build_job_delivery_zip(
        job,
        zip_path,
        project=Project(id="proj01", name="测试项目", path=str(tmp_path), created_at=datetime.now()),
        receptor=receptor,
        ligand=ligand,
        events=[{"ts": "2026-12-25T10:00:00Z", "actor": "user", "action": "job.created", "subject": {"kind": "job", "id": job.id}, "payload": {}}],
        input_hashes={"receptor": "abc123"},
        rescore_tasks=[ai_task],
        job_dir=tmp_path / "job_cache",
    )
    assert zip_path.is_file()

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        expected_entries = {
            "manifest.json",
            "README.md",
            "report/report.html",
            "report/inspect_poses.pml",
            "report/diagrams/pose_1.svg",
            "tables/scores.csv",
            "tables/interactions.csv",
            "tables/posecheck.csv",
            "raw/snapshot.json",
            "raw/events.jsonl",
            "raw/conf.txt",
            "raw/reproduce.sh",
            "raw/logs/engine.log",
            "raw/receptor/receptor_protein.pdb",
            "raw/receptor/receptor.pdbqt",
            "raw/poses/ligand.pdbqt",
            "raw/poses/out.pdbqt",
            "raw/poses/pose_1.sdf",
        }
        assert expected_entries <= names

        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["kind"] == "single_job"
        assert manifest["job"]["id"] == "10023e09"
        assert manifest["inputs"]["ligand_id"] == tricky_lig_id
        assert manifest["offline_3dmol_inlined"] is True
        assert "data_dictionary" in manifest

        # Every file recorded in manifest.json must match exact SHA256 & byte size inside ZIP
        for entry in manifest["files"]:
            raw_bytes = zf.read(entry["path"])
            assert len(raw_bytes) == entry["bytes"], entry["path"]
            assert _sha256_bytes(raw_bytes) == entry["sha256"], entry["path"]

        # HTML report must be 100% offline (no external 3Dmol CDN)
        html_text = zf.read("report/report.html").decode("utf-8")
        assert "https://3Dmol.org" not in html_text

        # Portable relative PyMOL paths
        pml_text = zf.read("report/inspect_poses.pml").decode("utf-8")
        assert "../raw/receptor/receptor_protein.pdb" in pml_text
        assert "../raw/poses/pose_1.sdf" in pml_text

        # CSV UTF-8 BOM + string ID preservation + formula neutralization
        scores_raw = zf.read("tables/scores.csv")
        assert scores_raw.startswith(b"\xef\xbb\xbf")
        rows = list(csv.DictReader(io.StringIO(scores_raw.decode("utf-8-sig"))))
        assert len(rows) == 1
        assert rows[0]["Ligand_ID"] == tricky_lig_id
        assert rows[0]["Job_ID"] == "10023e09"
        assert rows[0]["Ligand_Name"].startswith("'=")
        assert float(rows[0]["Affinity_kcal_mol"]) == pytest.approx(-7.65)
        assert float(rows[0]["Boltz_Log_IC50"]) == pytest.approx(-1.25)


def test_batch_delivery_zip_and_fastapi_endpoints(tmp_path: Path) -> None:
    rec_dir = tmp_path / "rec_b"
    rec_dir.mkdir()
    prot_pdb = rec_dir / "receptor_protein.pdb"
    rec_pdbqt = rec_dir / "receptor.pdbqt"
    pdb_body = "ATOM      1  CA  MET A 181      10.000  10.000  10.000  1.00 20.00           C\nEND\n"
    prot_pdb.write_text(pdb_body, encoding="utf-8")
    rec_pdbqt.write_text(pdb_body, encoding="utf-8")
    receptor = PreparedReceptor(
        id="recb1", pdbqt_path=str(rec_pdbqt), original_path=str(prot_pdb), chains=["A"]
    )

    pose_sdf = tmp_path / "pose_b1.sdf"
    pose_sdf.write_text(
        "hit\n  DockStudio\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n"
        "   10.5000   10.5000   10.5000 C   0  0  0  0  0  0  0  0  0  0  0  0\nM  END\n$$$$\n",
        encoding="utf-8",
    )
    lig_pdbqt = tmp_path / "lig_b1.pdbqt"
    lig_pdbqt.write_text("REMARK lig\n", encoding="utf-8")
    lig = PreparedLigand(id="50012e11", source="smiles", pdbqt_path=str(lig_pdbqt), smiles="C", name="Methane")

    box = Box(center=(10.0, 10.0, 10.0), size=(20.0, 20.0, 20.0))
    params = DockParams(seed=99)
    job = Job(
        id="job_b1",
        project_id="p_batch",
        batch_id="batch01",
        status=JobStatus.completed,
        request=DockJobRequest(engine="vina", receptor_id="recb1", ligand_id=lig.id, box=box, params=params),
        result=DockResult(
            engine="vina",
            engine_version="1.2.7",
            params=params,
            box=box,
            poses=[Pose(index=1, affinity=-8.9, file=str(pose_sdf))],
            log="batch job log\n",
            run_dir=str(tmp_path),
        ),
        created_at=datetime.now(),
    )
    summary = BatchSummary(
        id="batch01",
        project_id="p_batch",
        name="DemoBatch",
        total=1,
        done=1,
        receptor_id="recb1",
        engine="vina",
        created_at=datetime.now(),
        is_terminal=True,
    )
    rows = [
        BatchRow(
            ligand_id=lig.id,
            ligand_name="Methane",
            smiles="C",
            job_id=job.id,
            status=JobStatus.completed,
            top_affinity=-8.9,
        )
    ]
    out_zip = tmp_path / "delivery-batch.zip"
    build_batch_delivery_zip(
        summary,
        rows,
        {job.id: job},
        out_zip,
        receptor=receptor,
        ligands_by_id={lig.id: lig},
        top_n=10,
    )
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert "report/hit_viewer.html" in names
        assert "report/inspect_top_hits.pml" in names
        assert "tables/batch_scores.csv" in names
        assert f"raw/jobs/{job.id}/pose_1.sdf" in names
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["kind"] == "batch_screening"
        for entry in manifest["files"]:
            assert _sha256_bytes(zf.read(entry["path"])) == entry["sha256"]

    # Also test FastAPI /api/jobs/{jid}/delivery.zip & /api/batches/{bid}/delivery.zip 404 handling
    app = create_app(Settings(data_dir=tmp_path / "api_data"))
    with TestClient(app) as client:
        assert client.get("/api/jobs/nonexistent/delivery.zip").status_code == 404
        assert client.get("/api/batches/nonexistent/delivery.zip").status_code == 404


# ===========================================================================
# Part 2: Live Telemetry, Fail-Fast Guard, Deterministic Diagnostics & inspect
# ===========================================================================


def _build_synthetic_run_dir(tmp_path: Path) -> Path:
    """Create a realistic screening directory exercising diagnostic rules & inspect views."""
    run_dir = tmp_path / "synth_screen"
    (run_dir / "poses").mkdir(parents=True)
    (run_dir / "conf.txt").write_text(
        "center_x = 16.000\ncenter_y = 25.000\ncenter_z = 4.000\n"
        "size_x = 22.500\nsize_y = 22.500\nsize_z = 22.500\n"
        "seed = 42\nexhaustiveness = 8\nnum_modes = 9\nenergy_range = 3.0\ncpu = 2\nscoring = vina\n"
        "tier1_exhaustiveness = 4\nmacrocycle_mode = auto-split\nstrain_mode = penalty\n"
        "strain_solvent = none\nanchor_mode = typed\nenable_plip_tier3 = 1\n",
        encoding="utf-8",
    )
    (run_dir / "funnel.csv").write_text(
        "stage,count\nraw,60\naglycone_generated,10\ndesalt,0\ndedup,0\nchiral_failed,0\n"
        "prep_failed,0\nprep_timeout,8\ntier1_filtered,10\ntier2_filtered,32\n"
        "funnel_filtered,44\nposecheck_gated,2\ndock_failed,2\ndocked_success,16\n",
        encoding="utf-8",
    )
    # Chemotype table with glycoside COVERAGE_LOW
    with (run_dir / "funnel_by_chemotype.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_ALL)
        w.writerow(list(FUNNEL_BY_CHEMOTYPE_COLUMNS))
        w.writerow(["plain", "20", "18", "14", "10", "10", "2", "6", "0.9000", "0.7000", "0.5000", "0.5000", ""])
        w.writerow(["glycoside", "30", "25", "20", "0", "0", "0", "30", "0.8333", "0.6667", "0.0000", "0.0000", "COVERAGE_LOW"])
        w.writerow(["aglycone", "10", "10", "8", "6", "6", "0", "4", "1.0000", "0.8000", "0.6000", "0.6000", ""])
        w.writerow(["macrocycle", "2", "2", "2", "0", "0", "0", "2", "1.0000", "1.0000", "0.0000", "0.0000", ""])

    # Checkpoints & eliminations (glycosides killed by tier2_strain, macrocycles by posecheck_bond_length)
    ckpt_lines: list[dict[str, Any]] = []
    elim_lines: list[dict[str, Any]] = []
    for i in range(20):
        lid = f"gly_{i:02d}_glycoside"
        ckpt_lines.append({"tier": 1, "ligand_id": lid, "affinity": -8.2})
        ckpt_lines.append({"tier": 2, "ligand_id": lid, "affinity_mean": -8.1, "affinity_std": 0.1, "pose_rmsd_seed": 0.4, "strain_energy": 18.0 + (i % 5)})
        elim_lines.append(
            {
                "ligand_id": lid,
                "eliminated_by": "tier2_strain",
                "detail": {"tier": 2, "chemotype": "glycoside", "strain_energy": 18.0 + (i % 5), "reason": "strain_above_hard_cap"},
                "timestamp": "2026-12-25T10:00:00Z",
            }
        )
    for i in range(2):
        lid = f"mac_{i:02d}"
        ckpt_lines.append({"tier": 1, "ligand_id": lid, "affinity": -9.0, "is_macrocycle": True})
        elim_lines.append(
            {
                "ligand_id": lid,
                "eliminated_by": "posecheck_bond_length",
                "detail": {"tier": 3, "chemotype": "macrocycle", "alert": "POSECHECK_bond_length: 19.04 A"},
                "timestamp": "2026-12-25T10:01:00Z",
            }
        )

    with (run_dir / "checkpoint.jsonl").open("w", encoding="utf-8") as fh:
        for item in ckpt_lines:
            fh.write(json.dumps(item) + "\n")
    with (run_dir / "eliminated.jsonl").open("w", encoding="utf-8") as fh:
        for item in elim_lines:
            fh.write(json.dumps(item) + "\n")

    # Delivered screening_results.csv (6 tight-score rows + PLIP_UNAVAILABLE alert)
    with (run_dir / "screening_results.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(SCREENING_RESULTS_CSV_COLUMNS), quoting=csv.QUOTE_ALL)
        w.writeheader()
        for rank_idx in range(1, 7):
            lid = f"40091e{rank_idx:02d}" if rank_idx <= 4 else f"agl_{rank_idx:02d}_aglycone"
            dtype = "aglycone" if lid.endswith("_aglycone") else "original"
            track = "aglycone" if dtype == "aglycone" else "parent"
            pose_p = run_dir / "poses" / f"pose_{lid}.sdf"
            pose_p.write_text("pose\nM  END\n$$$$\n", encoding="utf-8")
            row = {c: "" for c in SCREENING_RESULTS_CSV_COLUMNS}
            row.update(
                {
                    "Rank": str(rank_idx),
                    "Ligand_ID": lid,
                    "Ligand_Name": f"Hit_{rank_idx}",
                    "Derivative_Type": dtype,
                    "Track": track,
                    "Rank_By_Affinity": str(rank_idx),
                    "Rank_By_ECR": str(rank_idx),
                    "SMILES": "c1ccccc1",
                    "Affinity_Mean_kcal_mol": f"{-9.50 + 0.03 * rank_idx:.3f}",
                    "Affinity_Std": "0.050",
                    "Pose_RMSD_Seed_A": "0.250",
                    "SILE": "2.400",
                    "Strain_Energy_kcal_mol": "1.200",
                    "ECR_Score": f"{0.95 - 0.02 * rank_idx:.4f}",
                    "ECR_Rank": str(rank_idx),
                    "Cluster_ID": "1" if rank_idx <= 3 else "2",
                    "Is_Cluster_Rep": "1" if rank_idx in (1, 4) else "0",
                    "Is_Clean_Cluster_Rep": "1" if rank_idx in (2, 4) else "0",
                    "PAINS_Clean": "0" if rank_idx == 1 else "1",
                    "Alerts": "PAINS_quinone;PLIP_UNAVAILABLE:no_plip;ANCHOR_MODE_DEGRADED:no_plip"
                    if rank_idx == 1
                    else "",
                    "Best_Pose_Path": f"poses/pose_{lid}.sdf",
                }
            )
            w.writerow(row)

    # Full library scores table
    with (run_dir / "full_library_scores.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(FULL_LIBRARY_CSV_COLUMNS), quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerow(
            {
                "Ligand_ID": "40091e01",
                "Name": "Hit_1",
                "Derivative_Type": "original",
                "Parent_ID": "",
                "Parent_IDs": "[]",
                "Tier1_Affinity": "-9.470",
                "Tier2_Affinity_Mean": "-9.470",
                "Tier2_Affinity_Std": "0.050",
                "Tier2_RMSD_Seed": "0.250",
                "Tier2_Converged": "1",
                "Reached_Tier3": "1",
                "Status": "tier3",
            }
        )
        w.writerow(
            {
                "Ligand_ID": "agl_05_aglycone",
                "Name": "Hit_5",
                "Derivative_Type": "aglycone",
                "Parent_ID": "gly_00_glycoside",
                "Parent_IDs": '["gly_00_glycoside", "gly_01_glycoside"]',
                "Tier1_Affinity": "-9.350",
                "Tier2_Affinity_Mean": "-9.350",
                "Tier2_Affinity_Std": "0.050",
                "Tier2_RMSD_Seed": "0.250",
                "Tier2_Converged": "1",
                "Reached_Tier3": "1",
                "Status": "tier3",
            }
        )

    return run_dir


def test_deterministic_diagnostics_and_inspect_views(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = _build_synthetic_run_dir(tmp_path)
    diag = diagnose_screening_run(run_dir, pocket_probe=False)
    codes = {f["code"] for f in diag["findings"]}
    assert "CHEMOTYPE_COVERAGE_LOW_STRAIN" in codes
    assert "MACROCYCLE_RING_BREAK_OR_RESTORE_FAIL" in codes
    assert "PREP_TIMEOUT_HIGH" in codes
    assert "CAPABILITY_DEGRADED" in codes
    assert "TOP_SCORE_NOISE_PLATEAU" in codes

    strain_finding = next(f for f in diag["findings"] if f["code"] == "CHEMOTYPE_COVERAGE_LOW_STRAIN")
    assert strain_finding["remediation"]["requires_clean_out_dir"] is True
    assert strain_finding["remediation"]["cli_overrides"]["--strain-solvent"] == "soft"
    assert "glycoside=" in strain_finding["remediation"]["cli_overrides"]["--strain-threshold-chemotype"]

    macro_finding = next(f for f in diag["findings"] if f["code"] == "MACROCYCLE_RING_BREAK_OR_RESTORE_FAIL")
    assert macro_finding["remediation"]["cli_overrides"]["--macrocycle-mode"] == "rigid"

    # CLI inspect --json across views
    rc = cli_main(["inspect", str(run_dir), "--json", "--no-pocket-probe"])
    assert rc == 0
    overview = json.loads(capsys.readouterr().out)
    assert overview["view"] == "overview"
    assert overview["health_status"] == "degraded"

    # Top view with PAINS-clean + cluster-reps-only filter + string ID preservation
    top_res = inspect_screening_run(
        run_dir, view="top", track="parent", only_clean=True, cluster_reps_only=True
    )
    assert top_res["slice"]["total_matched"] == 2
    assert top_res["slice"]["rows"][0]["ligand_id"] == "40091e02"

    # Full-library slice parsing JSON Parent_IDs array
    full_res = inspect_screening_run(run_dir, view="top", from_full_library=True, track="aglycone")
    assert full_res["slice"]["total_matched"] == 1
    assert full_res["slice"]["rows"][0]["parent_ids"] == ["gly_00_glycoside", "gly_01_glycoside"]

    # Eliminated slice by chemotype
    elim_res = inspect_screening_run(run_dir, view="eliminated", chemotype="glycoside", limit=5)
    assert elim_res["slice"]["filtered_total"] == 20
    assert len(elim_res["slice"]["samples"]) == 5

    # Single-ligand full lifecycle trace (delivered vs eliminated)
    trace_hit = inspect_screening_run(run_dir, ligand_id="40091e01")
    assert trace_hit["trace"]["found"] is True
    assert trace_hit["trace"]["delivered_row"]["Rank"] == "1"
    assert trace_hit["trace"]["pose_files"]["pose_sdf"] is not None

    trace_elim = inspect_screening_run(run_dir, ligand_id="gly_03_glycoside")
    assert trace_elim["trace"]["found"] is True
    assert trace_elim["trace"]["primary_elimination"]["eliminated_by"] == "tier2_strain"

    # REPL /inspect command routing
    assert _dispatch_command(f"/inspect {run_dir} --view clusters --json") == 0
    clusters_out = json.loads(capsys.readouterr().out)
    assert clusters_out["slice"]["n_clusters"] == 2


def test_runner_live_telemetry_manifest_and_fail_fast_anomaly(tmp_path: Path) -> None:
    rec = tmp_path / "rec.pdbqt"
    rec.write_text("ATOM      1  CA  ALA A   1      16.000  25.000   4.000  1.00  0.00     0.000 C \n", encoding="utf-8")

    ligs: list[PreparedLigand] = []
    for i in range(12):
        lp = tmp_path / f"lig_{i:02d}.pdbqt"
        lp.write_text(
            "HETATM    1  C1  UNL     1      16.000  25.000   4.000  1.00  0.00     0.000 C \n"
            "HETATM    2  O1  UNL     1      17.420  25.000   4.000  1.00  0.00     0.000 OA\n",
            encoding="utf-8",
        )
        ligs.append(PreparedLigand(id=f"30011e{i:02d}", source="smiles", pdbqt_path=str(lp), smiles="CO", name=f"L{i}"))

    # 1. Healthy run writes live_telemetry.json + agent_manifest.json + streams events
    events: list[dict[str, Any]] = []
    out_ok = tmp_path / "out_ok"
    cfg_ok = ScreeningConfig(
        box=Box(center=(16.0, 25.0, 4.0), size=(20.0, 20.0, 20.0)),
        enable_tiered_funnel=False,
        enable_gnina_rescore=False,
        enable_plip_tier3=False,
        cpu=2,
    )
    runner_ok = ScreeningRunner(
        config=cfg_ok,
        receptor_pdbqt=rec,
        ligands=ligs[:4],
        out_dir=out_ok,
        engine=_FakeEngine(fail_ratio=0.0),
        cpu_per_job=1,
        event_sink=events.append,
    )
    rep_ok = runner_ok.run()
    assert rep_ok.is_conserved
    assert (out_ok / "live_telemetry.json").is_file()
    assert (out_ok / "agent_manifest.json").is_file()
    event_names = [e["event"] for e in events]
    assert "run.started" in event_names and "run.completed" in event_names
    manifest_ok = json.loads((out_ok / "agent_manifest.json").read_text(encoding="utf-8"))
    assert manifest_ok["funnel"]["is_conserved"] is True
    assert len(manifest_ok["top_candidates_preview"]) == 4

    # 2. Catastrophic failure run with fail_fast_on_anomaly=True triggers early stop
    out_fail = tmp_path / "out_fail"
    cfg_fail = ScreeningConfig(
        box=Box(center=(999.0, 999.0, 999.0), size=(10.0, 10.0, 10.0)),
        enable_tiered_funnel=True,
        enable_gnina_rescore=False,
        enable_plip_tier3=False,
        cpu=1,
    )
    runner_fail = ScreeningRunner(
        config=cfg_fail,
        receptor_pdbqt=rec,
        ligands=ligs,
        out_dir=out_fail,
        engine=_FakeEngine(fail_ratio=1.0),
        cpu_per_job=1,
        fail_fast_on_anomaly=True,
        anomaly_min_samples=5,
        anomaly_max_fail_rate=0.50,
    )
    runner_fail.run()
    tel_fail = json.loads((out_fail / "live_telemetry.json").read_text(encoding="utf-8"))
    assert tel_fail["triggered_fail_fast"] is not None
    assert tel_fail["triggered_fail_fast"]["code"] == "EARLY_HIGH_DOCK_FAILURE_RATE"
    _, man_fail = write_agent_manifest(out_fail, pocket_probe=False)
    diag_codes = {f["code"] for f in man_fail["diagnostics"]["findings"]}
    assert "BOX_OR_RECEPTOR_MISMATCH" in diag_codes


def test_cli_pure_json_contracts_engines_prep_verify_audit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. engines --json
    assert cli_main(["engines", "--json"]) == 0
    eng_data = json.loads(capsys.readouterr().out)
    assert "engines" in eng_data and "cpu_count" in eng_data

    # 2. prep ligand --smiles ... --non-interactive --json
    lig_out = tmp_path / "prep_lig"
    assert (
        cli_main(
            [
                "prep",
                "ligand",
                "--smiles",
                "CCO",
                "--name",
                "ethanol",
                "--out",
                str(lig_out),
                "--non-interactive",
                "--json",
            ]
        )
        == 0
    )
    prep_data = json.loads(capsys.readouterr().out)
    assert prep_data["ok"] is True
    assert Path(prep_data["ligand"]["pdbqt_path"]).is_file()

    # 3. verify --json on missing path returns exit 2 + pure JSON
    assert cli_main(["verify", str(tmp_path / "missing_pkg"), "--json"]) == 2
    ver_err = json.loads(capsys.readouterr().out)
    assert ver_err["ok"] is False and ver_err["exit_code"] == 2

    # 4. audit --json on missing job returns exit 2 + pure JSON
    assert cli_main(["audit", "deadbeef", "--json"]) == 2
    aud_err = json.loads(capsys.readouterr().out)
    assert aud_err["ok"] is False and aud_err["exit_code"] == 2
