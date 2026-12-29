"""Verification tests for Direction 1 (100% T1/T2 deterministic recalculation)
and Direction 5 (high-throughput intermediate scratch small-file compaction).
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest

from dockstudio.analysis.delivery import build_batch_delivery_zip, build_job_delivery_zip
from dockstudio.cli import main as cli_main
from dockstudio.cli.commands.inspect_run import inspect_screening_run
from dockstudio.config import Settings
from dockstudio.core.orchestrator import PrepareRegistry
from dockstudio.core.pose_archive import ARCHIVE_FILENAME, read_archived_poses
from dockstudio.core.screen_runner import ScreeningRunner
from dockstudio.engines import get_engine
from dockstudio.engines.base import BaseEngine, EngineManifest
from dockstudio.models import (
    BatchRow,
    BatchSummary,
    Box,
    DockJobRequest,
    DockParams,
    DockResult,
    Job,
    JobStatus,
    Pose,
    Project,
    ScreeningConfig,
)
from dockstudio.prep.library import prepare_library
from dockstudio.prep.ligand import prepare_ligand_from_smiles
from dockstudio.prep.receptor import prepare_receptor

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _require_real_vina():
    eng = get_engine("vina")
    if eng is None:
        pytest.skip("vina engine not registered")
    ok, reason = eng.is_available()
    if not ok:
        pytest.skip(f"real vina binary unavailable: {reason}")
    return eng


class _DeterministicScratchEngine(BaseEngine):
    """Fast deterministic engine writing real multi-model PDBQTs matching input coordinates."""

    manifest = EngineManifest(
        name="det_scratch_engine",
        version="1.0.0",
        scoring_functions=["vina"],
        supports_batch_ligands=False,
    )

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, int | None]] = []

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
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        text = Path(ligand_pdbqt).read_text(encoding="utf-8", errors="replace")
        self.calls.append((Path(ligand_pdbqt).parent.name, params.seed))

        atom_lines = [ln for ln in text.splitlines() if ln.startswith(("ATOM  ", "HETATM"))]
        base_aff = -6.0 - 0.12 * min(len(atom_lines), 30)
        jitter = ((int(params.seed or 0) % 5) - 2) * 0.01
        aff1 = round(base_aff + jitter, 3)
        aff2 = round(aff1 + 0.45, 3)

        # Translate ligand atoms near box.center so pose is inside search box
        shifted_m1: list[str] = []
        shifted_m2: list[str] = []
        for ln in text.splitlines():
            if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
                x = float(ln[30:38]) + box.center[0]
                y = float(ln[38:46]) + box.center[1]
                z = float(ln[46:54]) + box.center[2]
                shifted_m1.append(f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}")
                shifted_m2.append(f"{ln[:30]}{x + 0.4:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}")
            else:
                shifted_m1.append(ln)
                shifted_m2.append(ln)

        out_text = (
            f"MODEL 1\nREMARK VINA RESULT:   {aff1:.3f}      0.000      0.000\n"
            + "\n".join(shifted_m1).rstrip()
            + "\nENDMDL\n"
            + f"MODEL 2\nREMARK VINA RESULT:   {aff2:.3f}      1.200      1.800\n"
            + "\n".join(shifted_m2).rstrip()
            + "\nENDMDL\n"
        )
        (work_dir / "out.pdbqt").write_text(out_text, encoding="utf-8")
        return DockResult(
            engine=self.manifest.name,
            engine_version=self.manifest.version,
            params=params,
            box=box,
            poses=[
                Pose(index=1, affinity=aff1, rmsd_lb=0.0, rmsd_ub=0.0),
                Pose(index=2, affinity=aff2, rmsd_lb=1.2, rmsd_ub=1.8),
            ],
            log="ok",
            run_dir=str(work_dir),
        )


def _count_tree_entries(root: Path) -> int:
    return sum(1 for _ in root.rglob("*"))


def test_scratch_policies_compact_keep_purge_and_resume_integrity(tmp_path: Path) -> None:
    """Verify compact vs keep vs purge file reduction, archive readability, and mid-run --resume."""
    settings = Settings(data_dir=tmp_path / "data")
    registry = PrepareRegistry(settings)
    rec = prepare_receptor(
        (FIXTURES_DIR / "1HSG.pdb").read_bytes(), "1HSG.pdb", tmp_path / "rec_prep"
    )
    center = rec.cocrystal_ligands[0].center

    smi_lines = [
        "CC(=O)Oc1ccccc1C(=O)O Aspirin",
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O Ibuprofen",
        "c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34 Pyrene",
        "COc1ccc2nc(S(=O)Cc3ncc(C)c(OC)c3C)[nH]c2c1 Omeprazole",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C Caffeine",
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12 Quercetin",
        "c1ccc(cc1)C(=O)O BenzoicAcid",
        "CCOC(=O)c1ccc(N)cc1 Benzocaine",
        "Nc1ccc(S(=O)(=O)N)cc1 Sulfanilamide",
        "OC(=O)c1ccccc1O SalicylicAcid",
    ]
    lib = prepare_library(
        ("\n".join(smi_lines) + "\n").encode("utf-8"),
        "ten_mols.smi",
        registry,
        tcm_mode=False,
        prep_workers=1,
    )
    lig_map = {lid: registry.ligands[lid] for lid in lib.ligand_ids}
    assert len(lig_map) == 10

    def _make_cfg(policy: str) -> ScreeningConfig:
        return ScreeningConfig(
            receptor_id=rec.id,
            library_id=lib.id,
            box=Box(center=center, size=(22.0, 22.0, 22.0)),
            tcm_mode=False,
            tcm_deglycosylation=False,
            enable_tiered_funnel=True,
            tier1_keep_ratio=0.5,
            tier1_affinity_ratio=0.0,
            tier2_keep_ratio=0.2,
            tier2_seeds=[11, 22, 33],
            enable_plip_tier3=False,
            enable_gnina_rescore=False,
            posecheck_gate="warn",
            scratch_policy=policy,  # type: ignore[arg-type]
            cpu=2,
        )

    # 1. Run with scratch_policy="keep" vs "compact" vs "purge"
    out_keep = tmp_path / "run_keep"
    out_compact = tmp_path / "run_compact"
    out_purge = tmp_path / "run_purge"

    rep_keep = ScreeningRunner(
        config=_make_cfg("keep"),
        receptor_pdbqt=Path(rec.pdbqt_path),
        protein_pdb=Path(rec.pdbqt_path).parent / "receptor_protein.pdb",
        ligands=lig_map,
        prepared_library=lib,
        out_dir=out_keep,
        engine=_DeterministicScratchEngine(),
        cpu_per_job=1,
    ).run()

    rep_compact = ScreeningRunner(
        config=_make_cfg("compact"),
        receptor_pdbqt=Path(rec.pdbqt_path),
        protein_pdb=Path(rec.pdbqt_path).parent / "receptor_protein.pdb",
        ligands=lig_map,
        prepared_library=lib,
        out_dir=out_compact,
        engine=_DeterministicScratchEngine(),
        cpu_per_job=1,
    ).run()

    rep_purge = ScreeningRunner(
        config=_make_cfg("purge"),
        receptor_pdbqt=Path(rec.pdbqt_path),
        protein_pdb=Path(rec.pdbqt_path).parent / "receptor_protein.pdb",
        ligands=lig_map,
        prepared_library=lib,
        out_dir=out_purge,
        engine=_DeterministicScratchEngine(),
        cpu_per_job=1,
    ).run()

    # Exact score & candidate equivalence across all 3 policies
    assert [c.ligand_id for c in rep_keep.candidates] == [
        c.ligand_id for c in rep_compact.candidates
    ] == [c.ligand_id for c in rep_purge.candidates]
    assert rep_compact.is_conserved and rep_keep.is_conserved and rep_purge.is_conserved

    # Scratch directories removed in compact & purge, retained in keep
    assert (out_keep / "tier1").is_dir() and (out_keep / "tier2").is_dir()
    for d_name in ("tier1", "tier2", "tier3", "docking"):
        assert not (out_compact / d_name).exists(), f"{d_name} should be removed in compact mode"
        assert not (out_purge / d_name).exists(), f"{d_name} should be removed in purge mode"

    n_entries_keep = _count_tree_entries(out_keep)
    n_entries_compact = _count_tree_entries(out_compact)
    assert n_entries_compact < n_entries_keep * 0.5, (
        f"Expected >50% tree entry reduction on 10-mol run, got keep={n_entries_keep} vs compact={n_entries_compact}"
    )

    # Archive integrity in compact mode (10 Tier-1 poses + 5*3=15 Tier-2 poses = 25 MODEL-1 records)
    archive_file = out_compact / ARCHIVE_FILENAME
    assert archive_file.is_file()
    assert not (out_purge / ARCHIVE_FILENAME).exists()
    archived = read_archived_poses(archive_file, include_pdbqt=True)
    assert len(archived) == 25
    assert all("MODEL 1" in item["model1_pdbqt"] and "MODEL 2" not in item["model1_pdbqt"] for item in archived)

    # `dockstudio inspect --ligand-id` surfaces archived intermediate poses for eliminated molecules
    delivered_ids = {c.ligand_id for c in rep_compact.candidates}
    eliminated_id = next(lid for lid in lig_map if lid not in delivered_ids)
    inspected = inspect_screening_run(out_compact, ligand_id=eliminated_id, pocket_probe=False)
    assert inspected["trace"]["found"] is True
    assert len(inspected["trace"]["archived_intermediate_poses"]) >= 1

    # 2. Mid-run --resume after Tier-1 scratch directories were compacted in-flight
    out_resume = tmp_path / "run_resume"
    out_resume.mkdir(parents=True, exist_ok=True)
    # Copy only Tier-1 checkpoint lines + archive from compact run to simulate crash right after Tier 1
    t1_lines = [
        ln
        for ln in (out_compact / "checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
        if '"tier": 1' in ln or '"tier":1' in ln
    ]
    assert len(t1_lines) == 10
    (out_resume / "checkpoint.jsonl").write_text("\n".join(t1_lines) + "\n", encoding="utf-8")
    shutil.copyfile(archive_file, out_resume / ARCHIVE_FILENAME)

    resume_eng = _DeterministicScratchEngine()
    rep_resumed = ScreeningRunner(
        config=_make_cfg("compact"),
        receptor_pdbqt=Path(rec.pdbqt_path),
        protein_pdb=Path(rec.pdbqt_path).parent / "receptor_protein.pdb",
        ligands=lig_map,
        prepared_library=lib,
        out_dir=out_resume,
        engine=resume_eng,
        resume=True,
        cpu_per_job=1,
    ).run()
    assert rep_resumed.is_conserved
    assert rep_resumed.n_dock_failed == 0
    # Tier 1 (10 ligands) was NOT re-docked; only Tier 2 (5 ligands * 3 seeds = 15 calls) ran!
    assert len(resume_eng.calls) == 15
    assert [c.ligand_id for c in rep_resumed.candidates] == [
        c.ligand_id for c in rep_compact.candidates
    ]


def test_real_vina_screen_and_delivery_zip_pass_verify_recalculate_100_percent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Real Vina 1.2.7 end-to-end proof: T1 (|ΔAff|==0, RMSD==0) & T2-T6 PASS on screen dir and delivery.zip."""
    vina_eng = _require_real_vina()

    rec = prepare_receptor(
        (FIXTURES_DIR / "1HSG.pdb").read_bytes(), "1HSG.pdb", tmp_path / "rec_prep"
    )
    rec_dir = Path(rec.pdbqt_path).parent
    crystal_sdf = rec_dir / "crystal_MK1_B.sdf"
    if not crystal_sdf.is_file():
        sdfs = list(rec_dir.glob("crystal_*.sdf"))
        crystal_sdf = sdfs[0] if sdfs else None
    center = rec.cocrystal_ligands[0].center
    box = Box(center=center, size=(20.0, 20.0, 20.0))

    # 1. Real Vina 3-tier screening with TCM glycoside + aglycone + small molecule
    lib_file = tmp_path / "mini_tcm.smi"
    lib_file.write_text(
        "O=C(O)[C@@H]1O[C@@H](Oc2cc3oc(-c4ccccc4)cc(=O)c3c(O)c2O)[C@H](O)[C@@H](O)[C@H]1O Baicalin\n"
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O Ibuprofen\n",
        encoding="utf-8",
    )
    screen_dir = tmp_path / "real_vina_screen"
    rc_screen = cli_main(
        [
            "screen",
            "--non-interactive",
            "--receptor",
            str(FIXTURES_DIR / "1HSG.pdb"),
            "--library",
            str(lib_file),
            "--box-center",
            f"{center[0]:.3f},{center[1]:.3f},{center[2]:.3f}",
            "--box-size",
            "20.0,20.0,20.0",
            "--tcm-mode",
            "--tier1-ratio",
            "1.0",
            "--tier2-ratio",
            "1.0",
            "--seeds",
            "42,1024,2026",
            "--no-plip-tier3",
            "--no-gnina-rescore",
            "--cpu",
            "8",
            "--cpu-per-job",
            "4",
            "--prep-workers",
            "1",
            "--scratch-policy",
            "compact",
            "--out",
            str(screen_dir),
            "--json",
        ]
    )
    assert rc_screen == 0
    screen_stdout = capsys.readouterr().out
    screen_manifest = json.loads(screen_stdout)
    assert screen_manifest["ok"] is True
    assert (screen_dir / "inputs_pdbqt").is_dir()
    assert (screen_dir / ARCHIVE_FILENAME).is_file()
    assert not (screen_dir / "tier1").exists()
    assert not (screen_dir / "tier2").exists()
    if crystal_sdf is not None and crystal_sdf.is_file():
        shutil.copyfile(crystal_sdf, screen_dir / "crystal_ligand.sdf")

    rc_verify = cli_main(["verify", str(screen_dir), "--recalculate", "--json"])
    verify_payload = json.loads(capsys.readouterr().out)
    assert rc_verify == 0, f"verify --recalculate failed: {json.dumps(verify_payload, ensure_ascii=False)}"
    tests_by_id = {t["test_id"]: t for t in verify_payload["tests"]}
    for tid in ("T1", "T2", "T3", "T5", "T6"):
        assert tests_by_id[tid]["passed"] is True and tests_by_id[tid]["status"] == "PASS", (
            f"{tid} did not PASS: {tests_by_id[tid]}"
        )
    assert "Δmax=0.00 kcal/mol, RMSD=0.00Å" in tests_by_id["T1"]["observed"]

    # 2. Single-job & Batch delivery.zip bundles from three-end Desktop/Web API
    lig = prepare_ligand_from_smiles(
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "Ibuprofen", tmp_path / "lig_prep"
    )
    job_work = tmp_path / "single_job_work"
    params = DockParams(exhaustiveness=4, num_modes=5, cpu=2, seed=77, scoring="vina")
    dock_res = vina_eng.dock(Path(rec.pdbqt_path), Path(lig.pdbqt_path), box, params, job_work)
    # Materialize pose_1.sdf like orchestrator
    from dockstudio.analysis.export import export_poses

    pose_sdfs = export_poses(
        job_work / "out.pdbqt",
        job_work,
        reference_smiles=lig.smiles,
        reference_pose_path=Path(lig.pdbqt_path),
    )
    for idx, p_sdf in enumerate(pose_sdfs):
        if idx < len(dock_res.poses) and p_sdf is not None:
            dock_res.poses[idx].file = str(p_sdf)

    now = datetime.now(timezone.utc)
    job = Job(
        id="job00001",
        project_id="proj1",
        status=JobStatus.completed,
        created_at=now,
        started_at=now,
        finished_at=now,
        request=DockJobRequest(
            engine="vina",
            receptor_id=rec.id,
            ligand_id=lig.id,
            box=box,
            params=params,
        ),
        result=dock_res,
    )
    proj = Project(id="proj1", name="VerifyZipProj", path=str(tmp_path), created_at=now)
    job_zip = build_job_delivery_zip(
        job,
        tmp_path / "delivery-job-job00001.zip",
        project=proj,
        receptor=rec,
        ligand=lig,
        job_dir=job_work,
    )
    rc_job_zip = cli_main(["verify", str(job_zip), "--recalculate", "--json"])
    job_zip_verify = json.loads(capsys.readouterr().out)
    assert rc_job_zip == 0, f"single-job zip verify failed: {job_zip_verify}"
    job_t_by_id = {t["test_id"]: t for t in job_zip_verify["tests"]}
    for tid in ("T1", "T2", "T3", "T5", "T6"):
        assert job_t_by_id[tid]["status"] == "PASS", f"job zip {tid}: {job_t_by_id[tid]}"
    assert "Δmax=0.00 kcal/mol, RMSD=0.00Å" in job_t_by_id["T1"]["observed"]

    batch_summary = BatchSummary(
        id="bat00001",
        project_id="proj1",
        name="VerifyBatch",
        engine="vina",
        receptor_id=rec.id,
        created_at=now,
        total=1,
        done=1,
        failed=0,
        running=0,
        queued=0,
        canceled=0,
        is_terminal=True,
    )
    batch_rows = [
        BatchRow(
            job_id=job.id,
            ligand_id=lig.id,
            ligand_name=lig.name or lig.id,
            smiles=lig.smiles,
            status=JobStatus.completed,
            top_affinity=dock_res.top_affinity,
        )
    ]
    batch_zip = build_batch_delivery_zip(
        batch_summary,
        batch_rows,
        {job.id: job},
        tmp_path / "delivery-batch-bat00001.zip",
        project=proj,
        receptor=rec,
        ligands_by_id={lig.id: lig},
    )
    rc_batch_zip = cli_main(["verify", str(batch_zip), "--recalculate", "--json"])
    batch_zip_verify = json.loads(capsys.readouterr().out)
    assert rc_batch_zip == 0, f"batch zip verify failed: {batch_zip_verify}"
    batch_t_by_id = {t["test_id"]: t for t in batch_zip_verify["tests"]}
    for tid in ("T1", "T2", "T3", "T5", "T6"):
        assert batch_t_by_id[tid]["status"] == "PASS", f"batch zip {tid}: {batch_t_by_id[tid]}"
