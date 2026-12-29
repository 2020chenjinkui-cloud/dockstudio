"""Verification tests for the four P0 architectural upgrades:

- P0-3: Cross-platform thread-safe Stage-2 ``spawn`` worker pool.
- P0-1: Active Learning lazy on-demand 3D preparation, ``--resume``, and ``--target sile``.
- P0-2: Native MCP async long-running task handle trio (``*_start``, ``status``, ``cancel``).
- P0-4: Strict OpenMM-OBC2 backend honesty (never mislabel RDKit fallbacks as ``openmm_obc2``).
"""

from __future__ import annotations

import csv
import json
import os
import sys
import threading
import time
import warnings
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from dockstudio.analysis import orthogonal_refine, scoring_rigor
from dockstudio.cli import main as cli_main
from dockstudio.core.active_learning import run_active_learning_screen
from dockstudio.degradation import LEDGER
from dockstudio.engines.base import BaseEngine, EngineManifest
from dockstudio.mcp_server import McpTaskManager, dispatch_mcp_tool
from dockstudio.models import (
    STRAIN_METHOD_SOFT,
    STRAIN_SOLVENT_OBC2,
    Box,
    DockParams,
    DockResult,
    Pose,
)
from dockstudio.prep.library import run_stage2_batch, stage2_watchdog_available
from dockstudio.prep.receptor import prepare_receptor

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


class _FastOracleEngine(BaseEngine):
    """Deterministic scoring oracle for fast AL unit tests."""

    manifest = EngineManifest(
        name="p0_oracle",
        version="1.0.0",
        scoring_functions=["vina"],
        supports_batch_ligands=False,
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
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        text = Path(ligand_pdbqt).read_text(encoding="utf-8", errors="replace")
        n_arom = sum(
            1
            for ln in text.splitlines()
            if ln.startswith(("ATOM  ", "HETATM")) and ln.rstrip().endswith(" A")
        )
        n_heavy = sum(
            1
            for ln in text.splitlines()
            if ln.startswith(("ATOM  ", "HETATM"))
            and not ln.rstrip().endswith((" H", " HD"))
        )
        aff = round(-10.5 - 0.05 * n_arom, 3) if n_arom >= 12 else round(-4.8 - 0.04 * n_heavy, 3)

        shifted: list[str] = []
        for ln in text.splitlines():
            if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
                x = float(ln[30:38]) + box.center[0]
                y = float(ln[38:46]) + box.center[1]
                z = float(ln[46:54]) + box.center[2]
                shifted.append(f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}")
            else:
                shifted.append(ln)
        out_pdbqt = (
            f"MODEL 1\nREMARK VINA RESULT:   {aff:.3f}      0.000      0.000\n"
            + "\n".join(shifted).rstrip()
            + "\nENDMDL\n"
        )
        (work_dir / "out.pdbqt").write_text(out_pdbqt, encoding="utf-8")
        return DockResult(
            engine=self.manifest.name,
            engine_version=self.manifest.version,
            params=params,
            box=box,
            poses=[Pose(index=1, affinity=aff, rmsd_lb=0.0, rmsd_ub=0.0)],
            log="ok",
            run_dir=str(work_dir),
        )


def _write_24_mol_smi(path: Path) -> Path:
    actives = [
        "c1ccc(-c2ccccc2)cc1 Biphenyl_1",
        "Cc1ccc(-c2ccccc2)cc1 Biphenyl_2",
        "COc1ccc(-c2ccccc2)cc1 Biphenyl_3",
        "Fc1ccc(-c2ccccc2)cc1 Biphenyl_4",
        "Oc1ccc(-c2ccccc2)cc1 Biphenyl_5",
        "CCc1ccc(-c2ccc(C)cc2)cc1 Biphenyl_6",
    ]
    decoys = [f"{'C' * k}O Alkanol_{k}" for k in range(3, 15)] + [
        "CC(=O)NCC Acetamide_1",
        "CCC(=O)O PropionicAcid",
        "CCCC(=O)O ButyricAcid",
        "CCN(CC)CC Triethylamine",
        "C1CCCCC1O Cyclohexanol",
        "CC(C)CCO IsoamylAlcohol",
    ]
    path.write_text("\n".join(actives + decoys) + "\n", encoding="utf-8")
    return path


def _no_unreaped_children() -> bool:
    try:
        pid, _ = os.waitpid(-1, os.WNOHANG)
    except ChildProcessError:
        return True
    return pid == 0 and False


# ---------------------------------------------------------------------------
# P0-3: Thread-safe cross-platform Stage-2 spawn worker pool
# ---------------------------------------------------------------------------


def test_p0_3_stage2_spawn_pool_under_active_thread() -> None:
    assert stage2_watchdog_available(1) is False
    assert stage2_watchdog_available(2) is True

    stop_evt = threading.Event()
    ticks = 0

    def _bg_worker() -> None:
        nonlocal ticks
        while not stop_evt.is_set():
            ticks += 1
            time.sleep(0.01)

    t = threading.Thread(target=_bg_worker, daemon=True)
    t.start()
    try:
        jobs = [
            (Chem.MolFromSmiles("CCO"), "ethanol"),
            (Chem.MolFromSmiles("c1ccccc1"), "benzene"),
            (Chem.MolFromSmiles("CC(=O)O"), "acetic"),
            (Chem.MolFromSmiles("Cc1ccc(-c2ccccc2)cc1"), "methylbiphenyl"),
        ]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            results = run_stage2_batch(jobs, prep_workers=2, prep_timeout=30.0)
    finally:
        stop_evt.set()
        t.join(timeout=2.0)

    assert ticks > 0
    fork_warnings = [w for w in caught if "fork()" in str(w.message)]
    assert fork_warnings == [], f"Unexpected fork() warning under spawn pool: {fork_warnings}"
    assert [k for k, _ in results] == ["ok", "ok", "ok", "ok"]
    expected_heavy = [3, 6, 4, 13]
    for exp_h, (_, val) in zip(expected_heavy, results, strict=True):
        mol_3d, min_e, qc = val
        assert mol_3d.GetNumConformers() == 1
        assert mol_3d.GetNumHeavyAtoms() == exp_h
        assert isinstance(min_e, float)
        assert qc is not None
    if os.name == "posix":
        assert _no_unreaped_children(), "spawn pool left unreaped child process"


# ---------------------------------------------------------------------------
# P0-1: AL lazy 3D prep + --resume + --target sile
# ---------------------------------------------------------------------------


def test_p0_1_al_lazy_3d_prep_resume_and_sile_target(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rec = prepare_receptor(
        (FIXTURES_DIR / "1HSG.pdb").read_bytes(), "1HSG.pdb", tmp_path / "rec_prep"
    )
    rec_pdb = Path(rec.pdbqt_path).parent / "receptor_protein.pdb"
    center = rec.cocrystal_ligands[0].center
    smi_path = _write_24_mol_smi(tmp_path / "pool24.smi")

    al_dir = tmp_path / "al_lazy"
    m1 = run_active_learning_screen(
        receptor_pdbqt=Path(rec.pdbqt_path),
        protein_pdb=rec_pdb,
        receptor_id=rec.id,
        library_path=smi_path,
        box=Box(center=center, size=(22.0, 22.0, 22.0)),
        out_dir=al_dir,
        engine=_FastOracleEngine(),
        init_batch_size=4,
        batch_per_round=3,
        max_rounds=1,  # R0 (4) + R1 (3) = 7 docked
        acquisition="ucb",
        target="affinity",
        seed=42,
        tcm_mode=False,
        posecheck_gate="warn",
        plateau_patience=0,
    )
    b1 = m1["budget"]
    assert b1["lazy_3d_prep"] is True
    assert b1["n_docking_pool"] == 24
    assert b1["n_3d_prepared"] == 7
    assert b1["n_actually_docked"] == 7
    assert b1["prep_3d_saved_percent"] > 70.0
    assert b1["funnel_is_conserved"] is True
    assert b1["resumed_from_round"] is None
    assert (al_dir / "al_checkpoint.jsonl").is_file()

    # Check verify --json PASS after initial lazy 3D run
    rc_v1 = cli_main(["verify", str(al_dir), "--json"])
    ver1 = json.loads(capsys.readouterr().out)
    assert rc_v1 == 0, f"verify failed after lazy AL run: {ver1}"

    # Read docked IDs from round 0..1
    with (al_dir / "al_surrogate_predictions.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        rows_r1 = list(csv.DictReader(fh))
    docked_r1 = {r["Ligand_ID"] for r in rows_r1 if r["Was_Docked"] == "1"}
    assert len(docked_r1) == 7

    # Resume to max_rounds=2 -> MUST only prepare & dock 3 new molecules (total 10/24, zero redock!)
    m2 = run_active_learning_screen(
        receptor_pdbqt=Path(rec.pdbqt_path),
        protein_pdb=rec_pdb,
        receptor_id=rec.id,
        library_path=smi_path,
        box=Box(center=center, size=(22.0, 22.0, 22.0)),
        out_dir=al_dir,
        engine=_FastOracleEngine(),
        init_batch_size=4,
        batch_per_round=3,
        max_rounds=2,
        acquisition="ucb",
        target="affinity",
        seed=42,
        tcm_mode=False,
        posecheck_gate="warn",
        plateau_patience=0,
        resume=True,
    )
    b2 = m2["budget"]
    assert b2["resumed_from_round"] == 1
    assert b2["n_3d_prepared"] == 10
    assert b2["n_actually_docked"] == 10
    assert b2["funnel_is_conserved"] is True
    assert len(m2["rounds"]) == 3

    ckpt_lines = [
        json.loads(ln)
        for ln in (al_dir / "al_checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(ckpt_lines) == 3
    all_docked_across_rounds: list[str] = []
    for ck in ckpt_lines:
        all_docked_across_rounds.extend(ck["batch_docked_ids"])
    assert len(all_docked_across_rounds) == len(set(all_docked_across_rounds)) == 10

    # Target="sile" mode
    al_sile_dir = tmp_path / "al_sile"
    m_sile = run_active_learning_screen(
        receptor_pdbqt=Path(rec.pdbqt_path),
        protein_pdb=rec_pdb,
        receptor_id=rec.id,
        library_path=smi_path,
        box=Box(center=center, size=(22.0, 22.0, 22.0)),
        out_dir=al_sile_dir,
        engine=_FastOracleEngine(),
        init_batch_size=4,
        batch_per_round=3,
        max_rounds=1,
        target="sile",
        seed=42,
        tcm_mode=False,
        posecheck_gate="warn",
        plateau_patience=0,
    )
    assert m_sile["target"] == "sile"
    assert m_sile["budget"]["target"] == "sile"
    assert m_sile["budget"]["funnel_is_conserved"] is True
    with (al_sile_dir / "al_surrogate_predictions.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as fh:
        sile_rows = list(csv.DictReader(fh))
    assert all(r["Target_Mode"] == "sile" for r in sile_rows)
    docked_sile = [r for r in sile_rows if r["Was_Docked"] == "1"]
    assert len(docked_sile) == 7
    assert all(r["Observed_SILE"] != "" for r in docked_sile)


# ---------------------------------------------------------------------------
# P0-2: MCP async task handle trio (start, status, cancel)
# ---------------------------------------------------------------------------


def test_p0_2_mcp_async_al_screen_start_poll_and_cancel(tmp_path: Path) -> None:
    rec = prepare_receptor(
        (FIXTURES_DIR / "1HSG.pdb").read_bytes(), "1HSG.pdb", tmp_path / "rec_prep"
    )
    center_str = ",".join(f"{v:.2f}" for v in rec.cocrystal_ligands[0].center)
    smi_path = tmp_path / "mini_pool.smi"
    smi_path.write_text(
        "c1ccc(-c2ccccc2)cc1 Biph1\n"
        "CCO Ethanol\n"
        "c1ccccc1 Benzene\n"
        "CC(=O)O Acetic\n"
        "CCC(=O)O Propionic\n"
        "CCCC(=O)O Butyric\n",
        encoding="utf-8",
    )

    vina_env = os.environ.get("DOCKSTUDIO_VINA")
    if vina_env and Path(vina_env).is_file():
        run_dir = tmp_path / "mcp_async_al"
        ok_start, start_info = dispatch_mcp_tool(
            "dockstudio_al_screen_start",
            {
                "receptor_path": str(rec.pdbqt_path),
                "library_path": str(smi_path),
                "out_dir": str(run_dir),
                "box_center": center_str,
                "engine": "vina",
                "init_batch_size": 2,
                "batch_per_round": 2,
                "max_rounds": 1,
                "tcm_mode": False,
                "cpu": 2,
                "cpu_per_job": 2,
                "posecheck_gate": "warn",
                "plateau_patience": 0,
            },
        )
        assert ok_start is True
        task_id = start_info["task_id"]
        assert start_info["status"] == "running"
        assert (run_dir / "mcp_task.json").is_file()

        deadline = time.monotonic() + 120.0
        final_status: dict = {}
        while time.monotonic() < deadline:
            ok_st, st = dispatch_mcp_tool("dockstudio_task_status", {"task_id": task_id})
            assert ok_st is True
            if st["status"] != "running":
                final_status = st
                break
            time.sleep(0.5)

        assert final_status.get("status") == "completed", f"Async AL did not complete: {final_status}"
        assert final_status["manifest_summary"]["budget"]["funnel_is_conserved"] is True
        assert final_status["manifest_summary"]["budget"]["lazy_3d_prep"] is True

    # Cancel test using a real sleeping subprocess managed by McpTaskManager
    mgr = McpTaskManager()
    cancel_dir = tmp_path / "cancel_task"
    cancel_dir.mkdir(parents=True, exist_ok=True)
    # Launch `python -c "import time; time.sleep(60)"` via subprocess directly under same manager contract
    info = mgr.start_cli_task("dummy_sleep", [], cancel_dir)
    # Replace task with a long-running child process group to reliably verify SIGTERM/SIGKILL
    mgr.cancel(task_id=info["task_id"])

    import subprocess

    log_path = cancel_dir / "mcp_task.log"
    log_fh = log_path.open("wb")
    sleep_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=(os.name == "posix"),
    )
    tid = "canceltest01"
    meta = {
        "task_id": tid,
        "command": "sleep",
        "argv": [],
        "pid": sleep_proc.pid,
        "status": "running",
        "run_dir": str(cancel_dir),
        "meta_path": str(cancel_dir / "mcp_task.json"),
        "log_path": str(log_path),
        "started_at": "2026-01-01T00:00:00Z",
        "ended_at": None,
        "exit_code": None,
    }
    mgr._write_meta(cancel_dir / "mcp_task.json", meta)
    mgr._tasks[tid] = {
        "proc": sleep_proc,
        "log_fh": log_fh,
        "run_dir": cancel_dir,
        "meta_path": cancel_dir / "mcp_task.json",
        "log_path": log_path,
        "meta": meta,
    }
    ok_c, c_res = mgr.cancel(task_id=tid)
    assert ok_c is True
    assert c_res["status"] == "cancelled"
    assert sleep_proc.poll() is not None


# ---------------------------------------------------------------------------
# P0-4: Strict OpenMM-OBC2 backend honesty
# ---------------------------------------------------------------------------


def test_p0_4_openmm_obc2_honesty_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    LEDGER.clear()
    rec = prepare_receptor(
        (FIXTURES_DIR / "1HSG.pdb").read_bytes(), "1HSG.pdb", tmp_path / "rec_prep"
    )
    rec_pdb = Path(rec.pdbqt_path).parent / "receptor_protein.pdb"

    mol = Chem.AddHs(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)
    heavy = Chem.RemoveHs(mol)
    sdf_path = tmp_path / "aspirin.sdf"
    sdf_path.write_text(Chem.MolToMolBlock(heavy), encoding="utf-8")

    def _boom_relax(*_args, **_kwargs):
        raise RuntimeError("simulated OpenMM failure")

    monkeypatch.setattr(orthogonal_refine, "openmm_obc2_available", lambda: True)
    monkeypatch.setattr(orthogonal_refine, "_minimize_openmm_obc2_pocket", _boom_relax)

    # backend="auto" must honestly fall back to rdkit_mmff94s_pocket and record degradation
    res_auto = orthogonal_refine.relax_pose_in_pocket(
        ligand_id="aspirin",
        ligand_name="Aspirin",
        pose_sdf_path=sdf_path,
        receptor_path=rec_pdb,
        out_pose_sdf=tmp_path / "aspirin_rel.sdf",
        backend="auto",
        max_steps=50,
    )
    assert res_auto["backend_method"] == "rdkit_mmff94s_pocket"
    assert res_auto["backend_method"] != "openmm_obc2"
    assert any(d["category"] == "RELAX_BACKEND_FALLBACK" for d in LEDGER.as_rows())

    # backend="openmm" must fail closed
    with pytest.raises(RuntimeError, match="OpenMM OBC2"):
        orthogonal_refine.relax_pose_in_pocket(
            ligand_id="aspirin",
            ligand_name="Aspirin",
            pose_sdf_path=sdf_path,
            receptor_path=rec_pdb,
            out_pose_sdf=tmp_path / "never.sdf",
            backend="openmm",
            max_steps=50,
        )

    # scoring_rigor.evaluate_solvent_strain honesty check
    LEDGER.clear()

    def _boom_strain(*_args, **_kwargs):
        raise RuntimeError("simulated OBC2 strain failure")

    monkeypatch.setattr(scoring_rigor, "openmm_obc2_available", lambda: True)
    monkeypatch.setattr(scoring_rigor, "_evaluate_obc2_strain", _boom_strain)

    _se, _ca, _ih, method, _ex = scoring_rigor.evaluate_solvent_strain(
        mol,
        affinity=-7.5,
        strain_solvent=STRAIN_SOLVENT_OBC2,
    )
    assert method == STRAIN_METHOD_SOFT
    assert any(d["category"] == "OBC2_STRAIN_FALLBACK" for d in LEDGER.as_rows())
