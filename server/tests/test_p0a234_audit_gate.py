"""P0a-3 / P0a-4: elimination audit, chemotype retention, pose-check gates.

Covers the parts of the plan (§P0a-3, §P0a-4) that the pre-existing tests did not:

* ``record_tier2`` persists ``strain_energy / affinity_corrected / is_strain_ok /
  sile / le / n_heavy`` - without them the MKK4 post-mortem could not say whether
  the 65 tier-2 glycosides died of strain, convergence or the ratio cut;
* every funnel elimination carries an ``eliminated_by`` in ``eliminated.jsonl``
  (``tier1_cutoff`` / ``tier1_sile`` [legacy, read-only] / ``tier2_strain`` /
  ``tier2_convergence`` / ``tier2_ratio`` / ``dock_failed`` /
  ``posecheck_bond_length``);
* a positive affinity is a *failed dock* at runtime - fresh dock, GPU batch,
  checkpoint resume and single-tier alike - not only in the exported CSV;
* ``funnel_by_chemotype.csv`` reports plain/glycoside/aglycone/macrocycle
  retention;
* the PoseCheck bond-length gate blocks on ``error`` (default) and only warns on
  ``warn``, both in the screening runner and in ``analysis.export.export_poses``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from rdkit import Chem

from dockstudio.analysis.export import (
    export_poses,
    gate_pose_bond_lengths,
)
from dockstudio.core.screen_runner import (
    CHEMOTYPE_AGLYCONE,
    CHEMOTYPE_GLYCOSIDE,
    CHEMOTYPE_MACROCYCLE,
    CHEMOTYPE_ORDER,
    CHEMOTYPE_PLAIN,
    FUNNEL_BY_CHEMOTYPE_COLUMNS,
    CheckpointManager,
    CheckpointState,
    ScreeningRunner,
    classify_chemotype,
    export_funnel_by_chemotype_csv,
)
from dockstudio.models import (
    Box,
    DockingError,
    DockParams,
    DockResult,
    LigandQCProfile,
    Pose,
    PreparedLigand,
    ScreeningConfig,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _lig(lig_id: str, smiles: str | None = "CCO", **kw) -> PreparedLigand:
    return PreparedLigand(
        id=lig_id,
        source="file",
        pdbqt_path=f"/tmp/{lig_id}.pdbqt",
        name=kw.pop("name", lig_id),
        smiles=smiles,
        **kw,
    )


def _pose_dir(tmp_path: Path, name: str) -> Path:
    """A run dir holding a parseable out.pdbqt (resume paths require a pose file)."""
    run_dir = tmp_path / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "out.pdbqt").write_text("MODEL 1\nENDMDL\n", encoding="utf-8")
    return run_dir


def _ledger(out_dir: Path) -> dict[str, dict]:
    """``eliminated.jsonl`` as ``ligand_id -> record`` (last line wins)."""
    path = out_dir / "eliminated.jsonl"
    if not path.is_file():
        return {}
    import json

    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rows[str(rec["ligand_id"])] = rec
    return rows


def _bare_runner(tmp_path: Path, **cfg) -> ScreeningRunner:
    """A runner wired far enough to exercise the tier/finalize internals offline."""
    from dockstudio.core import screen_runner as sr

    out_dir = tmp_path / "run"
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = sr.ScreeningRunner.__new__(sr.ScreeningRunner)
    runner.config = ScreeningConfig(**cfg)
    runner.out_dir = out_dir
    runner.checkpoint = sr.CheckpointManager(out_dir / "checkpoint.jsonl")
    runner.ligand_dict = {}
    runner._cancel_requested = False
    runner._hard_abort = None
    runner._aborted_ids = set()
    runner._tier_truncated = {1: set(), 2: set(), 3: set()}
    runner._tier_failed = {1: 0, 2: 0, 3: 0}
    runner._dock_failed_ids = set()
    runner._posecheck_gated_ids = set()
    runner._eliminated_by = {}
    runner._effective_dock_cpu = 2
    runner.cpu_per_job = 2
    runner.receptor_pdbqt = None
    runner.protein_pdb = None
    runner.prepared_lib = None
    runner.engine = type("E", (), {"manifest": type("M", (), {"name": "vina"})()})()
    return runner


# ---------------------------------------------------------------------------
# 1. record_tier2 audit fields
# ---------------------------------------------------------------------------


class TestRecordTier2AuditFields:
    def test_record_tier2_persists_the_values_the_decision_used(self, tmp_path):
        ckpt = CheckpointManager(tmp_path / "ck" / "checkpoint.jsonl")
        ckpt.record_tier2(
            "L1",
            affinity_mean=-8.4,
            affinity_std=0.12,
            pose_rmsd_seed=0.5,
            is_converged=True,
            seed_affinities=[-8.3, -8.5, -8.4],
            seed_run_dirs=["/tmp/s1", "/tmp/s2", "/tmp/s3"],
            strain_energy=4.25,
            affinity_corrected=-8.9,
            is_strain_ok=False,
            sile=1.42,
            le=0.31,
            n_heavy=27,
        )
        rec = ckpt.load_completed().by_id["L1"]
        assert rec["strain_energy"] == 4.25
        assert rec["affinity_corrected"] == -8.9
        assert rec["is_strain_ok"] is False
        assert rec["sile"] == 1.42
        assert rec["le"] == 0.31
        assert rec["n_heavy"] == 27

    def test_evaluate_tier2_ligand_writes_the_audit_fields(self, tmp_path):
        runner = _bare_runner(tmp_path, enable_tiered_funnel=True)
        lig = _lig("L1", "CCO")
        row = {
            "ligand": lig,
            "affinity": -7.0,
            "sile": 1.0,
            "le": 0.3,
            "lle": 4.0,
            "run_dir": str(tmp_path),
        }
        result = runner._evaluate_tier2_ligand(
            lig, row, tmp_path, [str(tmp_path)], [-8.0, -8.1], [None, None], [None, None]
        )
        rec = runner.checkpoint.load_completed().by_id["L1"]
        for key in ("strain_energy", "affinity_corrected", "is_strain_ok", "sile", "le", "n_heavy"):
            assert key in rec, f"record_tier2 is missing {key}"
        assert rec["n_heavy"] == 3
        assert rec["sile"] == pytest.approx(result["sile"])
        assert rec["is_strain_ok"] is True


# ---------------------------------------------------------------------------
# 2. eliminated_by ledger
# ---------------------------------------------------------------------------


class TestEliminatedByLedger:
    def test_tier1_cutoff_records_the_cut(self, tmp_path):
        """P1-9: the tier-1 reason is ``tier1_cutoff``, not ``tier1_sile``.

        Promotion is now ``SILE Top X% ∪ Affinity Top Y%``, so a molecule dropped
        by the cut-off did not necessarily lose on SILE.  The *behaviour* asserted
        here is unchanged from P0 (highest-SILE molecule survives the cap); only
        the ledger vocabulary moved.  ``tier1_sile`` stays loadable for old
        ledgers - see ``TestResumeEliminationLedger``.
        """
        runner = _bare_runner(
            tmp_path,
            enable_tiered_funnel=True,
            tier1_keep_ratio=1.0,
            # Single-track so this test keeps exercising the cap rather than the
            # union; the dual-track cases live in tests/test_p1_tier1_dual_track.py.
            tier1_affinity_ratio=0.0,
            tier1_max_candidates=1,
        )
        completed = {}
        for i in range(3):
            lid = f"L{i}"
            run_dir = _pose_dir(tmp_path, f"t1_{i}")
            runner.ligand_dict[lid] = _lig(lid)
            completed[lid] = {
                "tier": 1,
                "ligand_id": lid,
                "affinity": -7.0 - i,
                "sile": 3.0 - i,
                "le": 0.3,
                "lle": 4.0,
                "run_dir": str(run_dir),
            }
        passed = runner._run_tier1(completed)
        assert [r["ligand"].id for r in passed] == ["L0"]  # highest SILE kept
        ledger = _ledger(runner.out_dir)
        assert ledger["L1"]["eliminated_by"] == "tier1_cutoff"
        assert ledger["L2"]["eliminated_by"] == "tier1_cutoff"
        assert ledger["L1"]["detail"]["sile"] == 2.0
        assert ledger["L1"]["detail"]["tier"] == 1
        # P1-9 ledger detail: both leaderboard positions plus the union size.
        assert ledger["L1"]["detail"]["sile_rank"] == 2
        assert ledger["L1"]["detail"]["kept_sile"] is True
        assert ledger["L1"]["detail"]["n_union"] == 3
        assert ledger["L1"]["detail"]["n_valid"] == 3

    def test_tier2_convergence_strain_and_ratio_are_distinguished(self, tmp_path):
        runner = _bare_runner(
            tmp_path, enable_tiered_funnel=True, tier2_keep_ratio=1.0, tier2_max_candidates=1
        )
        completed = {}
        tier1_rows = []
        for lid, sile, converged, strain_ok in (
            ("OK", 3.0, True, True),
            ("DIV", 2.0, False, True),
            ("STRAIN", 1.0, True, False),
            ("CUT", 0.5, True, True),
        ):
            lig = _lig(lid)
            runner.ligand_dict[lid] = lig
            seed_dir = _pose_dir(tmp_path, f"t2_{lid}")
            completed[lid] = {
                "tier": 2,
                "ligand_id": lid,
                "affinity_mean": -8.0,
                "affinity_std": 0.1,
                "pose_rmsd_seed": 0.4,
                "is_converged": converged,
                "is_strain_ok": strain_ok,
                "strain_energy": 12.0 if not strain_ok else 1.0,
                "seed_affinities": [-8.0],
                "seed_run_dirs": [str(seed_dir)],
            }
            tier1_rows.append(
                {
                    "ligand": lig,
                    "affinity": -7.5,
                    "sile": sile,
                    "le": 0.3,
                    "lle": 4.0,
                    "run_dir": str(seed_dir),
                }
            )
        passed = runner._run_tier2(tier1_rows, completed)
        assert [r["ligand"].id for r in passed] == ["OK"]
        ledger = _ledger(runner.out_dir)
        assert ledger["DIV"]["eliminated_by"] == "tier2_convergence"
        assert ledger["STRAIN"]["eliminated_by"] == "tier2_strain"
        assert ledger["CUT"]["eliminated_by"] == "tier2_ratio"
        assert "OK" not in ledger
        assert ledger["STRAIN"]["detail"]["strain_energy"] == 12.0
        assert ledger["CUT"]["detail"]["kept"] == 1

    def test_dock_failed_reason_is_recorded(self, tmp_path):
        runner = _bare_runner(tmp_path)
        runner._mark_dock_failed("X", reason="unphysical_positive")
        runner._mark_dock_failed("Y")
        ledger = _ledger(runner.out_dir)
        assert ledger["X"]["eliminated_by"] == "dock_failed"
        assert ledger["X"]["detail"]["reason"] == "unphysical_positive"
        assert ledger["Y"]["detail"] == {}
        # Idempotent: a retried failure must not append a second reason.
        runner._mark_dock_failed("X", reason="sentinel")
        assert runner._eliminated_by["X"] == "dock_failed"


# ---------------------------------------------------------------------------
# 3. Positive affinity = failed dock at runtime (not just in the CSV)
# ---------------------------------------------------------------------------


class TestPositiveAffinityIsDockFailed:
    def test_tier1_resume_marks_positive_record_failed(self, tmp_path):
        runner = _bare_runner(tmp_path, enable_tiered_funnel=True, tier1_keep_ratio=1.0)
        run_dir = _pose_dir(tmp_path, "t1_pos")
        lig = _lig("POS")
        runner.ligand_dict["POS"] = lig
        completed = {
            "POS": {
                "tier": 1,
                "ligand_id": "POS",
                "affinity": 12.5,  # positive "score" from an older checkpoint
                "sile": 9.9,
                "le": 1.0,
                "lle": 0.0,
                "run_dir": str(run_dir),
            }
        }
        passed = runner._run_tier1(completed)
        assert passed == [], "a positive affinity must not survive the tier-1 filter"
        assert "POS" in runner._dock_failed_ids
        assert _ledger(runner.out_dir)["POS"]["detail"]["reason"] == "unphysical_positive"

    def test_single_tier_collect_marks_positive_failed(self, tmp_path):
        runner = _bare_runner(tmp_path, enable_tiered_funnel=False)
        lig = _lig("POS")
        runner.ligand_dict["POS"] = lig
        res = DockResult(
            engine="mock",
            engine_version="1",
            params=DockParams(),
            box=Box(center=(0, 0, 0), size=(10, 10, 10)),
            poses=[Pose(index=1, affinity=12.5)],
            log="",
            run_dir=str(tmp_path),
        )
        runner._collect_single_tier_result(lig, res, tmp_path)
        assert "POS" in runner._dock_failed_ids
        assert _ledger(runner.out_dir)["POS"]["eliminated_by"] == "dock_failed"

    def test_tier2_evaluate_excludes_positive_seeds_from_convergence(self, tmp_path):
        runner = _bare_runner(tmp_path, enable_tiered_funnel=True)
        lig = _lig("POS")
        row = {
            "ligand": lig,
            "affinity": 12.5,
            "sile": 1.0,
            "le": 0.3,
            "lle": 4.0,
            "run_dir": str(tmp_path),
        }
        result = runner._evaluate_tier2_ligand(
            lig, row, tmp_path, [str(tmp_path)], [12.5, 13.0], [None, None], [None, None]
        )
        assert result["affinity_mean"] == 999.0
        assert result["is_converged"] is False
        assert result["affinity_seed0"] is None
        assert _ledger(runner.out_dir)["POS"]["detail"]["reason"] == "unphysical_positive"

    def test_tier2_resume_skips_positive_mean(self, tmp_path):
        runner = _bare_runner(tmp_path, enable_tiered_funnel=True, tier2_keep_ratio=1.0)
        lig = _lig("POS")
        runner.ligand_dict["POS"] = lig
        seed_dir = _pose_dir(tmp_path, "t2_pos")
        completed = {
            "POS": {
                "tier": 2,
                "ligand_id": "POS",
                "affinity_mean": 2.0,
                "affinity_std": 0.0,
                "pose_rmsd_seed": 0.0,
                "is_converged": True,
                "seed_affinities": [2.0],
                "seed_run_dirs": [str(seed_dir)],
            }
        }
        passed = runner._run_tier2(
            [
                {
                    "ligand": lig,
                    "affinity": -7.0,
                    "sile": 1.0,
                    "le": 0.3,
                    "lle": 4.0,
                    "run_dir": str(seed_dir),
                }
            ],
            completed,
        )
        assert passed == []
        assert "POS" in runner._dock_failed_ids


# ---------------------------------------------------------------------------
# 4. Chemotype classification and retention table
# ---------------------------------------------------------------------------


class TestChemotypeRetention:
    def test_classify_chemotype_precedence(self):
        assert classify_chemotype(_lig("A", derivative_type="aglycone")) == CHEMOTYPE_AGLYCONE
        gly = _lig("G", qc_profile=LigandQCProfile(is_glycoside=True))
        assert classify_chemotype(gly) == CHEMOTYPE_GLYCOSIDE
        # Cyclododecane: a 12-membered ring is a macrocycle.
        assert classify_chemotype(_lig("M", "C1CCCCCCCCCCC1")) == CHEMOTYPE_MACROCYCLE
        assert classify_chemotype(_lig("P", "CCO")) == CHEMOTYPE_PLAIN
        # Metadata-light fallback: the id suffix encodes the TCM derivative kind.
        assert classify_chemotype(None, "x_aglycone") == CHEMOTYPE_AGLYCONE
        assert classify_chemotype(None, "x_glycoside") == CHEMOTYPE_GLYCOSIDE
        assert classify_chemotype(None, "x") == CHEMOTYPE_PLAIN

    def test_retention_table_counts_and_rates(self, tmp_path):
        ligs = {
            "P": _lig("P", "CCO"),
            "G": _lig("G", "OC[C@H]1O[C@@H](O)CC1", qc_profile=LigandQCProfile(is_glycoside=True)),
            "A": _lig("A", "CCO", derivative_type="aglycone"),
            "M": _lig("M", "C1CCCCCCCCCCC1"),
        }
        by_tier: dict[int, dict[str, dict]] = {1: {}, 2: {}, 3: {}}
        for lid in ligs:
            by_tier[1][lid] = {"tier": 1, "ligand_id": lid, "affinity": -7.0}
        by_tier[2]["G"] = {"tier": 2, "ligand_id": "G", "affinity_mean": -8.0}
        by_tier[3]["P"] = {"tier": 3, "ligand_id": "P"}
        state = CheckpointState(by_tier, {})

        out = tmp_path / "chem" / "funnel_by_chemotype.csv"
        _, n = export_funnel_by_chemotype_csv(
            state,
            ligs,
            out,
            delivered_ids={"P"},
            dock_failed_ids={"M"},
            eliminated_by={"G": "tier2_strain", "A": "tier1_sile", "M": "dock_failed"},
        )
        assert n == 4
        raw = out.read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf")
        with open(out, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            assert tuple(reader.fieldnames or ()) == FUNNEL_BY_CHEMOTYPE_COLUMNS
            rows = {r["Chemotype"]: r for r in reader}
        assert set(rows) == set(CHEMOTYPE_ORDER)
        assert rows["plain"]["N_Input"] == "1"
        assert rows["plain"]["N_Tier3_Scored"] == "1"
        assert rows["plain"]["N_Delivered"] == "1"
        assert rows["plain"]["Retention_Delivered"] == "1.0000"
        assert rows["glycoside"]["N_Tier2_Scored"] == "1"
        assert rows["glycoside"]["N_Eliminated"] == "1"
        assert rows["glycoside"]["Retention_Delivered"] == "0.0000"
        assert rows["aglycone"]["N_Eliminated"] == "1"
        assert rows["macrocycle"]["N_Dock_Failed"] == "1"
        # A dock_failed molecule is not also counted as a funnel elimination.
        assert rows["macrocycle"]["N_Eliminated"] == "0"

    def test_empty_class_still_reported_with_blank_rate(self, tmp_path):
        out = tmp_path / "chem2" / "funnel_by_chemotype.csv"
        export_funnel_by_chemotype_csv(
            CheckpointState({1: {}, 2: {}, 3: {}}, {}), {"P": _lig("P")}, out
        )
        with open(out, "r", encoding="utf-8-sig", newline="") as f:
            rows = {r["Chemotype"]: r for r in csv.DictReader(f)}
        assert rows["macrocycle"]["N_Input"] == "0"
        assert rows["macrocycle"]["Retention_Tier1"] == ""


# ---------------------------------------------------------------------------
# 5. PoseCheck bond-length gate: error (default) vs warn
# ---------------------------------------------------------------------------


_BOND_ALERT = "POSECHECK_bond_length: 键长异常：原子 31-32 距离 19.04 Å，超出合理范围。"


class TestPosecheckGate:
    def test_gate_blocks_on_error_and_warns_on_warn(self, tmp_path):
        runner = _bare_runner(tmp_path)
        alerts = [_BOND_ALERT]
        runner.config.posecheck_gate = "error"
        assert runner._posecheck_gate_blocks(alerts) == _BOND_ALERT
        runner.config.posecheck_gate = "warn"
        assert runner._posecheck_gate_blocks(alerts) is None
        # Unknown value fails closed (a gate must not silently degrade).
        runner.config.posecheck_gate = "bogus"
        assert runner._posecheck_gate_blocks(alerts) == _BOND_ALERT
        # Non bond-length PoseCheck issues are never a gate.
        runner.config.posecheck_gate = "error"
        assert runner._posecheck_gate_blocks(["POSECHECK_clash: 原子碰撞"]) is None

    def test_record_posecheck_gated_writes_ledger(self, tmp_path):
        runner = _bare_runner(tmp_path)
        runner._record_posecheck_gated("L1", _BOND_ALERT, tier=3, detail={"strain_energy": 1.0})
        runner._record_posecheck_gated("L1", _BOND_ALERT, tier=3)  # idempotent
        assert runner._posecheck_gated_ids == {"L1"}
        ledger = _ledger(runner.out_dir)
        assert ledger["L1"]["eliminated_by"] == "posecheck_bond_length"
        assert "19.04" in ledger["L1"]["detail"]["alert"]
        assert ledger["L1"]["detail"]["tier"] == 3

    def test_single_tier_gate_error_drops_candidate_warn_keeps_it(self, tmp_path, monkeypatch):
        def _run(gate: str):
            runner = _bare_runner(tmp_path / gate, enable_tiered_funnel=False)
            runner.config.posecheck_gate = gate
            lig = _lig("L1", "CCO")
            runner.ligand_dict["L1"] = lig
            run_dir = _pose_dir(tmp_path / gate, "dock_L1")
            runner.checkpoint.record_single("L1", -8.0, 1.0, 0.3, 4.0, str(run_dir), 1)
            completed = runner.checkpoint.load_completed()
            monkeypatch.setattr(
                ScreeningRunner,
                "_restore_pose_for_ligand",
                lambda self, lig, pose_path: (None, None),
            )
            monkeypatch.setattr(
                ScreeningRunner,
                "_pose_geometry_qc",
                lambda self, lig_id, pose_mol, work_dir: (False, [_BOND_ALERT]),
            )
            report = runner._run_single_tier(
                n_raw=1,
                n_desalt=0,
                n_dedup=0,
                n_chiral=0,
                n_prep=0,
                n_ready=1,
                checkpoint_state=completed,
            )
            return runner, report

        runner_err, report_err = _run("error")
        assert report_err.candidates == [], "a bond-length failure must not reach the final table"
        assert report_err.n_posecheck_gated == 1
        assert _ledger(runner_err.out_dir)["L1"]["eliminated_by"] == "posecheck_bond_length"
        # P0a-3: the chemotype retention table is part of the delivery set.
        assert (runner_err.out_dir / "funnel_by_chemotype.csv").is_file()

        runner_warn, report_warn = _run("warn")
        assert [c.ligand_id for c in report_warn.candidates] == ["L1"]
        assert report_warn.n_posecheck_gated == 0
        assert any("POSECHECK_bond_length" in a for a in report_warn.candidates[0].alerts)
        assert "L1" not in _ledger(runner_warn.out_dir)


# ---------------------------------------------------------------------------
# 6. Generic pose export reuses the same 1.9 Å gate
# ---------------------------------------------------------------------------


def _write_bonded_sdf(
    path: Path, bond_length: float, smiles: str = "CC", bond: tuple[int, int] = (0, 1)
) -> Path:
    """Write an SDF with one stretched bond (``bond``) of ``bond_length`` Å.

    The moved atom is terminal in the heavy-atom graph, so exactly one heavy-atom
    bond is out of range (H bonds are skipped by the PoseCheck rule).
    """
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    conf = mol.GetConformer()
    a, b = bond
    pa = conf.GetAtomPosition(a)
    conf.SetAtomPosition(b, (pa.x + bond_length, pa.y, pa.z))
    path.write_text(Chem.MolToMolBlock(mol), encoding="utf-8")
    return path


class TestExportPoseGate:
    def test_error_blocks_19A_bond_and_names_it(self, tmp_path):
        sdf = _write_bonded_sdf(tmp_path / "pose_1.sdf", 19.04)
        with pytest.raises(DockingError) as excinfo:
            gate_pose_bond_lengths(sdf, gate="error")
        message = str(excinfo.value)
        assert "bond_length" in message
        assert "19.0" in message
        assert "1.9" in message  # the reused threshold, not a new 2.5 Å rule
        assert "pose_1.sdf" in message

    def test_warn_returns_alert_without_raising(self, tmp_path):
        sdf = _write_bonded_sdf(tmp_path / "pose_1.sdf", 19.04)
        alerts = gate_pose_bond_lengths(sdf, gate="warn")
        assert alerts and "19.0" in alerts[0]

    def test_macrocycle_control_201A_bond_is_still_blocked(self, tmp_path):
        """pose_0563f6e0.sdf: C(arom)-C(conj) SINGLE 2.0116 Å - a real ``bond_length``
        failure (PoseBusters agrees), so the 1.9 Å ceiling must not be relaxed."""
        # toluene: atom 6 (methyl C) hangs off ring atom 5 by a SINGLE bond.
        sdf = _write_bonded_sdf(
            tmp_path / "pose_0563f6e0.sdf", 2.0116, smiles="c1ccccc1C", bond=(5, 6)
        )
        with pytest.raises(DockingError) as excinfo:
            gate_pose_bond_lengths(sdf, gate="error")
        assert "2.01" in str(excinfo.value)

    def test_clean_pose_passes(self, tmp_path):
        sdf = _write_bonded_sdf(tmp_path / "ok.sdf", 1.53)
        assert gate_pose_bond_lengths(sdf, gate="error") == []

    def test_unreadable_pose_fails_closed(self, tmp_path):
        bad = tmp_path / "bad.sdf"
        bad.write_text("not a molecule\n", encoding="utf-8")
        with pytest.raises(DockingError):
            gate_pose_bond_lengths(bad, gate="error")
        assert gate_pose_bond_lengths(bad, gate="warn") == []

    def test_export_poses_gates_every_model_and_removes_the_broken_one(self, tmp_path, monkeypatch):
        import dockstudio.analysis.export as export_mod

        pdbqt = tmp_path / "out.pdbqt"
        pdbqt.write_text(
            "MODEL 1\n"
            "ATOM      1  C   LIG A   1       0.000   0.000   0.000  1.00  0.00     0.000 C \n"
            "ATOM      2  C   LIG A   1       1.530   0.000   0.000  1.00  0.00     0.000 C \n"
            "ENDMDL\n"
            "MODEL 2\n"
            "ATOM      1  C   LIG A   1       0.000   0.000   0.000  1.00  0.00     0.000 C \n"
            "ATOM      2  C   LIG A   1      19.040   0.000   0.000  1.00  0.00     0.000 C \n"
            "ENDMDL\n",
            encoding="utf-8",
        )

        calls: list[str] = []

        def _fake_gate(pose_sdf, *, gate="error", label=None):
            calls.append(str(label))
            if "MODEL 2" in str(label):
                raise DockingError(f"姿态键长门禁拦截 ({label}): 19.04 Å")
            return []

        monkeypatch.setattr(export_mod, "gate_pose_bond_lengths", _fake_gate)
        with pytest.raises(DockingError) as excinfo:
            export_poses(pdbqt, tmp_path, gate="error")
        assert "MODEL 2" in str(excinfo.value)
        assert calls == ["MODEL 1 of " + str(pdbqt), "MODEL 2 of " + str(pdbqt)]
        # The clean model stays; the rejected one is removed instead of being delivered.
        assert (tmp_path / "pose_1.sdf").is_file()
        assert not (tmp_path / "pose_2.sdf").exists()

    def test_export_poses_warn_keeps_the_pose(self, tmp_path, monkeypatch):
        import dockstudio.analysis.export as export_mod

        pdbqt = tmp_path / "out.pdbqt"
        pdbqt.write_text(
            "MODEL 1\n"
            "ATOM      1  C   LIG A   1       0.000   0.000   0.000  1.00  0.00     0.000 C \n"
            "ENDMDL\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(
            export_mod,
            "gate_pose_bond_lengths",
            lambda pose_sdf, **kw: ["POSECHECK_bond_length: x"],
        )
        paths = export_poses(pdbqt, tmp_path, gate="warn")
        assert len(paths) == 1 and paths[0].is_file()


# ---------------------------------------------------------------------------
# 7. Mixed positive/negative seeds: the ligand is a failed dock, not a hit
# ---------------------------------------------------------------------------


class TestMixedSeedPositiveAffinity:
    def test_one_positive_seed_marks_the_ligand_failed(self, tmp_path):
        runner = _bare_runner(tmp_path, enable_tiered_funnel=True)
        lig = _lig("MIX")
        row = {
            "ligand": lig,
            "affinity": -8.0,
            "sile": 1.0,
            "le": 0.3,
            "lle": 4.0,
            "run_dir": str(tmp_path),
        }
        result = runner._evaluate_tier2_ligand(
            lig,
            row,
            tmp_path,
            [str(tmp_path)],
            [-8.0, 2.0, -8.1],
            [None, None, None],
            [None, None, None],
        )
        # The surviving seeds still produce a physical mean ...
        assert result["affinity_mean"] == pytest.approx(-8.05, abs=1e-6)
        # ... but the ligand is a failed dock and may not converge or rank.
        assert "MIX" in runner._dock_failed_ids
        assert runner._tier2_row_is_usable(result) is False
        rec = runner.checkpoint.load_completed().by_id["MIX"]
        assert rec["has_unphysical_seed"] is True
        assert _ledger(runner.out_dir)["MIX"]["detail"]["reason"] == "unphysical_positive"

    def test_resume_reaches_the_same_verdict(self, tmp_path):
        runner = _bare_runner(tmp_path, enable_tiered_funnel=True, tier2_keep_ratio=1.0)
        lig = _lig("MIX")
        runner.ligand_dict["MIX"] = lig
        seed_dir = _pose_dir(tmp_path, "t2_mix")
        completed = {
            "MIX": {
                "tier": 2,
                "ligand_id": "MIX",
                "affinity_mean": -8.05,  # physical surviving-seed mean
                "affinity_std": 0.05,
                "pose_rmsd_seed": 0.2,
                "is_converged": True,
                "is_strain_ok": True,
                "has_unphysical_seed": True,  # the recorded mixed-seed verdict
                "seed_affinities": [-8.0, 2.0, -8.1],
                "seed_run_dirs": [str(seed_dir)],
            }
        }
        passed = runner._run_tier2(
            [
                {
                    "ligand": lig,
                    "affinity": -8.0,
                    "sile": 1.0,
                    "le": 0.3,
                    "lle": 4.0,
                    "run_dir": str(seed_dir),
                }
            ],
            completed,
        )
        assert passed == []
        assert "MIX" in runner._dock_failed_ids


# ---------------------------------------------------------------------------
# 8. PoseCheck unavailable must fail closed under gate="error"
# ---------------------------------------------------------------------------


class TestPoseCheckUnavailableFailsClosed:
    @staticmethod
    def _mol_with_conformer():
        from rdkit.Chem import AllChem

        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(mol, randomSeed=7)
        return mol

    def test_check_pose_exception_blocks_under_error(self, tmp_path, monkeypatch):
        import dockstudio.core.screen_runner as sr

        runner = _bare_runner(tmp_path)
        runner.protein_pdb = None
        runner.config.posecheck_gate = "error"

        def _boom(*args, **kwargs):
            raise RuntimeError("PoseBusters exploded")

        monkeypatch.setattr(sr, "check_pose", _boom)
        ok, alerts = runner._pose_geometry_qc("L1", self._mol_with_conformer(), tmp_path)
        assert ok is False
        assert alerts and "qc_unavailable" in alerts[0]
        assert "PoseBusters exploded" in alerts[0]
        assert runner._posecheck_gate_blocks(alerts) == alerts[0]

    def test_check_pose_exception_only_warns_under_warn(self, tmp_path, monkeypatch):
        import dockstudio.core.screen_runner as sr

        runner = _bare_runner(tmp_path)
        runner.protein_pdb = None
        runner.config.posecheck_gate = "warn"

        def _boom(*args, **kwargs):
            raise RuntimeError("no posebusters")

        monkeypatch.setattr(sr, "check_pose", _boom)
        ok, alerts = runner._pose_geometry_qc("L1", self._mol_with_conformer(), tmp_path)
        assert ok is False  # honest: the pose was not verified
        assert runner._posecheck_gate_blocks(alerts) is None  # but it does not block

    def test_unwritable_pose_dir_fails_closed(self, tmp_path):
        runner = _bare_runner(tmp_path)
        runner.protein_pdb = None
        runner.config.posecheck_gate = "error"
        not_a_dir = tmp_path / "a_file"
        not_a_dir.write_text("x", encoding="utf-8")
        ok, alerts = runner._pose_geometry_qc("L1", self._mol_with_conformer(), not_a_dir)
        assert ok is False
        assert alerts and "qc_unavailable" in alerts[0]
        assert runner._posecheck_gate_blocks(alerts) is not None


# ---------------------------------------------------------------------------
# 9. A failed full-library export must not look like success
# ---------------------------------------------------------------------------


class TestExportFailureIsVisible:
    def test_finalize_report_records_the_export_failure(self, tmp_path, monkeypatch):
        import dockstudio.core.screen_runner as sr

        runner = _bare_runner(tmp_path)
        runner.ligand_dict = {"L1": _lig("L1", "CCO")}
        runner.checkpoint.record_tier1("L1", -8.0, 1.0, 0.3, 4.0, "/tmp/a", 1)

        def _boom(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(sr, "export_full_library_csv", _boom)
        report = runner._finalize_report(
            n_raw=1,
            n_desalt=0,
            n_dedup=0,
            n_chiral=0,
            n_prep=0,
            n_ready=1,
            n_t1_in=1,
            n_t1_out=1,
            n_t2_in=1,
            n_t2_out=1,
            n_t3_in=1,
            n_t3_out=0,
            candidates=[],
        )
        assert report.full_library_export_error is not None
        assert "disk full" in report.full_library_export_error
        assert report.exports_ok is False
        status = json.loads((runner.out_dir / "export_status.json").read_text(encoding="utf-8"))
        assert status["full_library_scores"]["ok"] is False
        assert "disk full" in status["full_library_scores"]["error"]
        # The advisory table still gets written; the failure is the full table.
        assert (runner.out_dir / "funnel_by_chemotype.csv").is_file()

    def test_verify_t5_fails_on_export_status_failure(self, tmp_path):
        from dockstudio.cli.commands.verify import DeliveryPackage, _verify_t5

        pkg_dir = tmp_path / "pkg"
        pkg_dir.mkdir()
        (pkg_dir / "funnel.csv").write_text(
            "raw,2\ndock_failed,1\ndocked_success,1\n", encoding="utf-8"
        )
        (pkg_dir / "export_status.json").write_text(
            json.dumps({"full_library_scores": {"ok": False, "error": "OSError: disk full"}}),
            encoding="utf-8",
        )
        pkg = DeliveryPackage(pkg_dir)
        result = _verify_t5(pkg, [{"id": "L1"}], None)
        assert result.passed is False
        assert "导出失败" in result.message

    def test_verify_t5_still_passes_without_the_sidecar(self, tmp_path):
        from dockstudio.cli.commands.verify import DeliveryPackage, _verify_t5

        pkg_dir = tmp_path / "pkg_ok"
        pkg_dir.mkdir()
        (pkg_dir / "funnel.csv").write_text(
            "raw,2\ndock_failed,1\ndocked_success,1\n", encoding="utf-8"
        )
        pkg = DeliveryPackage(pkg_dir)
        result = _verify_t5(pkg, [{"id": "L1"}], None)
        assert result.passed is True


# ---------------------------------------------------------------------------
# 10. --resume must re-run the pose gate for already-checkpointed tier-3 rows
# ---------------------------------------------------------------------------


class TestTier3ResumeGate:
    @staticmethod
    def _stretched_mol():
        from rdkit.Chem import AllChem

        mol = Chem.AddHs(Chem.MolFromSmiles("CC"))
        AllChem.EmbedMolecule(mol, randomSeed=3)
        conf = mol.GetConformer()
        pa = conf.GetAtomPosition(0)
        conf.SetAtomPosition(1, (pa.x + 19.04, pa.y, pa.z))
        return mol

    def _run_resume(self, tmp_path, gate, monkeypatch):
        runner = _bare_runner(
            tmp_path / gate, enable_tiered_funnel=True, enable_gnina_rescore=False
        )
        runner.config.posecheck_gate = gate
        lig = _lig("L1", "CC")
        runner.ligand_dict["L1"] = lig
        pose_dir = _pose_dir(tmp_path / gate, "t2_L1")
        pose_path = pose_dir / "out.pdbqt"
        # A checkpoint written by an older run: the candidate is already "tier 3"
        # even though its pose carries a 19.04 Å bond.
        candidate = {
            "ligand_id": "L1",
            "ligand_name": "L1",
            "smiles": "CC",
            "affinity_mean": -8.0,
            "affinity_std": 0.1,
            "best_pose_path": str(pose_path),
            "alerts": [],
        }
        completed = {"L1": {"tier": 3, "ligand_id": "L1", "candidate": candidate}}
        tier2_passed = [
            {
                "ligand": lig,
                "affinity_mean": -8.0,
                "affinity_std": 0.1,
                "pose_rmsd_seed": 0.1,
                "is_converged": True,
                "is_strain_ok": True,
                "strain_energy": 0.0,
                "affinity_corrected": None,
                "sile": 1.0,
                "run_dir": str(pose_dir),
                "best_pose_path": str(pose_path),
                "seed_run_dirs": [str(pose_dir)],
                "seed_affinities": [-8.0],
            }
        ]
        mol = self._stretched_mol()
        monkeypatch.setattr(
            ScreeningRunner,
            "_restore_pose_for_ligand",
            lambda self, lig, pose_path: (mol, pose_dir / "out.pdbqt"),
        )
        return runner, runner._run_tier3(tier2_passed, completed)

    def test_resume_blocks_a_checkpointed_broken_pose(self, tmp_path, monkeypatch):
        runner, candidates = self._run_resume(tmp_path, "error", monkeypatch)
        assert candidates == [], "a checkpointed candidate must not bypass the pose gate on resume"
        assert "L1" in runner._posecheck_gated_ids
        ledger = _ledger(runner.out_dir)
        assert ledger["L1"]["eliminated_by"] == "posecheck_bond_length"
        assert ledger["L1"]["detail"]["resumed"] is True
        assert "19.0" in ledger["L1"]["detail"]["alert"]

    def test_resume_warn_keeps_the_candidate_and_its_alert(self, tmp_path, monkeypatch):
        runner, candidates = self._run_resume(tmp_path, "warn", monkeypatch)
        assert [c.ligand_id for c in candidates] == ["L1"]
        assert any("POSECHECK_bond_length" in a for a in candidates[0].alerts)
        assert "L1" not in runner._posecheck_gated_ids


# ---------------------------------------------------------------------------
# 11. /verify T5 counts the prep_timeout bucket (P0a-5 contract)
# ---------------------------------------------------------------------------


class TestVerifyT5PrepTimeout:
    def test_prep_timeout_closes_the_balance(self, tmp_path):
        from dockstudio.cli.commands.verify import DeliveryPackage, _verify_t5

        pkg_dir = tmp_path / "pkg"
        pkg_dir.mkdir()
        # raw 3 -> one Stage-2 watchdog kill (prep_timeout) -> 2 docked, 2 delivered.
        (pkg_dir / "funnel.csv").write_text(
            "raw,3\nprep_timeout,1\ndock_failed,0\nfunnel_filtered,0\ndocked_success,2\n",
            encoding="utf-8",
        )
        result = _verify_t5(DeliveryPackage(pkg_dir), [{"id": "L1"}, {"id": "L2"}], None)
        assert result.passed is True, result.observed
        assert "预处理超时=1" in result.observed


# ---------------------------------------------------------------------------
# 12. t17: an unmeasurable pose must fail closed (None / zero conformer / resume)
# ---------------------------------------------------------------------------


class TestUnmeasurablePoseFailsClosed:
    def test_none_pose_mol_returns_qc_unavailable(self, tmp_path):
        runner = _bare_runner(tmp_path)
        runner.config.posecheck_gate = "error"
        ok, alerts = runner._pose_geometry_qc("L1", None, tmp_path)
        assert ok is False
        assert alerts and "qc_unavailable" in alerts[0]
        assert runner._posecheck_gate_blocks(alerts) == alerts[0]
        runner.config.posecheck_gate = "warn"
        assert runner._posecheck_gate_blocks(alerts) is None

    def test_zero_conformer_mol_returns_qc_unavailable(self, tmp_path):
        runner = _bare_runner(tmp_path)
        runner.config.posecheck_gate = "error"
        mol_without_conformer = Chem.MolFromSmiles("CC")
        assert mol_without_conformer.GetNumConformers() == 0
        ok, alerts = runner._pose_geometry_qc("L1", mol_without_conformer, tmp_path)
        assert ok is False
        assert alerts and "qc_unavailable" in alerts[0]
        assert "3D" in alerts[0]
        assert runner._posecheck_gate_blocks(alerts) is not None

    def _run_single_tier(self, tmp_path, gate):
        runner = _bare_runner(tmp_path / gate, enable_tiered_funnel=False)
        runner.config.posecheck_gate = gate
        lig = _lig("L1", "CCO")
        runner.ligand_dict["L1"] = lig
        # The checkpoint record points at a run dir that holds no pose file at all:
        # _restore_pose_for_ligand -> (None, None) -> the QC must fail closed.
        empty_dir = tmp_path / gate / "dock_L1"
        empty_dir.mkdir(parents=True, exist_ok=True)
        runner.checkpoint.record_single("L1", -8.0, 1.0, 0.3, 4.0, str(empty_dir), 1)
        report = runner._run_single_tier(
            n_raw=1,
            n_desalt=0,
            n_dedup=0,
            n_chiral=0,
            n_prep=0,
            n_ready=1,
            checkpoint_state=runner.checkpoint.load_completed(),
        )
        return runner, report

    def test_single_tier_missing_pose_is_gated_under_error(self, tmp_path):
        runner, report = self._run_single_tier(tmp_path, "error")
        assert report.candidates == [], "an unmeasurable pose must not reach the final table"
        assert report.n_posecheck_gated == 1
        ledger = _ledger(runner.out_dir)
        assert ledger["L1"]["eliminated_by"] == "posecheck_unavailable"
        assert "qc_unavailable" in ledger["L1"]["detail"]["alert"]

    def test_single_tier_missing_pose_is_kept_with_alert_under_warn(self, tmp_path):
        runner, report = self._run_single_tier(tmp_path, "warn")
        assert [c.ligand_id for c in report.candidates] == ["L1"]
        assert any("qc_unavailable" in a for a in report.candidates[0].alerts)
        assert report.n_posecheck_gated == 0
        assert "L1" not in _ledger(runner.out_dir)

    def _run_tier3_resume_missing(self, tmp_path, gate):
        runner = _bare_runner(
            tmp_path / gate, enable_tiered_funnel=True, enable_gnina_rescore=False
        )
        runner.config.posecheck_gate = gate
        lig = _lig("L1", "CCO")
        runner.ligand_dict["L1"] = lig
        missing = tmp_path / gate / "gone" / "out.pdbqt"  # never created
        candidate = {
            "ligand_id": "L1",
            "ligand_name": "L1",
            "smiles": "CCO",
            "affinity_mean": -8.0,
            "affinity_std": 0.1,
            "best_pose_path": str(missing),
            "alerts": [],
        }
        completed = {"L1": {"tier": 3, "ligand_id": "L1", "candidate": candidate}}
        tier2_passed = [
            {
                "ligand": lig,
                "affinity_mean": -8.0,
                "affinity_std": 0.1,
                "pose_rmsd_seed": 0.1,
                "is_converged": True,
                "is_strain_ok": True,
                "strain_energy": 0.0,
                "affinity_corrected": None,
                "sile": 1.0,
                "run_dir": str(missing.parent),
                "best_pose_path": str(missing),
                "seed_run_dirs": [str(missing.parent)],
                "seed_affinities": [-8.0],
            }
        ]
        return runner, runner._run_tier3(tier2_passed, completed)

    def test_tier3_resume_missing_pose_is_gated_under_error(self, tmp_path):
        runner, candidates = self._run_tier3_resume_missing(tmp_path, "error")
        assert candidates == [], "resume must not wave through a candidate whose pose is gone"
        assert "L1" in runner._posecheck_gated_ids
        ledger = _ledger(runner.out_dir)
        assert ledger["L1"]["eliminated_by"] == "posecheck_unavailable"
        assert ledger["L1"]["detail"]["resumed"] is True
        assert "qc_unavailable" in ledger["L1"]["detail"]["alert"]

    def test_tier3_resume_missing_pose_is_kept_with_alert_under_warn(self, tmp_path):
        runner, candidates = self._run_tier3_resume_missing(tmp_path, "warn")
        assert [c.ligand_id for c in candidates] == ["L1"]
        assert any("qc_unavailable" in a for a in candidates[0].alerts)
        assert "L1" not in runner._posecheck_gated_ids

    def test_unavailable_vocabulary_is_counted_as_funnel_elimination(self, tmp_path):
        """The new ``posecheck_unavailable`` reason must land in the chemotype table."""
        ligs = {"P": _lig("P", "CCO")}
        out = tmp_path / "chem" / "funnel_by_chemotype.csv"
        export_funnel_by_chemotype_csv(
            CheckpointState({1: {}, 2: {}, 3: {}}, {}),
            ligs,
            out,
            eliminated_by={"P": "posecheck_unavailable"},
        )
        with open(out, "r", encoding="utf-8-sig", newline="") as f:
            rows = {r["Chemotype"]: r for r in csv.DictReader(f)}
        assert rows["plain"]["N_Eliminated"] == "1"


# ---------------------------------------------------------------------------
# 13. t17: resume must reload the elimination ledger (audit survives a restart)
# ---------------------------------------------------------------------------


class TestResumeEliminationLedger:
    def test_load_eliminated_dedupes_first_wins_and_skips_bad_lines(self, tmp_path):
        ckpt = CheckpointManager(tmp_path / "ck" / "checkpoint.jsonl")
        ckpt.record_eliminated("L1", "tier1_sile", {"n": 1})
        ckpt.record_eliminated("L1", "tier2_ratio", {"n": 2})  # duplicate, later line
        ckpt.record_eliminated("L2", "tier2_strain", {})
        ledger = ckpt.path.parent / "eliminated.jsonl"
        with open(ledger, "a", encoding="utf-8") as f:
            f.write("{not json\n")
            f.write(json.dumps({"ligand_id": "L3", "eliminated_by": "made_up_reason"}) + "\n")
            f.write(json.dumps({"ligand_id": "L4"}) + "\n")
            f.write(json.dumps(["not", "an", "object"]) + "\n")
        loaded = ckpt.load_eliminated()
        assert loaded == {"L1": "tier1_sile", "L2": "tier2_strain"}

    def test_resume_restores_eliminations_into_the_chemotype_table(self, tmp_path, monkeypatch):
        runner = _bare_runner(tmp_path, enable_tiered_funnel=False)
        runner.ligand_dict = {"L1": _lig("L1", "CCO"), "L2": _lig("L2", "CCO")}
        # A previous run eliminated both molecules; the checkpoint has no scores.
        runner.checkpoint.record_eliminated("L1", "tier1_sile", {"x": 1})
        runner.checkpoint.record_eliminated("L2", "tier2_strain", {})
        runner.checkpoint.record_eliminated("L1", "tier2_ratio", {})  # duplicate

        monkeypatch.setattr(ScreeningRunner, "_run_single_tier", lambda self, *a, **k: None)
        runner.run(resume=True)

        # first reason wins, and the records are NOT injected into checkpoint by_id.
        assert runner._eliminated_by == {"L1": "tier1_sile", "L2": "tier2_strain"}
        assert runner.checkpoint.load_completed().by_id == {}

        report = runner._finalize_report(
            n_raw=2,
            n_desalt=0,
            n_dedup=0,
            n_chiral=0,
            n_prep=0,
            n_ready=2,
            n_t1_in=2,
            n_t1_out=0,
            n_t2_in=0,
            n_t2_out=0,
            n_t3_in=0,
            n_t3_out=0,
            candidates=[],
        )
        assert report is not None
        with open(
            runner.out_dir / "funnel_by_chemotype.csv", "r", encoding="utf-8-sig", newline=""
        ) as f:
            rows = {r["Chemotype"]: r for r in csv.DictReader(f)}
        assert rows["plain"]["N_Eliminated"] == "2"
