"""P0a-2: ``full_library_scores.csv`` - one row per docked ligand, never trimmed.

Regression for optimization-plan item #11: ``checkpoint.jsonl`` held 6,489 tier-1
scores in the MKK4 run but the delivery set only ever carried the 100 funnel
survivors, so 98.5% of the paid-for computation was invisible unless the
checkpoint was rebuilt by hand.  ``export_full_library_csv`` closes that gap:

* rows == checkpoint tier-1 records (every molecule that was actually docked);
* ``Status`` is explicit - ``dock_failed`` / ``tier3`` / ``tier2`` / ``tier1_only``
  - so a positive "score" such as +349.6 kcal/mol can no longer pass as a result:
  contract §三 routes ``affinity > 0`` to ``dock_failed`` at runtime, not to a
  cosmetic ``unphysical_positive`` status;
* text columns are formula-injection neutralised, numeric columns are not
  (``_csv_safe`` would prefix ``-8.5`` with an apostrophe and turn every
  affinity into text for Excel/pandas);
* the file carries a UTF-8 BOM and is written with ``csv.QUOTE_ALL`` so Excel
  cannot rewrite a numeric-looking ligand id into scientific notation.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from dockstudio.core.screen_runner import (
    FULL_LIBRARY_CSV_COLUMNS,
    CheckpointManager,
    CheckpointState,
    classify_full_library_status,
    export_full_library_csv,
)
from dockstudio.models import PreparedLigand


# ---------------------------------------------------------------------------
# Fixtures: 5 ligands
#   L1 ok  (-8.2) -> tier2 -> tier3        => tier3
#   L2 ok  (-7.1) -> tier2                 => tier2
#   L3 ok  (-6.4)                          => tier1_only
#   L4 999 sentinel                        => dock_failed
#   L5 +5.0 (positive = failed dock)       => dock_failed
# ---------------------------------------------------------------------------

_LIG_IDS = ["L1", "L2", "L3", "L4", "L5"]
_T1_AFF = {"L1": -8.2, "L2": -7.1, "L3": -6.4, "L4": 999.0, "L5": 5.0}


def _lig(lig_id: str, name: str | None = None, **kw) -> PreparedLigand:
    return PreparedLigand(
        id=lig_id,
        source="file",
        pdbqt_path=f"/tmp/{lig_id}.pdbqt",
        name=name or lig_id,
        **kw,
    )


@pytest.fixture
def state() -> CheckpointState:
    by_tier: dict[int, dict[str, dict]] = {1: {}, 2: {}, 3: {}}
    for lid, aff in _T1_AFF.items():
        by_tier[1][lid] = {
            "tier": 1,
            "ligand_id": lid,
            "affinity": aff,
            "sile": 1.0,
            "le": 0.3,
            "lle": 4.0,
            "run_dir": f"/tmp/tier1/dock_{lid}",
            "n_modes": 1,
        }
    by_tier[2]["L1"] = {
        "tier": 2,
        "ligand_id": "L1",
        "affinity_mean": -8.35,
        "affinity_std": 0.12,
        "pose_rmsd_seed": 0.8,
        "is_converged": True,
        "seed_affinities": [-8.3, -8.5, -8.25],
        "seed_run_dirs": ["/tmp/t2/s1", "/tmp/t2/s2", "/tmp/t2/s3"],
    }
    by_tier[2]["L2"] = {
        "tier": 2,
        "ligand_id": "L2",
        "affinity_mean": -7.0,
        "affinity_std": 0.4,
        "pose_rmsd_seed": 2.5,
        "is_converged": False,
        "seed_affinities": [-7.3, -6.7, -7.0],
        "seed_run_dirs": ["/tmp/t2/s1", "/tmp/t2/s2", "/tmp/t2/s3"],
    }
    by_tier[3]["L1"] = {"tier": 3, "ligand_id": "L1", "candidate": {"ecr_rank": 1}}
    by_id: dict[str, dict] = {}
    for tier in (1, 2, 3):
        for lid, rec in by_tier[tier].items():
            by_id[lid] = rec  # later tiers overwrite (same as CheckpointManager.load_completed)
    return CheckpointState(by_tier, by_id)


@pytest.fixture
def ligands() -> dict[str, PreparedLigand]:
    return {
        "L1": _lig("L1", "Baicalin"),
        "L2": _lig("L2", "Baicalin_aglycone", derivative_type="aglycone", parent_id="Baicalin"),
        "L3": _lig("L3", "=SUM(A1:A9)"),  # formula-injection payload in a free-text column
        "L4": _lig("L4"),
        "L5": _lig("L5", "@cmd"),
    }


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    # utf-8-sig: the exported table starts with a BOM (Excel-friendly, P0a-2).
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


# =============================================================================
# 1. Row set and Status distribution
# =============================================================================


class TestFullLibraryExportRows:
    def test_rows_equal_tier1_records_and_status_distribution(self, state, ligands, tmp_path):
        out = tmp_path / "pkg" / "full_library_scores.csv"
        path, n = export_full_library_csv(state, ligands, out)

        assert path == out and out.is_file()
        assert n == 5 == len(state.get(1, {}))

        header, rows = _read(out)
        assert header == list(FULL_LIBRARY_CSV_COLUMNS)
        assert len(rows) == 5
        assert {r["Ligand_ID"] for r in rows} == set(_LIG_IDS)

        status = {r["Ligand_ID"]: r["Status"] for r in rows}
        assert status == {
            "L1": "tier3",
            "L2": "tier2",
            "L3": "tier1_only",
            "L4": "dock_failed",  # 999 sentinel
            "L5": "dock_failed",  # +5.0 -> failed dock (contract §三), not a status
        }
        from collections import Counter

        assert Counter(status.values()) == {
            "tier3": 1,
            "tier2": 1,
            "tier1_only": 1,
            "dock_failed": 2,
        }

    def test_checkpoint_roundtrip_rows_match_tier1_file_records(self, state, ligands, tmp_path):
        """Rows written via CheckpointManager (JSONL) come back one-per-ligand."""
        ckpt = CheckpointManager(tmp_path / "rt" / "checkpoint.jsonl")
        ckpt.record_tier1("L1", -8.2, 1.0, 0.3, 4.0, "/tmp/a", 1)
        ckpt.record_tier1("L1", -8.2, 1.0, 0.3, 4.0, "/tmp/a", 1)  # retried duplicate
        ckpt.record_tier1("L2", -7.1, 0.9, 0.3, 4.0, "/tmp/b", 1)
        ckpt.record_tier2("L1", -8.3, 0.1, 0.5, True, [-8.2, -8.4], ["/tmp/s1", "/tmp/s2"])
        ckpt.record_tier3("L1", {"ecr_rank": 1})
        loaded = ckpt.load_completed()

        out = tmp_path / "rt" / "full_library_scores.csv"
        _, n = export_full_library_csv(loaded, {"L1": _lig("L1"), "L2": _lig("L2")}, out)
        assert n == 2  # duplicate tier-1 line collapses to one ligand
        _, rows = _read(out)
        by_id = {r["Ligand_ID"]: r for r in rows}
        assert by_id["L1"]["Status"] == "tier3"
        assert by_id["L1"]["Reached_Tier3"] == "1"
        assert by_id["L1"]["Tier2_Affinity_Mean"] == "-8.300"
        assert by_id["L1"]["Tier2_RMSD_Seed"] == "0.500"
        assert by_id["L1"]["Tier2_Converged"] == "1"
        assert by_id["L2"]["Status"] == "tier1_only"
        assert by_id["L2"]["Reached_Tier3"] == "0"
        assert by_id["L2"]["Tier2_Affinity_Mean"] == ""

    def test_single_tier_records_without_tier_key_are_tier1(self, tmp_path):
        """``record_single`` (single-tier path) writes no ``tier`` key; the loader
        defaults it to tier 1 so the full table still covers those ligands."""
        ckpt = CheckpointManager(tmp_path / "st" / "checkpoint.jsonl")
        ckpt.record_single("S1", -9.0, 1.2, 0.4, 5.0, "/tmp/s1", 1)
        loaded = ckpt.load_completed()
        out = tmp_path / "st" / "full_library_scores.csv"
        _, n = export_full_library_csv(loaded, {"S1": _lig("S1")}, out)
        assert n == 1
        _, rows = _read(out)
        assert rows[0]["Ligand_ID"] == "S1"
        assert rows[0]["Status"] == "tier1_only"
        assert rows[0]["Tier1_Affinity"] == "-9.000"

    def test_empty_checkpoint_writes_header_only(self, tmp_path):
        out = tmp_path / "empty" / "full_library_scores.csv"
        path, n = export_full_library_csv(
            CheckpointState({1: {}, 2: {}, 3: {}}, {}), {}, out
        )
        assert n == 0
        header, rows = _read(out)
        assert header == list(FULL_LIBRARY_CSV_COLUMNS)
        assert rows == []


# =============================================================================
# 2. Column content
# =============================================================================


class TestFullLibraryExportColumns:
    def test_numeric_columns_are_not_mangled_and_text_columns_are_escaped(self, state, ligands, tmp_path):
        out = tmp_path / "cols" / "full_library_scores.csv"
        export_full_library_csv(state, ligands, out)
        _, rows = _read(out)
        by_id = {r["Ligand_ID"]: r for r in rows}

        # Numeric: negative affinities stay plain floats (no _csv_safe apostrophe)
        assert by_id["L1"]["Tier1_Affinity"] == "-8.200"
        assert by_id["L2"]["Tier1_Affinity"] == "-7.100"
        assert by_id["L5"]["Tier1_Affinity"] == "5.000"
        assert by_id["L4"]["Tier1_Affinity"] == "999.000"
        for r in rows:
            for col in (
                "Tier1_Affinity",
                "Tier2_Affinity_Mean",
                "Tier2_Affinity_Std",
                "Tier2_RMSD_Seed",
            ):
                assert not r[col].startswith("'"), (r["Ligand_ID"], col, r[col])
                if r[col]:
                    float(r[col])  # must parse as a number

        # Tier-2 details only on ligands that reached tier 2
        assert by_id["L1"]["Tier2_Affinity_Mean"] == "-8.350"
        assert by_id["L1"]["Tier2_Affinity_Std"] == "0.120"
        assert by_id["L1"]["Tier2_RMSD_Seed"] == "0.800"
        assert by_id["L1"]["Tier2_Converged"] == "1"
        assert by_id["L2"]["Tier2_Converged"] == "0"  # is_converged=False survives the export
        assert by_id["L3"]["Tier2_Affinity_Mean"] == ""
        assert by_id["L3"]["Tier2_Converged"] == ""
        assert by_id["L1"]["Reached_Tier3"] == "1"
        assert by_id["L2"]["Reached_Tier3"] == "0"

        # Text: formula injection neutralised, metadata threaded through
        assert by_id["L3"]["Name"] == "'=SUM(A1:A9)"
        assert by_id["L5"]["Name"] == "'@cmd"
        assert by_id["L1"]["Name"] == "Baicalin"
        assert by_id["L2"]["Derivative_Type"] == "aglycone"
        assert by_id["L2"]["Parent_ID"] == "Baicalin"
        # Parent_IDs is a JSON array; an original molecule carries "[]" (never an
        # empty string) so the column is always machine-parseable.
        assert json.loads(by_id["L2"]["Parent_IDs"]) == ["Baicalin"]
        assert by_id["L1"]["Derivative_Type"] == "original"
        assert by_id["L1"]["Parent_ID"] == ""
        assert json.loads(by_id["L1"]["Parent_IDs"]) == []

    def test_ligand_id_and_parent_id_are_escaped_too(self, state, tmp_path):
        ligs = {
            "L1": _lig("L1", "x"),
            "L2": _lig("L2", "x"),
            "L3": _lig("L3", "x"),
            "L4": _lig("L4", "x"),
            "L5": _lig("L5", "x", parent_id="+1234"),
        }
        out = tmp_path / "esc" / "full_library_scores.csv"
        export_full_library_csv(state, ligs, out)
        _, rows = _read(out)
        by_id = {r["Ligand_ID"]: r for r in rows}
        assert by_id["L5"]["Parent_ID"] == "'+1234"

    def test_parent_ids_keeps_every_parent_of_a_shared_aglycone(self, state, tmp_path):
        """P0b-7: one aglycone hydrolysed from two glycosides keeps both parents.

        ``parent_ids`` does not exist on ``PreparedLigand`` yet (P0b-7 adds it), so
        the forward-compatible shape is exercised with a stand-in that carries the
        same attributes the exporter reads.
        """
        from types import SimpleNamespace

        shared_aglycone = SimpleNamespace(
            id="L2",
            name="L2",
            derivative_type="aglycone",
            parent_id="Baicalin",
            parent_ids=["Baicalin", "Quercetin"],
        )
        ligs = {
            "L1": _lig("L1", "x"),
            "L2": shared_aglycone,
            "L3": _lig("L3", "x"),
            "L4": _lig("L4", "x"),
            "L5": _lig("L5", "x"),
        }
        out = tmp_path / "parents" / "full_library_scores.csv"
        export_full_library_csv(state, ligs, out)
        _, rows = _read(out)
        by_id = {r["Ligand_ID"]: r for r in rows}
        assert by_id["L2"]["Parent_ID"] == "Baicalin"  # canonical first parent kept
        assert json.loads(by_id["L2"]["Parent_IDs"]) == ["Baicalin", "Quercetin"]

    def test_missing_ligand_metadata_falls_back(self, state, tmp_path):
        """A tier-1 record whose PreparedLigand is gone still gets a row (no silent drop)."""
        out = tmp_path / "nometa" / "full_library_scores.csv"
        path, n = export_full_library_csv(state, None, out)
        assert n == 5
        _, rows = _read(out)
        by_id = {r["Ligand_ID"]: r for r in rows}
        assert by_id["L1"]["Name"] == "L1"
        assert by_id["L1"]["Derivative_Type"] == "original"
        assert by_id["L1"]["Parent_ID"] == ""
        assert by_id["L4"]["Status"] == "dock_failed"

    def test_rows_sorted_best_first_with_sentinels_last(self, state, ligands, tmp_path):
        out = tmp_path / "sort" / "full_library_scores.csv"
        export_full_library_csv(state, ligands, out)
        _, rows = _read(out)
        order = [r["Ligand_ID"] for r in rows]
        assert order.index("L1") < order.index("L2") < order.index("L3")  # -8.2 < -7.1 < -6.4
        # Neither the 999 sentinel nor a positive "score" may outrank a real hit:
        # both are failures and sort to the bottom.
        assert set(order[-2:]) == {"L4", "L5"}, order


# =============================================================================
# 3. dock_failed set from the runner
# =============================================================================


class TestFullLibraryDockFailed:
    def test_runner_dock_failed_set_overrides(self, state, ligands, tmp_path):
        """A ligand the runner flagged as failed (e.g. missing pose file on resume)
        is ``dock_failed`` even if its recorded affinity looks valid."""
        out = tmp_path / "failed" / "full_library_scores.csv"
        export_full_library_csv(state, ligands, out, dock_failed_ids={"L3"})
        _, rows = _read(out)
        by_id = {r["Ligand_ID"]: r for r in rows}
        assert by_id["L3"]["Status"] == "dock_failed"
        assert by_id["L1"]["Status"] == "tier3"

    @pytest.mark.parametrize(
        ("aff", "has2", "has3", "failed", "expected"),
        [
            (-8.0, False, False, False, "tier1_only"),
            (-8.0, True, False, False, "tier2"),
            (-8.0, True, True, False, "tier3"),
            (999.0, True, True, False, "dock_failed"),  # sentinel wins over tier flags
            (None, False, False, False, "dock_failed"),  # missing affinity
            (0.0, False, False, False, "tier1_only"),  # exactly 0 is not "> 0"
            (0.1, True, True, False, "dock_failed"),  # positive = failed dock (§三)
            (5.0, False, False, False, "dock_failed"),
            (-8.0, True, True, True, "dock_failed"),  # runner flag wins
        ],
    )
    def test_classify_priority(self, aff, has2, has3, failed, expected):
        got = classify_full_library_status(
            "X", aff, has2, has3, {"X"} if failed else frozenset()
        )
        assert got == expected


# =============================================================================
# 4. Funnel cap warning (ratio 1.0 vs max_candidates)
# =============================================================================


class TestRatioCapWarning:
    @staticmethod
    def _runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **cfg) -> "ScreeningRunner":
        from dockstudio.core import screen_runner as sr
        from dockstudio.models import ScreeningConfig

        monkeypatch.setattr(sr, "get_engine", lambda name: None)
        base = dict(
            enable_tiered_funnel=True,
            tier1_keep_ratio=1.0,
            tier1_max_candidates=2,
            tier2_keep_ratio=1.0,
            tier2_max_candidates=1,
        )
        base.update(cfg)
        out_dir = tmp_path / f"runner_{id(cfg)}"
        out_dir.mkdir(parents=True, exist_ok=True)
        runner = sr.ScreeningRunner.__new__(sr.ScreeningRunner)  # bypass engine/out_dir setup
        runner.config = ScreeningConfig(**base)
        runner.out_dir = out_dir
        runner.ligand_dict = {f"L{i}": _lig(f"L{i}") for i in range(3)}
        runner._cancel_requested = False
        runner._hard_abort = None
        runner._aborted_ids = set()
        runner._tier_truncated = {1: set(), 2: set(), 3: set()}
        runner._tier_failed = {1: 0, 2: 0, 3: 0}
        runner._dock_failed_ids = set()
        return runner

    def test_tier1_warns_when_ratio_one_exceeds_cap(self, tmp_path, monkeypatch, caplog):
        import logging

        from dockstudio.core.screen_runner import ScreeningRunner

        runner = self._runner(tmp_path, monkeypatch)
        monkeypatch.setattr(
            ScreeningRunner, "_engine_has_native_batch", lambda self: False
        )

        # Three valid tier-1 rows would all pass ratio=1.0, but cap is 2.
        valid = [{"ligand": _lig(f"L{i}"), "affinity": -7.0 - i, "sile": 1.0, "le": 0.3, "lle": 4.0,
                  "run_dir": f"/tmp/{i}"} for i in range(3)]
        monkeypatch.setattr(
            ScreeningRunner,
            "_run_tier1_workers",
            lambda self, pending, work_dir, results, total, t_start: results.extend(valid),
        )
        with caplog.at_level(logging.WARNING, logger="dockstudio.core.screen_runner"):
            passed = runner._run_tier1({})
        assert len(passed) == 2  # capped
        msgs = [r.getMessage() for r in caplog.records]
        assert any(
            "tier1 ratio 1.0 requested but 3 candidates > max_candidates 2" in m
            and "--tier1-max" in m
            and "--report-all" in m
            for m in msgs
        ), msgs

    def test_tier1_no_warning_when_cap_not_exceeded(self, tmp_path, monkeypatch, caplog):
        import logging

        from dockstudio.core.screen_runner import ScreeningRunner

        runner = self._runner(tmp_path, monkeypatch, tier1_max_candidates=5)
        monkeypatch.setattr(
            ScreeningRunner, "_engine_has_native_batch", lambda self: False
        )
        valid = [{"ligand": _lig(f"L{i}"), "affinity": -7.0 - i, "sile": 1.0, "le": 0.3, "lle": 4.0,
                  "run_dir": f"/tmp/{i}"} for i in range(3)]
        monkeypatch.setattr(
            ScreeningRunner,
            "_run_tier1_workers",
            lambda self, pending, work_dir, results, total, t_start: results.extend(valid),
        )
        with caplog.at_level(logging.WARNING, logger="dockstudio.core.screen_runner"):
            passed = runner._run_tier1({})
        assert len(passed) == 3
        assert not any("ratio 1.0 requested" in r.getMessage() for r in caplog.records)

    def test_tier2_warns_when_ratio_one_exceeds_cap(self, tmp_path, monkeypatch, caplog):
        import logging

        from dockstudio.core.screen_runner import ScreeningRunner

        runner = self._runner(tmp_path, monkeypatch)
        # 3 converged tier-2 rows, cap 1 -> warning + truncation to 1
        tier2_results = [
            {
                "ligand": _lig(f"L{i}"),
                "affinity_mean": -8.0 - i,
                "affinity_std": 0.1,
                "pose_rmsd_seed": 0.3,
                "is_converged": True,
                "sile": 1.0,
                "run_dir": f"/tmp/{i}",
                "seed_run_dirs": [f"/tmp/{i}"],
                "seed_affinities": [-8.0],
                "is_strain_ok": True,
            }
            for i in range(3)
        ]
        # Skip docking: every ligand is "already completed" in the checkpoint with a pose file
        ckpt_dir = tmp_path / "poses"
        ckpt_dir.mkdir()
        for i in range(3):
            (ckpt_dir / f"seed_{i}").mkdir()
            (ckpt_dir / f"seed_{i}" / "out.pdbqt").write_text("MODEL 1\nENDMDL\n", encoding="utf-8")
        completed = {
            f"L{i}": {
                "tier": 2,
                "ligand_id": f"L{i}",
                "affinity_mean": -8.0 - i,
                "affinity_std": 0.1,
                "pose_rmsd_seed": 0.3,
                "is_converged": True,
                "seed_affinities": [-8.0],
                "seed_run_dirs": [str(ckpt_dir / f"seed_{i}")],
            }
            for i in range(3)
        }
        tier1_passed = [
            {"ligand": _lig(f"L{i}"), "affinity": -7.0, "sile": 1.0, "le": 0.3, "lle": 4.0, "run_dir": f"/tmp/{i}"}
            for i in range(3)
        ]
        with caplog.at_level(logging.WARNING, logger="dockstudio.core.screen_runner"):
            passed = runner._run_tier2(tier1_passed, completed)
        assert len(passed) == 1
        msgs = [r.getMessage() for r in caplog.records]
        assert any(
            "tier2 ratio 1.0 requested but 3 candidates > max_candidates 1" in m
            and "--tier2-max" in m
            for m in msgs
        ), msgs


# =============================================================================
# 5. Runner integration: _finalize_report writes the table into the delivery dir
# =============================================================================


class TestFinalizeReportIntegration:
    def test_finalize_report_writes_full_library_table(self, tmp_path, monkeypatch):
        from dockstudio.core import screen_runner as sr

        monkeypatch.setattr(sr, "get_engine", lambda name: None)
        out_dir = tmp_path / "delivery"
        out_dir.mkdir()
        runner = sr.ScreeningRunner.__new__(sr.ScreeningRunner)
        runner.config = sr.ScreeningConfig()
        runner.out_dir = out_dir
        runner.checkpoint = sr.CheckpointManager(out_dir / "checkpoint.jsonl")
        runner.ligand_dict = {"L1": _lig("L1", "Baicalin"), "L2": _lig("L2")}
        runner._dock_failed_ids = {"L2"}
        runner._posecheck_gated_ids = set()  # P0a-4 sibling attribute read by _finalize_report
        runner._hard_abort = None
        runner._aborted_ids = set()
        runner._tier_truncated = {1: set(), 2: set(), 3: set()}
        runner._tier_failed = {1: 0, 2: 0, 3: 0}
        runner._effective_dock_cpu = 2
        runner.cpu_per_job = 2
        runner.receptor_pdbqt = None
        runner.prepared_lib = None
        runner.config.box = None
        runner.engine = type("E", (), {"manifest": type("M", (), {"name": "vina"})()})()

        runner.checkpoint.record_tier1("L1", -8.0, 1.0, 0.3, 4.0, "/tmp/a", 1)
        runner.checkpoint.record_tier1("L2", 999.0, 0.0, 0.0, 0.0, "/tmp/b", 0)

        report = runner._finalize_report(
            n_raw=2, n_desalt=0, n_dedup=0, n_chiral=0, n_prep=0, n_ready=2,
            n_t1_in=2, n_t1_out=1, n_t2_in=1, n_t2_out=1, n_t3_in=1, n_t3_out=1,
            candidates=[],
        )
        assert report is not None
        full = out_dir / "full_library_scores.csv"
        assert full.is_file(), "_finalize_report must export full_library_scores.csv"
        _, rows = _read(full)
        assert len(rows) == 2
        by_id = {r["Ligand_ID"]: r for r in rows}
        assert by_id["L1"]["Status"] == "tier1_only"
        assert by_id["L2"]["Status"] == "dock_failed"

    def test_stale_full_library_csv_removed_on_hard_abort(self, tmp_path, monkeypatch):
        """T12-F3 parity: a reused --out dir must not keep the previous run's full table
        after a hard abort."""
        from dockstudio.core import screen_runner as sr

        out_dir = tmp_path / "stale"
        out_dir.mkdir()
        for name in ("funnel.csv", "screening_results.csv", "full_library_scores.csv"):
            (out_dir / name).write_text("stale\n", encoding="utf-8")
        runner = sr.ScreeningRunner.__new__(sr.ScreeningRunner)
        runner.out_dir = out_dir
        runner._hard_abort = None
        runner._aborted_ids = set()
        runner._record_hard_abort(KeyboardInterrupt("boom"), "L9")
        assert not (out_dir / "full_library_scores.csv").exists()
        assert not (out_dir / "funnel.csv").exists()


# =============================================================================
# 6. Backward/forward schema sanity
# =============================================================================


def test_csv_columns_constant_matches_plan_schema():
    assert list(FULL_LIBRARY_CSV_COLUMNS) == [
        "Ligand_ID",
        "Name",
        "Derivative_Type",
        "Parent_ID",
        "Parent_IDs",  # P0b-7: JSON array, keeps every parent of a shared aglycone
        "Tier1_Affinity",
        "Tier2_Affinity_Mean",
        "Tier2_Affinity_Std",
        "Tier2_RMSD_Seed",
        "Tier2_Converged",
        "Reached_Tier3",
        "Status",
    ]


def test_export_accepts_plain_dict_state(state, ligands, tmp_path):
    """A bare ``{tier: {lig_id: rec}}`` dict (what ``run()`` builds for a fresh run)
    is accepted in place of a CheckpointState."""
    out = tmp_path / "plain" / "full_library_scores.csv"
    path, n = export_full_library_csv(dict(state), ligands, out)
    assert n == 5


# =============================================================================
# 7. Excel hardening: BOM + QUOTE_ALL (text ids must not become scientific
#    notation, numeric cells must stay parseable)
# =============================================================================


class TestCsvExcelHardening:
    def test_file_has_bom_and_every_field_is_quoted(self, state, ligands, tmp_path):
        out = tmp_path / "excel" / "full_library_scores.csv"
        export_full_library_csv(state, ligands, out)
        raw = out.read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM is what makes Excel read the file as UTF-8"
        text = raw.decode("utf-8-sig")
        lines = [line for line in text.splitlines() if line.strip()]
        assert len(lines) == 6  # header + 5 rows
        for line in lines:
            assert line.startswith('"') and line.endswith('"'), line
            assert len(next(csv.reader([line]))) == len(FULL_LIBRARY_CSV_COLUMNS)

    def test_numeric_id_survives_roundtrip_and_numeric_cells_parse(self, tmp_path):
        """``40091e33`` is a real MKK4 ligand id; unquoted it becomes 4.01E+37 in
        Excel and the join to the delivery tables is destroyed.  Quoting + BOM keeps
        it byte-identical while numeric cells stay ``float()``-parseable."""
        by_tier: dict[int, dict[str, dict]] = {1: {}, 2: {}, 3: {}}
        by_tier[1]["40091e33"] = {
            "tier": 1,
            "ligand_id": "40091e33",
            "affinity": -8.5,
            "sile": 1.2,
            "le": 0.4,
            "lle": 4.1,
            "run_dir": "/tmp/t1",
            "n_modes": 1,
        }
        state = CheckpointState(by_tier, dict(by_tier[1]))
        out = tmp_path / "excel2" / "full_library_scores.csv"
        export_full_library_csv(state, {"40091e33": _lig("40091e33", "Baicalin")}, out)

        raw = out.read_text(encoding="utf-8-sig")
        assert '"40091e33"' in raw
        assert "4.01E+37" not in raw and "4.0091" not in raw
        _, rows = _read(out)
        assert rows[0]["Ligand_ID"] == "40091e33"
        assert float(rows[0]["Tier1_Affinity"]) == -8.5

    def test_positive_affinity_never_ranks_above_a_real_hit(self, tmp_path):
        by_tier: dict[int, dict[str, dict]] = {1: {}, 2: {}, 3: {}}
        by_tier[1]["POS"] = {"tier": 1, "ligand_id": "POS", "affinity": 5.0}
        by_tier[1]["NEG"] = {"tier": 1, "ligand_id": "NEG", "affinity": -6.0}
        state = CheckpointState(by_tier, dict(by_tier[1]))
        out = tmp_path / "excel3" / "full_library_scores.csv"
        export_full_library_csv(state, {"POS": _lig("POS"), "NEG": _lig("NEG")}, out)
        _, rows = _read(out)
        assert [r["Ligand_ID"] for r in rows] == ["NEG", "POS"]
        assert {r["Ligand_ID"]: r["Status"] for r in rows} == {
            "NEG": "tier1_only",
            "POS": "dock_failed",
        }
