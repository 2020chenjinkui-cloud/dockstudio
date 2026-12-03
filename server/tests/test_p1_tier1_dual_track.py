"""P1-9 tier-1 dual-track promotion: ``SILE Top X% ∪ Affinity Top Y%``.

The MKK4 run lost whole chemotypes at the tier-1 gate.  The cause is structural:
SILE (``-dG / N_heavy^0.3``) is an *efficiency* metric, so a 420-550 Da inhibitor
with a far better binding energy still loses to a small fragment.  P1-9 keeps the
efficiency signal but adds a raw-affinity leg and promotes the **union**:

    promoted = SILE Top X% ∪ Affinity Top Y%,  then capped at tier1_max_candidates

This module pins:

* the three distinguishable elimination situations (SILE-only / affinity-only /
  both), so the ledger can never again claim "died of SILE" for a molecule that
  lost the affinity leg;
* ``n_union >= max(kept_sile, kept_affinity)`` - a union can never shrink;
* ``tier1_affinity_ratio = 0`` reproduces the pre-P1 single-track cut-off exactly;
* the ``tier1_cutoff`` vocabulary entry, its read-only ``tier1_sile`` predecessor,
  and the resume path (same input -> same survivors, same reasons);
* ``--sile-exponent`` actually reaches the SILE computation.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from dockstudio.analysis.scoring_rigor import compute_ligand_efficiencies
from dockstudio.core.screen_runner import (
    ELIMINATED_BY_VOCABULARY,
    FUNNEL_ELIMINATED_BY,
    TIER1_CUTOFF,
    CheckpointManager,
    ScreeningRunner,
    select_tier1_promotions,
)
from dockstudio.models import PreparedLigand, ScreeningConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _lig(lig_id: str, smiles: str | None = "CCO") -> PreparedLigand:
    return PreparedLigand(
        id=lig_id, source="file", pdbqt_path=f"/tmp/{lig_id}.pdbqt", name=lig_id, smiles=smiles
    )


def _pose_dir(tmp_path: Path, name: str) -> Path:
    run_dir = tmp_path / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "out.pdbqt").write_text("MODEL 1\nENDMDL\n", encoding="utf-8")
    return run_dir


def _row(lig_id: str, affinity: float, sile: float) -> dict:
    return {"ligand": _lig(lig_id), "affinity": affinity, "sile": sile, "le": 0.3, "lle": 4.0}


def _bare_runner(tmp_path: Path, **cfg) -> ScreeningRunner:
    out_dir = tmp_path / "run"
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = ScreeningRunner.__new__(ScreeningRunner)
    runner.config = ScreeningConfig(**cfg)
    runner.out_dir = out_dir
    runner.checkpoint = CheckpointManager(out_dir / "checkpoint.jsonl")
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


def _ledger(out_dir: Path) -> dict[str, dict]:
    path = out_dir / "eliminated.jsonl"
    if not path.is_file():
        return {}
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            rows[str(rec["ligand_id"])] = rec
    return rows


# ---------------------------------------------------------------------------
# 1. The union itself
# ---------------------------------------------------------------------------


def test_union_promotes_a_good_binder_that_sile_would_drop() -> None:
    """The motivating case: best affinity, mediocre efficiency, must survive.

    ``BIG`` is the typical 420-550 Da inhibitor: it binds best (-11.0) but its
    SILE (2.0) is far below the small fragments' 4.0.  Under the pre-P1 SILE-only
    cut-off it is eliminated; the affinity leg rescues it.
    """
    rows = [
        _row("SMALL_A", -6.0, 4.0),
        _row("SMALL_B", -5.5, 3.8),
        _row("SMALL_C", -5.0, 3.6),
        _row("BIG", -11.0, 2.0),
    ]
    promoted, detail, stats = select_tier1_promotions(
        rows, keep_ratio=0.25, affinity_ratio=0.25, max_candidates=1000
    )
    promoted_ids = [r["ligand"].id for r in promoted]
    assert "BIG" in promoted_ids, "the affinity leg must rescue the strong binder"
    # SILE leg keeps SMALL_A only (ceil(4*0.25)=1); affinity leg keeps BIG only.
    assert set(promoted_ids) == {"SMALL_A", "BIG"}
    assert stats["kept_sile"] == 1
    assert stats["kept_affinity"] == 1
    assert stats["n_union"] == 2
    # The dropped ones are recorded with both leaderboard positions.
    assert detail["SMALL_B"]["kept_sile"] is False
    assert detail["SMALL_B"]["kept_affinity"] is False
    assert detail["SMALL_B"]["sile_rank"] == 2
    assert detail["SMALL_B"]["affinity_rank"] == 3


def test_single_track_zero_affinity_ratio_reproduces_p0_behaviour() -> None:
    """``tier1_affinity_ratio = 0`` must be bit-identical to the pre-P1 cut-off."""
    rows = [
        _row("A", -6.0, 4.0),
        _row("B", -5.5, 3.8),
        _row("C", -11.0, 2.0),
        _row("D", -5.0, 3.6),
    ]
    # P0: sort by SILE desc, keep ceil(4*0.5)=2.
    p0_expected = ["A", "B"]
    promoted, detail, stats = select_tier1_promotions(
        rows, keep_ratio=0.5, affinity_ratio=0.0, max_candidates=1000
    )
    assert [r["ligand"].id for r in promoted] == p0_expected
    assert stats["kept_affinity"] == 0
    assert stats["n_union"] == 2
    # With no affinity leg, nobody can be marked as kept by it.
    assert all(d["kept_affinity"] is False for d in detail.values())


def test_union_is_never_smaller_than_either_leg() -> None:
    """``n_union >= max(kept_sile, kept_affinity)`` on varied shapes."""
    for n, ratio in ((10, 0.1), (10, 0.3), (7, 0.5), (100, 0.15), (3, 1.0)):
        rows = [_row(f"L{i:03d}", -5.0 - (i % 11), 1.0 + (i % 7) * 0.5) for i in range(n)]
        _, _, stats = select_tier1_promotions(
            rows, keep_ratio=ratio, affinity_ratio=ratio, max_candidates=10_000
        )
        assert stats["n_union"] >= max(stats["kept_sile"], stats["kept_affinity"]), (n, ratio)
        assert stats["n_union"] <= stats["kept_sile"] + stats["kept_affinity"]


# ---------------------------------------------------------------------------
# 2. The three distinguishable elimination situations
# ---------------------------------------------------------------------------


def test_three_elimination_situations_are_distinguishable() -> None:
    """SILE-only, affinity-only and both-legs losers carry different detail.

    This is the whole reason ``tier1_cutoff`` exists: with the old single reason
    ``tier1_sile`` the ledger could not tell these three apart.
    """
    rows = [
        _row("BOTH_TOP", -11.0, 5.0),  # kept by both legs
        _row("SILE_ONLY", -6.0, 4.0),  # kept by SILE, not by affinity
        _row("AFF_ONLY", -10.0, 1.5),  # kept by affinity, not by SILE
        _row("NEITHER", -5.0, 1.0),  # kept by neither
    ]
    # keep_ratio 0.5 -> ceil(4*0.5) = 2 per leg, so each leg can carry one
    # single-metric winner alongside the double winner.
    promoted, detail, stats = select_tier1_promotions(
        rows, keep_ratio=0.5, affinity_ratio=0.5, max_candidates=1000
    )
    promoted_ids = {r["ligand"].id for r in promoted}
    # Union semantics: the double winner plus both single-leg winners survive,
    # the molecule that leads neither leaderboard does not.
    assert promoted_ids == {"BOTH_TOP", "SILE_ONLY", "AFF_ONLY"}
    assert "NEITHER" not in promoted_ids

    assert detail["NEITHER"]["kept_sile"] is False
    assert detail["NEITHER"]["kept_affinity"] is False
    # A SILE-leg winner that missed the affinity leg is *only* in kept_sile.
    assert detail.get("SILE_ONLY") is None  # promoted -> no elimination record
    assert stats["kept_sile"] == 2 and stats["kept_affinity"] == 2
    assert stats["n_union"] == 3


def test_eliminated_detail_distinguishes_which_leg_kept_it() -> None:
    """When the cap binds, the ledger still says which leg each loser lost."""
    rows = [
        _row("SILE1", -6.0, 5.0),
        _row("AFF1", -12.0, 1.0),
        _row("SILE2", -6.5, 4.9),
        _row("AFF2", -11.5, 1.1),
    ]
    # Each leg keeps 2 -> union 4 > cap 2, so the cap cuts two of them.
    promoted, detail, stats = select_tier1_promotions(
        rows, keep_ratio=0.5, affinity_ratio=0.5, max_candidates=2
    )
    assert stats["capped"] is True
    assert len(promoted) == 2
    # Every capped-out molecule was in the union, so it must record kept_sile or
    # kept_affinity truthfully - that is what makes the reason auditable.
    for lig_id, d in detail.items():
        assert d["kept_sile"] or d["kept_affinity"], lig_id
        assert d["n_union"] == 4
        assert d["capped_by"] == 2


# ---------------------------------------------------------------------------
# 3. Cap semantics
# ---------------------------------------------------------------------------


def test_cap_keeps_molecules_that_are_strong_on_both_legs() -> None:
    """The cap must not simply truncate the SILE leg (that would undo the union)."""
    rows = [
        _row("BOTH", -12.0, 5.0),  # #1 sile, #1 affinity
        _row("SILE_ONLY", -6.0, 4.9),  # #2 sile, last affinity
        _row("AFF_ONLY", -11.9, 0.5),  # #2 affinity, last sile
        _row("MID", -9.0, 3.0),  # mediocre on both
    ]
    promoted, _, stats = select_tier1_promotions(
        rows, keep_ratio=0.5, affinity_ratio=0.5, max_candidates=1
    )
    assert stats["capped"] is True
    assert [r["ligand"].id for r in promoted] == ["BOTH"]


def test_dual_track_is_a_monotone_superset_of_the_p0_survivors() -> None:
    """The cap must never push out a molecule the P0 SILE-only cut-off kept.

    This is the invariant that makes "union" true rather than aspirational.  An
    earlier draft ranked the capped union by rank-sum, which silently dropped 120
    of the 944 P0 survivors on the real 6,489-molecule MKK4 universe - a silent
    regression dressed up as an additional promotion.  The cap therefore fills
    with SILE-leg winners first.
    """
    # 6 molecules, 3 per leg at 50%; cap binds at 4.
    rows = [
        _row("S1", -6.0, 5.0),  # sile #1
        _row("S2", -6.1, 4.8),  # sile #2
        _row("S3", -6.2, 4.6),  # sile #3
        _row("A1", -12.0, 3.0),  # affinity #1
        _row("A2", -11.8, 2.9),  # affinity #2
        _row("A3", -11.6, 2.8),  # affinity #3
    ]
    p0, _, _ = select_tier1_promotions(rows, 0.5, 0.0, 1000)
    p1, _, s1 = select_tier1_promotions(rows, 0.5, 0.5, 4)
    p0_ids = {r["ligand"].id for r in p0}
    p1_ids = {r["ligand"].id for r in p1}
    assert s1["capped"] is True
    assert p0_ids <= p1_ids, f"P0 survivors dropped by the cap: {p0_ids - p1_ids}"
    assert len(p1_ids) == 4
    # The freed slot goes to the best affinity-only molecule.
    assert "A1" in p1_ids


def test_cap_is_deterministic_across_input_order() -> None:
    """Same molecules in a different order must give the same survivors."""
    base = [
        _row("L1", -9.0, 3.0),
        _row("L2", -9.0, 3.0),  # exact tie on both metrics
        _row("L3", -8.0, 3.5),
        _row("L4", -10.0, 2.5),
    ]
    first, _, _ = select_tier1_promotions(base, 0.5, 0.5, 2)
    second, _, _ = select_tier1_promotions(list(reversed(base)), 0.5, 0.5, 2)
    assert [r["ligand"].id for r in first] == [r["ligand"].id for r in second]


def test_empty_pool_returns_nothing() -> None:
    promoted, detail, stats = select_tier1_promotions([], 0.15, 0.15, 1000)
    assert promoted == [] and detail == {}
    assert stats["n_valid"] == 0


# ---------------------------------------------------------------------------
# 4. Vocabulary + resume
# ---------------------------------------------------------------------------


def test_vocabulary_has_nine_entries_and_keeps_the_legacy_reason() -> None:
    assert TIER1_CUTOFF == "tier1_cutoff"
    assert "tier1_cutoff" in ELIMINATED_BY_VOCABULARY
    # Read-only compatibility: a P0 ledger still loads.
    assert "tier1_sile" in ELIMINATED_BY_VOCABULARY
    assert len(ELIMINATED_BY_VOCABULARY) == 9, sorted(ELIMINATED_BY_VOCABULARY)
    # funnel.csv's key,value contract is untouched: the new reason is a funnel
    # elimination (it has its own chemotype column), not a dock failure.
    assert "tier1_cutoff" in FUNNEL_ELIMINATED_BY
    assert "dock_failed" not in FUNNEL_ELIMINATED_BY


def test_legacy_tier1_sile_lines_still_load_on_resume(tmp_path: Path) -> None:
    """An old ``eliminated.jsonl`` must not lose its history."""
    ckpt = CheckpointManager(tmp_path / "ck" / "checkpoint.jsonl")
    ckpt.record_eliminated("OLD1", "tier1_sile", {"rank": 5})
    ckpt.record_eliminated("NEW1", "tier1_cutoff", {"sile_rank": 7})
    loaded = ckpt.load_eliminated()
    assert loaded == {"OLD1": "tier1_sile", "NEW1": "tier1_cutoff"}


def test_tier1_writes_tier1_cutoff_and_resume_is_stable(tmp_path: Path) -> None:
    """Same input -> same survivors and same reasons, fresh or resumed."""
    rows = [
        _row("BIG", -11.0, 2.0),
        _row("S1", -6.0, 4.0),
        _row("S2", -5.5, 3.8),
        _row("S3", -5.0, 3.6),
    ]

    def _run(out_name: str) -> tuple[list[str], dict[str, dict]]:
        runner = _bare_runner(
            tmp_path / out_name,
            enable_tiered_funnel=True,
            tier1_keep_ratio=0.25,
            tier1_affinity_ratio=0.25,
            tier1_max_candidates=1000,
        )
        completed = {}
        for i, row in enumerate(rows):
            lid = row["ligand"].id
            run_dir = _pose_dir(tmp_path, f"{out_name}_t1_{i}")
            runner.ligand_dict[lid] = row["ligand"]
            completed[lid] = {
                "tier": 1,
                "ligand_id": lid,
                "affinity": row["affinity"],
                "sile": row["sile"],
                "le": 0.3,
                "lle": 4.0,
                "run_dir": str(run_dir),
            }
        passed = runner._run_tier1(completed)
        return [r["ligand"].id for r in passed], _ledger(runner.out_dir)

    first_ids, first_ledger = _run("a")
    second_ids, second_ledger = _run("b")
    assert first_ids == second_ids, "resume/replay must not renumber survivors"
    assert set(first_ids) == {"BIG", "S1"}
    # Reasons are identical, including the detail payload the audit reads.
    assert set(first_ledger) == set(second_ledger) == {"S2", "S3"}
    for lid in first_ledger:
        assert first_ledger[lid]["eliminated_by"] == second_ledger[lid]["eliminated_by"]
        assert first_ledger[lid]["eliminated_by"] == "tier1_cutoff"
        assert first_ledger[lid]["detail"]["n_union"] == second_ledger[lid]["detail"]["n_union"]


def test_survivor_set_feeds_the_funnel_chemotype_table(tmp_path: Path) -> None:
    """``tier1_cutoff`` lands in ``FUNNEL_ELIMINATED_BY``, so retention sees it."""
    runner = _bare_runner(
        tmp_path,
        enable_tiered_funnel=True,
        tier1_keep_ratio=0.5,
        tier1_affinity_ratio=0.0,
        tier1_max_candidates=1000,
    )
    completed = {}
    for i, (lid, aff, sile) in enumerate((("K1", -9.0, 4.0), ("K2", -8.0, 3.0), ("K3", -7.0, 2.0))):
        run_dir = _pose_dir(tmp_path, f"chem_{i}")
        runner.ligand_dict[lid] = _lig(lid)
        completed[lid] = {
            "tier": 1,
            "ligand_id": lid,
            "affinity": aff,
            "sile": sile,
            "le": 0.3,
            "lle": 4.0,
            "run_dir": str(run_dir),
        }
    passed = runner._run_tier1(completed)
    assert [r["ligand"].id for r in passed] == ["K1", "K2"]
    ledger = _ledger(runner.out_dir)
    assert ledger["K3"]["eliminated_by"] == "tier1_cutoff"
    assert ledger["K3"]["eliminated_by"] in FUNNEL_ELIMINATED_BY


# ---------------------------------------------------------------------------
# 5. --sile-exponent plumbing
# ---------------------------------------------------------------------------


def test_sile_exponent_changes_the_size_penalty() -> None:
    """A smaller exponent flattens the size bias; 0.3 stays the default."""
    n_heavy = 31
    default = compute_ligand_efficiencies(-10.0, n_heavy, 1.0)
    assert default["sile"] == round(10.0 / (n_heavy**0.3), 4)
    flatter = compute_ligand_efficiencies(-10.0, n_heavy, 1.0, sile_exponent=0.1)
    steeper = compute_ligand_efficiencies(-10.0, n_heavy, 1.0, sile_exponent=0.6)
    # N_heavy > 1, so dividing by a smaller power raises SILE: a smaller exponent
    # weakens the size penalty, which is exactly how P1-9 can un-penalise a large
    # glycoside without changing its binding energy.
    assert steeper["sile"] < default["sile"] < flatter["sile"]
    # LE/LLE must not be affected by the exponent.
    assert flatter["le"] == default["le"] == steeper["le"]
    assert flatter["lle"] == default["lle"] == steeper["lle"]


@pytest.mark.parametrize("bad", [0.0, -0.3, float("nan"), float("inf")])
def test_invalid_sile_exponent_falls_back_to_the_default(bad: float) -> None:
    """A bad exponent must not abort a multi-hour run mid-funnel."""
    res = compute_ligand_efficiencies(-10.0, 20, 1.0, sile_exponent=bad)
    assert res["sile"] == round(10.0 / (20**0.3), 4)


def test_runner_passes_the_configured_exponent_to_sile() -> None:
    runner = ScreeningRunner.__new__(ScreeningRunner)
    runner.config = ScreeningConfig(sile_exponent=0.1)
    effs = runner._ligand_efficiencies(-10.0, 31, 1.0)
    assert effs["sile"] == round(10.0 / (31**0.1), 4)
    # A runner whose config predates the field still falls back to 0.3.
    runner_old = ScreeningRunner.__new__(ScreeningRunner)
    runner_old.config = type("C", (), {})()
    assert runner_old._sile_exponent() == 0.3


def test_default_config_keeps_the_documented_p1_values() -> None:
    cfg = ScreeningConfig()
    assert cfg.tier1_keep_ratio == 0.15
    assert cfg.tier1_affinity_ratio == 0.15
    assert cfg.sile_exponent == 0.3
    assert cfg.tier1_max_candidates == 1000


# ---------------------------------------------------------------------------
# 6. funnel.csv contract untouched
# ---------------------------------------------------------------------------


def test_funnel_csv_stays_two_columns(tmp_path: Path) -> None:
    """P1-9 must not widen ``funnel.csv`` (the key,value contract is fixed)."""
    from dockstudio.core.screen_runner import export_funnel_csv
    from dockstudio.models import ScreeningFunnelReport

    out = export_funnel_csv(ScreeningFunnelReport(n_raw=10, n_ready=10), tmp_path / "funnel.csv")
    with open(out, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows, "funnel.csv must not be empty"
    for row in rows:
        assert len(row) == 2, row
    stages = {row[0] for row in rows}
    # The vocabulary of stages is unchanged by P1-9.
    assert "tier1_filtered" in stages
    assert not any("cutoff" in s for s in stages), stages
