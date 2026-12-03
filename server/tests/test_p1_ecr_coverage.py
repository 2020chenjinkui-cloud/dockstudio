"""P1-10 / P1-12: ECR corrections, PAINS-clean cluster representation, coverage gate.

Three separate defects are pinned here:

1. **ECR was not configurable.** The composite rank hard-coded
   ``affinity_mean=.3 / sile=.3 / cnn_score=.2 / anchor_match_ratio=.2`` and
   ``sigma_r = max(1.0, 0.05N)``, so the external 4,580-compound benchmark could
   not ask "does 0.10N rank better?" without patching the source.  Weights are now
   parsed from ``--ecr-weights`` (normalised, unknown metrics ignored with a
   warning, empty spec -> the documented default) and sigma is exposed.  The
   default stays 0.05N: this module does **not** preset the answer.

2. **``is_cluster_rep`` was chemistry-blind.** The best-ECR molecule of a scaffold
   could be a PAINS interferent, so a hit list's "representative" was regularly the
   one member a chemist would throw away.  ``is_cluster_rep`` keeps its exact P0
   meaning; the new ``is_clean_cluster_rep`` picks the best *clean* member.

3. **A wiped-out chemotype was silent.** The MKK4 delivery lost 0/100 glycosides
   and the only trace was a ``0.0000`` in a retention column.  The coverage gate
   flags a stage that retains < 5% of an input of at least 30.

Also pinned: a degraded anchor verdict (P1-11 ``ANCHOR_MODE_DEGRADED``) must not
score on the anchor weight it failed to measure; and PLIP counters, where ``None``
means "not measured", never enter ECR as a fake 0.
"""

from __future__ import annotations

import csv
import logging
import math
from pathlib import Path

import pytest

from dockstudio.analysis.scoring_rigor import (
    DEFAULT_ECR_WEIGHTS,
    ECR_METRIC_ALIASES,
    compute_exponential_consensus_ranking,
    is_ecr_anchor_degraded,
    parse_ecr_weights,
    resolve_ecr_sigma,
)
from dockstudio.core.screen_runner import (
    CHEMOTYPE_ORDER,
    COVERAGE_FLAG_LOW,
    COVERAGE_FLAG_OK,
    COVERAGE_MIN_RETENTION,
    COVERAGE_MIN_STAGE_INPUT,
    FUNNEL_BY_CHEMOTYPE_COLUMNS,
    FUNNEL_ELIMINATED_BY,
    ScreeningRunner,
    evaluate_coverage_gate,
    export_funnel_by_chemotype_csv,
    resolve_pains_clean,
    select_cluster_representatives,
)
from dockstudio.models import PreparedLigand, ScreeningCandidateRow, ScreeningConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _row(ligand_id: str, **kw) -> ScreeningCandidateRow:
    return ScreeningCandidateRow(ligand_id=ligand_id, **kw)


def _lig(ligand_id: str, **kw) -> PreparedLigand:
    return PreparedLigand(
        id=ligand_id, source="file", pdbqt_path=f"/tmp/{ligand_id}.pdbqt", name=ligand_id, **kw
    )


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


# ---------------------------------------------------------------------------
# 1. --ecr-weights parsing
# ---------------------------------------------------------------------------


def test_default_weights_are_the_documented_p0_set() -> None:
    assert DEFAULT_ECR_WEIGHTS == {
        "affinity_mean": 0.3,
        "sile": 0.3,
        "cnn_score": 0.2,
        "anchor_match_ratio": 0.2,
    }
    assert parse_ecr_weights(None) == DEFAULT_ECR_WEIGHTS
    assert parse_ecr_weights("") == DEFAULT_ECR_WEIGHTS
    assert parse_ecr_weights("   ") == DEFAULT_ECR_WEIGHTS


def test_weights_are_normalised_to_one() -> None:
    parsed = parse_ecr_weights("affinity_mean=2,sile=1,cnn_score=1")
    assert pytest.approx(sum(parsed.values())) == 1.0
    assert parsed == {
        "affinity_mean": 0.5,
        "sile": 0.25,
        "cnn_score": 0.25,
    }


@pytest.mark.parametrize("spec", ["affinity_mean=1", "affinity_mean=1,sile=1", "sile=7"])
def test_normalisation_holds_for_any_input(spec: str) -> None:
    parsed = parse_ecr_weights(spec)
    assert pytest.approx(sum(parsed.values())) == 1.0
    assert all(v > 0 for v in parsed.values())


def test_unknown_metric_is_ignored_with_a_warning(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="dockstudio.analysis.scoring_rigor"):
        parsed = parse_ecr_weights("affinity_mean=1,nonexistent_metric=99")
    assert "nonexistent_metric" not in parsed
    assert parsed == {"affinity_mean": 1.0}
    assert any("unknown metric" in rec.getMessage() for rec in caplog.records), [
        r.getMessage() for r in caplog.records
    ]


def test_negative_weight_is_ignored_with_a_warning(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="dockstudio.analysis.scoring_rigor"):
        parsed = parse_ecr_weights("affinity_mean=1,sile=-0.5")
    assert "sile" not in parsed
    assert parsed == {"affinity_mean": 1.0}
    assert any("negative" in rec.getMessage() for rec in caplog.records)


def test_all_unknown_weights_fall_back_to_defaults(caplog) -> None:
    """A fully unusable spec must not leave the run without a ranking."""
    with caplog.at_level(logging.WARNING, logger="dockstudio.analysis.scoring_rigor"):
        parsed = parse_ecr_weights("bogus=1,also_bogus=2")
    assert parsed == DEFAULT_ECR_WEIGHTS
    assert any("falling back to defaults" in rec.getMessage() for rec in caplog.records)


def test_malformed_entry_is_skipped_not_fatal() -> None:
    parsed = parse_ecr_weights("affinity_mean=1,not_a_pair,sile=1")
    assert parsed == {"affinity_mean": 0.5, "sile": 0.5}


def test_affinity_corrected_is_a_supported_metric() -> None:
    assert ECR_METRIC_ALIASES["affinity_corrected"] == "affinity_corrected"
    parsed = parse_ecr_weights("affinity_corrected=1")
    assert parsed == {"affinity_corrected": 1.0}
    # ...but it is NOT in the default set (it duplicates affinity_mean).
    assert "affinity_corrected" not in DEFAULT_ECR_WEIGHTS


def test_weighting_both_affinity_forms_warns_about_double_counting(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="dockstudio.analysis.scoring_rigor"):
        parsed = parse_ecr_weights("affinity_mean=1,affinity_corrected=1")
    assert set(parsed) == {"affinity_mean", "affinity_corrected"}
    messages = [r.getMessage() for r in caplog.records]
    assert any("twice" in m or "strain-penalised" in m for m in messages), messages


def test_parsed_mapping_is_accepted_directly() -> None:
    assert parse_ecr_weights({"sile": 2.0}) == {"sile": 1.0}


# ---------------------------------------------------------------------------
# 2. --ecr-sigma
# ---------------------------------------------------------------------------


def test_sigma_default_rule_reproduces_p0() -> None:
    assert resolve_ecr_sigma(None, 1) == 1.0
    assert resolve_ecr_sigma(None, 10) == 1.0  # max(1.0, 0.5)
    assert resolve_ecr_sigma(None, 100) == 5.0  # 0.05 * 100
    assert resolve_ecr_sigma(None, 1000) == 50.0


def test_sigma_explicit_value_wins() -> None:
    assert resolve_ecr_sigma(3.5, 1000) == 3.5


def test_sigma_fraction_can_be_retuned_without_presetting_an_answer() -> None:
    """0.10N must be *reachable*, and must not be the default."""
    assert resolve_ecr_sigma(None, 1000, 0.10) == 100.0
    assert resolve_ecr_sigma(None, 1000) == 50.0  # still 0.05 unless asked


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_sigma_falls_back_to_the_default_rule(bad: float) -> None:
    assert resolve_ecr_sigma(None, 1000, bad) == 50.0
    assert resolve_ecr_sigma(bad, 1000) == 50.0


def test_sigma_changes_the_score_but_not_necessarily_the_order() -> None:
    rows = [
        {"id": f"c{i}", "affinity_mean": -10.0 + i * 0.5, "sile": 4.0 - i * 0.2} for i in range(6)
    ]
    wide = compute_exponential_consensus_ranking([dict(r) for r in rows], sigma_r=100.0)
    narrow = compute_exponential_consensus_ranking([dict(r) for r in rows], sigma_r=1.0)
    # A larger sigma flattens the decay, so exp(-rank/sigma) -> 1 and scores RISE.
    assert wide[0]["ecr_score"] > narrow[0]["ecr_score"]
    # Both remain monotone descending.
    for res in (wide, narrow):
        scores = [r["ecr_score"] for r in res]
        assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# 3. ECR honours configured weights
# ---------------------------------------------------------------------------


def test_ecr_uses_configured_weights() -> None:
    """Same data, different weights -> different winner (proves the wiring)."""
    rows = [
        {"id": "binder", "affinity_mean": -12.0, "sile": 1.0},
        {"id": "efficient", "affinity_mean": -6.0, "sile": 5.0},
    ]
    by_affinity = compute_exponential_consensus_ranking(
        [dict(r) for r in rows], weights=parse_ecr_weights("affinity_mean=1")
    )
    assert by_affinity[0]["id"] == "binder"
    by_sile = compute_exponential_consensus_ranking(
        [dict(r) for r in rows], weights=parse_ecr_weights("sile=1")
    )
    assert by_sile[0]["id"] == "efficient"


def test_metric_absent_from_the_run_drops_out_instead_of_scoring_zero() -> None:
    """No GNINA -> no cnn_score -> it must not silently eat 0.2 of the weight."""
    rows = [
        {"id": "good", "affinity_mean": -9.0, "sile": 3.0, "cnn_score": None},
        {"id": "bad", "affinity_mean": -6.0, "sile": 2.0, "cnn_score": None},
    ]
    res = compute_exponential_consensus_ranking(rows, weights=dict(DEFAULT_ECR_WEIGHTS))
    assert res[0]["id"] == "good"
    # Weights over the two present metrics sum to 1.0 -> the best score is
    # exp(-1/sigma) for each, i.e. the full weight is distributed, not 0.6 of it.
    sigma = resolve_ecr_sigma(None, 2)
    assert res[0]["ecr_score"] == pytest.approx(math.exp(-1.0 / sigma), abs=1e-4)


# ---------------------------------------------------------------------------
# 4. Degraded anchor verdicts must not pollute the anchor weight
# ---------------------------------------------------------------------------


def test_anchor_degraded_detection() -> None:
    assert is_ecr_anchor_degraded({"alerts": ["ANCHOR_MODE_DEGRADED: reason"]}) is True
    assert is_ecr_anchor_degraded({"alerts": []}) is False
    assert is_ecr_anchor_degraded({"alerts": None}) is False
    assert is_ecr_anchor_degraded(_row("x", alerts=[])) is False
    assert is_ecr_anchor_degraded(_row("x", alerts=["ANCHOR_MODE_DEGRADED:no plip"])) is True
    # A normal alert is not a degradation marker.
    assert is_ecr_anchor_degraded({"alerts": ["PLIP_UNAVAILABLE:x"]}) is False


def test_degraded_anchor_does_not_score_on_the_anchor_metric() -> None:
    """A degraded row must not outrank a typed row on a metric it never measured.

    Both rows get ``anchor_match_ratio=1.0``; the degraded one is flagged.  With
    only the anchor weight active, the degraded row's anchor is treated as missing
    (worst rank), so it cannot win.
    """
    rows = [
        _row("typed", anchor_match_ratio=1.0, alerts=[]),
        _row("degraded", anchor_match_ratio=1.0, alerts=["ANCHOR_MODE_DEGRADED: no PLIP"]),
    ]
    res = compute_exponential_consensus_ranking(rows, weights={"anchor_match_ratio": 1.0})
    assert [r.ligand_id for r in res] == ["typed", "degraded"]
    assert res[0].ecr_score > res[1].ecr_score


def test_anchor_metric_entirely_degraded_falls_back_not_crashes() -> None:
    """If every row is degraded the metric is unusable; ECR must still rank."""
    rows = [
        _row("a", anchor_match_ratio=1.0, affinity_mean=-9.0, alerts=["ANCHOR_MODE_DEGRADED:x"]),
        _row("b", anchor_match_ratio=0.0, affinity_mean=-6.0, alerts=["ANCHOR_MODE_DEGRADED:x"]),
    ]
    res = compute_exponential_consensus_ranking(rows, weights={"anchor_match_ratio": 1.0})
    assert len(res) == 2
    assert [r.ecr_rank for r in res] == [1, 2]
    # Falls through to affinity_mean/sile rather than ranking on degraded anchors.
    assert res[0].ligand_id == "a"


def test_non_degraded_typed_rows_still_use_the_anchor_metric() -> None:
    rows = [
        _row("fits", anchor_match_ratio=1.0, alerts=[]),
        _row("misses", anchor_match_ratio=0.2, alerts=[]),
    ]
    res = compute_exponential_consensus_ranking(rows, weights={"anchor_match_ratio": 1.0})
    assert [r.ligand_id for r in res] == ["fits", "misses"]


# ---------------------------------------------------------------------------
# 5. PLIP counters never enter ECR as a fake 0
# ---------------------------------------------------------------------------


def test_plip_counters_are_not_ecr_metrics() -> None:
    for name in ("plip_hbonds", "plip_anchor_hbonds", "plip_hydrophobic", "plip_pi_salt_bridge"):
        assert name not in ECR_METRIC_ALIASES


def test_ecr_ignores_unmeasured_plip_none_versus_zero() -> None:
    """``None`` (not measured) and ``0`` (measured zero) must rank identically *out*.

    They are not ECR metrics at all, so the two row sets must produce the same
    ranking - proving the counters cannot leak into the composite score.
    """
    unmeasured = [
        _row("m1", affinity_mean=-9.0, sile=3.0, plip_hbonds=None),
        _row("m2", affinity_mean=-6.0, sile=2.0, plip_hbonds=None),
    ]
    measured_zero = [
        _row("m1", affinity_mean=-9.0, sile=3.0, plip_hbonds=0, plip_hydrophobic=0),
        _row("m2", affinity_mean=-6.0, sile=2.0, plip_hbonds=0, plip_hydrophobic=0),
    ]
    a = compute_exponential_consensus_ranking(unmeasured)
    b = compute_exponential_consensus_ranking(measured_zero)
    assert [r.ligand_id for r in a] == [r.ligand_id for r in b] == ["m1", "m2"]
    assert [r.ecr_score for r in a] == [r.ecr_score for r in b]


# ---------------------------------------------------------------------------
# 6. PAINS-clean cluster representatives
# ---------------------------------------------------------------------------


def test_cluster_rep_keeps_p0_semantics() -> None:
    """``is_cluster_rep`` is still "best by ECR", even when that molecule is dirty."""
    rows = [
        _row("dirty_best", cluster_id=1, ecr_rank=1, ecr_score=0.9, pains_clean=False),
        _row("clean_second", cluster_id=1, ecr_rank=2, ecr_score=0.5, pains_clean=True),
        _row("other", cluster_id=2, ecr_rank=3, ecr_score=0.3, pains_clean=True),
    ]
    select_cluster_representatives(rows)
    assert rows[0].is_cluster_rep is True  # P0 meaning: best by ECR
    assert rows[0].is_clean_cluster_rep is False  # ...but it is not the clean pick
    assert rows[1].is_clean_cluster_rep is True  # best *clean* member
    assert rows[2].is_cluster_rep is True and rows[2].is_clean_cluster_rep is True


def test_every_cluster_has_exactly_one_p0_rep() -> None:
    rows = [
        _row(f"c{ci}_{i}", cluster_id=ci, ecr_rank=ci * 10 + i, pains_clean=(i == 0))
        for ci in range(1, 5)
        for i in range(3)
    ]
    select_cluster_representatives(rows)
    for ci in range(1, 5):
        reps = [r for r in rows if r.cluster_id == ci and r.is_cluster_rep]
        assert len(reps) == 1
        clean = [r for r in rows if r.cluster_id == ci and r.is_clean_cluster_rep]
        assert len(clean) == 1
        # The clean pick is the best *clean* member of that cluster.
        assert clean[0].pains_clean is True


def test_unknown_pains_verdict_cannot_become_a_clean_rep() -> None:
    """``None`` = never assessed; it must not be promoted as "clean"."""
    rows = [
        _row("unassessed", cluster_id=1, ecr_rank=1, ecr_score=0.9, pains_clean=None),
        _row("known_clean", cluster_id=1, ecr_rank=2, ecr_score=0.5, pains_clean=True),
    ]
    select_cluster_representatives(rows)
    assert rows[0].is_cluster_rep is True
    assert rows[0].is_clean_cluster_rep is False
    assert rows[1].is_clean_cluster_rep is True


def test_all_dirty_cluster_falls_back_and_stays_falsifiable() -> None:
    """A cluster with no clean member still gets a pick, and its PAINS_Clean says 0."""
    rows = [
        _row("d1", cluster_id=1, ecr_rank=1, ecr_score=0.9, pains_clean=False),
        _row("d2", cluster_id=1, ecr_rank=2, ecr_score=0.5, pains_clean=False),
    ]
    select_cluster_representatives(rows)
    assert rows[0].is_clean_cluster_rep is True  # best available
    assert rows[0].pains_clean is False  # ...and the CSV column says why
    # With the fallback disabled the clean column stays empty for that cluster.
    rows2 = [
        _row("d1", cluster_id=1, ecr_rank=1, ecr_score=0.9, pains_clean=False),
        _row("d2", cluster_id=1, ecr_rank=2, ecr_score=0.5, pains_clean=False),
    ]
    select_cluster_representatives(rows2, fall_back_to_dirty=False)
    assert not any(r.is_clean_cluster_rep for r in rows2)


def test_resolve_pains_clean_uses_profile_then_alerts() -> None:
    rows = [
        _row("with_profile", alerts=["catechol"]),
        _row("no_profile_dirty", alerts=["quinone"]),
        _row("no_profile_clean", alerts=[]),
    ]
    ligs = {"with_profile": _lig("with_profile")}
    # Attach a clean QC profile: the profile is authoritative over alerts.
    ligs["with_profile"].qc_profile = type(
        "QC", (), {"has_pains": False, "has_brenk": False, "tcm_alerts": None, "tcm_warnings": None}
    )()
    resolve_pains_clean(rows, ligs)
    assert rows[0].pains_clean is True  # profile wins over the "catechol" alert
    assert rows[1].pains_clean is False
    assert rows[2].pains_clean is True


def test_resolve_pains_clean_never_overwrites_a_verdict() -> None:
    rows = [_row("x", alerts=["catechol"], pains_clean=True)]
    resolve_pains_clean(rows, {})
    assert rows[0].pains_clean is True


# ---------------------------------------------------------------------------
# 7. Coverage gate boundaries
# ---------------------------------------------------------------------------


def _counts(input_n: int, tier1: int, tier2: int, tier3: int, delivered: int) -> dict:
    return {
        "input": input_n,
        "tier1": tier1,
        "tier2": tier2,
        "tier3": tier3,
        "delivered": delivered,
        "failed": 0,
        "eliminated": max(0, tier1 - tier2),
    }


def test_thresholds_are_the_documented_values() -> None:
    assert COVERAGE_MIN_STAGE_INPUT == 30
    assert COVERAGE_MIN_RETENTION == 0.05


def test_boundary_stage_input_29_vs_30() -> None:
    """n=29 is below the gate; n=30 is at it.  A 1-molecule stage flips nothing."""
    below = evaluate_coverage_gate({"plain": _counts(29, 29, 1, 1, 1)})
    assert below["plain"]["flag"] == COVERAGE_FLAG_OK  # 1/29 = 3.4% but n < 30
    at = evaluate_coverage_gate({"plain": _counts(30, 30, 1, 1, 1)})
    assert at["plain"]["flag"] == COVERAGE_FLAG_LOW  # 1/30 = 3.3% and n >= 30
    # Both tier2 (the stage that dropped them) and delivered (1/30 overall) are low.
    assert at["plain"]["flagged_stages"] == ["tier2", "delivered"]


def test_boundary_retention_4_9_vs_5_1_percent() -> None:
    """4.9% flags, 5.1% does not - the line is exclusive at 5%."""
    # denominator 1000 -> 49/1000 = 4.9%, 51/1000 = 5.1%
    low = evaluate_coverage_gate({"glycoside": _counts(1000, 1000, 49, 49, 49)})
    assert low["glycoside"]["flag"] == COVERAGE_FLAG_LOW
    ok = evaluate_coverage_gate({"glycoside": _counts(1000, 1000, 51, 51, 51)})
    assert ok["glycoside"]["flag"] == COVERAGE_FLAG_OK


def test_exactly_5_percent_is_not_flagged() -> None:
    res = evaluate_coverage_gate({"plain": _counts(100, 100, 5, 5, 5)})
    assert res["plain"]["flag"] == COVERAGE_FLAG_OK
    assert res["plain"]["stages"]["tier2"]["retention"] == pytest.approx(0.05)


def test_zero_retention_with_large_input_is_flagged() -> None:
    """The MKK4 case: 100 in, 0 out."""
    res = evaluate_coverage_gate({"glycoside": _counts(500, 100, 0, 0, 0)})
    assert res["glycoside"]["flag"] == COVERAGE_FLAG_LOW
    assert "tier2" in res["glycoside"]["flagged_stages"]
    assert res["glycoside"]["stages"]["tier2"]["retention"] == 0.0


def test_empty_stage_input_is_never_flagged() -> None:
    """No input -> no rate -> no verdict (not a spurious 0%)."""
    res = evaluate_coverage_gate({"plain": _counts(0, 0, 0, 0, 0)})
    assert res["plain"]["flag"] == COVERAGE_FLAG_OK
    assert res["plain"]["stages"]["tier1"]["retention"] is None


def test_delivered_coverage_measures_against_total_input() -> None:
    res = evaluate_coverage_gate({"macrocycle": _counts(100, 100, 100, 100, 1)})
    assert res["macrocycle"]["stages"]["delivered"]["input"] == 100
    assert res["macrocycle"]["stages"]["delivered"]["flagged"] is True


# ---------------------------------------------------------------------------
# 8. Coverage gate in the exported CSV
# ---------------------------------------------------------------------------


def _export(tmp_path: Path, counts: dict[str, dict[str, int]]) -> tuple[list[str], list[dict]]:
    """Build a checkpoint/ledger that reproduces the requested per-chemotype counts."""
    ligs: dict[str, PreparedLigand] = {}
    tier1: dict[str, dict] = {}
    tier2: dict[str, dict] = {}
    tier3: dict[str, dict] = {}
    eliminated: dict[str, str] = {}
    for chemotype, c in counts.items():
        ids = [f"{chemotype}_{i:04d}_{chemotype}" for i in range(c["input"])]
        for lid in ids:
            ligs[lid] = _lig(lid)
        for lid in ids[: c["tier1"]]:
            tier1[lid] = {"tier": 1, "ligand_id": lid, "affinity": -8.0, "sile": 3.0}
        for lid in ids[: c["tier2"]]:
            tier2[lid] = {"tier": 2, "ligand_id": lid, "affinity_mean": -8.0}
        for lid in ids[: c["tier3"]]:
            tier3[lid] = {"tier": 3, "ligand_id": lid}
        for lid in ids[c["tier2"] : c["tier1"]]:
            eliminated[lid] = "tier1_cutoff"
    state = {1: tier1, 2: tier2, 3: tier3}
    # Deliver exactly ``c["delivered"]`` molecules *per chemotype* - taking a
    # global prefix would give every other chemotype 0 and flag them all.
    delivered: set[str] = set()
    for chemotype, c in counts.items():
        delivered.update(f"{chemotype}_{i:04d}_{chemotype}" for i in range(c["delivered"]))
    out = tmp_path / "funnel_by_chemotype.csv"
    export_funnel_by_chemotype_csv(
        state,
        ligs,
        out,
        delivered_ids=delivered,
        dock_failed_ids=set(),
        eliminated_by=eliminated,
    )
    return _read_csv(out)


def test_csv_has_the_new_flag_column_and_legacy_prefix_is_unchanged(tmp_path: Path) -> None:
    header, _ = _export(tmp_path, {"plain": _counts(20, 20, 20, 20, 20)})
    assert header == list(FUNNEL_BY_CHEMOTYPE_COLUMNS)
    # The 12 P0 columns are still an unchanged prefix.
    assert header[:12] == [
        "Chemotype",
        "N_Input",
        "N_Tier1_Scored",
        "N_Tier2_Scored",
        "N_Tier3_Scored",
        "N_Delivered",
        "N_Dock_Failed",
        "N_Eliminated",
        "Retention_Tier1",
        "Retention_Tier2",
        "Retention_Tier3",
        "Retention_Delivered",
    ]
    assert header[12] == "Flag"


def test_csv_flags_a_wiped_out_chemotype_and_warns(tmp_path: Path, caplog) -> None:
    counts = {
        "plain": _counts(100, 100, 100, 100, 100),
        "glycoside": _counts(500, 100, 0, 0, 0),
        "aglycone": _counts(100, 100, 100, 100, 100),
        "macrocycle": _counts(100, 100, 100, 100, 100),
    }
    with caplog.at_level(logging.WARNING, logger="dockstudio.core.screen_runner"):
        _, rows = _export(tmp_path, counts)
    by_name = {r["Chemotype"]: r for r in rows}
    assert by_name["glycoside"]["Flag"] == COVERAGE_FLAG_LOW
    assert by_name["plain"]["Flag"] == COVERAGE_FLAG_OK
    warnings = [rec.getMessage() for rec in caplog.records]
    assert any("COVERAGE_LOW" in m and "glycoside" in m for m in warnings), warnings


def test_csv_keeps_all_four_chemotypes(tmp_path: Path) -> None:
    _, rows = _export(tmp_path, {"plain": _counts(10, 10, 10, 10, 10)})
    assert [r["Chemotype"] for r in rows] == list(CHEMOTYPE_ORDER)


def test_csv_n_eliminated_uses_only_funnel_reasons(tmp_path: Path) -> None:
    """``dock_failed`` is not an elimination and must not be counted as one."""
    ligs = {lid: _lig(lid) for lid in ("a", "b", "c")}
    out = tmp_path / "f.csv"
    export_funnel_by_chemotype_csv(
        {1: {"a": {"tier": 1}}, 2: {}, 3: {}},
        ligs,
        out,
        delivered_ids=set(),
        dock_failed_ids={"c"},
        eliminated_by={"b": "tier1_cutoff", "c": "dock_failed"},
    )
    _, rows = _read_csv(out)
    plain = next(r for r in rows if r["Chemotype"] == "plain")
    assert plain["N_Eliminated"] == "1"  # only the tier1_cutoff row
    assert plain["N_Dock_Failed"] == "1"
    assert "dock_failed" not in FUNNEL_ELIMINATED_BY


# ---------------------------------------------------------------------------
# 9. Runner wiring
# ---------------------------------------------------------------------------


def test_runner_reads_configured_ecr_weights_and_sigma() -> None:
    runner = ScreeningRunner.__new__(ScreeningRunner)
    runner.config = ScreeningConfig(ecr_weights=parse_ecr_weights("sile=1"), ecr_sigma=2.0)
    assert runner._ecr_weights() == {"sile": 1.0}
    assert runner._ecr_sigma(100) == 2.0


def test_runner_defaults_match_p0() -> None:
    runner = ScreeningRunner.__new__(ScreeningRunner)
    runner.config = ScreeningConfig()
    assert runner._ecr_weights() == DEFAULT_ECR_WEIGHTS
    assert runner._ecr_sigma(100) == 5.0  # 0.05 * 100


def test_runner_tolerates_a_config_without_the_new_fields() -> None:
    """Focused tests build runners with partial configs; ranking must not break."""
    runner = ScreeningRunner.__new__(ScreeningRunner)
    runner.config = type("C", (), {})()
    assert runner._ecr_weights() == DEFAULT_ECR_WEIGHTS
    assert runner._ecr_sigma(40) == 2.0


def test_runner_apply_ecr_populates_ranks() -> None:
    runner = ScreeningRunner.__new__(ScreeningRunner)
    runner.config = ScreeningConfig()
    rows = [
        _row("a", affinity_mean=-9.0, sile=3.0),
        _row("b", affinity_mean=-6.0, sile=2.0),
    ]
    runner._apply_ecr(rows)
    assert rows[0].ligand_id == "a"
    assert [r.ecr_rank for r in rows] == [1, 2]


def test_default_config_presets_no_sigma_answer() -> None:
    cfg = ScreeningConfig()
    assert cfg.ecr_weights == {}
    assert cfg.ecr_sigma is None
    assert cfg.ecr_sigma_fraction is None


def test_funnel_csv_contract_untouched(tmp_path: Path) -> None:
    """P1-12 adds a column to ``funnel_by_chemotype.csv`` only, never funnel.csv."""
    from dockstudio.core.screen_runner import export_funnel_csv
    from dockstudio.models import ScreeningFunnelReport

    out = export_funnel_csv(ScreeningFunnelReport(n_raw=10, n_ready=10), tmp_path / "funnel.csv")
    with open(out, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows
    for row in rows:
        assert len(row) == 2, row
