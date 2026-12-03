"""P1-9 C: strain tiering - ``veto`` vs ``penalty``, hard cap, chemotype overrides.

What this file pins down:

1. the two-mode decision matrix of :func:`evaluate_strain_verdict` (including the
   inclusive boundaries and the "not a real pose" escape hatch);
2. ``strain_hard_cap_kcal`` semantics: default ``2 * max_strain_kcal`` (= 16.0),
   explicit override, invalid values rejected instead of silently ignored;
3. per-chemotype threshold overrides (④) that fall back to the global threshold,
   and that the override really reaches the Tier-2 decision through
   ``classify_chemotype`` (a ``_glycoside`` id is kept at a strain that vetoes a
   plain molecule);
4. the two modes at runner level: ``veto`` reproduces the P0 rejection even when a
   generous hard cap is configured, ``penalty`` keeps the pose, keeps feeding
   ``affinity_corrected`` into SILE, and only rejects above the cap;
5. the ledger still attributes a molecule to convergence *before* strain (t2
   measured that counting strain alone turns 47 real strain losses into 57), and
   records the mode/threshold/cap/chemotype that actually applied;
6. a penalised-but-kept candidate says so in its delivered ``Alerts`` cell.

Counter-evidence that must not be lost (see ``ScreeningConfig.strain_mode``):
``penalty`` is a *tiering* fix for a size/flexibility artefact, not a glycoside
rescue - exactly one glycoside (``01614001_glycoside``) crosses the corrected-SILE
cut-off once the veto is removed, the tier-2 dual-track counterfactual adds zero
tier-3 glycoside slots, and the real bottleneck is the SILE size bias (P2).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from dockstudio.analysis.scoring_rigor import (
    STRAIN_MODE_PENALTY,
    STRAIN_MODE_VETO,
    STRAIN_REJECT_ABOVE_HARD_CAP,
    STRAIN_REJECT_ABOVE_THRESHOLD,
    compute_ligand_efficiencies,
    evaluate_strain_verdict,
    resolve_strain_mode,
)
from dockstudio.cli.commands.screen import (
    DEFAULT_STRAIN_MODE,
    resolve_strain_mode_choice,
    resolve_strain_threshold_overrides,
)
from dockstudio.core import screen_runner as sr
from dockstudio.core.screen_runner import CHEMOTYPE_ORDER, classify_chemotype
from dockstudio.models import STRAIN_CHEMOTYPES, Box, ScreeningConfig
from test_gemini4_acceptance_fixes import (
    _CONVERGED_AFFINITIES,
    _DeterministicPoseEngine,
    _measure_pose_strain,
    _prepare_mock_ligand,
    _strained_pose,
)

RECEPTOR_PDBQT = (
    "ATOM      1  N   ASP A  25      16.000  25.000   4.000  1.00  0.00    -0.300 N\nTER\n"
)


# ---------------------------------------------------------------------------
# 1. Decision matrix (no docking, pure policy)
# ---------------------------------------------------------------------------


class TestStrainVerdictMatrix:
    """The two modes differ *only* in the rejection line."""

    @pytest.mark.parametrize(
        ("mode", "strain", "ok", "reason", "above_threshold"),
        [
            # veto: P0 behaviour, the threshold is the veto, the cap is ignored.
            (STRAIN_MODE_VETO, 0.0, True, None, False),
            (STRAIN_MODE_VETO, 7.99, True, None, False),
            (STRAIN_MODE_VETO, 8.0, True, None, False),  # boundary is inclusive
            (STRAIN_MODE_VETO, 8.01, False, STRAIN_REJECT_ABOVE_THRESHOLD, False),
            (STRAIN_MODE_VETO, 15.9, False, STRAIN_REJECT_ABOVE_THRESHOLD, False),
            # penalty: keep-and-penalise between threshold and cap.
            (STRAIN_MODE_PENALTY, 0.0, True, None, False),
            (STRAIN_MODE_PENALTY, 8.0, True, None, False),
            (STRAIN_MODE_PENALTY, 8.01, True, None, True),
            (STRAIN_MODE_PENALTY, 15.99, True, None, True),
            (STRAIN_MODE_PENALTY, 16.0, True, None, True),  # boundary is inclusive
            (STRAIN_MODE_PENALTY, 16.01, False, STRAIN_REJECT_ABOVE_HARD_CAP, False),
            (STRAIN_MODE_PENALTY, 52.17, False, STRAIN_REJECT_ABOVE_HARD_CAP, False),
        ],
    )
    def test_matrix(self, mode, strain, ok, reason, above_threshold) -> None:
        verdict = evaluate_strain_verdict(strain, mode=mode, threshold=8.0, hard_cap=16.0)
        assert verdict.mode == mode
        assert verdict.is_strain_ok is ok
        assert verdict.reason == reason
        assert verdict.above_threshold is above_threshold

    def test_veto_ignores_a_generous_hard_cap(self) -> None:
        """A 16 kcal/mol cap must not widen the P0 veto line."""
        verdict = evaluate_strain_verdict(12.0, mode=STRAIN_MODE_VETO, threshold=8.0, hard_cap=16.0)
        assert verdict.is_strain_ok is False
        assert verdict.hard_cap == 8.0, "veto mode collapses the cap onto the threshold"

    def test_penalty_cap_never_below_the_chemotype_threshold(self) -> None:
        verdict = evaluate_strain_verdict(
            12.0, mode=STRAIN_MODE_PENALTY, threshold=20.0, hard_cap=16.0
        )
        assert verdict.hard_cap == 20.0
        assert verdict.is_strain_ok is True

    @pytest.mark.parametrize("mode", [STRAIN_MODE_VETO, STRAIN_MODE_PENALTY])
    def test_unreal_pose_never_rejects(self, mode: str) -> None:
        """A template-anchored placeholder carries no usable strain signal."""
        verdict = evaluate_strain_verdict(
            99.0, mode=mode, threshold=8.0, hard_cap=16.0, pose_is_real=False
        )
        assert verdict.is_strain_ok is True
        assert verdict.reason is None
        assert verdict.above_threshold is False

    @pytest.mark.parametrize("mode", ["PENALTY", "penalty ", "", None, "lenient"])
    def test_mode_normalisation(self, mode) -> None:
        resolved = resolve_strain_mode(mode)
        assert resolved in (STRAIN_MODE_VETO, STRAIN_MODE_PENALTY)
        if mode in ("PENALTY", "penalty "):
            assert resolved == STRAIN_MODE_PENALTY
        else:
            # An unparseable mode fails safe to the stricter P0 behaviour.
            assert resolved == STRAIN_MODE_VETO

    def test_non_finite_strain_is_treated_as_zero(self) -> None:
        for value in (None, float("nan"), float("inf"), "not-a-number"):
            verdict = evaluate_strain_verdict(value, mode=STRAIN_MODE_PENALTY)
            assert verdict.is_strain_ok is True, value


# ---------------------------------------------------------------------------
# 2. Config: default penalty, hard cap, chemotype overrides
# ---------------------------------------------------------------------------


class TestStrainConfig:
    def test_default_is_penalty_with_a_cap_of_two_times_max_strain(self) -> None:
        cfg = ScreeningConfig()
        assert cfg.strain_mode == STRAIN_MODE_PENALTY
        assert cfg.max_strain_kcal == 8.0
        assert cfg.strain_hard_cap_kcal == pytest.approx(16.0)
        assert cfg.strain_thresholds_by_chemotype == {}

    def test_cap_follows_max_strain_when_not_given_explicitly(self) -> None:
        cfg = ScreeningConfig(max_strain_kcal=6.0)
        assert cfg.strain_hard_cap_kcal == pytest.approx(12.0)
        assert cfg.strain_cap_for("plain") == pytest.approx(12.0)

    def test_explicit_cap_is_kept(self) -> None:
        cfg = ScreeningConfig(max_strain_kcal=8.0, strain_hard_cap_kcal=25.0)
        assert cfg.strain_hard_cap_kcal == pytest.approx(25.0)
        assert cfg.strain_cap_for("glycoside") == pytest.approx(25.0)

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
    def test_invalid_cap_is_a_configuration_error(self, bad: float) -> None:
        """An *explicit* cap must be usable; 0/negative would veto everything."""
        with pytest.raises(ValueError, match="strain_hard_cap_kcal"):
            ScreeningConfig(strain_hard_cap_kcal=bad)

    def test_negative_threshold_still_means_zero_tolerance(self) -> None:
        """P0 contract (``--strain-threshold -10.0``): the derived cap inherits it.

        Regression guard: validating the *derived* cap as positive broke
        ``test_adversarial_m4_challenger1::test_extreme_negative_strain_threshold``.
        A negative threshold is a documented "zero tolerance" request, not a typo.
        """
        cfg = ScreeningConfig(max_strain_kcal=-10.0)
        assert cfg.strain_threshold_for("plain") == pytest.approx(-10.0)
        assert cfg.strain_hard_cap_kcal == pytest.approx(-20.0)
        # The cap is never stricter than the chemotype line, so it tracks -10.
        assert cfg.strain_cap_for("plain") == pytest.approx(-10.0)
        # And a negative per-chemotype override is legal for the same reason.
        cfg2 = ScreeningConfig(
            max_strain_kcal=-10.0, strain_thresholds_by_chemotype={"glycoside": -5.0}
        )
        assert cfg2.strain_threshold_for("glycoside") == pytest.approx(-5.0)

    def test_veto_mode_keeps_p0_defaults(self) -> None:
        cfg = ScreeningConfig(strain_mode=STRAIN_MODE_VETO)
        assert cfg.strain_mode == STRAIN_MODE_VETO
        # The advisory line stays the P0 8 kcal/mol even though the cap exists.
        assert cfg.strain_threshold_for("glycoside") == pytest.approx(8.0)

    def test_chemotype_override_wins_and_falls_back(self) -> None:
        cfg = ScreeningConfig(strain_thresholds_by_chemotype={"glycoside": 20.0})
        assert cfg.strain_threshold_for("glycoside") == pytest.approx(20.0)
        assert cfg.strain_threshold_for("plain") == pytest.approx(8.0)
        assert cfg.strain_threshold_for(None) == pytest.approx(8.0)
        # The cap follows the chemotype (a 20 threshold under a 16 cap would make
        # the override a no-op for the one chemotype it was written for).
        assert cfg.strain_cap_for("glycoside") == pytest.approx(20.0)
        assert cfg.strain_cap_for("plain") == pytest.approx(16.0)

    def test_unknown_chemotype_key_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="unknown chemotype"):
            ScreeningConfig(strain_thresholds_by_chemotype={"flavonoid": 12.0})

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), "high"])
    def test_non_finite_chemotype_threshold_is_rejected(self, bad) -> None:
        with pytest.raises(ValueError, match="strain_thresholds_by_chemotype"):
            ScreeningConfig(strain_thresholds_by_chemotype={"glycoside": bad})

    def test_chemotype_keys_stay_in_sync_with_the_classifier(self) -> None:
        """A key the classifier never emits would be a silent no-op override."""
        assert set(STRAIN_CHEMOTYPES) == set(CHEMOTYPE_ORDER)

    def test_old_config_dicts_still_load(self) -> None:
        """A P0 checkpoint/config carries no strain fields - defaults must fill in."""
        cfg = ScreeningConfig.model_validate({"max_strain_kcal": 8.0, "tier2_seeds": [42]})
        assert cfg.strain_mode == STRAIN_MODE_PENALTY
        assert cfg.strain_hard_cap_kcal == pytest.approx(16.0)


# ---------------------------------------------------------------------------
# 3. Runner level: real strained poses through Tier 2
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def poses(tmp_path_factory) -> SimpleNamespace:
    """A relaxed pose, a mildly strained one and one above the 8 kcal/mol line."""
    lib_dir = tmp_path_factory.mktemp("p1_strain_lib")
    clean_lig, clean_pose, _ = _prepare_mock_ligand(lib_dir, "LIG_CLEAN", "CC(=O)Oc1ccccc1C(=O)O")
    mild_lig, mild_relaxed, mild_base = _prepare_mock_ligand(
        lib_dir, "LIG_MILD", "CC(=O)Nc1ccc(O)cc1"
    )
    high_lig, high_relaxed, high_base = _prepare_mock_ligand(
        lib_dir, "LIG_HIGH", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
    )
    # Same molecule, glycoside id: ``classify_chemotype`` keys on the suffix.
    glyco_lig, glyco_relaxed, glyco_base = _prepare_mock_ligand(
        lib_dir, "LIG_GLYCO_glycoside", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
    )

    mild_pose = _strained_pose(mild_lig.smiles, mild_relaxed, mild_base, 6.0, 8.0)
    # Bounded above by 15.0 so the pose stays *under* the default 16 kcal/mol cap:
    # that is exactly the band the penalty mode exists for.
    high_pose = _strained_pose(high_lig.smiles, high_relaxed, high_base, 8.5, 15.0)
    glyco_pose = _strained_pose(glyco_lig.smiles, glyco_relaxed, glyco_base, 8.5, 15.0)

    mild_strain, mild_real = _measure_pose_strain(mild_lig.smiles, mild_pose, mild_base)
    high_strain, high_real = _measure_pose_strain(high_lig.smiles, high_pose, high_base)
    glyco_strain, glyco_real = _measure_pose_strain(glyco_lig.smiles, glyco_pose, glyco_base)
    assert 3.0 < mild_strain <= 8.0, mild_strain
    assert 8.0 < high_strain <= 15.0, high_strain
    assert 8.0 < glyco_strain <= 15.0, glyco_strain
    assert mild_real and high_real and glyco_real, "poses must be real docked coordinates"

    return SimpleNamespace(
        clean=clean_lig,
        clean_pose=clean_pose,
        mild=mild_lig,
        mild_pose=mild_pose,
        high=high_lig,
        high_pose=high_pose,
        glyco=glyco_lig,
        glyco_pose=glyco_pose,
        mild_strain=mild_strain,
        high_strain=high_strain,
        glyco_strain=glyco_strain,
    )


def _make_runner(tmp_path: Path, name: str, ligands, poses_map, **cfg) -> sr.ScreeningRunner:
    rec_path = tmp_path / "receptor.pdbqt"
    rec_path.write_text(RECEPTOR_PDBQT, encoding="utf-8")
    engine = _DeterministicPoseEngine(poses_map, {lig.id: _CONVERGED_AFFINITIES for lig in ligands})
    config = ScreeningConfig(
        enable_tiered_funnel=True,
        tier1_keep_ratio=1.0,
        tier2_keep_ratio=1.0,
        tier2_max_candidates=100,
        tier2_seeds=[42, 1024, 2026],
        max_strain_kcal=8.0,
        max_sigma_dG=0.35,
        max_rmsd_seed=2.0,
        enable_gnina_rescore=False,
        box=Box(center=(16.0, 25.0, 4.0), size=(22.5, 22.5, 22.5)),
        **cfg,
    )
    return sr.ScreeningRunner(
        config=config,
        receptor_pdbqt=rec_path,
        ligands={lig.id: lig for lig in ligands},
        out_dir=tmp_path / name,
        engine=engine,
    )


def _tier1_rows(ligands) -> list[dict]:
    rows = []
    for lig in ligands:
        profile = lig.qc_profile
        n_heavy = profile.heavy_atoms if profile is not None else 10
        clogp = profile.clogp if profile is not None else None
        effs = compute_ligand_efficiencies(-8.0, n_heavy, clogp)
        rows.append(
            {
                "ligand": lig,
                "affinity": -8.0,
                "sile": float(effs["sile"] or 0.0),
                "le": float(effs["le"] or 0.0),
                "lle": float(effs["lle"] or 0.0),
                "run_dir": "/tmp/tier1",
            }
        )
    return rows


def _ledger(out_dir: Path) -> dict[str, dict]:
    import json

    path = Path(out_dir) / "eliminated.jsonl"
    if not path.is_file():
        return {}
    rows: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            rows[str(rec["ligand_id"])] = rec
    return rows


class TestRunnerVetoMode:
    def test_veto_reproduces_p0_rejection_despite_a_generous_cap(self, tmp_path, poses) -> None:
        ligands = [poses.clean, poses.mild, poses.high]
        runner = _make_runner(
            tmp_path,
            "veto",
            ligands,
            {
                poses.clean.id: poses.clean_pose,
                poses.mild.id: poses.mild_pose,
                poses.high.id: poses.high_pose,
            },
            strain_mode=STRAIN_MODE_VETO,
            strain_hard_cap_kcal=16.0,
        )
        rows = runner._run_tier2(_tier1_rows(ligands), {})
        passed = [row["ligand"].id for row in rows]
        assert poses.high.id not in passed, "veto mode must not be widened by the hard cap"
        assert set(passed) == {poses.clean.id, poses.mild.id}

        ledger = _ledger(runner.out_dir)
        strain_rec = ledger[poses.high.id]
        assert strain_rec["eliminated_by"] == "tier2_strain"
        detail = strain_rec["detail"]
        assert detail["strain_mode"] == STRAIN_MODE_VETO
        assert detail["strain_threshold"] == pytest.approx(8.0)
        assert detail["strain_hard_cap"] == pytest.approx(8.0)
        assert detail["max_strain_kcal"] == pytest.approx(8.0)  # P0 field kept
        assert detail["chemotype"] == "plain"
        assert detail["reason"] == STRAIN_REJECT_ABOVE_THRESHOLD


class TestRunnerPenaltyMode:
    def test_penalty_keeps_above_threshold_and_sile_uses_corrected_affinity(
        self, tmp_path, poses
    ) -> None:
        ligands = [poses.clean, poses.mild, poses.high]
        runner = _make_runner(
            tmp_path,
            "penalty",
            ligands,
            {
                poses.clean.id: poses.clean_pose,
                poses.mild.id: poses.mild_pose,
                poses.high.id: poses.high_pose,
            },
        )
        assert runner.config.strain_mode == STRAIN_MODE_PENALTY
        rows = runner._run_tier2(_tier1_rows(ligands), {})
        by_id = {row["ligand"].id: row for row in rows}
        assert set(by_id) == {poses.clean.id, poses.mild.id, poses.high.id}, (
            "penalty mode must keep every pose under the 16 kcal/mol hard cap"
        )

        high_row = by_id[poses.high.id]
        assert high_row["is_strain_ok"] is True
        assert high_row["strain_above_threshold"] is True
        assert high_row["strain_reject_reason"] is None
        assert high_row["strain_hard_cap"] == pytest.approx(16.0)
        assert 8.0 < high_row["strain_energy"] <= 16.0

        # The penalty is real, and it is the affinity SILE consumes (otherwise
        # penalty mode would be a no-op wearing a new flag).
        expected_corr = high_row["affinity_mean"] + 0.5 * (high_row["strain_energy"] - 3.0)
        assert high_row["affinity_corrected"] == pytest.approx(expected_corr, abs=5e-3)
        expected_sile = compute_ligand_efficiencies(
            high_row["affinity_corrected"], poses.high.qc_profile.heavy_atoms
        )["sile"]
        assert high_row["sile"] == pytest.approx(float(expected_sile), abs=1e-6)
        raw_sile = compute_ligand_efficiencies(
            high_row["affinity_mean"], poses.high.qc_profile.heavy_atoms
        )["sile"]
        assert high_row["sile"] < float(raw_sile), "a kept-but-penalised pose must rank lower"

        assert poses.high.id not in _ledger(runner.out_dir), (
            "a penalised-but-kept molecule is not an elimination"
        )

    def test_penalty_rejects_above_the_hard_cap(self, tmp_path, poses) -> None:
        ligands = [poses.clean, poses.mild, poses.high]
        # A 9 kcal/mol cap sits below this pose (~9.5) but above the mild one.
        runner = _make_runner(
            tmp_path,
            "penalty_cap",
            ligands,
            {
                poses.clean.id: poses.clean_pose,
                poses.mild.id: poses.mild_pose,
                poses.high.id: poses.high_pose,
            },
            strain_hard_cap_kcal=9.0,
        )
        rows = runner._run_tier2(_tier1_rows(ligands), {})
        passed = [row["ligand"].id for row in rows]
        assert poses.high.id not in passed
        detail = _ledger(runner.out_dir)[poses.high.id]["detail"]
        assert detail["strain_mode"] == STRAIN_MODE_PENALTY
        assert detail["strain_hard_cap"] == pytest.approx(9.0)
        assert detail["strain_threshold"] == pytest.approx(8.0)
        assert detail["reason"] == STRAIN_REJECT_ABOVE_HARD_CAP

    def test_penalised_kept_candidate_is_flagged_in_the_delivered_alerts(
        self, tmp_path, poses
    ) -> None:
        ligands = [poses.clean, poses.high]
        runner = _make_runner(
            tmp_path,
            "penalty_alerts",
            ligands,
            {poses.clean.id: poses.clean_pose, poses.high.id: poses.high_pose},
        )
        rows = runner._run_tier2(_tier1_rows(ligands), {})
        candidates = runner._run_tier3(rows, {})
        cand = {c.ligand_id: c for c in candidates}[poses.high.id]
        assert any(a.startswith("STRAIN_PENALIZED") for a in cand.alerts), cand.alerts
        clean_cand = {c.ligand_id: c for c in candidates}[poses.clean.id]
        assert not any(a.startswith("STRAIN_PENALIZED") for a in clean_cand.alerts)


class TestChemotypeOverrideThroughTheRunner:
    def test_glycoside_override_widens_only_that_chemotype(self, tmp_path, poses) -> None:
        """④ end-to-end: identical pose, different chemotype -> different verdict."""
        ligands = [poses.high, poses.glyco]
        assert classify_chemotype(poses.glyco, poses.glyco.id) == "glycoside"
        assert classify_chemotype(poses.high, poses.high.id) == "plain"
        runner = _make_runner(
            tmp_path,
            "chemo_override",
            ligands,
            {poses.high.id: poses.high_pose, poses.glyco.id: poses.glyco_pose},
            strain_mode=STRAIN_MODE_VETO,
            strain_thresholds_by_chemotype={"glycoside": 20.0},
        )
        rows = runner._run_tier2(_tier1_rows(ligands), {})
        passed = {row["ligand"].id: row for row in rows}
        assert poses.glyco.id in passed, "the glycoside override (20) must keep it"
        assert poses.high.id not in passed, "plain still uses the global 8 kcal/mol veto"
        assert passed[poses.glyco.id]["strain_threshold"] == pytest.approx(20.0)
        assert passed[poses.glyco.id]["chemotype"] == "glycoside"

    def test_without_the_override_the_glycoside_is_vetoed_too(self, tmp_path, poses) -> None:
        # A relaxed companion keeps the P0a-3 "nothing passed QC" fallback out of
        # the picture, so the glycoside's elimination is a real ledger record.
        ligands = [poses.clean, poses.glyco]
        runner = _make_runner(
            tmp_path,
            "chemo_default",
            ligands,
            {poses.clean.id: poses.clean_pose, poses.glyco.id: poses.glyco_pose},
            strain_mode=STRAIN_MODE_VETO,
        )
        rows = runner._run_tier2(_tier1_rows(ligands), {})
        assert [row["ligand"].id for row in rows] == [poses.clean.id]
        detail = _ledger(runner.out_dir)[poses.glyco.id]["detail"]
        assert detail["strain_threshold"] == pytest.approx(8.0)
        assert detail["strain_hard_cap"] == pytest.approx(8.0)
        assert detail["chemotype"] == "glycoside"
        assert detail["reason"] == STRAIN_REJECT_ABOVE_THRESHOLD


# ---------------------------------------------------------------------------
# 4. Ledger priority: convergence before strain
# ---------------------------------------------------------------------------


class TestLedgerPriority:
    def test_convergence_wins_over_strain(self, tmp_path) -> None:
        """t2: counting strain alone turned 47 real strain losses into 57.

        A molecule that is both unconverged *and* over the strain line must be
        attributed to convergence - the reason that actually fired first in the
        production order.
        """
        from test_p0a234_audit_gate import _bare_runner, _lig

        runner = _bare_runner(
            tmp_path, enable_tiered_funnel=True, tier2_keep_ratio=1.0, tier2_max_candidates=100
        )
        ok_lig = _lig("OK")
        lig = _lig("BOTH")
        runner.ligand_dict["BOTH"] = lig
        runner.ligand_dict["OK"] = ok_lig
        completed = {
            "OK": {
                "tier": 2,
                "ligand_id": "OK",
                "affinity_mean": -8.0,
                "affinity_std": 0.1,
                "pose_rmsd_seed": 0.3,
                "is_converged": True,
                "is_strain_ok": True,
                "strain_energy": 0.5,
                "seed_affinities": [-8.0],
                "seed_run_dirs": ["/tmp/s"],
            },
            "BOTH": {
                "tier": 2,
                "ligand_id": "BOTH",
                "affinity_mean": -8.0,
                "affinity_std": 0.6,
                "pose_rmsd_seed": 3.1,
                "is_converged": False,
                "is_strain_ok": False,
                "strain_energy": 14.0,
                "seed_affinities": [-8.0],
                "seed_run_dirs": ["/tmp/s"],
            }
        }
        passed = runner._run_tier2(_tier1_rows([ok_lig, lig]), completed)
        assert [row["ligand"].id for row in passed] == ["OK"]
        rec = _ledger(runner.out_dir)["BOTH"]
        assert rec["eliminated_by"] == "tier2_convergence"

    def test_strain_detail_records_the_policy_that_applied(self, tmp_path) -> None:
        """A resumed/replayed row without the new keys still gets a full detail."""
        from test_p0a234_audit_gate import _bare_runner, _lig

        runner = _bare_runner(
            tmp_path, enable_tiered_funnel=True, tier2_keep_ratio=1.0, tier2_max_candidates=100
        )
        ok_lig = _lig("OK")
        lig = _lig("OLD_glycoside")
        runner.ligand_dict["OLD_glycoside"] = lig
        runner.ligand_dict["OK"] = ok_lig
        completed = {
            "OK": {
                "tier": 2,
                "ligand_id": "OK",
                "affinity_mean": -8.0,
                "affinity_std": 0.1,
                "pose_rmsd_seed": 0.3,
                "is_converged": True,
                "is_strain_ok": True,
                "strain_energy": 0.5,
                "seed_affinities": [-8.0],
                "seed_run_dirs": ["/tmp/s"],
            },
            "OLD_glycoside": {
                "tier": 2,
                "ligand_id": "OLD_glycoside",
                "affinity_mean": -8.0,
                "affinity_std": 0.1,
                "pose_rmsd_seed": 0.4,
                "is_converged": True,
                "is_strain_ok": False,
                "strain_energy": 12.0,
                "seed_affinities": [-8.0],
                "seed_run_dirs": ["/tmp/s"],
            }
        }
        runner._run_tier2(_tier1_rows([ok_lig, lig]), completed)
        detail = _ledger(runner.out_dir)["OLD_glycoside"]["detail"]
        assert detail["strain_mode"] == runner.config.strain_mode
        assert detail["strain_threshold"] == pytest.approx(runner.config.max_strain_kcal)
        assert detail["strain_hard_cap"] == pytest.approx(16.0)
        assert detail["chemotype"] == "glycoside"
        assert detail["max_strain_kcal"] == pytest.approx(8.0)


# ---------------------------------------------------------------------------
# 5. CLI surface: the policy must be reachable, and a typo must fail closed
# ---------------------------------------------------------------------------


class TestStrainCliSurface:
    def test_flags_are_first_class(self) -> None:
        from dockstudio.cli.commands.screen import screen_cli

        params = {p.name: p for p in screen_cli.params}
        for name in ("strain_mode", "strain_hard_cap", "strain_threshold_chemotype"):
            assert name in params, f"--{name.replace('_', '-')} is not exposed"
        assert params["strain_mode"].default == DEFAULT_STRAIN_MODE == "penalty"
        assert params["strain_hard_cap"].default is None

    @pytest.mark.parametrize("value", ["penalty", "VETO", " veto "])
    def test_mode_resolution_accepts_and_normalises(self, value: str) -> None:
        assert resolve_strain_mode_choice(value) in (STRAIN_MODE_VETO, STRAIN_MODE_PENALTY)

    def test_mode_typo_is_a_configuration_error(self) -> None:
        with pytest.raises(ValueError, match="strain_mode"):
            resolve_strain_mode_choice("lenient")

    def test_override_parser_string_and_mapping_agree(self) -> None:
        from_str = resolve_strain_threshold_overrides("glycoside=20, aglycone=10")
        from_map = resolve_strain_threshold_overrides({"glycoside": 20, "aglycone": 10})
        assert from_str == from_map == {"glycoside": 20.0, "aglycone": 10.0}
        assert resolve_strain_threshold_overrides(None) == {}

    @pytest.mark.parametrize(
        ("spec", "match"),
        [
            ("glycoside", "chemotype=value"),
            ("flavonoid=10", "unknown chemotype"),
            ("glycoside=abc", "must be a number"),
            ("glycoside=0", "finite and positive"),
            ("glycoside=nan", "finite and positive"),
        ],
    )
    def test_override_typos_fail_closed(self, spec: str, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            resolve_strain_threshold_overrides(spec)

    def test_headless_rejects_a_bad_mode_without_click(self, tmp_path) -> None:
        from dockstudio.cli.commands.screen import run_screen_headless

        with pytest.raises(ValueError, match="strain_mode"):
            run_screen_headless(
                receptor_path=tmp_path / "r.pdb",
                library_path=tmp_path / "l.smi",
                box_center_str=None,
                box_size_str="22.5",
                tcm_mode=True,
                anchor_residues_str="",
                tier1_ratio=0.15,
                tier2_ratio=0.02,
                seeds_str="42",
                strain_threshold=8.0,
                strain_mode="lenient",
                engine_name="vina",
                cpu=2,
                cpu_per_job=1,
                resume=False,
                out_dir=tmp_path / "out",
                enable_gnina_rescore=False,
                demo=False,
            )

    def test_conf_txt_records_the_policy(self, tmp_path) -> None:
        """A delivered run must state which strain line produced it."""
        from test_p0a234_audit_gate import _bare_runner

        runner = _bare_runner(
            tmp_path,
            strain_mode=STRAIN_MODE_PENALTY,
            strain_thresholds_by_chemotype={"glycoside": 20.0},
        )
        from dockstudio.models import Box

        text = runner._conf_text(box=Box(center=(0, 0, 0), size=(20, 20, 20)), seed_val=42, workers_val=4)
        lines = dict(
            line.split(" = ", 1) for line in text.splitlines() if " = " in line
        )
        assert lines["strain_mode"] == "penalty"
        assert lines["max_strain_kcal"] == "8"
        assert lines["strain_hard_cap_kcal"] == "16"
        assert lines["strain_thresholds_by_chemotype"] == "glycoside=20"
        # /verify's parser only reads known keys, so the extra lines stay compatible.
        assert lines["scoring"] == "vina" and lines["seed"] == "42"
