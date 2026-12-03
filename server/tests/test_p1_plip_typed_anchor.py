"""P1-11 E: PLIP on Tier 3 and typed anchors.

What this file pins down:

1. **Typed-anchor grammar** (``RES:CHAIN:TYPE``, ``TYPE ∈ hbond|hydrophobic|pi|
   salt|any``): valid inputs normalise, while an unknown residue name, an unknown
   type, a malformed chain or a missing field is a *parse-time* error.  The CLI
   callback must reject them with click's exit code 2 (never a silent no-match).
2. **contact != typed**: on the same pose and the same anchor residue, the P0 4 Å
   contact rule can be satisfied while ``hbond`` / ``typed`` is not.  This is the
   whole point of the mode - a 4 Å hydrophobic brush must not count as a hydrogen
   bond.
3. **PLIP absence degrades, it never lies**: with PLIP disabled/unavailable the
   Tier-3 pass records ``PLIP_UNAVAILABLE`` (and ``ANCHOR_MODE_DEGRADED`` for a
   semantic anchor mode), the anchor verdict falls back to contact, and the four
   ``PLIP_*`` columns stay **empty** (``None``) - never 0, which would read as a
   measured "0 hydrogen bonds".
4. **The four counters' semantics** (fixed by the P1-11 contract):
   ``PLIP_HBonds`` = all hydrogen bonds, ``PLIP_Anchor_HBonds`` = only those on
   anchor residues, ``PLIP_Hydrophobic`` = hydrophobic contacts,
   ``PLIP_Pi_SaltBridge`` = π-stacking + salt bridges.
5. **Cost bound**: the PLIP subprocess runs for at most ``plip_tier3_top_n``
   Tier-3 candidates (default 100), and the measured per-pose cost of a real
   PLIP run is recorded in the delivery report (``qa_p1_t7``).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner
from rdkit import Chem
from rdkit.Chem import AllChem

from dockstudio.analysis.interactions import (
    analyze_pose,
    analyze_pose_interactions_only,
    plip_available,
)
from dockstudio.cli.commands.screen import (
    DEFAULT_ANCHOR_MODE,
    DEFAULT_PLIP_TIER3_TOP_N,
    resolve_anchor_mode,
    resolve_anchor_typed,
    resolve_plip_tier3_top_n,
    screen_cli,
)
from dockstudio.core import screen_runner as sr
from dockstudio.core.screen_runner import (
    ANCHOR_MODE_DEGRADED,
    PLIP_UNAVAILABLE,
    count_plip_interactions,
    evaluate_anchor_match,
)
from dockstudio.models import (
    ANCHOR_TYPED_KINDS,
    Box,
    Interaction,
    ScreeningCandidateRow,
    ScreeningConfig,
    parse_typed_anchor,
    parse_typed_anchors,
)

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

#: A receptor with one anchor residue (GLU179:A) and one non-anchor residue.
RECEPTOR_PDB = (
    "ATOM      1  N   GLU A 179      10.000  10.000  10.000  1.00  0.00           N\n"
    "ATOM      2  CA  GLU A 179      11.000  10.000  10.000  1.00  0.00           C\n"
    "ATOM      3  OE1 GLU A 179      12.000  10.000  10.000  1.00  0.00           O\n"
    "ATOM      4  N   MET A 181      10.000  18.000  10.000  1.00  0.00           N\n"
    "ATOM      5  CA  MET A 181      11.000  18.000  10.000  1.00  0.00           C\n"
    "TER\nEND\n"
)


def _embedded_mol(smiles: str = "CCO") -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    return mol


def _pose_near(residue_atom: tuple[float, float, float], smiles: str = "CCO") -> Chem.Mol:
    """A 3D molecule whose first heavy atom sits 1.0 Å from ``residue_atom``."""
    mol = _embedded_mol(smiles)
    conf = mol.GetConformer()
    conf.SetAtomPosition(0, residue_atom)
    return mol


def _tier2_item(tmp_path: Path, ligand_id: str = "lig1", pose_mol: Chem.Mol | None = None):
    mol = pose_mol or _pose_near((10.5, 10.5, 10.5))
    pose_path = tmp_path / f"pose_{ligand_id}.sdf"
    pose_path.write_text(Chem.MolToMolBlock(mol), encoding="utf-8")
    from dockstudio.models import PreparedLigand

    ligand = PreparedLigand(
        id=ligand_id,
        source="smiles",
        pdbqt_path=str(tmp_path / f"{ligand_id}.pdbqt"),
        name=ligand_id,
        smiles="CCO",
        min_energy_kcal=None,
    )
    (tmp_path / f"{ligand_id}.pdbqt").write_text("ROOT\nENDROOT\n", encoding="utf-8")
    item = {
        "ligand": ligand,
        "affinity_mean": -7.5,
        "affinity_std": 0.2,
        "affinity_seed0": -7.4,
        "pose_rmsd_seed": 0.4,
        "run_dir": str(tmp_path / "tier2_run"),
        "best_pose_path": str(pose_path),
        "sile": 1.0,
        "le": 0.3,
        "lle": 2.0,
    }
    return item, ligand


def _bare_tier3_runner(tmp_path: Path, protein: Path, **cfg) -> sr.ScreeningRunner:
    """A runner wired for ``_run_tier3`` without engines or docking."""
    rec = tmp_path / "receptor.pdbqt"
    rec.write_text(
        "ATOM      1  N   GLU A 179      10.000  10.000  10.000  1.00  0.00    -0.300 N\n",
        encoding="utf-8",
    )
    base = dict(
        enable_gnina_rescore=False,
        box=Box(center=(10.0, 10.0, 10.0), size=(22.5, 22.5, 22.5)),
        posecheck_gate="warn",
        **cfg,
    )
    return sr.ScreeningRunner(
        config=ScreeningConfig(**base),
        receptor_pdbqt=rec,
        protein_pdb=protein,
        ligands=[],
        out_dir=tmp_path / "out",
        engine=None,
    )


# ---------------------------------------------------------------------------
# 1. Typed anchor grammar
# ---------------------------------------------------------------------------


class TestTypedAnchorParsing:
    @pytest.mark.parametrize(
        ("spec", "expected"),
        [
            ("GLU179:A:hbond", ("GLU179:A", "A", "hbond")),
            ("glu179:a:HBOND", ("GLU179:A", "A", "hbond")),
            ("MET181:B:any", ("MET181:B", "B", "any")),
            ("ASP25:A:hydrophobic", ("ASP25:A", "A", "hydrophobic")),
            ("LYS131:A:pi", ("LYS131:A", "A", "pi")),
            ("ARG8:B:salt", ("ARG8:B", "B", "salt")),
            ("GLU179:_:hbond", ("GLU179:_", "_", "hbond")),
            ("GLU179A:A:any", ("GLU179A:A", "A", "any")),
        ],
    )
    def test_valid_specs_normalise(self, spec: str, expected: tuple[str, str, str]) -> None:
        assert parse_typed_anchor(spec) == expected

    @pytest.mark.parametrize(
        ("spec", "match"),
        [
            ("GLU179:A:foo", "unknown typed-anchor type"),
            ("GLU179:A:HB", "unknown typed-anchor type"),
            ("XXX179:A:hbond", "unknown residue"),
            ("GLU:A:hbond", "invalid residue"),
            ("179:A:hbond", "invalid residue"),
            ("GLU179:AB:hbond", "invalid chain"),
            ("GLU179::hbond", "empty field"),
            ("GLU179:A", "RES:CHAIN:TYPE"),
            ("GLU179:A:hbond:extra", "RES:CHAIN:TYPE"),
            ("", "must not be empty"),
        ],
    )
    def test_invalid_specs_are_parse_errors(self, spec: str, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            parse_typed_anchor(spec)

    def test_parse_typed_anchors_accepts_comma_and_semicolon(self) -> None:
        assert parse_typed_anchors("GLU179:A:hbond, MET181:A:any") == [
            "GLU179:A:hbond",
            "MET181:A:any",
        ]
        assert parse_typed_anchors("GLU179:A:hbond;MET181:A:any") == [
            "GLU179:A:hbond",
            "MET181:A:any",
        ]
        assert parse_typed_anchors(None) == []
        assert parse_typed_anchors([]) == []

    def test_all_kinds_are_accepted(self) -> None:
        for kind in ANCHOR_TYPED_KINDS:
            label, _chain, parsed_kind = parse_typed_anchor(f"GLU179:A:{kind}")
            assert label == "GLU179:A"
            assert parsed_kind == kind

    def test_config_requires_typed_anchors_in_typed_mode(self) -> None:
        with pytest.raises(ValueError, match="anchor_mode='typed' requires"):
            ScreeningConfig(anchor_mode="typed")

    def test_config_normalises_and_backfills_residue_labels(self) -> None:
        cfg = ScreeningConfig(
            anchor_mode="typed",
            anchor_typed=["GLU179:A:hbond", "MET181:A:any"],
        )
        assert cfg.anchor_typed == ["GLU179:A:hbond", "MET181:A:any"]
        # The degraded (contact) path must still know which residues to look at.
        assert cfg.anchor_residues == ["GLU179:A", "MET181:A"]

    def test_invalid_typed_anchor_is_rejected_by_the_config_too(self) -> None:
        with pytest.raises(ValueError, match="unknown typed-anchor type"):
            ScreeningConfig(anchor_mode="typed", anchor_typed=["GLU179:A:foo"])
        # ... even when the mode is inactive: a typo must never hide.
        with pytest.raises(ValueError, match="unknown residue"):
            ScreeningConfig(anchor_mode="contact", anchor_typed=["XXX179:A:hbond"])


class TestAnchorModeResolvers:
    def test_default_mode_is_p0_contact(self) -> None:
        assert DEFAULT_ANCHOR_MODE == "contact"
        assert resolve_anchor_mode(None) == "contact"
        assert resolve_anchor_mode("TYPED") == "typed"

    def test_unknown_mode_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="anchor_mode must be one of"):
            resolve_anchor_mode("contactual")

    def test_resolve_anchor_typed_accepts_programmatic_list(self) -> None:
        assert resolve_anchor_typed(["GLU179:A:hbond"]) == ["GLU179:A:hbond"]

    def test_plip_top_n_default_and_validation(self) -> None:
        assert DEFAULT_PLIP_TIER3_TOP_N == 100
        assert resolve_plip_tier3_top_n(None) == 100
        assert resolve_plip_tier3_top_n(0) == 0
        with pytest.raises(ValueError, match=">= 0"):
            resolve_plip_tier3_top_n(-1)


class TestCliParseTimeValidation:
    """The CLI must reject bad typed anchors while parsing - exit code 2."""

    @pytest.mark.parametrize(
        "spec",
        ["GLU179:A:foo", "XXX179:A:hbond", "GLU179:AB:hbond", "GLU179:hbond"],
    )
    def test_bad_anchor_typed_fails_at_parse_time(self, spec: str) -> None:
        result = CliRunner().invoke(
            screen_cli,
            [
                "--non-interactive",
                "--receptor",
                "missing.pdb",
                "--library",
                "missing.smi",
                "--anchor-mode",
                "typed",
                "--anchor-typed",
                spec,
            ],
        )
        assert result.exit_code == 2, result.output
        assert "--anchor-typed" in result.output
        # The failure happens before any file is touched: no screening directory.
        assert "screening_results.csv" not in result.output

    def test_typed_mode_without_anchors_fails_before_running(self, tmp_path: Path) -> None:
        """``--anchor-mode typed`` with no ``--anchor-typed`` is a usage error."""
        receptor = tmp_path / "rec.pdb"
        receptor.write_text(RECEPTOR_PDB, encoding="utf-8")
        library = tmp_path / "lib.smi"
        library.write_text("CCO Ethanol\n", encoding="utf-8")
        result = CliRunner().invoke(
            screen_cli,
            [
                "--non-interactive",
                "--receptor",
                str(receptor),
                "--library",
                str(library),
                "--anchor-mode",
                "typed",
            ],
        )
        assert result.exit_code != 0
        exc = result.exception
        assert isinstance(exc, ValueError), repr(exc)
        assert "requires at least one --anchor-typed" in str(exc)

    def test_help_lists_the_new_flags(self) -> None:
        result = CliRunner().invoke(screen_cli, ["--help"])
        assert result.exit_code == 0
        for flag in (
            "--anchor-mode",
            "--anchor-typed",
            "--enable-plip-tier3",
            "--no-plip-tier3",
            "--plip-tier3-top-n",
        ):
            assert flag in result.output, flag


# ---------------------------------------------------------------------------
# 2. contact != typed: the strictness proof on one identical pose
# ---------------------------------------------------------------------------


class TestContactVsTypedStrictness:
    def _pose_and_receptor(self, tmp_path: Path):
        receptor = tmp_path / "rec.pdb"
        receptor.write_text(RECEPTOR_PDB, encoding="utf-8")
        # First heavy atom 1 Å from GLU179's OE1: a perfect *contact*.
        pose = _pose_near((12.6, 10.5, 10.5))
        return receptor, pose

    def test_contact_counts_but_hbond_does_not(self, tmp_path: Path) -> None:
        receptor, pose = self._pose_and_receptor(tmp_path)
        assert evaluate_anchor_match(receptor, pose, ["GLU179:A"], mode="contact") == 1.0
        # No interaction evidence -> the semantic mode must not match.
        assert (
            evaluate_anchor_match(receptor, pose, ["GLU179:A"], mode="hbond", interactions=[])
            == 0.0
        )
        assert (
            evaluate_anchor_match(receptor, pose, ["GLU179:A"], mode="hbond", interactions=None)
            == 0.0
        )

    def test_typed_needs_the_declared_interaction_type(self, tmp_path: Path) -> None:
        receptor, pose = self._pose_and_receptor(tmp_path)
        # A hydrophobic contact exists, but the anchor asks for an hbond.
        hydrophobic_only = [Interaction(type="hydrophobic", residue="GLU179:A", distance=3.9)]
        assert (
            evaluate_anchor_match(
                receptor,
                pose,
                [],
                mode="typed",
                interactions=hydrophobic_only,
                typed_anchors=["GLU179:A:hbond"],
            )
            == 0.0
        )
        assert (
            evaluate_anchor_match(
                receptor,
                pose,
                [],
                mode="typed",
                interactions=hydrophobic_only,
                typed_anchors=["GLU179:A:hydrophobic"],
            )
            == 1.0
        )
        # Same residue, same pose - only the declared type changed.
        assert (
            evaluate_anchor_match(
                receptor,
                pose,
                [],
                mode="typed",
                interactions=hydrophobic_only,
                typed_anchors=["GLU179:A:any"],
            )
            == 1.0
        )

    def test_typed_any_is_stricter_than_bare_contact(self, tmp_path: Path) -> None:
        receptor, pose = self._pose_and_receptor(tmp_path)
        assert evaluate_anchor_match(receptor, pose, ["GLU179:A"]) == 1.0
        assert (
            evaluate_anchor_match(
                receptor, pose, [], mode="typed", interactions=[], typed_anchors=["GLU179:A:any"]
            )
            == 0.0
        )

    def test_hbond_on_the_wrong_residue_does_not_count(self, tmp_path: Path) -> None:
        receptor, pose = self._pose_and_receptor(tmp_path)
        wrong = [Interaction(type="hbond", residue="MET181:A", distance=2.8)]
        assert (
            evaluate_anchor_match(receptor, pose, ["GLU179:A"], mode="hbond", interactions=wrong)
            == 0.0
        )

    def test_typed_partial_match_reports_the_fraction(self, tmp_path: Path) -> None:
        receptor, pose = self._pose_and_receptor(tmp_path)
        interactions = [Interaction(type="hbond", residue="GLU179:A", distance=2.9)]
        ratio = evaluate_anchor_match(
            receptor,
            pose,
            [],
            mode="typed",
            interactions=interactions,
            typed_anchors=["GLU179:A:hbond", "MET181:A:any"],
        )
        assert ratio == 0.5

    def test_unknown_mode_fails_closed(self, tmp_path: Path) -> None:
        receptor, pose = self._pose_and_receptor(tmp_path)
        with pytest.raises(ValueError, match="anchor mode must be one of"):
            evaluate_anchor_match(receptor, pose, ["GLU179:A"], mode="typo")

    def test_typed_mode_without_typed_anchors_never_reports_a_vacuous_match(
        self, tmp_path: Path
    ) -> None:
        receptor, pose = self._pose_and_receptor(tmp_path)
        assert evaluate_anchor_match(receptor, pose, [], mode="typed", interactions=[]) == 0.0

    def test_contact_mode_is_unchanged_by_the_new_signature(self, tmp_path: Path) -> None:
        """P0 callers pass four positional args; the result must be identical."""
        receptor, pose = self._pose_and_receptor(tmp_path)
        assert evaluate_anchor_match(receptor, pose, ["GLU179:A"], 4.0) == 1.0
        # The 4th positional argument is still the contact cut-off: the pose atom
        # is ~0.93 Å from the residue, so a 0.5 Å cut-off cannot match it.
        assert evaluate_anchor_match(receptor, pose, ["GLU179:A"], 0.5) == 0.0


# ---------------------------------------------------------------------------
# 3. PLIP counters
# ---------------------------------------------------------------------------


class TestPlipCountSemantics:
    def test_all_four_counters(self) -> None:
        interactions = [
            Interaction(type="hbond", residue="GLU179:A", distance=2.9),
            Interaction(type="hbond", residue="MET181:A", distance=3.1),
            Interaction(type="hbond", residue="ALA100:B", distance=2.7),
            Interaction(type="hydrophobic", residue="MET181:A", distance=3.9),
            Interaction(type="pi_stacking", residue="PHE120:A", distance=4.2),
            Interaction(type="salt_bridge", residue="ARG8:A", distance=3.4),
            Interaction(type="halogen", residue="GLY10:A", distance=3.2),
        ]
        counts = count_plip_interactions(interactions, ["GLU179:A", "MET181:A"])
        assert counts["hbonds"] == 3
        assert counts["anchor_hbonds"] == 2  # only GLU179 + MET181 are anchors
        assert counts["hydrophobic"] == 1
        assert counts["pi_salt_bridge"] == 2  # pi + salt combined

    def test_builtin_spelling_is_normalised(self) -> None:
        interactions = [
            Interaction(type="pi_stacking", residue="PHE1:A"),
            Interaction(type="salt_bridge", residue="ASP2:A"),
            Interaction(type="halogen", residue="GLY3:A"),
        ]
        counts = count_plip_interactions(interactions, [])
        assert counts["pi_salt_bridge"] == 2

    def test_empty_interactions_are_all_zero(self) -> None:
        assert count_plip_interactions([], ["GLU179:A"]) == {
            "hbonds": 0,
            "anchor_hbonds": 0,
            "hydrophobic": 0,
            "pi_salt_bridge": 0,
        }


# ---------------------------------------------------------------------------
# 4. Tier-3 integration: PLIP failure degrades to contact, columns stay empty
# ---------------------------------------------------------------------------


class TestTier3PlipDegradation:
    def _run(
        self,
        tmp_path: Path,
        monkeypatch,
        *,
        disable: bool,
        anchor_mode: str = "contact",
        anchor_typed=None,
        top_n: int = 100,
    ):
        protein = tmp_path / "protein.pdb"
        protein.write_text(RECEPTOR_PDB, encoding="utf-8")
        if disable:
            monkeypatch.setenv("DOCKSTUDIO_NO_PLIP", "1")
            monkeypatch.setattr(sr, "plip_available", lambda: False)
        item, _lig = _tier2_item(tmp_path)
        runner = _bare_tier3_runner(
            tmp_path,
            protein,
            anchor_mode=anchor_mode,
            anchor_typed=anchor_typed or [],
            enable_plip_tier3=True,
            plip_tier3_top_n=top_n,
        )
        return runner._run_tier3([item], {})

    def test_degraded_plip_leaves_all_four_columns_empty(self, tmp_path: Path, monkeypatch) -> None:
        candidates = self._run(tmp_path, monkeypatch, disable=True)
        assert len(candidates) == 1
        cand = candidates[0]
        assert cand.plip_hbonds is None
        assert cand.plip_anchor_hbonds is None
        assert cand.plip_hydrophobic is None
        assert cand.plip_pi_salt_bridge is None
        assert any(a.startswith(PLIP_UNAVAILABLE) for a in cand.alerts), cand.alerts
        # CSV export must write empty cells, never the integer 0.
        csv_path = sr.export_screening_results_csv(
            candidates, tmp_path / "out" / "screening_results.csv"
        )
        import csv as _csv

        with open(csv_path, encoding="utf-8-sig", newline="") as fh:
            row = next(_csv.DictReader(fh))
        for column in (
            "PLIP_HBonds",
            "PLIP_Anchor_HBonds",
            "PLIP_Hydrophobic",
            "PLIP_Pi_SaltBridge",
        ):
            assert row[column] == "", (column, row[column])

    def test_typed_mode_without_plip_degrades_to_contact_and_says_so(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        candidates = self._run(
            tmp_path,
            monkeypatch,
            disable=True,
            anchor_mode="typed",
            anchor_typed=["GLU179:A:hbond"],
        )
        assert len(candidates) == 1
        cand = candidates[0]
        assert any(a.startswith(ANCHOR_MODE_DEGRADED) for a in cand.alerts), cand.alerts
        # The pose touches GLU179 within 1 Å, so the contact fallback matches.
        assert cand.anchor_match_ratio == 1.0
        # ... but it is explicitly NOT a typed verdict.
        assert any("不是 typed 语义" in a for a in cand.alerts)
        assert cand.plip_hbonds is None

    def test_unavailable_plip_with_hbond_mode_degrades_to_contact(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        candidates = self._run(tmp_path, monkeypatch, disable=True, anchor_mode="hbond")
        cand = candidates[0]
        assert cand.anchor_match_ratio == 1.0
        assert any(a.startswith(ANCHOR_MODE_DEGRADED) for a in cand.alerts)

    def test_plip_outside_top_n_does_not_run_but_records_why(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        candidates = self._run(
            tmp_path,
            monkeypatch,
            disable=False,
            anchor_mode="typed",
            anchor_typed=["GLU179:A:hbond"],
            top_n=0,
        )
        cand = candidates[0]
        assert cand.plip_hbonds is None
        # Not a PLIP failure: it was simply out of scope -> no PLIP_UNAVAILABLE.
        assert not any(a.startswith(PLIP_UNAVAILABLE) for a in cand.alerts)
        assert any(a.startswith(ANCHOR_MODE_DEGRADED) for a in cand.alerts), cand.alerts
        assert any("Top-N" in a for a in cand.alerts)

    def test_contact_mode_without_plip_has_no_degradation_alert(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Contact mode does not need PLIP; still no fake PLIP counts."""
        candidates = self._run(tmp_path, monkeypatch, disable=True)
        cand = candidates[0]
        assert not any(a.startswith(ANCHOR_MODE_DEGRADED) for a in cand.alerts)
        assert cand.plip_hbonds is None

    def test_real_plip_run_populates_the_four_columns(self, tmp_path: Path, monkeypatch) -> None:
        """When PLIP really runs, the columns are integers (measured 0 is allowed)."""
        if not plip_available():
            pytest.skip("PLIP not installed in this environment")
        candidates = self._run(tmp_path, monkeypatch, disable=False)
        cand = candidates[0]
        assert cand.alerts == [] or not any(
            a.startswith((PLIP_UNAVAILABLE, ANCHOR_MODE_DEGRADED)) for a in cand.alerts
        ), cand.alerts
        for value in (
            cand.plip_hbonds,
            cand.plip_anchor_hbonds,
            cand.plip_hydrophobic,
            cand.plip_pi_salt_bridge,
        ):
            assert isinstance(value, int)

    def test_disabled_flag_means_no_plip_pass_at_all(self, tmp_path: Path, monkeypatch) -> None:
        protein = tmp_path / "protein.pdb"
        protein.write_text(RECEPTOR_PDB, encoding="utf-8")
        item, _lig = _tier2_item(tmp_path)
        runner = _bare_tier3_runner(
            tmp_path, protein, enable_plip_tier3=False, plip_tier3_top_n=100
        )
        candidates = runner._run_tier3([item], {})
        assert candidates[0].plip_hbonds is None
        assert not any(a.startswith(PLIP_UNAVAILABLE) for a in candidates[0].alerts)


# ---------------------------------------------------------------------------
# 5. The analysis layer itself: PLIP absent -> builtin, never "plip"
# ---------------------------------------------------------------------------


class TestInteractionsDegradeHonestly:
    def test_no_plip_env_forces_builtin(self, tmp_path: Path, monkeypatch) -> None:
        protein = tmp_path / "protein.pdb"
        protein.write_text(RECEPTOR_PDB, encoding="utf-8")
        pose = tmp_path / "pose_1.sdf"
        pose.write_text(Chem.MolToMolBlock(_pose_near((12.6, 10.5, 10.5))), encoding="utf-8")
        monkeypatch.setenv("DOCKSTUDIO_NO_PLIP", "1")
        analysis = analyze_pose(protein, pose, tmp_path / "work", use_plip=True)
        assert analysis.source == "builtin"
        assert analysis.interactions is not None

    def test_interactions_only_skips_posecheck(self, tmp_path: Path, monkeypatch) -> None:
        protein = tmp_path / "protein.pdb"
        protein.write_text(RECEPTOR_PDB, encoding="utf-8")
        pose = tmp_path / "pose_1.sdf"
        pose.write_text(Chem.MolToMolBlock(_pose_near((12.6, 10.5, 10.5))), encoding="utf-8")
        monkeypatch.setenv("DOCKSTUDIO_NO_PLIP", "1")
        analysis = analyze_pose_interactions_only(protein, pose, tmp_path / "work")
        assert analysis.pose_check is None

    def test_plip_available_honours_the_disable_env(self, monkeypatch) -> None:
        monkeypatch.setenv("DOCKSTUDIO_NO_PLIP", "1")
        assert plip_available() is False


# ---------------------------------------------------------------------------
# 6. Config defaults / conf.txt self-documentation
# ---------------------------------------------------------------------------


class TestConfigAndConf:
    def test_defaults_are_plip_on_for_top_100(self) -> None:
        cfg = ScreeningConfig()
        assert cfg.enable_plip_tier3 is True
        assert cfg.plip_tier3_top_n == 100
        assert cfg.anchor_mode == "contact"
        assert cfg.anchor_typed == []

    def test_conf_txt_records_the_anchor_and_plip_policy(self, tmp_path: Path) -> None:
        runner = _bare_tier3_runner(
            tmp_path,
            tmp_path / "protein.pdb",
            anchor_mode="typed",
            anchor_typed=["GLU179:A:hbond"],
            enable_plip_tier3=True,
            plip_tier3_top_n=50,
        )
        text = runner._conf_text(
            box=Box(center=(0, 0, 0), size=(20, 20, 20)), seed_val=42, workers_val=4
        )
        lines = dict(line.split(" = ", 1) for line in text.splitlines() if " = " in line)
        assert lines["anchor_mode"] == "typed"
        assert lines["anchor_typed"] == "GLU179:A:hbond"
        assert lines["enable_plip_tier3"] == "1"
        assert lines["plip_tier3_top_n"] == "50"

    def test_old_checkpoint_rows_still_load_without_plip_fields(self) -> None:
        row = ScreeningCandidateRow.model_validate(
            {"rank": 1, "ligand_id": "old", "affinity_mean": -8.0}
        )
        assert row.plip_hbonds is None
        assert row.anchor_match_ratio == 1.0


# ---------------------------------------------------------------------------
# 7. The degraded-run row must not claim PAINS cleanliness loss
# ---------------------------------------------------------------------------


def test_plip_degradation_alerts_do_not_break_pains_clean() -> None:
    """PLIP/anchor diagnostics are operational, not structural warnings."""
    assert sr.pains_clean_from_alerts([f"{PLIP_UNAVAILABLE}: no plip"]) is True
    assert sr.pains_clean_from_alerts([f"{ANCHOR_MODE_DEGRADED}: fell back"]) is True
