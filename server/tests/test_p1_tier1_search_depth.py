"""P1-10 D: Tier-1 search depth - flag plumbing, Uni-Dock mapping, ``--tier1-fast``.

What this file pins down:

1. **Depth is a real config field, not two hard-coded ``4``s.**  The CPU worker
   pool and the GPU batch path used to construct ``DockParams(exhaustiveness=4)``
   independently; a single source of truth (``ScreeningConfig.tier1_exhaustiveness``
   -> ``ScreeningRunner._tier1_dock_params``) is what lets one flag move both.
2. **The Uni-Dock mapping is exhaustive and single-sourced.**  ``--search_mode``
   is ``fast`` for ``<= 4``, ``balance`` for ``5..16`` and ``detail`` above; both
   the single-ligand and batch command builders must agree for the same
   ``DockParams`` (they previously duplicated the ternary).
3. **``--tier1-fast`` is equivalent to the pre-P1 behaviour.**  The equivalence is
   asserted at the *behaviour* level (the exhaustiveness the engine actually
   receives), not only at the flag-parsing level: "fast" must reach the engine as
   4, exactly like the old hard-coded default.
4. **Precedence is stated, not accidental.**  ``--tier1-fast`` beats an explicit
   ``--tier1-exhaustiveness``; with neither given, the documented default applies.
5. **Tier 1 is the only thing that moves.**  Tier 2 keeps ``exhaustiveness=8``
   (the confirmation pass must not quietly get cheaper), and the delivered
   ``conf.txt`` records the Tier-1 depth separately from the Tier-3
   ``exhaustiveness`` that ``/verify`` re-docks with.

Measured context for the default (``docs/bench/2026-12-02-tier1-depth-results.json``,
500-molecule sample on the Tesla P4): ``exh=4`` -> ``fast``, ``exh=8`` ->
``balance`` costs ~3x the wall clock per molecule and shifts the ranking only
marginally, which is why the default stays 4 (the plan's "flip to 8, unless the
GPU measurement says otherwise" clause).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from dockstudio.cli.commands.screen import (
    TIER1_EXHAUSTIVENESS_DEFAULT,
    TIER1_EXHAUSTIVENESS_FAST,
    resolve_tier1_exhaustiveness,
    screen_cli,
)
from dockstudio.core import screen_runner as sr
from dockstudio.engines.base import BaseEngine, EngineManifest
from dockstudio.engines.unidock import (
    SEARCH_MODE_BALANCE_MAX_EXHAUSTIVENESS,
    SEARCH_MODE_FAST_MAX_EXHAUSTIVENESS,
    UniDockEngine,
    search_mode_for_exhaustiveness,
)
from dockstudio.models import Box, DockParams, DockResult, Pose, ScreeningConfig

RECEPTOR_PDBQT = (
    "ATOM      1  N   ASP A  25      16.000  25.000   4.000  1.00  0.00    -0.300 N\nTER\n"
)

_PDBQT_TEMPLATE = """\
MODEL {idx}
REMARK VINA RESULT: {affinity:.2f} 0.000 0.000
ENDMDL
"""


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class _DepthRecordingEngine(BaseEngine):
    """Engine that records the ``DockParams`` it was handed, per ligand id."""

    manifest = EngineManifest(
        name="depth_recorder",
        scoring_functions=["vina"],
        supports_batch_ligands=False,
    )

    def __init__(self, n_poses: int = 1) -> None:
        super().__init__()
        self.calls: list[tuple[str, int, int]] = []  # (ligand_id, exhaustiveness, num_modes)
        self.tier2_calls: list[tuple[str, int, int]] = []
        self._n_poses = n_poses

    def dock(
        self,
        receptor_pdbqt: Path,
        ligand_pdbqt: Path,
        box: Box,
        params: DockParams,
        work_dir: Path,
        flex_pdbqt: Path | None = None,
    ) -> DockResult:
        lig_id = ligand_pdbqt.parent.name
        self.calls.append((lig_id, params.exhaustiveness, params.num_modes))
        work_dir.mkdir(parents=True, exist_ok=True)
        text = "".join(
            _PDBQT_TEMPLATE.format(idx=i + 1, affinity=-9.0 + 0.1 * i) for i in range(self._n_poses)
        )
        (work_dir / "out.pdbqt").write_text(text, encoding="utf-8")
        poses = [Pose(index=i + 1, affinity=-9.0 + 0.1 * i) for i in range(self._n_poses)]
        return DockResult(
            engine=self.manifest.name,
            engine_version="test",
            params=params,
            box=box,
            poses=poses,
            run_dir=str(work_dir),
        )


class _BatchDepthRecordingEngine(_DepthRecordingEngine):
    """GPU-shaped engine: native ``dock_batch``, so Tier 1 uses the batch path."""

    manifest = EngineManifest(
        name="batch_depth_recorder",
        scoring_functions=["vina"],
        supports_batch_ligands=True,
    )

    def dock_batch(
        self,
        receptor_pdbqt: Path,
        batch,
        box: Box,
        params: DockParams,
        work_dir: Path,
        flex_pdbqt: Path | None = None,
        **kwargs,
    ):
        results = {}
        for lig_id, path in batch:
            results[lig_id] = self.dock(
                receptor_pdbqt, Path(path), box, params, Path(work_dir) / f"dock_{lig_id}"
            )
        return results


def _make_ligands(tmp_path: Path, ids: list[str]):
    ligands = {}
    for lig_id in ids:
        lig_dir = tmp_path / "lib" / lig_id
        lig_dir.mkdir(parents=True, exist_ok=True)
        pdbqt = lig_dir / "ligand.pdbqt"
        pdbqt.write_text(_PDBQT_TEMPLATE.format(idx=1, affinity=-8.0), encoding="utf-8")
        ligands[lig_id] = sr.PreparedLigand(
            id=lig_id,
            source="file",
            pdbqt_path=str(pdbqt),
            smiles="CCO",
            name=lig_id,
        )
    return ligands


def _make_runner(tmp_path: Path, engine, ligands, **cfg) -> sr.ScreeningRunner:
    rec = tmp_path / "receptor.pdbqt"
    rec.write_text(RECEPTOR_PDBQT, encoding="utf-8")
    options = {
        "enable_tiered_funnel": False,
        "box": Box(center=(0, 0, 0), size=(20, 20, 20)),
        "cpu": 2,
    }
    options.update(cfg)
    config = ScreeningConfig(**options)
    return sr.ScreeningRunner(
        config=config,
        receptor_pdbqt=rec,
        ligands=ligands,
        out_dir=tmp_path / "run",
        engine=engine,
        cpu_per_job=2,
    )


# ---------------------------------------------------------------------------
# 1. Uni-Dock search_mode mapping (single source of truth)
# ---------------------------------------------------------------------------


class TestUniDockSearchModeMapping:
    @pytest.mark.parametrize(
        ("exhaustiveness", "expected"),
        [
            (1, "fast"),
            (4, "fast"),  # P1-10 default / --tier1-fast
            (5, "balance"),  # one step above the fast boundary already doubles
            (8, "balance"),  # Tier-2 depth
            (16, "balance"),
            (17, "detail"),
            (64, "detail"),
        ],
    )
    def test_mapping_boundaries_are_inclusive(self, exhaustiveness: int, expected: str) -> None:
        assert search_mode_for_exhaustiveness(exhaustiveness) == expected

    def test_boundary_constants_match_the_documented_bands(self) -> None:
        assert SEARCH_MODE_FAST_MAX_EXHAUSTIVENESS == 4
        assert SEARCH_MODE_BALANCE_MAX_EXHAUSTIVENESS == 16

    def test_single_and_batch_cmd_agree_for_every_depth(self) -> None:
        """The two builders used to duplicate the ternary; they must not diverge."""
        engine = UniDockEngine()
        box = Box(center=(1.0, 2.0, 3.0), size=(20.0, 20.0, 20.0))
        for depth in (1, 4, 5, 8, 16, 17, 32):
            params = DockParams(exhaustiveness=depth, num_modes=1, scoring="vina", seed=42)
            single = engine._build_cmd("unidock", box, params, "r", "l", "o")
            batch = engine._build_batch_cmd(
                binary="unidock",
                box=box,
                params=params,
                receptor_path="r",
                ligand_index_path="i",
                out_dir_path="o",
            )
            mode_single = single[single.index("--search_mode") + 1]
            mode_batch = batch[batch.index("--search_mode") + 1]
            assert mode_single == mode_batch == search_mode_for_exhaustiveness(depth)


# ---------------------------------------------------------------------------
# 2. Config field + runner plumbing
# ---------------------------------------------------------------------------


class TestTier1DepthConfig:
    def test_default_is_the_historical_fast_pass(self) -> None:
        assert ScreeningConfig().tier1_exhaustiveness == 4
        assert TIER1_EXHAUSTIVENESS_FAST == 4

    def test_field_rejects_out_of_range_values(self) -> None:
        # Explicit validation error, not a blind ``Exception``: a bare except
        # would also pass on a typo inside the constructor.
        with pytest.raises(ValidationError):
            ScreeningConfig(tier1_exhaustiveness=0)
        with pytest.raises(ValidationError):
            ScreeningConfig(tier1_exhaustiveness=65)

    def test_runner_builds_params_from_config(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path, _DepthRecordingEngine(), {})
        assert runner._tier1_dock_params().exhaustiveness == 4
        runner.config.tier1_exhaustiveness = 8
        params = runner._tier1_dock_params()
        assert params.exhaustiveness == 8
        # Tier 1 only needs the best pose; asking for 9 would waste the pass.
        assert params.num_modes == 1
        assert params.scoring == "vina"
        assert params.seed == runner.config.tier1_seed
        assert 1 <= params.seed <= 2**31 - 1

    def test_worker_pool_passes_the_configured_depth_to_the_engine(self, tmp_path: Path) -> None:
        ligands = _make_ligands(tmp_path, ["L1", "L2"])
        engine = _DepthRecordingEngine()
        runner = _make_runner(tmp_path, engine, ligands, tier1_exhaustiveness=8)
        runner._run_tier1({})
        assert engine.calls, "tier 1 must have docked the pending ligands"
        assert {exh for _, exh, _ in engine.calls} == {8}
        assert {modes for _, _, modes in engine.calls} == {1}

    def test_batch_path_passes_the_configured_depth_to_the_engine(self, tmp_path: Path) -> None:
        ligands = _make_ligands(tmp_path, ["L1", "L2"])
        engine = _BatchDepthRecordingEngine()
        runner = _make_runner(tmp_path, engine, ligands, tier1_exhaustiveness=8)
        assert runner._use_native_batch() is True
        runner._run_tier1({})
        assert {exh for _, exh, _ in engine.calls} == {8}

    def test_tier2_depth_is_independent_of_tier1(self, tmp_path: Path) -> None:
        """Cheapening Tier 1 must never cheapen the confirmation pass."""
        ligands = _make_ligands(tmp_path, ["L1"])
        engine = _DepthRecordingEngine(n_poses=9)
        runner = _make_runner(
            tmp_path,
            engine,
            ligands,
            tier1_exhaustiveness=4,
            enable_tiered_funnel=True,
            tier1_keep_ratio=1.0,
            tier1_affinity_ratio=0.0,
            tier1_max_candidates=10,
        )
        engine.calls.clear()
        runner._run_tier1({})
        assert {exh for _, exh, _ in engine.calls} == {4}
        # Tier 2 re-docks the tier-1 passer at its own depth, regardless of 4.
        tier1_rows = [
            {
                "ligand": ligands["L1"],
                "affinity": -8.0,
                "sile": 1.0,
                "le": 0.3,
                "lle": 4.0,
                "run_dir": "/tmp/tier1",
            }
        ]
        engine.calls.clear()
        runner._run_tier2(tier1_rows, {})
        assert {exh for _, exh, _ in engine.calls} == {8}

    def test_missing_attribute_falls_back_to_four_not_none(self, tmp_path: Path) -> None:
        """A pre-P1 config object (no such field) must still dock at 4."""
        runner = _make_runner(tmp_path, _DepthRecordingEngine(), {})
        del runner.config.__dict__["tier1_exhaustiveness"]
        assert runner._tier1_exhaustiveness() == 4


# ---------------------------------------------------------------------------
# 3. ``--tier1-fast`` equivalence with the pre-P1 behaviour
# ---------------------------------------------------------------------------


class TestTier1FastEquivalence:
    def test_fast_flag_is_the_old_hard_coded_value(self, tmp_path: Path) -> None:
        """Behavioural equivalence: the engine sees the same depth as P0."""
        ligands = _make_ligands(tmp_path, ["L1", "L2", "L3"])
        engine = _DepthRecordingEngine()
        runner = _make_runner(tmp_path, engine, ligands, tier1_exhaustiveness=4)
        runner._run_tier1({})
        assert {exh for _, exh, _ in engine.calls} == {TIER1_EXHAUSTIVENESS_FAST}

    def test_resolver_precedence_and_defaults(self) -> None:
        assert resolve_tier1_exhaustiveness(None, fast=False) == 4
        assert resolve_tier1_exhaustiveness(None, fast=True) == 4
        assert resolve_tier1_exhaustiveness(12, fast=False) == 12
        # The alias wins over an explicit depth: "fast" must always mean cheap.
        assert resolve_tier1_exhaustiveness(12, fast=True) == 4
        assert TIER1_EXHAUSTIVENESS_DEFAULT == 4

    def test_cli_default_equals_the_config_default(self) -> None:
        """One number, two doors: the same package must not mean two defaults."""
        assert TIER1_EXHAUSTIVENESS_DEFAULT == ScreeningConfig().tier1_exhaustiveness
        assert resolve_tier1_exhaustiveness(None) == ScreeningConfig().tier1_exhaustiveness

    def test_resolver_fails_closed_outside_the_legal_range(self) -> None:
        for bad in (0, 65, -3):
            with pytest.raises(ValueError):
                resolve_tier1_exhaustiveness(bad, fast=False)


# ---------------------------------------------------------------------------
# 4. CLI surface: flags exist, are forwarded, and reach the runner
# ---------------------------------------------------------------------------


class TestCliSurface:
    def _cli_params(self) -> dict:
        return {p.name: p for p in screen_cli.params}

    def test_both_flags_are_declared(self) -> None:
        params = self._cli_params()
        assert "tier1_exhaustiveness" in params
        assert "tier1_fast" in params
        assert params["tier1_fast"].is_flag is True
        # "not supplied" must stay distinguishable from an explicit 4.
        assert params["tier1_exhaustiveness"].default is None
        assert params["tier1_exhaustiveness"].type.min == 1
        assert params["tier1_exhaustiveness"].type.max == 64

    def test_headless_forwarder_receives_both_flags(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from click.testing import CliRunner

        from dockstudio.cli.commands import screen as screen_mod

        captured: dict = {}

        def fake_headless(**kwargs):
            captured.update(kwargs)
            return 0

        monkeypatch.setattr(screen_mod, "run_screen_headless", fake_headless)
        receptor = tmp_path / "rec.pdb"
        receptor.write_text(
            "ATOM      1  N   ASP A  25      16.000  25.000   4.000  1.00  0.00           N\n",
            encoding="utf-8",
        )
        library = tmp_path / "lib.smi"
        library.write_text("CC(=O)Oc1ccccc1C(=O)O Aspirin\n", encoding="utf-8")

        result = CliRunner().invoke(
            screen_cli,
            [
                "--non-interactive",
                "--receptor",
                str(receptor),
                "--library",
                str(library),
                "--tier1-exhaustiveness",
                "12",
                "--tier1-fast",
            ],
        )
        assert result.exit_code == 0, result.output
        assert captured["tier1_exhaustiveness"] == 12
        assert captured["tier1_fast"] is True

    def test_headless_omitting_the_flag_keeps_none(self, monkeypatch, tmp_path: Path) -> None:
        """``None`` means "not supplied" so the resolver owns the default."""
        from click.testing import CliRunner

        from dockstudio.cli.commands import screen as screen_mod

        captured: dict = {}
        monkeypatch.setattr(
            screen_mod, "run_screen_headless", lambda **kw: captured.update(kw) or 0
        )
        receptor = tmp_path / "rec.pdb"
        receptor.write_text(
            "ATOM      1  N   ASP A  25      16.000  25.000   4.000  1.00  0.00           N\n",
            encoding="utf-8",
        )
        library = tmp_path / "lib.smi"
        library.write_text("CC(=O)Oc1ccccc1C(=O)O Aspirin\n", encoding="utf-8")
        result = CliRunner().invoke(
            screen_cli,
            ["--non-interactive", "--receptor", str(receptor), "--library", str(library)],
        )
        assert result.exit_code == 0, result.output
        assert captured["tier1_exhaustiveness"] is None
        assert captured["tier1_fast"] is False


# ---------------------------------------------------------------------------
# 5. The delivered run records its own depth
# ---------------------------------------------------------------------------


class TestConfAuditLine:
    def test_conf_txt_states_the_tier1_depth(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path, _DepthRecordingEngine(), {}, tier1_exhaustiveness=8)
        text = runner._conf_text(
            box=Box(center=(0, 0, 0), size=(20, 20, 20)), seed_val=42, workers_val=2
        )
        assert "tier1_exhaustiveness = 8" in text
        # The Tier-3 ``exhaustiveness`` /verify re-docks with must stay 8/9/3.0:
        # overwriting it with the Tier-1 depth would silently change T2 evidence.
        assert "exhaustiveness = 8\n" in text
        assert "num_modes = 9\n" in text

        from dockstudio.cli.commands.verify import parse_conf_file

        conf = tmp_path / "conf.txt"
        conf.write_text(text, encoding="utf-8")
        parsed = parse_conf_file(conf)
        assert parsed.exhaustiveness == 8
        assert parsed.raw_dict["tier1_exhaustiveness"] == "8"

    def test_conf_txt_default_still_reproduces_p0(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path, _DepthRecordingEngine(), {})
        text = runner._conf_text(
            box=Box(center=(0, 0, 0), size=(20, 20, 20)), seed_val=42, workers_val=2
        )
        assert "tier1_exhaustiveness = 4" in text

    def test_illegal_programmatic_depth_is_clamped_not_forwarded(self, tmp_path: Path) -> None:
        runner = _make_runner(tmp_path, _DepthRecordingEngine(), {})
        runner.config.tier1_exhaustiveness = 0  # bypasses pydantic validation
        assert runner._tier1_exhaustiveness() == 1
        runner.config.tier1_exhaustiveness = 999
        assert runner._tier1_exhaustiveness() == 64
