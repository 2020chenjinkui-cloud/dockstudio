"""Regression tests for OS CSPRNG default seeding across DockStudio."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from rdkit import Chem

from dockstudio.analysis import scoring_rigor
from dockstudio.cli.commands.verify import ConfParams, DeliveryPackage, _verify_t2
from dockstudio.core import screen_runner as sr
from dockstudio.engines.base import BaseEngine, EngineManifest
from dockstudio.models import Box, DockParams, DockResult, Pose, PreparedLigand, ScreeningConfig
from dockstudio.prep import tcm
from dockstudio.seeds import (
    CSPRNG_SOURCE,
    SEED_MAX,
    SEED_MIN,
    generate_seed,
    generate_seeds,
    parse_seeds_spec,
)


def _in_seed_range(seed: int) -> bool:
    return isinstance(seed, int) and not isinstance(seed, bool) and SEED_MIN <= seed <= SEED_MAX


class _MockSeedRecordingEngine(BaseEngine):
    manifest = EngineManifest(
        name="mock_seed_recorder",
        scoring_functions=["vina"],
        supports_batch_ligands=False,
    )

    def __init__(self) -> None:
        super().__init__()
        self.recorded_seeds: list[int | None] = []

    def dock(
        self,
        receptor_pdbqt: Path,
        ligand_pdbqt: Path,
        box: Box,
        params: DockParams,
        work_dir: Path,
        flex_pdbqt: Path | None = None,
    ) -> DockResult:
        self.recorded_seeds.append(params.seed)
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "out.pdbqt").write_text(
            "MODEL 1\nREMARK VINA RESULT: -7.50 0.000 0.000\nENDMDL\n",
            encoding="utf-8",
        )
        return DockResult(
            engine=self.manifest.name,
            engine_version="test",
            params=params,
            box=box,
            poses=[Pose(index=1, affinity=-7.5)],
            run_dir=str(work_dir),
        )


def test_csprng_seed_helpers_and_parse_spec() -> None:
    assert CSPRNG_SOURCE == "os_csprng:python.secrets"
    s1 = generate_seed()
    assert _in_seed_range(s1)

    batch1 = generate_seeds(5)
    batch2 = generate_seeds(5)
    assert len(batch1) == 5 and len(set(batch1)) == 5
    assert len(batch2) == 5 and len(set(batch2)) == 5
    assert all(_in_seed_range(s) for s in batch1 + batch2)
    assert batch1 != batch2

    excluded = {batch1[0], batch1[1]}
    batch_excl = generate_seeds(3, exclude=excluded)
    assert len(batch_excl) == 3 and len(set(batch_excl)) == 3
    assert not (set(batch_excl) & excluded)

    for blank_spec in (None, "", "   ", "auto", " AUTO "):
        parsed = parse_seeds_spec(blank_spec, default_count=3)
        assert len(parsed) == 3 and len(set(parsed)) == 3
        assert all(_in_seed_range(s) for s in parsed)

    assert parse_seeds_spec("42, 1024, 2026") == [42, 1024, 2026]
    with pytest.raises(ValueError):
        parse_seeds_spec("abc,def")
    with pytest.raises(ValueError):
        generate_seeds(0)


def test_dock_params_defaults_and_null_to_csprng() -> None:
    p1 = DockParams()
    p2 = DockParams(seed=None)
    p3 = DockParams(seed=42)
    assert p1.seed is not None and _in_seed_range(p1.seed)
    assert p2.seed is not None and _in_seed_range(p2.seed)
    assert p1.seed != p2.seed
    assert p3.seed == 42


def test_screening_config_defaults_to_csprng() -> None:
    c1 = ScreeningConfig()
    c2 = ScreeningConfig()
    assert _in_seed_range(c1.tier1_seed)
    assert _in_seed_range(c2.tier1_seed)
    assert len(c1.tier2_seeds) == 3 and len(set(c1.tier2_seeds)) == 3
    assert len(c2.tier2_seeds) == 3 and len(set(c2.tier2_seeds)) == 3
    assert all(_in_seed_range(s) for s in c1.tier2_seeds + c2.tier2_seeds)
    assert c1.tier1_seed != c2.tier1_seed
    assert c1.tier2_seeds != c2.tier2_seeds


def test_screen_runner_uses_csprng_seeds_and_records_conf(tmp_path: Path) -> None:
    rec = tmp_path / "receptor.pdbqt"
    rec.write_text(
        "ATOM      1  N   ASP A  25      16.000  25.000   4.000  1.00  0.00    -0.300 N\nTER\n",
        encoding="utf-8",
    )
    lig_pdbqt = tmp_path / "lig1.pdbqt"
    lig_pdbqt.write_text(
        "ATOM      1  C   LIG A   1      16.000  25.000   4.000  1.00  0.00     0.000 C\n",
        encoding="utf-8",
    )
    ligands = {
        "L1": PreparedLigand(
            id="L1",
            source="file",
            pdbqt_path=str(lig_pdbqt),
            smiles="C",
            name="L1",
        )
    }
    engine = _MockSeedRecordingEngine()
    cfg = ScreeningConfig(
        enable_tiered_funnel=True,
        box=Box(center=(16.0, 25.0, 4.0), size=(20.0, 20.0, 20.0)),
        cpu=2,
    )
    out_dir = tmp_path / "run"
    runner = sr.ScreeningRunner(
        config=cfg,
        receptor_pdbqt=rec,
        ligands=ligands,
        out_dir=out_dir,
        engine=engine,
        cpu_per_job=1,
    )
    assert runner._tier1_dock_params().seed == cfg.tier1_seed

    runner._run_tier2(
        [
            {
                "ligand": ligands["L1"],
                "ligand_id": "L1",
                "affinity": -7.5,
                "sile": 3.0,
                "le": 1.0,
                "lle": 5.0,
            }
        ],
        {},
    )
    assert engine.recorded_seeds == cfg.tier2_seeds

    runner._finalize_report(1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, [])
    conf_text = (out_dir / "conf.txt").read_text(encoding="utf-8")
    m = re.search(r"^seed = (\d+)$", conf_text, re.MULTILINE)
    assert m is not None and int(m.group(1)) == cfg.tier2_seeds[0]


def test_verify_t2_draws_distinct_csprng_seeds(tmp_path: Path) -> None:
    class _MultiSeedRecorder:
        def __init__(self) -> None:
            self.seeds: list[int] = []

        def dock_multi_seed(self, seed: int) -> list[dict[str, object]]:
            self.seeds.append(seed)
            return [{"id": f"M{i}", "affinity": -8.0} for i in range(10)]

    rec = _MultiSeedRecorder()
    pkg = DeliveryPackage(tmp_path)
    conf = ConfParams(center=(0.0, 0.0, 0.0), size=(20.0, 20.0, 20.0), seed=12345)
    res = _verify_t2(pkg, conf, [], {"engine": rec})
    assert res.passed is True
    assert len(rec.seeds) == 3
    assert rec.seeds[0] == 12345
    assert len(set(rec.seeds)) == 3
    assert all(_in_seed_range(s) for s in rec.seeds)


def test_rdkit_conformer_and_strain_accept_default_csprng_and_explicit_seed() -> None:
    mol = Chem.MolFromSmiles("CCO")
    assert mol is not None

    mol_default, e_default = tcm.generate_conformers_and_min_energy(mol, num_confs=3)
    mol_explicit, e_explicit = tcm.generate_conformers_and_min_energy(mol, num_confs=3, seed=42)
    assert mol_default.GetNumConformers() >= 1 and isinstance(e_default, float)
    assert mol_explicit.GetNumConformers() >= 1 and isinstance(e_explicit, float)

    mol_h = Chem.AddHs(mol)
    g_default = scoring_rigor._search_conformational_global_minimum(mol_h, use_mmff=True)
    g_explicit = scoring_rigor._search_conformational_global_minimum(mol_h, use_mmff=True, seed=42)
    assert isinstance(g_default, float) and isinstance(g_explicit, float)
