"""Regression tests for OS CSPRNG default seeding across DockStudio."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from dockstudio.analysis import orthogonal_refine, scoring_rigor
from dockstudio.cli import _build_parser
from dockstudio.cli.commands.verify import ConfParams, DeliveryPackage, _verify_t2
from dockstudio.core import screen_runner as sr
from dockstudio.core.active_learning import (
    BootstrapRidgeSurrogate,
    maxmin_diversity_select,
    run_active_learning_screen,
)
from dockstudio.core.ensemble_screen import run_ensemble_screen
from dockstudio.engines.base import BaseEngine, EngineManifest
from dockstudio.mcp_server import MCP_TOOLS, _build_al_screen_argv, _build_ensemble_screen_argv
from dockstudio.models import Box, DockParams, DockResult, Pose, PreparedLigand, ScreeningConfig
from dockstudio.prep import tcm
from dockstudio.seeds import (
    CSPRNG_SOURCE,
    SEED_MAX,
    SEED_MIN,
    derive_tier2_seeds,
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


def test_derive_tier2_seeds_csprng_and_overflow_safe() -> None:
    d1 = derive_tier2_seeds(1000, explicit=False)
    d2 = derive_tier2_seeds(1000, explicit=False)
    assert d1[0] == 1000 and d2[0] == 1000
    assert len(d1) == 3 and len(set(d1)) == 3
    assert len(d2) == 3 and len(set(d2)) == 3
    assert all(_in_seed_range(s) for s in d1 + d2)
    assert d1 != d2

    exp = derive_tier2_seeds(42, explicit=True)
    assert exp == [42, 1066, 2090]

    near_max = derive_tier2_seeds(SEED_MAX, explicit=True)
    assert len(near_max) == 3 and len(set(near_max)) == 3
    assert all(_in_seed_range(s) for s in near_max)
    assert near_max == [SEED_MAX, SEED_MAX - 1024, SEED_MAX - 2048]


def test_active_learning_helpers_default_to_csprng() -> None:
    s1 = BootstrapRidgeSurrogate()
    s2 = BootstrapRidgeSurrogate(seed=None)
    s3 = BootstrapRidgeSurrogate(seed=42)
    assert s1.seed is not None and _in_seed_range(s1.seed)
    assert s2.seed is not None and _in_seed_range(s2.seed)
    assert s1.seed != s2.seed
    assert s3.seed == 42

    rng = np.random.default_rng(0)
    bits = (rng.random((60, 128)) < 0.1).astype(np.float32)
    sel_default = maxmin_diversity_select(bits, 8)
    assert len(sel_default) == 8 and len(set(sel_default)) == 8
    sel_a = maxmin_diversity_select(bits, 8, seed=42)
    sel_b = maxmin_diversity_select(bits, 8, seed=42)
    assert sel_a == sel_b


def test_cli_parsers_and_mcp_schemas_default_to_csprng() -> None:
    parser = _build_parser()
    al_args = parser.parse_args(
        ["al-screen", "-r", "rec.pdb", "-l", "lib.smi", "--box-center", "0,0,0"]
    )
    assert al_args.seed is None
    al_explicit = parser.parse_args(
        ["al-screen", "-r", "rec.pdb", "-l", "lib.smi", "--box-center", "0,0,0", "--seed", "123"]
    )
    assert al_explicit.seed == 123

    ens_args = parser.parse_args(
        [
            "ensemble-screen",
            "-r",
            "a=a.pdb",
            "-r",
            "b=b.pdb",
            "-l",
            "lib.smi",
            "--box-center",
            "0,0,0",
        ]
    )
    assert ens_args.seed is None
    ens_explicit = parser.parse_args(
        [
            "ensemble-screen",
            "-r",
            "a=a.pdb",
            "-r",
            "b=b.pdb",
            "-l",
            "lib.smi",
            "--box-center",
            "0,0,0",
            "--seed",
            "123",
        ]
    )
    assert ens_explicit.seed == 123

    for tool_name in (
        "dockstudio_dock",
        "dockstudio_al_screen",
        "dockstudio_al_screen_start",
        "dockstudio_ensemble_screen",
        "dockstudio_ensemble_screen_start",
    ):
        tool = next(t for t in MCP_TOOLS if t["name"] == tool_name)
        seed_prop = tool["inputSchema"]["properties"]["seed"]
        assert "default" not in seed_prop, f"{tool_name} must not hardcode seed default"

    al_argv = _build_al_screen_argv(
        {"receptor_path": "r.pdb", "library_path": "l.smi", "box_center": "0,0,0", "out_dir": "o"}
    )
    assert "--seed" not in al_argv
    ens_argv = _build_ensemble_screen_argv(
        {
            "receptors": ["a=a.pdb", "b=b.pdb"],
            "library_path": "l.smi",
            "box_center": "0,0,0",
            "out_dir": "o",
        }
    )
    assert "--seed" not in ens_argv


def test_al_screen_and_resume_use_csprng_and_persist_seed(tmp_path: Path) -> None:
    rec = tmp_path / "receptor.pdbqt"
    rec.write_text(
        "ATOM      1  N   ASP A  25      16.000  25.000   4.000  1.00  0.00    -0.300 N\nTER\n",
        encoding="utf-8",
    )
    smi = tmp_path / "lib.smi"
    smi.write_text(
        "CCO ethanol\nc1ccccc1 benzene\nCCN ethylamine\nCC(=O)O acetic\n",
        encoding="utf-8",
    )
    box = Box(center=(16.0, 25.0, 4.0), size=(20.0, 20.0, 20.0))

    eng1 = _MockSeedRecordingEngine()
    out1 = tmp_path / "al1"
    m1 = run_active_learning_screen(
        receptor_pdbqt=rec,
        protein_pdb=None,
        receptor_id="rec",
        library_path=smi,
        box=box,
        out_dir=out1,
        engine=eng1,
        init_batch_size=2,
        batch_per_round=1,
        max_rounds=0,
        tcm_mode=False,
        posecheck_gate="warn",
        plateau_patience=0,
    )
    eng2 = _MockSeedRecordingEngine()
    out2 = tmp_path / "al2"
    m2 = run_active_learning_screen(
        receptor_pdbqt=rec,
        protein_pdb=None,
        receptor_id="rec",
        library_path=smi,
        box=box,
        out_dir=out2,
        engine=eng2,
        init_batch_size=2,
        batch_per_round=1,
        max_rounds=0,
        tcm_mode=False,
        posecheck_gate="warn",
        plateau_patience=0,
    )
    assert _in_seed_range(m1["seed"]) and _in_seed_range(m2["seed"])
    assert m1["seed"] != m2["seed"]
    assert all(s == m1["seed"] for s in eng1.recorded_seeds)
    assert all(s == m2["seed"] for s in eng2.recorded_seeds)

    ckpt_lines = (out1 / "al_checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
    assert ckpt_lines and json.loads(ckpt_lines[0])["seed"] == m1["seed"]

    # Resuming without explicit seed must inherit checkpoint seed
    eng_res = _MockSeedRecordingEngine()
    m_res = run_active_learning_screen(
        receptor_pdbqt=rec,
        protein_pdb=None,
        receptor_id="rec",
        library_path=smi,
        box=box,
        out_dir=out1,
        engine=eng_res,
        init_batch_size=2,
        batch_per_round=1,
        max_rounds=1,
        tcm_mode=False,
        posecheck_gate="warn",
        plateau_patience=0,
        resume=True,
    )
    assert m_res["seed"] == m1["seed"]
    assert eng_res.recorded_seeds and all(s == m1["seed"] for s in eng_res.recorded_seeds)


def test_ensemble_screen_defaults_to_csprng(tmp_path: Path) -> None:
    fixtures_dir = Path(__file__).resolve().parent / "fixtures"
    src_pdb = fixtures_dir / "1HSG.pdb"
    smi = tmp_path / "lib.smi"
    smi.write_text("CCO ethanol\nc1ccccc1 benzene\n", encoding="utf-8")
    box = Box(center=(16.0, 25.0, 4.0), size=(20.0, 20.0, 20.0))

    eng1 = _MockSeedRecordingEngine()
    m1 = run_ensemble_screen(
        receptors=[("a", src_pdb), ("b", src_pdb)],
        library_path=smi,
        ref_box=box,
        out_dir=tmp_path / "ens1",
        engine=eng1,
        align_receptors=False,
        tcm_mode=False,
        posecheck_gate="warn",
    )
    eng2 = _MockSeedRecordingEngine()
    m2 = run_ensemble_screen(
        receptors=[("a", src_pdb), ("b", src_pdb)],
        library_path=smi,
        ref_box=box,
        out_dir=tmp_path / "ens2",
        engine=eng2,
        align_receptors=False,
        tcm_mode=False,
        posecheck_gate="warn",
    )
    assert _in_seed_range(m1["seed"]) and _in_seed_range(m2["seed"])
    assert m1["seed"] != m2["seed"]
    assert eng1.recorded_seeds and all(s == m1["seed"] for s in eng1.recorded_seeds)
    assert eng2.recorded_seeds and all(s == m2["seed"] for s in eng2.recorded_seeds)


def test_relax_pose_in_pocket_forwards_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert mol is not None
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    sdf_path = tmp_path / "pose.sdf"
    sdf_path.write_text(Chem.MolToMolBlock(mol), encoding="utf-8")
    rec_path = tmp_path / "rec.pdb"
    rec_path.write_text(
        "ATOM      1  N   ASP A  25      10.000  10.000  10.000  1.00  0.00           N\nEND\n",
        encoding="utf-8",
    )

    seen_seeds: list[int | None] = []
    orig_fn = orthogonal_refine._search_conformational_global_minimum

    def _spy(m: Chem.Mol, use_mmff: bool, seed: int | None = None) -> float | None:
        seen_seeds.append(seed)
        return orig_fn(m, use_mmff, seed=seed)

    monkeypatch.setattr(orthogonal_refine, "_search_conformational_global_minimum", _spy)

    orthogonal_refine.relax_pose_in_pocket(
        ligand_id="L1",
        ligand_name="ethanol",
        pose_sdf_path=sdf_path,
        receptor_path=rec_path,
        out_pose_sdf=tmp_path / "rel_default.sdf",
        backend="rdkit",
        max_steps=5,
    )
    orthogonal_refine.relax_pose_in_pocket(
        ligand_id="L1",
        ligand_name="ethanol",
        pose_sdf_path=sdf_path,
        receptor_path=rec_path,
        out_pose_sdf=tmp_path / "rel_explicit.sdf",
        backend="rdkit",
        max_steps=5,
        seed=77,
    )
    assert seen_seeds == [None, 77]
