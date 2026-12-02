"""P0b-6 integration regressions: routing, restore, gate and persistence.

These exercise ``ScreeningRunner``'s macrocycle wiring with stub engines (no
binary needed) plus the real MKK4 macrocycle pose where it is available.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from dockstudio.core.screen_runner import ScreeningRunner
from dockstudio.engines.base import EngineManifest
from dockstudio.models import (
    Box,
    DockParams,
    DockResult,
    Pose,
    PreparedLigand,
    ScreeningConfig,
)
from dockstudio.prep.macrocycle import (
    MACROCYCLE_MIN_RING_SIZE,
    pdbqt_has_glue_atoms,
    reconstruct_pose_from_pdbqt,
    restore_with_template_connectivity,
    write_pdbqt_for_mode,
)

MKK4_MACROCYCLE_RUN = Path(
    "/Users/kui/Documents/虚拟筛选/mkk4/results/mkk4_8yp5_nblv1005_macrocycles_20261129"
)
VIRGINIAMYCIN_SMILES = (
    "CC1=C\\[C@@H](O)CC(=O)Cc2nc(co2)C(=O)N2CCC=C2C(=O)O[C@H](C(C)C)[C@H](C)/C=C/C(=O)NC\\C=C\\1"
)

#: A minimal G0-free PDBQT body (routing only looks at the atom-type column).
_CLEAN_PDBQT = """MODEL 1
REMARK VINA RESULT:    -7.000      0.000      0.000
ROOT
ATOM      1  C   UNL     1       0.000   0.000   0.000  1.00  0.00    +0.000 C
ENDROOT
TORSDOF 0
ENDMDL
"""


class _StubEngine:
    """Records which ligands it was asked to dock (no subprocess)."""

    def __init__(self, name: str, *, batch: bool = False) -> None:
        self.manifest = EngineManifest(name=name, supports_batch_ligands=batch)
        self.docked: list[str] = []
        self.batches: list[list[str]] = []

    def _result(self, params: DockParams, box: Box, run_dir: Path) -> DockResult:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "out.pdbqt").write_text(_CLEAN_PDBQT, encoding="utf-8")
        return DockResult(
            engine=self.manifest.name,
            engine_version="stub",
            params=params,
            box=box,
            poses=[Pose(index=1, affinity=-7.0)],
            log="",
            run_dir=str(run_dir),
        )

    def dock(self, receptor, ligand, box, params, work_dir, flex_pdbqt=None) -> DockResult:
        # Ligand files are all named ligand.pdbqt; the parent dir is the ligand id.
        self.docked.append(Path(ligand).parent.name)
        return self._result(params, box, Path(work_dir))

    def dock_batch(self, receptor, batch, box, params, work_dir, **kwargs):
        ids = [str(item[0]) for item in batch]
        self.batches.append(ids)
        results = {}
        for lig_id, _ in batch:
            results[lig_id] = self._result(params, box, Path(work_dir) / f"dock_{lig_id}")
        return results


def _ligand(tmp_path: Path, ligand_id: str, smiles: str, pdbqt_text: str) -> PreparedLigand:
    lig_dir = tmp_path / ligand_id
    lig_dir.mkdir(parents=True, exist_ok=True)
    pdbqt = lig_dir / "ligand.pdbqt"
    pdbqt.write_text(pdbqt_text, encoding="utf-8")
    return PreparedLigand(
        id=ligand_id,
        source="smiles",
        pdbqt_path=str(pdbqt),
        smiles=smiles,
    )


def _runner(tmp_path: Path, mode: str, primary: _StubEngine) -> ScreeningRunner:
    runner = ScreeningRunner(
        config=ScreeningConfig(macrocycle_mode=mode),
        receptor_pdbqt=tmp_path / "receptor.pdbqt",
        out_dir=tmp_path / "out",
        engine=primary,
        prepared_library=None,
    )
    runner._vina_engine = _StubEngine("vina")
    return runner


def _virginiamycin_rigid_pdbqt() -> str:
    """Virginiamycin M1 prepared ring-closed (no G0/CG0)."""
    mol = Chem.AddHs(Chem.MolFromSmiles(VIRGINIAMYCIN_SMILES))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    return write_pdbqt_for_mode(mol, "rigid", "virginiamycin_m1")


@pytest.fixture(scope="module")
def flexible_g0_pdbqt() -> str:
    """Cycloheptane prepared with Meeko's default (7-ring opened -> G0/CG0)."""
    mol = Chem.AddHs(Chem.MolFromSmiles("C1CCCCCC1"))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    return write_pdbqt_for_mode(mol, "flexible", "cycloheptane")


# ---------------------------------------------------------------------------
# Routing: mode x actual PDBQT content
# ---------------------------------------------------------------------------


def test_routing_uses_the_actual_pdbqt_not_only_the_ring_size(
    tmp_path: Path, flexible_g0_pdbqt: str
) -> None:
    """A 7-membered ring is not a macrocycle but still carries G0 -> Vina.

    Reclassifying it as a macrocycle would corrupt the chemotype table; the
    routing decision therefore inspects the prepared PDBQT.
    """
    assert pdbqt_has_glue_atoms(flexible_g0_pdbqt)
    cycloheptane = _ligand(tmp_path, "cycloheptane", "C1CCCCCC1", flexible_g0_pdbqt)
    macrocycle = _ligand(tmp_path, "macro", "C1CCCCCCCCCCC1", _CLEAN_PDBQT)
    plain = _ligand(tmp_path, "plain", "c1ccccc1", _CLEAN_PDBQT)

    primary = _StubEngine("unidock", batch=True)

    # rigid: macrocycle and plain stay on the primary engine, the G0-carrying
    # 7-ring must be routed to Vina.
    rigid = _runner(tmp_path / "rigid", "rigid", primary)
    assert rigid._engine_name_for_ligand(macrocycle) == "unidock"
    assert rigid._engine_name_for_ligand(plain) == "unidock"
    assert rigid._engine_name_for_ligand(cycloheptane) == "vina"
    assert rigid._ligand_is_macrocycle(cycloheptane) is False
    assert rigid._ligand_requires_vina(cycloheptane) is True

    # auto-split: macrocycles (>=12) additionally go to Vina, still not the 7-ring
    # being reclassified.
    split = _runner(tmp_path / "split", "auto-split", primary)
    assert split._engine_name_for_ligand(macrocycle) == "vina"
    assert split._engine_name_for_ligand(plain) == "unidock"
    assert split._engine_name_for_ligand(cycloheptane) == "vina"

    # flexible: Vina for every ligand, whatever its ring size or PDBQT.
    flexible = _runner(tmp_path / "flexible", "flexible", primary)
    for lig in (macrocycle, plain, cycloheptane):
        assert flexible._engine_name_for_ligand(lig) == "vina"


def test_flexible_never_dispatches_a_gpu_batch(tmp_path: Path) -> None:
    """flexible = whole run on Vina, so native batching must be disabled."""
    primary = _StubEngine("unidock", batch=True)
    flexible = _runner(tmp_path / "f", "flexible", primary)
    rigid = _runner(tmp_path / "r", "rigid", primary)
    auto = _runner(tmp_path / "a", "auto-split", primary)
    assert flexible._engine_has_native_batch() is True  # engine capability
    assert flexible._use_native_batch() is False  # ... but the mode forbids it
    assert rigid._use_native_batch() is True
    assert auto._use_native_batch() is True


def test_batch_routing_dispatches_each_ligand_to_its_engine(
    tmp_path: Path, flexible_g0_pdbqt: str
) -> None:
    primary = _StubEngine("unidock", batch=True)
    runner = _runner(tmp_path, "auto-split", primary)
    macrocycle = _ligand(tmp_path, "macro", "C1CCCCCCCCCCC1", _CLEAN_PDBQT)
    plain = _ligand(tmp_path, "plain", "c1ccccc1", _CLEAN_PDBQT)
    g0_small = _ligand(tmp_path, "cycloheptane", "C1CCCCCC1", flexible_g0_pdbqt)

    results = runner._dock_batch_routed(
        [macrocycle, plain, g0_small],
        tmp_path / "batch",
        Box(center=(0, 0, 0), size=(20, 20, 20)),
        DockParams(exhaustiveness=4, num_modes=1),
    )

    assert set(results) == {"macro", "plain", "cycloheptane"}
    # Only the non-macrocycle, G0-free ligand went to the GPU batch.
    assert primary.batches == [["plain"]]
    assert sorted(runner._vina_engine.docked) == ["cycloheptane", "macro"]
    # The routing decision is recorded per ligand (persisted later).
    assert runner._routed_engine["macro"] == "vina"
    assert runner._routed_engine["plain"] == "unidock"
    assert runner._routed_engine["cycloheptane"] == "vina"


# ---------------------------------------------------------------------------
# Pose restore: Meeko rebuild + fail-closed
# ---------------------------------------------------------------------------


def _real_virginiamycin_pose() -> Path:
    return MKK4_MACROCYCLE_RUN / "poses" / "pose_0563f6e0.pdbqt"


@pytest.mark.skipif(
    not _real_virginiamycin_pose().is_file(),
    reason="real MKK4 macrocycle run not available on this host",
)
def test_restore_rebuilds_a_g0_pose_with_real_coordinates(tmp_path: Path) -> None:
    """The delivered molecule is the Meeko rebuild, not a 2-D template depiction."""
    primary = _StubEngine("vina")
    runner = _runner(tmp_path, "flexible", primary)
    lig = _ligand(tmp_path, "vir", VIRGINIAMYCIN_SMILES, _CLEAN_PDBQT)

    mol, pose_file = runner._restore_pose_for_ligand(lig, _real_virginiamycin_pose())
    assert mol is not None and pose_file is not None
    assert lig.id in runner._meeko_reconstructed_ids
    assert lig.id not in runner._pose_restore_notes
    # Real docked coordinates (not the flat 2-D fallback: z is not constant).
    conformer = mol.GetConformer()
    zs = {round(conformer.GetAtomPosition(i).z, 4) for i in range(mol.GetNumAtoms())}
    assert len(zs) > 1
    # The genuine 19.040 A break survives reconstruction and is measurable.
    from dockstudio.prep.macrocycle import max_heavy_bond_length

    distance, _ = max_heavy_bond_length(mol)
    assert distance == pytest.approx(19.040, abs=0.01)


def test_restore_fails_closed_when_the_topology_contradicts_the_template(
    tmp_path: Path, flexible_g0_pdbqt: str
) -> None:
    """A G0 pose rebuilt against the wrong template must not yield a molecule."""
    primary = _StubEngine("vina")
    runner = _runner(tmp_path, "flexible", primary)
    # The pose is cycloheptane, the ligand claims to be something else entirely.
    lig = _ligand(tmp_path, "mismatch", "c1ccccc1", _CLEAN_PDBQT)
    pose = tmp_path / "pose.pdbqt"
    pose.write_text(flexible_g0_pdbqt, encoding="utf-8")

    mol, pose_file = runner._restore_pose_for_ligand(lig, pose)
    assert mol is None
    assert pose_file == pose
    assert "MACROCYCLE_TOPOLOGY_MISMATCH" in runner._pose_restore_notes[lig.id]

    # The reason is surfaced on the fail-closed PoseCheck alert (and therefore in
    # the eliminated_by detail under gate="error").
    ok, alerts = runner._pose_geometry_qc(lig.id, None, tmp_path)
    assert ok is False
    assert any("MACROCYCLE_TOPOLOGY_MISMATCH" in alert for alert in alerts)
    assert any("POSECHECK_qc_unavailable" in alert for alert in alerts)


# ---------------------------------------------------------------------------
# Persistence: checkpoint + conf.txt
# ---------------------------------------------------------------------------


def test_checkpoint_records_the_routing_fields(tmp_path: Path, flexible_g0_pdbqt: str) -> None:
    primary = _StubEngine("unidock", batch=True)
    runner = _runner(tmp_path, "auto-split", primary)
    macrocycle = _ligand(tmp_path, "macro", "C1CCCCCCCCCCC1", _CLEAN_PDBQT)
    runner._routed_engine[macrocycle.id] = "vina"

    runner.checkpoint.record_tier1(
        ligand_id=macrocycle.id,
        affinity=-7.0,
        sile=1.0,
        le=0.3,
        lle=2.0,
        run_dir=str(tmp_path / "run"),
        n_modes=1,
        extra=runner._routing_audit_for(macrocycle),
    )
    row = json.loads(runner.checkpoint.path.read_text(encoding="utf-8").splitlines()[0])
    assert row["macrocycle_mode"] == "auto-split"
    assert row["routed_engine"] == "vina"
    assert row["is_macrocycle"] is True
    assert row["separate_macrocycle_accounting"] is True
    # A rigid-prepared macrocycle has no G0 in its PDBQT, so it is routed by
    # ring size alone.
    assert row["requires_vina"] is False


def test_conf_txt_states_the_macrocycle_mode(tmp_path: Path) -> None:
    primary = _StubEngine("unidock", batch=True)
    runner = _runner(tmp_path, "auto-split", primary)
    text = runner._conf_text(
        box=Box(center=(0, 0, 0), size=(20, 20, 20)), seed_val=42, workers_val=2
    )
    assert "macrocycle_mode = auto-split" in text
    # The verify parser reads known keys with defaults, so the extra line is safe.
    from dockstudio.cli.commands.verify import parse_conf_file

    conf = tmp_path / "conf.txt"
    conf.write_text(text, encoding="utf-8")
    parsed = parse_conf_file(conf)
    assert parsed.center == (0.0, 0.0, 0.0)


def test_macrocycle_min_ring_size_is_the_project_definition() -> None:
    assert MACROCYCLE_MIN_RING_SIZE == 12


# ---------------------------------------------------------------------------
# export_poses: G0 rebuild + closed-ring template mapping
# ---------------------------------------------------------------------------


def _single_model(pdbqt_text: str) -> str:
    text = pdbqt_text.split("ENDMDL")[0]
    lines = [line for line in text.splitlines() if not line.startswith("MODEL")]
    return "MODEL 1\n" + "\n".join(lines) + "\nENDMDL\n"


@pytest.mark.skipif(
    not _real_virginiamycin_pose().is_file(),
    reason="real MKK4 macrocycle run not available on this host",
)
def test_export_poses_rebuilds_a_g0_macrocycle_and_blocks_the_break(tmp_path: Path) -> None:
    """``error`` blocks the 19.040 Å pose; ``warn`` exports a *measurable* SDF."""
    from dockstudio.analysis.export import export_poses
    from dockstudio.models import DockingError

    rigid = _virginiamycin_rigid_pdbqt()
    out = tmp_path / "out.pdbqt"
    out.write_text(_single_model(_real_virginiamycin_pose().read_text()), encoding="utf-8")

    run_err = tmp_path / "run_err"
    run_err.mkdir()
    with pytest.raises(DockingError) as excinfo:
        export_poses(
            out,
            run_err,
            reference_smiles=VIRGINIAMYCIN_SMILES,
            reference_pose_path=rigid,
        )
    assert "bond_length" in str(excinfo.value).lower() or "键长" in str(excinfo.value)
    assert not (run_err / "pose_1.sdf").exists(), "a broken pose must not be left behind"

    run_warn = tmp_path / "run_warn"
    run_warn.mkdir()
    paths = export_poses(
        out,
        run_warn,
        gate="warn",
        reference_smiles=VIRGINIAMYCIN_SMILES,
        reference_pose_path=rigid,
    )
    assert len(paths) == 1
    # The exported molecule carries the template's ring bond, so the 19.04 Å
    # break is visible instead of silently absent.
    mol = Chem.MolFromMolBlock(paths[0].read_text(encoding="utf-8"), sanitize=False, removeHs=False)
    assert mol is not None
    from dockstudio.prep.macrocycle import max_heavy_bond_length

    distance, _ = max_heavy_bond_length(mol)
    assert distance == pytest.approx(19.040, abs=0.05)


def test_export_poses_restores_a_dropped_ring_bond_from_a_reordered_output(tmp_path: Path) -> None:
    """GNINA-style output (reordered, one ring bond missing) -> template bonds."""
    from dockstudio.analysis.export import export_poses

    rigid = _virginiamycin_rigid_pdbqt()
    reference = reconstruct_pose_from_pdbqt(rigid, VIRGINIAMYCIN_SMILES).mol
    # Keep explicit Hs: Meeko refuses a molecule with implicit hydrogens.
    pose = Chem.RWMol(reference)
    ring_bond = next(
        b
        for b in pose.GetBonds()
        if b.IsInRing()
        and pose.GetAtomWithIdx(b.GetBeginAtomIdx()).GetAtomicNum() > 1
        and pose.GetAtomWithIdx(b.GetEndAtomIdx()).GetAtomicNum() > 1
    )
    pose.RemoveBond(ring_bond.GetBeginAtomIdx(), ring_bond.GetEndAtomIdx())
    shuffled = Chem.RenumberAtoms(pose.GetMol(), list(range(pose.GetNumAtoms()))[::-1])
    # Write the (bond-missing, reordered) molecule as a PDBQT the exporter reads.
    out = tmp_path / "out.pdbqt"
    out.write_text(
        "MODEL 1\n" + write_pdbqt_for_mode(shuffled, "rigid", "gnina_like") + "ENDMDL\n",
        encoding="utf-8",
    )

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    paths = export_poses(
        out,
        run_dir,
        reference_smiles=VIRGINIAMYCIN_SMILES,
        reference_pose_path=rigid,
    )
    assert len(paths) == 1
    mol = Chem.MolFromMolBlock(paths[0].read_text(encoding="utf-8"), sanitize=False, removeHs=False)
    assert mol is not None
    template_heavy = Chem.MolFromSmiles(VIRGINIAMYCIN_SMILES)
    assert mol.GetNumBonds() >= template_heavy.GetNumBonds()


def test_export_poses_without_a_reference_keeps_the_legacy_behaviour(tmp_path: Path) -> None:
    """Existing callers (no template) must be unaffected."""
    from dockstudio.analysis.export import export_poses

    out = tmp_path / "out.pdbqt"
    out.write_text(_CLEAN_PDBQT, encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    paths = export_poses(out, run_dir)
    assert len(paths) == 1
    assert paths[0].is_file()


# ---------------------------------------------------------------------------
# GNINA minimize must not bypass the bond-length gate (t7 hard rule 2)
# ---------------------------------------------------------------------------


class _GninaStub(_StubEngine):
    def is_available(self):
        return True, None


@pytest.mark.skipif(
    not _real_virginiamycin_pose().is_file(),
    reason="real MKK4 macrocycle run not available on this host",
)
def test_gnina_rescore_cannot_rescue_a_broken_pose(tmp_path: Path, monkeypatch) -> None:
    """A 19.040 Å pose stays eliminated even when GNINA returns plausible CNN.

    GNINA's rescored pose is never adopted (it re-orders atoms and can drop a ring
    bond), so the gate always judges the docked pose that was measured.  This test
    pins both halves: the rescore runs, and the candidate is still rejected.
    """
    from dockstudio.core import screen_runner

    primary = _StubEngine("vina")
    runner = _runner(tmp_path, "auto-split", primary)
    runner.config.enable_gnina_rescore = True

    lig = _ligand(tmp_path, "vir", VIRGINIAMYCIN_SMILES, _CLEAN_PDBQT)
    pose = tmp_path / "vir" / "out.pdbqt"
    pose.write_text(_single_model(_real_virginiamycin_pose().read_text()), encoding="utf-8")
    row = {
        "ligand": lig,
        "affinity_mean": -7.2,
        "affinity_std": 0.1,
        "pose_rmsd_seed": 0.4,
        "affinity_seed0": -7.0,
        "best_pose_path": str(pose),
        "run_dir": str(tmp_path / "vir"),
    }

    rescored: list[str] = []

    def _fake_rescore(engine, receptor, ligand_id, top_pose_file, box, run_dir, **kwargs):
        rescored.append(str(top_pose_file))
        return -8.0, 0.9, None  # plausible CNN numbers

    monkeypatch.setattr(screen_runner, "gnina_cnn_rescore", _fake_rescore)
    monkeypatch.setattr(
        screen_runner, "get_engine", lambda name: _GninaStub(name) if name == "gnina" else None
    )

    candidates = runner._run_tier3([row], {})

    assert rescored, "the GNINA rescore must have been attempted"
    assert candidates == [], "a 19.040 A bond must not become a candidate via rescore"
    ledger = runner.out_dir / "eliminated.jsonl"
    assert ledger.is_file()
    entries = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line]
    assert any(e.get("eliminated_by") == "posecheck_bond_length" for e in entries)
    assert any("19.04" in json.dumps(e, ensure_ascii=False) for e in entries)


# ---------------------------------------------------------------------------
# CLI -> library -> PDBQT: the mode must change the actual preparation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "expects_glue"),
    [("rigid", False), ("flexible", True), ("auto-split", True)],
)
def test_prepare_library_threads_the_macrocycle_mode_into_the_pdbqt(
    settings, mode: str, expects_glue: bool
) -> None:
    """``--macrocycle-mode`` must reach ligand preparation, not only routing.

    ``rigid`` closes the 12-membered ring (no G0/CG0); ``flexible``/``auto-split``
    keep Meeko's legacy ring opening.
    """
    from dockstudio.core.orchestrator import PrepareRegistry
    from dockstudio.prep.library import prepare_library

    registry = PrepareRegistry(settings)
    content = b"C1CCCCCCCCCCC1 cyclododecane\n"
    lib = prepare_library(content, "macro.smi", registry, macrocycle_mode=mode)
    assert lib.ligand_ids, f"{mode}: ligand preparation failed"

    manifest = json.loads((Path(lib.path) / "library_manifest.json").read_text())
    assert manifest["macrocycle_mode"] == mode

    pdbqt_path = Path(registry.ligands[lib.ligand_ids[0]].pdbqt_path)
    text = pdbqt_path.read_text(encoding="utf-8")
    assert pdbqt_has_glue_atoms(text) is expects_glue


def test_prepare_library_rejects_an_unknown_macrocycle_mode(settings) -> None:
    from dockstudio.core.orchestrator import PrepareRegistry
    from dockstudio.models import PreparationError
    from dockstudio.prep.library import prepare_library

    with pytest.raises(PreparationError, match="大环模式"):
        prepare_library(
            b"CCO ethanol\n", "x.smi", PrepareRegistry(settings), macrocycle_mode="semi-rigid"
        )


# ---------------------------------------------------------------------------
# Real GNINA outputs (score_only): reordered atoms, one ring bond missing
# ---------------------------------------------------------------------------

GNINA_PROBE_DIR = Path("/Volumes/e-pan/分子对接/qa_p0_gnina_probe")
_GNINA_CASES = {
    # ligand_id -> (expected max heavy bond, expected template heavy bonds)
    "04feed6a": 1.581648,
    "0563f6e0": 19.040116,
}


def _gnina_probe(ligand_id: str) -> tuple[Path, Path]:
    return (
        GNINA_PROBE_DIR / f"gnina_probe_{ligand_id}.pdbqt",
        GNINA_PROBE_DIR / f"{ligand_id}.sdf",
    )


def _template_smiles(ligand_id: str) -> str:
    rows = [
        json.loads(line)
        for line in (MKK4_MACROCYCLE_RUN / "checkpoint.jsonl").read_text().splitlines()
        if line.strip()
    ]
    return {r["ligand_id"]: r["candidate"]["smiles"] for r in rows if r["tier"] == 3}[ligand_id]


@pytest.mark.skipif(
    not (GNINA_PROBE_DIR / "gnina_probe_0563f6e0.pdbqt").is_file(),
    reason="real GNINA probe outputs not available on this host",
)
@pytest.mark.parametrize("ligand_id", sorted(_GNINA_CASES))
def test_template_mapping_on_a_real_gnina_output(ligand_id: str) -> None:
    """GNINA re-orders atoms and drops one ring bond; the mapping must survive.

    ``04feed6a`` is the healthy control (all bonds plausible), ``0563f6e0`` keeps
    its genuine 19.040 Å break - which is the point: the template's ring-closing
    bond is restored so the gate can measure it.
    """
    from dockstudio.core.screen_runner import load_pose_mol

    probe, reference_sdf = _gnina_probe(ligand_id)
    smiles = _template_smiles(ligand_id)
    pose = load_pose_mol(probe)
    assert pose is not None

    result = restore_with_template_connectivity(pose, smiles, reference_sdf)
    assert result.ok, result.reason
    assert result.method == "topology"
    assert result.mol is not None
    template_heavy = Chem.MolFromSmiles(smiles)
    assert result.mol.GetNumBonds() >= template_heavy.GetNumBonds()
    assert result.max_bond_length == pytest.approx(_GNINA_CASES[ligand_id], abs=0.01)


@pytest.mark.skipif(
    not (GNINA_PROBE_DIR / "gnina_probe_04feed6a.pdbqt").is_file(),
    reason="real GNINA probe outputs not available on this host",
)
def test_export_poses_accepts_a_real_gnina_control_output(tmp_path: Path) -> None:
    """The healthy GNINA macrocycle output exports cleanly through the gate."""
    from dockstudio.analysis.export import export_poses

    probe, reference_sdf = _gnina_probe("04feed6a")
    out = tmp_path / "out.pdbqt"
    out.write_text(probe.read_text(encoding="utf-8"), encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    paths = export_poses(
        out,
        run_dir,
        reference_smiles=_template_smiles("04feed6a"),
        reference_pose_path=reference_sdf,
    )
    assert paths and paths[0] is not None


@pytest.mark.skipif(
    not (GNINA_PROBE_DIR / "gnina_probe_0563f6e0.pdbqt").is_file(),
    reason="real GNINA probe outputs not available on this host",
)
def test_export_poses_blocks_a_real_gnina_broken_output(tmp_path: Path) -> None:
    """score_only did not repair the 19.040 Å bond, so export must reject it."""
    from dockstudio.analysis.export import export_poses
    from dockstudio.models import DockingError

    probe, reference_sdf = _gnina_probe("0563f6e0")
    out = tmp_path / "out.pdbqt"
    out.write_text(probe.read_text(encoding="utf-8"), encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(DockingError):
        export_poses(
            out,
            run_dir,
            reference_smiles=_template_smiles("0563f6e0"),
            reference_pose_path=reference_sdf,
        )


@pytest.mark.skipif(
    not (GNINA_PROBE_DIR / "gnina_probe_04feed6a.pdbqt").is_file(),
    reason="real GNINA probe outputs not available on this host",
)
def test_export_poses_keeps_index_alignment_when_a_pose_is_skipped(tmp_path: Path) -> None:
    """``warn`` skips an unmeasurable pose but keeps its slot.

    ``zip(result.poses, pose_paths)`` must not shift pose #2's file onto pose #1,
    so the returned list stays one entry per MODEL with ``None`` placeholders.
    """
    from dockstudio.analysis.export import export_poses

    probe, reference_sdf = _gnina_probe("04feed6a")
    good = probe.read_text(encoding="utf-8")
    out = tmp_path / "out.pdbqt"
    # MODEL 1: unparseable garbage.  MODEL 2: the healthy GNINA output.
    out.write_text(
        "MODEL 1\nATOM  not-a-real-record\nENDMDL\n" + good.replace("MODEL        2", "MODEL 2"),
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    paths = export_poses(
        out,
        run_dir,
        gate="warn",
        reference_smiles=_template_smiles("04feed6a"),
        reference_pose_path=reference_sdf,
    )
    assert len(paths) == 2, "one slot per MODEL"
    assert paths[0] is None, "the unmeasurable pose keeps a placeholder"
    assert paths[1] is not None and Path(paths[1]).name == "pose_2.sdf"


# ---------------------------------------------------------------------------
# Auto-split: a primary batch crash must not skip the routed Vina ligands
# ---------------------------------------------------------------------------


class _FailingBatchEngine(_StubEngine):
    """Primary engine whose batch crashes (optionally after writing one pose)."""

    def __init__(self, name: str, *, salvage_id: str | None = None) -> None:
        super().__init__(name, batch=True)
        self.salvage_id = salvage_id
        self.batch_attempts = 0

    def dock_batch(self, receptor, batch, box, params, work_dir, **kwargs):
        self.batch_attempts += 1
        if self.salvage_id is not None:
            sub = Path(work_dir) / f"dock_{self.salvage_id}"
            sub.mkdir(parents=True, exist_ok=True)
            (sub / "out.pdbqt").write_text(_CLEAN_PDBQT, encoding="utf-8")
        raise RuntimeError("simulated GPU batch crash")


def _three_ligands(tmp_path: Path, flexible_g0_pdbqt: str):
    macrocycle = _ligand(tmp_path, "macro", "C1CCCCCCCCCCC1", _CLEAN_PDBQT)
    plain = _ligand(tmp_path, "plain", "c1ccccc1", _CLEAN_PDBQT)
    g0_small = _ligand(tmp_path, "cycloheptane", "C1CCCCCC1", flexible_g0_pdbqt)
    return macrocycle, plain, g0_small


def test_primary_batch_failure_does_not_skip_routed_vina_ligands(
    tmp_path: Path, flexible_g0_pdbqt: str
) -> None:
    """The routed macrocycle is still docked when the GPU batch crashes."""
    primary = _FailingBatchEngine("unidock")
    runner = _runner(tmp_path, "auto-split", primary)
    macrocycle, plain, g0_small = _three_ligands(tmp_path, flexible_g0_pdbqt)

    results = runner._dock_batch_routed(
        [macrocycle, plain, g0_small],
        tmp_path / "batch",
        Box(center=(0, 0, 0), size=(20, 20, 20)),
        DockParams(exhaustiveness=4, num_modes=1),
    )

    assert primary.batch_attempts == 1, "the primary batch was attempted"
    # The two routed ligands succeeded; the primary-only ligand is simply absent
    # (the caller marks it dock_failed - the failure is not hidden).
    assert set(results) == {"macro", "cycloheptane"}
    assert sorted(runner._vina_engine.docked) == ["cycloheptane", "macro"]
    # Audit trail: the primary ligand still records the engine that was asked.
    assert runner._routed_engine["plain"] == "unidock"
    assert runner._routed_engine["macro"] == "vina"
    assert runner._routed_engine["cycloheptane"] == "vina"


def test_primary_batch_failure_salvages_written_poses_without_re_docking(
    tmp_path: Path, flexible_g0_pdbqt: str
) -> None:
    """Poses the primary already wrote are kept and not re-docked on Vina."""
    primary = _FailingBatchEngine("unidock", salvage_id="plain")
    runner = _runner(tmp_path, "auto-split", primary)
    macrocycle, plain, g0_small = _three_ligands(tmp_path, flexible_g0_pdbqt)

    results = runner._dock_batch_routed(
        [macrocycle, plain, g0_small],
        tmp_path / "batch",
        Box(center=(0, 0, 0), size=(20, 20, 20)),
        DockParams(exhaustiveness=4, num_modes=1),
    )

    assert set(results) == {"plain", "macro", "cycloheptane"}
    assert "salvaged" in results["plain"].log
    # Salvage means no repeat docking: Vina only saw the routed ligands.
    assert sorted(runner._vina_engine.docked) == ["cycloheptane", "macro"]


def test_flexible_mode_never_touches_the_primary_batch(
    tmp_path: Path, flexible_g0_pdbqt: str
) -> None:
    """flexible = whole run on Vina, so a crashing GPU engine is irrelevant."""
    primary = _FailingBatchEngine("unidock")
    runner = _runner(tmp_path, "flexible", primary)
    macrocycle, plain, g0_small = _three_ligands(tmp_path, flexible_g0_pdbqt)

    results = runner._dock_batch_routed(
        [macrocycle, plain, g0_small],
        tmp_path / "batch",
        Box(center=(0, 0, 0), size=(20, 20, 20)),
        DockParams(exhaustiveness=4, num_modes=1),
    )

    assert primary.batch_attempts == 0
    assert set(results) == {"macro", "plain", "cycloheptane"}
    assert sorted(runner._vina_engine.docked) == ["cycloheptane", "macro", "plain"]


def test_all_three_batch_paths_share_the_routed_dispatcher(tmp_path: Path) -> None:
    """single-tier / tier1 / tier2 must all go through ``_dock_batch_routed``.

    They differ only in what they do with the returned results; the failure
    isolation above therefore applies to all three by construction.
    """
    runner = _runner(tmp_path, "auto-split", _StubEngine("unidock", batch=True))
    lig = _ligand(tmp_path, "plain", "c1ccccc1", _CLEAN_PDBQT)
    calls: list[list[str]] = []

    def _record(items, work_dir, box, params):
        calls.append([item.id for item in items])
        return {}

    runner._dock_batch_routed = _record  # type: ignore[method-assign]
    box = Box(center=(0, 0, 0), size=(20, 20, 20))
    params = DockParams(exhaustiveness=4, num_modes=1)

    for call in (
        lambda: runner._run_single_tier_batch([lig], tmp_path / "st", {}, 1, 0.0, box, params),
        lambda: runner._run_tier1_batch([lig], tmp_path / "t1", [], 1, 0.0),
        lambda: runner._run_tier2_batch(
            [{"ligand": lig, "affinity": -7.0}], tmp_path / "t2", [], 1, 0.0, box, [42]
        ),
    ):
        try:
            call()
        except Exception:  # the post-processing may need more fixture data
            pass

    assert len(calls) == 3, calls
    assert all(c == ["plain"] for c in calls)


class _CrashingDockVina(_StubEngine):
    """Vina stub that writes a pose and then crashes (mid-ligand failure)."""

    def dock(self, receptor, ligand, box, params, work_dir, flex_pdbqt=None):
        self.docked.append(Path(ligand).parent.name)
        sub = Path(work_dir)
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "out.pdbqt").write_text(_CLEAN_PDBQT, encoding="utf-8")
        raise RuntimeError("vina crashed after writing the pose")


def test_salvaged_routed_pose_records_the_vina_engine(tmp_path: Path) -> None:
    """A routed pose recovered by salvage must not be attributed to the GPU."""
    primary = _StubEngine("unidock", batch=True)
    runner = _runner(tmp_path, "auto-split", primary)
    runner._vina_engine = _CrashingDockVina("vina")
    macrocycle = _ligand(tmp_path, "macro", "C1CCCCCCCCCCC1", _CLEAN_PDBQT)
    plain = _ligand(tmp_path, "plain", "c1ccccc1", _CLEAN_PDBQT)

    results = runner._dock_batch_routed(
        [macrocycle, plain],
        tmp_path / "batch",
        Box(center=(0, 0, 0), size=(20, 20, 20)),
        DockParams(exhaustiveness=4, num_modes=1),
    )

    assert set(results) == {"macro", "plain"}
    assert results["macro"].engine == "vina", "salvage must name the routed engine"
    assert "salvaged" in results["macro"].log
    assert runner._routed_engine["macro"] == "vina"
    assert runner._routed_engine["plain"] == "unidock"


# ---------------------------------------------------------------------------
# t24: closed-ring macrocycle poses must not fall back to a 2-D template
# ---------------------------------------------------------------------------
#
# The defect this locks down: `_restore_pose_for_ligand` only took the
# template-mapping path when the PDBQT carried `G0`/`CG0`.  A *closed-ring*
# macrocycle pose (rigid preparation, or a GNINA output) therefore fell through
# to `restore_pose_mol_with_template`, whose 2-D fallback rebuilt the molecule
# **without** the ring-closing bond.  Measured on the real Virginiamycin M1
# GNINA output, that path reported a 2.0116 Å longest bond - the genuine
# 19.040 Å break had been silently repaired, i.e. the gate was given a pose it
# could no longer reject.  Template mapping reports the true 19.040 Å.

_GNINA_PROBE_ROOT = Path("/Volumes/e-pan/分子对接/qa_p0_gnina_probe")
_MKK4_STAGE_RUN = Path("/Volumes/e-pan/分子对接/qa_p0_macrocycle_stage")


def _gnina_probe_files(ligand_id: str) -> tuple[Path, Path]:
    return (
        _GNINA_PROBE_ROOT / f"gnina_probe_{ligand_id}.pdbqt",
        _GNINA_PROBE_ROOT / f"{ligand_id}.sdf",
    )


def _stage_template_smiles(ligand_id: str) -> str:
    rows = [
        json.loads(line)
        for line in (_MKK4_STAGE_RUN / "checkpoint.jsonl").read_text().splitlines()
        if line.strip()
    ]
    return {r["ligand_id"]: r["candidate"]["smiles"] for r in rows if r["tier"] == 3}[ligand_id]


def _stage_ligand(tmp_path: Path, ligand_id: str) -> PreparedLigand:
    """A PreparedLigand using the real MKK4 prepared PDBQT as its reference."""
    pdbqt = _MKK4_STAGE_RUN / "ligands_pdbqt" / f"{ligand_id}.pdbqt"
    return _ligand(tmp_path, ligand_id, _stage_template_smiles(ligand_id), pdbqt.read_text())


_T24_REAL_CASES = {
    # ligand_id -> longest heavy-atom bond of the *template-mapped* pose
    "04feed6a": 1.5816,   # healthy macrocycle control
    "0563f6e0": 19.0401,  # Virginiamycin M1: the genuine ring-bond break
}


@pytest.mark.skipif(
    not (_GNINA_PROBE_ROOT / "gnina_probe_04feed6a.pdbqt").is_file(),
    reason="real GNINA probe outputs not available on this host",
)
@pytest.mark.parametrize("ligand_id", sorted(_T24_REAL_CASES))
def test_closed_ring_macrocycle_pose_is_restored_with_real_coordinates(
    ligand_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A closed-ring macrocycle pose must come back real, never 2-D.

    ``coords_are_real=True`` is the load-bearing assertion: it is what allows the
    strain figure to be used for a veto.  Before the fix both cases returned
    ``False`` (2-D template depiction).

    The *route* is asserted too, not just the outcome: the healthy control
    (``04feed6a``) happens to give the same bond length through the legacy
    ``restore_pose_mol_with_template`` path, so an outcome-only test would not
    notice that macrocycles had silently reverted to the untrusted route.  The
    19.040 Å case is where the two routes actually diverge.
    """
    import dockstudio.core.screen_runner as runner_module
    from dockstudio.core.screen_runner import pose_coords_are_real
    from dockstudio.prep.macrocycle import max_heavy_bond_length

    probe, _reference_sdf = _gnina_probe_files(ligand_id)
    runner = _runner(tmp_path, "rigid", _StubEngine("vina"))
    lig = _stage_ligand(tmp_path, ligand_id)

    calls = {"legacy": 0, "template": 0}
    real_legacy = runner_module.restore_pose_mol_with_template
    real_template = runner_module.restore_with_template_connectivity

    def spy_legacy(*args, **kwargs):
        calls["legacy"] += 1
        return real_legacy(*args, **kwargs)

    def spy_template(*args, **kwargs):
        calls["template"] += 1
        return real_template(*args, **kwargs)

    monkeypatch.setattr(runner_module, "restore_pose_mol_with_template", spy_legacy)
    monkeypatch.setattr(runner_module, "restore_with_template_connectivity", spy_template)

    mol, pose_file = runner._restore_pose_for_ligand(lig, probe)

    assert mol is not None, "a closed-ring macrocycle pose must be restored"
    assert pose_file == probe
    assert pose_coords_are_real(mol) is True, "fell back to a 2-D template depiction"
    # The template route must be the one actually used for a macrocycle.
    assert calls["template"] == 1, "macrocycle pose did not go through template mapping"
    assert calls["legacy"] == 0, "macrocycle pose fell back to the legacy 2-D path"

    bond, atoms = max_heavy_bond_length(mol)
    assert bond == pytest.approx(_T24_REAL_CASES[ligand_id], abs=0.01), (
        f"{ligand_id}: longest heavy bond {bond:.4f} indicates the template's "
        "ring-closing bond is missing (a repaired 2-D depiction)"
    )
    assert atoms is not None
    assert lig.id not in runner._pose_restore_notes


@pytest.mark.skipif(
    not (_GNINA_PROBE_ROOT / "gnina_probe_0563f6e0.pdbqt").is_file(),
    reason="real GNINA probe outputs not available on this host",
)
def test_real_virginiamycin_break_reaches_the_bond_length_gate(tmp_path: Path) -> None:
    """The 19.040 Å break must SURVIVE restoration so the gate can reject it.

    This is the whole point of restoring on the template's connectivity: an
    output that dropped the ring bond would otherwise look clean and pass.
    """
    from dockstudio.core.screen_runner import pose_coords_are_real
    from dockstudio.prep.macrocycle import max_heavy_bond_length

    probe, _ = _gnina_probe_files("0563f6e0")
    runner = _runner(tmp_path, "rigid", _StubEngine("vina"))
    lig = _stage_ligand(tmp_path, "0563f6e0")

    mol, pose_file = runner._restore_pose_for_ligand(lig, probe)
    assert mol is not None and pose_coords_are_real(mol) is True
    assert max_heavy_bond_length(mol)[0] == pytest.approx(19.0401, abs=0.01)

    # Run the real PoseCheck QC over the restored pose, then the P0a-4 gate.
    ok, alerts = runner._pose_geometry_qc(lig.id, mol, pose_file.parent)
    assert ok is False, "a 19.040 Å ring bond must fail pose geometry QC"
    assert any("bond_length" in a for a in alerts), alerts

    runner.config.posecheck_gate = "error"
    blocking = runner._posecheck_gate_blocks(alerts)
    assert blocking is not None, "posecheck_gate=error must block the broken pose"
    assert "bond_length" in blocking
    assert "19.04" in blocking or "19.0" in blocking, blocking

    # Under "warn" the candidate survives, but the alert still names the finding.
    runner.config.posecheck_gate = "warn"
    assert runner._posecheck_gate_blocks(alerts) is None


@pytest.mark.skipif(
    not (_GNINA_PROBE_ROOT / "gnina_probe_04feed6a.pdbqt").is_file(),
    reason="real GNINA probe outputs not available on this host",
)
def test_real_healthy_macrocycle_output_passes_the_gate(tmp_path: Path) -> None:
    """The healthy control must NOT be blocked - the fix must not over-reject."""
    from dockstudio.core.screen_runner import pose_coords_are_real

    probe, _ = _gnina_probe_files("04feed6a")
    runner = _runner(tmp_path, "rigid", _StubEngine("vina"))
    lig = _stage_ligand(tmp_path, "04feed6a")

    mol, pose_file = runner._restore_pose_for_ligand(lig, probe)
    assert mol is not None and pose_coords_are_real(mol) is True

    _ok, alerts = runner._pose_geometry_qc(lig.id, mol, pose_file.parent)
    assert not any("bond_length" in a for a in alerts), alerts
    runner.config.posecheck_gate = "error"
    assert runner._posecheck_gate_blocks(alerts) is None


def test_closed_ring_mapping_failure_fails_closed_with_a_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When template mapping fails, return None and name the reason - never 2-D.

    The synthetic closed-ring pose keeps this independent of the real probe
    files; the failure is injected through the mapping function itself.
    """
    import dockstudio.core.screen_runner as runner_module
    from dockstudio.prep.macrocycle import TemplateMapping

    runner = _runner(tmp_path, "rigid", _StubEngine("vina"))
    lig = _ligand(
        tmp_path,
        "cyclododecane",
        "C1CCCCCCCCCCC1",
        _virginiamycin_rigid_pdbqt(),  # any G0-free (closed-ring) PDBQT body
    )
    pose = tmp_path / "pose_cyclododecane.pdbqt"
    pose.write_text(_CLEAN_PDBQT, encoding="utf-8")

    def failing_mapping(*_args, **_kwargs):
        return TemplateMapping(
            None, (), 0.0, 0.0, 0.0, 0, "reference_geometry_unavailable"
        )

    monkeypatch.setattr(runner_module, "restore_with_template_connectivity", failing_mapping)

    mol, pose_file = runner._restore_pose_for_ligand(lig, pose)
    assert mol is None, "a failed template mapping must not yield a 2-D fallback"
    assert pose_file == pose
    note = runner._pose_restore_notes.get("cyclododecane")
    assert note is not None
    assert "MACROCYCLE_TOPOLOGY_MISMATCH" in note

    # ...and the note is what the qc_unavailable gate reports to the audit trail.
    ok, alerts = runner._pose_geometry_qc("cyclododecane", None, pose.parent)
    assert ok is False
    assert any(a.startswith("POSECHECK_qc_unavailable") for a in alerts), alerts
    assert any("MACROCYCLE_TOPOLOGY_MISMATCH" in a for a in alerts), alerts
    runner.config.posecheck_gate = "error"
    assert runner._posecheck_gate_blocks(alerts) is not None


def test_non_macrocycle_ligand_keeps_the_legacy_restore_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Small molecules must not be pushed through template mapping (no behaviour change)."""
    import dockstudio.core.screen_runner as runner_module

    runner = _runner(tmp_path, "rigid", _StubEngine("vina"))
    lig = _ligand(tmp_path, "benzene", "c1ccccc1", _CLEAN_PDBQT)
    pose = tmp_path / "pose_benzene.pdbqt"
    pose.write_text(_CLEAN_PDBQT, encoding="utf-8")

    calls = {"legacy": 0, "mapping": 0}
    real_legacy = runner_module.restore_pose_mol_with_template

    def spy_legacy(*args, **kwargs):
        calls["legacy"] += 1
        return real_legacy(*args, **kwargs)

    def spy_mapping(*_args, **_kwargs):
        calls["mapping"] += 1
        raise AssertionError("non-macrocycle must not use template mapping")

    monkeypatch.setattr(runner_module, "restore_pose_mol_with_template", spy_legacy)
    monkeypatch.setattr(runner_module, "restore_with_template_connectivity", spy_mapping)

    runner._restore_pose_for_ligand(lig, pose)

    assert calls["legacy"] == 1
    assert calls["mapping"] == 0
