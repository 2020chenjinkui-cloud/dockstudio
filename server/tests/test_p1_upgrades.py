"""Verification tests for P1 upgrades:

- P1-1: Exact Tanimoto+RBF2D Kernel GP surrogate and ``--target penalized`` objective
  (plus CLI/MCP wiring).
- P1-2: Zero-regression modular split of ``core/screen_runner.py`` into
  ``screen_checkpoint``, ``screen_pose``, ``screen_export``, and ``screen_tiers``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from dockstudio.cli import main as cli_main
from dockstudio.core import (
    screen_checkpoint,
    screen_export,
    screen_pose,
    screen_runner,
    screen_tiers,
)
from dockstudio.core.active_learning import (
    TanimotoGPSurrogate,
    _compute_penalized_target,
    run_active_learning_screen,
)
from dockstudio.engines.base import BaseEngine, EngineManifest
from dockstudio.mcp_server import MCP_TOOLS, _build_al_screen_argv
from dockstudio.models import Box, DockParams, DockResult, Pose
from dockstudio.prep.receptor import prepare_receptor

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


class _P1OracleEngine(BaseEngine):
    """Deterministic oracle scoring biphenyls strongly and large alkanols slightly worse/better."""

    manifest = EngineManifest(
        name="p1_oracle",
        version="1.0.0",
        scoring_functions=["vina"],
        supports_batch_ligands=False,
    )

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    def dock(
        self,
        receptor_pdbqt: Path,
        ligand_pdbqt: Path,
        box: Box,
        params: DockParams,
        work_dir: Path,
        flex_pdbqt: Path | None = None,
    ) -> DockResult:
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        text = Path(ligand_pdbqt).read_text(encoding="utf-8", errors="replace")
        n_arom = sum(
            1
            for ln in text.splitlines()
            if ln.startswith(("ATOM  ", "HETATM")) and ln.rstrip().endswith(" A")
        )
        n_heavy = sum(
            1
            for ln in text.splitlines()
            if ln.startswith(("ATOM  ", "HETATM"))
            and not ln.rstrip().endswith((" H", " HD"))
        )
        if n_arom >= 12:
            aff = round(-10.4 - 0.05 * n_arom, 3)
        elif n_heavy >= 35:
            # Greasy/high-MW decoy with artificially strong raw ΔG
            aff = -9.9
        else:
            aff = round(-4.8 - 0.04 * n_heavy, 3)

        shifted: list[str] = []
        for ln in text.splitlines():
            if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
                x = float(ln[30:38]) + box.center[0]
                y = float(ln[38:46]) + box.center[1]
                z = float(ln[46:54]) + box.center[2]
                shifted.append(f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}")
            else:
                shifted.append(ln)
        out_pdbqt = (
            f"MODEL 1\nREMARK VINA RESULT:   {aff:.3f}      0.000      0.000\n"
            + "\n".join(shifted).rstrip()
            + "\nENDMDL\n"
        )
        (work_dir / "out.pdbqt").write_text(out_pdbqt, encoding="utf-8")
        return DockResult(
            engine=self.manifest.name,
            engine_version=self.manifest.version,
            params=params,
            box=box,
            poses=[Pose(index=1, affinity=aff, rmsd_lb=0.0, rmsd_ub=0.0)],
            log="ok",
            run_dir=str(work_dir),
        )


def _write_24_mol_smi(path: Path) -> Path:
    actives = [
        "c1ccc(-c2ccccc2)cc1 Biphenyl_1",
        "Cc1ccc(-c2ccccc2)cc1 Biphenyl_2",
        "COc1ccc(-c2ccccc2)cc1 Biphenyl_3",
        "Fc1ccc(-c2ccccc2)cc1 Biphenyl_4",
        "Oc1ccc(-c2ccccc2)cc1 Biphenyl_5",
        "CCc1ccc(-c2ccc(C)cc2)cc1 Biphenyl_6",
    ]
    decoys = [f"{'C' * k}O Alkanol_{k}" for k in range(3, 15)] + [
        "CC(=O)NCC Acetamide_1",
        "CCC(=O)O PropionicAcid",
        "CCCC(=O)O ButyricAcid",
        "CCN(CC)CC Triethylamine",
        "C1CCCCC1O Cyclohexanol",
        "CC(C)CCO IsoamylAlcohol",
    ]
    path.write_text("\n".join(actives + decoys) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# P1-1: Exact Tanimoto Kernel GP surrogate
# ---------------------------------------------------------------------------


def test_tanimoto_gp_uncertainty_activity_cliff_and_chunk_equivalence() -> None:
    rng = np.random.default_rng(7)
    n_bits = 128

    # Base scaffold A and orthogonal scaffold B
    base_a = np.zeros(n_bits, dtype=np.float32)
    base_a[:24] = 1.0
    base_b = np.zeros(n_bits, dtype=np.float32)
    base_b[40:64] = 1.0

    # Non-linear activity cliff: flipping bits 24..28 on scaffold A jumps ΔG from -5.5 to -10.5
    x_list: list[np.ndarray] = []
    y_list: list[float] = []
    for i in range(6):
        v = base_a.copy()
        v[80 + i] = 1.0
        extra = np.array([0.4, 0.2, 0.3, 0.4], dtype=np.float32)
        x_list.append(np.concatenate([v, extra]))
        y_list.append(-5.5 + 0.05 * rng.standard_normal())

    for i in range(6):
        v = base_a.copy()
        v[24:32] = 1.0  # activity-cliff motif
        v[90 + i] = 1.0
        extra = np.array([0.42, 0.22, 0.3, 0.42], dtype=np.float32)
        x_list.append(np.concatenate([v, extra]))
        y_list.append(-10.5 + 0.05 * rng.standard_normal())

    for i in range(4):
        v = base_b.copy()
        v[100 + i] = 1.0
        extra = np.array([0.5, 0.3, 0.4, 0.5], dtype=np.float32)
        x_list.append(np.concatenate([v, extra]))
        y_list.append(-6.0 + 0.05 * rng.standard_normal())

    x_train = np.vstack(x_list)
    y_train = np.array(y_list, dtype=np.float64)

    gp_full = TanimotoGPSurrogate(fp_bits=n_bits, chunk_size=1024).fit(x_train, y_train)
    gp_chunk = TanimotoGPSurrogate(fp_bits=n_bits, chunk_size=3).fit(x_train, y_train)

    # Queries: (0) seen active, (1) unseen cliff-active analogue, (2) unseen weak analogue, (3) completely novel scaffold
    q_cliff = base_a.copy()
    q_cliff[24:32] = 1.0
    q_cliff[115] = 1.0
    q_weak = base_a.copy()
    q_weak[116] = 1.0
    q_novel = np.zeros(n_bits, dtype=np.float32)
    q_novel[64:80] = 1.0

    x_q = np.vstack(
        [
            x_train[6],  # exact seen cliff-active
            np.concatenate([q_cliff, np.array([0.42, 0.22, 0.3, 0.42], dtype=np.float32)]),
            np.concatenate([q_weak, np.array([0.4, 0.2, 0.3, 0.4], dtype=np.float32)]),
            np.concatenate([q_novel, np.array([0.9, 0.8, 0.1, 0.9], dtype=np.float32)]),
        ]
    )
    m_full, s_full = gp_full.predict(x_q)
    m_chunk, s_chunk = gp_chunk.predict(x_q)

    # Chunked vs unchunked numerical equivalence
    assert np.max(np.abs(m_full - m_chunk)) < 1e-10
    assert np.max(np.abs(s_full - s_chunk)) < 1e-10

    # Activity-cliff separation
    assert m_full[1] < -8.5, f"Expected cliff analogue predicted strongly active, got {m_full[1]}"
    assert m_full[2] > -7.2, f"Expected weak analogue predicted weak, got {m_full[2]}"
    assert m_full[1] < m_full[2] - 2.0

    # Posterior uncertainty calibration: seen point has much lower σ than novel scaffold
    assert s_full[0] < s_full[3], f"Expected sigma_seen < sigma_novel, got {s_full[0]} vs {s_full[3]}"
    assert s_full[0] < 0.5 * s_full[3]


def test_penalized_target_and_al_tanimoto_gp_integration(tmp_path: Path) -> None:
    # Unit check on _compute_penalized_target formula
    clean_drug = _compute_penalized_target(-9.0, mw=350.0, clogp=3.2, pains_clean=True)
    greasy_heavy = _compute_penalized_target(-9.0, mw=700.0, clogp=7.0, pains_clean=True)
    pains_hit = _compute_penalized_target(-9.0, mw=350.0, clogp=3.2, pains_clean=False)
    unphysical = _compute_penalized_target(1.5, mw=350.0, clogp=3.2, pains_clean=True)

    assert clean_drug == -9.0
    assert greasy_heavy == pytest.approx(-9.0 + 1.0 + 0.7, abs=1e-4)
    assert pains_hit == pytest.approx(-8.0, abs=1e-4)
    assert unphysical == 0.0

    # Full AL integration with TanimotoKernelGP + lazy 3D prep + penalized target
    rec = prepare_receptor(
        (FIXTURES_DIR / "1HSG.pdb").read_bytes(), "1HSG.pdb", tmp_path / "rec_prep"
    )
    rec_pdb = Path(rec.pdbqt_path).parent / "receptor_protein.pdb"
    center = rec.cocrystal_ligands[0].center
    smi_path = _write_24_mol_smi(tmp_path / "pool24.smi")

    al_gp_dir = tmp_path / "al_tanimoto_gp"
    manifest = run_active_learning_screen(
        receptor_pdbqt=Path(rec.pdbqt_path),
        protein_pdb=rec_pdb,
        receptor_id=rec.id,
        library_path=smi_path,
        box=Box(center=center, size=(22.0, 22.0, 22.0)),
        out_dir=al_gp_dir,
        engine=_P1OracleEngine(),
        init_batch_size=5,
        batch_per_round=3,
        max_rounds=2,
        acquisition="ucb",
        target="affinity",
        surrogate_model="tanimoto_gp",
        kappa=1.2,
        seed=42,
        tcm_mode=False,
        posecheck_gate="warn",
        plateau_patience=0,
    )
    assert manifest["surrogate"]["model"] == "TanimotoKernelGP"
    assert manifest["surrogate"]["kernel"] == "Tanimoto+RBF2D"
    assert manifest["budget"]["lazy_3d_prep"] is True
    assert manifest["budget"]["n_3d_prepared"] == 11
    assert manifest["budget"]["n_actually_docked"] == 11
    assert manifest["budget"]["funnel_is_conserved"] is True

    found_biphenyls = [
        c for c in manifest["top_candidates_preview"] if str(c["ligand_name"]).startswith("Biphenyl_")
    ]
    assert len(found_biphenyls) >= 4, f"TanimotoGP should enrich >=4 biphenyls, got {found_biphenyls}"

    # Target="penalized" integration
    al_pen_dir = tmp_path / "al_penalized"
    m_pen = run_active_learning_screen(
        receptor_pdbqt=Path(rec.pdbqt_path),
        protein_pdb=rec_pdb,
        receptor_id=rec.id,
        library_path=smi_path,
        box=Box(center=center, size=(22.0, 22.0, 22.0)),
        out_dir=al_pen_dir,
        engine=_P1OracleEngine(),
        init_batch_size=4,
        batch_per_round=3,
        max_rounds=1,
        target="penalized",
        surrogate_model="auto",
        seed=42,
        tcm_mode=False,
        posecheck_gate="warn",
        plateau_patience=0,
    )
    assert m_pen["target"] == "penalized"
    assert m_pen["surrogate"]["model"] == "TanimotoKernelGP"
    assert "penalized_formula" in m_pen
    assert m_pen["budget"]["funnel_is_conserved"] is True
    with (al_pen_dir / "al_surrogate_predictions.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as fh:
        rows = list(csv.DictReader(fh))
    assert all(r["Target_Mode"] == "penalized" for r in rows)

    # CLI & MCP wiring check
    al_tool = next(t for t in MCP_TOOLS if t["name"] == "dockstudio_al_screen")
    assert "penalized" in al_tool["inputSchema"]["properties"]["target"]["enum"]
    assert "tanimoto_gp" in al_tool["inputSchema"]["properties"]["surrogate_model"]["enum"]
    argv = _build_al_screen_argv(
        {
            "receptor_path": "r.pdbqt",
            "library_path": "l.smi",
            "box_center": "0,0,0",
            "out_dir": "out",
            "target": "penalized",
            "surrogate_model": "tanimoto_gp",
        }
    )
    assert "--target" in argv and "penalized" in argv
    assert "--surrogate" in argv and "tanimoto_gp" in argv

    # Ensure CLI rejects invalid --surrogate cleanly
    with pytest.raises(SystemExit) as exc:
        cli_main(
            [
                "al-screen",
                "-r",
                "r.pdbqt",
                "-l",
                "l.smi",
                "--box-center",
                "0,0,0",
                "--surrogate",
                "bad_model",
            ]
        )
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# P1-2: Modular split contract of screen_runner.py
# ---------------------------------------------------------------------------


def test_screen_runner_modular_split_contract() -> None:
    sr_path = Path(screen_runner.__file__)
    sr_lines = len(sr_path.read_text(encoding="utf-8").splitlines())
    assert sr_lines < 2600, f"Expected slim screen_runner.py < 2600 lines, got {sr_lines}"

    # Identity re-export contract
    assert screen_runner.CheckpointManager is screen_checkpoint.CheckpointManager
    assert screen_runner.CheckpointState is screen_checkpoint.CheckpointState
    assert screen_runner.ELIMINATED_BY_VOCABULARY is screen_checkpoint.ELIMINATED_BY_VOCABULARY
    assert screen_runner.load_pose_mol is screen_pose.load_pose_mol
    assert screen_runner.restore_pose_mol_with_template is screen_pose.restore_pose_mol_with_template
    assert screen_runner.gnina_cnn_rescore is screen_pose.gnina_cnn_rescore
    assert screen_runner.export_screening_results_csv is screen_export.export_screening_results_csv
    assert screen_runner.export_full_library_csv is screen_export.export_full_library_csv
    assert screen_runner.export_funnel_by_chemotype_csv is screen_export.export_funnel_by_chemotype_csv
    assert issubclass(screen_runner.ScreeningRunner, screen_tiers._ScreeningTiersMixin)
    assert json.dumps({"ok": True}) == '{"ok": true}'
