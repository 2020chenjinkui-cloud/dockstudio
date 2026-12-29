"""Verification tests for P2 upgrades:

- P2-1: Conserved pocket crystallographic water retention (``--keep-waters``) with
  neutral TIP3P ``OA + 2xHD`` records appended *after* the protein ``HD == 0`` gate.
- P2-2: Multi-conformation ensemble screening (``dockstudio ensemble-screen``) with
  pocket-local Kabsch box mapping, Boltzmann free-energy fusion, selectivity
  classification, shared library prep, and MCP 16-tool wiring.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from dockstudio.cli import main as cli_main
from dockstudio.core.ensemble_screen import (
    DEFAULT_TEMPERATURE_K,
    GAS_CONSTANT_KCAL_MOL_K,
    classify_selectivity,
    compute_boltzmann_dg,
    map_box_between_receptors,
    run_ensemble_screen,
)
from dockstudio.engines.base import BaseEngine, EngineManifest
from dockstudio.mcp_server import MCP_TOOLS, _build_ensemble_screen_argv
from dockstudio.models import Box, DockParams, DockResult, Pose, PreparationError
from dockstudio.prep.receptor import prepare_receptor

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _rotate_translate_pdb(
    src_pdb: Path,
    dst_pdb: Path,
    *,
    angles_deg: tuple[float, float, float] = (42.0, 18.0, -25.0),
    shift: tuple[float, float, float] = (35.0, -22.0, 14.0),
) -> tuple[Path, np.ndarray, np.ndarray]:
    rx, ry, rz = (math.radians(a) for a in angles_deg)
    mx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    my = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    mz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    rot = mz @ my @ mx
    t_vec = np.array(shift, dtype=float)

    out_lines: list[str] = []
    for ln in src_pdb.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
            nx, ny, nz = (xyz @ rot.T + t_vec).tolist()
            out_lines.append(f"{ln[:30]}{nx:8.3f}{ny:8.3f}{nz:8.3f}{ln[54:]}")
        else:
            out_lines.append(ln)
    dst_pdb.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return dst_pdb, rot, t_vec


def _water_lines(pdbqt_path: Path) -> list[str]:
    return [
        ln
        for ln in pdbqt_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.startswith("HETATM") and ln[17:20].strip() == "HOH"
    ]


# ---------------------------------------------------------------------------
# P2-1: Conserved pocket structural water retention (--keep-waters)
# ---------------------------------------------------------------------------


def test_p2_1_keep_waters_none_pocket_explicit_invalid_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pdb_bytes = (FIXTURES_DIR / "1HSG.pdb").read_bytes()

    # 1. Default keep_waters="none" -> zero HOH records
    rec_none = prepare_receptor(pdb_bytes, "1HSG.pdb", tmp_path / "w_none", keep_waters="none")
    assert rec_none.kept_waters == []
    assert _water_lines(Path(rec_none.pdbqt_path)) == []
    assert (rec_none.n_polar_h or 0) > 0

    # 2. keep_waters="pocket" -> retains low-B-factor H-bonded pocket waters as neutral OA + 2xHD
    mk1_center = rec_none.cocrystal_ligands[0].center
    rec_pocket = prepare_receptor(
        pdb_bytes,
        "1HSG.pdb",
        tmp_path / "w_pocket",
        box=Box(center=mk1_center, size=(22.5, 22.5, 22.5)),
        keep_waters="pocket",
        water_max_bfactor=40.0,
        water_min_hbonds=2,
    )
    assert len(rec_pocket.kept_waters) >= 1
    wlines = _water_lines(Path(rec_pocket.pdbqt_path))
    assert len(wlines) == 3 * len(rec_pocket.kept_waters)
    n_oa = sum(1 for ln in wlines if ln[77:79].strip() == "OA" and "-0.834" in ln[66:77])
    n_hd = sum(1 for ln in wlines if ln[77:79].strip() == "HD" and "+0.417" in ln[66:77])
    assert n_oa == len(rec_pocket.kept_waters)
    assert n_hd == 2 * len(rec_pocket.kept_waters)
    # Protein HD gate ran before water addition -> recorded n_polar_h matches protein only
    assert rec_pocket.n_polar_h == rec_none.n_polar_h

    cof_json = json.loads(
        (Path(rec_pocket.pdbqt_path).parent / "receptor_cofactors.json").read_text(encoding="utf-8")
    )
    assert len(cof_json["kept_waters"]) == len(rec_pocket.kept_waters)

    # 3. Explicit waters: A:324,A:332 (both present in 1HSG.pdb with B=21.55 / 27.94)
    rec_exp = prepare_receptor(
        pdb_bytes,
        "1HSG.pdb",
        tmp_path / "w_explicit",
        keep_waters="A:324,A:332",
    )
    assert len(rec_exp.kept_waters) == 2
    assert len(_water_lines(Path(rec_exp.pdbqt_path))) == 6

    # 4. Invalid spec fails closed
    with pytest.raises(PreparationError, match="--keep-waters"):
        prepare_receptor(pdb_bytes, "1HSG.pdb", tmp_path / "w_bad", keep_waters="BAD_SPEC")

    # 5. CLI wiring check
    rc = cli_main(
        [
            "prep",
            "receptor",
            "-i",
            str(FIXTURES_DIR / "1HSG.pdb"),
            "--out",
            str(tmp_path / "w_cli"),
            "--keep-waters",
            "A:324",
            "--non-interactive",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert len(payload["receptor"]["kept_waters"]) == 1


# ---------------------------------------------------------------------------
# P2-2: Ensemble screening (Kabsch mapping, Boltzmann fusion, CLI & MCP)
# ---------------------------------------------------------------------------


def test_p2_2_kabsch_box_mapping_and_boltzmann_identities(tmp_path: Path) -> None:
    src = FIXTURES_DIR / "1HSG.pdb"
    dst, rot, t_vec = _rotate_translate_pdb(src, tmp_path / "1HSG_rot.pdb")
    ref_center = (13.07, 22.47, 5.56)
    expected = np.array(ref_center, dtype=float) @ rot.T + t_vec

    mapped = map_box_between_receptors(src, dst, Box(center=ref_center, size=(22.5, 22.5, 22.5)))
    assert mapped["alignment_mode"] == "pocket_ca_kabsch"
    assert mapped["matched_ca_count"] >= 6
    assert mapped["ca_rmsd_a"] is not None and mapped["ca_rmsd_a"] < 0.05
    err = float(np.linalg.norm(np.array(mapped["box"].center) - expected))
    assert err < 0.05, f"Mapped box error too large: {err:.4f} Å"

    # Boltzmann thermodynamic identities
    rt = GAS_CONSTANT_KCAL_MOL_K * DEFAULT_TEMPERATURE_K
    assert compute_boltzmann_dg([(-9.0, 0.5), (-9.0, 0.5)]) == pytest.approx(-9.0, abs=1e-4)
    assert compute_boltzmann_dg([(-9.0, 0.5)]) == pytest.approx(-9.0 + rt * math.log(2.0), abs=1e-4)
    assert compute_boltzmann_dg([]) == 0.0

    # Selectivity classification
    assert classify_selectivity(2, 2, 0.4) == "PAN_CONFORMATIONAL"
    assert classify_selectivity(2, 2, 2.5) == "MULTI_STATE_MODERATE"
    assert classify_selectivity(1, 2, None) == "STATE_SELECTIVE"


class _ConformationSelectiveOracle(BaseEngine):
    """Oracle assigning conformation-dependent scores to test PAN vs STATE_SELECTIVE fusion."""

    manifest = EngineManifest(
        name="ens_oracle",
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
        rec_text = Path(receptor_pdbqt).read_text(encoding="utf-8", errors="replace")
        is_hydrated = "HOH" in rec_text
        lig_text = Path(ligand_pdbqt).read_text(encoding="utf-8", errors="replace")
        n_arom = sum(
            1
            for ln in lig_text.splitlines()
            if ln.startswith(("ATOM  ", "HETATM")) and ln.rstrip().endswith(" A")
        )
        n_o = sum(
            1
            for ln in lig_text.splitlines()
            if ln.startswith(("ATOM  ", "HETATM")) and ln.rstrip().endswith(" OA")
        )
        # Biphenyl (n_arom>=12): strong in BOTH conformations -> PAN_CONFORMATIONAL
        # Polar acid (n_o>=2): only strong in hydrated state (-9.4 vs -5.5) -> MULTI_STATE_MODERATE
        if n_arom >= 12:
            aff = -9.6 if is_hydrated else -9.4
        elif n_o >= 2:
            aff = -9.4 if is_hydrated else -5.5
        else:
            aff = -5.8 if is_hydrated else -5.6

        shifted: list[str] = []
        for ln in lig_text.splitlines():
            if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
                x = float(ln[30:38]) + box.center[0]
                y = float(ln[38:46]) + box.center[1]
                z = float(ln[46:54]) + box.center[2]
                shifted.append(f"{ln[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{ln[54:]}")
            else:
                shifted.append(ln)
        (work_dir / "out.pdbqt").write_text(
            f"MODEL 1\nREMARK VINA RESULT:   {aff:.3f}      0.000      0.000\n"
            + "\n".join(shifted).rstrip()
            + "\nENDMDL\n",
            encoding="utf-8",
        )
        return DockResult(
            engine=self.manifest.name,
            engine_version=self.manifest.version,
            params=params,
            box=box,
            poses=[Pose(index=1, affinity=aff, rmsd_lb=0.0, rmsd_ub=0.0)],
            log="ok",
            run_dir=str(work_dir),
        )


def test_p2_2_ensemble_screen_both_modes_and_mcp_16_tools(tmp_path: Path) -> None:
    src = FIXTURES_DIR / "1HSG.pdb"
    rot_pdb, _r, _t = _rotate_translate_pdb(src, tmp_path / "1HSG_hydrated.pdb")
    # Build two prepared receptors: dry vs explicitly hydrated (so oracle sees HOH)
    rec_dry = prepare_receptor(src.read_bytes(), "1HSG.pdb", tmp_path / "rec_dry", keep_waters="none")
    center = rec_dry.cocrystal_ligands[0].center
    rec_hyd = prepare_receptor(
        rot_pdb.read_bytes(),
        "1HSG_hydrated.pdb",
        tmp_path / "rec_hyd",
        keep_waters="A:324",
    )

    smi = tmp_path / "ens_pool.smi"
    smi.write_text(
        "c1ccc(-c2ccccc2)cc1 Biphenyl\n"
        "CC(=O)O AceticAcid\n"
        "CCO Ethanol\n"
        "c1ccccc1 Benzene\n",
        encoding="utf-8",
    )

    # 1. mode="screen" (shared library prep)
    ens_dir = tmp_path / "ens_screen_out"
    manifest = run_ensemble_screen(
        receptors=[("dry", Path(rec_dry.pdbqt_path)), ("hydrated", Path(rec_hyd.pdbqt_path))],
        library_path=smi,
        ref_box=Box(center=center, size=(22.5, 22.5, 22.5)),
        out_dir=ens_dir,
        mode="screen",
        engine=_ConformationSelectiveOracle(),
        tcm_mode=False,
        posecheck_gate="warn",
        seed=42,
    )
    assert manifest["shared_library_id"] is not None
    assert manifest["n_conformations"] == 2
    assert manifest["n_fused_ligands"] == 4
    assert (ens_dir / "ensemble_results.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    assert (ens_dir / "cross_validation_matrix.csv").is_file()
    assert (ens_dir / "ensemble_manifest.json").is_file()
    assert len(list((ens_dir / "best_poses").glob("pose_*"))) >= 1

    with (ens_dir / "ensemble_results.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["Ligand_Name"] == "Biphenyl"
    assert rows[0]["Selectivity_Class"] == "PAN_CONFORMATIONAL"
    by_name = {r["Ligand_Name"]: r for r in rows}
    assert by_name["AceticAcid"]["Selectivity_Class"] == "MULTI_STATE_MODERATE"
    assert by_name["AceticAcid"]["Best_Conformation"] == "hydrated"

    # 2. mode="al-screen"
    ens_al_dir = tmp_path / "ens_al_out"
    m_al = run_ensemble_screen(
        receptors=[("dry", Path(rec_dry.pdbqt_path)), ("hydrated", Path(rec_hyd.pdbqt_path))],
        library_path=smi,
        ref_box=Box(center=center, size=(22.5, 22.5, 22.5)),
        out_dir=ens_al_dir,
        mode="al-screen",
        engine=_ConformationSelectiveOracle(),
        init_batch_size=2,
        batch_per_round=2,
        max_rounds=1,
        tcm_mode=False,
        posecheck_gate="warn",
        plateau_patience=0,
        seed=42,
    )
    assert m_al["mode"] == "al-screen"
    assert m_al["n_fused_ligands"] == 4
    assert (ens_al_dir / "ensemble_results.csv").is_file()

    # 3. MCP 16-tool contract & argv builder
    assert len(MCP_TOOLS) == 16
    names = {t["name"] for t in MCP_TOOLS}
    assert {"dockstudio_ensemble_screen", "dockstudio_ensemble_screen_start"} <= names
    argv = _build_ensemble_screen_argv(
        {
            "receptors": ["a=a.pdb", "b=b.pdb"],
            "library_path": "lib.smi",
            "box_center": "1,2,3",
            "out_dir": "out",
            "keep_waters": "pocket",
            "mode": "al-screen",
            "surrogate_model": "tanimoto_gp",
        }
    )
    assert argv.count("--receptor") == 2
    assert "--keep-waters" in argv and "pocket" in argv
    assert "--surrogate" in argv and "tanimoto_gp" in argv
