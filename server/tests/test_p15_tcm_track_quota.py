"""P1.5 §9.2.5: TCM glycoside prototype vs aglycone dual-track quota."""

from __future__ import annotations

import csv
from pathlib import Path

from dockstudio.cli.commands.screen import resolve_tcm_track, resolve_tcm_track_quota
from dockstudio.core.screen_runner import (
    SCREENING_RESULTS_CSV_COLUMNS,
    assign_tcm_track_ranks,
    classify_tcm_track,
    export_screening_results_csv,
    select_with_tcm_track_quota,
)
from dockstudio.models import (
    TCM_TRACK_AGLYCONE,
    TCM_TRACK_DUAL,
    TCM_TRACK_GLYCOSIDE,
    TCM_TRACK_NON_GLYCOSIDE,
    LigandQCProfile,
    PreparedLigand,
    ScreeningCandidateRow,
)


def _lig(
    lid: str, *, derivative_type: str = "original", is_glycoside: bool = False
) -> PreparedLigand:
    return PreparedLigand(
        id=lid,
        name=lid,
        smiles="CCO",
        source="smiles",
        pdbqt_path="/tmp/fake.pdbqt",
        derivative_type=derivative_type,
        qc_profile=LigandQCProfile(is_glycoside=is_glycoside, heavy_atoms=20),
    )


def test_classify_tcm_track_and_cli_resolvers() -> None:
    assert classify_tcm_track(_lig("abc_glycoside", is_glycoside=True)) == TCM_TRACK_GLYCOSIDE
    assert (
        classify_tcm_track(_lig("abc_aglycone", derivative_type="aglycone")) == TCM_TRACK_AGLYCONE
    )
    assert classify_tcm_track(_lig("plain_mol")) == TCM_TRACK_NON_GLYCOSIDE

    assert resolve_tcm_track("dual") == TCM_TRACK_DUAL
    assert resolve_tcm_track_quota(None, tcm_mode=True) == 0.5
    assert resolve_tcm_track_quota(None, tcm_mode=False) == 0.0


def test_dual_track_quota_rescues_glycosides_even_when_aglycones_have_higher_sile() -> None:
    # 4 aglycones/plain with higher SILE (3.9..3.6), plus 2 real glycosides with
    # stronger raw affinity (-10.50, -10.38) but lower SILE (3.45, 3.40) due to N_heavy=31.
    rows = [
        {"ligand": _lig("agly_1", derivative_type="aglycone"), "affinity_mean": -9.2, "sile": 3.90},
        {"ligand": _lig("agly_2", derivative_type="aglycone"), "affinity_mean": -9.0, "sile": 3.80},
        {"ligand": _lig("plain_1"), "affinity_mean": -8.9, "sile": 3.70},
        {"ligand": _lig("plain_2"), "affinity_mean": -8.8, "sile": 3.60},
        {
            "ligand": _lig("quercetin_7_rha_glycoside", is_glycoside=True),
            "affinity_mean": -10.50,
            "sile": 3.45,
        },
        {
            "ligand": _lig("kaempferol_7_rha_glycoside", is_glycoside=True),
            "affinity_mean": -10.38,
            "sile": 3.40,
        },
    ]

    # Without quota (k=4), pure SILE drops both glycosides (0/4 glycosides).
    no_quota, _ = select_with_tcm_track_quota(rows, 4, tcm_track=TCM_TRACK_DUAL, quota=0.0)
    assert all("glycoside" not in r["ligand"].id for r in no_quota)

    # With dual quota=0.5 (k=4), 2 glycosides + 2 aglycone/other are guaranteed!
    selected, reps = select_with_tcm_track_quota(rows, 4, tcm_track=TCM_TRACK_DUAL, quota=0.5)
    selected_ids = {r["ligand"].id for r in selected}
    assert len(selected) == 4
    assert "quercetin_7_rha_glycoside" in selected_ids
    assert "kaempferol_7_rha_glycoside" in selected_ids
    assert len(reps) == 4

    # Track-only modes filter strictly.
    gly_only, _ = select_with_tcm_track_quota(rows, 4, tcm_track=TCM_TRACK_GLYCOSIDE, quota=0.5)
    assert [r["ligand"].id for r in gly_only] == [
        "quercetin_7_rha_glycoside",
        "kaempferol_7_rha_glycoside",
    ]
    agly_only, _ = select_with_tcm_track_quota(rows, 4, tcm_track=TCM_TRACK_AGLYCONE, quota=0.5)
    assert [r["ligand"].id for r in agly_only] == ["agly_1", "agly_2"]


def test_tcm_track_rank_and_csv_export_preserve_p18_columns(tmp_path: Path) -> None:
    ligs = {
        "q_glycoside": _lig("q_glycoside", is_glycoside=True),
        "k_glycoside": _lig("k_glycoside", is_glycoside=True),
        "q_aglycone": _lig("q_aglycone", derivative_type="aglycone"),
    }
    cands = [
        ScreeningCandidateRow(
            ligand_id="q_glycoside",
            derivative_type="original",
            affinity_mean=-10.50,
            ecr_score=0.91,
        ),
        ScreeningCandidateRow(
            ligand_id="k_glycoside",
            derivative_type="original",
            affinity_mean=-10.38,
            ecr_score=0.82,
        ),
        ScreeningCandidateRow(
            ligand_id="q_aglycone",
            derivative_type="aglycone",
            parent_id="q_glycoside",
            affinity_mean=-9.40,
            ecr_score=0.88,
        ),
    ]
    assign_tcm_track_ranks(cands, ligs, track_rep_ids={"q_glycoside", "q_aglycone"})
    out_csv = export_screening_results_csv(cands, tmp_path / "screening_results.csv")

    with open(out_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == SCREENING_RESULTS_CSV_COLUMNS
        by_id = {r["Ligand_ID"]: r for r in reader}

    assert by_id["q_glycoside"]["Track"] == "parent"  # P1-8 preserved
    assert by_id["q_glycoside"]["TCM_Track"] == "glycoside"
    assert by_id["q_glycoside"]["Track_Rank"] == "1"
    assert by_id["q_glycoside"]["Is_Track_Rep"] == "1"
    assert by_id["k_glycoside"]["TCM_Track"] == "glycoside"
    assert by_id["k_glycoside"]["Track_Rank"] == "2"
    assert by_id["k_glycoside"]["Is_Track_Rep"] == "0"
    assert by_id["q_aglycone"]["Track"] == "aglycone"
    assert by_id["q_aglycone"]["TCM_Track"] == "aglycone"
    assert by_id["q_aglycone"]["Track_Rank"] == "1"
    assert by_id["q_aglycone"]["Is_Track_Rep"] == "1"


def test_runner_tcm_quota_preserves_mass_conservation(tmp_path: Path) -> None:
    """Runner-level Tier-1/Tier-2 quota keeps mass conservation intact (is_conserved=True)."""
    from dockstudio.core.screen_runner import ScreeningRunner
    from dockstudio.engines.base import BaseEngine, EngineManifest
    from dockstudio.models import Box, DockParams, DockResult, Pose, ScreeningConfig
    from dockstudio.prep.ligand import prepare_ligand_from_smiles

    ligs: dict[str, PreparedLigand] = {}
    for i in range(4):
        lid = f"agly_{i}_aglycone"
        lig = prepare_ligand_from_smiles(
            "c1ccccc1O",
            name=f"agly_{i}",
            out_dir=tmp_path / lid,
            derivative_type="aglycone",
            ligand_id=lid,
        )
        lig = lig.model_copy(
            update={"qc_profile": LigandQCProfile(is_glycoside=False, heavy_atoms=7)}
        )
        ligs[lid] = lig
    for i in range(2):
        lid = f"gly_{i}_glycoside"
        lig = prepare_ligand_from_smiles(
            "C[C@@H]1O[C@@H](Oc2ccccc2)[C@H](O)[C@H](O)[C@H]1O",
            name=f"gly_{i}",
            out_dir=tmp_path / lid,
            derivative_type="original",
            ligand_id=lid,
        )
        lig = lig.model_copy(
            update={"qc_profile": LigandQCProfile(is_glycoside=True, heavy_atoms=17)}
        )
        ligs[lid] = lig

    rec_pdbqt = tmp_path / "rec.pdbqt"
    rec_pdbqt.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n",
        encoding="utf-8",
    )

    class _StubEngine(BaseEngine):
        manifest = EngineManifest(name="mock_vina", version="1.0.0", scoring_functions=["vina"])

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
            lid = Path(ligand_pdbqt).parent.name
            out_p = work_dir / "out.pdbqt"
            out_p.write_text(Path(ligand_pdbqt).read_text(encoding="utf-8"), encoding="utf-8")
            aff = -10.5 if "glycoside" in lid else -9.0
            return DockResult(
                engine="mock_vina",
                engine_version="1.0.0",
                params=params,
                box=box,
                poses=[Pose(index=1, affinity=aff)],
                log="",
                run_dir=str(work_dir),
            )

    cfg = ScreeningConfig(
        tcm_mode=True,
        tcm_track=TCM_TRACK_DUAL,
        tcm_track_quota=0.5,
        tier1_keep_ratio=0.5,
        tier1_affinity_ratio=0.0,
        tier1_max_candidates=4,
        tier2_keep_ratio=1.0,
        tier2_max_candidates=2,
        tier2_seeds=[42],
        enable_gnina_rescore=False,
        enable_plip_tier3=False,
        posecheck_gate="warn",
        box=Box(center=(0.0, 0.0, 0.0), size=(25.0, 25.0, 25.0)),
    )
    runner = ScreeningRunner(
        config=cfg,
        receptor_pdbqt=rec_pdbqt,
        ligands=ligs,
        out_dir=tmp_path / "run_out",
        engine=_StubEngine(),
    )
    report = runner.run()
    assert report.is_conserved is True
    assert len(report.candidates) == 2
    assert any(c.tcm_track == TCM_TRACK_GLYCOSIDE for c in report.candidates)
