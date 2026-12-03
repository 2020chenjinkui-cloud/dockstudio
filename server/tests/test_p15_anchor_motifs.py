"""P1.5 §9.2.1: Multi-dentate synergistic PLIP motif scoring (Bidentate Motif Bonus)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from click.testing import CliRunner

from dockstudio.analysis.scoring_rigor import BIDENTATE_PARTIAL_CAP, evaluate_anchor_motifs
from dockstudio.cli.commands.screen import screen_cli
from dockstudio.core.screen_runner import (
    SCREENING_RESULTS_CSV_COLUMNS,
    export_screening_results_csv,
)
from dockstudio.models import (
    Interaction,
    ScreeningCandidateRow,
    ScreeningConfig,
    parse_anchor_motifs,
)


def test_parse_anchor_motifs_supports_and_or_weights_and_rejects_bad_syntax() -> None:
    groups = parse_anchor_motifs("hinge=GLU179:A+MET181:A:hbond;cat@2.0=LYS131:A|ASP247:A:any")
    assert len(groups) == 2
    assert groups[0].name == "hinge"
    assert groups[0].operator == "and"
    assert groups[0].teeth == ["GLU179:A:hbond", "MET181:A:hbond"]
    assert groups[0].weight == pytest.approx(1.0)
    assert groups[1].name == "cat"
    assert groups[1].operator == "or"
    assert groups[1].teeth == ["LYS131:A:any", "ASP247:A:any"]
    assert groups[1].weight == pytest.approx(2.0)

    # Per-tooth type syntax also works.
    groups_per = parse_anchor_motifs("GLU179:A:hbond+MET181:A:hbond")
    assert groups_per[0].teeth == ["GLU179:A:hbond", "MET181:A:hbond"]

    # Reject mixed '+' and '|' in one group.
    with pytest.raises(ValueError, match="cannot mix"):
        parse_anchor_motifs("hinge=GLU179:A+MET181:A|ASP247:A:hbond")

    # Reject invalid residue name at parse time.
    with pytest.raises(ValueError, match="unknown residue"):
        parse_anchor_motifs("hinge=BOG999:A+MET181:A:hbond")


def test_cli_rejects_malformed_anchor_motifs_with_exit_2() -> None:
    runner = CliRunner()
    res = runner.invoke(
        screen_cli,
        ["--anchor-motifs", "hinge=GLU179:A+MET181:A|ASP247:A:hbond", "--non-interactive"],
    )
    assert res.exit_code == 2


def test_mkk4_golden_bidentate_vs_monodentate_separation() -> None:
    """4 MD bidentate winners score 1.0 vs 3 monodentate systems <= 0.35 (zero overlap)."""
    motif = "hinge=GLU179:A+MET181:A:hbond"

    bidentate_winners = {
        "Datiscetin": [
            Interaction(type="hbond", residue="GLU179:A", distance=2.85),
            Interaction(type="hbond", residue="MET181:A", distance=2.95),
        ],
        "(+)-Hecogenin": [
            Interaction(type="hbond", residue="GLU179:A", distance=2.90),
            Interaction(type="hbond", residue="MET181:A", distance=3.05),
        ],
        "Quercetin-7-rha": [
            Interaction(type="hbond", residue="GLU179:A", distance=2.83),
            Interaction(type="hbond", residue="MET181:A", distance=3.27),
        ],
        "Taxifolin-7-rha": [
            Interaction(type="hbond", residue="GLU179:A", distance=2.80),
            Interaction(type="hbond", residue="MET181:A", distance=3.28),
        ],
    }
    monodentate_systems = {
        "Cafestol": [Interaction(type="hbond", residue="MET181:A", distance=3.01)],
        "(+-)-Stylopine": [Interaction(type="hbond", residue="MET181:A", distance=3.10)],
        "Kaempferol-7-rha": [Interaction(type="hbond", residue="MET181:A", distance=2.84)],
    }

    bidentate_scores: list[float] = []
    for name, inters in bidentate_winners.items():
        score, hit, summary = evaluate_anchor_motifs(inters, motif)
        assert score == pytest.approx(1.0), (name, score)
        assert hit is True, (name, hit)
        assert "hinge:2/2(" in summary
        bidentate_scores.append(float(score))

    monodentate_scores: list[float] = []
    for name, inters in monodentate_systems.items():
        score, hit, summary = evaluate_anchor_motifs(inters, motif)
        assert score is not None and score <= BIDENTATE_PARTIAL_CAP + 1e-9, (name, score)
        assert hit is False, (name, hit)
        assert "hinge:1/2(" in summary
        monodentate_scores.append(float(score))

    assert min(bidentate_scores) > max(monodentate_scores)


def test_anchor_motifs_none_when_plip_unavailable_and_csv_serialises_columns(
    tmp_path: Path,
) -> None:
    score, hit, summary = evaluate_anchor_motifs(None, "hinge=GLU179:A+MET181:A:hbond")
    assert score is None
    assert hit is None
    assert summary == ""

    cfg = ScreeningConfig(anchor_motifs=["hinge=GLU179:A+MET181:A:hbond"])
    assert "GLU179:A" in cfg.anchor_residues
    assert "MET181:A" in cfg.anchor_residues

    rows = [
        ScreeningCandidateRow(
            ligand_id="measured",
            affinity_mean=-9.8,
            plip_motif_score=1.0,
            plip_bidentate_hit=True,
            plip_matched_motifs="hinge:2/2(GLU179:A,MET181:A)",
        ),
        ScreeningCandidateRow(
            ligand_id="unmeasured",
            affinity_mean=-8.5,
            plip_motif_score=None,
            plip_bidentate_hit=None,
            plip_matched_motifs="",
        ),
    ]
    out_csv = export_screening_results_csv(rows, tmp_path / "screening_results.csv")
    with open(out_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == SCREENING_RESULTS_CSV_COLUMNS
        data = {r["Ligand_ID"]: r for r in reader}

    assert data["measured"]["PLIP_Motif_Score"] == "1.0000"
    assert data["measured"]["PLIP_Bidentate_Hit"] == "1"
    assert "hinge:2/2" in data["measured"]["PLIP_Matched_Motifs"]
    assert data["unmeasured"]["PLIP_Motif_Score"] == ""
    assert data["unmeasured"]["PLIP_Bidentate_Hit"] == ""
