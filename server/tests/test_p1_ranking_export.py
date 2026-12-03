"""P1-8 export layer: dual-track ranking, aglycone split and CSV hardening.

The MKK4 delivery table could not be trusted as a leaderboard:

* ``Rank`` was the ECR composite rank but read like an affinity rank, so the top
  row could be the 7th-best binder;
* 797 TCM aglycones and 797 parent glycosides shared one ranked list, letting the
  aglycones push every parent out of the visible top even when the parent was the
  better molecule (the "same compound counted twice" failure mode);
* a purely numeric-looking id (``40091e33``) was rewritten by Excel as
  ``4.01E+37``, silently destroying the join key to every other delivery table.

This module pins the export contract:

* the legacy columns keep their exact names **and order**; P1 columns are appended;
* ``Track`` is ``parent|aglycone`` and ``Rank_By_Affinity`` / ``Rank_By_ECR``
  restart at 1 in each track (both consecutive, 1..N);
* ``Rank`` is the ECR composite rank and says so in the header note / README;
* the file is UTF-8 **with BOM** + ``csv.QUOTE_ALL``, ids round-trip unchanged,
  numeric cells still parse with ``float()``, and text ids stay
  formula-injection neutralised without the unparseable ``="id"`` trick.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pytest

from dockstudio.core.screen_runner import (
    SCREENING_RESULTS_CSV_COLUMNS,
    assign_dual_track_ranks,
    export_screening_results_csv,
    pains_clean_from_alerts,
)
from dockstudio.models import ScreeningCandidateRow

BOM = b"\xef\xbb\xbf"

#: The exact pre-P1 column list.  If a future change renames, drops or reorders
#: one of these, existing ``verify`` runs and every external consumer break.
LEGACY_COLUMNS: tuple[str, ...] = (
    "Rank",
    "Ligand_ID",
    "Ligand_Name",
    "Derivative_Type",
    "Parent_ID",
    "Affinity_Mean_kcal_mol",
    "Affinity_Std",
    "Affinity",
    "Pose_RMSD_Seed_A",
    "SILE",
    "LE",
    "LLE",
    "Strain_Energy_kcal_mol",
    "CNN_Score",
    "CNN_Affinity",
    "Anchor_Match_Ratio",
    "PoseBusters_OK",
    "ECR_Score",
    "ECR_Rank",
    "Cluster_ID",
    "Is_Cluster_Rep",
    "Alerts",
    "InChIKey",
    "SMILES",
    "Affinity_Corrected",
    "Best_Pose_Path",
)


def _row(ligand_id: str, **kw) -> ScreeningCandidateRow:
    return ScreeningCandidateRow(ligand_id=ligand_id, **kw)


def _read(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


@pytest.fixture()
def dual_track_rows() -> list[ScreeningCandidateRow]:
    """Three parent molecules and two aglycones with *deliberately crossed* scores.

    The aglycones bind better than every parent and also carry the better ECR
    scores.  If the two tracks shared one ranked list, all parent ranks would be
    shifted by the two aglycones (3,4,5 instead of 1,2,3) - exactly the bug this
    test guards against.
    """
    return [
        # parents: affinity order P_C (-9.9) < P_A (-9.1) < P_B (-8.4)
        _row(
            "P_A",
            ligand_name="Parent A",
            derivative_type="original",
            affinity_mean=-9.1,
            sile=2.0,
            ecr_score=0.70,
            ecr_rank=3,
        ),
        _row(
            "P_B",
            ligand_name="Parent B",
            derivative_type="original",
            affinity_mean=-8.4,
            sile=1.7,
            ecr_score=0.55,
            ecr_rank=5,
        ),
        _row(
            "P_C",
            ligand_name="Parent C",
            derivative_type="original",
            affinity_mean=-9.9,
            sile=2.2,
            ecr_score=0.60,
            ecr_rank=4,
        ),
        # aglycones: A_2 (-11.0) binds better than A_1 (-10.4)
        _row(
            "A_1",
            ligand_name="Aglycone 1",
            derivative_type="aglycone",
            parent_id="P_A",
            affinity_mean=-10.4,
            sile=2.5,
            ecr_score=0.95,
            ecr_rank=1,
        ),
        _row(
            "A_2",
            ligand_name="Aglycone 2",
            derivative_type="aglycone",
            parent_id="P_C",
            affinity_mean=-11.0,
            sile=2.8,
            ecr_score=0.90,
            ecr_rank=2,
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Byte-level CSV hardening
# ---------------------------------------------------------------------------


def test_csv_starts_with_utf8_bom(tmp_path: Path, dual_track_rows) -> None:
    """Excel needs the BOM or the first header becomes ``\\ufeffRank``."""
    out = export_screening_results_csv(dual_track_rows, tmp_path / "screening_results.csv")
    raw = out.read_bytes()
    assert raw.startswith(BOM), raw[:8]
    # The BOM is exactly one, not doubled.
    assert not raw.startswith(BOM + BOM)
    # And it decodes back to the plain header name.
    assert raw[3:].split(b"\r\n", 1)[0].split(b",")[0].strip(b'"') == b"Rank"


def test_every_field_is_quoted_quote_all(tmp_path: Path, dual_track_rows) -> None:
    """``QUOTE_ALL`` keeps numeric-looking ids as text for Excel."""
    out = export_screening_results_csv(dual_track_rows, tmp_path / "screening_results.csv")
    text = out.read_text(encoding="utf-8-sig")
    lines = [line for line in text.splitlines() if line]
    assert len(lines) == len(dual_track_rows) + 1
    for line in lines:
        fields = next(csv.reader([line]))
        assert len(fields) == len(SCREENING_RESULTS_CSV_COLUMNS), line
        # QUOTE_ALL renders every field quoted, so re-serialising the parsed
        # fields must reproduce the line byte-for-byte.  A single bare cell
        # (the pre-P1 ``40091e33`` failure mode) breaks this equality.
        quoted = ",".join('"' + field.replace('"', '""') + '"' for field in fields)
        assert line == quoted, line
        assert line.startswith('"') and line.endswith('"'), line


def test_ids_round_trip_without_scientific_notation(tmp_path: Path) -> None:
    """``40091e33`` must survive as text - Excel would otherwise store 4.01E+37."""
    rows = [
        _row("40091e33", ligand_name="Numeric-looking id", affinity_mean=-9.0, ecr_score=0.5),
        _row("40091e34_aglycone", derivative_type="aglycone", affinity_mean=-8.0, ecr_score=0.4),
        _row("00012345", ligand_name="Leading zeros", affinity_mean=-7.0, ecr_score=0.3),
    ]
    out = export_screening_results_csv(rows, tmp_path / "screening_results.csv")
    header, data = _read(out)
    assert header == list(SCREENING_RESULTS_CSV_COLUMNS)
    assert [r["Ligand_ID"] for r in data] == ["40091e33", "40091e34_aglycone", "00012345"]
    # No ``="id"`` trick: the cell content is the bare id, not a formula wrapper.
    for r in data:
        assert not r["Ligand_ID"].startswith("=")
        assert '"=' not in r["Ligand_ID"]
        assert r["Ligand_ID"] == r["Ligand_ID"].strip()


def test_formula_injection_still_neutralised_but_negative_numbers_are_not(
    tmp_path: Path,
) -> None:
    """Text ids keep ``_csv_safe``; numeric cells stay numeric (no leading quote)."""
    rows = [
        _row(
            "=1+1",
            ligand_name="+MALICIOUS",
            derivative_type="-TAUTOMER",
            parent_id="@PARENT",
            affinity_mean=-8.5,
            affinity_std=0.2,
            sile=1.8,
            le=0.45,
            lle=2.1,
            strain_energy=1.2,
            ecr_score=0.5,
            alerts=["=ALERT1"],
            smiles="=SMILES",
        ),
        _row("LIG_2", affinity_mean=-7.5, sile=1.5, ecr_score=0.4),
    ]
    out = export_screening_results_csv(rows, tmp_path / "screening_results.csv")
    _, data = _read(out)
    first = data[0]
    assert first["Ligand_ID"] == "'=1+1"
    assert first["Ligand_Name"] == "'+MALICIOUS"
    assert first["Derivative_Type"] == "'-TAUTOMER"
    assert first["Parent_ID"] == "'@PARENT"
    assert first["Alerts"] == "'=ALERT1"
    assert first["SMILES"] == "'=SMILES"
    # Numeric columns must NOT be apostrophe-prefixed or they become text.
    for column in (
        "Affinity_Mean_kcal_mol",
        "Affinity_Std",
        "Affinity",
        "SILE",
        "LE",
        "LLE",
        "Strain_Energy_kcal_mol",
        "ECR_Score",
    ):
        assert not first[column].startswith("'"), (column, first[column])
        float(first[column])  # must parse


def test_numeric_columns_are_fixed_decimal_and_floatable(tmp_path: Path, dual_track_rows) -> None:
    """Every numeric cell must be a plain fixed-decimal number readable by ``float()``."""
    out = export_screening_results_csv(dual_track_rows, tmp_path / "screening_results.csv")
    _, data = _read(out)
    numeric_columns = (
        "Affinity_Mean_kcal_mol",
        "Affinity_Std",
        "Affinity",
        "SILE",
        "LE",
        "LLE",
        "Strain_Energy_kcal_mol",
        "Anchor_Match_Ratio",
        "ECR_Score",
        "Rank_By_Affinity",
        "Rank_By_ECR",
    )
    for row in data:
        for column in numeric_columns:
            value = row[column]
            assert value != "", (row["Ligand_ID"], column)
            assert not re.search(r"[eE][+-]?\d", value), (column, value)  # no exponent form
            float(value)
    # Fixed decimals, not repr() artefacts.
    assert re.fullmatch(r"-?\d+\.\d{3}", data[0]["Affinity_Mean_kcal_mol"])
    assert re.fullmatch(r"-?\d+\.\d{4}", data[0]["SILE"])


# ---------------------------------------------------------------------------
# 2. Column contract: legacy columns are a prefix of the new header
# ---------------------------------------------------------------------------


def test_legacy_columns_are_a_subset_and_keep_their_order() -> None:
    header = list(SCREENING_RESULTS_CSV_COLUMNS)
    assert tuple(header[: len(LEGACY_COLUMNS)]) == LEGACY_COLUMNS, (
        "the legacy columns must stay an unchanged prefix of the header"
    )
    # Every legacy name appears exactly once.
    for name in LEGACY_COLUMNS:
        assert header.count(name) == 1, name
    # Every P1-8 requirement is present and appended after the legacy block.
    for name in (
        "Track",
        "Rank_By_Affinity",
        "Rank_By_ECR",
        "PAINS_Clean",
        "Is_Clean_Cluster_Rep",
        "PLIP_HBonds",
        "PLIP_Anchor_HBonds",
        "PLIP_Hydrophobic",
        "PLIP_Pi_SaltBridge",
    ):
        assert name in header, name
        assert header.index(name) >= len(LEGACY_COLUMNS), name


def test_written_header_matches_the_declared_constant(tmp_path: Path, dual_track_rows) -> None:
    out = export_screening_results_csv(dual_track_rows, tmp_path / "screening_results.csv")
    header, _ = _read(out)
    assert tuple(header) == SCREENING_RESULTS_CSV_COLUMNS


# ---------------------------------------------------------------------------
# 3. Dual-track ranking
# ---------------------------------------------------------------------------


def test_track_values_are_parent_or_aglycone(tmp_path: Path, dual_track_rows) -> None:
    out = export_screening_results_csv(dual_track_rows, tmp_path / "screening_results.csv")
    _, data = _read(out)
    tracks = {row["Ligand_ID"]: row["Track"] for row in data}
    assert set(tracks.values()) <= {"parent", "aglycone"}
    assert tracks["P_A"] == tracks["P_B"] == tracks["P_C"] == "parent"
    assert tracks["A_1"] == tracks["A_2"] == "aglycone"


def test_rank_by_affinity_is_per_track_and_consecutive(tmp_path: Path, dual_track_rows) -> None:
    out = export_screening_results_csv(dual_track_rows, tmp_path / "screening_results.csv")
    _, data = _read(out)
    parents = [r for r in data if r["Track"] == "parent"]
    aglycones = [r for r in data if r["Track"] == "aglycone"]

    # Parent track: P_C (-9.9) best, then P_A (-9.1), then P_B (-8.4).
    parent_ranks = {r["Ligand_ID"]: int(r["Rank_By_Affinity"]) for r in parents}
    assert parent_ranks == {"P_C": 1, "P_A": 2, "P_B": 3}
    # Aglycone track restarts at 1 - NOT 4/5 as a shared list would give.
    agly_ranks = {r["Ligand_ID"]: int(r["Rank_By_Affinity"]) for r in aglycones}
    assert agly_ranks == {"A_2": 1, "A_1": 2}

    # Consecutive per track: sorted values == 1..N with no gaps.
    for rows in (parents, aglycones):
        ranks = sorted(int(r["Rank_By_Affinity"]) for r in rows)
        assert ranks == list(range(1, len(rows) + 1)), ranks


def test_rank_by_ecr_is_per_track_and_consecutive(tmp_path: Path, dual_track_rows) -> None:
    out = export_screening_results_csv(dual_track_rows, tmp_path / "screening_results.csv")
    _, data = _read(out)
    parents = [r for r in data if r["Track"] == "parent"]
    aglycones = [r for r in data if r["Track"] == "aglycone"]

    parent_ecr = {r["Ligand_ID"]: int(r["Rank_By_ECR"]) for r in parents}
    assert parent_ecr == {"P_A": 1, "P_C": 2, "P_B": 3}
    agly_ecr = {r["Ligand_ID"]: int(r["Rank_By_ECR"]) for r in aglycones}
    assert agly_ecr == {"A_1": 1, "A_2": 2}

    for rows in (parents, aglycones):
        ranks = sorted(int(r["Rank_By_ECR"]) for r in rows)
        assert ranks == list(range(1, len(rows) + 1)), ranks


def test_rank_is_the_global_ecr_composite_not_the_affinity_rank(tmp_path: Path) -> None:
    """``Rank`` follows ``ECR_Rank`` even when that contradicts the affinity order.

    P_A is affinity #2 but ECR #1; ``Rank`` must be 1 (composite), while
    ``Rank_By_Affinity`` must be 2.  This is the documented "Rank is not affinity"
    contract, pinned so a future "fix" cannot silently swap the two.
    """
    rows = [
        _row("best_affinity", affinity_mean=-10.0, ecr_score=0.10, ecr_rank=2),
        _row("best_composite", affinity_mean=-8.0, ecr_score=0.90, ecr_rank=1),
    ]
    out = export_screening_results_csv(rows, tmp_path / "screening_results.csv")
    _, data = _read(out)
    by_id = {r["Ligand_ID"]: r for r in data}
    assert by_id["best_composite"]["Rank"] == "1"
    assert by_id["best_composite"]["ECR_Rank"] == "1"
    assert by_id["best_composite"]["Rank_By_Affinity"] == "2"
    assert by_id["best_affinity"]["Rank"] == "2"
    assert by_id["best_affinity"]["Rank_By_Affinity"] == "1"


def test_unphysical_affinity_is_unranked_not_last_place(tmp_path: Path) -> None:
    """A positive/999 "score" is a failed dock: rank 0, never a real position."""
    rows = [
        _row("ok", affinity_mean=-8.0, ecr_score=0.9, ecr_rank=1),
        _row("failed", affinity_mean=999.0, ecr_score=0.0, ecr_rank=2),
        _row("positive", affinity_mean=5.0, ecr_score=0.0, ecr_rank=3),
    ]
    out = export_screening_results_csv(rows, tmp_path / "screening_results.csv")
    _, data = _read(out)
    by_id = {r["Ligand_ID"]: r for r in data}
    assert by_id["ok"]["Rank_By_Affinity"] == "1"
    assert by_id["failed"]["Rank_By_Affinity"] == "0"
    assert by_id["positive"]["Rank_By_Affinity"] == "0"


def test_assign_dual_track_ranks_is_idempotent(dual_track_rows) -> None:
    """Running the assignment twice must not renumber or drift."""
    first = assign_dual_track_ranks(dual_track_rows)
    snapshot = [(c.ligand_id, c.track, c.rank_by_affinity, c.rank_by_ecr) for c in first]
    second = assign_dual_track_ranks(first)
    assert [(c.ligand_id, c.track, c.rank_by_affinity, c.rank_by_ecr) for c in second] == snapshot


def test_track_is_derived_from_derivative_type() -> None:
    """``derivative_type`` is the single source of truth for the track."""
    assert _row("a", derivative_type="original").track == "parent"
    assert _row("a", derivative_type="stereoisomer").track == "parent"
    assert _row("a", derivative_type="aglycone").track == "aglycone"


# ---------------------------------------------------------------------------
# 4. PAINS-Clean column
# ---------------------------------------------------------------------------


def test_pains_clean_flag_from_alerts() -> None:
    assert pains_clean_from_alerts([]) is True
    assert pains_clean_from_alerts(None) is True
    # Structural alerts make a molecule not clean.
    assert pains_clean_from_alerts(["catechol"]) is False
    assert pains_clean_from_alerts(["Catechol_Polyphenol"]) is False
    assert pains_clean_from_alerts(["Michael_acceptor_1"]) is False
    # Operational diagnostics are not chemistry: PoseCheck/GNINA/PLIP notes
    # must not make an otherwise clean molecule look dirty.
    assert pains_clean_from_alerts(["POSECHECK_bond_length: broken"]) is True
    assert pains_clean_from_alerts(["GNINA_CNN_MISSING:no cnn"]) is True
    assert pains_clean_from_alerts(["PLIP_UNAVAILABLE:no plip"]) is True
    assert pains_clean_from_alerts(["POSECHECK_x: y", "catechol"]) is False


def test_pains_clean_is_written_as_0_or_1(tmp_path: Path) -> None:
    rows = [
        _row("clean", affinity_mean=-8.0, alerts=[]),
        _row("dirty", affinity_mean=-7.0, alerts=["catechol"]),
    ]
    out = export_screening_results_csv(rows, tmp_path / "screening_results.csv")
    _, data = _read(out)
    by_id = {r["Ligand_ID"]: r for r in data}
    assert by_id["clean"]["PAINS_Clean"] == "1"
    assert by_id["dirty"]["PAINS_Clean"] == "0"
    # The clean-cluster-rep column exists and defaults to 0 until P1-12 fills it.
    assert by_id["clean"]["Is_Clean_Cluster_Rep"] == "0"


# ---------------------------------------------------------------------------
# 5. PLIP columns
# ---------------------------------------------------------------------------


def test_plip_columns_are_blank_until_plip_runs(tmp_path: Path, dual_track_rows) -> None:
    out = export_screening_results_csv(dual_track_rows, tmp_path / "screening_results.csv")
    _, data = _read(out)
    for row in data:
        for column in (
            "PLIP_HBonds",
            "PLIP_Anchor_HBonds",
            "PLIP_Hydrophobic",
            "PLIP_Pi_SaltBridge",
        ):
            assert row[column] == "", (row["Ligand_ID"], column)


def test_plip_counts_are_exported_as_integers(tmp_path: Path) -> None:
    rows = [
        _row(
            "with_plip",
            affinity_mean=-9.0,
            plip_hbonds=4,
            plip_anchor_hbonds=2,
            plip_hydrophobic=7,
            plip_pi_salt_bridge=3,
        )
    ]
    out = export_screening_results_csv(rows, tmp_path / "screening_results.csv")
    _, data = _read(out)
    first = data[0]
    assert first["PLIP_HBonds"] == "4"
    assert first["PLIP_Anchor_HBonds"] == "2"
    assert first["PLIP_Hydrophobic"] == "7"
    assert first["PLIP_Pi_SaltBridge"] == "3"
    for column in (
        "PLIP_HBonds",
        "PLIP_Anchor_HBonds",
        "PLIP_Hydrophobic",
        "PLIP_Pi_SaltBridge",
    ):
        int(first[column])


# ---------------------------------------------------------------------------
# 6. Old checkpoints keep loading (forward compatibility)
# ---------------------------------------------------------------------------


def test_candidate_row_without_new_fields_still_loads() -> None:
    """A P0 checkpoint dict has none of the P1 keys; it must construct unchanged."""
    legacy = {
        "rank": 1,
        "ligand_id": "LIG_1",
        "ligand_name": "Old row",
        "derivative_type": "aglycone",
        "affinity_mean": -8.2,
        "ecr_score": 0.5,
        "ecr_rank": 1,
        "alerts": ["catechol"],
    }
    row = ScreeningCandidateRow(**legacy)
    # ``track`` is derived even for legacy rows...
    assert row.track == "aglycone"
    # ...while the P1 columns stay at their neutral defaults.
    assert row.rank_by_affinity == 0
    assert row.rank_by_ecr == 0
    assert row.pains_clean is None
    assert row.is_clean_cluster_rep is False
    assert row.plip_hbonds is None
    # Round-trip through model_dump (the checkpoint serialisation) preserves them.
    again = ScreeningCandidateRow(**row.model_dump())
    assert again.track == "aglycone"
    assert again.pains_clean is None
