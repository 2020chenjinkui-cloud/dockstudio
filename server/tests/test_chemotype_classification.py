"""t7 ready-to-drop regression: ``classify_chemotype`` precedence.

**Do not copy into ``server/tests/`` before the fix lands** — every assertion
here fails on the current tree, which would turn the suite red for other owners.
In t7: apply the patch from ``lab_p0b6/classify_chemotype_fix.md`` first, then
move this file to ``server/tests/test_chemotype_classification.py``.

Contract (captain ruling, 2026-12-02):
``aglycone (derivative_type == "aglycone" OR id ends ``_aglycone``)
 > glycoside (qc_profile.is_glycoside OR id ends ``_glycoside``)
 > macrocycle (largest ring >= 12)
 > plain``

The defect this pins: the ring test used to sit inside ``if lig is not None`` and
**return**, so any ligand with a ``>= 12`` ring swallowed its id-suffix signal -
a macrocyclic glycoside counted as ``macrocycle``, and a ``*_aglycone`` id with
``derivative_type="original"`` counted as ``macrocycle`` instead of ``aglycone``.
"""

from __future__ import annotations

from collections import Counter

import pytest

from dockstudio.core.screen_runner import (
    CHEMOTYPE_AGLYCONE,
    CHEMOTYPE_GLYCOSIDE,
    CHEMOTYPE_MACROCYCLE,
    CHEMOTYPE_ORDER,
    CHEMOTYPE_PLAIN,
    classify_chemotype,
)
from dockstudio.models import LigandQCProfile, PreparedLigand

#: Glucose O-glycoside of cyclododecanol: a real sugar AND a 12-membered ring.
MACROCYCLIC_GLYCOSIDE = "OC[C@H]1O[C@@H](OC2CCCCCCCCCCC2)[C@H](O)[C@@H](O)[C@@H]1O"
#: Plain glucose (no macrocycle) - the metadata-light control.
PLAIN_GLYCOSIDE = "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O"
#: Bare 12-membered ring, no sugar.
CYCLODODECANE = "C1CCCCCCCCCCC1"


def _lig(
    ligand_id: str,
    smiles: str,
    *,
    derivative_type: str = "original",
    qc_profile: LigandQCProfile | None = None,
) -> PreparedLigand:
    return PreparedLigand(
        id=ligand_id,
        source="smiles",
        pdbqt_path=f"/nonexistent/{ligand_id}.pdbqt",
        smiles=smiles,
        derivative_type=derivative_type,
        qc_profile=qc_profile,
    )


CASES = [
    pytest.param(
        _lig("aaaaaaaa", PLAIN_GLYCOSIDE),
        CHEMOTYPE_PLAIN,
        id="metadata-light-no-suffix-plain-ring",
    ),
    pytest.param(
        _lig("bbbbbbbb_glycoside", PLAIN_GLYCOSIDE),
        CHEMOTYPE_GLYCOSIDE,
        id="metadata-light-glycoside-suffix",
    ),
    pytest.param(
        _lig("cccccccc_glycoside", PLAIN_GLYCOSIDE, qc_profile=LigandQCProfile(is_glycoside=False)),
        CHEMOTYPE_GLYCOSIDE,
        id="flag-false-suffix-plain-ring",
    ),
    # --- the two regressions the captain asked for -------------------------
    pytest.param(
        _lig(
            "dddddddd_glycoside",
            MACROCYCLIC_GLYCOSIDE,
            qc_profile=LigandQCProfile(is_glycoside=False),
        ),
        CHEMOTYPE_GLYCOSIDE,
        id="flag-false-glycoside-suffix-12-ring",
    ),
    pytest.param(
        _lig("eeeeeeee_aglycone", MACROCYCLIC_GLYCOSIDE),
        CHEMOTYPE_AGLYCONE,
        id="original-aglycone-suffix-12-ring",
    ),
    # --- controls ----------------------------------------------------------
    pytest.param(
        _lig(
            "ffffffff_glycoside",
            MACROCYCLIC_GLYCOSIDE,
            qc_profile=LigandQCProfile(is_glycoside=True),
        ),
        CHEMOTYPE_GLYCOSIDE,
        id="flag-true-glycoside-suffix-12-ring",
    ),
    pytest.param(_lig("gggggggg", CYCLODODECANE), CHEMOTYPE_MACROCYCLE, id="no-suffix-12-ring"),
    pytest.param(
        _lig("hhhhhhhh_aglycone", CYCLODODECANE, derivative_type="aglycone"),
        CHEMOTYPE_AGLYCONE,
        id="aglycone-derivative-type",
    ),
    pytest.param(
        _lig("iiiiiiii_aglycone", CYCLODODECANE),
        CHEMOTYPE_AGLYCONE,
        id="metadata-light-aglycone-suffix",
    ),
    pytest.param(
        # Explicit metadata must beat a contradictory id suffix.
        _lig(
            "jjjjjjjj_glycoside",
            MACROCYCLIC_GLYCOSIDE,
            derivative_type="aglycone",
            qc_profile=LigandQCProfile(is_glycoside=True),
        ),
        CHEMOTYPE_AGLYCONE,
        id="derivative-type-aglycone-beats-glycoside-suffix",
    ),
]


@pytest.mark.parametrize(("ligand", "expected"), CASES)
def test_classify_chemotype_precedence(ligand: PreparedLigand, expected: str) -> None:
    assert classify_chemotype(ligand, ligand.id) == expected


def test_classification_works_without_metadata() -> None:
    """``lig is None`` keeps the documented metadata-light behaviour."""
    assert classify_chemotype(None, "abc12345_glycoside") == CHEMOTYPE_GLYCOSIDE
    assert classify_chemotype(None, "abc12345_aglycone") == CHEMOTYPE_AGLYCONE
    assert classify_chemotype(None, "abc12345") == CHEMOTYPE_PLAIN


def test_class_counts_sum_to_input() -> None:
    """Every ligand is counted exactly once (the docstring's promise)."""
    ligs = [lig for lig, _ in ((p.values[0], p.values[1]) for p in CASES)]
    counts = Counter(classify_chemotype(lig, lig.id) for lig in ligs)
    assert sum(counts.values()) == len(ligs)
    assert set(counts) <= set(CHEMOTYPE_ORDER)


def test_funnel_by_chemotype_uses_the_same_classifier(tmp_path) -> None:
    """The exported table must agree with the classifier (no second copy of the rule)."""
    import csv

    from dockstudio.core.screen_runner import export_funnel_by_chemotype_csv

    ligs = {lig.id: lig for lig, _ in ((p.values[0], p.values[1]) for p in CASES)}
    out_path = tmp_path / "funnel_by_chemotype.csv"
    export_funnel_by_chemotype_csv({}, ligs, out_path)
    # The export is BOM + QUOTE_ALL (Excel/ID hardening), so parse it as CSV
    # instead of matching substrings.
    with out_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = {row["Chemotype"]: row for row in csv.DictReader(handle)}
    expected = Counter(classify_chemotype(lig, lig.id) for lig in ligs.values())
    assert set(rows) == set(CHEMOTYPE_ORDER), "one row per class, zero rows included"
    for chemotype in CHEMOTYPE_ORDER:
        assert int(rows[chemotype]["N_Input"]) == expected.get(chemotype, 0)
    assert sum(int(row["N_Input"]) for row in rows.values()) == len(ligs)
