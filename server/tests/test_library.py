"""Ligand library ingestion: .sdf multi-mol / .smi / .csv + partial failures."""

from __future__ import annotations

import pytest

from dockstudio.core.orchestrator import PrepareRegistry
from dockstudio.models import PreparationError
from dockstudio.prep.library import prepare_library


def _sdf_block(name: str, chain: int = 1) -> str:
    """A 3-heavy-atom SDF block; ``chain`` lengthens the carbon chain to change the InChIKey.

    The default (``chain=1``) is ethanol.  Two blocks built with the *same* chain
    are the same molecule, which P0a-5 now deduplicates on a plain (non-TCM)
    library - so a multi-molecule test must vary ``chain`` to get distinct
    structures, exactly as a real library would.
    """
    carbons = ["    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0"]
    for i in range(chain):
        carbons.append(
            f"   {(i + 1) * 1.2:7.4f}    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0"
        )
    carbons.append(
        f"   {(chain + 1) * 1.2:7.4f}    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0"
    )
    n_atoms = len(carbons)
    bonds = ["  1  2  1  0  0  0  0"]
    for i in range(2, n_atoms):
        bonds.append(f"  {i}  {i + 1}  1  0  0  0  0")
    return (
        f"{name}\n"
        "  DockStudio\n\n"
        f"  {n_atoms}  {n_atoms - 1}  0  0  0  0  0  0  0  0999 V2000\n"
        + "\n".join(carbons)
        + "\n"
        + "\n".join(bonds)
        + "\nM  END\n$$$$\n"
    )


def _registry(settings) -> PrepareRegistry:
    return PrepareRegistry(settings)


def test_smi_library(settings) -> None:
    content = b"CCO ethanol\nCC(=O)O acetic_acid\nnot_a_smiles((( bad\nc1ccccc1 benzene\n"
    lib = prepare_library(content, "test.smi", _registry(settings), "小分子库")
    assert lib.name == "小分子库"
    assert len(lib.ligand_ids) == 3
    assert len(lib.failed) == 1
    assert lib.failed[0]["index"] == 2
    assert "smiles" in lib.failed[0]


def test_csv_library(settings) -> None:
    content = "id,smiles,mw\na,CCO,46\nb,c1ccccc1,78\nbad,垃圾,,\n".encode()
    lib = prepare_library(content, "test.csv", _registry(settings))
    assert len(lib.ligand_ids) == 2
    assert len(lib.failed) == 1


def test_csv_missing_smiles_col(settings) -> None:
    with pytest.raises(PreparationError, match="smiles"):
        prepare_library(b"a,b,c\n1,2,3\n", "x.csv", _registry(settings))


def test_sdf_multi_mol(settings) -> None:
    """Two *distinct* SDF records yield two ligands (multi-record parsing).

    ``chain`` differs so the two blocks are genuinely different molecules: since
    P0a-5, InChIKey dedup applies to non-TCM libraries too, so identical blocks
    would (correctly) collapse into one ligand - see
    ``test_sdf_identical_records_dedup_without_tcm_mode``.
    """
    content = (_sdf_block("molA") + _sdf_block("molB", chain=3)).encode("utf-8")
    lib = prepare_library(content, "multi.sdf", _registry(settings))
    assert len(lib.ligand_ids) == 2
    assert lib.n_dedup == 0
    assert not lib.failed


def test_sdf_identical_records_dedup_without_tcm_mode(settings) -> None:
    """Two byte-identical SDF records collapse on a plain library (P0a-5 dedup unbinding)."""
    content = (_sdf_block("molA") + _sdf_block("molA_copy")).encode("utf-8")
    lib = prepare_library(content, "dup.sdf", _registry(settings))

    assert lib.n_raw == 2
    assert lib.n_dedup == 1
    assert len(lib.ligand_ids) == 1
    assert lib.n_raw - lib.n_dedup == lib.n_ready
    # ...and the opt-out still restores both.
    kept = prepare_library(content, "dup.sdf", _registry(settings), dedup="none")
    assert kept.n_dedup == 0
    assert len(kept.ligand_ids) == 2


def test_bad_extension(settings) -> None:
    with pytest.raises(PreparationError, match=".sdf"):
        prepare_library(b"whatever", "x.pdb", _registry(settings))


def test_library_api(client) -> None:
    resp = client.post(
        "/api/prepare/library",
        files={"file": ("批量配体.smi", b"CCO ethanol\nc1ccccc1 benzene\n")},
    )
    assert resp.status_code == 201, resp.text
    lib = resp.json()
    assert len(lib["ligand_ids"]) == 2
    assert lib["failed"] == []
    # prepared ligands registered
    listing = client.get("/api/prepare/ligands").json()
    ids = {lig["id"] for lig in listing}
    assert set(lib["ligand_ids"]) <= ids
