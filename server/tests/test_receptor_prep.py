"""Unit tests for receptor preparation (1HSG) and the P0a-1 correctness gates.

Two layers:
  * pure-function tests (``_resolve_altlocs``, ``_missing_heavy_atoms``,
    ``_meeko_receptor_argv``, ``_count_pdbqt_polar_h``) -- no meeko/openbabel needed;
  * end-to-end ``prepare_receptor`` tests on 1HSG plus monkeypatched gate tests
    (HD=0 strict/non-strict, ``-n`` forwarding, incomplete side chains vs box).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dockstudio.models import Box, PreparationError
from dockstudio.prep import receptor as R
from dockstudio.prep.receptor import (
    _count_pdbqt_polar_h,
    _meeko_receptor_argv,
    _missing_heavy_atoms,
    _parse_pdb,
    _resolve_altlocs,
    prepare_receptor,
)


# --------------------------------------------------------------------------- #
# helpers: hand-built PDB lines
# --------------------------------------------------------------------------- #
def _atom(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resseq: int,
    xyz: tuple[float, float, float],
    *,
    altloc: str = " ",
    occ: float | None = 1.0,
    element: str = "C",
) -> str:
    """Fixed-column PDB ATOM record, assembled by (start, width, value) so a test
    helper can never be off by one.  Columns (1-based): record 1-6, serial 7-11,
    name 13-16, altloc 17, resname 18-20, chain 22, resseq 23-26, icode 27,
    x/y/z 31-54, occ 55-60, bfac 61-66, element 77-78."""
    cols = [" "] * 80
    cols[0:6] = list("ATOM  ")
    cols[6:11] = list(f"{serial:5d}")
    cols[12:16] = list(f"{name[:4]:<4s}")
    cols[16:17] = list(altloc[:1] or " ")
    cols[17:20] = list(f"{resname[:3]:>3s}")
    cols[20:21] = " "  # col 21 is always blank
    cols[21:22] = list((chain or " ")[:1])
    cols[22:26] = list(f"{resseq:4d}")
    cols[30:38] = list(f"{xyz[0]:8.3f}")
    cols[38:46] = list(f"{xyz[1]:8.3f}")
    cols[46:54] = list(f"{xyz[2]:8.3f}")
    cols[54:60] = list(f"{(occ if occ is not None else 1.0):6.2f}")
    cols[60:66] = list(f"{0.0:6.2f}")
    cols[76:78] = list(f"{element[:2]:>2s}")
    return "".join(cols)


def _altloc_pdb() -> str:
    """GLU A 352 in two conformers (A occ 0.45, B occ 0.55) + one plain ALA."""
    lines = [_atom(1, "N", "GLU", "A", 352, (1.0, 2.0, 3.0))]
    # conformer A (lower occupancy): 9 heavy atoms
    for i, nm in enumerate(["CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2", "N"]):
        lines.append(_atom(10 + i, nm, "GLU", "A", 352, (1.0 + i, 2.0, 3.0), altloc="A", occ=0.45))
    # conformer B (higher occupancy): 9 heavy atoms
    for i, nm in enumerate(["CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2", "N"]):
        lines.append(_atom(20 + i, nm, "GLU", "A", 352, (5.0 + i, 2.0, 3.0), altloc="B", occ=0.55))
    lines.append(_atom(30, "CA", "ALA", "A", 353, (9.0, 9.0, 9.0)))
    lines.append("END")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# baseline (unchanged behaviour)
# --------------------------------------------------------------------------- #
def _pdbqt_line(serial: int, name: str, atype: str, charge: str = "+0.000") -> str:
    """PDBQT line in meeko's exact 79-col layout (partial charge 71-76, atom type 78-79).

    Mirrors a real ``mk_prepare_receptor`` line:
    ``ATOM     17 HE22 GLN A   2      31.021  37.685  -2.970  1.00  0.00    +0.159 HD``
    """
    return (
        f"ATOM  {serial:5d} {name[:4]:<4s} MET A 129      "
        f"1.000   2.000   3.000  1.00  0.00    {charge:>6s}  {atype:>2s}"
    )


def test_prepare_1hsg(hsg_pdb_bytes: bytes, tmp_path: Path) -> None:
    rec = prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path)
    assert rec.chains == ["A", "B"]
    assert Path(rec.pdbqt_path).is_file()
    assert Path(rec.pdbqt_path).stat().st_size > 0
    assert Path(rec.original_path).is_file()

    mk1 = [c for c in rec.cocrystal_ligands if c.resname == "MK1"]
    assert len(mk1) == 1
    c = mk1[0]
    assert c.n_atoms >= 5
    # MK1 centroid near the known 1HSG active site
    assert c.center[0] == pytest.approx(13.07, abs=0.5)
    assert c.center[1] == pytest.approx(22.47, abs=0.5)
    assert c.center[2] == pytest.approx(5.56, abs=0.5)

    # waters must be stripped from the cleaned PDB
    clean = Path(rec.original_path).parent / "receptor_clean.pdb"
    assert clean.is_file()
    assert "HOH" not in clean.read_text(encoding="utf-8")

    # P0a-1: a successfully prepared receptor must carry polar hydrogens, and the
    # new provenance fields must be present without disturbing the legacy ones.
    assert rec.n_polar_h is not None and rec.n_polar_h > 0
    assert _count_pdbqt_polar_h(Path(rec.pdbqt_path)) == rec.n_polar_h
    # 1HSG has two histidines; geometry decides A:69 and leaves B:69 unresolved.
    assert rec.his_states == "A:69=HID" and rec.his_states_source == "inferred"
    assert rec.altloc_resolved == []  # 1HSG has no altlocs
    assert any("histidine protonation" in w for w in rec.warnings)
    # serialisation round-trip (new fields are Optional, old payloads unaffected)
    data = rec.model_dump()
    assert {"his_states", "altloc_resolved", "n_polar_h", "his_states_source"} <= set(data)


def test_mmcif_rejected(tmp_path: Path) -> None:
    with pytest.raises(PreparationError, match="mmCIF"):
        prepare_receptor(b"data_x", "x.cif", tmp_path)


def test_no_atom_records(tmp_path: Path) -> None:
    with pytest.raises(PreparationError):
        prepare_receptor(b"HEADER    nothing here\nEND\n", "x.pdb", tmp_path)


# --------------------------------------------------------------------------- #
# pure functions
# --------------------------------------------------------------------------- #
def test_altloc_resolution() -> None:
    """Highest-occupancy conformer wins per residue; ties keep 'A'; plain atoms untouched."""
    records = _parse_pdb(_altloc_pdb())
    assert len(records) == 20
    kept, warnings = _resolve_altlocs(records)
    # plain N + 9 B atoms + plain ALA = 11; the 9 'A' atoms are gone
    assert len(kept) == 11
    assert not any(r.altloc == "A" for r in kept)
    assert all(r.altloc == "B" for r in kept if r.altloc)
    assert len(warnings) == 1
    w = warnings[0]
    assert w.startswith("altloc resolved: GLU A 352 kept B (occ 0.55), dropped A (9 atoms)")
    assert R._altloc_resolved_summary(warnings) == ["GLU:A:352=B"]

    # equal occupancy -> keep A
    tie = "\n".join(
        [
            _atom(1, "CA", "GLU", "A", 10, (0.0, 0.0, 0.0), altloc="A", occ=0.5),
            _atom(2, "CA", "GLU", "A", 10, (1.0, 0.0, 0.0), altloc="B", occ=0.5),
            "END",
        ]
    )
    kept_tie, w_tie = _resolve_altlocs(_parse_pdb(tie))
    assert [r.altloc for r in kept_tie] == ["A"]
    assert len(w_tie) == 1 and "kept A" in w_tie[0] and "dropped B" in w_tie[0]

    # no altlocs -> untouched, no warnings
    plain = _parse_pdb(_atom(1, "CA", "ALA", "A", 1, (0.0, 0.0, 0.0)) + "\nEND\n")
    kept_plain, w_plain = _resolve_altlocs(plain)
    assert kept_plain == plain and w_plain == []


def test_altloc_resolved_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """prepare_receptor strips the lower-occupancy conformer before writing the PDBs."""
    dummy = _pdbqt_line(1, "N", "N", "-0.300") + "\n" + _pdbqt_line(2, "H", "HD", "+0.159") + "\n"

    def fake_run(addh_pdb: Path, out_pdbqt: Path, *a, **k):
        out_pdbqt.write_text(dummy, encoding="utf-8")

    monkeypatch.setattr(
        R, "_add_hydrogens", lambda src, dst: dst.write_text("REMARK\n", encoding="utf-8")
    )
    monkeypatch.setattr(R, "_run_meeko_receptor", fake_run)
    monkeypatch.setattr(R, "_missing_heavy_atoms", lambda records: [])
    rec = prepare_receptor(_altloc_pdb().encode(), "altloc.pdb", tmp_path)
    rec_dir = Path(rec.original_path).parent
    # 9 conformer-B atoms (kept) + plain N + ALA CA = 11 ATOM lines; conformer A is gone.
    # Assert on parsed records, not on raw substrings (column padding differs by name).
    protein = _parse_pdb((rec_dir / "receptor_protein.pdb").read_text(encoding="utf-8"))
    assert len(protein) == 11
    # The kept conformer's coordinates are B's, and the altloc column is blanked: meeko
    # rejects a whole structure that still carries an altloc label ("Residues with
    # alternate location: ['A:352']"), so the single kept conformer must be written as an
    # unlabelled one.  Conformer A's coordinates must not survive.
    assert not any(r.altloc for r in protein)
    assert sorted(round(r.x, 1) for r in protein) == sorted(
        [1.0] + [round(5.0 + i, 1) for i in range(9)] + [9.0]
    )
    # the same resolution flows into receptor_clean.pdb (what analysis/report read)
    clean = _parse_pdb((rec_dir / "receptor_clean.pdb").read_text(encoding="utf-8"))
    assert len(clean) == 11 and not any(r.altloc for r in clean)
    assert not any(abs(r.x - 1.0) < 0.05 and r.name == "CA" for r in clean)  # A's CA (x=1+i)
    # ... and into the cocrystal/chain bookkeeping (only chain A, one ALA after the GLU)
    assert rec.chains == ["A"]
    assert rec.altloc_resolved == ["GLU:A:352=B"]
    assert "altloc resolved: GLU A 352 kept B (occ 0.55), dropped A (9 atoms)" in rec.warnings


def test_missing_heavy_atoms() -> None:
    """Standard residues are compared against the reference heavy-atom inventory."""
    pdb = "\n".join(
        [
            _atom(1, "N", "ASN", "A", 10, (0.0, 0.0, 0.0), element="N"),
            _atom(2, "CA", "ASN", "A", 10, (1.0, 0.0, 0.0)),
            _atom(3, "C", "ASN", "A", 10, (2.0, 0.0, 0.0)),
            _atom(4, "O", "ASN", "A", 10, (3.0, 0.0, 0.0), element="O"),
            _atom(5, "CB", "ASN", "A", 10, (4.0, 0.0, 0.0)),
            # CG, OD1, ND2 missing -> 3
            _atom(6, "N", "GLY", "A", 11, (5.0, 0.0, 0.0), element="N"),
            _atom(7, "CA", "GLY", "A", 11, (6.0, 0.0, 0.0)),
            _atom(8, "C", "GLY", "A", 11, (7.0, 0.0, 0.0)),
            _atom(9, "O", "GLY", "A", 11, (8.0, 0.0, 0.0), element="O"),
            _atom(10, "H", "GLY", "A", 11, (9.0, 0.0, 0.0), element="H"),
            # non-standard residue is ignored even if tiny
            _atom(11, "C1", "MSE", "A", 12, (10.0, 0.0, 0.0)),
            "END",
        ]
    )
    assert _missing_heavy_atoms(_parse_pdb(pdb)) == [("ASN", "A", "10", 3)]
    # ALA with only CA present lacks N, C, O, CB -> 4
    assert _missing_heavy_atoms(
        _parse_pdb(_atom(1, "CA", "ALA", "A", 1, (0, 0, 0)) + "\nEND\n")
    ) == [("ALA", "A", "1", 4)]
    # complete residue -> nothing reported
    full = "\n".join(
        _atom(i, nm, "ALA", "A", 1, (float(i), 0.0, 0.0))
        for i, nm in enumerate(["N", "CA", "C", "O", "CB"], 1)
    )
    assert _missing_heavy_atoms(_parse_pdb(full)) == []


def test_meeko_argv_order_and_flags(tmp_path: Path) -> None:
    """``-n``/``-x`` precede ``-p`` (nargs='*') and are omitted when not requested."""
    base = _meeko_receptor_argv(Path("addH.pdb"), tmp_path / "rec.pdbqt", None)
    assert base == [
        "mk_prepare_receptor",
        "--read_pdb",
        "addH.pdb",
        "-o",
        str(tmp_path / "rec"),
        "-p",
        "--forgive_extra_bonds",
    ]
    assert "-n" not in base and "-x" not in base

    full = _meeko_receptor_argv(
        Path("addH.pdb"),
        tmp_path / "rec.pdbqt",
        "A:42",
        his_states="A:94,218,364=HIE",
        allow_bad_res=True,
    )
    p = full.index("-p")
    assert full.index("-n") < p and full[full.index("-n") + 1] == "A:94,218,364=HIE"
    assert full.index("-x") < p
    assert full[p + 1 :] == ["--forgive_extra_bonds", "-f", "A:42", "-j"]


def test_count_pdbqt_polar_h(tmp_path: Path) -> None:
    """HD counted at cols 78-79 only; plain 'H' (non-polar) and REMARK lines are not."""
    p = tmp_path / "r.pdbqt"
    lines = [
        _pdbqt_line(1, "N", "N", "-0.300"),
        _pdbqt_line(2, "H", "HD", "+0.159"),
        _pdbqt_line(3, "HH", "HD", "+0.159"),
        _pdbqt_line(4, "H", "H"),  # non-polar H must NOT count
        _pdbqt_line(5, "CA", "C"),
        "REMARK VINA RESULT:    -7.5",
    ]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert _count_pdbqt_polar_h(p) == 2
    p.write_text("REMARK nothing\n", encoding="utf-8")
    assert _count_pdbqt_polar_h(p) == 0


# --------------------------------------------------------------------------- #
# gates: monkeypatched meeko / addH
# --------------------------------------------------------------------------- #
_HD_ZERO_PDBQT = "\n".join([_pdbqt_line(1, "N", "N"), _pdbqt_line(2, "CA", "C")]) + "\n"
_H_WITH_PDBQT = _HD_ZERO_PDBQT + _pdbqt_line(3, "H", "HD", "+0.159") + "\n"


def _patch_gates(
    monkeypatch: pytest.MonkeyPatch,
    *,
    meeko_fails: bool,
    pdbqt_text: str,
    addh: bool = True,
) -> dict[str, object]:
    """Route both meeko and the OpenBabel fallback to a writer emitting ``pdbqt_text``.

    Returns a dict filled with the argv kwargs meeko received and whether the
    fallback ran (and on which input path).
    """
    seen: dict[str, object] = {"meeko_calls": [], "fallback_inputs": []}

    def fake_run(
        addh_pdb: Path, out_pdbqt: Path, flex_spec=None, his_states=None, allow_bad_res=False
    ):
        seen["meeko_calls"].append((addh_pdb.name, flex_spec, his_states, allow_bad_res))
        if meeko_fails:
            raise PreparationError("meeko receptor preparation failed: simulated")
        out_pdbqt.write_text(pdbqt_text, encoding="utf-8")

    def fake_obabel(pdb_path: Path, out_pdbqt: Path) -> None:
        seen["fallback_inputs"].append(pdb_path.name)  # type: ignore[attr-defined]
        out_pdbqt.write_text(pdbqt_text, encoding="utf-8")

    def fake_addh(src: Path, dst: Path) -> None:
        if addh:
            dst.write_text("REMARK addH\nEND\n", encoding="utf-8")

    monkeypatch.setattr(R, "_run_meeko_receptor", fake_run)
    monkeypatch.setattr(R, "_obabel_pdb_to_pdbqt", fake_obabel)
    monkeypatch.setattr(R, "_add_hydrogens", fake_addh)
    monkeypatch.setattr(R, "_missing_heavy_atoms", lambda records: [])
    return seen


def test_strict_blocks_openbabel_fallback(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """plan v2 §三: strict_receptor turns the Meeko->OpenBabel fallback into a blocker.

    Before P0a-1 the fallback only warned, which is how an H-free receptor could still
    reach docking; now the fallback never runs in strict mode and no PDBQT is written.
    """
    seen = _patch_gates(monkeypatch, meeko_fails=True, pdbqt_text=_HD_ZERO_PDBQT)
    with pytest.raises(PreparationError, match="strict_receptor is on.*fallback is disabled"):
        prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path)
    assert seen["fallback_inputs"] == []  # OpenBabel never ran
    assert len(seen["meeko_calls"]) == 1
    assert not list(tmp_path.rglob("receptor.pdbqt"))  # nothing half-baked left behind


def test_strict_blocks_fallback_even_when_addh_would_be_valid(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The blocker is the degradation itself, not the quality of the fallback output."""
    seen = _patch_gates(monkeypatch, meeko_fails=True, pdbqt_text=_H_WITH_PDBQT)
    with pytest.raises(PreparationError, match="fallback is disabled"):
        prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path)
    assert seen["fallback_inputs"] == []


def test_fallback_allowed_and_accepted_when_not_strict(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--no-strict-receptor: the fallback runs on the protonated PDB and HD>0 is accepted."""
    seen = _patch_gates(monkeypatch, meeko_fails=True, pdbqt_text=_H_WITH_PDBQT)
    rec = prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path, strict_receptor=False)
    assert seen["fallback_inputs"] == ["receptor_addH.pdb"]  # NOT receptor_protein.pdb
    assert rec.n_polar_h == 1
    assert any("OpenBabel fallback" in w for w in rec.warnings)


def test_hd_zero_raises_even_without_fallback(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 'successful' meeko run that still writes HD=0 is blocked too (gate is post-hoc)."""
    seen = _patch_gates(monkeypatch, meeko_fails=False, pdbqt_text=_HD_ZERO_PDBQT)
    with pytest.raises(PreparationError, match="0 polar hydrogens"):
        prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path)
    assert seen["fallback_inputs"] == []


def test_hd_zero_warns_when_not_strict(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_gates(monkeypatch, meeko_fails=True, pdbqt_text=_HD_ZERO_PDBQT)
    rec = prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path, strict_receptor=False)
    assert rec.n_polar_h == 0
    assert any("strict_receptor=False" in w and "0 polar hydrogens" in w for w in rec.warnings)
    assert any("OpenBabel fallback" in w for w in rec.warnings)


def test_fallback_refuses_without_addh(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """meeko failed AND protonation failed -> no H-free PDBQT may be written."""
    seen = _patch_gates(monkeypatch, meeko_fails=True, pdbqt_text=_HD_ZERO_PDBQT, addh=False)
    with pytest.raises(PreparationError, match="refusing to build an H-free PDBQT"):
        prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path, strict_receptor=False)
    assert seen["fallback_inputs"] == []  # never reached OpenBabel
    assert not any((Path(p)).name == "receptor.pdbqt" for p in tmp_path.rglob("receptor.pdbqt"))


def test_his_states_forwarded(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _patch_gates(monkeypatch, meeko_fails=False, pdbqt_text=_H_WITH_PDBQT)
    rec = prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path, his_states="A:94,218,364=HIE")
    assert seen["meeko_calls"] == [("receptor_protein.pdb", None, "A:94,218,364=HIE", False)]
    assert rec.his_states == "A:94,218,364=HIE" and rec.his_states_source == "explicit"
    assert any("A:94,218,364=HIE" in w and "meeko -n" in w for w in rec.warnings)
    # blank string is normalised to None (= not specified)
    seen["meeko_calls"].clear()
    rec2 = prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path / "second", his_states="   ")
    # blank == not specified, so the inference path takes over (it is NOT treated as explicit)
    assert seen["meeko_calls"][0][2] == "A:69=HID"
    assert rec2.his_states_source == "inferred"


def test_missing_sidechain_no_box_only_warns(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _patch_gates(monkeypatch, meeko_fails=False, pdbqt_text=_H_WITH_PDBQT)
    monkeypatch.setattr(
        R, "_missing_heavy_atoms", lambda records: [("ASN", "B", "275", 3), ("GLU", "B", "300", 4)]
    )
    rec = prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path)
    assert seen["meeko_calls"][0][3] is False  # -x NOT enabled without a box
    assert any("incomplete side chains" in w and "-x was NOT enabled" in w for w in rec.warnings)


def test_missing_sidechain_no_box_with_allow_bad_res_enables_x(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """plan v2 P0a-1: without a box, only an explicit allow_bad_res may enable -x."""
    seen = _patch_gates(monkeypatch, meeko_fails=False, pdbqt_text=_H_WITH_PDBQT)
    monkeypatch.setattr(R, "_missing_heavy_atoms", lambda records: [("GLN", "A", "327", 4)])
    rec = prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path, allow_bad_res=True)
    assert seen["meeko_calls"][0][3] is True  # -x enabled
    assert any(
        "allow_bad_res=True without a docking box" in w and "DELETE" in w for w in rec.warnings
    )


def test_missing_sidechain_outside_box_auto_allow_bad_res(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All incomplete residues >10 A from the box centre -> -x auto-enabled + warning."""
    seen = _patch_gates(monkeypatch, meeko_fails=False, pdbqt_text=_H_WITH_PDBQT)

    def fake_split(missing, records, box):
        return [], list(missing)

    monkeypatch.setattr(R, "_missing_heavy_atoms", lambda records: [("ASN", "B", "275", 3)])
    monkeypatch.setattr(R, "_split_missing_by_box", fake_split)
    box = Box(center=(13.0, 22.0, 5.0), size=(22.5, 22.5, 22.5))
    rec = prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path, box=box)
    assert seen["meeko_calls"][0][3] is True  # -x enabled
    assert any(">10 A outside" in w and "meeko -x enabled" in w for w in rec.warnings)


def test_missing_sidechain_inside_box_blocks_unless_allowed(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _patch_gates(monkeypatch, meeko_fails=False, pdbqt_text=_H_WITH_PDBQT)
    monkeypatch.setattr(R, "_missing_heavy_atoms", lambda records: [("ASN", "B", "275", 3)])

    def fake_split(missing, records, box):
        return list(missing), []

    monkeypatch.setattr(R, "_split_missing_by_box", fake_split)
    box = Box(center=(13.0, 22.0, 5.0), size=(22.5, 22.5, 22.5))
    with pytest.raises(
        PreparationError, match="incomplete side chains inside the docking box.*ASN B275"
    ):
        prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path, box=box)
    assert seen["meeko_calls"] == []  # blocked before meeko ran

    rec = prepare_receptor(
        hsg_pdb_bytes, "1HSG.pdb", tmp_path / "allowed", box=box, allow_bad_res=True
    )
    assert seen["meeko_calls"][0][3] is True
    assert any("inside the docking box" in w and "DELETE" in w for w in rec.warnings)


def test_split_missing_by_box_geometry() -> None:
    """Real geometry: residue at the box centre is inside, one at 30 A is outside."""
    pdb = "\n".join(
        [
            _atom(1, "N", "ASN", "A", 10, (0.0, 0.0, 0.0), element="N"),
            _atom(2, "CA", "ASN", "A", 10, (1.0, 0.0, 0.0)),
            _atom(3, "N", "ASN", "A", 20, (30.0, 0.0, 0.0), element="N"),
            _atom(4, "CA", "ASN", "A", 20, (31.0, 0.0, 0.0)),
            "END",
        ]
    )
    records = _parse_pdb(pdb)
    missing = _missing_heavy_atoms(records)
    assert {m[2] for m in missing} == {"10", "20"}
    inside, outside = R._split_missing_by_box(
        missing, records, Box(center=(0.0, 0.0, 0.0), size=(20, 20, 20))
    )
    assert [m[2] for m in inside] == ["10"] and [m[2] for m in outside] == ["20"]


# --------------------------------------------------------------------------- #
# P0a-1 --chain: parse-time chain selection (protein + co-crystal stay aligned)
# --------------------------------------------------------------------------- #
def test_select_chain_keeps_protein_and_cocrystal_of_that_chain() -> None:
    """``_select_chain`` filters on the parsed records, so HETATM groups follow their chain."""
    pdb = "\n".join(
        [
            _atom(1, "CA", "ALA", "A", 1, (0.0, 0.0, 0.0)),
            _atom(2, "CA", "GLY", "B", 2, (1.0, 0.0, 0.0)),
            "HETATM" + _atom(3, "C1", "LIG", "B", 900, (2.0, 0.0, 0.0))[6:],
            "END",
        ]
    )
    records = _parse_pdb(pdb)
    kept, warnings = R._select_chain(records, None)
    assert kept == records and warnings == []

    kept_a, warn_a = R._select_chain(records, "A")
    assert [(r.resname, r.chain) for r in kept_a] == [("ALA", "A")]
    assert len(warn_a) == 1
    assert "kept chain A" in warn_a[0] and "dropped chain(s) B" in warn_a[0]

    kept_b, warn_b = R._select_chain(records, "B")
    assert [(r.record, r.resname) for r in kept_b] == [("ATOM", "GLY"), ("HETATM", "LIG")]
    assert "dropped chain(s) A" in warn_b[0]


def test_select_chain_rejects_unknown_or_malformed_chain() -> None:
    records = _parse_pdb(
        _atom(1, "CA", "ALA", "A", 1, (0.0, 0.0, 0.0))
        + "\n"
        + _atom(2, "CA", "GLY", "B", 2, (1.0, 0.0, 0.0))
        + "\nEND\n"
    )
    with pytest.raises(PreparationError, match=r"chain 'Z' not found.*A, B"):
        R._select_chain(records, "Z")
    with pytest.raises(PreparationError, match="must not be empty"):
        R._select_chain(records, "   ")
    with pytest.raises(PreparationError, match="one-character chain"):
        R._select_chain(records, "AB")


def test_chain_selection_end_to_end(hsg_pdb_bytes: bytes, tmp_path: Path) -> None:
    """1HSG: chain A carries no co-crystal, chain B carries MK1 -- selection must agree."""
    rec_a = prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path / "a", chain="A")
    assert rec_a.chains == ["A"]
    assert rec_a.chain_selected == "A"
    # MK1 lives on chain B, so a chain-A receptor must not advertise it
    assert rec_a.cocrystal_ligands == []
    assert any("chain selection: kept chain A" in w for w in rec_a.warnings)
    protein_a = _parse_pdb(
        (Path(rec_a.original_path).parent / "receptor_protein.pdb").read_text(encoding="utf-8")
    )
    assert protein_a and {r.chain for r in protein_a} == {"A"}
    # ... and the co-crystal sidecar follows the same decision
    assert "MK1" not in (Path(rec_a.original_path).parent / "cocrystals.json").read_text(
        encoding="utf-8"
    )

    rec_b = prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path / "b", chain="B")
    assert rec_b.chains == ["B"]
    assert [c.resname for c in rec_b.cocrystal_ligands] == ["MK1"]
    assert [c.chain for c in rec_b.cocrystal_ligands] == ["B"]
    # HD gate evidence still present: chain selection must not degrade protonation
    assert rec_b.n_polar_h and rec_b.n_polar_h > 0


def test_chain_missing_fails_loudly(hsg_pdb_bytes: bytes, tmp_path: Path) -> None:
    with pytest.raises(PreparationError, match=r"chain 'Z' not found.*A, B"):
        prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path, chain="Z")


def test_chain_filter_runs_before_altloc_resolution(tmp_path: Path) -> None:
    """A conformer conflict on a *dropped* chain must not appear in altloc_resolved."""
    lines = [
        _atom(1, "CA", "GLU", "A", 10, (0.0, 0.0, 0.0), altloc="A", occ=0.40),
        _atom(2, "CA", "GLU", "A", 10, (0.0, 0.0, 0.0), altloc="B", occ=0.60),
        _atom(3, "CA", "GLY", "B", 20, (5.0, 0.0, 0.0)),
    ]
    records, _ = R._select_chain(_parse_pdb("\n".join(lines) + "\nEND\n"), "B")
    kept, altloc_warnings = _resolve_altlocs(records)
    assert altloc_warnings == [] and len(kept) == 1 and kept[0].chain == "B"


def test_his_states_for_removed_chain_is_rejected(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A --his-states spec naming a chain --chain removed must fail, not silently degrade.

    In non-strict mode meeko would reject the unknown residue IDs and the OpenBabel
    fallback would absorb the failure, dropping the user's explicit protonation intent.
    """
    seen = _patch_gates(monkeypatch, meeko_fails=False, pdbqt_text=_H_WITH_PDBQT)
    with pytest.raises(PreparationError, match=r"references chain\(s\) B.*after --chain A"):
        prepare_receptor(
            hsg_pdb_bytes,
            "1HSG.pdb",
            tmp_path,
            chain="A",
            his_states="B:94=HIE",
            strict_receptor=False,
        )
    assert seen["meeko_calls"] == []


def test_his_states_chain_parser_matches_meeko_carry_over() -> None:
    """meeko carries the last chain forward across a resnum list; mirror that exactly."""
    assert R._his_states_chains("A:94,218,364=HIE") == {"A"}
    assert R._his_states_chains("A:5,7=CYX,B:17=HID") == {"A", "B"}
    assert R._his_states_chains("A:121=HID,A:218=HIE") == {"A"}
    # a blank chain is spelled "" in a meeko spec (the PDB column is simply absent)
    assert R._his_states_chains(":94=HIE") == {""}
    # carry-forward is a parsing fact; rejecting the malformed spec is the validator's job
    assert R._his_states_chains("A:94,218=B:364=HIE") == {"A", "B"}
    with pytest.raises(PreparationError, match="not a residue template name"):
        R._validate_his_states("A:94,218=B:364=HIE")


def test_histidine_warning_names_residues_without_guessing(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No --his-states: meeko decides, and the warning lists exactly which histidines."""
    _patch_gates(monkeypatch, meeko_fails=False, pdbqt_text=_H_WITH_PDBQT)
    rec = prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path)
    hist = [w for w in rec.warnings if w.startswith("histidine protonation")]
    # summary line (inference + unresolved count) plus the per-residue evidence lines
    assert any("inferred" in w for w in hist)
    assert any("left to meeko default template matching" in w for w in hist)
    msg = next(w for w in hist if "left to meeko default" in w)
    assert "--his-states" in msg
    # 1HSG: A:69 is resolved by geometry, so only B:69 may be listed as unresolved
    assert "1 of 2 histidine(s)" in msg
    assert "HIS B 69" in msg and "HIS A 69" not in msg
    # a receptor without histidines says so instead of pretending
    no_his = "\n".join(
        [
            _atom(1, "N", "ALA", "A", 1, (0.0, 0.0, 0.0), element="N"),
            _atom(2, "CA", "ALA", "A", 1, (1.0, 0.0, 0.0)),
            _atom(3, "C", "ALA", "A", 1, (2.0, 0.0, 0.0)),
            _atom(4, "O", "ALA", "A", 1, (3.0, 0.0, 0.0), element="O"),
            _atom(5, "CB", "ALA", "A", 1, (4.0, 0.0, 0.0)),
            "END",
        ]
    )
    monkeypatch.setattr(R, "_missing_heavy_atoms", lambda records: [])
    rec2 = prepare_receptor(no_his.encode(), "nohis.pdb", tmp_path / "nohis")
    assert any("no histidine residue present" in w for w in rec2.warnings)


# --------------------------------------------------------------------------- #
# flex variants inherit the base receptor's protonation provenance
# --------------------------------------------------------------------------- #
def test_flex_variant_inherits_his_states_and_hd(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A variant of an HIE-pinned receptor must not silently re-assign histidines."""
    _patch_gates(monkeypatch, meeko_fails=False, pdbqt_text=_H_WITH_PDBQT)
    base = prepare_receptor(
        hsg_pdb_bytes, "1HSG.pdb", tmp_path / "base", his_states="A:94,218,364=HIE"
    )
    calls: list[dict] = []

    def fake_flex(addh_pdb, out_pdbqt, flex_spec=None, his_states=None, allow_bad_res=False):
        calls.append({"flex_spec": flex_spec, "his_states": his_states})
        base_pdbqt = Path(base.pdbqt_path)
        text = base_pdbqt.read_text(encoding="utf-8")
        out_pdbqt.write_text(text, encoding="utf-8")
        out_pdbqt.with_name("receptor_rigid.pdbqt").write_text(text, encoding="utf-8")
        out_pdbqt.with_name("receptor_flex.pdbqt").write_text(text, encoding="utf-8")
        out_pdbqt.with_name("receptor.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(R, "_run_meeko_receptor", fake_flex)
    variant = R.prepare_flex_variant(base, ["A:25"], tmp_path / "var")
    assert calls == [{"flex_spec": "A:25", "his_states": "A:94,218,364=HIE"}]
    assert variant.his_states == "A:94,218,364=HIE"
    assert variant.n_polar_h == 1 and variant.parent_id == base.id
    assert variant.chain_selected == base.chain_selected
    assert any("inherited A:94,218,364=HIE" in w for w in variant.warnings)


def test_flex_variant_blocks_hd_zero(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A flex variant must not be the path by which an H-free receptor returns."""
    _patch_gates(monkeypatch, meeko_fails=False, pdbqt_text=_H_WITH_PDBQT)
    base = prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path / "base")

    def fake_flex(addh_pdb, out_pdbqt, flex_spec=None, his_states=None, allow_bad_res=False):
        out_pdbqt.write_text(_HD_ZERO_PDBQT, encoding="utf-8")
        out_pdbqt.with_name("receptor_rigid.pdbqt").write_text(_HD_ZERO_PDBQT, encoding="utf-8")
        out_pdbqt.with_name("receptor_flex.pdbqt").write_text(_HD_ZERO_PDBQT, encoding="utf-8")

    monkeypatch.setattr(R, "_run_meeko_receptor", fake_flex)
    with pytest.raises(PreparationError, match="HD=0"):
        R.prepare_flex_variant(base, ["A:25"], tmp_path / "var")


# --------------------------------------------------------------------------- #
# CLI wiring: the flags must reach prepare_receptor with the documented defaults
# --------------------------------------------------------------------------- #
def test_cli_prep_flags_map_onto_prepare_receptor(tmp_path: Path) -> None:
    """argparse defaults must match the contract: strict on, everything else unset."""
    import argparse

    from dockstudio.cli.commands.prep import add_receptor_prep_args, receptor_kwargs_from_args

    parser = argparse.ArgumentParser()
    add_receptor_prep_args(parser)

    defaults = receptor_kwargs_from_args(parser.parse_args([]))
    assert defaults == {
        "box": None,
        "his_states": None,
        "allow_bad_res": False,
        "strict_receptor": True,
        "chain": None,
        "keep_metals": "none",
        "keep_waters": "none",
        "water_max_bfactor": 40.0,
        "water_min_hbonds": 2,
    }

    explicit = receptor_kwargs_from_args(
        parser.parse_args(
            [
                "--no-strict-receptor",
                "--his-states",
                "A:94,218,364=HIE",
                "--box-center",
                "13,22,5",
                "--box-size",
                "22.5,22.5,22.5",
                "--allow-bad-res",
                "--chain",
                "A",
            ]
        )
    )
    assert explicit["strict_receptor"] is False
    assert explicit["his_states"] == "A:94,218,364=HIE"
    assert explicit["allow_bad_res"] is True
    assert explicit["chain"] == "A"
    assert explicit["box"] is not None
    assert explicit["box"].center == (13.0, 22.0, 5.0)
    assert explicit["box"].size == (22.5, 22.5, 22.5)

    # --box-center without --box-size is a usage error, not a silent default box
    with pytest.raises(ValueError, match="must be given together"):
        receptor_kwargs_from_args(parser.parse_args(["--box-center", "1,2,3"]))
    with pytest.raises(ValueError, match="'X,Y,Z' numbers"):
        receptor_kwargs_from_args(
            parser.parse_args(["--box-center", "a,b,c", "--box-size", "1,1,1"])
        )


def test_cli_prep_receptor_subcommand_exposes_gate_flags() -> None:
    """`dockstudio prep receptor --help` must document every P0a-1 gate."""
    import contextlib
    import io

    from dockstudio.cli import _build_parser

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), pytest.raises(SystemExit):
        _build_parser().parse_args(["prep", "receptor", "--help"])
    out = buf.getvalue()
    for flag in (
        "--strict-receptor",
        "--his-states",
        "--box-center",
        "--box-size",
        "--allow-bad-res",
        "--chain",
    ):
        assert flag in out, f"{flag} missing from `prep receptor --help`"


# --------------------------------------------------------------------------- #
# --his-states must not be silently dropped by meeko
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("spec", "match"),
    [
        ("A:94", "has no '=' assignment"),  # meeko -> {} (silent no-op)
        ("A:94=HIE,A:94=HID", "more than once"),  # meeko -> ValueError
        ("A:94=HIE,,B:17=HID", "empty residue token"),
        ("A:=HIE", "no residue number"),
    ],
)
def test_malformed_his_states_is_rejected(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spec: str, match: str
) -> None:
    """meeko maps a spec without '=' to {} -- the intent would vanish without a word."""
    seen = _patch_gates(monkeypatch, meeko_fails=False, pdbqt_text=_H_WITH_PDBQT)
    with pytest.raises(PreparationError, match=match):
        prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path, his_states=spec)
    assert seen["meeko_calls"] == []  # rejected before meeko ran


def test_valid_his_states_forms_are_accepted(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chain-carry-forward form meeko documents must keep working."""
    seen = _patch_gates(monkeypatch, meeko_fails=False, pdbqt_text=_H_WITH_PDBQT)
    forms = ["A:94=HIE", "A:94,218,364=HIE", "A:121=HID,A:218=HIE"]
    for i, spec in enumerate(forms):
        rec = prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path / f"s{i}", his_states=spec)
        assert rec.his_states == spec
    assert [c[2] for c in seen["meeko_calls"]] == forms


# --------------------------------------------------------------------------- #
# P0a-1: histidine protonation inferred from the local H-bond network
# --------------------------------------------------------------------------- #
def _his_pdb(
    *,
    nd1_partner: tuple[float, float, float] | None = None,
    ne2_partner: tuple[float, float, float] | None = None,
    resname: str = "HIS",
    chain: str = "A",
) -> str:
    """One HIS with an imidazole ring in the z=0 plane plus optional O acceptors.

    Ring centroid is (0,0,0) and the ring lies in the z=0 plane, so an acceptor placed on
    the +x side of ND1 is "outward" while one placed above the ring (z>0) is not.
    """
    ring = {
        "CG": (0.0, 1.2, 0.0),
        "ND1": (1.1, 0.6, 0.0),
        "CD2": (0.9, -0.8, 0.0),
        "CE1": (2.0, -0.3, 0.0),
        "NE2": (1.9, 0.9, 0.0),
    }
    lines = []
    serial = 1
    for name, xyz in ring.items():
        element = "N" if name.startswith("N") else "C"
        lines.append(_atom(serial, name, resname, chain, 94, xyz, element=element))
        serial += 1
    # backbone atoms keep the residue "complete" for _missing_heavy_atoms
    for name, xyz, element in (
        ("N", (-2.0, 1.0, 0.0), "N"),
        ("CA", (-1.5, 0.0, 0.0), "C"),
        ("C", (-2.0, -1.0, 0.0), "C"),
        ("O", (-3.0, -1.2, 0.0), "O"),
        ("CB", (-1.2, 0.8, 0.0), "C"),
    ):
        lines.append(_atom(serial, name, resname, chain, 94, xyz, element=element))
        serial += 1
    # nd1_partner / ne2_partner are given as offsets from ND1 / NE2 respectively, so a
    # test can state "3.2 A outward from ND1" instead of hand-computing ring geometry.
    if nd1_partner is not None:
        xyz = tuple(ring["ND1"][k] + nd1_partner[k] for k in range(3))
        lines.append(_atom(serial, "O", "GLY", chain, 20, xyz, element="O"))
        serial += 1
    if ne2_partner is not None:
        xyz = tuple(ring["NE2"][k] + ne2_partner[k] for k in range(3))
        lines.append(_atom(serial, "O", "SER", chain, 30, xyz, element="O"))
        serial += 1
    return "\n".join(lines) + "\nEND\n"


def test_his_inference_nd1_only_is_hid() -> None:
    """An acceptor next to ND1 (and none at NE2) -> HID, with the evidence recorded."""
    records = _parse_pdb(_his_pdb(nd1_partner=(3.2, 0.0, 0.0)))
    assignments, evidence, unresolved = R._infer_his_states(records)
    assert assignments == {"A:94": "HID"} and unresolved == []
    assert len(evidence) == 1
    msg = evidence[0]
    assert "HIS A 94 -> HID" in msg
    assert "ND1 is the donor" in msg and "GLY A 20 O" in msg
    assert "3.20 A" in msg  # the distance that decided it
    assert "cutoff 3.5 A" in msg  # the threshold, so the call is auditable
    assert "outward + in-plane" in msg


def test_his_inference_ne2_only_is_hie() -> None:
    """An acceptor next to NE2 (and none at ND1) -> HIE."""
    records = _parse_pdb(_his_pdb(ne2_partner=(3.2, 0.0, 0.0)))
    assignments, evidence, unresolved = R._infer_his_states(records)
    assert assignments == {"A:94": "HIE"} and unresolved == []
    assert "NE2 is the donor" in evidence[0] and "SER A 30 O" in evidence[0]


def test_his_inference_both_is_unresolved() -> None:
    """Both nitrogens engaged -> UNRESOLVED; HIP is never inferred from distance."""
    records = _parse_pdb(_his_pdb(nd1_partner=(3.2, 0.0, 0.0), ne2_partner=(3.2, 0.0, 0.0)))
    assignments, evidence, unresolved = R._infer_his_states(records)
    assert assignments == {}
    assert unresolved == ["HIS A 94"]
    assert "UNRESOLVED" in evidence[0] and "HIP is never inferred" in evidence[0]


def test_his_inference_none_is_unresolved() -> None:
    """No acceptor nearby -> UNRESOLVED, explicitly not guessed."""
    records = _parse_pdb(_his_pdb())
    assignments, evidence, unresolved = R._infer_his_states(records)
    assert assignments == {}
    assert unresolved == ["HIS A 94"]
    assert "UNRESOLVED" in evidence[0] and "not guessed" in evidence[0]


def test_his_inference_ignores_partner_over_the_ring_face() -> None:
    """An acceptor above the ring plane is not an H-bond partner for either nitrogen."""
    records = _parse_pdb(_his_pdb(nd1_partner=(0.0, 0.0, 3.0)))
    assignments, _, _unresolved = R._infer_his_states(records)
    assert assignments == {}


def test_his_inference_skips_incomplete_ring() -> None:
    """A HIS missing NE2 cannot be decided and must say so."""
    pdb = "\n".join(
        line
        for line in _his_pdb(nd1_partner=(3.2, 0.0, 0.0)).splitlines()
        if not (line.startswith("ATOM") and line[12:16].strip() == "NE2")
    )
    assignments, evidence, unresolved = R._infer_his_states(_parse_pdb(pdb + "\nEND\n"))
    assert assignments == {}
    assert unresolved == ["HIS A 94"]
    assert "incomplete imidazole ring" in evidence[0] and "NE2 missing" in evidence[0]


@pytest.mark.parametrize("resname", ["HID", "HIE", "HIP", "HSD", "HSE", "HSP"])
def test_his_inference_keeps_explicit_input_states(resname: str) -> None:
    """A residue already named HID/HIE/HIP (or Amber variants) is never re-assigned."""
    records = _parse_pdb(_his_pdb(nd1_partner=(3.2, 0.0, 0.0), resname=resname))
    assignments, evidence, unresolved = R._infer_his_states(records)
    assert assignments == {}
    # an explicit input state is a decision, not an unresolved residue
    assert unresolved == []
    assert f"keeps its explicit input state {resname}" in evidence[0]


def test_his_inference_spec_is_valid_and_chain_qualified() -> None:
    """The generated -n spec must satisfy the same validator as a user-supplied one."""
    spec = R._his_states_from_assignments({"A:94": "HID", "A:218": "HIE", "B:17": "HIE"})
    assert spec == "A:94=HID,A:218=HIE,B:17=HIE"
    R._validate_his_states(spec)  # must not raise
    assert R._his_states_chains(spec) == {"A", "B"}
    # every residue carries its own chain, so meeko's carry-forward rule cannot misfire
    assert spec.count(":") == 3
    assert R._his_states_from_assignments({}) is None


def test_his_inference_blank_chain_uses_meeko_empty_chain() -> None:
    """A PDB without a chain column is stored as '_' internally but spelled '' for meeko."""
    records = _parse_pdb(_his_pdb(nd1_partner=(3.2, 0.0, 0.0), chain=" "))
    assignments, _, _unresolved = R._infer_his_states(records)
    assert assignments == {":94": "HID"}
    spec = R._his_states_from_assignments(assignments)
    assert spec == ":94=HID"
    R._validate_his_states(spec)
    assert R._his_states_chains(spec) == {""}  # blank chain, meeko's spelling


def test_his_inference_explicit_flag_wins_over_inference(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit --his-states must not be overridden by the inferred spec."""
    seen = _patch_gates(monkeypatch, meeko_fails=False, pdbqt_text=_H_WITH_PDBQT)
    rec = prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path, his_states="A:69=HIE")
    assert seen["meeko_calls"][0][2] == "A:69=HIE"  # inference (HID) did not win
    assert rec.his_states == "A:69=HIE"
    assert rec.his_states_source == "explicit"
    assert any("automatic inference is skipped" in w for w in rec.warnings)
    assert not any(w.startswith("histidine inference:") for w in rec.warnings)


def test_his_inference_end_to_end_feeds_meeko(
    hsg_pdb_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1HSG: HIS A 69 is decided by geometry, HIS B 69 has no evidence and stays default."""
    seen = _patch_gates(monkeypatch, meeko_fails=False, pdbqt_text=_H_WITH_PDBQT)
    rec = prepare_receptor(hsg_pdb_bytes, "1HSG.pdb", tmp_path)
    assert seen["meeko_calls"][0][2] == "A:69=HID"
    assert rec.his_states == "A:69=HID" and rec.his_states_source == "inferred"
    assert any("inferred 1 state(s)" in w and "A:69=HID" in w for w in rec.warnings)
    assert any("1 of 2 histidine(s) left to meeko default" in w for w in rec.warnings)
    # every histidine gets its own evidence line, resolved or not
    ev = [w for w in rec.warnings if w.startswith("histidine inference:")]
    assert len(ev) == 2
    assert any("HIS A 69 -> HID" in w for w in ev)
    assert any("HIS B 69 UNRESOLVED" in w for w in ev)
