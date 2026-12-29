"""Receptor preparation: PDB parsing, cleaning, protonation, PDBQT via meeko."""

from __future__ import annotations

import contextlib
import io
import json
import math
import re
import shutil
import subprocess
import sys
import threading
import uuid
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# 导入顺序是刻意的：Linux 上 openbabel 的插件/符号解析与 rdkit 存在加载顺序约束，
# 必须 rdkit 先加载；isort 若重排会破坏该约束，故用 isort: off 固定本段顺序。
# isort: off
from rdkit import Chem as _Chem
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize as _rdMolStandardize  # noqa: F401
from openbabel import openbabel as ob
# isort: on

from ..analysis.receptor_profile import METAL_ELEMENTS, profile_receptor
from ..degradation import LEDGER
from ..logging import get_logger
from ..models import Box, CocrystalLigand, PreparationError, PreparedReceptor

_KEEP_METALS_MODES = frozenset({"none", "auto", "all"})

DEFAULT_WATER_MAX_BFACTOR = 40.0
DEFAULT_WATER_MIN_HBONDS = 2
WATER_HBOND_CUTOFF_A = 3.5
WATER_POCKET_RADIUS_A = 5.0
_TIP3P_OH_LEN_A = 0.9572
_TIP3P_HOH_RAD = math.radians(104.52)


def _parse_keep_waters_policy(spec: str | None) -> tuple[str, set[tuple[str, str]]]:
    """Parse ``keep_waters`` into ``(mode, explicit_set)`` failing closed on bad specs."""
    raw = (spec or "none").strip()
    if not raw or raw.lower() == "none":
        return "none", set()
    low = raw.lower()
    if low == "pocket":
        return "pocket", set()
    if low == "all":
        return "all", set()
    explicit: set[tuple[str, str]] = set()
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        m = _RES_SPEC_RE.match(tok)
        if not m:
            raise PreparationError(
                f"未知 --keep-waters 策略或残基格式 {spec!r}；"
                "支持 none|pocket|all 或逗号分隔的 CHAIN:RESNUM（如 A:324,A:332）"
            )
        explicit.add((m.group(1), m.group(2)))
    if not explicit:
        raise PreparationError(
            f"未知 --keep-waters 策略 {spec!r}；支持 none|pocket|all 或 CHAIN:RESNUM"
        )
    return "explicit", explicit


def _unit_vec(v: tuple[float, float, float]) -> tuple[float, float, float] | None:
    norm = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if norm < 1e-8 or not math.isfinite(norm):
        return None
    return v[0] / norm, v[1] / norm, v[2] / norm


def _cross(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _place_water_hydrogens(
    o_xyz: tuple[float, float, float],
    partner_coords: list[tuple[float, float, float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Place two deterministic TIP3P-geometry hydrogens (O-H=0.9572 Å, H-O-H=104.52°)."""
    u1: tuple[float, float, float] | None = None
    if partner_coords:
        u1 = _unit_vec(
            (
                partner_coords[0][0] - o_xyz[0],
                partner_coords[0][1] - o_xyz[1],
                partner_coords[0][2] - o_xyz[2],
            )
        )
    if u1 is None:
        u1 = (1.0, 0.0, 0.0)

    # Choose orthogonal in-plane axis toward second partner when available
    n_vec: tuple[float, float, float] | None = None
    for p in partner_coords[1:]:
        cand = _unit_vec((p[0] - o_xyz[0], p[1] - o_xyz[1], p[2] - o_xyz[2]))
        if cand is not None:
            n_vec = _unit_vec(_cross(u1, cand))
            if n_vec is not None:
                break
    if n_vec is None:
        fallback = (0.0, 1.0, 0.0) if abs(u1[1]) < 0.9 else (0.0, 0.0, 1.0)
        n_vec = _unit_vec(_cross(u1, fallback)) or (0.0, 0.0, 1.0)

    # In-plane perpendicular vector e2 = n x u1
    e2 = _unit_vec(_cross(n_vec, u1)) or (0.0, 1.0, 0.0)
    cos_a = math.cos(_TIP3P_HOH_RAD)
    sin_a = math.sin(_TIP3P_HOH_RAD)
    u2 = (
        cos_a * u1[0] + sin_a * e2[0],
        cos_a * u1[1] + sin_a * e2[1],
        cos_a * u1[2] + sin_a * e2[2],
    )
    h1 = (
        o_xyz[0] + _TIP3P_OH_LEN_A * u1[0],
        o_xyz[1] + _TIP3P_OH_LEN_A * u1[1],
        o_xyz[2] + _TIP3P_OH_LEN_A * u1[2],
    )
    h2 = (
        o_xyz[0] + _TIP3P_OH_LEN_A * u2[0],
        o_xyz[1] + _TIP3P_OH_LEN_A * u2[1],
        o_xyz[2] + _TIP3P_OH_LEN_A * u2[2],
    )
    return h1, h2


def _append_kept_waters_to_pdbqt(
    pdbqt_path: Path,
    records: list[_PdbRecord],
    *,
    box: Box | None = None,
    cocrystals: list[CocrystalLigand] | None = None,
    keep_waters: str = "none",
    max_bfactor: float = DEFAULT_WATER_MAX_BFACTOR,
    min_hbonds: int = DEFAULT_WATER_MIN_HBONDS,
) -> tuple[list[str], list[dict[str, Any]], list[str]]:
    """Append conserved crystallographic waters (neutral TIP3P OA + 2xHD) to ``receptor.pdbqt``.

    Must be invoked AFTER the protein ``HD == 0`` gate so water hydrogens can
    never mask an unprotonated protein receptor.
    """
    mode, explicit_set = _parse_keep_waters_policy(keep_waters)
    if mode == "none":
        return [], [], []

    waters = [
        r
        for r in records
        if r.record == "HETATM" and r.resname in _WATERS and (r.element == "O" or not r.is_hydrogen)
    ]
    if not waters:
        if mode == "explicit":
            return (
                [],
                [],
                [f"KEEP_WATERS (explicit): 未在受体 PDB 中发现任何结晶水分子 ({keep_waters})"],
            )
        return [], [], []

    # Polar protein atoms + metal HETATMs serve as H-bond/coordination partners
    partners: list[tuple[float, float, float]] = [
        (r.x, r.y, r.z)
        for r in records
        if (r.record == "ATOM" and r.element in {"N", "O", "S"})
        or (r.record == "HETATM" and (r.resname in METAL_ELEMENTS or r.element in METAL_ELEMENTS))
    ]
    # Co-crystal heavy-atom coordinates for pocket proximity when box is absent
    cocrystal_keys = {(c.resname, c.chain) for c in (cocrystals or [])}
    cocrystal_coords: list[tuple[float, float, float]] = [
        (r.x, r.y, r.z)
        for r in records
        if r.record == "HETATM" and not r.is_hydrogen and (r.resname, r.chain) in cocrystal_keys
    ]

    kept_lines: list[str] = []
    kept_labels: list[str] = []
    kept_meta: list[dict[str, Any]] = []
    warns: list[str] = []
    matched_explicit: set[tuple[str, str]] = set()

    existing_text = pdbqt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if existing_text and existing_text[-1].strip() == "END":
        body = existing_text[:-1]
        trailing_end = ["END"]
    else:
        body = existing_text
        trailing_end = []

    serial = 90001
    for ln in reversed(body):
        if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 11:
            try:
                serial = max(serial, int(ln[6:11].strip()) + 1)
                break
            except ValueError:
                pass

    max_b = float(max_bfactor)
    min_hb = max(0, int(min_hbonds))

    for r in waters:
        res_id = f"{r.resseq}{r.icode}"
        o_xyz = (r.x, r.y, r.z)

        near_partners = sorted(
            (
                (math.dist(o_xyz, p), p)
                for p in partners
                if math.dist(o_xyz, p) <= WATER_HBOND_CUTOFF_A
            ),
            key=lambda item: item[0],
        )
        n_hb = len(near_partners)
        bfac = r.bfactor

        keep_it = False
        if mode == "explicit":
            key_pair = (r.chain, res_id)
            if key_pair in explicit_set:
                keep_it = True
                matched_explicit.add(key_pair)
        elif mode == "all":
            keep_it = bfac is None or not math.isfinite(max_b) or bfac <= max_b
        elif mode == "pocket":
            in_pocket = True
            if box is not None:
                cx, cy, cz = box.center
                hx, hy, hz = (
                    box.size[0] / 2.0 + 2.0,
                    box.size[1] / 2.0 + 2.0,
                    box.size[2] / 2.0 + 2.0,
                )
                in_pocket = abs(r.x - cx) <= hx and abs(r.y - cy) <= hy and abs(r.z - cz) <= hz
            elif cocrystal_coords:
                in_pocket = any(
                    math.dist(o_xyz, cc) <= WATER_POCKET_RADIUS_A for cc in cocrystal_coords
                )
            bfac_ok = bfac is None or not math.isfinite(max_b) or bfac <= max_b
            keep_it = in_pocket and bfac_ok and (n_hb >= min_hb)

        if not keep_it:
            continue

        h1, h2 = _place_water_hydrogens(o_xyz, [p for _, p in near_partners[:2]])
        chain_ch = " " if r.chain == "_" else r.chain[:1]
        occ_val = r.occupancy if r.occupancy is not None else 1.0
        b_val = bfac if bfac is not None else 0.0
        try:
            rnum_int = int(r.resseq)
        except ValueError:
            rnum_int = 1
        icode_ch = r.icode[:1] if r.icode else " "

        for atom_name, xyz, charge, ad4_type in (
            (" O  ", o_xyz, -0.834, "OA"),
            (" H1 ", h1, 0.417, "HD"),
            (" H2 ", h2, 0.417, "HD"),
        ):
            base = (
                f"HETATM{serial % 100000:5d} {atom_name} HOH {chain_ch}{rnum_int:4d}{icode_ch}   "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{occ_val:6.2f}{b_val:6.2f}"
            ).ljust(66)
            kept_lines.append(f"{base}    {charge:+6.3f} {ad4_type:<2}")
            serial += 1

        b_str = f"{bfac:.2f}" if bfac is not None else "NA"
        lbl = f"HOH {r.chain} {res_id} (B={b_str}, hbonds={n_hb})"
        kept_labels.append(lbl)
        kept_meta.append(
            {
                "label": lbl,
                "chain": r.chain,
                "resseq": res_id,
                "xyz": [round(r.x, 3), round(r.y, 3), round(r.z, 3)],
                "bfactor": round(bfac, 2) if bfac is not None else None,
                "n_hbonds": n_hb,
            }
        )

    if mode == "explicit":
        missing = sorted(explicit_set - matched_explicit)
        if missing:
            warns.append(
                f"KEEP_WATERS (explicit): 以下指定结晶水未在 PDB 中找到: "
                f"{', '.join(f'{c}:{n}' for c, n in missing)}"
            )

    if kept_lines:
        pdbqt_path.write_text(
            "\n".join(body + kept_lines + trailing_end) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return kept_labels, kept_meta, warns


def _ad4_metal_type(element: str) -> str:
    el = element.strip().upper()
    if len(el) >= 2:
        return f"{el[0]}{el[1].lower()}"
    return el


def _append_kept_metals_to_pdbqt(
    pdbqt_path: Path,
    records: list[_PdbRecord],
    cofactor_profile: dict[str, Any],
    keep_metals: str,
) -> list[str]:
    """Append selected crystallographic metal HETATMs to ``receptor.pdbqt``."""
    mode = (keep_metals or "none").strip().lower()
    if mode == "none":
        return []
    metals = list(cofactor_profile.get("metals") or [])
    if not metals:
        return []
    if mode == "all":
        wanted_labels = {str(m["label"]) for m in metals}
    else:
        wanted_labels = {
            str(m["label"])
            for m in metals
            if m.get("in_pocket_margin")
            or (
                m.get("min_dist_to_ligand_A") is not None and float(m["min_dist_to_ligand_A"]) < 3.0
            )
        }
    if not wanted_labels:
        return []

    kept_lines: list[str] = []
    kept_labels: list[str] = []
    for r in records:
        if r.record != "HETATM":
            continue
        if r.resname not in METAL_ELEMENTS and r.element not in METAL_ELEMENTS:
            continue
        try:
            rnum = int(r.resseq)
        except ValueError:
            rnum = 0
        lbl = f"{r.resname} {r.chain} {rnum}"
        if lbl not in wanted_labels:
            continue
        ad4_type = _ad4_metal_type(r.element or r.resname)
        base_line = r.line[:66].ljust(66)
        # Keep PDB cols 1-66 + PDBQT partial charge (+2.000 / 1.000 cols 67-76) + AD4 type
        pdbqt_line = f"{base_line}    +2.000 {ad4_type:<2}"
        kept_lines.append(pdbqt_line)
        kept_labels.append(lbl)

    if not kept_lines:
        return []

    existing = pdbqt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if existing and existing[-1].strip() == "END":
        body = existing[:-1]
        trailing_end = ["END"]
    else:
        body = existing
        trailing_end = []
    pdbqt_path.write_text(
        "\n".join(body + kept_lines + trailing_end) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return kept_labels


log = get_logger("prep.receptor")

_MEEKO_LOCK = threading.Lock()

_WATERS = {"HOH", "WAT", "H2O", "DOD"}
_EXCLUDE = _WATERS | {
    "NA",
    "CL",
    "K",
    "MG",
    "CA",
    "ZN",
    "MN",
    "FE",
    "CU",
    "NI",
    "CO",
    "CD",
    "HG",
    "SO4",
    "PO4",
    "GOL",
    "EDO",
    "ACT",
    "DMS",
    "MPD",
    "PEG",
    "PG4",
    "PGE",
    "FMT",
    "ACE",
    "NH4",
    "NO3",
    "BR",
    "IOD",
    "CIT",
    "TRS",
    "EPE",
    "MES",
    "BME",
    "DTT",
}


#: Distance (A) from the docking-box centre inside which an incomplete side chain blocks
#: preparation (plan v2 P0a-1 ">10 A" rule).  Residues further out are deleted by meeko -x.
BAD_RES_BOX_SHELL_A = 10.0

#: Histidine residue names, including the Amber/GROMACS protonation-state variants.
_HIS_RESNAMES = frozenset({"HIS", "HID", "HIE", "HIP", "HSD", "HSE", "HSP", "HISH", "HISD", "HISE"})

#: Residues whose protonation state is already explicit in the input structure; they are
#: never re-assigned by the inference below.
_HIS_EXPLICIT = frozenset({"HID", "HIE", "HIP", "HSD", "HSE", "HSP", "HISH", "HISD", "HISE"})

#: Heavy-atom cutoff (A) for "this ring nitrogen has a hydrogen-bond acceptor nearby".
#: A good N...O hydrogen bond is 2.8-3.2 A; 3.5 A is a deliberately generous shell.
HIS_HBOND_CUTOFF_A = 3.5

#: An acceptor whose direction from the ring nitrogen lies within ~60 deg of the ring
#: interior is discarded: an sp2 ring nitrogen's lone pair points *outward* in the ring
#: plane, so a partner over the ring face is not a hydrogen bond.  This is a coarse but
#: deterministic outward-side test, not a full H-bond geometry validation.
HIS_RING_ANGLE_COS = 0.5

#: Ring atoms used to build the centroid and plane for the outward-side test.
_HIS_RING_ATOMS = ("CG", "ND1", "CD2", "CE1", "NE2")

#: An sp2 ring nitrogen's lone pair lies *in* the imidazole plane, so an acceptor far out
#: of that plane cannot accept a hydrogen bond from it.  1.5 A at a 3 A contact is ~30 deg,
#: a deliberately loose bound: the check exists to reject ring-face stacking, not to
#: demand ideal geometry.
HIS_RING_PLANE_TOL_A = 1.5

#: A meeko ``-n`` template name: a bare residue name, never a ``chain:resnum`` spec.
_HIS_TEMPLATE_RE = re.compile(r"^[A-Z][A-Z0-9]{1,3}$")

#: Acceptor elements.  Nitrogen is deliberately excluded: backbone and side-chain N are
#: normally donors, so counting them as acceptors would fabricate partners.  Waters and
#: co-crystal ligands are HETATM and are excluded by the ``record == "ATOM"`` filter, so
#: neither a crystallographic water nor a ligand can bias the assignment.
_HIS_ACCEPTOR_ELEMENTS = frozenset({"O", "S"})


class _PdbRecord:
    def __init__(self, line: str):
        self.line = line
        self.record = line[0:6].strip()
        self.name = line[12:16].strip()
        self.altloc = line[16:17].strip()
        self.resname = line[17:20].strip()
        self.chain = line[21:22].strip() or "_"
        self.resseq = line[22:26].strip()
        self.icode = line[26:27].strip()
        self.element = line[76:78].strip().upper() if len(line) >= 78 else ""
        if not self.element:
            self.element = line[12:16].strip().lstrip("0123456789")[:1].upper()
        try:
            self.x = float(line[30:38])
            self.y = float(line[38:46])
            self.z = float(line[46:54])
        except ValueError as exc:
            raise PreparationError(f"malformed ATOM/HETATM record: {line!r}") from exc
        # PDB cols 55-60; absent/blank in stripped structures -> None (treated as 1.0)
        try:
            self.occupancy: float | None = (
                float(line[54:60]) if len(line) >= 60 and line[54:60].strip() else None
            )
        except ValueError:
            self.occupancy = None
        # PDB cols 61-66; temperature factor (B-factor) used by --keep-waters
        try:
            self.bfactor: float | None = (
                float(line[60:66]) if len(line) >= 66 and line[60:66].strip() else None
            )
        except ValueError:
            self.bfactor = None

    @property
    def key(self) -> tuple[str, str, str, str]:
        return self.resname, self.chain, self.resseq, self.icode

    @property
    def is_hydrogen(self) -> bool:
        return self.element == "H"


def _parse_pdb(text: str) -> list[_PdbRecord]:
    records: list[_PdbRecord] = []
    for line in text.splitlines():
        if len(line) >= 54 and line.startswith(("ATOM  ", "HETATM")):
            records.append(_PdbRecord(line))
    return records


def _blank_altloc_column(record: _PdbRecord) -> _PdbRecord:
    """Return a copy of ``record`` with PDB column 17 (altloc) blanked, label preserved."""
    line = record.line
    if len(line) < 17 or line[16:17] == " ":
        return record
    clone = _PdbRecord.__new__(_PdbRecord)
    clone.__dict__.update(record.__dict__)
    clone.line = line[:16] + " " + line[17:]
    return clone


def _resolve_altlocs(records: list[_PdbRecord]) -> tuple[list[_PdbRecord], list[str]]:
    """Keep one alternate conformer per (resname, chain, resnum, icode, atomname).

    Selection rule: highest occupancy wins; ties keep altloc ``A``; atoms without an
    altloc label are never touched.  The choice is made *per residue* (all atoms of a
    residue share one altloc label in a well-formed PDB) so that a residue is never
    assembled from mixed conformers.  Dropped labels are reported per residue in the
    returned warnings, e.g. ``altloc resolved: GLU A 352 kept B (occ 0.55), dropped A (9 atoms)``.

    The kept records are re-emitted with the altloc column (17) blanked: meeko refuses a
    whole structure that still carries an altloc label ("Residues with alternate
    location: ['A:352'] ... specify wanted_altloc or default_altloc"), and OpenBabel would
    re-do its own (occupancy-blind) choice.  Blanking the column is how the single kept
    conformer is handed downstream.  ``record.altloc`` keeps the original label so the
    choice stays reportable.
    """
    labelled = [r for r in records if r.altloc]
    if not labelled:
        return list(records), []

    # Per residue: best occupancy seen for each altloc label (blank occ -> 1.0).
    best_occ: dict[tuple[str, str, str, str], dict[str, float]] = defaultdict(dict)
    for r in labelled:
        o = r.occupancy if r.occupancy is not None else 1.0
        bucket = best_occ[r.key]
        bucket[r.altloc] = max(bucket.get(r.altloc, 0.0), o)

    def _preference(label: str, occ: float) -> tuple[float, int, str]:
        # lower is better: highest occupancy first, then 'A', then alphabetical
        return (-occ, 0 if label == "A" else 1, label)

    keep_label = {
        key: min(labels, key=lambda lab: _preference(lab, labels[lab]))
        for key, labels in best_occ.items()
    }

    kept: list[_PdbRecord] = []
    dropped: dict[tuple[str, str, str, str, str, str], int] = defaultdict(int)
    for r in records:
        if r.altloc and keep_label.get(r.key) != r.altloc:
            dropped[(r.resname, r.chain, r.resseq, r.icode, r.altloc, keep_label[r.key])] += 1
            continue
        kept.append(_blank_altloc_column(r) if r.altloc else r)

    warnings: list[str] = []
    reported: set[tuple[str, str, str, str, str]] = set()
    for (resname, chain, resseq, icode, alt, best), n in sorted(dropped.items()):
        if (resname, chain, resseq, icode, alt) in reported:
            continue
        reported.add((resname, chain, resseq, icode, alt))
        warnings.append(
            f"altloc resolved: {resname} {chain} {resseq}{icode} kept {best} "
            f"(occ {best_occ[(resname, chain, resseq, icode)][best]:.2f}), "
            f"dropped {alt} ({n} atoms)"
        )
    return kept, warnings


# Reference heavy-atom inventories for the 20 standard residues.  Used only to
# *detect* incomplete side chains (count present unique heavy atoms vs. this
# set); the chemistry itself is assigned by meeko's residue templates.
_RESIDUE_HEAVY_ATOMS: dict[str, frozenset[str]] = {
    "GLY": frozenset(["N", "CA", "C", "O"]),
    "ALA": frozenset(["N", "CA", "C", "O", "CB"]),
    "SER": frozenset(["N", "CA", "C", "O", "CB", "OG"]),
    "CYS": frozenset(["N", "CA", "C", "O", "CB", "SG"]),
    "THR": frozenset(["N", "CA", "C", "O", "CB", "OG1", "CG2"]),
    "PRO": frozenset(["N", "CA", "C", "O", "CB", "CG", "CD"]),
    "VAL": frozenset(["N", "CA", "C", "O", "CB", "CG1", "CG2"]),
    "LEU": frozenset(["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"]),
    "ILE": frozenset(["N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"]),
    "MET": frozenset(["N", "CA", "C", "O", "CB", "CG", "SD", "CE"]),
    "ASP": frozenset(["N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"]),
    "ASN": frozenset(["N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"]),
    "GLU": frozenset(["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"]),
    "GLN": frozenset(["N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"]),
    "LYS": frozenset(["N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"]),
    "ARG": frozenset(["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"]),
    "HIS": frozenset(["N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"]),
    "PHE": frozenset(["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"]),
    "TYR": frozenset(["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"]),
    "TRP": frozenset(
        ["N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"]
    ),
}


def _select_chain(
    records: list[_PdbRecord], chain: str | None
) -> tuple[list[_PdbRecord], list[str]]:
    """Keep only ``chain`` (protein *and* co-crystal HETATM groups) when it is given.

    Selection happens on the parsed records, i.e. before altloc resolution, co-crystal
    extraction, ``receptor_clean.pdb``/``receptor_protein.pdb`` writing and meeko, so
    every downstream artifact describes the same chain -- a receptor whose protein is
    chain A but whose "co-crystal ligand" sits on chain B would silently produce a box
    in the wrong pocket.

    ``chain`` must exist among the ATOM records; otherwise ``PreparationError`` lists
    the available chains instead of quietly returning an empty/garbage receptor.
    """
    if chain is None:
        return records, []
    wanted = chain.strip()
    if not wanted:
        raise PreparationError("--chain must not be empty; omit it to keep every chain")
    if len(wanted) > 1:
        raise PreparationError(
            f"unsupported --chain {chain!r}: this PDB reader supports one-character chain IDs"
        )

    available = sorted({r.chain for r in records if r.record == "ATOM"})
    if wanted not in available:
        raise PreparationError(
            f"chain {wanted!r} not found in receptor (protein chains: {', '.join(available) or 'none'})"
        )

    kept = [r for r in records if r.chain == wanted]
    dropped = [r for r in records if r.chain != wanted]
    n_prot_kept = sum(1 for r in kept if r.record == "ATOM")
    n_prot_dropped = sum(1 for r in dropped if r.record == "ATOM")
    n_het_kept = sum(1 for r in kept if r.record == "HETATM")
    n_het_dropped = sum(1 for r in dropped if r.record == "HETATM")
    dropped_chains = sorted({r.chain for r in dropped})

    warnings = [
        (
            f"chain selection: kept chain {wanted} ({n_prot_kept} protein atoms, "
            f"{n_het_kept} HETATM); dropped chain(s) {', '.join(dropped_chains) or 'none'} "
            f"({n_prot_dropped} protein atoms, {n_het_dropped} HETATM) -- co-crystal ligands "
            "follow their own chain, so only ligands on the kept chain are reported"
        )
    ]
    return kept, warnings


def _histidine_residues(records: list[_PdbRecord]) -> list[str]:
    """``["HIS A 94", ...]`` -- residues whose protonation state meeko must decide."""
    seen: list[str] = []
    for r in records:
        if r.record != "ATOM" or r.resname not in _HIS_RESNAMES:
            continue
        label = f"{r.resname} {r.chain} {r.resseq}{r.icode}"
        if label not in seen:
            seen.append(label)
    return seen


def _his_ring_plane(
    atoms: dict[str, tuple[float, float, float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Return ``(centroid, unit_normal)`` of the imidazole ring, or ``None`` if degenerate."""
    pts = [atoms[n] for n in _HIS_RING_ATOMS if n in atoms]
    if len(pts) < 3:
        return None
    n = len(pts)
    centroid = (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n, sum(p[2] for p in pts) / n)
    # Widest-spread pair gives the most stable first basis vector.
    best = None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = sum((pts[i][k] - pts[j][k]) ** 2 for k in range(3))
            if best is None or d > best[0]:
                best = (d, i, j)
    if best is None or best[0] < 1e-6:
        return None
    i, j = best[1], best[2]
    u = tuple(pts[j][k] - pts[i][k] for k in range(3))
    unorm = sum(c * c for c in u) ** 0.5
    u = tuple(c / unorm for c in u)
    # normal = u x v with v = (centroid - pts[i]); fall back to another vertex if collinear
    for k in range(len(pts)):
        v = tuple(pts[k][m] - pts[i][m] for m in range(3))
        nx = u[1] * v[2] - u[2] * v[1]
        ny = u[2] * v[0] - u[0] * v[2]
        nz = u[0] * v[1] - u[1] * v[0]
        nlen = (nx * nx + ny * ny + nz * nz) ** 0.5
        if nlen > 1e-3:
            return centroid, (nx / nlen, ny / nlen, nz / nlen)
    return None


def _his_hbond_partners(
    nd_xyz: tuple[float, float, float],
    ring: tuple[tuple[float, float, float], tuple[float, float, float]],
    acceptors: list[tuple[str, tuple[float, float, float]]],
) -> list[tuple[float, str]]:
    """Acceptors within ``HIS_HBOND_CUTOFF_A`` that could H-bond to one ring nitrogen.

    Returns ``[(distance, label), ...]`` sorted nearest-first.  Two geometry filters apply,
    both deliberately conservative because this is a heuristic, not a chemical proof:

    * **outward** -- the acceptor must not lie toward the ring interior; an sp2 nitrogen's
      lone pair points out of the ring, so an acceptor over the ring atoms is not a partner.
    * **in-plane** -- the acceptor must be roughly in the imidazole plane
      (:data:`HIS_RING_PLANE_TOL_A`); a partner stacked over the ring face is excluded.

    Together these keep a single backbone carbonyl that merely sits above the ring from
    being credited to both nitrogens.
    """
    centroid, normal = ring
    out: list[tuple[float, str]] = []
    for label, (ax, ay, az) in acceptors:
        dx, dy, dz = ax - nd_xyz[0], ay - nd_xyz[1], az - nd_xyz[2]
        dist = (dx * dx + dy * dy + dz * dz) ** 0.5
        if dist > HIS_HBOND_CUTOFF_A or dist < 1e-6:
            continue
        # (a) in-plane: reject partners stacked over the ring face
        out_of_plane = abs(dx * normal[0] + dy * normal[1] + dz * normal[2])
        if out_of_plane > HIS_RING_PLANE_TOL_A:
            continue
        # (b) outward: reject partners pointing into the ring
        cx, cy, cz = centroid[0] - nd_xyz[0], centroid[1] - nd_xyz[1], centroid[2] - nd_xyz[2]
        cnorm = (cx * cx + cy * cy + cz * cz) ** 0.5
        if cnorm < 1e-6:
            continue
        cos = (dx * cx + dy * cy + dz * cz) / (dist * cnorm)
        if cos >= HIS_RING_ANGLE_COS:
            continue
        out.append((dist, label))
    return sorted(out)


def _infer_his_states(
    records: list[_PdbRecord],
) -> tuple[dict[str, str], list[str], list[str]]:
    """Infer HID/HIE/HIP for every plain ``HIS`` from its local hydrogen-bond network.

    Rule (deterministic, auditable; plan v2 P0a-1 "按氢键网络自动推断"):

    * ``ND1`` has an acceptor within :data:`HIS_HBOND_CUTOFF_A` on the outward side ->
      ND1 is protonated; the same test is applied to ``NE2``.
    * exactly one of the two nitrogens engaged -> that nitrogen carries the hydrogen
      (ND1 -> ``HID``, NE2 -> ``HIE``), which is the tautomer meeko would have to guess.
    * neither engaged -> both nitrogens are bare, i.e. ``HIE`` is the conventional default
      but the evidence is *absent*, so the residue is reported as unresolved and the
      caller is told the meeko default applies.
    * both engaged -> the ring is doubly protonated (``HIP``) only if both partners are
      genuinely close; because a single acceptor bridging both nitrogens is far more
      common, this case is reported as unresolved rather than guessed as HIP.
    * ``HIP`` is never inferred.  A charged histidine needs an explicit salt bridge that
      distance alone cannot establish, so it stays a ``--his-states`` decision.

    Residues already carrying an explicit state name (``HID``/``HIE``/``HIP``/Amber
    variants) and residues with an incomplete imidazole ring are skipped -- their state is
    already decided or undecidable, and guessing would defeat the purpose.

    Returns ``(assignments, evidence, unresolved)``: ``assignments`` maps ``"A:94"`` to a
    template name, ``evidence`` is one human-readable line per histidine (resolved or not)
    and ``unresolved`` lists the labels (``"HIS A 94"``) the geometry could not decide, so
    the caller can name exactly those in its warning instead of every histidine.
    """
    # Collect heavy-atom coordinates of every residue once.
    coords: dict[tuple[str, str, str, str], dict[str, tuple[float, float, float]]] = defaultdict(
        dict
    )
    for r in records:
        if r.record != "ATOM" or r.is_hydrogen:
            continue
        coords[r.key][r.name] = (r.x, r.y, r.z)

    # Candidate acceptors: backbone/side-chain O and S of protein residues only.
    acceptors: list[tuple[str, tuple[float, float, float]]] = []
    for (resname, chain, resseq, icode), atoms in coords.items():
        for name, xyz in atoms.items():
            element = name.lstrip("0123456789")[:1].upper()
            if element in _HIS_ACCEPTOR_ELEMENTS:
                acceptors.append((f"{resname} {chain} {resseq}{icode} {name}", xyz))

    assignments: dict[str, str] = {}
    evidence: list[str] = []
    unresolved: list[str] = []
    for (resname, chain, resseq, icode), atoms in sorted(coords.items()):
        if resname not in _HIS_RESNAMES:
            continue
        # A blank PDB chain column is stored as "_" by _PdbRecord; meeko spells it "".
        res_id = f"{'' if chain == '_' else chain}:{resseq}{icode}"
        label = f"{resname} {chain} {resseq}{icode}"
        if resname in _HIS_EXPLICIT:
            evidence.append(
                f"histidine inference: {label} keeps its explicit input state {resname}"
            )
            continue
        if "ND1" not in atoms or "NE2" not in atoms:
            unresolved.append(label)
            evidence.append(
                f"histidine inference: {label} UNRESOLVED (incomplete imidazole ring: "
                f"{'ND1' if 'ND1' not in atoms else 'NE2'} missing) -> left to meeko default"
            )
            continue
        ring = _his_ring_plane(atoms)
        if ring is None:
            unresolved.append(label)
            evidence.append(
                f"histidine inference: {label} UNRESOLVED (ring atoms missing) -> left to meeko default"
            )
            continue

        nd1 = _his_hbond_partners(atoms["ND1"], ring, acceptors)
        ne2 = _his_hbond_partners(atoms["NE2"], ring, acceptors)
        # A partner may only serve one nitrogen; the nearer one claims it.
        nd1_labels = {lab for _, lab in nd1}
        ne2 = [(d, lab) for d, lab in ne2 if lab not in nd1_labels]

        def _fmt(partners: list[tuple[float, str]]) -> str:
            # name the atom, its distance, and the role it plays in this decision
            return ", ".join(f"{lab} as acceptor {d:.2f} A" for d, lab in partners[:3]) or "none"

        rule = (
            f"rule: acceptor element in {{O,S}}, cutoff {HIS_HBOND_CUTOFF_A:g} A, "
            f"outward + in-plane (<= {HIS_RING_PLANE_TOL_A:g} A)"
        )
        if nd1 and not ne2:
            assignments[res_id] = "HID"
            evidence.append(
                f"histidine inference: {label} -> HID (ND1 is the donor: {_fmt(nd1)}; "
                f"NE2: no acceptor) [{rule}]"
            )
        elif ne2 and not nd1:
            assignments[res_id] = "HIE"
            evidence.append(
                f"histidine inference: {label} -> HIE (NE2 is the donor: {_fmt(ne2)}; "
                f"ND1: no acceptor) [{rule}]"
            )
        elif nd1 and ne2:
            unresolved.append(label)
            evidence.append(
                f"histidine inference: {label} UNRESOLVED (both nitrogens have acceptors: "
                f"ND1 [{_fmt(nd1)}], NE2 [{_fmt(ne2)}]) -> left to meeko default; "
                "HIP is never inferred from distance alone "
                "(a charged ring needs an explicit salt bridge, not a 3.5 A cutoff)"
            )
        else:
            unresolved.append(label)
            evidence.append(
                f"histidine inference: {label} UNRESOLVED (no acceptor within "
                f"{HIS_HBOND_CUTOFF_A:g} A of ND1 or NE2) -> left to meeko default "
                "(no geometric evidence; state not guessed)"
            )
    return assignments, evidence, unresolved


def _his_states_from_assignments(assignments: dict[str, str]) -> str | None:
    """Render ``{"A:94": "HID", "A:218": "HID", "B:17": "HIE"}`` as meeko's ``-n`` spec."""
    if not assignments:
        return None
    by_template: dict[str, list[str]] = defaultdict(list)
    for res_id, template in assignments.items():
        by_template[template].append(res_id)
    parts: list[str] = []
    for template in sorted(by_template):
        # Keep chain information explicit on every residue so a multi-chain receptor can
        # never be mis-assigned by meeko's "carry the last chain forward" rule.
        for res_id in sorted(by_template[template]):
            parts.append(f"{res_id}={template}")
    return ",".join(parts)


def _parse_his_states_spec(spec: str) -> dict[str, str]:
    """Parse a meeko ``-n`` spec exactly as meeko does, without invoking meeko.

    ``meeko.utils.utils.parse_cmdline_res_assign`` prepends a comma, splits on ``=`` and,
    for the *i*-th group, takes ``tmp[i].split(",")[1:]`` as the residues and
    ``tmp[i+1].split(",")[0]`` as the assigned template.  Two consequences matter here:

    * a spec with **no** ``=`` silently yields ``{}`` -- the user's intent vanishes;
    * a chain id carries forward to later ``resnum`` tokens, but a *new* ``=`` group starts
      by dropping its first token (which is the previous group's template name).

    Mirroring that algorithm (instead of a naive ``split("=")[:-1]``) is what makes the
    per-residue form this module emits -- ``"A:121=HID,A:218=HIE"`` -- parse correctly.
    """
    if "=" not in spec:
        return {}
    nr_assignments = spec.count("=")
    tmp = ("," + spec).split("=")
    output: dict[str, str] = {}
    chain = ""
    for i in range(nr_assignments):
        residues = tmp[i].split(",")[1:]
        assigned_name = tmp[i + 1].split(",")[0]
        for residue in residues:
            fields = residue.split(":")
            if len(fields) == 1:
                resnum = fields[0]
            elif len(fields) == 2:
                chain, resnum = fields
            else:
                raise PreparationError(f"--his-states {spec!r}: too many ':' in {residue!r}")
            if not resnum:
                raise PreparationError(
                    f"--his-states {spec!r}: residue {residue!r} has no residue number"
                )
            key = f"{chain}:{resnum}"
            if key in output:
                raise PreparationError(
                    f"--his-states {spec!r} assigns residue {key} more than once "
                    "(meeko raises ValueError on repeated keys)"
                )
            output[key] = assigned_name
    return output


def _validate_his_states(spec: str) -> None:
    """Reject a ``-n`` spec meeko would silently ignore or explode on.

    meeko turns ``"A:94"`` (no ``=``) into ``{}`` -- an empty assignment, i.e. the user's
    explicit protonation intent is dropped without a word -- and raises ``ValueError`` on a
    repeated residue.  Since this whole gate exists to stop silent degradation, a malformed
    spec must fail here instead.  The generated (inferred) spec goes through this same
    check, so a bug in the inference cannot ship a spec meeko would mangle.
    """
    if "=" not in spec:
        raise PreparationError(
            f"--his-states {spec!r} has no '=' assignment; meeko would ignore it silently. "
            'Expected e.g. "A:94,218,364=HIE" (residues=template, chain carried forward)'
        )
    if not spec.split("=")[-1].strip():
        raise PreparationError(f"--his-states {spec!r} ends with an empty template name")
    # meeko takes the text before the next "=" (or the end) as the template name, so a
    # malformed "A:94,218=B:364=HIE" silently assigns the *residue spec* "B:364" as a
    # template.  A real template is a bare residue name (HIE, HID, HIP, CYX, ...).
    for group in spec.split("=")[1:]:
        # Each group after an "=" begins with that assignment's template name (everything
        # before the next comma or "=").
        name = group.split(",")[0].strip()
        if not _HIS_TEMPLATE_RE.match(name):
            raise PreparationError(
                f"--his-states {spec!r}: {name!r} is not a residue template name "
                '(expected e.g. HIE/HID/HIP, as in "A:94,218,364=HIE")'
            )
    for group in spec.split("=")[:-1]:
        if group.endswith(",") or ",," in group or group.strip() == "":
            raise PreparationError(f"--his-states {spec!r} contains an empty residue token")
    if spec.endswith(","):
        raise PreparationError(f"--his-states {spec!r} ends with an empty template name")
    _parse_his_states_spec(spec)


def _his_states_chains(spec: str) -> set[str]:
    """Chains named by a meeko ``-n`` spec; used only for diagnostics, never to rewrite it.

    Parsing only -- a spec meeko would mangle is *not* rejected here (that is
    :func:`_validate_his_states`'s job), so the two concerns stay separable and the
    carry-forward behaviour of ``"A:94,218=B:364=HIE"`` stays observable.
    """
    chains: set[str] = set()
    current = ""
    for group in spec.split("=")[:-1]:
        for token in group.split(","):
            token = token.strip()
            if ":" in token:
                current = token.split(":", 1)[0]
            chains.add(current)
    return chains


def _missing_heavy_atoms(records: list[_PdbRecord]) -> list[tuple[str, str, str, int]]:
    """Return ``(resname, chain, resseq+icode, n_missing)`` for standard residues
    whose heavy-atom inventory is short of the reference set.

    Only ATOM records of the 20 standard residues are checked; non-standard
    residues (MSE, modified residues), HETATM groups and hydrogens are ignored.
    Call after ``_resolve_altlocs`` so a residue is judged on its kept conformer
    (well-formed altloc groups carry the full inventory per conformer, so
    resolving first avoids false positives from split side chains).
    """
    present: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    for r in records:
        if r.record != "ATOM" or r.is_hydrogen:
            continue
        present[r.key].add(r.name)
    missing: list[tuple[str, str, str, int]] = []
    for (resname, chain, resseq, icode), names in present.items():
        ref = _RESIDUE_HEAVY_ATOMS.get(resname)
        if ref is None:
            continue
        n_missing = len(ref - names)
        if n_missing:
            missing.append((resname, chain, f"{resseq}{icode}", n_missing))
    return sorted(missing, key=lambda m: (m[1], m[2], m[0]))


def _count_pdbqt_polar_h(pdbqt_path: Path) -> int:
    """Count polar hydrogens (atom type ``HD``, PDBQT cols 78-79) in a receptor PDBQT."""
    n = 0
    with pdbqt_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")) and line[77:79].strip() == "HD":
                n += 1
    return n


def _short_id() -> str:
    return uuid.uuid4().hex[:8]


def _add_hydrogens(pdb_path: Path, out_path: Path) -> None:
    conv = ob.OBConversion()
    conv.SetInAndOutFormats("pdb", "pdb")
    mol = ob.OBMol()
    text = pdb_path.read_text(encoding="utf-8", errors="replace")
    if not conv.ReadString(mol, text):
        raise PreparationError(f"OpenBabel could not parse {pdb_path.name}")
    mol.AddHydrogens(True, True, 7.4)
    out_path.write_text(_regroup_residues(conv.WriteString(mol)), encoding="utf-8", newline="\n")


def _regroup_residues(pdb_text: str) -> str:
    """Make each residue's records contiguous (OpenBabel appends added H at the
    end; meeko requires contiguous residue blocks)."""
    atoms: list[str] = []
    other: list[str] = []
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            atoms.append(line)
        else:
            other.append(line)
    order: dict[tuple[str, str, str, str], int] = {}
    for line in atoms:
        key = (line[21:22], line[22:26], line[26:27], line[17:20])
        if key not in order:
            order[key] = len(order)
    atoms.sort(key=lambda line: order[(line[21:22], line[22:26], line[26:27], line[17:20])])
    body = [line for line in other if not line.startswith(("COMPND", "AUTHOR", "END"))]
    return "\n".join(body + atoms + ["END", ""])


def _meeko_receptor_argv(
    addh_pdb: Path,
    out_pdbqt: Path,
    flex_spec: str | None,
    his_states: str | None = None,
    allow_bad_res: bool = False,
) -> list[str]:
    base = out_pdbqt.with_suffix("")
    argv = [
        "mk_prepare_receptor",
        "--read_pdb",
        str(addh_pdb),
        "-o",
        str(base),
    ]
    # ``-p`` is nargs="*" in meeko, so every option that carries its own value must
    # precede it or the value would be swallowed as a -p filename.
    if his_states:
        argv += ["-n", his_states]
    if allow_bad_res:
        argv += ["-x"]
    argv += [
        "-p",
        "--forgive_extra_bonds",
    ]
    if flex_spec:
        argv += ["-f", flex_spec, "-j"]
    return argv


def _meeko_expected_output(out_pdbqt: Path, flex_spec: str | None) -> Path:
    base = out_pdbqt.with_suffix("")
    return base.parent / f"{base.name}_rigid.pdbqt" if flex_spec else out_pdbqt


def _run_meeko_receptor_inproc(
    addh_pdb: Path,
    out_pdbqt: Path,
    flex_spec: str | None = None,
    his_states: str | None = None,
    allow_bad_res: bool = False,
) -> Path | None:
    """Run mk_prepare_receptor in-process.

    The subprocess route is impossible in a PyInstaller-frozen app: ``sys.executable``
    is the backend executable, not a Python interpreter.  Meeko's CLI is plain Python
    and is safe to call in-process (the package entrypoint already preloads RDKit
    before OpenBabel), so use that as the primary route.
    """
    try:
        from meeko.cli import mk_prepare_receptor as cli
    except Exception as exc:
        raise PreparationError(f"meeko CLI unavailable in this build: {exc}") from exc

    argv = _meeko_receptor_argv(addh_pdb, out_pdbqt, flex_spec, his_states, allow_bad_res)
    stdout = io.StringIO()
    stderr = io.StringIO()
    with _MEEKO_LOCK:
        old_argv = sys.argv
        sys.argv = argv
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                cli.main()
        except SystemExit as exc:
            if exc.code not in (None, 0):
                tail = "\n".join((stdout.getvalue() + stderr.getvalue()).splitlines()[-10:])
                raise PreparationError(f"meeko receptor preparation failed: {tail}") from exc
        except Exception as exc:
            tail = "\n".join((stdout.getvalue() + stderr.getvalue()).splitlines()[-10:])
            raise PreparationError(f"meeko receptor preparation failed: {tail or exc}") from exc
        finally:
            sys.argv = old_argv

    expected = _meeko_expected_output(out_pdbqt, flex_spec)
    if not expected.is_file():
        tail = "\n".join((stdout.getvalue() + stderr.getvalue()).splitlines()[-10:])
        raise PreparationError(f"meeko receptor preparation produced no output: {tail}")
    base = out_pdbqt.with_suffix("")
    json_path = base.with_suffix(".json")
    return json_path if json_path.is_file() else None


def _run_meeko_receptor_subprocess(
    addh_pdb: Path,
    out_pdbqt: Path,
    flex_spec: str | None = None,
    his_states: str | None = None,
    allow_bad_res: bool = False,
) -> Path | None:
    """Legacy/dev fallback: run the meeko console script in a subprocess."""
    exe = Path(sys.executable).parent / "Scripts" / "mk_prepare_receptor.exe"
    cmd: list[str] = (
        [str(exe)] if exe.is_file() else [sys.executable, "-m", "meeko.cli.mk_prepare_receptor"]
    )
    base = out_pdbqt.with_suffix("")
    cmd += ["--read_pdb", str(addh_pdb), "-o", str(base)]
    if his_states:
        cmd += ["-n", his_states]
    if allow_bad_res:
        cmd += ["-x"]
    cmd += ["-p", "--forgive_extra_bonds"]
    if flex_spec:
        cmd += ["-f", flex_spec, "-j"]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PreparationError(f"meeko receptor preparation failed to run: {exc}") from exc
    expected = _meeko_expected_output(out_pdbqt, flex_spec)
    if proc.returncode != 0 or not expected.is_file():
        tail = "\n".join(((proc.stdout or "") + (proc.stderr or "")).splitlines()[-10:])
        raise PreparationError(f"meeko receptor preparation failed: {tail}")
    json_path = base.with_suffix(".json")
    return json_path if json_path.is_file() else None


def _run_meeko_receptor(
    addh_pdb: Path,
    out_pdbqt: Path,
    flex_spec: str | None = None,
    his_states: str | None = None,
    allow_bad_res: bool = False,
) -> Path | None:
    """Run meeko receptor preparation, preferring the frozen-safe in-process route."""
    try:
        return _run_meeko_receptor_inproc(addh_pdb, out_pdbqt, flex_spec, his_states, allow_bad_res)
    except PreparationError as exc:
        if getattr(sys, "frozen", False):
            raise
        log.warning("in-process meeko receptor preparation failed, trying CLI: %s", exc)
        return _run_meeko_receptor_subprocess(
            addh_pdb, out_pdbqt, flex_spec, his_states, allow_bad_res
        )


_PDBQT_BRANCH_RE = re.compile(r"^(ROOT|ENDROOT|BRANCH|ENDBRANCH|TORSDOF|REMARK)\s*")


def _obabel_pdb_to_pdbqt(pdb_path: Path, out_pdbqt: Path) -> None:
    """OpenBabel fallback PDB->PDBQT. OB emits ROOT/BRANCH torsion tags (often
    fixed-width, e.g. "BRANCH10011002") that vina rejects in a *rigid* receptor,
    so strip them out."""
    conv = ob.OBConversion()
    conv.SetInAndOutFormats("pdb", "pdbqt")
    mol = ob.OBMol()
    text = pdb_path.read_text(encoding="utf-8", errors="replace")
    if not conv.ReadString(mol, text):
        raise PreparationError("OpenBabel could not parse PDB for fallback PDBQT conversion")
    raw = conv.WriteString(mol)
    lines = [line for line in raw.splitlines() if line.strip() and not _PDBQT_BRANCH_RE.match(line)]
    if not any(line.startswith(("ATOM", "HETATM")) for line in lines):
        raise PreparationError("OpenBabel fallback produced an empty receptor PDBQT")
    out_pdbqt.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def restore_cocrystal_bond_orders(sdf_path: Path, smiles: str) -> tuple[Path, str | None]:
    """Graft real bond orders onto an extracted co-crystal SDF using a CCD SMILES.

    A PDB HETATM group has no bond orders, so the extracted SDF is a single-bonded
    skeleton (MK1 in 1HSG: C36H69N5O4 instead of C36H47N5O4).  ``AssignBondOrders-
    FromTemplate`` recovers the real chemistry from a curated SMILES while keeping
    the *crystal coordinates* -- which is what redocking needs.

    Returns ``(path, error)``.  On failure the original file is left untouched and
    the error is returned so the caller can surface it instead of degrading silently.
    """
    try:
        template = _Chem.MolFromSmiles(smiles)
        if template is None:
            return sdf_path, f"无法解析共晶配体 SMILES: {smiles!r}"
        raw = _Chem.MolFromMolFile(str(sdf_path), sanitize=False, removeHs=True)
        if raw is None:
            return sdf_path, f"无法读取共晶 SDF: {sdf_path}"
        # removeHs is a no-op under sanitize=False, so PDB HETATM hydrogens survive.
        # AssignBondOrdersFromTemplate needs the heavy-atom counts to agree (MIT in
        # 1ETR: 42 atoms with 7 explicit H vs a 35-heavy-atom template), so strip them
        # explicitly.  Coordinates of the heavy atoms are untouched.
        if any(a.GetAtomicNum() == 1 for a in raw.GetAtoms()):
            raw = _Chem.RemoveHs(raw, sanitize=False)
        fixed = AllChem.AssignBondOrdersFromTemplate(template, raw)
        if fixed is None:
            return sdf_path, "AssignBondOrdersFromTemplate 返回空（SMILES 与坐标不匹配）"
        sdf_path.write_text(_Chem.MolToMolBlock(fixed) + "\n$$$$\n", encoding="utf-8", newline="\n")
        return sdf_path, None
    except Exception as exc:  # 降级兜底
        return sdf_path, f"补全共晶键级失败: {exc}"


def prepare_receptor(
    content: bytes,
    filename: str,
    out_dir: Path,
    *,
    box: Box | None = None,
    his_states: str | None = None,
    allow_bad_res: bool = False,
    strict_receptor: bool = True,
    chain: str | None = None,
    keep_metals: str = "none",
    keep_waters: str = "none",
    water_max_bfactor: float = DEFAULT_WATER_MAX_BFACTOR,
    water_min_hbonds: int = DEFAULT_WATER_MIN_HBONDS,
) -> PreparedReceptor:
    """Prepare an uploaded PDB receptor: clean, protonate, write PDBQT.

    Correctness contract (optimization plan v2 §三):

    * ``chain`` restricts parsing to one chain *before* altloc resolution, co-crystal
      extraction and meeko, so protein and co-crystal ligands come from the same chain;
      an unknown chain raises ``PreparationError`` (available chains listed).
    * altloc disambiguation is always performed and reported in ``warnings``.
    * ``his_states`` (e.g. ``"A:94,218,364=HIE"``) is forwarded to meeko ``-n``;
      when omitted no state is guessed here -- meeko's template matching decides and
      a warning names the histidines it will decide for.
    * incomplete side chains: without ``box`` only a warning is emitted and ``-x`` is
      *not* enabled; with ``box`` and every incomplete residue >10 A from the box
      centre ``-x`` is enabled automatically (warning); an incomplete residue inside
      that shell raises ``PreparationError`` unless ``allow_bad_res`` downgrades it.
    * the output PDBQT must contain polar hydrogens: ``HD == 0`` raises
      ``PreparationError`` when ``strict_receptor`` (default), otherwise warns.
    * ``strict_receptor`` also forbids the Meeko->OpenBabel fallback: a meeko failure
      raises instead of degrading.  Only ``strict_receptor=False`` may fall back, and
      that path is then still subject to the post-hoc ``HD == 0`` gate.
    * the OpenBabel fallback is fed the *protonated* ``receptor_addH.pdb``; if that
      file does not exist the fallback refuses instead of emitting an H-free PDBQT.
    """
    if filename.lower().endswith((".cif", ".mmcif")):
        raise PreparationError("mmCIF input is not supported yet; please convert to PDB")
    if not filename.lower().endswith(".pdb"):
        raise PreparationError(f"unsupported receptor file type: {Path(filename).suffix}")
    if his_states is not None and not his_states.strip():
        his_states = None

    keep_metals_mode = (keep_metals or "none").strip().lower()
    if keep_metals_mode not in _KEEP_METALS_MODES:
        raise PreparationError(f"未知 --keep-metals 策略 {keep_metals!r}；仅支持 none|auto|all")
    # Fail closed on malformed --keep-waters spec before writing anything
    water_policy_mode, _ = _parse_keep_waters_policy(keep_waters)

    warnings: list[str] = []
    receptor_id = _short_id()
    rec_dir = out_dir / receptor_id
    rec_dir.mkdir(parents=True, exist_ok=True)

    original_pdb_path = rec_dir / "original.pdb"
    original_pdb_path.write_bytes(content)

    cofactor_profile: dict[str, Any] = {}
    try:
        cofactor_profile = profile_receptor(
            original_pdb_path,
            box_center=box.center if box is not None else None,
            box_size=box.size if box is not None else None,
            chain=chain,
        )
        cofactor_profile["keep_metals"] = keep_metals_mode
        cofactor_profile["kept_metals"] = []
        (rec_dir / "receptor_cofactors.json").write_text(
            json.dumps(cofactor_profile, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if cofactor_profile.get("warnings"):
            warnings = list(cofactor_profile["warnings"]) + warnings
        if cofactor_profile.get("severity") == "critical":
            LEDGER.record(
                "RECEPTOR_COFACTOR_CRITICAL",
                "; ".join(cofactor_profile.get("warnings") or [])[:240],
                origin="prep.receptor.prepare_receptor",
            )
    except Exception as exc:  # 降级兜底: profiling never blocks prep
        log.warning("Receptor cofactor profiling skipped: %s", exc)
    try:
        text = content.decode("utf-8", errors="replace")
    except Exception as exc:
        raise PreparationError(f"could not decode receptor file: {exc}") from exc
    records = _parse_pdb(text)
    if not any(r.record == "ATOM" for r in records):
        raise PreparationError("no ATOM records found in receptor PDB")

    # Chain selection is a parsing-time filter: everything downstream (altloc,
    # co-crystals, the written PDBs, meeko) sees only the requested chain.
    records, chain_warnings = _select_chain(records, chain)
    warnings.extend(chain_warnings)

    # Alternate conformers must be resolved before anything downstream (cocrystal
    # centroids, protein PDB, meeko) sees the coordinates.
    records, altloc_warnings = _resolve_altlocs(records)
    warnings.extend(altloc_warnings)
    chains = sorted({r.chain for r in records if r.record == "ATOM"})

    het_groups: dict[tuple[str, str, str, str], list[_PdbRecord]] = defaultdict(list)
    for r in records:
        if r.record == "HETATM":
            het_groups[r.key].append(r)

    cocrystals: list[CocrystalLigand] = []
    for (resname, het_chain, _, _), group in sorted(het_groups.items()):
        if resname in _EXCLUDE:
            continue
        heavy = [r for r in group if not r.is_hydrogen]
        if len(heavy) < 5:
            continue
        n = len(heavy)
        cocrystals.append(
            CocrystalLigand(
                resname=resname,
                chain=het_chain,
                n_atoms=n,
                center=(
                    round(sum(r.x for r in heavy) / n, 3),
                    round(sum(r.y for r in heavy) / n, 3),
                    round(sum(r.z for r in heavy) / n, 3),
                ),
            )
        )

    # Extract each candidate's conformation as SDF for the co-crystal reference;
    # the sidecar cocrystals.json keeps the mapping (model stays unchanged).
    # Chem 由模块顶部 isort: off 段导入（rdkit 必须先于 openbabel 加载），此处不要重复局部导入。
    cocrystal_meta: list[dict] = []
    for (resname, het_chain, _, _), group in sorted(het_groups.items()):
        if resname in _EXCLUDE:
            continue
        heavy = [r for r in group if not r.is_hydrogen]
        if len(heavy) < 5:
            continue
        sdf_name = f"cocrystal_{resname}_{het_chain}.sdf"
        sdf_path = rec_dir / sdf_name
        block = "\n".join(r.line for r in group) + "\nEND\n"
        mol = _Chem.MolFromPDBBlock(block, sanitize=False, removeHs=False)
        try:
            if mol is not None and mol.GetNumAtoms() > 0:
                sdf_path.write_text(
                    _Chem.MolToMolBlock(mol) + "\n$$$$\n", encoding="utf-8", newline="\n"
                )
                # R7: a PDB HETATM group carries no bond orders (CONECT gives
                # connectivity only), so this SDF is a *single-bonded skeleton*: for
                # MK1 in 1HSG it comes out as C36H69N5O4 instead of C36H47N5O4, i.e.
                # 22 extra hydrogens.  It is still useful for geometry (coordinates
                # and the box centre are exact), but it must never be presented as
                # the ligand's chemical identity.  Consumers that need identity have
                # to supply a curated CCD SMILES (see prep.identity).
                cocrystal_meta.append(
                    {
                        "resname": resname,
                        "chain": het_chain,
                        "sdf_path": str(sdf_path),
                        "bond_orders": "unknown",
                        "chemistry_reliable": False,
                        "note": (
                            "PDB HETATM 抽取的结构不含键级（CONECT 只给连接关系），"
                            "此 SDF 仅为单键骨架，几何坐标可靠但化学身份不可靠；"
                            "需要身份判定时请提供该共晶配体的 CCD SMILES。"
                        ),
                    }
                )
                warnings.append(
                    f"共晶配体 {resname}:{het_chain} 的 SDF 不含键级（PDB 限制），"
                    "仅可用于几何定位；用于身份/立体化学判定请提供 CCD SMILES"
                )
                LEDGER.record(
                    "COCRYSTAL_BOND_ORDERS",
                    f"{resname}:{het_chain} 的 SDF 无键级，化学身份不可靠",
                    origin="prep.receptor.prepare_receptor",
                )
        except Exception as exc:  # 降级兜底
            warnings.append(f"共晶配体 {resname}:{het_chain} SDF 抽取失败: {exc}")
            sdf_path.unlink(missing_ok=True)
    (rec_dir / "cocrystals.json").write_text(
        json.dumps(cocrystal_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    clean_lines: Iterable[str] = (
        r.line for r in records if r.record == "ATOM" or r.resname not in _WATERS
    )
    clean_path = rec_dir / "receptor_clean.pdb"
    with clean_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(clean_lines))
        fh.write("\nEND\n")

    addh_path = rec_dir / "receptor_addH.pdb"
    pdbqt_path = rec_dir / "receptor.pdbqt"
    try:
        _add_hydrogens(clean_path, addh_path)
    except PreparationError as exc:
        warnings.append(f"protonation skipped: {exc}")
        addh_path.unlink(missing_ok=True)
    # Docking needs a free binding pocket, so the rigid receptor PDBQT is built
    # from protein (ATOM) records only. meeko assigns charges/protonation from
    # its own residue templates; feeding it the no-hydrogen file avoids the
    # ambiguous histidine states explicit OpenBabel hydrogens can trigger.
    protein_path = rec_dir / "receptor_protein.pdb"
    with protein_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(r.line for r in records if r.record == "ATOM"))
        fh.write("\nEND\n")

    # --- incomplete side chains: graded handling (plan v2 P0a-1 / §三) ---------
    missing = _missing_heavy_atoms(records)
    use_x = False
    if missing:
        n_res = len(missing)
        sample = ", ".join(f"{res} {ch}{seq}(-{n})" for res, ch, seq, n in missing[:5])
        if len(missing) > 5:
            sample += f", ... (+{len(missing) - 5} more)"
        if box is None:
            if allow_bad_res:
                # plan v2 P0a-1: without a box the *default* is warning-only, but an explicit
                # allow_bad_res is exactly the "I accept the risk" switch that enables -x.
                use_x = True
                warnings.append(
                    f"incomplete side chains: {n_res} residue(s) lack heavy atoms [{sample}]; "
                    "allow_bad_res=True without a docking box -> meeko -x enabled, so meeko "
                    "will DELETE residues that match no template (box membership unknown)"
                )
                LEDGER.record(
                    "RECEPTOR_INCOMPLETE_SIDECHAIN",
                    f"{n_res} residue(s) with missing heavy atoms, -x enabled (allow_bad_res, no box)",
                    origin="prep.receptor.prepare_receptor",
                )
            else:
                warnings.append(
                    f"incomplete side chains: {n_res} residue(s) lack heavy atoms [{sample}]; "
                    "no docking box given so meeko -x was NOT enabled "
                    "(pass box= to auto-allow, or allow_bad_res=True)"
                )
                LEDGER.record(
                    "RECEPTOR_INCOMPLETE_SIDECHAIN",
                    f"{n_res} residue(s) with missing heavy atoms, -x not enabled (no box)",
                    origin="prep.receptor.prepare_receptor",
                )
        else:
            inside, outside = _split_missing_by_box(missing, records, box)
            if inside and not allow_bad_res:
                detail = ", ".join(f"{res} {ch}{seq}(-{n})" for res, ch, seq, n in inside[:5])
                raise PreparationError(
                    "incomplete side chains inside the docking box (>10 A rule): "
                    f"{detail} -- rebuild/repair the structure or pass allow_bad_res=True "
                    "to let meeko delete them (-x)"
                )
            use_x = True
            if inside:
                warnings.append(
                    "incomplete side chains inside the docking box: "
                    f"{', '.join(f'{res} {ch}{seq}(-{n})' for res, ch, seq, n in inside)}; "
                    "allow_bad_res=True -> meeko -x will DELETE these residues near the pocket"
                )
                LEDGER.record(
                    "RECEPTOR_BAD_RES_IN_BOX",
                    f"{len(inside)} incomplete residue(s) inside box deleted via -x (allow_bad_res)",
                    origin="prep.receptor.prepare_receptor",
                )
            if outside:
                warnings.append(
                    f"incomplete side chains >{BAD_RES_BOX_SHELL_A:g} A outside the box centre: "
                    f"{', '.join(f'{res} {ch}{seq}(-{n})' for res, ch, seq, n in outside)}; "
                    "meeko -x enabled to delete them"
                )
    elif allow_bad_res:
        use_x = True
        warnings.append(
            "allow_bad_res=True: meeko -x enabled although no incomplete residue was detected"
        )

    his_source: str | None = None
    if his_states:
        # A spec naming a chain that chain selection removed (or that never existed) would
        # make meeko fail on "Residue IDs in set_template not found"; in non-strict mode
        # that failure would then be absorbed by the OpenBabel fallback, i.e. the user's
        # explicit protonation intent would be silently dropped.  Refuse instead.
        _validate_his_states(his_states)
        # A PDB with a blank chain column is stored as "_" internally but spelled "" in a
        # meeko spec, so both sides are normalised before comparing.
        known_chains = {"" if c == "_" else c for c in chains}
        unknown = sorted(_his_states_chains(his_states) - known_chains)
        if unknown:
            shown = ", ".join(repr(c) if c == "" else c for c in unknown)
            raise PreparationError(
                f"--his-states references chain(s) {shown} not present in the receptor "
                f"(chains: {', '.join(chains) or 'none'})"
                + (f" after --chain {chain}" if chain else "")
            )
        warnings.append(
            f"histidine protonation: explicit template(s) {his_states} forwarded to meeko -n "
            "(automatic inference is skipped: an explicit spec always wins)"
        )
        his_inference: dict[str, str] = {}
        his_evidence: list[str] = []
        his_unresolved: list[str] = []
        his_source = "explicit"
    else:
        # plan v2 P0a-1: infer the tautomer from the local hydrogen-bond network instead of
        # leaving every histidine to meeko's guess -- but only where the geometry actually
        # decides it, and always say which residues stayed unresolved.
        his_inference, his_evidence, his_unresolved = _infer_his_states(records)
        inferred_spec = _his_states_from_assignments(his_inference)
        if inferred_spec:
            # The heuristic emits the spec, so it must satisfy exactly the same contract as a
            # user-supplied one (no empty tokens, no duplicate residues, a real "=" group).
            # A failure here is a bug in this module, not user input, hence the bare assert
            # plus the explicit raise below so a -O build cannot ship a malformed spec.
            try:
                _validate_his_states(inferred_spec)
            except PreparationError as exc:  # pragma: no cover - defensive
                raise PreparationError(
                    f"internal error: inferred --his-states spec {inferred_spec!r} is malformed: {exc}"
                ) from exc
            his_states = inferred_spec
            his_source = "inferred"
            warnings.append(
                f"histidine protonation: inferred {len(his_inference)} state(s) from the local "
                f"hydrogen-bond network ({HIS_HBOND_CUTOFF_A:g} A, outward-side rule) and "
                f"forwarded to meeko -n: {inferred_spec}"
            )
        his_res = _histidine_residues(records)
        if his_res:
            # Only residues the inference could NOT decide are named as "left to meeko";
            # listing every histidine would read as if none of them had been resolved.
            if his_unresolved:
                shown = ", ".join(his_unresolved[:8]) + (
                    f", ... (+{len(his_unresolved) - 8} more)" if len(his_unresolved) > 8 else ""
                )
                warnings.append(
                    f"histidine protonation: {len(his_unresolved)} of {len(his_res)} histidine(s) "
                    f"left to meeko default template matching (evidence insufficient, NOT guessed) "
                    f"[{shown}] -- pass --his-states for explicit control "
                    "(e.g. --his-states A:94,218,364=HIE)"
                )
            else:
                shown = ", ".join(his_res[:8]) + (
                    f", ... (+{len(his_res) - 8} more)" if len(his_res) > 8 else ""
                )
                warnings.append(
                    f"histidine protonation: all {len(his_res)} histidine(s) resolved by "
                    f"inference [{shown}]"
                )
        else:
            warnings.append(
                "histidine protonation: no histidine residue present; meeko default applies "
                "(specify --his-states for explicit control)"
            )
        warnings.extend(his_evidence)

    try:
        _run_meeko_receptor(protein_path, pdbqt_path, his_states=his_states, allow_bad_res=use_x)
    except PreparationError as exc:
        if strict_receptor:
            # plan v2 §三: strict mode makes the Meeko->OpenBabel fallback a blocker, not a
            # warning.  Degrading here is how an H-free receptor used to reach docking.
            LEDGER.record(
                "RECEPTOR_OBABEL_FALLBACK",
                f"meeko failed; fallback blocked (strict_receptor): {exc}",
                origin="prep.receptor.prepare_receptor",
            )
            raise PreparationError(
                "meeko receptor preparation failed and strict_receptor is on: the OpenBabel "
                f"fallback is disabled. Fix the structure or pass --no-strict-receptor "
                f"to allow the fallback (still subject to the HD gate): {exc}"
            ) from exc
        log.warning("meeko receptor route failed, falling back to OpenBabel: %s", exc)
        warnings.append(f"meeko receptor preparation failed, used OpenBabel fallback: {exc}")
        LEDGER.record(
            "RECEPTOR_OBABEL_FALLBACK",
            f"meeko failed, OpenBabel fallback used (strict_receptor=False): {exc}",
            origin="prep.receptor.prepare_receptor",
        )
        # Never feed the H-stripped protein PDB to OpenBabel: that path is what produced
        # the silent HD=0 receptors in the MKK4 run.  The protonated addH file is required.
        if not addh_path.is_file():
            raise PreparationError(
                "meeko receptor preparation failed and the protonated PDB "
                f"({addh_path.name}) is unavailable; refusing to build an H-free PDBQT: {exc}"
            ) from exc
        _obabel_pdb_to_pdbqt(addh_path, pdbqt_path)

    # --- post-hoc HD gate (plan v2 §三: HD=0 -> block by default) --------------
    n_hd = _count_pdbqt_polar_h(pdbqt_path)
    if n_hd == 0:
        if strict_receptor:
            LEDGER.record(
                "RECEPTOR_HD_ZERO",
                f"receptor PDBQT has 0 polar hydrogens; blocked (strict_receptor): {pdbqt_path}",
                origin="prep.receptor.prepare_receptor",
            )
            raise PreparationError("receptor.pdbqt has 0 polar hydrogens (HD)")
        warnings.append(
            f"strict_receptor=False: receptor.pdbqt has 0 polar hydrogens (HD) [{pdbqt_path}] "
            "-- continuing with an H-free receptor"
        )
        LEDGER.record(
            "RECEPTOR_HD_ZERO",
            f"receptor PDBQT has 0 polar hydrogens; accepted (--no-strict-receptor): {pdbqt_path}",
            origin="prep.receptor.prepare_receptor",
        )

    kept_metals = _append_kept_metals_to_pdbqt(
        pdbqt_path, records, cofactor_profile, keep_metals_mode
    )
    if kept_metals:
        warnings.insert(
            0,
            f"KEEP_METALS ({keep_metals_mode}): 已在 receptor.pdbqt 中保留金属离子 {', '.join(kept_metals)}",
        )
        cofactor_profile["kept_metals"] = kept_metals

    kept_waters, kept_waters_meta, water_warnings = _append_kept_waters_to_pdbqt(
        pdbqt_path,
        records,
        box=box,
        cocrystals=cocrystals,
        keep_waters=keep_waters,
        max_bfactor=water_max_bfactor,
        min_hbonds=water_min_hbonds,
    )
    warnings.extend(water_warnings)
    if kept_waters:
        warnings.insert(
            0,
            f"KEEP_WATERS ({water_policy_mode}): 已在 receptor.pdbqt 中保留 {len(kept_waters)} 个保守结构水 "
            f"(neutral TIP3P OA+2xHD): {', '.join(kept_waters[:6])}"
            + (f" ... (+{len(kept_waters) - 6})" if len(kept_waters) > 6 else ""),
        )
    cofactor_profile["keep_waters"] = keep_waters
    cofactor_profile["kept_waters"] = kept_waters_meta
    if kept_metals or kept_waters or water_policy_mode != "none":
        (rec_dir / "receptor_cofactors.json").write_text(
            json.dumps(cofactor_profile, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return PreparedReceptor(
        id=receptor_id,
        pdbqt_path=str(pdbqt_path),
        original_path=str(rec_dir / "original.pdb"),
        chains=chains,
        cocrystal_ligands=cocrystals,
        warnings=warnings,
        his_states=his_states,
        altloc_resolved=_altloc_resolved_summary(altloc_warnings),
        n_polar_h=n_hd,
        chain_selected=chain.strip() if chain else None,
        his_states_source=his_source,
        kept_waters=kept_waters,
    )


def _altloc_resolved_summary(altloc_warnings: list[str]) -> list[str]:
    """Turn ``altloc resolved: GLU A 352 kept B (occ 0.55), dropped A (9 atoms)`` into ``GLU:A:352=B``."""
    out: list[str] = []
    for w in altloc_warnings:
        parts = w.split()
        if len(parts) >= 6 and parts[0] == "altloc" and parts[1] == "resolved:":
            resname, chain, resseq, kept = parts[2], parts[3], parts[4], parts[6]
            out.append(f"{resname}:{chain}:{resseq}={kept}")
    return out


def _split_missing_by_box(
    missing: list[tuple[str, str, str, int]],
    records: list[_PdbRecord],
    box: Box,
) -> tuple[list[tuple[str, str, str, int]], list[tuple[str, str, str, int]]]:
    """Split incomplete residues into (inside, outside) of the 10 A shell around ``box.center``.

    Distance is the minimum over the residue's own present heavy atoms, so a side
    chain whose CA sits at the box edge counts as inside.
    """
    cx, cy, cz = box.center
    coords: dict[tuple[str, str, str, str], list[tuple[float, float, float]]] = defaultdict(list)
    for r in records:
        if r.record == "ATOM" and not r.is_hydrogen:
            coords[r.key].append((r.x, r.y, r.z))
    inside: list[tuple[str, str, str, int]] = []
    outside: list[tuple[str, str, str, int]] = []
    for resname, chain, seq, n in missing:
        icode = seq[-1] if seq and seq[-1].isalpha() else ""
        resseq = seq[: -len(icode)] if icode else seq
        pts = coords.get((resname, chain, resseq, icode), [])
        dmin = min(
            (((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) ** 0.5 for x, y, z in pts), default=0.0
        )
        (inside if dmin <= BAD_RES_BOX_SHELL_A else outside).append((resname, chain, seq, n))
    return inside, outside


_RES_SPEC_RE = re.compile(r"^([A-Za-z0-9_]):(\d+[A-Za-z]?)$")


def _copy_receptor_context(base_dir: Path, variant_dir: Path) -> None:
    """Copy the files analysis/report/pocket/crystal endpoints need into a variant.

    ``prepare_flex_variant`` only writes rigid/flex PDBQT files.  The job-scoped
    analysis and report endpoints resolve the protein PDB from the receptor's own
    directory, so without this the flexible variant docks fine but every downstream
    endpoint fails with FileNotFoundError.
    """
    for name in ("receptor_protein.pdb", "receptor_clean.pdb", "receptor_addH.pdb"):
        src = base_dir / name
        if src.is_file():
            shutil.copy2(src, variant_dir / name)

    meta_path = base_dir / "cocrystals.json"
    if not meta_path.is_file():
        return
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(meta, list):
        return
    updated: list[dict] = []
    for item in meta:
        if not isinstance(item, dict):
            continue
        src_sdf = Path(str(item.get("sdf_path", "")))
        if src_sdf.is_file():
            dst_sdf = variant_dir / src_sdf.name
            if not dst_sdf.is_file():
                shutil.copy2(src_sdf, dst_sdf)
            item = {**item, "sdf_path": str(dst_sdf)}
        updated.append(item)
    (variant_dir / "cocrystals.json").write_text(
        json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def prepare_flex_variant(
    base: PreparedReceptor,
    flex_residues: list[str],
    out_dir: Path,
) -> PreparedReceptor:
    """Build a flexible-residue variant of a prepared base receptor.

    flex_residues entries are "CHAIN:RESNUM" (e.g. "A:42"), max 10.
    """
    if not flex_residues:
        raise PreparationError("flex_residues 不能为空，请至少指定一个残基。")
    if len(flex_residues) > 10:
        raise PreparationError(f"柔性残基最多 10 个（提交了 {len(flex_residues)} 个）。")

    base_dir = Path(base.original_path).parent
    protein_path = base_dir / "receptor_protein.pdb"
    if not protein_path.is_file():
        raise PreparationError(f"基础受体缺少蛋白 PDB：{protein_path}")
    available: set[tuple[str, str]] = set()
    for line in protein_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ATOM  ") and len(line) >= 26:
            available.add((line[21:22].strip(), line[22:27].strip()))
    specs: list[str] = []
    for spec in flex_residues:
        m = _RES_SPEC_RE.match(spec.strip())
        if not m:
            raise PreparationError(
                f"残基格式错误：{spec!r}（应为 链:序号，如 A:42）。可用链: {sorted(base.chains)}"
            )
        chain, resnum = m.group(1), m.group(2)
        if chain not in base.chains:
            raise PreparationError(f"链 {chain} 不存在于受体中。可用链: {sorted(base.chains)}")
        if (chain, resnum) not in available:
            raise PreparationError(f"残基 {spec} 不存在于受体中。可用链: {sorted(base.chains)}")
        specs.append(f"{chain}:{resnum}")

    variant_id = _short_id()
    var_dir = out_dir / variant_id
    var_dir.mkdir(parents=True, exist_ok=True)
    # keep the uploaded structure traceable: link the base original
    shutil.copy2(base.original_path, var_dir / "original.pdb")
    out_base = var_dir / "receptor"
    # Carry the base receptor's explicit histidine templates into the variant: without -n
    # meeko would re-assign every histidine from scratch, so a variant of a receptor that
    # was prepared as HIE could silently come out with a different protonation state.
    _run_meeko_receptor(
        protein_path,
        out_base.with_suffix(".pdbqt"),
        flex_spec=",".join(specs),
        his_states=base.his_states,
    )
    rigid_pdbqt = var_dir / "receptor_rigid.pdbqt"
    flex_pdbqt = var_dir / "receptor_flex.pdbqt"
    json_path = var_dir / "receptor.json"
    if not rigid_pdbqt.is_file() or not flex_pdbqt.is_file():
        raise PreparationError("meeko 柔性变体输出不完整（缺少 rigid/flex PDBQT）。")
    _copy_receptor_context(base_dir, var_dir)
    n_hd = _count_pdbqt_polar_h(rigid_pdbqt)
    variant_warnings: list[str] = []
    if base.his_states:
        variant_warnings.append(
            f"histidine protonation: inherited {base.his_states} from parent receptor {base.id}"
        )
    if n_hd == 0:
        # Same post-hoc gate as prepare_receptor: a flex variant must not be the way an
        # H-free rigid PDBQT slips back into docking.
        raise PreparationError(
            f"柔性变体 {variant_id} 的 receptor_rigid.pdbqt 无极性氢 (HD=0)；"
            "请检查基础受体或改用 prepare_receptor 重建"
        )
    return PreparedReceptor(
        id=variant_id,
        pdbqt_path=str(rigid_pdbqt),
        original_path=str(var_dir / "original.pdb"),
        chains=list(base.chains),
        cocrystal_ligands=list(base.cocrystal_ligands),
        warnings=variant_warnings,
        flex_residues=specs,
        flex_pdbqt_path=str(flex_pdbqt),
        receptor_json_path=str(json_path) if json_path.is_file() else None,
        parent_id=base.id,
        his_states=base.his_states,
        n_polar_h=n_hd,
        chain_selected=base.chain_selected,
    )
