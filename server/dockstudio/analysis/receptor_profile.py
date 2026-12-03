"""Receptor cofactor / covalent-site profile (P0a-1 extension, §9.2.6).

Receptor preparation strips HETATM records.  That is right for waters and buffer
molecules and **wrong** for a catalytic metal: the 8YP5 crystal carries ``MG A 502``
bridging the co-crystallised ligand, and its deletion silently changes the pocket.
This module never edits a structure; it *reports* what the preparation step is about
to drop so the warning can be shown on the first line of a report:

* metals (``MG ZN MN FE CA CO NI CU``) with their distance to the docking box, to the
  nearest co-crystal ligand atom and their coordinating protein atoms;
* ``LINK`` / ``SSBOND`` records (covalent connectivity);
* a CYS ``SG`` within ``covalent_cutoff`` Å of any non-water HETATM atom
  (a covalent-inhibitor candidate).

Severity ``critical`` is raised for a metal within ``critical_dist`` Å (default 3.0)
of a ligand atom or of a box-inside pocket residue, and for a CYS-SG contact below
``covalent_cutoff`` (default 4.5 Å).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

METAL_ELEMENTS: frozenset[str] = frozenset({"MG", "ZN", "MN", "FE", "CA", "CO", "NI", "CU"})
_IGNORED_HET: frozenset[str] = frozenset({"HOH", "WAT", "DOD"})


def _xyz(line: str) -> tuple[float, float, float] | None:
    try:
        return float(line[30:38]), float(line[38:46]), float(line[46:54])
    except ValueError:
        return None


def _dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.dist(a, b)


def _box_distance(
    point: tuple[float, float, float],
    center: tuple[float, float, float],
    size: tuple[float, float, float],
) -> float:
    """Distance from ``point`` to the box surface (0.0 when inside)."""
    outside = [max(0.0, abs(point[i] - center[i]) - size[i] / 2.0) for i in range(3)]
    return math.sqrt(sum(o * o for o in outside))


def _element(line: str) -> str:
    el = line[76:78].strip().upper() if len(line) >= 78 else ""
    return el or line[12:16].strip().upper().lstrip("0123456789")[:2]


def profile_receptor(
    pdb_path: Path,
    *,
    box_center: tuple[float, float, float] | None = None,
    box_size: tuple[float, float, float] | None = None,
    chain: str | None = None,
    pocket_margin: float = 5.0,
    critical_dist: float = 3.0,
    covalent_cutoff: float = 4.5,
) -> dict[str, Any]:
    """Return the cofactor/covalent profile of ``pdb_path`` (never modifies it)."""
    path = Path(pdb_path)
    if not path.is_file():
        raise FileNotFoundError(f"receptor PDB not found: {path}")
    have_box = box_center is not None and box_size is not None
    wanted_chain = chain.strip().upper() if chain else None

    protein: list[tuple[str, int, str, tuple[float, float, float]]] = []
    metals: list[dict[str, Any]] = []
    het_atoms: list[tuple[str, str, int, str, tuple[float, float, float]]] = []
    links: list[str] = []
    ssbonds: list[str] = []

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        rec = line[:6]
        if rec == "LINK  ":
            links.append(line.rstrip())
        elif rec == "SSBOND":
            ssbonds.append(line.rstrip())
        elif rec == "ATOM  ":
            xyz = _xyz(line)
            if xyz is None:
                continue
            chain_id = line[21:22].strip().upper() or "_"
            if wanted_chain is not None and chain_id != wanted_chain:
                continue
            try:
                resnum = int(line[22:26])
            except ValueError:
                continue
            protein.append(
                (
                    f"{line[17:20].strip().upper()}{resnum}:{chain_id}",
                    resnum,
                    line[12:16].strip().upper(),
                    xyz,
                )
            )
        elif rec == "HETATM":
            xyz = _xyz(line)
            if xyz is None:
                continue
            chain = line[21:22].strip().upper() or "_"
            if wanted_chain is not None and chain != wanted_chain:
                continue
            resname = line[17:20].strip().upper()
            if resname in _IGNORED_HET:
                continue
            try:
                resnum = int(line[22:26])
            except ValueError:
                resnum = 0
            el = _element(line)
            if resname in METAL_ELEMENTS or (el in METAL_ELEMENTS and resname == el):
                metals.append(
                    {
                        "element": el if el in METAL_ELEMENTS else resname,
                        "label": f"{resname} {chain} {resnum}",
                        "xyz": xyz,
                    }
                )
            else:
                het_atoms.append((resname, chain, resnum, line[12:16].strip().upper(), xyz))

    metal_reports: list[dict[str, Any]] = []
    warnings: list[str] = []
    critical = False
    for metal in metals:
        xyz = metal["xyz"]
        coord = sorted({label for label, _rn, _an, pxyz in protein if _dist(xyz, pxyz) <= 2.8})
        lig_d = min((_dist(xyz, a[4]) for a in het_atoms), default=None)
        box_d = _box_distance(xyz, box_center, box_size) if have_box else None
        in_pocket = bool(have_box and box_d is not None and box_d <= pocket_margin)
        near_ligand = lig_d is not None and lig_d < critical_dist
        entry = {
            "element": metal["element"],
            "label": metal["label"],
            "xyz": [round(v, 3) for v in xyz],
            "dist_to_box_A": None if box_d is None else round(box_d, 2),
            "in_pocket_margin": in_pocket,
            "min_dist_to_ligand_A": None if lig_d is None else round(lig_d, 2),
            "coordinating_residues": coord,
        }
        metal_reports.append(entry)
        if near_ligand or in_pocket:
            critical = True
            why = (
                f"距共晶配体 {lig_d:.2f} Å"
                if near_ligand and lig_d is not None
                else "位于对接盒口袋范围内"
            )
            warnings.append(
                f"CRITICAL_METAL: {metal['label']} {why}；受体准备会删除 HETATM，"
                "必须评估该金属是否参与结合（桥连/催化）后再决定保留或剔除"
            )
        else:
            warnings.append(f"METAL_PRESENT: {metal['label']} 位于口袋之外，已记录")

    cys_contacts: list[dict[str, Any]] = []
    for label, _rn, aname, pxyz in protein:
        if not label.startswith("CYS") or aname != "SG":
            continue
        for resname, chain, resnum, _an, hxyz in het_atoms:
            d = _dist(pxyz, hxyz)
            if d < covalent_cutoff:
                cys_contacts.append(
                    {
                        "cys": label,
                        "het": f"{resname} {chain} {resnum}",
                        "dist_A": round(d, 2),
                    }
                )
                break
    for c in cys_contacts:
        critical = True
        warnings.append(
            f"CRITICAL_COVALENT: {c['cys']} SG 距 {c['het']} {c['dist_A']} Å (< {covalent_cutoff} Å)，"
            "可能为共价结合位点，非共价对接会低估/错估该配体"
        )

    return {
        "source_pdb": path.name,
        "box": None if not have_box else {"center": list(box_center), "size": list(box_size)},
        "metals": metal_reports,
        "n_link_records": len(links),
        "n_ssbond_records": len(ssbonds),
        "link_records": links[:20],
        "covalent_cys_contacts": cys_contacts,
        "severity": "critical" if critical else ("info" if metal_reports else "none"),
        "warnings": warnings,
    }
