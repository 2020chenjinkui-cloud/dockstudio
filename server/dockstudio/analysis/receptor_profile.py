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

import itertools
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


def _bfactor(line: str) -> float | None:
    if len(line) < 66:
        return None
    try:
        return float(line[60:66])
    except ValueError:
        return None


def _parse_header_seqadv_and_missing(
    lines: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, set[int]]]:
    """Extract experimental metadata, SEQADV engineering mutations, and REMARK 465 missing residues."""
    header: dict[str, Any] = {
        "method": "",
        "resolution_A": None,
        "title": "",
        "is_predicted": False,
    }
    titles: list[str] = []
    seqadv: list[dict[str, Any]] = []
    missing_465: dict[str, set[int]] = {}
    for line in lines:
        if line.startswith("EXPDTA"):
            header["method"] = line[10:].strip()
        elif line.startswith("REMARK   2 RESOLUTION."):
            tok = line[22:].replace("ANGSTROMS.", "").strip().split()
            if tok:
                try:
                    header["resolution_A"] = float(tok[0])
                except ValueError:
                    pass
        elif line.startswith("TITLE"):
            titles.append(line[10:].strip())
        elif line.startswith("SEQADV"):
            comment = line[49:].strip()
            resn = line[12:15].strip().upper()
            ch = line[16:17].strip().upper() or "_"
            try:
                resnum = int(line[18:22])
            except ValueError:
                resnum = None
            db_resn = line[39:42].strip().upper()
            seqadv.append(
                {
                    "resn": resn,
                    "chain": ch,
                    "resnum": resnum,
                    "db_resn": db_resn,
                    "comment": comment,
                }
            )
        elif line.startswith("REMARK 465"):
            body = line[10:].strip()
            if not body or body.startswith(("MISSING", "M RES", "THE FOLLOWING", "MODEL")):
                continue
            parts = body.split()
            if len(parts) >= 3:
                # Format: [M] RESNAME CHAIN RESSEQ
                idx_off = 1 if len(parts) >= 4 and parts[0].isdigit() else 0
                if idx_off + 2 < len(parts):
                    ch = parts[idx_off + 1].strip().upper() or "_"
                    try:
                        rnum = int(parts[idx_off + 2].rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
                        missing_465.setdefault(ch, set()).add(rnum)
                    except ValueError:
                        pass
    header["title"] = " ".join(titles)[:240]
    probe_txt = f"{header['title']} {header['method']}".upper()
    if any(
        tag in probe_txt
        for tag in (
            "ALPHAFOLD",
            "PREDICTED",
            "THEORETICAL MODEL",
            "COMPUTED",
            "ROSETTAFOLD",
            "ESMFOLD",
        )
    ):
        header["is_predicted"] = True
    return header, seqadv, missing_465


def profile_receptor(
    pdb_path: Path,
    *,
    box_center: tuple[float, float, float] | None = None,
    box_size: tuple[float, float, float] | None = None,
    chain: str | None = None,
    pocket_margin: float = 5.0,
    critical_dist: float = 3.0,
    covalent_cutoff: float = 4.5,
    pocket_radius: float = 8.0,
) -> dict[str, Any]:
    """Return the cofactor/covalent/pocket-quality profile of ``pdb_path`` (never modifies it)."""
    path = Path(pdb_path)
    if not path.is_file():
        raise FileNotFoundError(f"receptor PDB not found: {path}")
    have_box = box_center is not None and box_size is not None
    wanted_chain = chain.strip().upper() if chain else None

    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    header, seqadv, missing_465 = _parse_header_seqadv_and_missing(raw_lines)

    protein: list[tuple[str, str, int, str, tuple[float, float, float], float | None]] = []
    metals: list[dict[str, Any]] = []
    het_atoms: list[tuple[str, str, int, str, tuple[float, float, float]]] = []
    links: list[str] = []
    ssbonds: list[str] = []

    for line in raw_lines:
        if line.startswith("ENDMDL"):
            break
        rec = line[:6]
        if rec == "LINK  ":
            links.append(line.rstrip())
        elif rec == "SSBOND":
            ssbonds.append(line.rstrip())
        elif rec == "ATOM  ":
            alt = line[16:17] if len(line) > 16 else " "
            if alt not in (" ", "A", ""):
                continue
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
                    chain_id,
                    resnum,
                    line[12:16].strip().upper(),
                    xyz,
                    _bfactor(line),
                )
            )
        elif rec == "HETATM":
            xyz = _xyz(line)
            if xyz is None:
                continue
            het_chain = line[21:22].strip().upper() or "_"
            if wanted_chain is not None and het_chain != wanted_chain:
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
                        "label": f"{resname} {het_chain} {resnum}",
                        "xyz": xyz,
                    }
                )
            else:
                het_atoms.append((resname, het_chain, resnum, line[12:16].strip().upper(), xyz))

    metal_reports: list[dict[str, Any]] = []
    warnings: list[str] = []
    critical = False
    for metal in metals:
        xyz = metal["xyz"]
        coord = sorted(
            {label for label, _ch, _rn, _an, pxyz, _bf in protein if _dist(xyz, pxyz) <= 2.8}
        )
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
    for label, _ch, _rn, aname, pxyz, _bf in protein:
        if not label.startswith("CYS") or aname != "SG":
            continue
        for resname, het_chain, resnum, _an, hxyz in het_atoms:
            d = _dist(pxyz, hxyz)
            if d < covalent_cutoff:
                cys_contacts.append(
                    {
                        "cys": label,
                        "het": f"{resname} {het_chain} {resnum}",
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

    # Pocket-level structural quality checks: SEQADV mutations, backbone breaks, AlphaFold pLDDT
    pocket_keys: set[tuple[str, int]] = set()
    if box_center is not None:
        for _label, ch, rn, _an, pxyz, _bf in protein:
            if (
                _dist(pxyz, box_center) <= pocket_radius
                or have_box
                and box_size is not None
                and _box_distance(pxyz, box_center, box_size) == 0.0
            ):
                pocket_keys.add((ch, rn))

    pocket_mutations: list[dict[str, Any]] = []
    for mut in seqadv:
        if mut["resnum"] is None or "MUTATION" not in mut["comment"].upper():
            continue
        if pocket_keys and (mut["chain"], mut["resnum"]) in pocket_keys:
            pocket_mutations.append(mut)
    if pocket_mutations:
        mut_txt = ", ".join(
            f"{m['chain']}:{m['db_resn'] or '?'}{m['resnum']}{m['resn']}"
            for m in pocket_mutations[:6]
        )
        warnings.append(f"POCKET_MUTATION: 口袋附近存在工程突变 ({mut_txt})，与天然序列存在差异")

    # Detect backbone peptide breaks (C -> next N > 2.2 Å) or REMARK 465 missing residues flanking pocket
    backbone_cn: dict[tuple[str, int], dict[str, tuple[float, float, float]]] = {}
    for _label, ch, rn, aname, pxyz, _bf in protein:
        if aname in ("C", "N"):
            backbone_cn.setdefault((ch, rn), {})[aname] = pxyz
    by_chain_res: dict[str, list[int]] = {}
    for ch, rn in sorted(backbone_cn):
        by_chain_res.setdefault(ch, []).append(rn)
    pocket_breaks: list[dict[str, Any]] = []
    for ch, rnums in by_chain_res.items():
        for prev_r, next_r in itertools.pairwise(rnums):
            c_xyz = backbone_cn[(ch, prev_r)].get("C")
            n_xyz = backbone_cn[(ch, next_r)].get("N")
            cn_dist = _dist(c_xyz, n_xyz) if (c_xyz is not None and n_xyz is not None) else None
            has_465 = any(m in missing_465.get(ch, set()) for m in range(prev_r + 1, next_r))
            is_break = (
                next_r > prev_r + 1 and (has_465 or (cn_dist is not None and cn_dist > 2.2))
            ) or (cn_dist is not None and cn_dist > 2.2)
            near_pocket = bool(
                pocket_keys and ((ch, prev_r) in pocket_keys or (ch, next_r) in pocket_keys)
            )
            if is_break and near_pocket:
                pocket_breaks.append(
                    {
                        "chain": ch,
                        "after_resnum": prev_r,
                        "next_resnum": next_r,
                        "cn_dist_A": None if cn_dist is None else round(cn_dist, 2),
                        "recorded_in_remark465": has_465,
                    }
                )
    if pocket_breaks:
        brk_txt = ", ".join(
            f"{b['chain']}:{b['after_resnum']}-{b['next_resnum']}" for b in pocket_breaks[:6]
        )
        warnings.append(
            f"POCKET_BACKBONE_BREAK: 口袋附近存在主链断点/缺失残基 ({brk_txt})，可能影响结合模式"
        )

    pocket_mean_plddt: float | None = None
    if header["is_predicted"] and pocket_keys:
        plddts = [
            bf
            for _label, ch, rn, aname, _pxyz, bf in protein
            if aname == "CA" and bf is not None and (ch, rn) in pocket_keys
        ]
        if plddts:
            pocket_mean_plddt = round(sum(plddts) / len(plddts), 1)
            if pocket_mean_plddt < 50.0:
                critical = True
                warnings.append(
                    f"CRITICAL_LOW_POCKET_PLDDT: 预测结构口袋残基平均 pLDDT 仅 {pocket_mean_plddt:.1f} (< 50)，局部构象不可靠"
                )
            elif pocket_mean_plddt < 70.0:
                warnings.append(
                    f"LOW_POCKET_PLDDT: 预测结构口袋残基平均 pLDDT 为 {pocket_mean_plddt:.1f} (< 70)，局部可信度偏低"
                )

    has_warn = bool(
        metal_reports
        or pocket_mutations
        or pocket_breaks
        or (pocket_mean_plddt is not None and pocket_mean_plddt < 70.0)
    )
    return {
        "source_pdb": path.name,
        "box": None if not have_box else {"center": list(box_center), "size": list(box_size)},
        "header": header,
        "metals": metal_reports,
        "n_link_records": len(links),
        "n_ssbond_records": len(ssbonds),
        "link_records": links[:20],
        "covalent_cys_contacts": cys_contacts,
        "pocket_mutations": pocket_mutations,
        "pocket_breaks": pocket_breaks,
        "pocket_mean_plddt": pocket_mean_plddt,
        "severity": "critical" if critical else ("info" if has_warn else "none"),
        "warnings": warnings,
    }
