"""Docking -> MD / MM-PBSA export bridge (P2-15).

``export_md_bundle`` turns a receptor PDB plus docked ligand SDFs into the inputs a
GROMACS run needs, and refuses the three failures the MKK4 project hit by hand:

* **numbering drift** - GROMACS renumbers residues ``1..N`` (MKK4 chain A starts
  at UniProt 80, hence the ``+79`` shift).  ``residue_mapping.json`` records the
  complete ``md_index <-> chain/resnum/icode/resname`` table plus the constant
  ``offset`` (or ``null`` when numbering has gaps), so a hydrogen-bond occupancy
  can be translated back without arithmetic in someone's head;
* **broken ligand geometry** - every ligand passes the *same* PoseCheck bond-length
  gate the screening runner and ``export_poses`` use (1.9 Å single-bond ceiling,
  no second threshold).  Virginiamycin M1 (19.04 Å) is stopped here;
* **incomplete input** - a ligand without explicit hydrogens, without a 3D
  conformer or split into several fragments is not an MD input.

``gate="error"`` (default) raises :class:`DockingError`; ``"warn"`` records the
finding in the manifest and still writes nothing for a *failed* ligand.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rdkit import Chem

from ..logging import get_logger
from ..models import DockingError
from .export import POSECHECK_GATE_ERROR, POSECHECK_GATE_WARN, gate_pose_bond_lengths
from .receptor_profile import METAL_ELEMENTS

log = get_logger("analysis.md_export")

_AA_RECORDS = ("ATOM  ",)
_OPENFF_ELEMENTS: frozenset[str] = frozenset({"H", "C", "N", "O", "S", "P", "F", "Cl", "Br", "I"})
_MD_COFACTORS: frozenset[str] = frozenset(
    {
        "HEM",
        "HEC",
        "HEA",
        "HEB",
        "COH",
        "FAD",
        "FMN",
        "NAD",
        "NAP",
        "NDP",
        "NAI",
        "SF4",
        "FES",
        "H4B",
        "MTE",
        "MOS",
        "MOM",
        "DYI",
        "MCN",
        "MGD",
        "PCD",
    }
)
_MEMBRANE_KEYWORDS: tuple[str, ...] = (
    "TRANSMEMBRANE",
    "MEMBRANE",
    "GPCR",
    "ION CHANNEL",
    "TRANSPORTER",
    "LIPID BILAYER",
)


def check_receptor_for_md(
    pdb_path: Path,
    *,
    chain: str | None = None,
    max_internal_gap: int = 12,
    membrane_confirmed: bool = False,
) -> dict[str, Any]:
    """Pre-MD physical prerequisite audit for a receptor PDB.

    Detects cofactors/metals lacking standard Amber protein parameters,
    transmembrane protein annotations requiring a lipid bilayer, overly long
    internal missing loops (> ``max_internal_gap``), and unrecorded backbone
    breaks (C->N distance > 2.2 Å without REMARK 465).
    """
    path = Path(pdb_path)
    if not path.is_file():
        raise FileNotFoundError(f"receptor PDB not found: {path}")
    wanted = chain.strip().upper() if chain else None
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    meta_text: list[str] = []
    missing_465: dict[str, set[int]] = {}
    cofactors: set[str] = set()
    metals: set[str] = set()
    backbone: dict[tuple[str, int], dict[str, tuple[float, float, float]]] = {}

    for line in lines:
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("HEADER", "TITLE", "COMPND", "KEYWDS")):
            meta_text.append(line[6:].upper())
        elif line.startswith("REMARK 465"):
            body = line[10:].strip()
            if body and not body.startswith(("MISSING", "M RES", "THE FOLLOWING", "MODEL")):
                parts = body.split()
                idx_off = 1 if len(parts) >= 4 and parts[0].isdigit() else 0
                if idx_off + 2 < len(parts):
                    ch = parts[idx_off + 1].strip().upper() or "_"
                    if wanted is None or ch == wanted:
                        try:
                            rnum = int(parts[idx_off + 2].rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
                            missing_465.setdefault(ch, set()).add(rnum)
                        except ValueError:
                            pass
        elif line.startswith("ATOM  ") and len(line) >= 54:
            ch = line[21:22].strip().upper() or "_"
            if wanted is not None and ch != wanted:
                continue
            alt = line[16:17]
            if alt not in (" ", "A", ""):
                continue
            aname = line[12:16].strip().upper()
            if aname not in ("C", "N"):
                continue
            try:
                rnum = int(line[22:26])
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            backbone.setdefault((ch, rnum), {})[aname] = xyz
        elif line.startswith("HETATM") and len(line) >= 27:
            ch = line[21:22].strip().upper() or "_"
            if wanted is not None and ch != wanted:
                continue
            resname = line[17:20].strip().upper()
            el = line[76:78].strip().upper() if len(line) >= 78 else ""
            if resname in _MD_COFACTORS:
                cofactors.add(f"{resname}:{ch}")
            elif resname in METAL_ELEMENTS or (el in METAL_ELEMENTS and resname == el):
                metals.add(f"{resname}:{ch}")

    by_chain: dict[str, list[int]] = {}
    for ch, rn in sorted(backbone):
        by_chain.setdefault(ch, []).append(rn)

    long_gaps: list[dict[str, Any]] = []
    unrecorded_breaks: list[dict[str, Any]] = []
    for ch, rnums in by_chain.items():
        for prev_r, next_r in itertools.pairwise(rnums):
            gap_len = next_r - prev_r - 1
            c_xyz = backbone[(ch, prev_r)].get("C")
            n_xyz = backbone[(ch, next_r)].get("N")
            cn_dist = math.dist(c_xyz, n_xyz) if (c_xyz is not None and n_xyz is not None) else None
            has_465 = any(m in missing_465.get(ch, set()) for m in range(prev_r + 1, next_r))
            if gap_len > max_internal_gap:
                long_gaps.append(
                    {"chain": ch, "after": prev_r, "next": next_r, "missing_residues": gap_len}
                )
            elif cn_dist is not None and cn_dist > 2.2 and not has_465:
                unrecorded_breaks.append(
                    {"chain": ch, "after": prev_r, "next": next_r, "cn_dist_A": round(cn_dist, 2)}
                )

    joined_meta = " ".join(meta_text)
    membrane_suspected = any(kw in joined_meta for kw in _MEMBRANE_KEYWORDS)

    blockers: list[str] = []
    warnings: list[str] = []
    if cofactors:
        blockers.append(f"含标准蛋白力场未覆盖辅基: {', '.join(sorted(cofactors))}")
    if metals:
        blockers.append(f"含金属离子需显式配位/参数处理: {', '.join(sorted(metals))}")
    if membrane_suspected and not membrane_confirmed:
        blockers.append("检测到跨膜/膜蛋白关键词，纯水盒子模拟缺乏脂双层物理环境")
    if long_gaps:
        g_txt = ", ".join(
            f"{g['chain']}:{g['after']}-{g['next']}({g['missing_residues']}aa)"
            for g in long_gaps[:5]
        )
        blockers.append(f"存在过长内部缺失环 (>{max_internal_gap} 个残基): {g_txt}")
    if unrecorded_breaks:
        b_txt = ", ".join(
            f"{b['chain']}:{b['after']}-{b['next']}({b['cn_dist_A']}Å)"
            for b in unrecorded_breaks[:5]
        )
        warnings.append(f"检测到无 REMARK 465 记录的主链几何断裂: {b_txt}")

    return {
        "ready": len(blockers) == 0,
        "blockers": blockers,
        "warnings": warnings,
        "cofactors": sorted(cofactors),
        "metals": sorted(metals),
        "long_gaps": long_gaps,
        "unrecorded_breaks": unrecorded_breaks,
        "membrane_suspected": membrane_suspected,
    }


def build_residue_mapping(pdb_path: Path, chain: str | None = None) -> dict[str, Any]:
    """Return the GROMACS ``1..N`` <-> original-numbering table of ``pdb_path``.

    Residues are taken in file order from ``ATOM`` records (one entry per unique
    ``(chain, resnum, icode)``); alternate locations do not duplicate a residue.
    ``chain`` restricts the table to one chain (a multi-chain table renumbers
    continuously, exactly like ``pdb2gmx``).
    """
    path = Path(pdb_path)
    if not path.is_file():
        raise FileNotFoundError(f"receptor PDB not found: {path}")
    wanted = chain.strip().upper() if chain else None
    seen: set[tuple[str, int, str]] = set()
    residues: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith(_AA_RECORDS) or len(line) < 27:
            continue
        ch = line[21:22].strip().upper() or "_"
        if wanted is not None and ch != wanted:
            continue
        try:
            resnum = int(line[22:26])
        except ValueError:
            continue
        icode = line[26:27].strip()
        key = (ch, resnum, icode)
        if key in seen:
            continue
        seen.add(key)
        residues.append(
            {
                "md_index": len(residues) + 1,
                "chain": ch,
                "resnum": resnum,
                "icode": icode,
                "resname": line[17:20].strip().upper(),
            }
        )
    if not residues:
        raise ValueError(
            f"no ATOM residues found in {path}" + (f" for chain {wanted}" if wanted else "")
        )

    chains = sorted({r["chain"] for r in residues})
    offsets = {r["resnum"] - r["md_index"] for r in residues}
    gaps: list[dict[str, Any]] = []
    prev = None
    for r in residues:
        if prev is not None and r["chain"] == prev["chain"] and r["resnum"] != prev["resnum"] + 1:
            gaps.append(
                {"chain": r["chain"], "after_resnum": prev["resnum"], "next_resnum": r["resnum"]}
            )
        prev = r
    return {
        "source_pdb": path.name,
        "chains": chains,
        "n_residues": len(residues),
        # one constant only if a single chain has no gaps and no insertion codes
        "offset": next(iter(offsets)) if len(offsets) == 1 else None,
        "n_numbering_gaps": len(gaps),
        "gaps": gaps[:50],
        "residues": residues,
    }


def lookup_md_index(
    mapping: dict[str, Any], chain: str, resnum: int, icode: str = ""
) -> int | None:
    """MD index of ``chain:resnum`` (``None`` when the residue is not in the table)."""
    for r in mapping["residues"]:
        if r["chain"] == chain.upper() and r["resnum"] == resnum and r["icode"] == icode:
            return int(r["md_index"])
    return None


@dataclass
class LigandExportReport:
    name: str
    source: str
    ok: bool
    output: str | None = None
    problems: list[str] = field(default_factory=list)


def check_ligand_for_md(
    sdf_path: Path, *, gate: str = POSECHECK_GATE_ERROR
) -> tuple[Chem.Mol | None, list[str]]:
    """Completeness + geometry checks of one docked ligand SDF.

    Returns ``(mol_or_None, problems)``.  ``problems`` empty == deliverable.  The
    bond-length gate raises under ``gate="error"``; under ``"warn"`` its alerts are
    returned as problems (a ligand with problems is never written).
    """
    path = Path(sdf_path)
    problems: list[str] = []
    mol = Chem.MolFromMolBlock(
        path.read_text(encoding="utf-8", errors="replace"), sanitize=False, removeHs=False
    )
    if mol is None:
        return None, [f"RDKit 无法解析 {path.name}"]
    if mol.GetNumConformers() == 0:
        problems.append("没有 3D 构象")
    if not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
        problems.append("缺少显式氢（MD 输入必须加氢）")
    if len(Chem.GetMolFrags(mol)) > 1:
        problems.append(f"含 {len(Chem.GetMolFrags(mol))} 个不连通片段（缺环/断键）")
    bad_elems = sorted({a.GetSymbol() for a in mol.GetAtoms()} - _OPENFF_ELEMENTS)
    if bad_elems:
        problems.append(f"含 OpenFF Sage 力场未覆盖元素 ({', '.join(bad_elems)})，禁止直接导出 MD")
    if problems:
        return mol, problems
    alerts = gate_pose_bond_lengths(path, gate=gate, label=path.name)
    problems.extend(alerts)
    return mol, problems


PBC_SCRIPT_TEMPLATE = """#!/usr/bin/env bash
# Generated by `dockstudio export-md` - PBC clean-up before analysis / gmx_MMPBSA.
# Fix the placeholders (md.tpr / md.xtc / group names) for your own run.
set -euo pipefail
TPR="${1:-md.tpr}"
XTC="${2:-md.xtc}"
OUT="${3:-md_center.xtc}"
# -pbc mol keeps molecules whole, -center puts the complex in the box, -ur compact
# wraps solvent around it; this removes the "ligand jumps across the box" artefact.
echo "Protein_LIG System" | gmx trjconv -s "$TPR" -f "$XTC" -o "$OUT" -pbc mol -center -ur compact
"""

MMPBSA_TEMPLATE = """&general
  sys_name="{sys_name}",
  startframe={startframe}, endframe={endframe}, interval={interval},
  verbose=2,
/
&gb
  igb=5, saltcon=0.150,
/
"""


def export_md_bundle(
    receptor_pdb: Path,
    ligand_sdfs: list[Path],
    out_dir: Path,
    *,
    chain: str | None = None,
    gate: str = POSECHECK_GATE_ERROR,
    startframe: int = 1,
    endframe: int = 101,
    interval: int = 1,
    strict_receptor_gate: bool = False,
    membrane_confirmed: bool = False,
) -> dict[str, Any]:
    """Write ``residue_mapping.json`` + gated ligand SDFs + script templates.

    Returns the manifest (also written as ``md_bundle_manifest.json``).  The input
    files are never modified.  With ``gate="error"`` the *first* failing ligand
    raises :class:`DockingError` before anything for it is written.
    """
    gate_norm = (
        POSECHECK_GATE_WARN if str(gate).lower() == POSECHECK_GATE_WARN else POSECHECK_GATE_ERROR
    )
    readiness = check_receptor_for_md(
        receptor_pdb, chain=chain, membrane_confirmed=membrane_confirmed
    )
    if strict_receptor_gate and not readiness["ready"]:
        raise DockingError("MD 受体前置检查未通过: " + "; ".join(readiness["blockers"]))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    mapping = build_residue_mapping(receptor_pdb, chain)
    (out / "residue_mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    lig_dir = out / "ligands"
    reports: list[LigandExportReport] = []
    for sdf in ligand_sdfs:
        sdf = Path(sdf)
        mol, problems = check_ligand_for_md(sdf, gate=gate_norm)
        if problems:
            if gate_norm == POSECHECK_GATE_ERROR:
                raise DockingError(f"MD 导出拦截 {sdf.name}: " + "; ".join(problems))
            log.warning("MD export skipped %s: %s", sdf.name, "; ".join(problems))
            reports.append(LigandExportReport(sdf.stem, str(sdf), False, None, problems))
            continue
        lig_dir.mkdir(parents=True, exist_ok=True)
        dest = lig_dir / f"{sdf.stem}.sdf"
        dest.write_text(Chem.MolToMolBlock(mol), encoding="utf-8", newline="\n")
        reports.append(LigandExportReport(sdf.stem, str(sdf), True, str(dest.relative_to(out)), []))

    (out / "gmx_pbc_prep.sh").write_text(PBC_SCRIPT_TEMPLATE, encoding="utf-8", newline="\n")
    (out / "mmpbsa.in").write_text(
        MMPBSA_TEMPLATE.format(
            sys_name=Path(receptor_pdb).stem,
            startframe=startframe,
            endframe=endframe,
            interval=interval,
        ),
        encoding="utf-8",
        newline="\n",
    )
    manifest = {
        "receptor": Path(receptor_pdb).name,
        "chain": chain,
        "gate": gate_norm,
        "receptor_md_readiness": readiness,
        "n_residues": mapping["n_residues"],
        "residue_offset": mapping["offset"],
        "n_numbering_gaps": mapping["n_numbering_gaps"],
        "ligands": [r.__dict__ for r in reports],
        "n_ligands_ok": sum(1 for r in reports if r.ok),
        "n_ligands_blocked": sum(1 for r in reports if not r.ok),
        "files": ["residue_mapping.json", "gmx_pbc_prep.sh", "mmpbsa.in"],
    }
    (out / "md_bundle_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return manifest
