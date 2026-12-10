"""PLIP worker: runs in an ISOLATED process to escape rdkit<->openbabel ABI conflicts.

IMPORTANT: this file is executed directly by path (NOT as a package module),
so `dockstudio/__init__` (which preloads rdkit) must NOT run here — do not add
any `dockstudio.` imports. Only openbabel/plip/std imports allowed.

Usage: python plip_worker.py <protein.pdb> <pose.sdf> <work_dir>
Stdout: JSON array of interaction dicts {type, residue, distance, detail}.
Exit code: 0 on success (even with zero interactions); !=0 on failure.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path


def _patch_openbabel_for_plip() -> None:
    from openbabel import pybel

    orig = pybel.Molecule.write

    def write(self, format="smi", filename=None, overwrite=False, opt=None):
        try:
            return orig(self, format, filename, overwrite, opt)
        except ValueError as exc:
            if "inchikey" in str(exc):
                return ""
            raise

    pybel.Molecule.write = write


def _build_complex_pdb(protein_pdb: Path, pose_sdf: Path, out_path: Path) -> None:
    """SDF pose -> PDB via pybel（worker 里不碰 rdkit）。string I/O 兜中文路径。"""
    from openbabel import pybel

    sd_text = pose_sdf.read_text(encoding="utf-8", errors="replace")
    mol = pybel.readstring("sdf", sd_text)
    if mol is None or mol.OBMol.NumAtoms() == 0:
        raise ValueError(f"OpenBabel could not read pose {pose_sdf}")
    lig_lines = []
    for line in mol.write("pdb").splitlines():
        if line.startswith("HETATM"):
            lig_lines.append(line[:17] + "LIG" + line[20:22] + "Z" + line[23:])
    protein_lines = [
        line
        for line in protein_pdb.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip() not in ("END", "")
    ]
    out_path.write_text("\n".join(protein_lines + lig_lines + ["END", ""]), encoding="utf-8")


def _coords_of(obj: object) -> list[float] | None:
    """Extract 3D Cartesian coordinates from a PLIP atom/ring/charge object."""
    if obj is None:
        return None
    raw = getattr(obj, "coords", None)
    if raw is None:
        raw = getattr(obj, "center", None)
    if raw is None and isinstance(obj, (tuple, list)) and len(obj) >= 3:
        raw = obj
    if raw is None:
        return None
    try:
        return [round(float(raw[0]), 3), round(float(raw[1]), 3), round(float(raw[2]), 3)]
    except (TypeError, ValueError, IndexError):
        return None


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: plip_worker.py <protein.pdb> <pose.sdf> <work_dir>", file=sys.stderr)
        return 2
    protein_pdb, pose_sdf, work_dir = (Path(a) for a in sys.argv[1:4])
    work_dir.mkdir(parents=True, exist_ok=True)

    _patch_openbabel_for_plip()
    from plip.structure.preparation import PDBComplex

    logging.disable(logging.CRITICAL)
    try:
        complex_pdb = work_dir / "plip_complex.pdb"
        _build_complex_pdb(protein_pdb, pose_sdf, complex_pdb)
        complex_ = PDBComplex()
        complex_.load_pdb(str(complex_pdb))
        complex_.analyze()
    finally:
        logging.disable(logging.NOTSET)

    interactions: list[dict] = []
    for bs in complex_.interaction_sets.values():
        for hb in list(bs.hbonds_ldon) + list(bs.hbonds_pdon):
            role = "蛋白供体" if hb.protisdon else "配体供体"
            part = "侧链" if getattr(hb, "sidechain", False) else "主链"
            angle_val = getattr(hb, "angle", None)
            interactions.append(
                {
                    "type": "hbond",
                    "residue": f"{hb.restype}{hb.resnr}:{hb.reschain}",
                    "distance": float(hb.distance_ad),
                    "angle": round(float(angle_val), 1) if angle_val is not None else None,
                    "detail": f"{role}({part})",
                    "protein_coords": _coords_of(hb.d if hb.protisdon else hb.a),
                    "ligand_coords": _coords_of(hb.a if hb.protisdon else hb.d),
                }
            )
        for hc in bs.hydrophobic_contacts:
            interactions.append(
                {
                    "type": "hydrophobic",
                    "residue": f"{hc.restype}{hc.resnr}:{hc.reschain}",
                    "distance": float(hc.distance),
                    "protein_coords": _coords_of(getattr(hc, "bsatom", None)),
                    "ligand_coords": _coords_of(getattr(hc, "ligatom", None)),
                }
            )
        for pi in bs.pistacking:
            interactions.append(
                {
                    "type": "pi_stacking",
                    "residue": f"{pi.restype}{pi.resnr}:{pi.reschain}",
                    "distance": float(pi.distance),
                    "detail": str(getattr(pi, "type", "")),
                    "protein_coords": _coords_of(getattr(pi, "proteinring", None)),
                    "ligand_coords": _coords_of(getattr(pi, "ligandring", None)),
                }
            )
        for sb in list(bs.saltbridge_lneg) + list(bs.saltbridge_pneg):
            protispos = getattr(sb, "protispos", True)
            p_obj = getattr(sb, "positive", None) if protispos else getattr(sb, "negative", None)
            l_obj = getattr(sb, "negative", None) if protispos else getattr(sb, "positive", None)
            interactions.append(
                {
                    "type": "salt_bridge",
                    "residue": f"{sb.restype}{sb.resnr}:{sb.reschain}",
                    "distance": float(sb.distance),
                    "detail": "蛋白正电" if protispos else "配体正电",
                    "protein_coords": _coords_of(p_obj),
                    "ligand_coords": _coords_of(l_obj),
                }
            )
        for pc in list(getattr(bs, "pication_laro", [])) + list(getattr(bs, "pication_paro", [])):
            protcharged = getattr(pc, "protcharged", True)
            p_obj = getattr(pc, "charge", None) if protcharged else getattr(pc, "ring", None)
            l_obj = getattr(pc, "ring", None) if protcharged else getattr(pc, "charge", None)
            interactions.append(
                {
                    "type": "pi_cation",
                    "residue": f"{pc.restype}{pc.resnr}:{pc.reschain}",
                    "distance": float(pc.distance),
                    "detail": str(getattr(pc, "type", "")),
                    "protein_coords": _coords_of(p_obj),
                    "ligand_coords": _coords_of(l_obj),
                }
            )
        for xb in bs.halogen_bonds:
            interactions.append(
                {
                    "type": "halogen",
                    "residue": f"{xb.restype}{xb.resnr}:{xb.reschain}",
                    "distance": float(xb.distance),
                    "protein_coords": _coords_of(getattr(xb, "acc", None)),
                    "ligand_coords": _coords_of(getattr(xb, "don", None)),
                }
            )
    json.dump(interactions, sys.stdout, ensure_ascii=False)
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
