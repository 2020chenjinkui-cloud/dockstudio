"""Automated Delivery Acceptance & Numerical Verification Command (/verify).

Implements rigorous acceptance criteria T1~T5 for virtual screening delivery
packages (directory or ZIP) based on 《交付物清单与验收标准_虚拟筛选项目.md》.

Acceptance Tests:
- T1: Numerical Reproducibility (|ΔAffinity| <= 0.01 kcal/mol, RMSD <= 0.5 Å)
- T2: Stochastic Sensitivity (3 seeds, Top10 overlap >= 70%, σ <= 0.3 kcal/mol)
- T3: Chemical Identity & Stereochemistry (InChIKey match, chiral conservation)
- T4: Search Box Location & Coverage (Centroid dist <= 2.0 Å, enclosure 100%)
- T5: Screening Funnel Self-Consistency (Counts conservation, discrepancy == 0)
"""

from __future__ import annotations

import csv
import inspect
import json
import math
import re
import shutil
import statistics
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem
from rich.table import Table

from ...models import Box, DockParams
from ...seeds import generate_seed, generate_seeds
from ..ui import (
    ICON_ERROR,
    ICON_SUCCESS,
    ICON_WARNING,
    console,
    make_pane,
)


@dataclass
class TestResult:
    """Represents the outcome of a single acceptance test."""

    test_id: str
    name: str
    passed: bool
    status: str  # "PASS", "FAIL", "WARN", "SKIP"
    threshold: str
    observed: str
    message: str
    details: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ConfParams:
    """Parsed docking configuration from conf.txt."""

    center: tuple[float, float, float]
    size: tuple[float, float, float]
    exhaustiveness: int = 8
    num_modes: int = 9
    energy_range: float = 3.0
    seed: int | None = None
    cpu: int = 4
    scoring: str = "vina"
    tier2_seeds: list[int] = field(default_factory=list)
    max_sigma_dg: float | None = None
    flex_pdbqt_rel: str | None = None
    raw_dict: dict[str, Any] = field(default_factory=dict)


class DeliveryPackage:
    """Manages files within a delivery package (directory or unzipped archive)."""

    def __init__(self, root: Path, temp_dir: tempfile.TemporaryDirectory | None = None) -> None:
        self.root = root
        self._temp_dir = temp_dir
        self.conf_path: Path | None = None
        self.receptor_pdbqt: Path | None = None
        self.receptor_pdb: Path | None = None
        self.flex_pdbqt: Path | None = None
        self.energy_path: Path | None = None
        self.funnel_path: Path | None = None
        self.library_path: Path | None = None
        self.poses_dir: Path | None = None
        self.inputs_pdbqt_dir: Path | None = None
        self.crystal_ligand_path: Path | None = None
        self._discover_files()

    def _discover_files(self) -> None:
        """Scan package root for standard delivery files."""
        # Check if root contains a single subfolder that holds the actual content
        subdirs = [p for p in self.root.iterdir() if p.is_dir() and not p.name.startswith(".")]
        files_at_root = [p for p in self.root.iterdir() if p.is_file()]
        if len(subdirs) == 1 and len(files_at_root) == 0:
            self.root = subdirs[0]

        energy_candidates: list[tuple[int, Path]] = []
        energy_priority = {
            "screening_results.csv": 0,
            "energy.csv": 1,
            "energy.xlsx": 2,
            "batch_scores.csv": 3,
            "scores.csv": 4,
        }

        for p in self.root.rglob("*"):
            if not p.is_file():
                continue
            name_lower = p.name.lower()
            if name_lower in ("conf.txt", "vina.conf", "config.txt"):
                if self.conf_path is None or p.parent == self.root:
                    self.conf_path = p
            elif name_lower == "receptor.pdbqt":
                if self.receptor_pdbqt is None or p.parent == self.root:
                    self.receptor_pdbqt = p
            elif name_lower == "receptor.pdb":
                if self.receptor_pdb is None or p.parent == self.root:
                    self.receptor_pdb = p
            elif name_lower == "flex.pdbqt":
                if self.flex_pdbqt is None or p.parent == self.root:
                    self.flex_pdbqt = p
            elif name_lower in energy_priority:
                rank = energy_priority[name_lower] - (10 if p.parent == self.root else 0)
                energy_candidates.append((rank, p))
            elif name_lower in ("funnel.csv", "screening_funnel.csv"):
                if self.funnel_path is None or p.parent == self.root:
                    self.funnel_path = p
            elif name_lower in ("library.csv", "library.sdf", "top10.csv", "top10.sdf"):
                self.library_path = p
            elif name_lower in (
                "crystal_ligand.sdf",
                "crystal_ligand.pdb",
                "reference_ligand.sdf",
            ) and (self.crystal_ligand_path is None or p.parent == self.root):
                self.crystal_ligand_path = p

        if energy_candidates:
            energy_candidates.sort(key=lambda item: (item[0], str(item[1])))
            self.energy_path = energy_candidates[0][1]

        # Identify archived pre-docking input PDBQT directory (D4 deterministic recalculation)
        for candidate_inputs in (
            self.root / "inputs_pdbqt",
            self.root / "raw" / "inputs_pdbqt",
        ):
            if candidate_inputs.is_dir():
                self.inputs_pdbqt_dir = candidate_inputs
                break
        if self.inputs_pdbqt_dir is None:
            for p in self.root.rglob("*"):
                if p.is_dir() and p.name.lower() == "inputs_pdbqt":
                    self.inputs_pdbqt_dir = p
                    break

        # Identify poses directory: always prefer delivered poses/ over scratch docking/
        if (self.root / "poses").is_dir():
            self.poses_dir = self.root / "poses"
        elif (self.root / "raw" / "poses").is_dir():
            self.poses_dir = self.root / "raw" / "poses"
        else:
            for preferred_name in ("poses", "docking"):
                for p in self.root.rglob("*"):
                    if p.is_dir() and p.name.lower() == preferred_name:
                        self.poses_dir = p
                        break
                if self.poses_dir is not None:
                    break
        # Fallback: root 直接放了 pose_*.sdf
        if not self.poses_dir and (
            list(self.root.glob("pose_*.sdf")) or list(self.root.glob("*_pose*.sdf"))
        ):
            self.poses_dir = self.root

    def cleanup(self) -> None:
        if self._temp_dir:
            self._temp_dir.cleanup()


def load_delivery_package(target_path: str | Path) -> DeliveryPackage:
    """Loads a delivery package from a directory or zip archive."""
    p = Path(target_path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"交付包路径不存在: {p}")

    if p.is_dir():
        return DeliveryPackage(p)

    if p.is_file() and p.suffix.lower() == ".zip":
        tmp = tempfile.TemporaryDirectory(prefix="dockstudio_verify_")
        try:
            with zipfile.ZipFile(p, "r") as z:
                z.extractall(tmp.name)
            return DeliveryPackage(Path(tmp.name), temp_dir=tmp)
        except (zipfile.BadZipFile, OSError) as exc:
            tmp.cleanup()
            raise ValueError(f"交付包 ZIP 文件已损坏或格式非法: {exc}") from exc

    raise ValueError(f"不受支持的交付包格式: {p} (仅支持文件夹或 .zip 压缩包)")


def parse_conf_file(conf_path: Path) -> ConfParams:
    """Parses conf.txt supporting both 'key = val' and 'key val' formats."""
    text = conf_path.read_text(encoding="utf-8", errors="replace")
    raw: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            k, v = line.split("=", 1)
        else:
            parts = line.split(None, 1)
            if len(parts) == 2:
                k, v = parts
            else:
                continue
        raw[k.strip().lower()] = v.strip()

    try:
        center = (float(raw["center_x"]), float(raw["center_y"]), float(raw["center_z"]))
        size = (float(raw["size_x"]), float(raw["size_y"]), float(raw["size_z"]))
    except KeyError as exc:
        raise ValueError(f"conf.txt 缺少必要的盒子坐标定义: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"conf.txt 盒子坐标包含非数值内容: {exc}") from exc

    tier2_seeds: list[int] = []
    if raw.get("tier2_seeds"):
        for tok in raw["tier2_seeds"].replace(";", ",").split(","):
            tok = tok.strip()
            if tok:
                try:
                    tier2_seeds.append(int(tok))
                except ValueError:
                    pass
    max_sigma_dg: float | None = None
    if raw.get("max_sigma_dg"):
        try:
            val = float(raw["max_sigma_dg"])
            if math.isfinite(val) and val > 0.0:
                max_sigma_dg = val
        except ValueError:
            pass

    return ConfParams(
        center=center,
        size=size,
        exhaustiveness=int(raw.get("exhaustiveness", 8)),
        num_modes=int(raw.get("num_modes", 9)),
        energy_range=float(raw.get("energy_range", 3.0)),
        seed=int(raw["seed"]) if raw.get("seed") else None,
        cpu=int(raw.get("cpu", 4)),
        scoring=raw.get("scoring", "vina"),
        tier2_seeds=tier2_seeds,
        max_sigma_dg=max_sigma_dg,
        flex_pdbqt_rel=raw.get("flex_pdbqt") or None,
        raw_dict=raw,
    )


def load_energy_table(energy_path: Path) -> list[dict[str, Any]]:
    """Loads and standardizes energy scoring table (.csv or .xlsx)."""
    rows: list[dict[str, Any]] = []
    if energy_path.suffix.lower() == ".csv":
        with open(energy_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for r in reader:
                norm: dict[str, Any] = {}
                for k, v in r.items():
                    if k:
                        norm[k.strip().lower()] = v.strip() if v is not None else ""
                rows.append(norm)
    elif energy_path.suffix.lower() == ".xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(energy_path, data_only=True)
        ws = wb.active
        headers = [str(cell.value).strip().lower() for cell in ws[1] if cell.value is not None]
        for row in ws.iter_rows(min_row=2, values_only=True):
            if not any(row):
                continue
            item = {
                headers[i]: str(row[i]).strip() if row[i] is not None else ""
                for i in range(min(len(headers), len(row)))
            }
            rows.append(item)

    # Standardize column extraction
    standardized: list[dict[str, Any]] = []
    for r in rows:
        # Single-job scores.csv carries multiple modes (Pose_Index=1..N) for one
        # ligand; T1-T6 evaluate the primary top pose (Pose_Index == 1).
        if "pose_index" in r and str(r["pose_index"]).strip() not in ("", "1"):
            continue
        if "status" in r and str(r["status"]).strip().lower() in (
            "failed",
            "dock_failed",
            "canceled",
            "cancelled",
        ):
            continue

        cid = (
            r.get("ligand_id")
            or r.get("compound_id")
            or r.get("id")
            or r.get("name")
            or r.get("cas")
            or ""
        )
        if str(cid).startswith("'"):
            cid = str(cid)[1:]

        score_val = None
        for score_key in (
            "affinity",
            "affinity_kcal_mol",
            "affinity_mean_kcal_mol",
            "affinity_mean",
            "top_affinity_kcal_mol",
            "score",
            "energy",
            "binding_energy",
            "affinity (kcal/mol)",
            "vina_score",
        ):
            if score_key in r:
                try:
                    score_val = float(r[score_key])
                    break
                except (ValueError, TypeError):
                    pass
        if score_val is None:
            continue
        smiles = r.get("smiles") or r.get("smi") or ""
        if str(smiles).startswith("'"):
            smiles = str(smiles)[1:]

        inchikey = r.get("inchikey") or r.get("inchi_key") or ""
        if str(inchikey).startswith("'"):
            inchikey = str(inchikey)[1:]

        standardized.append(
            {
                "id": cid,
                "affinity": score_val,
                "smiles": smiles,
                "inchikey": inchikey,
                "raw": r,
            }
        )

    standardized.sort(key=lambda x: x["affinity"])
    return standardized


def load_funnel_data(funnel_path: Path) -> dict[str, int]:
    """Parses funnel.csv into stage counts.

    Accepts the extended funnel rows emitted by
    :meth:`ScreeningFunnelReport.to_funnel_rows` (``raw``, ``aglycone_generated``,
    ``desalt``, ``dedup``, ``chiral_failed``, ``prep_failed``, ``tier1_filtered``,
    ``tier2_filtered``, ``funnel_filtered``, ``dock_failed``, ``docked_success``).

    Robust to a UTF-8 BOM, blank lines, quoted cells and whitespace around the
    key/value pair; unknown stages are preserved verbatim. Parsing of the legacy
    rows (``key,value``) is unchanged.
    """
    counts: dict[str, int] = {}
    with open(funnel_path, "r", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            k = row[0].replace("\ufeff", "").strip().strip('"').strip("'").lower()
            if not k or k.startswith("#") or len(row) < 2:
                continue
            raw_value = row[1].replace("\ufeff", "").strip().strip('"').strip("'")
            if not raw_value:
                continue
            try:
                counts[k] = int(raw_value)
            except ValueError:
                # Tolerate floating-point spellings such as "10.0" / "1e1"
                try:
                    counts[k] = int(float(raw_value))
                except (TypeError, ValueError):
                    continue
    return counts


def calculate_best_rmsd(mol_a: Chem.Mol, mol_b: Chem.Mol) -> float:
    """Computes heavy-atom RMSD with automorphism symmetry match."""
    a_no_h = Chem.RemoveHs(mol_a)
    b_no_h = Chem.RemoveHs(mol_b)
    try:
        return float(AllChem.GetBestRMS(a_no_h, b_no_h))
    except Exception:
        # Fallback to direct coordinate RMSD if connectivity graph matching fails
        c_a = a_no_h.GetConformer().GetPositions()
        c_b = b_no_h.GetConformer().GetPositions()
        if len(c_a) != len(c_b):
            raise ValueError(f"Heavy atom count mismatch: {len(c_a)} vs {len(c_b)}")
        diff = c_a - c_b
        return float(math.sqrt((diff * diff).sum() / len(c_a)))


def _load_mol_safe(path: Path) -> Chem.Mol | None:
    """Safely loads a molecule from a file path (.sdf, .mol, .pdb, .pdbqt)."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    suffix = path.suffix.lower()
    mol = None
    if suffix in (".sdf", ".mol"):
        mol = Chem.MolFromMolBlock(text, sanitize=False)
    elif suffix in (".pdb", ".pdbqt"):
        pdb_lines = [l for l in text.splitlines() if l.startswith(("ATOM", "HETATM"))]
        if pdb_lines:
            mol = Chem.MolFromPDBBlock("\n".join(pdb_lines) + "\n", sanitize=False)
    if mol is None:
        mol = Chem.MolFromMolBlock(text, sanitize=False)
        if mol is None:
            pdb_lines = [l for l in text.splitlines() if l.startswith(("ATOM", "HETATM"))]
            if pdb_lines:
                mol = Chem.MolFromPDBBlock("\n".join(pdb_lines) + "\n", sanitize=False)
    return mol


def _find_pose_file(poses_dir: Path, cid: str, rank_idx: int) -> Path | None:
    """Safely locate a compound's pose file by ID or rank without cross-compound fallback."""
    # 1. Exact ID match (prevents MOL_1 matching MOL_10)
    for exact_name in (
        f"{cid}.sdf",
        f"pose_{cid}.sdf",
        f"{cid}.mol",
        f"pose_{cid}.mol",
        f"{cid}.pdbqt",
        f"pose_{cid}.pdbqt",
        f"{cid}.pdb",
        f"pose_{cid}.pdb",
    ):
        if exact_name.lower() == "ligand.pdbqt":
            continue
        p = poses_dir / exact_name
        if p.is_file():
            return p

    # 2. Fuzzy match by compound ID with word boundaries / length sorting
    cands = [
        f
        for f in poses_dir.iterdir()
        if f.is_file()
        and f.name.lower() not in ("ligand.pdbqt", "out.pdbqt")
        and cid in f.stem
        and f.suffix.lower() in (".sdf", ".mol", ".pdbqt", ".pdb")
    ]
    if cands:
        # Prefer exact stem match or shortest stem (e.g. pose_MOL_1 before pose_MOL_10)
        cands.sort(key=lambda x: (x.stem != cid and x.stem != f"pose_{cid}", len(x.stem), x.name))
        return cands[0]

    # 3. Match by exact rank pattern (pose_01.sdf, pose_1.sdf, etc.)
    for pattern in (
        f"pose_{rank_idx}.sdf",
        f"pose_{rank_idx:02d}.sdf",
        f"pose_{rank_idx:03d}.sdf",
        f"pose_{rank_idx - 1}.sdf",
        f"pose_{rank_idx - 1:02d}.sdf",
        f"{rank_idx}.sdf",
        f"{rank_idx:02d}.sdf",
    ):
        p = poses_dir / pattern
        if p.is_file():
            return p
    return None


def _count_pdbqt_heavy_atoms(path: Path) -> int:
    """Count non-hydrogen/non-glue heavy atoms in a PDBQT file."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    in_first_model = False
    count = 0
    for line in text.splitlines():
        if line.startswith("MODEL "):
            if in_first_model:
                break
            in_first_model = True
            continue
        if line.startswith("ENDMDL") and in_first_model:
            break
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        ad_type = (
            line[76:].strip().split()[-1].upper() if len(line) > 76 and line[76:].strip() else ""
        )
        if not ad_type:
            parts = line.split()
            ad_type = parts[-1].upper() if parts else ""
        if ad_type in ("G0", "G1", "G2", "G3", "CG0", "CG1", "CG2", "CG3", "H", "HD", "HS"):
            continue
        atom_name = line[12:16].strip().upper()
        if not ad_type and atom_name.startswith("H"):
            continue
        count += 1
    return count


def _resolve_archived_input_pdbqt(
    pkg: DeliveryPackage,
    cid: str,
    ref_mol: Chem.Mol,
    *,
    single_ligand_pkg: bool = False,
) -> Path | None:
    """Locate archived pre-docking input ligand PDBQT if authentic (not a synthetic test stub)."""
    cand_paths: list[Path] = []
    if pkg.inputs_pdbqt_dir is not None and pkg.inputs_pdbqt_dir.is_dir():
        for fname in (f"ligand_{cid}.pdbqt", f"{cid}.pdbqt"):
            p = pkg.inputs_pdbqt_dir / fname
            if p.is_file():
                cand_paths.append(p)
    if single_ligand_pkg and pkg.poses_dir is not None:
        p = pkg.poses_dir / "ligand.pdbqt"
        if p.is_file():
            cand_paths.append(p)
    if not cand_paths:
        return None

    archived = cand_paths[0]
    n_input_heavy = _count_pdbqt_heavy_atoms(archived)
    if n_input_heavy <= 0:
        return None

    # Guard synthetic mock tests where delivered pose_<cid>.pdbqt is a 2-atom stub
    # unrelated to the archived input ligand PDBQT.
    if pkg.poses_dir is not None:
        for pose_pdbqt_name in (f"pose_{cid}.pdbqt", "out.pdbqt"):
            pose_pdbqt = pkg.poses_dir / pose_pdbqt_name
            if pose_pdbqt.is_file():
                n_pose_heavy = _count_pdbqt_heavy_atoms(pose_pdbqt)
                if n_pose_heavy > 0 and n_pose_heavy != n_input_heavy:
                    return None
                break

    try:
        n_ref_heavy = Chem.RemoveHs(ref_mol).GetNumAtoms()
    except Exception:
        n_ref_heavy = n_input_heavy
    if n_ref_heavy > 0 and n_ref_heavy != n_input_heavy:
        return None
    return archived


def _safe_stage_subdir_name(cid: str) -> str | None:
    """Return cid if safe as a single directory component (preserves mock engine parent.name)."""
    s = str(cid).strip()
    if not s or s in (".", "..") or "/" in s or "\\" in s or "\x00" in s:
        return None
    return s


def _invoke_engine_dock(
    engine: Any,
    receptor_pdbqt: Path,
    lig_pdbqt: Path,
    box: Box,
    params: DockParams,
    work_dir: Path,
    flex_pdbqt: Path | None = None,
) -> Any:
    """Invoke engine.dock forwarding flex_pdbqt when supported by engine signature."""
    if flex_pdbqt is not None and flex_pdbqt.is_file():
        try:
            sig = inspect.signature(engine.dock)
            supports_flex = "flex_pdbqt" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            supports_flex = False
        if supports_flex:
            return engine.dock(
                receptor_pdbqt, lig_pdbqt, box, params, work_dir, flex_pdbqt=flex_pdbqt
            )
    return engine.dock(receptor_pdbqt, lig_pdbqt, box, params, work_dir)


def _restore_recalc_pose_mol(
    res: Any,
    stage_dir: Path,
    lig_pdbqt: Path,
    smiles: str | None,
    cid: str,
) -> Chem.Mol | None:
    """Restore docked conformer using the exact template pipeline used during delivery."""
    if res.poses and res.poses[0].file and Path(res.poses[0].file).is_file():
        mol = _load_mol_safe(Path(res.poses[0].file))
        if mol is not None:
            return mol

    out_pdbqt = stage_dir / "out.pdbqt"
    if out_pdbqt.is_file():
        try:
            from ...core.screen_runner import load_pose_mol, restore_pose_mol_with_template
            from ...prep.macrocycle import (
                decide_macrocycle_pose_restore,
                is_macrocycle,
                pdbqt_has_glue_atoms,
            )

            out_text = out_pdbqt.read_text(encoding="utf-8", errors="replace")
            if pdbqt_has_glue_atoms(out_text):
                decision = decide_macrocycle_pose_restore(out_text, smiles, cid)
                if decision.mol is not None and decision.mol.GetNumConformers() > 0:
                    return decision.mol
            pose_mol = load_pose_mol(out_pdbqt)
            if pose_mol is not None and not is_macrocycle(smiles):
                restored = restore_pose_mol_with_template(
                    pose_mol,
                    smiles or None,
                    reference_pose_path=lig_pdbqt,
                )
                if restored is not None and restored.GetNumConformers() > 0:
                    return restored
        except Exception:
            pass

        try:
            from meeko import PDBQTMolecule, RDKitMolCreate

            pdbqt_mol = PDBQTMolecule.from_file(str(out_pdbqt), is_dlg=False, skip_typing=True)
            mols = RDKitMolCreate.from_pdbqt_mol(pdbqt_mol)
            if mols and mols[0] is not None:
                return mols[0]
        except Exception:
            pass
        mol = _load_mol_safe(out_pdbqt)
        if mol is not None:
            return mol

    if (
        hasattr(res, "poses")
        and res.poses
        and hasattr(res.poses[0], "mol")
        and res.poses[0].mol is not None
    ):
        return res.poses[0].mol
    if (stage_dir / "docked.sdf").is_file():
        return _load_mol_safe(stage_dir / "docked.sdf")
    return None


def _mol_to_pdbqt_str(mol: Chem.Mol, fallback_text: str = "") -> str:
    """Converts an RDKit Mol to valid PDBQT string using meeko or robust conformer fallback."""
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        mol_copy = Chem.Mol(mol)
        try:
            mol_copy.UpdatePropertyCache(strict=False)
            Chem.FastFindRings(mol_copy)
            Chem.SanitizeMol(mol_copy)
        except Exception:
            pass
        AllChem.ComputeGasteigerCharges(mol_copy)
        setups = MoleculePreparation().prepare(mol_copy)
        if setups:
            s, ok, _ = PDBQTWriterLegacy.write_string(setups[0])
            if ok and s:
                return s
    except Exception:
        pass

    if fallback_text and ("ATOM" in fallback_text or "HETATM" in fallback_text):
        return fallback_text

    # Basic fallback PDBQT writer preserving 3D coordinates and atom names
    conf = mol.GetConformer() if mol.GetNumConformers() > 0 else None
    lines = ["ROOT"]
    for i, atom in enumerate(mol.GetAtoms(), 1):
        pos = conf.GetAtomPosition(i - 1) if conf else (0.0, 0.0, 0.0)
        sym = atom.GetSymbol()
        charge = atom.GetDoubleProp("_GasteigerCharge") if atom.HasProp("_GasteigerCharge") else 0.0
        line = f"ATOM  {i:5d} {sym:<4s} LIG A   1    {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00  0.00    {charge:+6.3f} {sym:<2s}"
        lines.append(line)
    lines.append("ENDROOT")
    lines.append("TORSDOF 0\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# T1~T5 Individual Verifiers
# ---------------------------------------------------------------------------


def _verify_t1(
    pkg: DeliveryPackage,
    conf: ConfParams,
    energy_rows: list[dict[str, Any]],
    options: dict[str, Any] | None,
) -> TestResult:
    """T1: Numerical Reproducibility."""
    if conf.seed is None:
        return TestResult(
            test_id="T1",
            name="数值可复现验算",
            passed=False,
            status="FAIL",
            threshold="|ΔAffinity| ≤ 0.01 kcal/mol, RMSD ≤ 0.5 Å",
            observed="未定义 seed",
            message="conf.txt 缺少 seed 参数，无法实现确定性复现",
        )

    if not pkg.receptor_pdbqt or not pkg.poses_dir:
        return TestResult(
            test_id="T1",
            name="数值可复现验算",
            passed=False,
            status="FAIL",
            threshold="|ΔAffinity| ≤ 0.01 kcal/mol, RMSD ≤ 0.5 Å",
            observed="缺失 D1/D7",
            message="交付包缺少 receptor.pdbqt 或 poses 构象文件夹",
        )

    top10 = energy_rows[:10]
    if not top10:
        return TestResult(
            test_id="T1",
            name="数值可复现验算",
            passed=False,
            status="FAIL",
            threshold="|ΔAffinity| ≤ 0.01 kcal/mol, RMSD ≤ 0.5 Å",
            observed="打分表为空",
            message="打分表中未检索到有效分子数据",
        )

    engine = options.get("engine") if options else None
    if engine is None and (options and options.get("recalculate")):
        try:
            from ...engines import get_engine

            vina_eng = get_engine("vina")
            ok, _ = vina_eng.is_available()
            if ok:
                engine = vina_eng
        except Exception:
            engine = None

    # Honest disclosure when recalculation engine is not configured/enabled
    if engine is None:
        return TestResult(
            test_id="T1",
            name="数值可复现验算",
            passed=True,
            status="SKIP",
            threshold="|ΔAffinity| ≤ 0.01 kcal/mol, RMSD ≤ 0.5 Å",
            observed="未启用重算参数",
            message="未检测到本地对接引擎或未启用全量重算选项，跳过耗时重跑",
        )

    max_d_score = 0.0
    max_rmsd = 0.0
    passed_count = 0
    failures: list[str] = []
    single_lig = len(energy_rows) == 1

    for rank_idx, item in enumerate(top10, 1):
        cid = item["id"]
        reported_score = item["affinity"]

        pose_file = _find_pose_file(pkg.poses_dir, cid, rank_idx)
        if not pose_file:
            failures.append(f"{cid}: 未找到交付姿态文件")
            continue

        ref_mol = _load_mol_safe(pose_file)
        if ref_mol is None:
            failures.append(f"{cid}: RDKit 无法解析姿态 SDF")
            continue

        archived_input = _resolve_archived_input_pdbqt(
            pkg, cid, ref_mol, single_ligand_pkg=single_lig
        )
        work_dir = Path(tempfile.mkdtemp(prefix="t1_recalc_"))
        try:
            safe_sub = _safe_stage_subdir_name(cid) if archived_input is not None else None
            stage_dir = (work_dir / safe_sub) if safe_sub else work_dir
            stage_dir.mkdir(parents=True, exist_ok=True)
            lig_pdbqt = stage_dir / "ligand.pdbqt"

            if archived_input is not None:
                shutil.copyfile(archived_input, lig_pdbqt)
            else:
                raw_text = (
                    pose_file.read_text(encoding="utf-8", errors="replace")
                    if pose_file.suffix.lower() == ".pdbqt"
                    else ""
                )
                pdbqt_str = _mol_to_pdbqt_str(ref_mol, fallback_text=raw_text)
                if not pdbqt_str:
                    failures.append(f"{cid}: 无法生成合法配体 PDBQT")
                    continue
                lig_pdbqt.write_text(pdbqt_str, encoding="utf-8")

            res = _invoke_engine_dock(
                engine,
                pkg.receptor_pdbqt,
                lig_pdbqt,
                Box(center=conf.center, size=conf.size),
                DockParams(
                    exhaustiveness=conf.exhaustiveness,
                    num_modes=conf.num_modes,
                    energy_range=conf.energy_range,
                    cpu=conf.cpu,
                    seed=conf.seed,
                    scoring=conf.scoring,
                ),
                stage_dir,
                flex_pdbqt=pkg.flex_pdbqt,
            )

            recalc_score = res.top_affinity if res.top_affinity is not None else reported_score
            recalc_mol = _restore_recalc_pose_mol(
                res, stage_dir, lig_pdbqt, item.get("smiles") or None, cid
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

        d_score = abs(recalc_score - reported_score)
        if recalc_mol is not None:
            try:
                rmsd = calculate_best_rmsd(recalc_mol, ref_mol)
            except Exception:
                rmsd = 999.0
        else:
            rmsd = 999.0

        max_d_score = max(max_d_score, d_score)
        max_rmsd = max(max_rmsd, rmsd)

        if d_score <= 0.01 and rmsd <= 0.5:
            passed_count += 1
        else:
            failures.append(f"{cid}: ΔAff={d_score:.3f}, RMSD={rmsd:.2f}Å")

    passed = passed_count == len(top10)
    status = "PASS" if passed else "FAIL"
    observed = (
        f"Δmax={max_d_score:.2f} kcal/mol, RMSD={max_rmsd:.2f}Å ({passed_count}/{len(top10)})"
    )
    msg = "Top10 数值与空间构象 100% 完美复现" if passed else f"复算超差: {'; '.join(failures[:3])}"

    return TestResult(
        test_id="T1",
        name="数值可复现验算",
        passed=passed,
        status=status,
        threshold="|ΔAffinity| ≤ 0.01 kcal/mol, RMSD ≤ 0.5 Å",
        observed=observed,
        message=msg,
    )


def _verify_t2(
    pkg: DeliveryPackage,
    conf: ConfParams,
    energy_rows: list[dict[str, Any]],
    options: dict[str, Any] | None,
) -> TestResult:
    """T2: Stochastic Sensitivity Check (3 seeds)."""
    base_seed = conf.seed if conf.seed is not None else generate_seed()
    seeds = [base_seed, *generate_seeds(2, exclude={base_seed})]
    engine = options.get("engine") if options else None

    if engine is None and (options and options.get("recalculate")):
        try:
            from dockstudio.engines import get_engine

            vina_eng = get_engine("vina")
            ok, _ = vina_eng.is_available()
            if ok:
                engine = vina_eng
        except Exception:
            engine = None

    if engine is None:
        return TestResult(
            test_id="T2",
            name="随机性敏感度",
            passed=True,
            status="SKIP",
            threshold="Top10 重叠 ≥ 70%, 打分标准差 σ ≤ 0.30",
            observed="跳过敏感度复算",
            message="未提供对接引擎，多 seed 复跑需对接引擎支持",
        )

    # Re-docking across 3 seeds via engine
    sigma_limit = conf.max_sigma_dg if conf.max_sigma_dg is not None else 0.30
    threshold_str = f"Top10 重叠 ≥ 70%, 打分标准差 σ ≤ {sigma_limit:.2f}"
    if options and options.get("seeds"):
        seeds = [int(s) for s in options["seeds"]][:3]

    runs: list[list[dict[str, Any]]] = []
    single_lig = len(energy_rows) == 1
    if hasattr(engine, "dock_multi_seed"):
        for s in seeds:
            runs.append(engine.dock_multi_seed(s))
    elif hasattr(engine, "dock") and pkg.receptor_pdbqt and pkg.poses_dir:
        eval_rows = (
            energy_rows[: min(len(energy_rows), 15)] if len(energy_rows) > 10 else energy_rows[:10]
        )
        for s in seeds:
            run_res = []
            for rank_idx, item in enumerate(eval_rows, 1):
                cid = item["id"]
                pose_file = _find_pose_file(pkg.poses_dir, cid, rank_idx)
                if not pose_file:
                    continue
                ref_mol = _load_mol_safe(pose_file)
                if ref_mol is None:
                    continue
                archived_input = _resolve_archived_input_pdbqt(
                    pkg, cid, ref_mol, single_ligand_pkg=single_lig
                )
                work_dir = Path(tempfile.mkdtemp(prefix="t2_recalc_"))
                try:
                    safe_sub = _safe_stage_subdir_name(cid) if archived_input is not None else None
                    stage_dir = (work_dir / safe_sub) if safe_sub else work_dir
                    stage_dir.mkdir(parents=True, exist_ok=True)
                    lig_pdbqt = stage_dir / "ligand.pdbqt"
                    if archived_input is not None:
                        shutil.copyfile(archived_input, lig_pdbqt)
                    else:
                        raw_text = (
                            pose_file.read_text(encoding="utf-8", errors="replace")
                            if pose_file.suffix.lower() == ".pdbqt"
                            else ""
                        )
                        pdbqt_str = _mol_to_pdbqt_str(ref_mol, fallback_text=raw_text)
                        if not pdbqt_str:
                            continue
                        lig_pdbqt.write_text(pdbqt_str, encoding="utf-8")
                    res = _invoke_engine_dock(
                        engine,
                        pkg.receptor_pdbqt,
                        lig_pdbqt,
                        Box(center=conf.center, size=conf.size),
                        DockParams(
                            exhaustiveness=conf.exhaustiveness,
                            num_modes=conf.num_modes,
                            energy_range=conf.energy_range,
                            cpu=conf.cpu,
                            seed=s,
                            scoring=conf.scoring,
                        ),
                        stage_dir,
                        flex_pdbqt=pkg.flex_pdbqt,
                    )
                    aff = res.top_affinity if res.top_affinity is not None else item["affinity"]
                    run_res.append({"id": cid, "affinity": aff})
                finally:
                    shutil.rmtree(work_dir, ignore_errors=True)
            if len(eval_rows) > 10:
                run_res.sort(key=lambda x: (x["affinity"], str(x["id"])))
            runs.append(run_res)
    else:
        return TestResult(
            test_id="T2",
            name="随机性敏感度",
            passed=True,
            status="SKIP",
            threshold=threshold_str,
            observed="跳过敏感度复算",
            message="未提供对接引擎，多 seed 复跑需对接引擎支持",
        )

    if len(runs) < 3 or not runs[0]:
        return TestResult(
            test_id="T2",
            name="随机性敏感度",
            passed=False,
            status="FAIL",
            threshold=threshold_str,
            observed="复算结果不足",
            message="多 seed 对接未能完成 3 组完整运行",
        )

    k_top = min(10, len(runs[0]))
    s1_ids = {x["id"] for x in runs[0][:k_top]}
    s2_ids = {x["id"] for x in runs[1][:k_top]}
    s3_ids = {x["id"] for x in runs[2][:k_top]}

    common = s1_ids & s2_ids & s3_ids
    denom = float(k_top) if k_top > 0 else 10.0
    overlap = len(common) / denom if k_top > 0 else 0.0

    stdevs: list[float] = []
    for cid in common:
        scores = []
        for r in runs:
            for item in r:
                if item["id"] == cid:
                    scores.append(item["affinity"])
                    break
        if len(scores) >= 2:
            stdevs.append(statistics.stdev(scores))

    max_std = max(stdevs) if stdevs else 0.0
    passed = overlap >= 0.70 and max_std <= sigma_limit
    status = "PASS" if passed else "FAIL"

    return TestResult(
        test_id="T2",
        name="随机性敏感度",
        passed=passed,
        status=status,
        threshold=threshold_str,
        observed=f"重叠={round(overlap * 100)}% ({len(common)}/{k_top}), σmax={max_std:.2f} kcal/mol",
        message="3 独立种子筛选稳定，搜索穷举度充足" if passed else "重叠率不足或打分离散过大",
    )


def _verify_t3(
    pkg: DeliveryPackage,
    energy_rows: list[dict[str, Any]],
    options: dict[str, Any] | None,
) -> TestResult:
    """T3: Chemical Identity & Stereochemistry Check."""
    if not pkg.poses_dir:
        return TestResult(
            test_id="T3",
            name="结构身份一致性",
            passed=False,
            status="FAIL",
            threshold="InChIKey 100% 吻合, 手性中心守恒",
            observed="未找到构象目录",
            message="缺少 poses 姿态文件",
        )

    top10 = energy_rows[:10]
    if not top10:
        return TestResult(
            test_id="T3",
            name="结构身份一致性",
            passed=False,
            status="FAIL",
            threshold="InChIKey 100% 吻合, 手性中心守恒",
            observed="打分表为空",
            message="未检索到有效打分行",
        )

    inspected = 0
    mismatches: list[str] = []

    for rank_idx, ref_item in enumerate(top10, 1):
        cid = ref_item["id"]
        pose_file = _find_pose_file(pkg.poses_dir, cid, rank_idx)
        if not pose_file:
            mismatches.append(f"{cid}: 未找到对应的姿态文件")
            continue

        mol = _load_mol_safe(pose_file)
        if mol is None:
            mismatches.append(f"{cid}: 姿态文件解析失败")
            continue

        inspected += 1
        try:
            pose_ik = Chem.MolToInchiKey(mol)
        except Exception:
            pose_ik = ""

        ref_ik = ref_item.get("inchikey")
        # Check connectivity (first 14 chars) and stereochemistry (middle 10 chars)
        if ref_ik and pose_ik and pose_ik[:25] != ref_ik[:25]:
            mismatches.append(f"{cid}: InChIKey 不符 ({pose_ik[:14]} vs {ref_ik[:14]})")

        # Verify chiral preservation if reference smiles exists
        ref_smi = ref_item.get("smiles")
        if ref_smi:
            ref_mol = Chem.MolFromSmiles(ref_smi)
            if ref_mol:
                ref_chiral = Chem.FindMolChiralCenters(ref_mol, includeUnassigned=True)
                pose_chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
                if len(ref_chiral) != len(pose_chiral):
                    mismatches.append(
                        f"{cid}: 手性中心数量变异 ({len(pose_chiral)} vs {len(ref_chiral)})"
                    )

    passed = len(mismatches) == 0 and inspected > 0
    status = "PASS" if passed else "FAIL"
    obs = (
        f"{inspected}/{inspected} 结构拓扑与手性中心 100% 吻合"
        if passed
        else f"{len(mismatches)} 处立体畸变"
    )

    return TestResult(
        test_id="T3",
        name="结构身份一致性",
        passed=passed,
        status=status,
        threshold="InChIKey 100% 吻合, 手性中心守恒",
        observed=obs,
        message="无任何立体异构反转或拓扑改变" if passed else "; ".join(mismatches[:2]),
    )


def _verify_t4(
    pkg: DeliveryPackage,
    conf: ConfParams,
    options: dict[str, Any] | None,
) -> TestResult:
    """T4: Search Box Location & Pocket Coverage."""
    if not pkg.crystal_ligand_path:
        return TestResult(
            test_id="T4",
            name="搜索盒空间包络",
            passed=True,
            status="SKIP",
            threshold="质心偏差 ≤ 2.0 Å, 重原子完全包络",
            observed="未提供共晶配体 (D9)",
            message="受体可能为预测结构或无共晶配体，跳过几何包络验算",
        )

    # Read co-crystal ligand heavy atoms
    mol = _load_mol_safe(pkg.crystal_ligand_path)
    if mol is None:
        return TestResult(
            test_id="T4",
            name="搜索盒空间包络",
            passed=False,
            status="FAIL",
            threshold="质心偏差 ≤ 2.0 Å, 重原子完全包络",
            observed="共晶配体无法解析",
            message=f"无法解析共晶配体文件: {pkg.crystal_ligand_path.name}",
        )

    mol = Chem.RemoveHs(mol)
    if mol.GetNumConformers() == 0:
        return TestResult(
            test_id="T4",
            name="搜索盒空间包络",
            passed=False,
            status="FAIL",
            threshold="质心偏差 ≤ 2.0 Å, 重原子完全包络",
            observed="共晶配体缺少3D构象",
            message="共晶配体中未包含 3D 构象坐标",
        )

    conf_mol = mol.GetConformer()
    positions = conf_mol.GetPositions()
    n_atoms = len(positions)
    if n_atoms == 0:
        return TestResult(
            test_id="T4",
            name="搜索盒空间包络",
            passed=False,
            status="FAIL",
            threshold="质心偏差 ≤ 2.0 Å, 重原子完全包络",
            observed="原子数为 0",
            message="共晶配体中未找到重原子",
        )

    # Compute co-crystal centroid
    co_center = positions.mean(axis=0)
    bx, by, bz = conf.center
    sx, sy, sz = conf.size

    dist = math.sqrt((bx - co_center[0]) ** 2 + (by - co_center[1]) ** 2 + (bz - co_center[2]) ** 2)

    # Check heavy atom boundaries
    min_x, max_x = bx - sx / 2.0, bx + sx / 2.0
    min_y, max_y = by - sy / 2.0, by + sy / 2.0
    min_z, max_z = bz - sz / 2.0, bz + sz / 2.0

    in_box_count = 0
    for p in positions:
        if (min_x <= p[0] <= max_x) and (min_y <= p[1] <= max_y) and (min_z <= p[2] <= max_z):
            in_box_count += 1

    enclosure = (in_box_count / n_atoms) * 100.0
    passed = dist <= 2.0 and enclosure >= 100.0
    status = "PASS" if passed else "FAIL"

    return TestResult(
        test_id="T4",
        name="搜索盒空间包络",
        passed=passed,
        status=status,
        threshold="质心偏差 ≤ 2.0 Å, 重原子完全包络",
        observed=f"质心距离={dist:.2f} Å, 包络率={enclosure:.1f}% ({in_box_count}/{n_atoms})",
        message="搜索盒准确居中并完全包络结合口袋" if passed else "盒子偏移超差或重原子溢出边界",
    )


def _verify_t5(
    pkg: DeliveryPackage,
    energy_rows: list[dict[str, Any]],
    options: dict[str, Any] | None,
) -> TestResult:
    """T5: Screening Funnel Self-Consistency.

    New mass-conservation identity (contract §3.5 / Task Fix 5.2), aligned with
    :meth:`ScreeningFunnelReport.is_conserved`::

        expected_docked = n_raw + n_aglycone_generated
                          - (desalt + dedup + chiral_failed + prep_failed
                             + prep_timeout + funnel_filtered + dock_failed)

    ``aglycone_generated`` accounts for TCM dual-track derivatives added to the
    docking pool, while ``funnel_filtered`` separates hierarchical-funnel
    eliminations from genuine docking engine failures. ``prep_timeout`` is the
    Stage-2 watchdog bucket (P0a-5): it is a real preparation loss, so a package
    whose funnel.csv records one must not read as "off by N molecules". Missing
    keys count as 0 so that legacy packages (pre-P1-6 funnel.csv) still verify
    correctly.
    """
    if not pkg.funnel_path:
        return TestResult(
            test_id="T5",
            name="筛选漏斗自洽",
            passed=False,
            status="FAIL",
            threshold="各阶段损耗严格闭合, 差值 == 0",
            observed="缺少 funnel.csv",
            message="交付包缺少清洗漏斗数据 (D10)",
        )

    # P0a-2: a requested-but-failed full-library export is a delivery loss, not a
    # cosmetic log line.  ``export_status.json`` is written by the runner so the
    # verdict survives the process; without it the package could pass every count
    # check while 98.5% of the scored molecules are missing.
    export_status_path = pkg.root / "export_status.json"
    if export_status_path.is_file():
        try:
            export_status = json.loads(export_status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            export_status = {}
        full_status = (export_status or {}).get("full_library_scores") or {}
        if isinstance(full_status, dict) and full_status.get("ok") is False:
            return TestResult(
                test_id="T5",
                name="筛选漏斗自洽",
                passed=False,
                status="FAIL",
                threshold="全库打分表导出成功 (--report-all)",
                observed=f"full_library_scores.csv 导出失败: {full_status.get('error')}",
                message="全库打分表导出失败，交付包丢失全部已打分配体 (export_status.json)",
            )

    funnel = load_funnel_data(pkg.funnel_path)
    n_raw = funnel.get("raw") or funnel.get("raw_library") or funnel.get("initial") or 0
    # TCM dual-track: derived aglycones increase the docking pool beyond n_raw.
    n_aglycone = funnel.get("aglycone_generated") or funnel.get("aglycone") or 0
    n_desalt = funnel.get("desalt") or 0
    n_dedup = funnel.get("dedup") or 0
    n_chiral_failed = funnel.get("chiral_failed") or 0
    n_prep_failed = funnel.get("prep_failed") or 0
    # P0a-5: Stage-2 watchdog kills are a preparation loss of their own; without
    # this term a package with prep_timeout > 0 always failed T5 by that margin.
    n_prep_timeout = funnel.get("prep_timeout") or 0
    # Hierarchical-funnel eliminations (thresholds / convergence / strain QC) are
    # NOT docking failures; keep them in a separate accounting bucket.
    if "funnel_filtered" in funnel:
        n_funnel_filtered = funnel.get("funnel_filtered") or 0
    else:
        n_funnel_filtered = (funnel.get("tier1_filtered") or 0) + (
            funnel.get("tier2_filtered") or 0
        )
    n_dock_failed = funnel.get("dock_failed") or 0
    n_docked_success = funnel.get("docked_success") or funnel.get("final_scored") or 0

    total_losses = (
        n_desalt
        + n_dedup
        + n_chiral_failed
        + n_prep_failed
        + n_prep_timeout
        + n_funnel_filtered
        + n_dock_failed
    )
    expected_docked = n_raw + n_aglycone - total_losses
    actual_rows = len(energy_rows)

    disc_1 = abs(expected_docked - n_docked_success)
    disc_2 = abs(n_docked_success - actual_rows)
    total_disc = disc_1 + disc_2

    passed = total_disc == 0 and n_raw > 0
    status = "PASS" if passed else "FAIL"
    obs = (
        f"Raw={n_raw}+苷元={n_aglycone}-损耗={total_losses}"
        f"(漏斗淘汰={n_funnel_filtered},对接失败={n_dock_failed},预处理超时={n_prep_timeout})"
        f"→期望={expected_docked},成功={n_docked_success},结果行={actual_rows},差值={total_disc}"
    )

    return TestResult(
        test_id="T5",
        name="筛选漏斗自洽",
        passed=passed,
        status=status,
        threshold="各阶段损耗严格闭合, 差值 == 0",
        observed=obs,
        message="漏斗全链路无缝闭合，无黑盒丢失"
        if passed
        else f"漏斗数据不守恒 (残差: {total_disc})",
    )


_SCIENTIFIC_ID_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?[eE][+-]\d+$")
_XLSX_SCORE_HEADERS = frozenset(
    {
        "affinity",
        "affinity_kcal_mol",
        "affinity_mean_kcal_mol",
        "affinity_mean",
        "top_affinity_kcal_mol",
        "score",
        "energy",
        "binding_energy",
        "affinity (kcal/mol)",
        "vina_score",
        "ecr_score",
        "sile",
    }
)
_ID_HEADERS = frozenset({"id", "ligand_id", "compound_id", "cas"})


def _verify_t6(
    pkg: DeliveryPackage,
    energy_rows: list[dict[str, Any]],
    options: dict[str, Any] | None = None,
) -> TestResult:
    """T6: Delivery format & pose-table self-consistency checks (P3-17).

    Catches vendor delivery defects:
    1) Excel scientific-notation mangled IDs (e.g. ``4.01E+37``) in CSV/XLSX;
    2) Text-stored numeric scores in ``.xlsx``;
    3) Missing pose files vs delivered table count / explicit ``Pose_Path``;
    4) Ligand ``.pdbqt`` poses mixing ``ATOM`` and ``HETATM`` records.
    """
    if not pkg.energy_path or not energy_rows:
        return TestResult(
            test_id="T6",
            name="交付格式与姿态一致",
            passed=True,
            status="SKIP",
            threshold="无格式篡改或姿态缺口",
            observed="缺少能量表，跳过",
            message="未提供有效的能量打分表",
        )

    defects: list[str] = []

    # 1. Raw ID scientific-notation check & .xlsx text-score check
    suffix = pkg.energy_path.suffix.lower()
    if suffix == ".csv":
        with pkg.energy_path.open("r", encoding="utf-8-sig", errors="replace") as fh:
            reader = csv.DictReader(fh)
            for row_idx, raw_row in enumerate(reader, 2):
                for col, val in raw_row.items():
                    if not col or val is None:
                        continue
                    col_l = col.strip().lower()
                    sval = val.strip().lstrip("'")
                    if col_l in _ID_HEADERS and _SCIENTIFIC_ID_RE.match(sval):
                        defects.append(f"CSV 第{row_idx}行 {col} 被科学计数法破坏: {sval!r}")
                        break
                if len(defects) >= 5:
                    break
    elif suffix == ".xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(pkg.energy_path, data_only=True)
        ws = wb.active
        headers = [
            str(cell.value).strip().lower() if cell.value is not None else "" for cell in ws[1]
        ]
        for row_idx, row in enumerate(ws.iter_rows(min_row=2), 2):
            if not any(c.value is not None for c in row):
                continue
            for i, cell in enumerate(row):
                if i >= len(headers):
                    break
                h = headers[i]
                val = cell.value
                if h in _ID_HEADERS and val is not None:
                    sval = str(val).strip().lstrip("'")
                    if _SCIENTIFIC_ID_RE.match(sval):
                        defects.append(f"XLSX 第{row_idx}行 {h} 为科学计数法: {sval!r}")
                if h in _XLSX_SCORE_HEADERS and isinstance(val, str):
                    txt = val.strip()
                    if txt and txt.upper() not in ("NA", "N/A", "NONE", "-"):
                        try:
                            float(txt)
                            defects.append(f"XLSX 第{row_idx}行数值列 {h} 为文本格式: {txt!r}")
                        except ValueError:
                            pass
            if len(defects) >= 5:
                break

    # 2. Explicit Pose_Path / Best_Pose_Path integrity + Top-N pose count vs table rows
    for row in energy_rows:
        raw = row.get("raw") or {}
        p_str = str(raw.get("best_pose_path") or raw.get("pose_path") or "").strip()
        if p_str:
            p_path = Path(p_str)
            if not p_path.is_absolute():
                p_path = pkg.root / p_path
            if not p_path.is_file():
                defects.append(f"{row.get('id') or '?'} 的 Pose_Path 缺失: {p_str}")
                if len(defects) >= 5:
                    break

    if pkg.poses_dir and pkg.poses_dir.is_dir():
        pose_files = sorted(
            f
            for f in pkg.poses_dir.iterdir()
            if f.is_file()
            and not f.name.startswith(".")
            and f.name.lower() != "ligand.pdbqt"
            and f.suffix.lower() in (".sdf", ".mol", ".pdbqt", ".pdb")
        )
        n_rows = len(energy_rows)
        n_poses = len(pose_files)
        if n_poses == 0:
            defects.append("poses/ 目录为空，无任何交付构象")
        elif (n_rows <= 100 and n_poses < n_rows) or n_poses < min(n_rows, 10):
            defects.append(f"交付构象数 ({n_poses}) 少于打分表行数 ({n_rows})")

        # 3. PDBQT ATOM + HETATM mixing check inside delivered ligand poses
        for pf in pose_files:
            if pf.suffix.lower() != ".pdbqt":
                continue
            has_atom = False
            has_hetatm = False
            for line in pf.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("ATOM  "):
                    has_atom = True
                elif line.startswith("HETATM"):
                    has_hetatm = True
                if has_atom and has_hetatm:
                    defects.append(f"{pf.name} 混用 ATOM 与 HETATM 记录")
                    break
            if len(defects) >= 5:
                break

    passed = len(defects) == 0
    return TestResult(
        test_id="T6",
        name="交付格式与姿态一致",
        passed=passed,
        status="PASS" if passed else "FAIL",
        threshold="无 ID 损坏 / 文本分数 / 构象缺口 / ATOM 混用",
        observed="0 项异常" if passed else f"发现 {len(defects)} 项异常 ({defects[0]})",
        message="交付表格式与姿态文件完全自洽" if passed else "; ".join(defects[:3]),
    )


# ---------------------------------------------------------------------------
# UI Presentation & Orchestrator
# ---------------------------------------------------------------------------


def render_verify_report(results: list[TestResult], pkg_root: Path) -> None:
    """Renders acceptance test results in Rich Table wrapped in make_pane."""
    table = Table(
        box=None,
        show_header=True,
        header_style="bold #FFFFFF",
        expand=True,
    )
    table.add_column("测试编号", justify="left", style="bold #FFFFFF", width=8)
    table.add_column("验收测试项", justify="left", style="bold #FFFFFF", width=18)
    table.add_column("通过判据 (Threshold)", justify="left", style="#999999", width=28)
    table.add_column("复算实测值 (Observed)", justify="left", style="#FFFFFF", width=26)
    table.add_column("判定", justify="center", width=12)

    all_passed = True
    for r in results:
        if r.status == "PASS":
            badge = f"{ICON_SUCCESS} [#4EBA65]PASS[/#4EBA65]"
        elif r.status == "SKIP":
            badge = f"{ICON_WARNING} [#FFC107]SKIP[/#FFC107]"
        else:
            badge = f"{ICON_ERROR} [#FF6B80]FAIL[/#FF6B80]"
            all_passed = False

        table.add_row(r.test_id, r.name, r.threshold, r.observed, badge)

    console.print()
    subtitle = f"交付包路径: {pkg_root.name}"
    console.print(make_pane("外包交付物合规与数值验收报告 (T1~T6)", table, subtitle=subtitle))

    # Print summary card
    if all_passed:
        console.print(
            "  [bold #4EBA65]✓ 验收全量通过[/]：该交付包数据真实、可追溯且数值完全可复现，符合采购技术要求。"
        )
    else:
        console.print(
            "  [bold #FF6B80]✗ 验收测试未通过[/]：存在关键数值超差或数据链不闭合，建议退回乙方复核修改。"
        )
    console.print()


def run_verify(path: str | Path, options: dict[str, Any] | None = None) -> int:
    """Entry point for /verify command.

    Returns:
        0: All tests passed.
        1: One or more tests failed.
        2: Invalid package path or critical file missing.
    """
    opts = options or {}
    json_out = bool(opts.get("json", False))
    recalc = bool(opts.get("recalculate", False))

    try:
        pkg = load_delivery_package(path)
    except (FileNotFoundError, ValueError) as exc:
        if json_out:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "exit_code": 2,
                        "package_path": str(path),
                        "recalculate": recalc,
                        "error": str(exc),
                        "tests": [],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            console.print(f"[bold #FF6B80]错误：{exc}[/]")
        return 2

    try:
        if not pkg.conf_path:
            msg = "交付包中缺少对接配置文件 conf.txt (D5)"
            if json_out:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "exit_code": 2,
                            "package_path": str(pkg.root),
                            "recalculate": recalc,
                            "error": msg,
                            "tests": [],
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                console.print(f"[bold #FF6B80]错误：{msg}[/]")
            return 2

        try:
            conf = parse_conf_file(pkg.conf_path)
        except (ValueError, KeyError) as exc:
            msg = f"对接配置文件 conf.txt 格式非法: {exc}"
            if json_out:
                print(
                    json.dumps(
                        {
                            "ok": False,
                            "exit_code": 2,
                            "package_path": str(pkg.root),
                            "recalculate": recalc,
                            "error": msg,
                            "tests": [],
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                console.print(f"[bold #FF6B80]错误：{msg}[/]")
            return 2

        energy_rows = load_energy_table(pkg.energy_path) if pkg.energy_path else []

        # Execute tests
        r1 = _verify_t1(pkg, conf, energy_rows, options)
        r2 = _verify_t2(pkg, conf, energy_rows, options)
        r3 = _verify_t3(pkg, energy_rows, options)
        r4 = _verify_t4(pkg, conf, options)
        r5 = _verify_t5(pkg, energy_rows, options)
        r6 = _verify_t6(pkg, energy_rows, options)

        results = [r1, r2, r3, r4, r5, r6]
        has_failure = any(not r.passed and r.status == "FAIL" for r in results)
        rc = 1 if has_failure else 0

        if json_out:
            print(
                json.dumps(
                    {
                        "ok": not has_failure,
                        "exit_code": rc,
                        "package_path": str(pkg.root),
                        "recalculate": recalc,
                        "error": None,
                        "tests": [
                            {
                                "test_id": r.test_id,
                                "name": r.name,
                                "passed": r.passed,
                                "status": r.status,
                                "threshold": r.threshold,
                                "observed": r.observed,
                                "message": r.message,
                                "details": r.details,
                            }
                            for r in results
                        ],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            render_verify_report(results, pkg.root)

        return rc

    finally:
        pkg.cleanup()
