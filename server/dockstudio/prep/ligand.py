"""Ligand preparation: RDKit 3D embedding + meeko PDBQT writing with TCM optimization."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Literal

from rdkit import Chem
from rdkit.Chem import AllChem

from ..logging import get_logger
from ..models import LigandIdentity, LigandQCProfile, PreparationError, PreparedLigand
from .identity import check_ligand_against_cocrystal, check_ligand_identity
from .macrocycle import (
    DEFAULT_MACROCYCLE_MODE,
    normalize_macrocycle_mode,
    pdbqt_glue_atom_types,
    write_pdbqt_for_mode,
)
from .tcm import (
    _apply_physiological_ph,
    _protonation_plan,
    desalt_and_filter,
    generate_conformers_and_min_energy,
    generate_ring_conformers,
    scan_pains_and_tcm_alerts,
    standardize_tautomer_and_charge,
    validate_physiological_ph,
)

log = get_logger("prep.ligand")


def _embed_3d(mol: Chem.Mol) -> tuple[Chem.Mol, float]:
    """Generates ETKDGv3 conformers, MMFF94s minimization, and returns (best_mol, min_energy)."""
    return generate_conformers_and_min_energy(mol)


def _relax_existing_3d(mol: Chem.Mol, max_its: int = 500) -> tuple[Chem.Mol, float]:
    """P2-1: relax an already-3D molecule in place (on a copy) instead of re-embedding.

    When an SDF/MOL already carries explicit hydrogens and true 3D coordinates there is
    nothing to sample: a single MMFF94s (UFF fallback) minimisation on the copy gives a
    physically consistent energy baseline in a fraction of the time, and the relaxation
    is exactly the same force field used for ``min_energy_kcal`` downstream.
    """
    work = Chem.Mol(mol)
    if work.GetNumConformers() == 0:
        raise PreparationError("分子不含 3D 构象，无法直接弛豫")
    force_field = None
    if AllChem.MMFFHasAllMoleculeParams(work):
        props = AllChem.MMFFGetMoleculeProperties(work, mmffVariant="MMFF94s")
        if props is not None:
            force_field = AllChem.MMFFGetMoleculeForceField(work, props, confId=0)
    if force_field is None:
        force_field = AllChem.UFFGetMoleculeForceField(work, confId=0)
    if force_field is None:
        raise PreparationError("无法为该分子建立 MMFF94s/UFF 力场")
    force_field.Minimize(maxIts=max_its)
    return work, float(force_field.CalcEnergy())


def _prepare_core_mol(
    raw_mol: Chem.Mol, min_heavy: int, max_heavy: int, source_label: str
) -> Chem.Mol:
    """Desalt + tautomer/charge standardisation shared by the SMILES and file paths."""
    clean_mol, fail_reason = desalt_and_filter(raw_mol, min_heavy=min_heavy, max_heavy=max_heavy)
    if clean_mol is None:
        if fail_reason == "multi_component_mixture":
            n_components = len(Chem.GetMolFrags(raw_mol, asMols=True)) if raw_mol is not None else 0
            raise PreparationError(
                f"检测到多个独立组分混合物（{n_components} 个不同组分），请先拆分为单分子后再准备。"
            )
        raise PreparationError(fail_reason or f"配体脱盐与元素/尺寸过滤失败{source_label}")
    try:
        standardized = standardize_tautomer_and_charge(clean_mol)
    except Exception as exc:  # pragma: no cover - defensive
        log.warning("standardisation failed for %s: %s", source_label or "SMILES", exc)
        return clean_mol
    # Tautomer canonicalisation may rebuild the molecule without conformers; carry the
    # input 3D coordinates over so P2-1 (relax instead of re-embed) still applies.
    if (
        standardized.GetNumConformers() == 0
        and clean_mol.GetNumConformers() > 0
        and standardized.GetNumAtoms() == clean_mol.GetNumAtoms()
    ):
        try:
            standardized.AddConformer(Chem.Conformer(clean_mol.GetConformer(0)), assignId=True)
        except Exception as exc:  # pragma: no cover - defensive
            log.debug("could not carry over 3D conformer: %s", exc)
    return standardized


def _mol_to_pdbqt(mol: Chem.Mol, name: str, macrocycle_mode: str = DEFAULT_MACROCYCLE_MODE) -> str:
    """Prepares and writes ligand PDBQT using Meeko under ``macrocycle_mode``.

    ``rigid`` closes macrocycle rings (``rigid_macrocycles=True``) so the PDBQT
    carries no ``G0``/``CG0`` pseudo atom and Uni-Dock/GNINA/PoseBusters can read
    it.  ``flexible``/``auto-split`` keep Meeko's historical ring-opening
    behaviour; the pseudo atom is logged because it is the reason only Vina can
    dock such a ligand (P0b-6).
    """
    mode = normalize_macrocycle_mode(macrocycle_mode)
    pdbqt = write_pdbqt_for_mode(mol, mode, name)
    glue = pdbqt_glue_atom_types(pdbqt)
    if glue:
        log.info(
            "ligand %s prepared with macrocycle-mode=%s: opened ring pseudo atom(s) %s; "
            "only Vina can dock this PDBQT (GNINA/PoseBusters cannot parse it)",
            name,
            mode,
            "/".join(glue),
        )
    return pdbqt


def _check_identity(
    mol: Chem.Mol,
    cocrystal_sdf: Path | None,
    cocrystal_smiles: str | None,
) -> LigandIdentity | None:
    """Compare a prepared molecule with a co-crystal reference (None when absent).

    Failures are logged and downgraded to ``None`` rather than aborting the
    preparation: a missing identity check must not stop a user from docking,
    but it must never be silent either.
    """
    if cocrystal_sdf is None and not cocrystal_smiles:
        return None
    try:
        if cocrystal_smiles:
            verdict = check_ligand_identity(mol, cocrystal_smiles)
        else:
            verdict = check_ligand_against_cocrystal(mol, Path(cocrystal_sdf))
    except Exception as exc:  # 降级兜底
        log.warning("ligand/co-crystal identity check failed: %s", exc)
        return None
    if not verdict.match:
        log.warning(
            "配体身份校验未通过（%s / %s）：%s",
            verdict.level,
            verdict.ligand_inchikey,
            verdict.warning,
        )
    return verdict


def _write_ligand(
    mol: Chem.Mol,
    source: Literal["file", "smiles"],
    name: str | None,
    out_dir: Path,
    qc_profile: LigandQCProfile | None = None,
    min_energy_kcal: float | None = None,
    derivative_type: Literal["original", "aglycone", "stereoisomer", "ring_conformer"] = "original",
    parent_id: str | None = None,
    ligand_id: str | None = None,
    identity: LigandIdentity | None = None,
    macrocycle_mode: str = DEFAULT_MACROCYCLE_MODE,
) -> PreparedLigand:
    lid = ligand_id or uuid.uuid4().hex[:8]
    lig_dir = out_dir / lid
    lig_dir.mkdir(parents=True, exist_ok=True)
    pdbqt = _mol_to_pdbqt(mol, name or lid, macrocycle_mode=macrocycle_mode)
    pdbqt_path = lig_dir / "ligand.pdbqt"
    pdbqt_path.write_text(pdbqt, encoding="utf-8")
    mol_no_h = Chem.RemoveHs(mol)
    return PreparedLigand(
        id=lid,
        source=source,
        pdbqt_path=str(pdbqt_path),
        n_rotatable_bonds=Chem.rdMolDescriptors.CalcNumRotatableBonds(mol_no_h),
        smiles=Chem.MolToSmiles(mol_no_h),
        name=name,
        qc_profile=qc_profile,
        min_energy_kcal=min_energy_kcal,
        derivative_type=derivative_type,
        parent_id=parent_id,
        identity=identity,
    )


def prepare_ligand_from_smiles(
    smiles: str,
    name: str | None,
    out_dir: Path,
    derivative_type: Literal["original", "aglycone", "stereoisomer"] = "original",
    parent_id: str | None = None,
    ligand_id: str | None = None,
    min_heavy: int = 3,
    max_heavy: int = 120,
    cocrystal_sdf: Path | None = None,
    cocrystal_smiles: str | None = None,
    macrocycle_mode: str = DEFAULT_MACROCYCLE_MODE,
) -> PreparedLigand:
    """Build a ligand PDBQT from a SMILES string with intelligent desalting,
    elemental/size filtering, MMFF94s conformer ensemble energy baseline,
    and PAINS/TCM risk profile.

    When ``cocrystal_sdf`` (or a curated ``cocrystal_smiles``) is given, the
    prepared molecule is compared against that co-crystal reference and the
    verdict is returned on ``PreparedLigand.identity``.  Preparation is the only
    moment the comparison is meaningful: a SMILES without ``@``/``@@`` does not
    name a stereoisomer until conformer generation picks one.

    ``macrocycle_mode`` selects the Meeko macrocycle treatment (P0b-6):
    ``rigid`` closes the ring (``rigid_macrocycles=True``) so the PDBQT carries
    no ``G0``/``CG0`` pseudo atom, while the default ``flexible`` keeps the
    historical ring-opened preparation (only Vina can dock it).
    """
    smiles = (smiles or "").strip()
    if not smiles:
        raise PreparationError("SMILES 字符串为空，请粘贴有效的 SMILES。")
    if any(ch.isspace() for ch in smiles):
        smiles = smiles.split()[0]
        log.info("SMILES contained whitespace; truncated to %r", smiles)
    bad = [c for c in smiles if ord(c) > 127]
    if bad:
        raise PreparationError(f"SMILES 含非法字符 {bad[0]!r}（只接受 ASCII），请检查输入法。")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise PreparationError(f"RDKit 无法解析 SMILES：{smiles[:60]!r}")

    # Intelligent desalting (organic salt counter-ions are stripped; genuine
    # multi-component active mixtures are rejected by desalt_and_filter with
    # reason == "multi_component_mixture") + tautomer/charge standardisation.
    clean_mol = _prepare_core_mol(mol, min_heavy=min_heavy, max_heavy=max_heavy, source_label="")

    # Generate PAINS & TCM False-Positive Warning Profile
    qc_profile = scan_pains_and_tcm_alerts(clean_mol)
    qc_profile.derivative_type = derivative_type
    qc_profile.parent_glycoside_id = parent_id

    # Conformer Ensemble Minimization & Global Minimum Energy (E_0)
    mol_3d, min_energy = generate_conformers_and_min_energy(clean_mol)
    qc_profile.min_energy_kcal = min_energy

    identity = _check_identity(mol_3d, cocrystal_sdf, cocrystal_smiles)

    return _write_ligand(
        mol_3d,
        source="smiles",
        name=name,
        out_dir=out_dir,
        qc_profile=qc_profile,
        min_energy_kcal=min_energy,
        derivative_type=derivative_type,
        parent_id=parent_id,
        ligand_id=ligand_id,
        identity=identity,
        macrocycle_mode=macrocycle_mode,
    )


def prepare_ring_conformer_ligands(
    smiles: str,
    name: str | None,
    out_dir: Path,
    *,
    max_ring_confs: int = 3,
    n_try: int = 30,
    e_window: float = 3.0,
    rmsd_cut: float = 0.3,
    min_heavy: int = 3,
    max_heavy: int = 120,
    physiological_ph: float | None = None,
    cocrystal_sdf: Path | None = None,
    cocrystal_smiles: str | None = None,
    macrocycle_mode: str = DEFAULT_MACROCYCLE_MODE,
    seed: int | None = None,
) -> list[PreparedLigand]:
    """Prepare up to ``max_ring_confs`` distinct low-energy non-aromatic ring conformers.

    Vina-family engines keep saturated/sugar rings rigid during docking; sampling
    diverse low-energy ring puckers up front prevents missing the bioactive ring
    conformation without introducing Meeko ``G0`` pseudo-atoms.
    """
    smiles = (smiles or "").strip()
    if not smiles:
        raise PreparationError("SMILES 字符串为空，请粘贴有效的 SMILES。")
    if any(ch.isspace() for ch in smiles):
        smiles = smiles.split()[0]
    bad = [c for c in smiles if ord(c) > 127]
    if bad:
        raise PreparationError(f"SMILES 含非法字符 {bad[0]!r}（只接受 ASCII），请检查输入法。")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise PreparationError(f"RDKit 无法解析 SMILES：{smiles[:60]!r}")

    clean_mol = _prepare_core_mol(mol, min_heavy=min_heavy, max_heavy=max_heavy, source_label="")
    ph_val = validate_physiological_ph(physiological_ph, allow_none=True)
    protonation_changes: list[dict] = []
    if ph_val is not None:
        protonation_changes = _protonation_plan(clean_mol, ph_val)
        clean_mol = _apply_physiological_ph(clean_mol, ph_val)

    confs, rel_energies, _note = generate_ring_conformers(
        clean_mol,
        max_confs=max_ring_confs,
        n_try=n_try,
        e_window=e_window,
        rmsd_cut=rmsd_cut,
        seed=seed,
    )
    _, base_energy = generate_conformers_and_min_energy(clean_mol, seed=seed)
    base_id = uuid.uuid4().hex[:8]
    out_ligands: list[PreparedLigand] = []
    for idx, (conf_mol, rel_e) in enumerate(zip(confs, rel_energies)):
        qc_profile = scan_pains_and_tcm_alerts(Chem.RemoveHs(conf_mol))
        dtype: Literal["original", "ring_conformer"] = "original" if idx == 0 else "ring_conformer"
        pid = None if idx == 0 else base_id
        lid = base_id if idx == 0 else f"{base_id}_rc{idx}"
        qc_profile.derivative_type = dtype
        qc_profile.parent_glycoside_id = pid
        qc_profile.min_energy_kcal = round(float(base_energy) + float(rel_e), 4)
        qc_profile.physiological_ph = ph_val
        qc_profile.net_charge = int(Chem.GetFormalCharge(conf_mol))
        qc_profile.protonation_changes = protonation_changes
        identity = _check_identity(conf_mol, cocrystal_sdf, cocrystal_smiles) if idx == 0 else None
        out_ligands.append(
            _write_ligand(
                conf_mol,
                source="smiles",
                name=name if idx == 0 or not name else f"{name}_rc{idx}",
                out_dir=out_dir,
                qc_profile=qc_profile,
                min_energy_kcal=qc_profile.min_energy_kcal,
                derivative_type=dtype,
                parent_id=pid,
                ligand_id=lid,
                identity=identity,
                macrocycle_mode=macrocycle_mode,
            )
        )
    return out_ligands


def prepare_ligand_from_file(
    path: Path,
    out_dir: Path,
    derivative_type: Literal["original", "aglycone", "stereoisomer"] = "original",
    parent_id: str | None = None,
    ligand_id: str | None = None,
    min_heavy: int = 3,
    max_heavy: int = 120,
    macrocycle_mode: str = DEFAULT_MACROCYCLE_MODE,
) -> PreparedLigand:
    """Build a ligand PDBQT from an .sdf/.mol/.mol2 file.

    Parsing goes through in-memory mol blocks so unicode/non-ASCII paths work
    (RDKit's file-based suppliers fail on such paths on Windows).

    ``macrocycle_mode`` has the same meaning as in
    :func:`prepare_ligand_from_smiles` (P0b-6)."""
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8", errors="replace")
    mol: Chem.Mol | None = None
    if suffix == ".sdf":
        block = text.split("$$$$")[0]
        mol = Chem.MolFromMolBlock(block, sanitize=False, removeHs=False)
        if mol is not None:
            try:
                mol.UpdatePropertyCache(strict=False)
                Chem.FastFindRings(mol)
                Chem.SanitizeMol(mol)
            except Exception as exc:
                raise PreparationError(f"RDKit could not sanitize {path.name}: {exc}") from exc
    elif suffix == ".mol":
        mol = Chem.MolFromMolBlock(text, sanitize=True, removeHs=False)
    elif suffix == ".mol2":
        mol = Chem.MolFromMol2Block(text, sanitize=True, removeHs=False)
    else:
        raise PreparationError(
            f"unsupported ligand file type: {suffix or '<none>'} (use .sdf/.mol/.mol2)"
        )
    if mol is None:
        raise PreparationError(f"RDKit could not parse ligand file: {path.name}")

    # Desalt (+ organic counter-ion stripping) & tautomer/charge standardisation
    clean_mol = _prepare_core_mol(
        mol, min_heavy=min_heavy, max_heavy=max_heavy, source_label=f": {path.name}"
    )

    qc_profile = scan_pains_and_tcm_alerts(clean_mol)
    qc_profile.derivative_type = derivative_type
    qc_profile.parent_glycoside_id = parent_id

    # 3D Coordinates & Conformer Baseline (P2-1)
    has_3d = clean_mol.GetNumConformers() > 0 and any(
        abs(clean_mol.GetConformer().GetAtomPosition(i).z) > 1e-4
        for i in range(clean_mol.GetNumAtoms())
    )
    has_all_hydrogens = clean_mol.GetNumAtoms() == Chem.AddHs(clean_mol).GetNumAtoms()
    if has_3d and has_all_hydrogens:
        # Already a true 3D structure: relax it once instead of embedding 10 new
        # conformers and throwing them away (P2-1 double work + energy mismatch).
        mol_3d, min_energy = _relax_existing_3d(clean_mol)
    else:
        mol_3d, min_energy = generate_conformers_and_min_energy(clean_mol)

    qc_profile.min_energy_kcal = min_energy
    name = clean_mol.GetProp("_Name") if clean_mol.HasProp("_Name") else path.stem
    return _write_ligand(
        mol_3d,
        source="file",
        name=name or None,
        out_dir=out_dir,
        qc_profile=qc_profile,
        min_energy_kcal=min_energy,
        derivative_type=derivative_type,
        parent_id=parent_id,
        ligand_id=ligand_id,
        macrocycle_mode=macrocycle_mode,
    )
