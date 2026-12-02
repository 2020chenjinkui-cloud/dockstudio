"""Pose export: split vina multi-MODEL PDBQT into per-pose SDF files.

Every exported pose passes the **same** PoseCheck bond-length rule the screening
runner gates on (builtin 1.9 Å single-bond ceiling - no new 2.5 Å threshold,
P0a-4).  A pose whose bond geometry is physically impossible must not leave this
function as a deliverable or an MD input: the Virginiamycin M1 rebuild carries
atom 31-32 at 19.04 Å, and the macrocycle control pose carries a C(arom)-C(conj)
single bond at 2.0116 Å - both are ``bond_length`` failures under the existing
rule.  ``gate="error"`` (default) raises :class:`DockingError` naming the
offending bond; ``gate="warn"`` keeps the previous behaviour and only logs.
"""

from __future__ import annotations

from pathlib import Path

# 导入顺序是刻意的：Linux 上 openbabel 的插件/符号解析与 rdkit 存在加载顺序约束，
# 必须 rdkit 先加载；isort 若重排会破坏该约束，故用 isort: off 固定本段顺序。
# isort: off
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize as _rdMolStandardize  # noqa: F401
from openbabel import pybel
# isort: on

from ..logging import get_logger
from ..models import DockingError
from ..prep.macrocycle import (
    decide_macrocycle_pose_restore,
    is_macrocycle,
    pdbqt_has_glue_atoms,
    reconstruct_pose_from_pdbqt,
    restore_with_template_connectivity,
)
from .posecheck import check_pose

log = get_logger("analysis.export")

#: ``gate`` values understood by :func:`gate_pose_bond_lengths`; anything else is
#: treated as ``"error"`` (a gate must fail closed).
POSECHECK_GATE_ERROR = "error"
POSECHECK_GATE_WARN = "warn"


def _split_models(pdbqt_text: str) -> list[str]:
    """Split a vina multi-MODEL PDBQT into per-MODEL chunks (MODEL/ENDMDL)."""
    chunks: list[str] = []
    current: list[str] | None = None
    for line in pdbqt_text.splitlines():
        if line.startswith("MODEL"):
            current = []
        elif line.startswith("ENDMDL"):
            if current is not None:
                chunks.append("\n".join(current))
                current = None
        elif current is not None:
            current.append(line)
    return chunks


def gate_pose_bond_lengths(
    pose_sdf: Path,
    *,
    gate: str = POSECHECK_GATE_ERROR,
    label: str | None = None,
) -> list[str]:
    """Apply the PoseCheck bond-length rule to one pose file (P0a-4).

    Reuses :func:`dockstudio.analysis.posecheck.check_pose` (builtin rules, i.e. the
    existing 1.9 Å single-bond ceiling) instead of defining a second threshold: the
    screening gate and the export gate must not disagree.

    Returns the bond-length alerts (``POSECHECK_bond_length: ...``).  With
    ``gate="error"`` (default) a non-empty list raises :class:`DockingError` naming
    the offending bond and the threshold; ``"warn"`` logs and returns them.  An
    unreadable pose also fails closed under ``"error"`` - "could not check" is not
    "passed".

    Scope: this is a bond-length rule, so it sees the bonds present in the file it
    is given.  A pose that lost a ring-closing bond entirely has no long bond to
    measure; the delivery-path SDFs this gate guards (Meeko ``RDKitMolCreate``
    rebuilds, pose exports) do carry the template bond, which is why the 19.04 Å
    Virginiamycin case is caught here.
    """
    pose_path = Path(pose_sdf)
    where = label or str(pose_path)
    try:
        pose_check = check_pose(pose_path, use_posebusters=False)
    except Exception as exc:
        message = f"无法校验姿态键长 ({where}): {exc}"
        if str(gate).lower() == POSECHECK_GATE_WARN:
            log.warning("%s", message)
            return []
        raise DockingError(message) from exc
    alerts = [
        f"POSECHECK_{issue.rule}: {issue.message}"
        for issue in pose_check.issues
        if "bond_length" in str(issue.rule).lower()
    ]
    if not alerts:
        return []
    if str(gate).lower() == POSECHECK_GATE_WARN:
        log.warning("PoseCheck bond-length warning (%s): %s", where, "; ".join(alerts))
        return alerts
    raise DockingError(
        f"姿态键长门禁拦截 ({where}): {'; '.join(alerts)} "
        "(单键上限 1.9 Å; --posecheck-gate warn 可降级为告警)"
    )


def export_poses(
    out_pdbqt: Path,
    run_dir: Path,
    *,
    gate: str = POSECHECK_GATE_ERROR,
    reference_smiles: str | None = None,
    reference_pose_path: Path | str | None = None,
) -> list[Path | None]:
    """Convert each MODEL in a vina output PDBQT to pose_<n>.sdf in run_dir.

    Every written pose is passed through :func:`gate_pose_bond_lengths` before it is
    returned, so a physically impossible pose is never handed to a downstream
    consumer as a deliverable.  Under ``gate="error"`` the offending SDF is removed
    again before the :class:`DockingError` propagates.

    P0b-6: an output carrying Meeko's ``G0``/``CG0`` pseudo atoms is rebuilt with
    Meeko's native closed-ring reconstruction instead of OpenBabel (which cannot
    represent the pseudo atom).  When ``reference_smiles`` is supplied, a
    closed-ring engine output (GNINA re-orders atoms and can drop a ring bond) is
    rebuilt on the **template's** bonds via a coordinate mapping, so the delivered
    molecule carries the ring-closing bond and the gate can actually measure it.
    An unmeasurable pose (reconstruction failed / topology mismatch) is blocked
    under ``gate="error"`` and skipped with an explicit marker under ``"warn"``;
    it is never replaced by a substitute molecule.

    The new keyword arguments are optional, so existing callers keep their exact
    previous behaviour.
    """
    if not out_pdbqt.is_file():
        raise DockingError(f"vina output not found for export: {out_pdbqt}")
    text = out_pdbqt.read_text(encoding="utf-8", errors="replace")
    chunks = _split_models(text)
    if not chunks:
        raise DockingError(f"no MODEL records found in {out_pdbqt}")

    warn = str(gate).lower() == POSECHECK_GATE_WARN
    #: One entry per MODEL, in MODEL order.  ``None`` marks a pose skipped under
    #: ``gate="warn"`` - keeping the slot is what lets callers pair the returned
    #: paths with ``result.poses`` (a compacted list would shift every later pose
    #: onto the wrong Pose object).
    paths: list[Path | None] = []
    for idx, chunk in enumerate(chunks, start=1):
        label = f"MODEL {idx} of {out_pdbqt}"
        mol = _pose_mol_for_export(
            chunk,
            reference_smiles=reference_smiles,
            reference_pose_path=reference_pose_path,
            label=label,
            warn=warn,
        )
        if mol is None:
            # Unmeasurable pose: under "error" the caller must not receive it at
            # all; under "warn" it keeps its slot (None) with the marker logged.
            paths.append(None)
            continue
        pose_path = run_dir / f"pose_{idx}.sdf"
        pose_path.write_text(Chem.MolToMolBlock(mol), encoding="utf-8", newline="\n")
        # RDKit's SDMolSupplier cannot open non-ASCII paths on Windows; verify
        # by parsing the file content instead.
        if Chem.MolFromMolBlock(pose_path.read_text(encoding="utf-8"), sanitize=False) is None:
            raise DockingError(f"exported pose unreadable by RDKit: {pose_path}")
        try:
            gate_pose_bond_lengths(pose_path, gate=gate, label=label)
        except DockingError:
            # Do not leave a physically broken pose behind as if it were delivered.
            try:
                pose_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        paths.append(pose_path)
    log.info("exported %d poses from %s", len(paths), out_pdbqt)
    return paths


def _pose_mol_for_export(
    chunk: str,
    *,
    reference_smiles: str | None,
    reference_pose_path: Path | str | None,
    label: str,
    warn: bool,
) -> Chem.Mol | None:
    """Build the deliverable molecule for one PDBQT MODEL (P0b-6).

    Returns ``None`` only for an *unmeasurable* pose, which is blocked under
    ``gate="error"`` and skipped (with a marker) under ``"warn"``.
    """
    if pdbqt_has_glue_atoms(chunk):
        decision = decide_macrocycle_pose_restore(chunk, reference_smiles, label)
        if decision.measurable and decision.mol is not None:
            return decision.mol
        message = decision.alert or f"大环姿态无法闭环重建 ({label})"
        return _unmeasurable_pose(label, message, warn=warn)

    if reference_smiles and is_macrocycle(reference_smiles):
        # A closed-ring engine output (GNINA) may have re-ordered its atoms and
        # dropped a ring bond, so a *macrocycle* pose is rebuilt on the template's
        # connectivity via a coordinate mapping - never by output index or output
        # bonds.  Non-macrocyclic ligands keep the legacy conversion: their
        # connectivity is not at risk, and forcing a mapping there would reject
        # perfectly valid small-molecule poses.
        parsed = _pdbqt_pose_mol(chunk, label)
        if parsed is None:
            return _unmeasurable_pose(label, f"无法解析输出姿态 ({label})", warn=warn)
        mapping = restore_with_template_connectivity(parsed, reference_smiles, reference_pose_path)
        if mapping.ok and mapping.mol is not None:
            return mapping.mol
        return _unmeasurable_pose(label, f"模板拓扑映射失败 ({label}): {mapping.reason}", warn=warn)

    # Legacy path (no template, or a non-macrocycle): OpenBabel conversion.
    return _openbabel_mol(chunk, label)


def _pdbqt_pose_mol(chunk: str, label: str) -> Chem.Mol | None:
    """Parse one engine PDBQT MODEL for the macrocycle/template path.

    Order matters: Meeko understands Vina's ``G0``/``CG0`` pseudo atoms, the
    custom element-mapped reader understands GNINA's closed-ring output (which
    Meeko rejects: "read 0 atoms"), and OpenBabel is the last resort - it can
    produce impossible valences on a GNINA output that then explode inside the
    substructure query.  The reader lives in ``core.screen_runner``; it is
    imported lazily to avoid a module-level cycle.
    """
    parsed = reconstruct_pose_from_pdbqt(chunk).mol
    if parsed is not None:
        return parsed
    try:
        from ..core.screen_runner import load_pose_mol

        parsed = load_pose_mol(chunk)
    except Exception as exc:  # pragma: no cover - defensive
        log.debug("custom PDBQT reader failed for %s: %s", label, exc)
        parsed = None
    if parsed is not None:
        return parsed
    try:
        return _openbabel_mol(chunk, label)
    except DockingError as exc:
        # Under gate="warn" an unparseable MODEL is a skipped pose, not a crash;
        # under "error" the caller turns the None into a hard rejection.
        log.debug("OpenBabel fallback failed for %s: %s", label, exc)
        return None


def _openbabel_mol(chunk: str, label: str) -> Chem.Mol | None:
    """Parse one PDBQT MODEL through OpenBabel (legacy export path)."""
    try:
        ob_mol = pybel.readstring("pdbqt", chunk)
    except OSError as exc:
        raise DockingError(f"OpenBabel could not parse {label}") from exc
    sdf_text = ob_mol.write("sdf")
    return Chem.MolFromMolBlock(sdf_text, sanitize=False, removeHs=False)


def _unmeasurable_pose(label: str, message: str, *, warn: bool) -> None:
    """Fail closed (``error``) or degrade with an explicit marker (``warn``)."""
    if warn:
        log.warning("EXPORT_POSE_UNAVAILABLE: %s; 该姿态不导出（warn 降级）", message)
        return
    raise DockingError(f"姿态不可测量，拒绝导出 ({label}): {message}")
