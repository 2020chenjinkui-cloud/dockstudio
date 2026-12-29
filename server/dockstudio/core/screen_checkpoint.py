"""Screening progress events, cooperative cancel, and JSONL checkpoint manager.

Extracted from :mod:`dockstudio.core.screen_runner` (P1-2 modular split).
Uses logger ``dockstudio.core.screen_runner`` for full ``caplog`` compatibility.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ..logging import get_logger

log = get_logger("core.screen_runner")


class _CooperativeCancel(Exception):
    """Internal signal: the *caller* asked to stop, wrap up gracefully.

    Deliberately a plain ``Exception`` and deliberately **not** the same thing
    as a hard abort: a cooperative cancel returns the partial report, while a
    hard abort (KeyboardInterrupt / SystemExit / GeneratorExit) must propagate
    out of :meth:`ScreeningRunner.run` (see docs/fixes/abort-signal-2026-11-18.md).
    """


# ---------------------------------------------------------------------------
# Progress Event & Checkpoint Manager
# ---------------------------------------------------------------------------


class ScreeningProgressEvent(BaseModel):
    """Event emitted periodically to notify UI or CLI of screening progress."""

    tier: int
    stage_name: str
    current: int
    total: int
    current_ligand_id: str = ""
    speed_mol_per_sec: float = 0.0
    eta_seconds: float = 0.0
    message: str = ""


class CheckpointState(dict):
    """Container holding checkpoint data by tier and flat by ligand ID."""

    def __init__(
        self, by_tier: dict[int, dict[str, dict[str, Any]]], by_id: dict[str, dict[str, Any]]
    ):
        super().__init__(by_tier)
        self.by_id = by_id


class CheckpointManager:
    """Manages streaming JSONL checkpoint and zero-loss restart reconstruction."""

    def __init__(self, checkpoint_path: Path):
        self.path = checkpoint_path
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record_single(
        self,
        ligand_id: str,
        affinity: float,
        sile: float = 0.0,
        le: float = 0.0,
        lle: float = 0.0,
        run_dir: str = "",
        n_modes: int = 1,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Records a single-pass docking result for single-tier runs.

        ``extra`` carries the P0b-6 routing audit fields (``macrocycle_mode`` /
        ``routed_engine`` / ...) so the checkpoint - not only the log - explains
        which engine produced each score.
        """
        row = {
            "ligand_id": ligand_id,
            "affinity": affinity,
            "sile": sile,
            "le": le,
            "lle": lle,
            "run_dir": run_dir,
            "n_modes": n_modes,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            row.update(extra)
        self._write_line(row)

    def record_tier1(
        self,
        ligand_id: str,
        affinity: float,
        sile: float,
        le: float,
        lle: float,
        run_dir: str,
        n_modes: int = 1,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Records a tier-1 result with the P0b-6 routing audit fields.

        ``extra`` is merged into the row (``macrocycle_mode``, ``routed_engine``,
        ``is_macrocycle``, ``separate_macrocycle_accounting``) so ``--resume`` and
        the post-mortem know which engine docked each ligand.
        """
        row = {
            "tier": 1,
            "ligand_id": ligand_id,
            "affinity": affinity,
            "sile": sile,
            "le": le,
            "lle": lle,
            "run_dir": run_dir,
            "n_modes": n_modes,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            row.update(extra)
        self._write_line(row)

    def record_tier2(
        self,
        ligand_id: str,
        affinity_mean: float,
        affinity_std: float,
        pose_rmsd_seed: float,
        is_converged: bool,
        seed_affinities: list[float],
        seed_run_dirs: list[str],
        strain_energy: float | None = None,
        affinity_corrected: float | None = None,
        is_strain_ok: bool | None = None,
        sile: float | None = None,
        le: float | None = None,
        n_heavy: int | None = None,
        has_unphysical_seed: bool | None = None,
        chemotype: str | None = None,
        strain_mode: str | None = None,
        strain_threshold: float | None = None,
        strain_hard_cap: float | None = None,
    ) -> None:
        """Records a tier-2 multi-seed result **with its audit fields** (P0a-3).

        The MKK4 post-mortem could not say *why* the 65 tier-2 glycosides vanished
        because this record only held ``affinity_mean/std/rmsd/is_converged``: the
        strain energy, the strain-corrected affinity, the strain verdict and the
        SILE/LE/heavy-atom count the cut-off used were never persisted.  They are
        written now (``None`` when not applicable) so the elimination can be
        reconstructed from the checkpoint alone.
        """
        row = {
            "tier": 2,
            "ligand_id": ligand_id,
            "affinity_mean": affinity_mean,
            "affinity_std": affinity_std,
            "pose_rmsd_seed": pose_rmsd_seed,
            "is_converged": is_converged,
            "seed_affinities": seed_affinities,
            "seed_run_dirs": seed_run_dirs,
            # P0a-3 audit fields: the values the tier-2 QC/cut-off actually used.
            "strain_energy": strain_energy,
            "affinity_corrected": affinity_corrected,
            "is_strain_ok": is_strain_ok,
            "sile": sile,
            "le": le,
            "n_heavy": n_heavy,
            # True when at least one seed produced a positive affinity: the whole
            # ligand is a failed dock, and a resume must reach the same verdict
            # even though the surviving seeds' mean looks physical.
            "has_unphysical_seed": has_unphysical_seed,
            # P1-9 tiering audit: the mode and the chemotype-resolved lines that
            # produced ``is_strain_ok``.  Without them a resumed run (and a later
            # post-mortem) cannot tell "8 kcal/mol veto" from "16 kcal/mol cap"
            # and would re-derive a different verdict from the same numbers.
            "chemotype": chemotype,
            "strain_mode": strain_mode,
            "strain_threshold": strain_threshold,
            "strain_hard_cap": strain_hard_cap,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._write_line(row)

    def record_tier3(self, ligand_id: str, candidate_dict: dict[str, Any]) -> None:
        row = {
            "tier": 3,
            "ligand_id": ligand_id,
            "candidate": candidate_dict,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._write_line(row)

    def record_eliminated(
        self,
        ligand_id: str,
        eliminated_by: str,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """Append a per-ligand elimination record to the ``eliminated.jsonl`` ledger.

        Deliberately a *separate* file from ``checkpoint.jsonl``: the checkpoint
        is the resume source of truth and ``load_completed`` indexes every line
        by ``ligand_id``, so an elimination line there would make a rejected
        molecule look "completed" on resume.  The ledger is audit-only
        (``eliminated_by`` vocabulary, P0a-3) and never feeds the funnel counts.
        """
        row = {
            "ligand_id": str(ligand_id),
            "eliminated_by": eliminated_by,
            "detail": dict(detail or {}),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            ledger = self.path.parent / "eliminated.jsonl"
            with open(ledger, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def load_eliminated(self) -> dict[str, str]:
        """Read ``eliminated.jsonl`` as ``ligand_id -> eliminated_by`` (first wins).

        The ledger is append-only across resumes and a ligand may be written more
        than once (a resumed run re-deciding the same cut-off).  The *first*
        recorded reason is the one that removed the molecule, so later duplicates
        are ignored.  Lines that do not parse, lack the two required fields, or
        carry a reason outside :data:`ELIMINATED_BY_VOCABULARY` are skipped with a
        warning - an audit file must never break a run or invent a vocabulary.

        Deliberately *not* folded into :meth:`load_completed`: an elimination line
        in ``by_id`` would make a rejected molecule look "completed" on resume.
        """
        ledger = self.path.parent / "eliminated.jsonl"
        result: dict[str, str] = {}
        if not ledger.is_file():
            return result
        try:
            lines = ledger.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            log.warning("Could not read %s: %s", ledger, exc)
            return result
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                log.warning("Skipping corrupt eliminated.jsonl line: %.120s", line)
                continue
            if not isinstance(row, dict):
                log.warning("Skipping non-object eliminated.jsonl line: %.120s", line)
                continue
            lig_id = str(row.get("ligand_id", "") or "")
            reason = str(row.get("eliminated_by", "") or "")
            if not lig_id or not reason:
                log.warning("Skipping eliminated.jsonl line without ligand_id/eliminated_by")
                continue
            if reason not in ELIMINATED_BY_VOCABULARY:
                log.warning("Skipping unknown eliminated_by=%r for %s", reason, lig_id)
                continue
            result.setdefault(lig_id, reason)
        return result

    def _write_line(self, data: dict[str, Any]) -> None:
        line = json.dumps(data, ensure_ascii=False)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    def load_completed(self) -> CheckpointState:
        """Loads completed records grouped by tier and by ligand_id."""
        by_tier: dict[int, dict[str, dict[str, Any]]] = {1: {}, 2: {}, 3: {}}
        by_id: dict[str, dict[str, Any]] = {}
        if not self.path.is_file():
            return CheckpointState(by_tier, by_id)

        with open(self.path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    if not isinstance(data, dict):
                        continue
                    lig_id = str(data.get("ligand_id", ""))
                    if not lig_id:
                        continue
                    by_id[lig_id] = data
                    tier = int(data.get("tier", 1))
                    if tier in by_tier:
                        by_tier[tier][lig_id] = data
                except (json.JSONDecodeError, ValueError):
                    continue

        return CheckpointState(by_tier, by_id)


#: ``eliminated_by`` reason for a molecule dropped by the tier-1 cut-off.
#:
#: P1-9 replaced the single SILE ranking with ``SILE Top X% ∪ Affinity Top Y%``,
#: so "dropped by tier 1" is no longer synonymous with "lost on SILE".  Writing
#: ``tier1_sile`` for a molecule that lost the affinity leg would be a false
#: audit trail, hence the new, mode-neutral reason.  ``tier1_sile`` stays in the
#: vocabulary (read-only) so ledgers written by a pre-P1 run still load.
TIER1_CUTOFF = "tier1_cutoff"


#: Complete ``eliminated_by`` vocabulary written to ``eliminated.jsonl``.  A
#: resume only accepts these values back from the ledger: an unknown reason is a
#: corrupt/hand-edited line, and inventing vocabulary from it would silently widen
#: the audit contract.
ELIMINATED_BY_VOCABULARY: frozenset[str] = frozenset(
    {
        # Read-only legacy reason: a pre-P1 ledger wrote ``tier1_sile`` for every
        # tier-1 cut-off.  P1-9 no longer *writes* it (the cut-off is the
        # mode-neutral ``tier1_cutoff``), but it must stay loadable so an old
        # ``eliminated.jsonl`` still resumes with its original reasons.
        "tier1_sile",
        # P1-9: tier-1 promotion is ``SILE Top X% ∪ Affinity Top Y%``, so the
        # reason no longer names a single metric.
        "tier1_cutoff",
        "tier2_strain",
        "tier2_convergence",
        "tier2_ratio",
        "dock_failed",
        "posecheck_bond_length",
        "posecheck_unavailable",
        "prep_timeout",
    }
)

#: ``eliminated_by`` values that describe a funnel / QC elimination.  A
#: ``dock_failed`` molecule is *not* an elimination: it was never scored, and it
#: already has its own column + funnel bucket.
FUNNEL_ELIMINATED_BY: frozenset[str] = ELIMINATED_BY_VOCABULARY - {"dock_failed"}
