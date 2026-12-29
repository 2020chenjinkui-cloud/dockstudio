"""3-Tier Hierarchical High-Throughput Virtual Screening (HTVS) Runner.

Modularized layout (P1-2):
- :mod:`dockstudio.core.screen_pose`: PDBQT loading, template/macrocycle restoration,
  GNINA CNN rescore, PLIP interaction counting, and anchor matching.
- :mod:`dockstudio.core.screen_checkpoint`: cooperative cancel, progress event,
  ``CheckpointManager``, and ``eliminated_by`` vocabulary constants.
- :mod:`dockstudio.core.screen_export`: CSV exporters, dual-track/TCM ranking,
  Tier-1 promotion selection, and chemotype-stratified funnel accounting.
- :mod:`dockstudio.core.screen_tiers`: ``_ScreeningTiersMixin`` (Single-tier,
  Tier-1, Tier-2, and Tier-3 orchestration).

All moved public/semi-public symbols are re-exported here for 100% backward
compatibility with callers and tests.
"""

from __future__ import annotations

import csv
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rdkit import Chem

from ..analysis.interactions import analyze_pose_interactions_only, plip_available
from ..analysis.posecheck import check_pose
from ..analysis.scoring_rigor import (
    assign_clusters_to_candidates,
    compute_exponential_consensus_ranking,
    compute_ligand_efficiencies,
    resolve_ecr_profile_weights,
    resolve_ecr_sigma,
)
from ..engines import DockEngine, get_engine
from ..engines.base import BaseEngine
from ..engines.cuda_env import apply_gpu_id
from ..engines.vina import VinaEngine
from ..logging import get_logger
from ..models import (
    Box,
    DockParams,
    DockResult,
    PreparedLibrary,
    PreparedLigand,
    PreparedReceptor,
    ScreeningCandidateRow,
    ScreeningConfig,
    ScreeningFunnelReport,
    parse_flex_residues,
)
from ..prep.macrocycle import (
    TEMPLATE_MAP_ATOM_COUNT,
    TEMPLATE_MAP_NO_GEOMETRY,
    TEMPLATE_MAP_NOT_UNIQUE,
    decide_macrocycle_pose_restore,
    engine_for_ligand,
    is_macrocycle,
    mode_uses_vina_only,
    normalize_macrocycle_mode,
    pdbqt_has_glue_atoms,
    restore_with_template_connectivity,
    routing_audit_fields,
    routing_explanation,
)
from ..seeds import generate_seed
from .pose_archive import (
    ARCHIVE_FILENAME,
    DEFAULT_SCRATCH_POLICY,
    IntermediatePoseArchive,
    resolve_scratch_policy,
)
from .screen_checkpoint import (
    ELIMINATED_BY_VOCABULARY,
    FUNNEL_ELIMINATED_BY,
    TIER1_CUTOFF,
    CheckpointManager,
    CheckpointState,
    ScreeningProgressEvent,
    _CooperativeCancel,
)
from .screen_export import (
    _NON_STRUCTURAL_ALERT_PREFIXES,
    CHEMOTYPE_AGLYCONE,
    CHEMOTYPE_GLYCOSIDE,
    CHEMOTYPE_MACROCYCLE,
    CHEMOTYPE_ORDER,
    CHEMOTYPE_PLAIN,
    COVERAGE_FLAG_LOW,
    COVERAGE_FLAG_OK,
    COVERAGE_MIN_RETENTION,
    COVERAGE_MIN_STAGE_INPUT,
    FULL_LIBRARY_AFFINITY_MAX,
    FULL_LIBRARY_AFFINITY_SENTINEL,
    FULL_LIBRARY_CSV_COLUMNS,
    FUNNEL_BY_CHEMOTYPE_COLUMNS,
    MACROCYCLE_MIN_RING_SIZE,
    SCREENING_RESULTS_CSV_COLUMNS,
    STATUS_DOCK_FAILED,
    STATUS_TIER1_ONLY,
    STATUS_TIER2,
    STATUS_TIER3,
    _affinity_is_physical,
    _csv_safe,
    _fmt_num,
    _fmt_rate,
    _largest_ring_size,
    _tier1_affinity_is_valid,
    assign_dual_track_ranks,
    assign_tcm_track_ranks,
    candidate_track,
    classify_chemotype,
    classify_full_library_status,
    classify_tcm_track,
    evaluate_coverage_gate,
    export_full_library_csv,
    export_funnel_by_chemotype_csv,
    export_funnel_csv,
    export_screening_results_csv,
    pains_clean_from_alerts,
    pains_clean_from_profile,
    resolve_pains_clean,
    select_cluster_representatives,
    select_tier1_promotions,
    select_with_tcm_track_quota,
)
from .screen_pose import (
    _AUTODOCK_TYPE_TO_ELEMENT,
    ANCHOR_MODE_DEGRADED,
    PLIP_ANALYSIS_FAILED,
    PLIP_UNAVAILABLE,
    _element_from_atom_name,
    _find_pose_file_in_dir,
    _mark_real_pose_coords,
    _read_library_manifest,
    _record_autodock_type,
    count_plip_interactions,
    evaluate_anchor_match,
    gnina_cnn_rescore,
    load_pose_mol,
    pose_coords_are_real,
    restore_pose_mol_with_template,
)
from .screen_tiers import _ScreeningTiersMixin

log = get_logger("core.screen_runner")


def calculate_worker_pool_size(
    total_cpus: int,
    cpu_per_job: int = 2,
    num_molecules: int | None = None,
) -> int:
    """Calculates worker pool size W = max(1, floor(C_total / cpu_per_job)),
    capped at molecule count and safely handling non-positive inputs."""
    if total_cpus <= 0 or cpu_per_job <= 0:
        return 1
    workers = max(1, total_cpus // cpu_per_job)
    if num_molecules is not None and num_molecules > 0:
        workers = min(workers, num_molecules)
    return workers


def calculate_cpu_workers(
    total_cpus: int,
    cpu_per_job: int = 2,
    num_molecules: int | None = None,
) -> tuple[int, int]:
    """Allocates worker count and CPU per job tuple (workers, cpu_per_job)."""
    c_total = max(1, total_cpus)
    cpu_job = max(1, cpu_per_job)
    workers = calculate_worker_pool_size(total_cpus, cpu_per_job, num_molecules)
    return workers, min(c_total, cpu_job)


# ---------------------------------------------------------------------------
# Main ScreeningRunner
# ---------------------------------------------------------------------------


class ScreeningRunner(_ScreeningTiersMixin):
    """3-Tier Hierarchical High-Throughput Virtual Screening Runner."""

    def __init__(
        self,
        config: ScreeningConfig | None = None,
        receptor_pdbqt: Path | str | None = None,
        ligands: list[PreparedLigand]
        | dict[str, PreparedLigand]
        | PreparedLibrary
        | list[Path]
        | None = None,
        out_dir: Path | str | None = None,
        engine: DockEngine | str | None = None,
        protein_pdb: Path | str | None = None,
        resume: bool = False,
        cpu_per_job: int = 2,
        batch_size: int = 500,
        callback: Callable[[ScreeningProgressEvent], None] | None = None,
        prepared_library: PreparedLibrary | None = None,
        **kwargs: Any,
    ):
        self.config = config or ScreeningConfig()
        rec_path = receptor_pdbqt or kwargs.get("receptor") or ""
        self.receptor_pdbqt = Path(rec_path)
        out_path = out_dir or kwargs.get("out_dir") or Path.cwd() / "dock_screen_out"
        self.out_dir = Path(out_path)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.protein_pdb = Path(protein_pdb) if protein_pdb else None
        raw_flex = kwargs.get("flex_pdbqt")
        self.flex_pdbqt: Path | None = Path(raw_flex) if raw_flex else None
        self.resume = resume
        self.cpu_per_job = max(1, cpu_per_job)
        self.batch_size = max(1, batch_size)
        self.callback = callback
        if getattr(self.config, "gpu_id", None) is not None:
            apply_gpu_id(self.config.gpu_id)
        # Cooperative cancellation (``cancel()``): graceful early wrap-up, the
        # report is returned normally so the caller keeps the partial results.
        self._cancel_requested = False
        # Hard abort (KeyboardInterrupt / SystemExit / GeneratorExit, i.e. a
        # BaseException raised inside a worker): MUST propagate out of run().
        # Kept in a *separate* field because "stop asking for more work" and
        # "the process is going down" are different things - sharing one flag
        # is what silently turned crashes into successful truncated reports
        # (see docs/fixes/abort-signal-2026-11-18.md).
        self._hard_abort: BaseException | None = None
        # Ligands abandoned because of a hard abort (never scored, never
        # checkpointed): reported so an aborted run cannot look complete.
        self._aborted_ids: set[str] = set()
        # Per-tier failure attribution: how many dock failures happened *inside*
        # each tier.  A failed ligand has no usable affinity and therefore also
        # drops out of that tier's output count, so deriving the tier loss from
        # (in - out) alone would count it twice - once in dock_failed, again in
        # tier1/tier2_filtered - and make a completed run report is_conserved=False
        # and /verify T5 FAIL (t15-F1).
        self._tier_failed: dict[int, int] = {1: 0, 2: 0, 3: 0}
        # Per-tier truncation: tier -> ligand ids that *entered* that tier but
        # were never evaluated because a cooperative cancel cut it short.  They
        # already carry a checkpoint record from an earlier tier, so
        # _abandoned_ligand_ids() cannot see them - and without this the report
        # absorbed them into n_funnel_filtered and closed (T12-F2).
        self._tier_truncated: dict[int, set[str]] = {1: set(), 2: set(), 3: set()}

        # Tracking state
        self.tier1_passed_ids: list[str] = []
        self.tier2_passed_ids: list[str] = []
        # Real (cross-tier) docking failure accounting for the funnel report: engine
        # crash, missing pose file or a >=900 sentinel affinity.  A set keeps the
        # count idempotent when a ligand is retried in a later tier.
        self._dock_failed_ids: set[str] = set()
        # PoseCheck bond-length gate (P0a-4): candidates removed from the final
        # table because the pose carried a bond-length issue.  A set keeps the
        # count idempotent on resume; it feeds ``n_posecheck_gated`` and is
        # *included in* ``n_funnel_filtered`` so the mass balance still closes.
        self._posecheck_gated_ids: set[str] = set()
        # P0b-6 macrocycle bookkeeping.
        # * ``_pose_restore_notes``: ligand_id -> fail-closed reason for a
        #   ``G0``/``CG0`` pose that could not be reconstructed (or whose rebuilt
        #   topology contradicts the template).  It is surfaced on the
        #   ``POSECHECK_qc_unavailable`` alert so the elimination says *why*.
        # * ``_meeko_reconstructed_ids``: poses whose delivered molecule came
        #   from the Meeko closed-ring rebuild; their GNINA ligand must be the
        #   closed-ring SDF, never the ``G0`` PDBQT.
        # * ``_routed_engine``: ligand_id -> engine that actually docked it, so
        #   the routing decision is auditable per molecule.
        self._pose_restore_notes: dict[str, str] = {}
        self._meeko_reconstructed_ids: set[str] = set()
        self._routed_engine: dict[str, str] = {}
        self._vina_engine: DockEngine | None = None
        #: ligand_id -> does its prepared PDBQT actually carry G0/CG0?  Meeko only
        #: closes rings >= 12, so a 7-11-membered ring keeps its pseudo atoms and
        #: must be docked by Vina even though it is not a macrocycle.
        self._requires_vina_cache: dict[str, bool] = {}
        # P0a-3 elimination ledger (ligand_id -> eliminated_by).  First reason wins
        # so a molecule appears in exactly one elimination bucket; it backs the
        # chemotype retention table and is mirrored into ``eliminated.jsonl``.
        self._eliminated_by: dict[str, str] = {}
        self._library_manifest_meta: dict[str, Any] = {}
        self._track_rep_ids: set[str] = set()
        self._event_sink: Callable[[dict[str, Any]], None] | None = kwargs.get("event_sink")
        self._fail_fast_on_anomaly: bool = bool(kwargs.get("fail_fast_on_anomaly", False))
        self._anomaly_min_samples: int = int(kwargs.get("anomaly_min_samples", 50))
        self._anomaly_max_fail_rate: float = float(kwargs.get("anomaly_max_fail_rate", 0.50))
        self._telemetry: Any = None

        # Resolve engine
        if engine is None or isinstance(engine, str):
            engine_name = engine or self.config.engine or "vina"
            found_engine = get_engine(engine_name)
            self.engine = found_engine if found_engine is not None else VinaEngine()
        else:
            self.engine = engine

        self._init_flex_receptor()

        # Checkpoint manager
        self.checkpoint = CheckpointManager(self.out_dir / "checkpoint.jsonl")

        # Catalogue ligands and loss tracking baseline
        self.prepared_lib: PreparedLibrary | None = prepared_library
        self.ligand_dict: dict[str, PreparedLigand] = {}

        raw_ligands = ligands if ligands is not None else prepared_library
        # An empty in-memory dict means "no ligands supplied": fall back to the
        # persistent PreparedLibrary so the runner never silently screens 0 molecules.
        if isinstance(raw_ligands, dict) and not raw_ligands and prepared_library is not None:
            raw_ligands = prepared_library
        if isinstance(raw_ligands, PreparedLibrary):
            self.prepared_lib = raw_ligands
            lib_path = Path(raw_ligands.path)
            # Restore the full PreparedLigand metadata (SMILES, QC profile, global
            # minimum energy) persisted by prep.library (contract §3.2 / P1-6.3)
            # instead of degrading every heavy-atom count to a blind constant.
            manifest_ligands, manifest_meta = _read_library_manifest(lib_path)
            self._library_manifest_meta = manifest_meta
            if manifest_ligands:
                wanted = set(raw_ligands.ligand_ids) if raw_ligands.ligand_ids else None
                for lid, ligand in manifest_ligands.items():
                    if wanted is None or lid in wanted:
                        self.ligand_dict[lid] = ligand
                log.info(
                    "Recovered %d prepared ligand(s) from %s",
                    len(self.ligand_dict),
                    lib_path / "library_manifest.json",
                )
            for lid in raw_ligands.ligand_ids:
                if lid in self.ligand_dict:
                    continue
                p_file = lib_path / lid / "ligand.pdbqt"
                if not p_file.is_file() and (lib_path.parent / lid / "ligand.pdbqt").is_file():
                    p_file = lib_path.parent / lid / "ligand.pdbqt"
                dtype = "aglycone" if lid.endswith("_aglycone") else "original"
                self.ligand_dict[lid] = PreparedLigand(
                    id=lid,
                    source="file",
                    pdbqt_path=str(p_file),
                    name=lid,
                    derivative_type=dtype,
                )
        elif isinstance(raw_ligands, dict):
            self.ligand_dict = dict(raw_ligands)
        elif isinstance(raw_ligands, list):
            for item in raw_ligands:
                if isinstance(item, PreparedLigand):
                    self.ligand_dict[item.id] = item
                elif isinstance(item, Path):
                    self.ligand_dict[item.stem] = PreparedLigand(
                        id=item.stem,
                        source="file",
                        pdbqt_path=str(item),
                        name=item.stem,
                    )
                elif isinstance(item, tuple) and len(item) == 2:
                    lid, p = item
                    self.ligand_dict[str(lid)] = PreparedLigand(
                        id=str(lid),
                        source="file",
                        pdbqt_path=str(p),
                        name=str(lid),
                    )

    def cancel(self) -> None:
        """Signal runner to terminate early gracefully."""
        self._cancel_requested = True

    # -----------------------------------------------------------------------
    # Execution helpers: failure accounting, batch capability, pose QC
    # -----------------------------------------------------------------------

    def _record_hard_abort(self, exc: BaseException, ligand_id: str | None = None) -> None:
        """Remember a hard abort (BaseException) raised inside a worker.

        The *first* abort wins: it is the one that explains the run.  A separate
        field (not ``_cancel_requested``) is what makes propagation independent
        of the order in which the consumer happens to read its Futures.
        """
        if self._hard_abort is None:
            self._hard_abort = exc
        if ligand_id is not None:
            self._aborted_ids.add(str(ligand_id))
        log.warning("Hard abort captured (%s) on %s", type(exc).__name__, ligand_id or "<run>")
        # T12-F3: reusing --out after a crash must not leave the previous run's
        # delivery package behind - a stale funnel.csv / screening_results.csv next
        # to an aborted run reads as "this run finished".
        # (P0a-2) full_library_scores.csv belongs to the same delivery set.
        # (P0a-3) funnel_by_chemotype.csv is part of the same delivery set too.
        for stale in (
            self.out_dir / "funnel.csv",
            self.out_dir / "screening_results.csv",
            self.out_dir / "full_library_scores.csv",
            self.out_dir / "funnel_by_chemotype.csv",
            self.out_dir / "agent_manifest.json",
        ):
            try:
                stale.unlink(missing_ok=True)
            except OSError as unlink_exc:  # read-only dir: the abort itself still wins
                log.warning("Could not remove stale delivery file %s: %s", stale, unlink_exc)

    def _raise_pending_abort(self) -> None:
        """Re-raise a captured hard abort (order-independent), else return.

        Every worker-pool consumer calls this *after* its ``as_completed`` loop
        and *before* finalising.  A crash that landed in a Future the consumer
        never got around to reading therefore still leaves the function as an
        exception instead of being dropped on the floor.
        """
        exc = self._hard_abort
        if exc is None:
            return
        raise exc

    def _abort_gate(self) -> None:
        """Worker-side gate: stop starting work once the run is going down.

        Two distinct outcomes, matching the two distinct signals:

        * hard abort known  -> re-raise (a copy of) the original BaseException;
        * cooperative cancel -> raise :class:`_CooperativeCancel`, which the
          consumer treats as a graceful stop, not as a failure.

        Without the gate, already-submitted tasks keep docking molecules after
        the crash (measured on the tiered path: 10 dock calls for a crash on
        molecule #5), burning GPU time on a run that is discarded anyway.
        """
        exc = self._hard_abort
        if exc is not None:
            try:
                raise type(exc)(*getattr(exc, "args", ()))
            except TypeError:
                raise KeyboardInterrupt(str(getattr(exc, "args", ("aborted",))[0])) from None
        if self._cancel_requested:
            raise _CooperativeCancel()

    def _record_tier_truncation(
        self, tier: int, pending_ids: list[str], completed_ids: set[str]
    ) -> None:
        """Remember ligands ``tier`` never evaluated because a cancel cut it short.

        Only meaningful when ``_cancel_requested`` is set.  The molecules usually
        already have a checkpoint record from an *earlier* tier, so
        ``_abandoned_ligand_ids()`` counts them as "processed" and the truncation
        used to disappear into ``n_funnel_filtered`` - i.e. the report closed and
        looked complete (T12-F2).  Recording it per tier is what lets the funnel
        rows attribute the loss to the right stage instead of inventing
        "threshold rejections" that never happened.
        """
        if not self._cancel_requested:
            return
        missing = {str(i) for i in pending_ids if str(i) not in completed_ids}
        if not missing:
            return
        self._tier_truncated.setdefault(tier, set()).update(missing)
        log.warning(
            "Cooperative cancel left %d ligand(s) unevaluated in tier %d: %s%s",
            len(missing),
            tier,
            ", ".join(sorted(missing)[:5]),
            ", ..." if len(missing) > 5 else "",
        )

    def abort_accounting(self) -> dict[str, list[str]]:
        """The truncation / failure buckets as *ids*, not counts.

        A scalar ``is_conserved`` cannot express "these two buckets are disjoint",
        yet a molecule occupying both is exactly the double-counting bug class this
        area keeps producing (t12-F2, t15-F1).  Exposing the ids lets a caller (and
        the tests) assert the stronger invariant.  Deliberately kept off
        ``ScreeningFunnelReport`` so the report schema does not change for a
        diagnostic aid.
        """
        return {
            "aborted": sorted(self._aborted_ids),
            "failed": sorted(self._dock_failed_ids),
            "posecheck_gated": sorted(self._posecheck_gated_ids),
        }

    def _abandoned_ligand_ids(self) -> list[str]:
        """Ligands that were never docked and never checkpointed.

        A truncated run must not look complete: these ids are the difference
        between "screened everything" and "gave up halfway" and are written to
        ``funnel.csv`` as an explicit ``aborted`` stage row.
        """
        processed: set[str] = set(self._dock_failed_ids)
        try:
            processed.update(self.checkpoint.load_completed().by_id)
        except Exception as exc:  # corrupt checkpoint must not hide the abort
            log.warning("Could not read checkpoint while accounting aborts: %s", exc)
        return [lid for lid in self.ligand_dict if lid not in processed]

    def _mark_dock_failed(self, ligand_id: str, reason: str | None = None) -> None:
        """Records a genuine docking failure (engine crash / no pose / 999 sentinel).

        Deliberately separate from funnel ratio cut-offs and QC rejections: those
        are counted as ``n_funnel_filtered`` so "正常淘汰" never masquerades as
        "对接程序失败" (report P1-6.1).

        ``reason`` documents *why* inside the elimination ledger.  The plan's
        ``unphysical_positive`` case goes through here with
        ``reason="unphysical_positive"``: a positive binding free energy is a
        failed dock (contract §三), not a molecule that merely reached tier 1, and
        it must therefore leave convergence/SILE/the tier-2 fallback pool too - not
        only the exported ``Status`` cell.
        """
        lig_id = str(ligand_id)
        already = lig_id in self._dock_failed_ids
        self._dock_failed_ids.add(lig_id)
        if not already:
            detail: dict[str, Any] = {"reason": reason} if reason else {}
            self._record_eliminated(lig_id, "dock_failed", detail)

    def _reject_unphysical_affinity(self, ligand_id: str, affinity: float | None) -> bool:
        """Route a non-physical affinity into ``dock_failed`` (P0a-3). Returns True
        when the value is not a usable score, so the caller must keep the molecule
        out of ranking/convergence.

        One helper for every path - fresh dock, GPU batch, checkpoint resume,
        single-tier - so "positive affinity = failed dock" (contract §三) cannot
        drift between the workers and the resume path.  The MKK4 tier-1 ledger held
        176 records with ``0 < affinity < 900`` (max +349.6 kcal/mol) that used to
        participate in convergence, SILE ranking and statistics.
        """
        if _affinity_is_physical(affinity):
            return False
        reason = "sentinel_or_missing_pose"
        try:
            if affinity is not None and float(affinity) > FULL_LIBRARY_AFFINITY_MAX:
                reason = "unphysical_positive"
        except (TypeError, ValueError):
            reason = "unreadable_affinity"
        self._mark_dock_failed(ligand_id, reason=reason)
        return True

    def _record_eliminated(
        self,
        ligand_id: str,
        eliminated_by: str,
        detail: dict[str, Any] | None = None,
        tier: int | None = None,
    ) -> None:
        """Record one per-ligand elimination (P0a-3) - first reason wins.

        The ledger is the only place the MKK4 run could have answered "was the
        glycoside rejected by strain, SILE or convergence?".  Writing it must never
        break a screening run, so every failure path is swallowed with a warning.
        """
        lig_id = str(ligand_id)
        ledger = getattr(self, "_eliminated_by", None)
        if ledger is None:
            ledger = {}
            self._eliminated_by = ledger
        if lig_id in ledger:
            return
        ledger[lig_id] = str(eliminated_by)
        checkpoint = getattr(self, "checkpoint", None)
        if checkpoint is None:
            return
        payload = dict(detail or {})
        if tier is not None:
            payload.setdefault("tier", tier)
        try:
            checkpoint.record_eliminated(lig_id, eliminated_by, payload)
        except Exception as exc:  # 降级兜底 - the ledger must never break the run
            log.warning("Could not write eliminated ledger for %s: %s", lig_id, exc)

    # ------------------------------------------------------------------
    # P0b-6 macrocycle routing
    # ------------------------------------------------------------------

    def _ensure_macrocycle_state(self) -> None:
        """Initialise the P0b-6 bookkeeping if this runner skipped ``__init__``.

        ``__init__`` always sets these; focused unit tests build a runner with
        ``object.__new__`` and set only the attributes they need, so the accessors
        must not explode on the missing ones.
        """
        if not hasattr(self, "_pose_restore_notes"):
            self._pose_restore_notes = {}
        if not hasattr(self, "_meeko_reconstructed_ids"):
            self._meeko_reconstructed_ids = set()
        if not hasattr(self, "_routed_engine"):
            self._routed_engine = {}
        if not hasattr(self, "_requires_vina_cache"):
            self._requires_vina_cache = {}
        if not hasattr(self, "_vina_engine"):
            self._vina_engine = None

    def _macrocycle_mode(self) -> str:
        """Validated ``--macrocycle-mode`` of this run (fail closed on bad values)."""
        return normalize_macrocycle_mode(getattr(self.config, "macrocycle_mode", None))

    def _scratch_policy(self) -> str:
        """Validated ``--scratch-policy`` of this run (default ``compact``)."""
        raw = getattr(getattr(self, "config", None), "scratch_policy", DEFAULT_SCRATCH_POLICY)
        return resolve_scratch_policy(raw)

    def _pose_archive_instance(self) -> IntermediatePoseArchive:
        """Lazy accessor safe even for focused tests constructing runners via ``__new__``."""
        policy = self._scratch_policy()
        arch = getattr(self, "_pose_archive", None)
        if arch is None or arch.policy != policy:
            arch = IntermediatePoseArchive(self.out_dir, policy=policy)
            self._pose_archive = arch
        return arch

    def _tier1_exhaustiveness(self) -> int:
        """Effective Tier-1 search depth (P1-10), clamped into the legal range.

        ``ScreeningConfig`` already declares the field with ``ge=1, le=64``, so
        this only defends the *programmatic* path where an older config object
        (or a caller that bypassed validation) carries no value at all.  A missing
        attribute falls back to the historical 4 - never to ``None``, which would
        hand ``None`` to ``--exhaustiveness``.
        """
        raw = getattr(self.config, "tier1_exhaustiveness", 4)
        try:
            depth = int(raw if raw is not None else 4)
        except (TypeError, ValueError):
            depth = 4
        return max(1, min(64, depth))

    def _ligand_is_macrocycle(self, lig: PreparedLigand) -> bool:
        """``largest_ring_size(smiles) >= 12`` (the project's macrocycle definition)."""
        return is_macrocycle(getattr(lig, "smiles", None))

    def _ligand_requires_vina(self, lig: PreparedLigand) -> bool:
        """True when the prepared PDBQT carries a ``G0``/``CG0`` pseudo atom.

        This is the *actual* compatibility fact, which the ring-size test cannot
        see: Meeko opens every ring in its 7-33 window, so a cycloheptane ligand
        is ``is_macrocycle=False`` yet still only Vina-dockable.  Unreadable file
        -> conservatively True (Vina reads both forms; Uni-Dock does not).
        """
        self._ensure_macrocycle_state()
        cached = self._requires_vina_cache.get(lig.id)
        if cached is not None:
            return cached
        path = getattr(lig, "pdbqt_path", None)
        if not path:
            self._requires_vina_cache[lig.id] = True
            return True
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            log.warning("Could not inspect %s for G0/CG0 (%s); assuming Vina-only", path, exc)
            self._requires_vina_cache[lig.id] = True
            return True
        requires = pdbqt_has_glue_atoms(text)
        self._requires_vina_cache[lig.id] = requires
        return requires

    def _engine_name_for_ligand(self, lig: PreparedLigand) -> str:
        """Engine name that must dock ``lig`` under the configured mode.

        ``flexible`` -> Vina for **every** ligand (the ring-opened poses are only
        Vina-dockable); ``auto-split`` -> Vina for macrocycles; ``rigid`` -> the
        user's primary engine.  In every mode a ligand whose PDBQT still carries
        ``G0``/``CG0`` goes to Vina.  Never derive this from
        ``mode_routes_macrocycles_to_vina`` alone: that predicate answers only the
        macrocycle question and would send a ``flexible`` run's non-macrocycles to
        the GPU engine.
        """
        return engine_for_ligand(
            self._macrocycle_mode(),
            self._ligand_is_macrocycle(lig),
            self.engine.manifest.name,
            self._ligand_requires_vina(lig),
        )

    def _vina_fallback_engine(self) -> DockEngine:
        """The Vina adapter used when a ligand is routed off the primary engine."""
        self._ensure_macrocycle_state()
        if self._vina_engine is None:
            found = get_engine("vina")
            self._vina_engine = found if found is not None else VinaEngine()
        return self._vina_engine

    def _engine_for_ligand(self, lig: PreparedLigand) -> DockEngine:
        name = self._engine_name_for_ligand(lig)
        if name == self.engine.manifest.name:
            return self.engine
        return self._vina_fallback_engine()

    def _use_native_batch(self) -> bool:
        """Native GPU batching, except in ``flexible`` mode (Vina only)."""
        return self._engine_has_native_batch() and not mode_uses_vina_only(self._macrocycle_mode())

    def _partition_by_engine(
        self, items: list[PreparedLigand]
    ) -> tuple[list[PreparedLigand], list[PreparedLigand]]:
        """Split items into (primary-engine, routed-to-Vina) lists."""
        primary: list[PreparedLigand] = []
        routed: list[PreparedLigand] = []
        for lig in items:
            if self._engine_name_for_ligand(lig) == self.engine.manifest.name:
                primary.append(lig)
            else:
                routed.append(lig)
        return primary, routed

    def _routing_audit_for(self, lig: PreparedLigand) -> dict[str, Any]:
        """Persistent per-ligand routing fields (P0b-6 hard rule 3)."""
        self._ensure_macrocycle_state()
        fields = routing_audit_fields(
            self._macrocycle_mode(),
            self._ligand_is_macrocycle(lig),
            self.engine.manifest.name,
            self._ligand_requires_vina(lig),
        )
        actual = self._routed_engine.get(lig.id)
        if actual:
            fields["routed_engine"] = actual
        return fields

    def _dock_batch_routed(
        self,
        items: list[PreparedLigand],
        work_dir: Path,
        box: Box,
        params: DockParams,
    ) -> dict[str, DockResult]:
        """Batch-dock ``items`` on the engine each one is routed to.

        ``auto-split`` keeps the primary (GPU) engine for non-macrocycles and docks
        macrocycles on Vina **separately**; ``flexible`` sends everything to Vina
        (the primary list is then empty).  A GPU batch failure propagates so the
        caller's existing salvage/worker fallback still applies.
        """
        self._ensure_macrocycle_state()
        primary, routed = self._partition_by_engine(items)
        results: dict[str, DockResult] = {}
        if primary:
            primary_tuples = [(lig.id, Path(lig.pdbqt_path)) for lig in primary]
            try:
                batch_kwargs: dict[str, Any] = {}
                if self.flex_pdbqt is not None:
                    batch_kwargs["flex_pdbqt"] = self.flex_pdbqt
                batch_res = self.engine.dock_batch(
                    self.receptor_pdbqt,
                    primary_tuples,
                    box,
                    params,
                    work_dir,
                    **batch_kwargs,
                )
            except Exception as exc:
                # A crash in the primary (GPU) batch must not take the routed
                # macrocycles down with it: they are docked by a different engine
                # and are independently runnable.  Salvage whatever the primary
                # already wrote (same semantics as the single-engine paths), then
                # continue with the routed list.  Ligands with no salvaged pose
                # stay missing and are marked dock_failed by the caller - the
                # primary failure itself is not swallowed, it is logged.
                batch_res = self._salvage_batch_results(primary_tuples, work_dir, box, params)
                log.warning(
                    "Primary batch failed (%s); salvaged %d/%d pose(s) and continuing "
                    "with %d ligand(s) routed to Vina",
                    exc,
                    len(batch_res),
                    len(primary),
                    len(routed),
                )
            for lig in primary:
                # Which engine was asked to dock it - the audit trail needs the
                # attempt even when the batch crashed before writing a pose.
                self._routed_engine[lig.id] = self.engine.manifest.name
            results.update(batch_res)
        if routed:
            engine = self._vina_fallback_engine()
            log.info(
                "P0b-6: %d ligand(s) routed to %s (macrocycle-mode=%s)",
                len(routed),
                engine.manifest.name,
                self._macrocycle_mode(),
            )
            failed_routed: list[PreparedLigand] = []
            for lig in routed:
                sub_dir = Path(work_dir) / f"dock_{lig.id}"
                sub_dir.mkdir(parents=True, exist_ok=True)
                self._routed_engine[lig.id] = engine.manifest.name
                try:
                    routed_kwargs: dict[str, Any] = {}
                    if self.flex_pdbqt is not None:
                        routed_kwargs["flex_pdbqt"] = self.flex_pdbqt
                    results[lig.id] = engine.dock(
                        self.receptor_pdbqt,
                        Path(lig.pdbqt_path),
                        box,
                        params,
                        sub_dir,
                        **routed_kwargs,
                    )
                except Exception as exc:  # one routed ligand must not kill the batch
                    log.warning("Routed docking failed for %s: %s", lig.id, exc)
                    failed_routed.append(lig)
            if failed_routed:
                # Same salvage semantics as the primary path, but the recovered
                # DockResult must carry the *routed* engine (Vina), never the GPU.
                salvaged = self._salvage_batch_results(
                    [(lig.id, Path(lig.pdbqt_path)) for lig in failed_routed],
                    Path(work_dir),
                    box,
                    params,
                    engine_name=engine.manifest.name,
                )
                for lig_id, dock_res in salvaged.items():
                    self._routed_engine[lig_id] = dock_res.engine
                    results[lig_id] = dock_res
        return results

    def _engine_has_native_batch(self) -> bool:
        """True only for engines with a *native* ``dock_batch`` implementation.

        ``BaseEngine.dock_batch`` is merely a sequential fallback that also breaks
        incremental checkpointing (a crash would discard every completed ligand of
        the chunk), so CPU engines keep using the thread pool.  Uni-Dock (GPU) and
        any adapter that really implements batching are dispatched through
        ``dock_batch`` in ``self.batch_size`` chunks (P1-4).
        """
        if not getattr(self.engine.manifest, "supports_batch_ligands", False):
            return False
        if getattr(self, "flex_pdbqt", None) is not None:
            return False
        if not hasattr(self.engine, "dock_batch"):
            return False
        instance_impl = getattr(self.engine, "__dict__", {}).get("dock_batch")
        if instance_impl is not None:
            return True
        type_impl = getattr(type(self.engine), "dock_batch", None)
        return type_impl is not None and type_impl is not BaseEngine.dock_batch

    def _restore_pose_for_ligand(
        self, lig: PreparedLigand, pose_path: Path | str | None
    ) -> tuple[Chem.Mol | None, Path | None]:
        """Loads a docked pose and restores bond orders from the ligand template.

        P0b-6: a pose carrying Meeko's ``G0``/``CG0`` pseudo atoms is rebuilt with
        Meeko's native closed-ring reconstruction (``PDBQTMolecule(skip_typing=
        True)`` + ``RDKitMolCreate``), which keeps the docked coordinates and
        closes the opened ring.  That is what removes the old 2-D fallback (which
        fabricated coplanar coordinates and produced fake internal clashes).

        The fallback is **fail-closed**: when reconstruction fails or its topology
        contradicts the ligand template, no substitute molecule is returned and the
        reason is recorded for the PoseCheck alert.  A broken *geometry* is not a
        broken topology - the 19.040 Å Virginiamycin pose still comes back
        measurable and is rejected by the P0a-4 bond-length gate.
        """
        self._ensure_macrocycle_state()
        if pose_path is None:
            return None, None
        pose_file = Path(pose_path)
        if not pose_file.is_file():
            return None, None
        try:
            pose_text = pose_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None, None

        if pdbqt_has_glue_atoms(pose_text):
            decision = decide_macrocycle_pose_restore(pose_text, lig.smiles, lig.id)
            if decision.measurable and decision.mol is not None:
                self._pose_restore_notes.pop(lig.id, None)
                self._meeko_reconstructed_ids.add(lig.id)
                log.debug(
                    "pose for %s rebuilt from G0/CG0 with Meeko (%d atoms, max bond %.2f A)",
                    lig.id,
                    decision.mol.GetNumAtoms(),
                    decision.reconstruction.max_heavy_bond,
                )
                return _mark_real_pose_coords(decision.mol, True), pose_file
            self._pose_restore_notes[lig.id] = decision.alert or (
                f"MACROCYCLE_RECONSTRUCTION_FAILED {lig.id}: 大环 pose 无法闭环重建"
            )
            log.warning(
                "Macrocycle pose for %s is unmeasurable (%s); not falling back to a "
                "2-D template depiction",
                lig.id,
                decision.reason,
            )
            return None, pose_file

        if is_macrocycle(getattr(lig, "smiles", None)):
            # P0b-6 (t24): a *closed-ring* macrocycle pose carries no ``G0``/``CG0``
            # (rigid preparation, or a GNINA output), so it used to fall through to
            # ``restore_pose_mol_with_template`` below - whose 2-D template fallback
            # rebuilt the molecule without the ring-closing bond and reported
            # ``coords_are_real=False``.  That silently *repaired* the defect the
            # gate exists to catch: the real Virginiamycin M1 break measured
            # 2.0116 Å through that path instead of its true 19.0401 Å.
            #
            # A macrocycle pose is therefore always rebuilt on the template's
            # connectivity from the engine's own coordinates (never from output
            # atom order or output bonds), matching ``analysis.export``.
            return self._restore_macrocycle_pose_from_template(lig, pose_file, pose_text)

        pose_mol = load_pose_mol(pose_file)
        restored = restore_pose_mol_with_template(
            pose_mol,
            lig.smiles,
            reference_pose_path=lig.pdbqt_path,
        )
        return restored, pose_file

    def _restore_macrocycle_pose_from_template(
        self, lig: PreparedLigand, pose_file: Path, pose_text: str
    ) -> tuple[Chem.Mol | None, Path | None]:
        """Rebuild a closed-ring macrocycle pose onto the ligand template (t24).

        Same order as ``analysis.export._build_export_pose``: parse the engine
        output, then map its coordinates onto the template's bonds.  Success
        yields a molecule whose conformer *is* the docked geometry (so the
        bond-length gate can measure a genuine 19.040 Å break); failure is
        fail-closed - ``None`` plus a specific reason for the
        ``POSECHECK_qc_unavailable`` gate - never a 2-D depiction.
        """
        pose_mol = None
        try:
            pose_mol = load_pose_mol(pose_text)
        except Exception as exc:  # pragma: no cover - defensive
            log.debug("macrocycle pose %s could not be parsed: %s", lig.id, exc)
        if pose_mol is None or pose_mol.GetNumConformers() == 0:
            self._pose_restore_notes[lig.id] = (
                f"MACROCYCLE_TOPOLOGY_MISMATCH {lig.id}: 大环闭环输出无法解析为 3D 分子，"
                "不得回退 2D 模板坐标"
            )
            log.warning(
                "Macrocycle pose for %s is unparseable; refusing the 2-D template fallback",
                lig.id,
            )
            return None, pose_file

        try:
            mapping = restore_with_template_connectivity(pose_mol, lig.smiles, lig.pdbqt_path)
        except Exception as exc:  # pragma: no cover - defensive
            mapping = None
            reason = f"unexpected error: {exc}"
        else:
            reason = mapping.reason
        if mapping is not None and mapping.ok and mapping.mol is not None:
            self._pose_restore_notes.pop(lig.id, None)
            log.debug(
                "macrocycle pose for %s restored onto the template (%s mapping, max bond %.2f A)",
                lig.id,
                mapping.method,
                mapping.max_bond_length,
            )
            return _mark_real_pose_coords(mapping.mol, True), pose_file

        # Distinguish "the template geometry itself is unusable" (the caller's
        # input problem) from "this pose does not match the template" (the
        # engine's output problem).  Both are unmeasurable, but the audit trail
        # should say which.
        if reason in (TEMPLATE_MAP_NO_GEOMETRY, TEMPLATE_MAP_ATOM_COUNT, TEMPLATE_MAP_NOT_UNIQUE):
            detail = f"模板拓扑映射失败（{reason}）"
        else:
            detail = f"模板映射失败（{reason or 'unknown error'}）"
        self._pose_restore_notes[lig.id] = (
            f"MACROCYCLE_TOPOLOGY_MISMATCH {lig.id}: {detail}；"
            "大环闭环姿态坐标不可用于几何判定，不得回退 2D 模板坐标"
        )
        log.warning(
            "Macrocycle pose for %s could not be mapped onto the template (%s); "
            "failing closed instead of falling back to a 2-D depiction",
            lig.id,
            reason,
        )
        return None, pose_file

    def _pose_geometry_qc(
        self,
        ligand_id: str,
        pose_mol: Chem.Mol | None,
        work_dir: Path | str | None,
    ) -> tuple[bool, list[str]]:
        """Exports the pose to SDF and runs the real ``check_pose`` QC (P1-5).

        Returns ``(posebusters_ok, alerts)``.  Failures never abort the run: the
        reason is surfaced through the candidate ``Alerts`` column instead of the
        previous hard-coded "always pass" verdict.

        An unreadable pose / a crashed ``check_pose`` is *not* a pass: it returns
        ``False`` with a ``POSECHECK_qc_unavailable`` alert, and
        :meth:`_posecheck_gate_blocks` turns that into a rejection under
        ``posecheck_gate="error"`` (fail closed - "could not check" must never
        silently release a pose the bond-length gate never saw).  ``"warn"`` keeps
        the candidate and only logs, which is the documented degradation.
        """
        self._ensure_macrocycle_state()
        if pose_mol is None:
            # Fail closed: a pose that could not be restored (missing file, parse
            # failure, template mismatch) was never measured, so "error" must not
            # release it.  The alert is a qc_unavailable marker, not a bond_length
            # finding - the caller gates it identically (task t17).
            log.warning("Pose geometry QC unavailable for %s: no usable pose molecule", ligand_id)
            # P0b-6: name the actual reason (reconstruction failed / topology
            # mismatch) instead of a generic "no pose molecule", so the
            # eliminated_by detail explains itself.
            reason = self._pose_restore_notes.pop(ligand_id, None) or (
                "姿态分子不可用（还原失败或缺少姿态文件）"
            )
            return False, [self._pose_qc_unavailable_alert(reason)]
        if pose_mol.GetNumConformers() == 0:
            log.warning("Pose geometry QC unavailable for %s: pose has no 3D conformer", ligand_id)
            return False, [self._pose_qc_unavailable_alert("姿态分子没有 3D 构象")]
        try:
            base_dir = Path(work_dir) if work_dir is not None else self.out_dir
        except (TypeError, ValueError):
            base_dir = self.out_dir
        pose_sdf = base_dir / f"pose_{ligand_id}.sdf"
        try:
            pose_sdf.parent.mkdir(parents=True, exist_ok=True)
            pose_sdf.write_text(Chem.MolToMolBlock(pose_mol), encoding="utf-8")
        except Exception as exc:  # QC unavailable: reported, and gated by the caller
            log.warning("Could not export pose SDF for %s: %s", ligand_id, exc)
            return False, [self._pose_qc_unavailable_alert(f"无法写出姿态 SDF: {exc}")]
        try:
            pose_chk = check_pose(
                pose_sdf,
                box=self.config.box,
                protein_pdb=getattr(self, "protein_pdb", None),
            )
        except Exception as exc:  # QC unavailable: reported, and gated by the caller
            log.warning("check_pose failed for %s: %s", ligand_id, exc)
            return False, [self._pose_qc_unavailable_alert(f"check_pose 执行失败: {exc}")]
        if pose_chk.ok:
            return True, []
        alerts = [f"POSECHECK_{issue.rule}: {issue.message}" for issue in pose_chk.issues]
        if self._alerts_have_bond_length_issue(alerts):
            # PoseBusters reports "bond_lengths failed" without the offending pair;
            # re-run the builtin rule (same 1.9 Å ceiling) to name the atoms and the
            # measured distance, so the rejection explains itself (P0a-4 acceptance:
            # "19.05 Å 断键 ... 写明原因").
            alerts.extend(self._builtin_bond_length_details(pose_sdf))
        return False, alerts

    def _builtin_bond_length_details(self, pose_sdf: Path) -> list[str]:
        """The builtin bond-length findings for one pose (atoms + distance)."""
        try:
            builtin = check_pose(pose_sdf, use_posebusters=False)
        except Exception as exc:  # 降级兜底 - the PoseBusters verdict still stands
            log.warning("Builtin bond-length detail check failed for %s: %s", pose_sdf, exc)
            return []
        details: list[str] = []
        for issue in builtin.issues:
            if "bond_length" not in str(issue.rule).lower():
                continue
            alert = f"POSECHECK_{issue.rule}: {issue.message}"
            if alert not in details:
                details.append(alert)
        return details

    def _pose_qc_unavailable_alert(self, reason: str) -> str:
        """Alert for "the pose check could not run" - never silently a pass.

        Kept as its own rule (not ``bond_length``): the pose was not measured, and
        calling it a bond-length finding would misreport the reason.  The gate
        treats it as blocking under ``error`` and as a warning under ``warn``.
        """
        return f"{self.POSECHECK_UNAVAILABLE_PREFIX}: 姿态几何检查不可用 ({reason})"

    # ------------------------------------------------------------------
    # P1-11 Tier-3 PLIP pass
    # ------------------------------------------------------------------
    def _plip_tier3_enabled(self) -> bool:
        """Whether this run should attempt the Tier-3 PLIP pass at all."""
        return bool(getattr(self.config, "enable_plip_tier3", False))

    def _analyse_tier3_interactions(
        self,
        ligand_id: str,
        pose_mol: Chem.Mol | None,
        run_dir: Path | str | None,
    ) -> Any | None:
        """Run the isolated PLIP analysis for one Tier-3 candidate pose.

        ``pose_mol`` is the *restored* docked conformer (bond orders from the
        ligand template, docked 3D coordinates) - the same molecule the pose gate
        measured.  It is exported to ``<run_dir>/plip/pose_<id>.sdf`` so PLIP
        reads a real SDF rather than the engine's PDBQT (whose AutoDock atom
        types are not PDB elements).

        Returns a :class:`dockstudio.models.PoseAnalysis` (PLIP or, on failure,
        builtin) or ``None`` when the analysis could not run at all.  This helper
        never raises - one broken PLIP install must not cost the run its Tier-3
        table; the caller turns ``None``/``source != "plip"`` into an explicit
        ``PLIP_UNAVAILABLE`` alert.

        The PLIP pass reuses ``analysis.interactions.analyze_pose``, which on
        Linux runs ``plip_worker.py`` in an isolated subprocess (the RDKit /
        OpenBabel ABI conflict makes an in-process import unsafe there).  That is
        the same code path ``/dock`` uses, so a delivered screening table and a
        single-pose inspection cannot disagree about what PLIP reported.
        """
        if not self._plip_tier3_enabled():
            return None
        if pose_mol is None or pose_mol.GetNumConformers() == 0:
            return None
        if not plip_available():
            log.warning("Tier 3: PLIP requested but unavailable for %s", ligand_id)
            return None
        # PLIP reads a *protein PDB*, not a PDBQT: AutoDock atom types are not PDB
        # elements and PLIP aborts (SystemExit) on such a file.  Without a protein
        # PDB the pass is honestly unavailable rather than a crash.
        protein = self.protein_pdb
        if protein is None or not Path(protein).is_file():
            log.warning("Tier 3: no protein PDB for PLIP analysis of %s", ligand_id)
            return None
        base_dir = Path(run_dir) if run_dir is not None else self.out_dir
        work_dir = base_dir / "plip"
        pose_sdf = work_dir / f"pose_{ligand_id}.sdf"
        try:
            work_dir.mkdir(parents=True, exist_ok=True)
            pose_sdf.write_text(Chem.MolToMolBlock(pose_mol), encoding="utf-8")
        except Exception as exc:  # 降级兜底 - reportable, never fatal
            log.warning("Tier 3: could not export pose for PLIP (%s): %s", ligand_id, exc)
            return None
        try:
            return analyze_pose_interactions_only(Path(protein), pose_sdf, work_dir, use_plip=True)
        except KeyboardInterrupt:  # pragma: no cover - never swallow a user abort
            raise
        except BaseException as exc:  # 降级兜底 - PLIP calls sys.exit() on bad input
            log.warning("Tier 3: PLIP analysis failed for %s: %s", ligand_id, exc)
            return None

    # ------------------------------------------------------------------
    # PoseCheck bond-length gate (P0a-4, plan v2 §三)
    # ------------------------------------------------------------------

    #: ``Alerts`` prefix of a PoseCheck issue; the rule name follows it.
    POSECHECK_ALERT_PREFIX = "POSECHECK_"
    #: ``eliminated_by`` value written for a bond-length gate rejection.
    POSECHECK_ELIMINATED_BY = "posecheck_bond_length"
    #: Alert rule written when the pose check itself could not run (unreadable
    #: pose, crashed ``check_pose``).  Under ``gate="error"`` this blocks: a pose
    #: the gate never measured must not be released as "passed".
    POSECHECK_UNAVAILABLE_PREFIX = "POSECHECK_qc_unavailable"
    #: ``eliminated_by`` value for a fail-closed "pose could not be measured"
    #: rejection (kept distinct from a measured bond-length failure; t17).
    POSECHECK_UNAVAILABLE_ELIMINATED_BY = "posecheck_unavailable"

    @staticmethod
    def _alerts_with_bond_length_issue(alerts: list[str]) -> list[str]:
        """Every bond-length PoseCheck alert (order preserved).

        Only this *class* of PoseCheck issue is ever a gate.  The rule name is
        matched case-insensitively on ``bond_length`` so it covers the builtin
        ``bond_length`` rule and PoseBusters' ``bond_lengths`` /
        ``mol-bond_lengths-*`` columns alike; every other rule (clash,
        out_of_box, ``mol-inchi_...``, ...) stays an ``Alerts``-only warning.
        """
        found: list[str] = []
        for alert in alerts or []:
            if not isinstance(alert, str):
                continue
            if not alert.startswith(ScreeningRunner.POSECHECK_ALERT_PREFIX):
                continue
            rule = alert[len(ScreeningRunner.POSECHECK_ALERT_PREFIX) :].split(":", 1)[0]
            if "bond_length" in rule.lower():
                found.append(alert)
        return found

    @staticmethod
    def _alerts_have_bond_length_issue(alerts: list[str]) -> str | None:
        """The first bond-length PoseCheck alert, or ``None``."""
        found = ScreeningRunner._alerts_with_bond_length_issue(alerts)
        return found[0] if found else None

    def _posecheck_gate_blocks(self, alerts: list[str]) -> str | None:
        """Gate decision for one candidate: the blocking alert, or ``None``.

        ``posecheck_gate="error"`` (default) blocks a candidate whose pose
        carries a bond-length issue - the "Virginiamycin M1 19.05 Å broken bond"
        failure mode must never reach Tier 3, the final table or an MD export.
        It also blocks when the pose check itself could not run
        (``POSECHECK_qc_unavailable``): "could not check" is not "passed".
        ``"warn"`` restores the previous behaviour (alert only).  An unknown
        value is treated as the strict default: a gate must fail closed.
        """
        gate = str(getattr(self.config, "posecheck_gate", "error") or "error").lower()
        warn = gate == "warn"
        if gate not in ("error", "warn"):
            log.warning("Unknown posecheck_gate=%r; treating as 'error'", gate)
        for alert in alerts or []:
            if isinstance(alert, str) and alert.startswith(self.POSECHECK_UNAVAILABLE_PREFIX):
                return None if warn else alert
        bond_alerts = self._alerts_with_bond_length_issue(alerts)
        if not bond_alerts:
            return None
        if warn:
            return None
        # Join every finding: the PoseBusters verdict plus the builtin detail that
        # names the atom pair and the measured distance.
        return " | ".join(bond_alerts)

    def _gate_resumed_candidate(
        self, lig: PreparedLigand, candidate: ScreeningCandidateRow
    ) -> str | None:
        """Re-run the pose gate for a candidate restored from the checkpoint (P0a-4).

        Resume used to trust the stored row: ``_run_tier3`` appended it without
        re-checking the pose, so a broken-bond candidate produced before the gate
        existed (or under ``--posecheck-gate warn``) slipped into the final table
        on ``--resume``.  The pose is reloaded from ``best_pose_path`` and passed
        through the *same* ``_pose_geometry_qc`` + ``_posecheck_gate_blocks`` pair;
        under ``warn`` the alerts are attached to the row and it is kept.

        A candidate whose pose file is gone is *not* waved through: the same
        fail-closed rule applies (``_pose_geometry_qc`` returns a
        ``POSECHECK_qc_unavailable`` alert for an unrestorable pose), so under
        ``error`` it is recorded as eliminated and stays out of the final table,
        while ``warn`` keeps it with the alert attached (task t17).
        """
        pose_mol, pose_file = self._restore_pose_for_ligand(lig, candidate.best_pose_path)
        if pose_mol is None:
            log.warning(
                "Tier 3 resume: no usable pose for %s (%s); gating as qc_unavailable",
                candidate.ligand_id,
                candidate.best_pose_path,
            )
        work_dir = pose_file.parent if pose_file is not None else self.out_dir
        _, qc_alerts = self._pose_geometry_qc(candidate.ligand_id, pose_mol, work_dir)
        for alert in qc_alerts:
            if alert not in candidate.alerts:
                candidate.alerts.append(alert)
        return self._posecheck_gate_blocks(qc_alerts)

    def _record_posecheck_gated(
        self,
        ligand_id: str,
        blocking_alert: str,
        tier: int,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """Audit a PoseCheck gate rejection.

        The ligand is counted in ``n_posecheck_gated`` (inside
        ``n_funnel_filtered``) and written to the ``eliminated.jsonl`` ledger
        through the shared :meth:`_record_eliminated` helper (P0a-3), so the gate
        and the funnel share one ledger and one vocabulary.

        ``eliminated_by`` distinguishes the two rejection classes: a measured
        bond-length failure (``posecheck_bond_length``) versus a pose the gate
        could not measure at all (``posecheck_unavailable``).  Both are fail-closed
        rejections under ``error``; only the audit reason differs.
        """
        lig_id = str(ligand_id)
        already = lig_id in self._posecheck_gated_ids
        self._posecheck_gated_ids.add(lig_id)
        unavailable = str(blocking_alert).startswith(self.POSECHECK_UNAVAILABLE_PREFIX)
        eliminated_by = (
            self.POSECHECK_UNAVAILABLE_ELIMINATED_BY
            if unavailable
            else self.POSECHECK_ELIMINATED_BY
        )
        log.warning(
            "PoseCheck gate removed %s (tier %s, %s): %s",
            lig_id,
            tier,
            eliminated_by,
            blocking_alert,
        )
        if not already:
            self._record_eliminated(
                lig_id,
                eliminated_by,
                {"alert": blocking_alert, **(detail or {})},
                tier=tier,
            )

    def _emit_progress(
        self,
        tier: int,
        stage_name: str,
        current: int,
        total: int,
        current_ligand_id: str,
        start_time: float,
        message: str = "",
    ) -> None:
        elapsed = max(0.001, time.time() - start_time)
        speed = round(current / elapsed, 2)
        rem = max(0, total - current)
        eta = round(rem / max(0.001, current / elapsed), 1)
        telemetry = getattr(self, "_telemetry", None)
        if telemetry is not None:
            try:
                telemetry.on_progress(
                    tier=tier,
                    stage_name=stage_name,
                    current=current,
                    total=total,
                    current_ligand_id=current_ligand_id,
                    speed_mol_per_sec=speed,
                    eta_seconds=eta,
                    dock_failed_count=len(getattr(self, "_dock_failed_ids", ())),
                    eliminated_by=getattr(self, "_eliminated_by", None),
                    cancel_callback=self.cancel,
                )
            except Exception:
                pass
        if self.callback is None:
            return
        event = ScreeningProgressEvent(
            tier=tier,
            stage_name=stage_name,
            current=current,
            total=total,
            current_ligand_id=current_ligand_id,
            speed_mol_per_sec=speed,
            eta_seconds=eta,
            message=message,
        )
        try:
            self.callback(event)
        except Exception:
            pass

    def run(self, resume: bool | None = None) -> ScreeningFunnelReport:
        """Executes the screening workflow (hierarchical 3-tier or direct single-tier)."""
        if resume is not None:
            self.resume = resume
        self._cancel_requested = False
        self._hard_abort = None
        self._aborted_ids.clear()
        self._tier_truncated = {1: set(), 2: set(), 3: set()}
        self._tier_failed = {1: 0, 2: 0, 3: 0}
        self._posecheck_gated_ids.clear()
        self._eliminated_by.clear()

        # P0a-2: ``--no-report-all`` means "do not produce this artefact", so a
        # reused --out directory must not keep a previous run's table.  Removing the
        # stale file here (before any docking) is what makes the flag a real export
        # switch instead of a write-then-delete on this run's own product.
        if not bool(getattr(self.config, "report_all", True)):
            stale_full = self.out_dir / "full_library_scores.csv"
            try:
                stale_full.unlink(missing_ok=True)
            except OSError as exc:
                log.warning("Could not remove stale %s: %s", stale_full, exc)

        log.info(
            "Starting screening run in %s (engine=%s, resume=%s, tiered=%s)",
            self.out_dir,
            self.engine.manifest.name,
            self.resume,
            self.config.enable_tiered_funnel,
        )
        # P0b-6: state the routing policy up front, including "routing is not
        # downstream usability" for auto-split/flexible - the plan requires that
        # distinction to be visible rather than implied.
        log.info("P0b-6 %s", routing_explanation(self._macrocycle_mode()))

        # Baseline loss accounting from prepared library if available
        if self.prepared_lib is not None:
            n_raw = self.prepared_lib.n_raw
            n_desalt = self.prepared_lib.n_desalt_fail
            n_dedup = self.prepared_lib.n_dedup
            n_chiral = self.prepared_lib.n_chiral_fail
            n_prep = self.prepared_lib.n_prep_fail
            n_ready = self.prepared_lib.n_ready
        else:
            n_ready = len(self.ligand_dict)
            n_raw = n_ready
            n_desalt = 0
            n_dedup = 0
            n_chiral = 0
            n_prep = 0

        # Load completed checkpoint states if resuming
        checkpoint_state = (
            self.checkpoint.load_completed()
            if self.resume
            else CheckpointState({1: {}, 2: {}, 3: {}}, {})
        )

        # P0a-3 / t17: the elimination ledger is append-only across resumes.  The
        # checkpoint only carries scores, so without re-reading ``eliminated.jsonl``
        # every earlier elimination would vanish from the chemotype retention table
        # on a resumed run.  First reason wins (same rule as the in-memory ledger);
        # the records stay out of ``checkpoint_state.by_id`` on purpose.
        if self.resume:
            try:
                prior_eliminated = self.checkpoint.load_eliminated()
            except Exception as exc:  # 降级兜底 - the ledger must never break a run
                log.warning("Could not read eliminated.jsonl on resume: %s", exc)
                prior_eliminated = {}
            for lig_id, reason in prior_eliminated.items():
                self._eliminated_by.setdefault(lig_id, reason)
            if prior_eliminated:
                log.info(
                    "Resume: restored %d elimination record(s) from eliminated.jsonl",
                    len(prior_eliminated),
                )

        from ..analysis.telemetry import LiveTelemetryTracker

        self._telemetry = LiveTelemetryTracker(
            self.out_dir,
            total_pool=len(self.ligand_dict),
            engine_name=self.engine.manifest.name,
            event_sink=getattr(self, "_event_sink", None),
            fail_fast_on_anomaly=bool(getattr(self, "_fail_fast_on_anomaly", False)),
            anomaly_min_samples=int(getattr(self, "_anomaly_min_samples", 50)),
            anomaly_max_fail_rate=float(getattr(self, "_anomaly_max_fail_rate", 0.50)),
        )
        self._telemetry.on_run_started(
            {
                "resume": bool(self.resume),
                "tiered": bool(self.config.enable_tiered_funnel),
                "macrocycle_mode": self._macrocycle_mode(),
            }
        )

        # Branch: Single-tier standard docking
        if not self.config.enable_tiered_funnel:
            return self._run_single_tier(
                n_raw, n_desalt, n_dedup, n_chiral, n_prep, n_ready, checkpoint_state
            )

        # -------------------------------------------------------------------
        # TIER 1: HTVS Fast Docking & SILE Cutoff
        # -------------------------------------------------------------------
        tier1_candidates = self._run_tier1(checkpoint_state.get(1, {}))
        self.tier1_passed_ids = [r["ligand"].id for r in tier1_candidates]
        n_tier1_in = len(self.ligand_dict)
        n_tier1_out = len(tier1_candidates)
        if getattr(self, "_telemetry", None) is not None:
            self._telemetry.on_tier_completed(
                tier=1,
                n_in=n_tier1_in,
                n_out=n_tier1_out,
                dock_failed_count=len(self._dock_failed_ids),
                eliminated_by=self._eliminated_by,
            )

        if not tier1_candidates or self._cancel_requested:
            # A cancel here also truncates tier 2: these survivors were selected but
            # never evaluated.  Record it so the funnel cannot claim they were
            # "filtered" (T12-F2).
            self._record_tier_truncation(2, self.tier1_passed_ids, set())
            return self._finalize_report(
                n_raw,
                n_desalt,
                n_dedup,
                n_chiral,
                n_prep,
                n_ready,
                n_tier1_in,
                n_tier1_out,
                0,
                0,
                0,
                0,
                [],
            )

        # -------------------------------------------------------------------
        # TIER 2: SP Balanced Multi-Seed Convergence
        # -------------------------------------------------------------------
        tier2_candidates = self._run_tier2(tier1_candidates, checkpoint_state.get(2, {}))
        self.tier2_passed_ids = [r["ligand"].id for r in tier2_candidates]
        n_tier2_in = n_tier1_out
        n_tier2_out = len(tier2_candidates)
        if getattr(self, "_telemetry", None) is not None:
            self._telemetry.on_tier_completed(
                tier=2,
                n_in=n_tier2_in,
                n_out=n_tier2_out,
                dock_failed_count=len(self._dock_failed_ids),
                eliminated_by=self._eliminated_by,
            )

        if not tier2_candidates or self._cancel_requested:
            self._record_tier_truncation(3, self.tier2_passed_ids, set())
            return self._finalize_report(
                n_raw,
                n_desalt,
                n_dedup,
                n_chiral,
                n_prep,
                n_ready,
                n_tier1_in,
                n_tier1_out,
                n_tier2_in,
                n_tier2_out,
                0,
                0,
                [],
            )

        # -------------------------------------------------------------------
        # TIER 3: XP Rescoring, ECR Consensus & Butina Clustering
        # -------------------------------------------------------------------
        final_candidates = self._run_tier3(tier2_candidates, checkpoint_state.get(3, {}))
        n_tier3_in = n_tier2_out
        n_tier3_out = len(final_candidates)

        return self._finalize_report(
            n_raw,
            n_desalt,
            n_dedup,
            n_chiral,
            n_prep,
            n_ready,
            n_tier1_in,
            n_tier1_out,
            n_tier2_in,
            n_tier2_out,
            n_tier3_in,
            n_tier3_out,
            final_candidates,
        )

    # -----------------------------------------------------------------------
    # Execution Helpers
    # -----------------------------------------------------------------------

    def _init_flex_receptor(self) -> None:
        """Prepare a flexible-residue PDBQT variant when ``config.flex_residues`` is set."""
        raw_specs = list(getattr(self.config, "flex_residues", None) or [])
        if not raw_specs or self.flex_pdbqt is not None:
            return
        parsed_specs = parse_flex_residues(raw_specs)
        if not parsed_specs:
            return

        candidate_protein = self.receptor_pdbqt.parent / "receptor_protein.pdb"
        source_pdb: Path | None = None
        if candidate_protein.is_file():
            source_pdb = candidate_protein
        elif self.protein_pdb is not None and self.protein_pdb.is_file():
            source_pdb = self.protein_pdb
        else:
            raise ValueError(
                "启用 --flex-residues 需要蛋白 PDB (receptor_protein.pdb 或 --protein-pdb)；"
                f"当前受体目录缺少: {candidate_protein}"
            )

        base_dir = source_pdb.parent
        orig_pdb = base_dir / "original.pdb"
        if not candidate_protein.is_file() or not orig_pdb.is_file():
            staged = self.out_dir / "_flex_base"
            staged.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_pdb, staged / "original.pdb")
            shutil.copy2(source_pdb, staged / "receptor_protein.pdb")
            base_dir = staged

        text = (base_dir / "receptor_protein.pdb").read_text(encoding="utf-8", errors="replace")
        chains = sorted(
            {
                (line[21:22].strip() or "_")
                for line in text.splitlines()
                if line.startswith("ATOM  ") and len(line) >= 22
            }
        )
        base_rec = PreparedReceptor(
            id="screen_base",
            pdbqt_path=str(self.receptor_pdbqt),
            original_path=str(base_dir / "original.pdb"),
            chains=chains or ["A"],
        )
        from ..prep.receptor import prepare_flex_variant

        variant = prepare_flex_variant(base_rec, parsed_specs, self.out_dir / "_flex_variant")
        self.receptor_pdbqt = Path(variant.pdbqt_path)
        self.flex_pdbqt = Path(variant.flex_pdbqt_path) if variant.flex_pdbqt_path else None
        log.info(
            "Prepared flexible receptor variant %s for residues=%s",
            variant.id,
            ",".join(parsed_specs),
        )

    def _dock_single_safe(
        self,
        lig: PreparedLigand,
        box: Box,
        params: DockParams,
        work_dir: Path,
    ) -> DockResult:
        """Safely invokes engine.dock() catching all exceptions without crashing."""
        lig_path = Path(lig.pdbqt_path)
        if not lig_path.is_file():
            return DockResult(
                engine=self.engine.manifest.name,
                engine_version="unknown",
                params=params,
                box=box,
                poses=[],
                log=f"Ligand file not found: {lig_path}",
                run_dir=str(work_dir),
            )
        self._ensure_macrocycle_state()
        engine = self._engine_for_ligand(lig)
        self._routed_engine[lig.id] = engine.manifest.name
        try:
            dock_kwargs: dict[str, Any] = {}
            if self.flex_pdbqt is not None:
                dock_kwargs["flex_pdbqt"] = self.flex_pdbqt
            return engine.dock(
                self.receptor_pdbqt,
                lig_path,
                box,
                params,
                work_dir,
                **dock_kwargs,
            )
        except Exception as exc:
            return DockResult(
                engine=engine.manifest.name,
                engine_version="unknown",
                params=params,
                box=box,
                poses=[],
                log=f"Docking error: {exc}",
                run_dir=str(work_dir),
            )

    @staticmethod
    def _count_heavy_atoms_in_pdbqt(pdbqt_path: str | None) -> int:
        """Counts non-hydrogen atoms in a prepared ligand PDBQT (AutoDock-type aware)."""
        if not pdbqt_path:
            return 0
        path = Path(pdbqt_path)
        if not path.is_file():
            return 0
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return 0
        count = 0
        for line in text.splitlines():
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            ad_type = _record_autodock_type(line).upper()
            element = _AUTODOCK_TYPE_TO_ELEMENT.get(ad_type, "") or _element_from_atom_name(
                line[12:16]
            )
            if not element:
                count += 1
                continue
            if element.upper() == "H":
                continue
            count += 1
        return count

    def _ecr_weights(self) -> dict[str, float]:
        """Configured ECR metric weights (P1-10 / P1.5 §9.2.3), normalised.

        Empty/absent -> profile preset (``default`` reproduces P0). Read through
        ``getattr`` so a runner built by focused tests (``object.__new__`` with a
        partial config) still ranks instead of raising.
        """
        raw = getattr(self.config, "ecr_weights", None)
        if isinstance(raw, dict) and not raw:
            raw = None
        profile = getattr(self.config, "ecr_profile", "default")
        _, weights = resolve_ecr_profile_weights(profile, raw, log=log)
        return weights

    def _ecr_sigma(self, n_candidates: int) -> float:
        """Configured ECR decay scale (P1-10), defaulting to the P0 0.05·N rule."""
        sigma_r = getattr(self.config, "ecr_sigma", None)
        fraction = getattr(self.config, "ecr_sigma_fraction", None)
        return resolve_ecr_sigma(sigma_r, n_candidates, fraction)

    def _apply_ecr(self, candidates: list[ScreeningCandidateRow]) -> list[ScreeningCandidateRow]:
        """Run ECR with the run's configured weights and decay scale (P1-10)."""
        return compute_exponential_consensus_ranking(
            candidates,
            weights=self._ecr_weights(),
            sigma_r=self._ecr_sigma(len(candidates)),
        )

    def _sile_exponent(self) -> float:
        """Configured SILE size-correction exponent (P1-9, default 0.3).

        Read through ``getattr`` because focused tests build a runner with
        ``object.__new__`` and a config that predates the field; a missing value
        must fall back to the historical 0.3, never to 0.
        """
        try:
            return float(getattr(self.config, "sile_exponent", 0.3))
        except (AttributeError, TypeError, ValueError):
            return 0.3

    def _ligand_efficiencies(
        self,
        affinity: float,
        n_heavy: int,
        clogp: float | None,
    ) -> dict[str, float | None]:
        """``compute_ligand_efficiencies`` with the run's configured SILE exponent."""
        return compute_ligand_efficiencies(
            affinity, n_heavy, clogp, sile_exponent=self._sile_exponent()
        )

    def _get_heavy_atom_count(self, lig: PreparedLigand) -> int:
        """Real heavy-atom count: QC profile -> SMILES -> prepared PDBQT.

        Never returns the historical blind constant ``20`` that silently corrupted
        every SILE/LE ranking for ligands without an in-memory QC profile (P1-6.3).
        """
        if lig.qc_profile and lig.qc_profile.heavy_atoms > 0:
            return lig.qc_profile.heavy_atoms
        if lig.smiles:
            try:
                mol = Chem.MolFromSmiles(lig.smiles)
            except Exception:
                mol = None
            if mol is not None and mol.GetNumAtoms() > 0:
                return mol.GetNumHeavyAtoms()
        counted = self._count_heavy_atoms_in_pdbqt(lig.pdbqt_path)
        return counted if counted > 0 else 1

    def _conf_text(self, *, box: Box, seed_val: int, workers_val: int) -> str:
        """``conf.txt`` content (P0b-6 adds the run-level routing audit line).

        ``macrocycle_mode`` is written here so a delivered run states which
        routing policy produced it.  ``/verify``'s parser is lenient - it
        collects every ``key = value`` pair and reads only known keys with
        defaults - so the extra line stays backward compatible.

        P1-9 adds the strain tiering policy for the same reason: "which line
        rejected this molecule" must be answerable from the delivered run, not
        from whichever config happened to be in memory.  ``veto``/``penalty`` and
        the cap are written as plain scalars; the per-chemotype overrides use a
        comma list so the line stays one ``key = value`` pair.
        """
        overrides = ",".join(
            f"{name}={value:g}"
            for name, value in sorted(self.config.strain_thresholds_by_chemotype.items())
        )
        return (
            f"center_x = {box.center[0]:.3f}\n"
            f"center_y = {box.center[1]:.3f}\n"
            f"center_z = {box.center[2]:.3f}\n"
            f"size_x = {box.size[0]:.3f}\n"
            f"size_y = {box.size[1]:.3f}\n"
            f"size_z = {box.size[2]:.3f}\n"
            f"seed = {seed_val}\n"
            f"exhaustiveness = 8\n"
            f"num_modes = 9\n"
            f"energy_range = 3.0\n"
            f"cpu = {workers_val}\n"
            f"scoring = vina\n"
            # P1-10: ``exhaustiveness`` above is the Tier-3 delivery parameter
            # (what /verify T2 re-docks with), so it must stay 8.  The cheap
            # Tier-1 pass has its own depth and is recorded here explicitly -
            # otherwise a delivered run could not say how deep its own first
            # filter was, and two runs with different funnel precision would look
            # identical in the audit trail.
            f"tier1_exhaustiveness = {self._tier1_exhaustiveness()}\n"
            f"macrocycle_mode = {self._macrocycle_mode()}\n"
            f"strain_mode = {self.config.strain_mode}\n"
            f"max_strain_kcal = {self.config.max_strain_kcal:g}\n"
            f"strain_hard_cap_kcal = {float(self.config.strain_hard_cap_kcal or 0.0):g}\n"
            f"strain_thresholds_by_chemotype = {overrides}\n"
            # P1-11: the anchor semantics and the PLIP pass are part of what makes
            # two delivered runs comparable - an empty PLIP_* column must be
            # explainable from the package itself.
            f"anchor_mode = {getattr(self.config, 'anchor_mode', 'contact')}\n"
            f"anchor_typed = {','.join(getattr(self.config, 'anchor_typed', None) or [])}\n"
            f"anchor_motifs = {';'.join(getattr(self.config, 'anchor_motifs', None) or [])}\n"
            f"strain_solvent = {getattr(self.config, 'strain_solvent', 'obc2')}\n"
            f"ecr_profile = {getattr(self.config, 'ecr_profile', 'default')}\n"
            f"ecr_weights = {json.dumps(self._ecr_weights(), sort_keys=True)}\n"
            f"tcm_track = {getattr(self.config, 'tcm_track', 'dual')}\n"
            f"tcm_track_quota = {float(getattr(self.config, 'tcm_track_quota', 0.0) or 0.0):g}\n"
            f"enable_plip_tier3 = {1 if getattr(self.config, 'enable_plip_tier3', False) else 0}\n"
            f"plip_tier3_top_n = {int(getattr(self.config, 'plip_tier3_top_n', 0) or 0)}\n"
            f"gpu_id = {getattr(self.config, 'gpu_id', None) or ''}\n"
            f"flex_residues = {','.join(getattr(self.config, 'flex_residues', None) or [])}\n"
            f"tier2_seeds = {','.join(str(s) for s in (getattr(self.config, 'tier2_seeds', None) or [seed_val]))}\n"
            f"max_sigma_dg = {float(getattr(self.config, 'max_sigma_dG', 0.35)):g}\n"
            f"scratch_policy = {self._scratch_policy()}\n"
            + (
                "flex_pdbqt = flex.pdbqt\n"
                if (
                    getattr(self, "flex_pdbqt", None) is not None
                    and Path(self.flex_pdbqt).is_file()
                )
                else ""
            )
        )

    def _finalize_report(
        self,
        n_raw: int,
        n_desalt: int,
        n_dedup: int,
        n_chiral: int,
        n_prep: int,
        n_ready: int,
        n_t1_in: int,
        n_t1_out: int,
        n_t2_in: int,
        n_t2_out: int,
        n_t3_in: int,
        n_t3_out: int,
        candidates: list[ScreeningCandidateRow],
    ) -> ScreeningFunnelReport:
        """Exports funnel.csv, screening_results.csv, conf.txt, receptor.pdbqt,
        and poses/ directory, ensuring strict /verify T1~T5 compliance."""
        # Last line of defence: a captured hard abort must never be turned into
        # a report that looks like a normal (if short) completed run.
        self._raise_pending_abort()
        n_docked_success = len(candidates)
        # Funnel mass-conservation (report P1-6.1): aglycone derivatives actually
        # added to the docking pool, genuinely failed docks and funnel threshold
        # rejections are three *distinct* quantities - never a single fudge factor.
        n_aglycone_generated = max(0, len(self.ligand_dict) - n_ready)
        n_dock_failed = len(self._dock_failed_ids)
        n_docking_pool = n_ready + n_aglycone_generated
        # Molecules the run never got to (hard abort tore it down, or the caller
        # asked us to stop), plus molecules that *entered* a tier but never left
        # it because a cooperative cancel cut that tier short.  Neither is
        # "filtered by a threshold": laundering them into n_funnel_filtered is
        # exactly how a truncated run closed the T5 identity and looked complete
        # (T12-F2).  Attribution is explicit per tier - no residual guessing,
        # because a residual would relabel legitimate tier-3 QC rejections as
        # "aborted" and make a complete run look cancelled.
        truncated_ids: set[str] = set()
        for ids in self._tier_truncated.values():
            truncated_ids.update(ids)
        abandoned_ids = list(
            dict.fromkeys(list(self._abandoned_ligand_ids()) + sorted(truncated_ids))
        )
        self._aborted_ids.update(abandoned_ids)
        n_abandoned = len(abandoned_ids)
        # P0a-4: candidates the bond-length gate removed from the final table.  They
        # are a funnel elimination (QC rejection, not a docking failure) and are
        # therefore *inside* n_funnel_filtered in both modes, so the mass balance
        # still closes; n_posecheck_gated is only the audit sub-count.
        n_posecheck_gated = len(self._posecheck_gated_ids)
        # P0a-5: Stage-2 watchdog kills are a preparation loss bucket of their own.
        n_prep_timeout = int(getattr(self.prepared_lib, "n_prep_timeout", 0) or 0)
        tiered = bool(self.config.enable_tiered_funnel)
        if tiered:
            # Each tier's loss = (entered - left) - truncation - *failures that
            # happened inside this tier*.  The failure term is what keeps a failed
            # molecule from being counted both here and in n_dock_failed (t15-F1);
            # without it a perfectly normal completed run reports is_conserved=False
            # and /verify T5 FAILs.
            n_tier1_filtered = max(
                0,
                n_t1_in
                - n_t1_out
                - len(self._tier_truncated.get(1, ()))
                - self._tier_failed.get(1, 0),
            )
            n_tier2_filtered = max(
                0,
                n_t2_in
                - n_t2_out
                - len(self._tier_truncated.get(2, ()))
                - self._tier_failed.get(2, 0),
            )
            n_funnel_filtered = n_tier1_filtered + n_tier2_filtered + n_posecheck_gated
            # Guard the disjointness invariant explicitly: filtered + failed +
            # aborted + success must never exceed the pool.  A violation means a
            # molecule sits in two buckets, which is exactly the bug class this
            # area keeps producing, so say so loudly instead of shipping a report
            # that merely looks plausible.
            accounted = n_funnel_filtered + n_dock_failed + n_abandoned + n_docked_success
            if accounted > n_docking_pool:
                log.error(
                    "Funnel buckets overlap: filtered=%d + failed=%d + aborted=%d + "
                    "success=%d = %d > pool=%d",
                    n_funnel_filtered,
                    n_dock_failed,
                    n_abandoned,
                    n_docked_success,
                    accounted,
                    n_docking_pool,
                )
        else:
            # Single-tier mode performs no ratio cut-off: nothing may be reported as
            # funnel-filtered (keeps dock_failed=1 / docked_success=9 semantics) -
            # except the P0a-4 bond-length gate, which is a QC rejection and would
            # otherwise leave the mass balance one molecule short.
            n_funnel_filtered = n_posecheck_gated
            n_tier1_filtered = 0
            n_tier2_filtered = 0

        funnel_csv = self.out_dir / "funnel.csv"
        results_csv = self.out_dir / "screening_results.csv"

        # 1. Export funnel.csv & screening_results.csv
        report = ScreeningFunnelReport(
            n_raw=n_raw,
            n_aglycone_generated=n_aglycone_generated,
            n_desalt_fail=n_desalt,
            n_dedup=n_dedup,
            n_chiral_fail=n_chiral,
            n_prep_fail=n_prep,
            n_ready=n_ready,
            n_tier1_in=n_t1_in,
            n_tier1_out=n_t1_out,
            n_tier2_in=n_t2_in,
            n_tier2_out=n_t2_out,
            n_tier3_in=n_t3_in,
            n_tier3_out=n_t3_out,
            n_tier1_filtered=n_tier1_filtered,
            n_tier2_filtered=n_tier2_filtered,
            n_funnel_filtered=n_funnel_filtered,
            n_dock_failed=n_dock_failed,
            n_docked_success=n_docked_success,
            n_aborted=n_abandoned,
            n_prep_timeout=n_prep_timeout,
            n_posecheck_gated=n_posecheck_gated,
            funnel_csv_path=str(funnel_csv),
            checkpoint_path=str(self.checkpoint.path),
            results_csv_path=str(results_csv),
            candidates=candidates,
        )

        export_funnel_csv(report, funnel_csv)
        # Explicit "how many molecules were never processed" stage.  It is kept
        # *outside* the model fields on purpose: /verify T5 closes its identity
        # only over real loss buckets, so a truncated package fails T5 instead
        # of looking conserved.  This row is the caller-visible landing point
        # (docs/fixes/abort-signal-2026-11-18.md §5).
        abandoned = list(abandoned_ids)
        if abandoned:
            with open(funnel_csv, "a", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(["aborted", len(abandoned)])
            log.warning(
                "RUN TRUNCATED: %d ligand(s) were never docked (%s%s). funnel.csv records "
                "them as the 'aborted' stage; the package must not be treated as complete.",
                len(abandoned),
                ", ".join(abandoned[:5]),
                ", ..." if len(abandoned) > 5 else "",
            )
        # P1-8: dual-track ranking is computed here (not only inside the exporter)
        # so ``ScreeningFunnelReport.candidates`` carries the same Track /
        # Rank_By_Affinity / Rank_By_ECR / PAINS_Clean values the CSV shows.  The
        # exporter recomputes idempotently for callers that bypass finalize.
        assign_dual_track_ranks(candidates, self.ligand_dict)
        assign_tcm_track_ranks(candidates, self.ligand_dict, getattr(self, "_track_rep_ids", None))

        # 2. Export conf.txt for /verify T1, T2, T4, D5
        conf_path = self.out_dir / "conf.txt"
        box = self.config.box or Box(center=(0.0, 0.0, 0.0), size=(20.0, 20.0, 20.0))
        seed_val = (
            self.config.tier2_seeds[0]
            if (self.config and self.config.tier2_seeds)
            else (self.config.tier1_seed if self.config else generate_seed())
        )
        workers_val = getattr(self, "_effective_dock_cpu", None) or self.cpu_per_job or 2
        conf_path.write_text(
            self._conf_text(box=box, seed_val=seed_val, workers_val=workers_val),
            encoding="utf-8",
        )

        # 3. Copy receptor.pdbqt & flex.pdbqt into out_dir for /verify T1, D1
        rec_dest = self.out_dir / "receptor.pdbqt"
        if self.receptor_pdbqt and Path(self.receptor_pdbqt).is_file():
            try:
                if rec_dest.resolve() != Path(self.receptor_pdbqt).resolve():
                    shutil.copyfile(self.receptor_pdbqt, rec_dest)
            except (OSError, ValueError):
                pass
        if getattr(self, "flex_pdbqt", None) is not None and Path(self.flex_pdbqt).is_file():
            flex_dest = self.out_dir / "flex.pdbqt"
            try:
                if flex_dest.resolve() != Path(self.flex_pdbqt).resolve():
                    shutil.copyfile(self.flex_pdbqt, flex_dest)
            except (OSError, ValueError):
                pass

        # 4. Assemble poses/ & inputs_pdbqt/ BEFORE exporting screening_results.csv
        #    so Best_Pose_Path points to portable relative poses/pose_<cid>.sdf
        #    and /verify --recalculate T1/T2 have the exact prepared input PDBQTs (D4).
        poses_dir = self.out_dir / "poses"
        poses_dir.mkdir(parents=True, exist_ok=True)
        inputs_pdbqt_dir = self.out_dir / "inputs_pdbqt"
        if candidates:
            inputs_pdbqt_dir.mkdir(parents=True, exist_ok=True)
        for c in candidates:
            cid = c.ligand_id
            pose_dest_pdbqt = poses_dir / f"pose_{cid}.pdbqt"
            pose_dest_sdf = poses_dir / f"pose_{cid}.sdf"
            lig_item = self.ligand_dict.get(cid)
            if lig_item is not None and lig_item.pdbqt_path and Path(lig_item.pdbqt_path).is_file():
                try:
                    shutil.copyfile(lig_item.pdbqt_path, inputs_pdbqt_dir / f"ligand_{cid}.pdbqt")
                except OSError:
                    pass

            # Locate the *real* docked out.pdbqt: candidate best_pose_path first,
            # then the documented Tier-2/Tier-1 scratch layouts, then a per-ligand
            # search (also understands Uni-Dock's "<cid>_out.pdbqt" naming).
            found_pdbqt: Path | None = None
            if c.best_pose_path:
                candidate_path = Path(c.best_pose_path)
                if not candidate_path.is_absolute():
                    candidate_path = self.out_dir / candidate_path
                if candidate_path.is_file():
                    found_pdbqt = candidate_path
            if found_pdbqt is None:
                scratch_candidates: list[Path] = []
                for seed in self.config.tier2_seeds or [seed_val]:
                    scratch_candidates.append(
                        self.out_dir / "tier2" / f"dock_{cid}" / f"seed_{seed}" / "out.pdbqt"
                    )
                    scratch_candidates.append(
                        self.out_dir / "tier2" / f"dock_{cid}" / f"seed_{seed}" / f"{cid}_out.pdbqt"
                    )
                scratch_candidates.append(self.out_dir / "tier2" / f"dock_{cid}" / "out.pdbqt")
                scratch_candidates.append(self.out_dir / "tier1" / f"dock_{cid}" / "out.pdbqt")
                scratch_candidates.append(self.out_dir / "docking" / f"dock_{cid}" / "out.pdbqt")
                scratch_candidates.append(self.out_dir / f"dock_{cid}" / "out.pdbqt")
                if pose_dest_pdbqt.is_file():
                    scratch_candidates.append(pose_dest_pdbqt)
                for p in scratch_candidates:
                    if p.is_file():
                        found_pdbqt = p
                        break
            if found_pdbqt is None:
                try:
                    candidate_dirs = sorted(self.out_dir.glob(f"**/*{cid}*/"))
                except (OSError, ValueError):
                    candidate_dirs = []
                for run_dir in candidate_dirs:
                    if not run_dir.is_dir():
                        continue
                    found_pdbqt = _find_pose_file_in_dir(run_dir, cid)
                    if found_pdbqt is not None:
                        break
            if found_pdbqt is None:
                log.warning(
                    "No docked out.pdbqt found for %s; refusing to substitute the "
                    "un-docked input ligand as the delivered conformer (P0-1)",
                    cid,
                )

            if found_pdbqt is not None and found_pdbqt.is_file():
                try:
                    if found_pdbqt.resolve() != pose_dest_pdbqt.resolve():
                        shutil.copyfile(found_pdbqt, pose_dest_pdbqt)
                except OSError:
                    pass

            # Write pose_<cid>.sdf from the REAL docked coordinates.  Bond orders and
            # stereo come from the reference SMILES; macrocycles use the fail-closed
            # Meeko closed-ring / template reconstruction pipeline.
            try:
                restored: Chem.Mol | None = None
                if found_pdbqt is not None and lig_item is not None:
                    restored, _ = self._restore_pose_for_ligand(lig_item, found_pdbqt)
                if restored is None and found_pdbqt is not None:
                    pose_mol = load_pose_mol(found_pdbqt)
                    restored = restore_pose_mol_with_template(
                        pose_mol,
                        c.smiles or None,
                        reference_pose_path=(lig_item.pdbqt_path if lig_item is not None else None),
                    )
                if restored is not None and restored.GetNumConformers() > 0:
                    pose_dest_sdf.write_text(Chem.MolToMolBlock(restored), encoding="utf-8")
                else:
                    log.warning("Could not write a conformer for %s (no usable pose)", cid)
            except Exception as exc:  # 降级兜底 - delivery is best effort
                log.warning("Failed to export pose SDF for %s: %s", cid, exc)

            if pose_dest_sdf.is_file():
                c.best_pose_path = f"poses/pose_{cid}.sdf"
            elif pose_dest_pdbqt.is_file():
                c.best_pose_path = f"poses/pose_{cid}.pdbqt"

        export_screening_results_csv(candidates, results_csv)

        # 5. Full-library score table (P0a-2): every docked ligand, one row each,
        #    read back from the checkpoint so the file reflects what was actually
        #    scored in this run (not only the funnel survivors above).  The
        #    checkpoint is re-read rather than passed in because the run() call
        #    may have recorded tiers after the resume snapshot was taken.
        #    ``report_all=False`` means "do not produce the artefact": the export is
        #    skipped entirely here (the stale-file cleanup already happened at the
        #    start of run()), never written and then deleted.
        checkpoint_state = self.checkpoint.load_completed()
        full_csv = self.out_dir / "full_library_scores.csv"
        report_all = bool(getattr(self.config, "report_all", True))
        export_status: dict[str, Any] = {"report_all": report_all}
        full_error: str | None = None
        if report_all:
            try:
                _, n_full_rows = export_full_library_csv(
                    checkpoint_state,
                    self.ligand_dict,
                    full_csv,
                    dock_failed_ids=self._dock_failed_ids,
                )
                export_status["full_library_scores"] = {
                    "ok": True,
                    "path": full_csv.name,
                    "rows": n_full_rows,
                    "error": None,
                }
            except Exception as exc:
                # NOT a soft failure: swallowing this used to return a "successful"
                # report while silently dropping the full-library table (98.5% of the
                # MKK4 scores).  Surface it in the report *and* on disk so the CLI can
                # exit non-zero and /verify can fail the package.
                full_error = f"{type(exc).__name__}: {exc}"
                export_status["full_library_scores"] = {
                    "ok": False,
                    "path": full_csv.name,
                    "rows": 0,
                    "error": full_error,
                }
                log.error("Could not write %s: %s", full_csv, exc)
        else:
            log.info("--no-report-all: skipping full_library_scores.csv export")
            export_status["full_library_scores"] = {
                "ok": True,
                "skipped": True,
                "path": full_csv.name,
                "rows": 0,
                "error": None,
            }

        # 5b. Chemotype-stratified retention (P0a-3): where does each chemotype
        #     disappear?  Written on every run so a zero-retention class (the MKK4
        #     "glycosides 0/100 in the Top 100" failure) is visible, not inferred.
        chemotype_csv = self.out_dir / "funnel_by_chemotype.csv"
        chem_error: str | None = None
        try:
            _, n_chem_rows = export_funnel_by_chemotype_csv(
                checkpoint_state,
                self.ligand_dict,
                chemotype_csv,
                delivered_ids={c.ligand_id for c in candidates},
                dock_failed_ids=self._dock_failed_ids,
                eliminated_by=getattr(self, "_eliminated_by", {}),
            )
            export_status["funnel_by_chemotype"] = {
                "ok": True,
                "path": chemotype_csv.name,
                "rows": n_chem_rows,
                "error": None,
            }
        except Exception as exc:
            # Advisory artefact: record it loudly, but the hard failure above is the
            # full-library table (the plan's P0a-2 requirement).
            chem_error = f"{type(exc).__name__}: {exc}"
            export_status["funnel_by_chemotype"] = {
                "ok": False,
                "path": chemotype_csv.name,
                "rows": 0,
                "error": chem_error,
            }
            log.error("Could not write %s: %s", chemotype_csv, exc)

        report.full_library_export_error = full_error
        report.chemotype_export_error = chem_error

        # 6. High-throughput scratch small-file compaction (Direction 5):
        #    Only sweep remaining scratch trees once delivered poses/ & inputs_pdbqt/
        #    are verified on disk and the run completed without mid-tier truncation,
        #    preserving mid-run --resume state if cancelled.
        if n_abandoned == 0 and not getattr(self, "_cancel_requested", False):
            export_status["scratch_compaction"] = (
                self._pose_archive_instance().sweep_scratch_roots()
            )
        else:
            export_status["scratch_compaction"] = {
                "policy": self._scratch_policy(),
                "deferred_for_resume": True,
                "archive_path": ARCHIVE_FILENAME
                if (self.out_dir / ARCHIVE_FILENAME).is_file()
                else None,
                "archived_records": self._pose_archive_instance().archived_count,
                "removed_dirs": self._pose_archive_instance().removed_dirs,
            }

        # Machine-readable sidecar: the report object dies with the process, so the
        # export verdict must survive for /verify and for a human re-checking a
        # delivery directory later.
        try:
            (self.out_dir / "export_status.json").write_text(
                json.dumps(export_status, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        except Exception as exc:  # 降级兜底 - the report fields still carry the verdict
            log.error("Could not write export_status.json: %s", exc)

        telemetry = getattr(self, "_telemetry", None)
        if telemetry is not None:
            try:
                telemetry.on_finalized(report, eliminated_by=getattr(self, "_eliminated_by", None))
            except Exception as exc:
                log.debug("Live telemetry finalization skipped: %s", exc)
        try:
            from ..analysis.telemetry import write_agent_manifest

            write_agent_manifest(self.out_dir, report)
        except Exception as exc:
            log.warning("Could not write agent_manifest.json: %s", exc)

        log.info(
            "Screening report finalized: %d final candidates. Conserved: %s. Output: %s",
            len(candidates),
            report.is_conserved,
            self.out_dir,
        )
        return report


__all__ = [
    "ANCHOR_MODE_DEGRADED",
    "CHEMOTYPE_AGLYCONE",
    "CHEMOTYPE_GLYCOSIDE",
    "CHEMOTYPE_MACROCYCLE",
    "CHEMOTYPE_ORDER",
    "CHEMOTYPE_PLAIN",
    "COVERAGE_FLAG_LOW",
    "COVERAGE_FLAG_OK",
    "COVERAGE_MIN_RETENTION",
    "COVERAGE_MIN_STAGE_INPUT",
    "ELIMINATED_BY_VOCABULARY",
    "FULL_LIBRARY_AFFINITY_MAX",
    "FULL_LIBRARY_AFFINITY_SENTINEL",
    "FULL_LIBRARY_CSV_COLUMNS",
    "FUNNEL_BY_CHEMOTYPE_COLUMNS",
    "FUNNEL_ELIMINATED_BY",
    "MACROCYCLE_MIN_RING_SIZE",
    "PLIP_ANALYSIS_FAILED",
    "PLIP_UNAVAILABLE",
    "SCREENING_RESULTS_CSV_COLUMNS",
    "STATUS_DOCK_FAILED",
    "STATUS_TIER1_ONLY",
    "STATUS_TIER2",
    "STATUS_TIER3",
    "TIER1_CUTOFF",
    "_NON_STRUCTURAL_ALERT_PREFIXES",
    "CheckpointManager",
    "CheckpointState",
    "PreparedLigand",
    "ScreeningConfig",
    "ScreeningProgressEvent",
    "ScreeningRunner",
    "_CooperativeCancel",
    "_affinity_is_physical",
    "_csv_safe",
    "_fmt_num",
    "_fmt_rate",
    "_largest_ring_size",
    "_tier1_affinity_is_valid",
    "assign_clusters_to_candidates",
    "assign_dual_track_ranks",
    "assign_tcm_track_ranks",
    "calculate_cpu_workers",
    "calculate_worker_pool_size",
    "candidate_track",
    "check_pose",
    "classify_chemotype",
    "classify_full_library_status",
    "classify_tcm_track",
    "count_plip_interactions",
    "evaluate_anchor_match",
    "evaluate_coverage_gate",
    "export_full_library_csv",
    "export_funnel_by_chemotype_csv",
    "export_funnel_csv",
    "export_screening_results_csv",
    "get_engine",
    "gnina_cnn_rescore",
    "load_pose_mol",
    "pains_clean_from_alerts",
    "pains_clean_from_profile",
    "plip_available",
    "pose_coords_are_real",
    "resolve_pains_clean",
    "restore_pose_mol_with_template",
    "select_cluster_representatives",
    "select_tier1_promotions",
    "select_with_tcm_track_quota",
]
