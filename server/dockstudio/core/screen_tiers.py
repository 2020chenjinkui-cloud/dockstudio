"""Single-tier, Tier-1, Tier-2, and Tier-3 execution mixin for ScreeningRunner.

Extracted from :mod:`dockstudio.core.screen_runner` (P1-2 modular split).
Uses logger ``dockstudio.core.screen_runner`` and resolves monkeypatchable hooks
through :func:`_sr_hook` so all existing tests targeting
``dockstudio.core.screen_runner`` keep passing unchanged.
"""

from __future__ import annotations

import math
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from rdkit import Chem

from ..analysis.posecheck import geometry_defect_gate_status
from ..analysis.scoring_rigor import (
    STRAIN_MODE_VETO,
    assign_clusters_to_candidates,
    compute_multiseed_convergence,
    evaluate_anchor_motifs,
    evaluate_solvent_strain,
    evaluate_strain_verdict,
)
from ..engines import DockEngine, get_engine
from ..engines.base import marker
from ..engines.unidock import search_mode_for_exhaustiveness
from ..logging import get_logger
from ..models import (
    TCM_TRACK_DUAL,
    Box,
    DockParams,
    DockResult,
    PreparedLigand,
    ScreeningCandidateRow,
    ScreeningFunnelReport,
)
from ..prep.macrocycle import write_closed_ring_sdf
from ..seeds import generate_seeds
from .pose_archive import SCRATCH_POLICY_KEEP, safe_rmtree
from .screen_checkpoint import TIER1_CUTOFF, CheckpointState, _CooperativeCancel
from .screen_export import (
    FULL_LIBRARY_AFFINITY_MAX,
    FULL_LIBRARY_AFFINITY_SENTINEL,
    _affinity_is_physical,
    _tier1_affinity_is_valid,
    assign_tcm_track_ranks,
    classify_chemotype,
    classify_tcm_track,
    resolve_pains_clean,
    select_cluster_representatives,
    select_tier1_promotions,
    select_with_tcm_track_quota,
)
from .screen_pose import (
    ANCHOR_MODE_DEGRADED,
    PLIP_UNAVAILABLE,
    _find_pose_file_in_dir,
    count_plip_interactions,
    evaluate_anchor_match,
    gnina_cnn_rescore,
    load_pose_mol,
    pose_coords_are_real,
    restore_pose_mol_with_template,
)

log = get_logger("core.screen_runner")


def _sr_hook(name: str, default: Any) -> Any:
    """Resolve hook attributes dynamically from ``dockstudio.core.screen_runner``."""
    mod = sys.modules.get("dockstudio.core.screen_runner")
    return getattr(mod, name, default) if mod is not None else default


def calculate_cpu_workers(
    total_cpus: int,
    cpu_per_job: int = 2,
    num_molecules: int | None = None,
) -> tuple[int, int]:
    fn = _sr_hook("calculate_cpu_workers", None)
    if fn is not None:
        return fn(total_cpus, cpu_per_job, num_molecules)
    c_total = max(1, total_cpus)
    cpu_job = max(1, cpu_per_job)
    workers = max(1, total_cpus // cpu_per_job) if (total_cpus > 0 and cpu_per_job > 0) else 1
    if num_molecules is not None and num_molecules > 0:
        workers = min(workers, num_molecules)
    return workers, min(c_total, cpu_job)


class _ScreeningTiersMixin:
    """Tier execution methods mixed into :class:`ScreeningRunner`."""

    # -----------------------------------------------------------------------
    # Single-Tier Fallback
    # -----------------------------------------------------------------------

    def _run_single_tier(
        self,
        n_raw: int,
        n_desalt: int,
        n_dedup: int,
        n_chiral: int,
        n_prep: int,
        n_ready: int,
        checkpoint_state: CheckpointState,
    ) -> ScreeningFunnelReport:
        """Executes a direct single-pass docking without hierarchical funnel reduction."""
        dock_dir = self.out_dir / "docking"
        dock_dir.mkdir(parents=True, exist_ok=True)
        items = list(self.ligand_dict.values())
        total = len(items)
        t_start = time.time()

        completed_by_id = checkpoint_state.by_id
        results_by_id: dict[str, dict[str, Any]] = {}
        pending_items: list[PreparedLigand] = []

        for lig in items:
            if lig.id in completed_by_id:
                rec = completed_by_id[lig.id]
                run_dir = rec.get("run_dir", str(dock_dir / f"dock_{lig.id}"))
                pose_file = _find_pose_file_in_dir(run_dir, lig.id)
                if pose_file is None:
                    delivered_pose = self.out_dir / "poses" / f"pose_{lig.id}.pdbqt"
                    if delivered_pose.is_file():
                        pose_file = delivered_pose
                affinity = float(rec.get("affinity", rec.get("affinity_mean", 0.0)))
                # P0a-3: a resumed record can carry a positive "score" from an older
                # run; it must land in dock_failed, not in the ranking.
                self._reject_unphysical_affinity(lig.id, affinity)
                results_by_id[lig.id] = {
                    "ligand": lig,
                    "affinity": affinity,
                    "sile": float(rec.get("sile", 0.0)),
                    "le": float(rec.get("le", 0.0)),
                    "lle": float(rec.get("lle", 0.0)),
                    "run_dir": run_dir,
                    "pose_file": str(pose_file) if pose_file is not None else None,
                }
            else:
                pending_items.append(lig)

        log.info(
            "Single-tier: %d completed from checkpoint, %d pending",
            len(results_by_id),
            len(pending_items),
        )

        if pending_items and not self._cancel_requested:
            workers, cpu_per_job = calculate_cpu_workers(
                self.config.cpu, self.cpu_per_job, len(pending_items)
            )
            self._effective_dock_cpu = cpu_per_job
            box = self.config.box or Box(center=(0, 0, 0), size=(20, 20, 20))
            single_seed = (
                self.config.tier2_seeds[0] if self.config.tier2_seeds else self.config.tier1_seed
            )
            params = DockParams(
                exhaustiveness=8, num_modes=9, cpu=cpu_per_job, scoring="vina", seed=single_seed
            )

            if self._use_native_batch():
                # GPU engines: chunked native dock_batch() dispatch (P1-4), never a
                # per-molecule serial dock() loop on the GPU adapter.
                self._run_single_tier_batch(
                    pending_items, dock_dir, results_by_id, total, t_start, box, params
                )
            else:

                def _do_single_dock(lig: PreparedLigand) -> dict[str, Any]:
                    self._abort_gate()  # hard abort re-raises; cancel -> _CooperativeCancel
                    sub_dir = dock_dir / f"dock_{lig.id}"
                    sub_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        res = self._dock_single_safe(lig, box, params, sub_dir)
                    except BaseException as exc:
                        # Hard abort (Ctrl-C, SystemExit, ...): record it in its
                        # own slot *and* stop handing out further work.
                        self._record_hard_abort(exc, lig.id)
                        self._cancel_requested = True
                        raise
                    return self._collect_single_tier_result(lig, res, sub_dir)

                with ThreadPoolExecutor(max_workers=workers) as executor:
                    future_to_lig = {
                        executor.submit(_do_single_dock, lig): lig for lig in pending_items
                    }
                    for fut in as_completed(future_to_lig):
                        lig = future_to_lig[fut]
                        try:
                            res_dict = fut.result()
                            results_by_id[lig.id] = res_dict
                        except (KeyboardInterrupt, SystemExit, GeneratorExit) as exc:
                            # Hard abort: remember it first, then stop the pool so
                            # no further molecule is docked; the loop tail re-raise
                            # below is what actually leaves _run_single_tier.
                            self._record_hard_abort(exc, lig.id)
                            self._cancel_requested = True
                            self._mark_dock_failed(lig.id)
                            executor.shutdown(wait=False, cancel_futures=True)
                            break
                        except _CooperativeCancel:
                            # The caller asked to stop: graceful wrap-up, the
                            # partial report is still returned (no exception).
                            self._cancel_requested = True
                            break
                        except Exception as exc:  # one ligand failed, the run lives on
                            self._mark_dock_failed(lig.id)
                            log.warning("Single-tier worker error on %s: %s", lig.id, exc)
                        if self._cancel_requested:
                            break
                        self._emit_progress(
                            1, "Single-tier Docking", len(results_by_id), total, lig.id, t_start
                        )
                self._raise_pending_abort()

        # Build candidate rows for successful docks
        candidates: list[ScreeningCandidateRow] = []
        for lig in items:
            if lig.id not in results_by_id:
                continue
            r = results_by_id[lig.id]
            # P0a-3: only a physical (dG <= 0) score may become a candidate row;
            # a positive value is a failed dock, not a hit.
            if self._reject_unphysical_affinity(lig.id, r["affinity"]):
                continue
            n_heavy = self._get_heavy_atom_count(lig)
            clogp = getattr(lig.qc_profile, "clogp", None) if lig.qc_profile else None
            effs = self._ligand_efficiencies(r["affinity"], n_heavy, clogp)
            run_dir = r.get("run_dir") or str(dock_dir / f"dock_{lig.id}")

            alerts: list[str] = []
            if lig.qc_profile:
                alerts.extend(lig.qc_profile.pains_alerts)
                alerts.extend(lig.qc_profile.tcm_warnings)

            # Restore the real docked conformer (bond orders from SMILES, 3D kept)
            pose_path = r.get("pose_file")
            if pose_path is None:
                pose_path = _find_pose_file_in_dir(run_dir, lig.id)
            restored_mol, pose_file = self._restore_pose_for_ligand(lig, pose_path)

            smi = lig.smiles or ""
            if not smi and restored_mol is not None:
                try:
                    smi = Chem.MolToSmiles(Chem.RemoveHs(restored_mol))
                except Exception:
                    smi = ""

            # Real PoseBusters / builtin geometry QC instead of a hard-coded True
            posebusters_ok, qc_alerts = self._pose_geometry_qc(lig.id, restored_mol, run_dir)
            alerts.extend(qc_alerts)
            # P0a-4 bond-length gate: a physically broken pose never enters the
            # final table (posecheck_gate="warn" keeps it as an alert only).
            blocking_alert = self._posecheck_gate_blocks(qc_alerts)
            if blocking_alert is not None:
                self._record_posecheck_gated(
                    lig.id,
                    blocking_alert,
                    tier=1,
                    detail={"affinity": round(float(r["affinity"]), 3)},
                )
                continue

            cand = ScreeningCandidateRow(
                rank=0,
                ligand_id=lig.id,
                ligand_name=lig.name or lig.id,
                derivative_type=getattr(lig, "derivative_type", "original"),
                parent_id=getattr(lig, "parent_id", None),
                smiles=smi,
                affinity_mean=round(r["affinity"], 3),
                affinity_std=0.0,
                affinity_seed0=round(r["affinity"], 3),
                pose_rmsd_seed=None,
                le=float(effs["le"] or 0.0),
                sile=float(effs["sile"] or 0.0),
                lle=float(effs["lle"] or 0.0),
                strain_energy=0.0,
                affinity_corrected=None,
                cnn_score=None,
                cnn_affinity=None,
                anchor_match_ratio=1.0,
                posebusters_ok=posebusters_ok,
                ecr_score=0.0,
                ecr_rank=0,
                cluster_id=0,
                is_cluster_rep=False,
                best_pose_path=str(pose_file) if pose_file is not None else None,
                alerts=alerts,
            )
            candidates.append(cand)

        # Apply ECR and Murcko-Butina clustering on final candidates
        if candidates:
            self._apply_ecr(candidates)
            mols = [Chem.MolFromSmiles(c.smiles) if c.smiles else None for c in candidates]
            assign_clusters_to_candidates(candidates, mols, cutoff=0.4)

            # P1-12: same helper as the tier-3 path - one P0 representative plus
            # the PAINS-clean representative per cluster (needs the verdict first).
            resolve_pains_clean(candidates, self.ligand_dict)
            select_cluster_representatives(candidates)

        n_success = len(candidates)
        return self._finalize_report(
            n_raw,
            n_desalt,
            n_dedup,
            n_chiral,
            n_prep,
            n_ready,
            n_ready,
            n_ready,
            n_ready,
            n_ready,
            n_ready,
            n_success,
            candidates,
        )

    def _collect_single_tier_result(
        self, lig: PreparedLigand, dock_res: DockResult, fallback_run_dir: Path
    ) -> dict[str, Any]:
        """Normalises one single-tier docking result (effs + checkpoint + pose path)."""
        top_aff = float(dock_res.top_affinity) if dock_res.top_affinity is not None else 999.0
        run_dir = str(dock_res.run_dir) if dock_res.run_dir else str(fallback_run_dir)
        pose_file = _find_pose_file_in_dir(run_dir, lig.id)
        if pose_file is None:
            pose_file = _find_pose_file_in_dir(fallback_run_dir, lig.id)
        if not dock_res.poses or top_aff >= 900.0:
            self._mark_dock_failed(lig.id, reason="sentinel_or_missing_pose")
        else:
            # P0a-3: positive affinity = failed dock (contract §三), same as the
            # 999 sentinel path; it must not enter SILE or the candidate table.
            self._reject_unphysical_affinity(lig.id, top_aff)
        n_heavy = self._get_heavy_atom_count(lig)
        clogp = getattr(lig.qc_profile, "clogp", None) if lig.qc_profile else None
        effs = self._ligand_efficiencies(top_aff, n_heavy, clogp)
        self.checkpoint.record_single(
            ligand_id=lig.id,
            affinity=top_aff,
            sile=float(effs["sile"] or 0.0),
            le=float(effs["le"] or 0.0),
            lle=float(effs["lle"] or 0.0),
            run_dir=run_dir,
            n_modes=len(dock_res.poses),
            extra=self._routing_audit_for(lig),
        )
        return {
            "ligand": lig,
            "affinity": top_aff,
            "sile": float(effs["sile"] or 0.0),
            "le": float(effs["le"] or 0.0),
            "lle": float(effs["lle"] or 0.0),
            "run_dir": run_dir,
            "pose_file": str(pose_file) if pose_file is not None else None,
        }

    def _salvage_batch_results(
        self,
        batch_tuples: list[tuple[str, Path]],
        batch_dir: Path,
        box: Box,
        params: DockParams,
        engine_name: str | None = None,
    ) -> dict[str, DockResult]:
        """Recover per-ligand results a batch left behind when it crashed mid-chunk.

        ``dock_batch`` writes ``dock_<id>/out.pdbqt`` per ligand as it goes, so a
        crash after ligand 3 of 10 still leaves three usable poses on disk.  Reading
        them back keeps the funnel honest (those molecules really were docked) and
        spares a resume from redoing them.

        Only files that actually parse are returned; anything else is left to the
        normal ``_mark_dock_failed`` path.

        ``engine_name`` names the engine that wrote those poses.  It defaults to
        this runner's primary engine, but a caller salvaging **routed** output
        (Vina) must pass the routed engine so the result - and the
        ``routed_engine`` audit field - never claims the GPU produced it.
        """
        actual_engine = engine_name or self.engine.manifest.name
        salvaged: dict[str, DockResult] = {}
        for lig_id, _ in batch_tuples:
            pose_dir = batch_dir / f"dock_{lig_id}"
            out_file = pose_dir / "out.pdbqt"
            if not out_file.is_file() or out_file.stat().st_size == 0:
                continue
            try:
                from ..engines.vina import parse_vina_out

                poses = parse_vina_out(out_file)
            except Exception as exc:  # 降级兜底
                log.warning(
                    "salvaged pose for %s did not parse (%s); treating as failed", lig_id, exc
                )
                continue
            if not poses:
                continue
            salvaged[lig_id] = DockResult(
                engine=actual_engine,
                engine_version=getattr(self.engine, "version", "unknown"),
                params=params,
                box=box,
                poses=poses,
                log=f"salvaged after dock_batch failure ({out_file})",
                run_dir=str(pose_dir),
            )
        if salvaged:
            log.info(
                "salvaged %d/%d ligand(s) from a failed batch chunk",
                len(salvaged),
                len(batch_tuples),
            )
        return salvaged

    def _run_single_tier_batch(
        self,
        pending: list[PreparedLigand],
        work_dir: Path,
        results: dict[str, dict[str, Any]],
        total: int,
        t_start: float,
        box: Box,
        params: DockParams,
    ) -> None:
        """Chunked native ``dock_batch()`` dispatch for single-tier GPU screening (P1-4)."""
        for chunk_idx in range(0, len(pending), self.batch_size):
            if self._cancel_requested:
                break
            chunk = pending[chunk_idx : chunk_idx + self.batch_size]
            batch_dir = work_dir / f"batch_{chunk_idx // self.batch_size}"
            batch_dir.mkdir(parents=True, exist_ok=True)
            batch_tuples = [(lig.id, Path(lig.pdbqt_path)) for lig in chunk]
            try:
                # P0b-6: route each ligand to its engine (auto-split/flexible).
                batch_res = self._dock_batch_routed(chunk, batch_dir, box, params)
            except Exception as exc:  # 降级兜底 - engine failure must not abort it all
                log.warning("Single-tier dock_batch failed (%s); isolating per ligand", exc)
                # A chunk can die *after* some ligands already finished, and the
                # exception path used to drop every one of them on the floor: the
                # whole chunk was marked dock_failed, so completed work was silently
                # discarded and re-docked on resume.  Salvage whatever the engine
                # already wrote to disk before falling back.
                batch_res = self._salvage_batch_results(batch_tuples, batch_dir, box, params)
            for lig in chunk:
                if self._cancel_requested:
                    break
                dock_res = batch_res.get(lig.id)
                if dock_res is None:
                    self._mark_dock_failed(lig.id)
                    continue
                results[lig.id] = self._collect_single_tier_result(
                    lig, dock_res, batch_dir / f"dock_{lig.id}"
                )
                self._emit_progress(
                    1, "Single-tier GPU Batch", len(results), total, lig.id, t_start
                )

    # -----------------------------------------------------------------------
    # Tier 1 Implementation
    # -----------------------------------------------------------------------

    def _run_tier1(self, completed: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        """Tier 1: Fast HTVS docking pass with SILE ranking."""
        tier1_dir = self.out_dir / "tier1"
        tier1_dir.mkdir(parents=True, exist_ok=True)
        items = list(self.ligand_dict.values())
        total = len(items)
        t_start = time.time()

        tier1_results: list[dict[str, Any]] = []
        pending_items: list[PreparedLigand] = []

        # 1. Recover completed from checkpoint
        for lig in items:
            if lig.id in completed:
                rec = completed[lig.id]
                run_dir = rec.get("run_dir", str(tier1_dir / f"dock_{lig.id}"))
                affinity = float(rec.get("affinity", 0.0))
                if _find_pose_file_in_dir(run_dir, lig.id) is None and not bool(
                    rec.get("scratch_compacted")
                ):
                    self._mark_dock_failed(lig.id, reason="missing_pose_file")
                else:
                    # P0a-3: sentinel *and* positive affinities from an older
                    # checkpoint are failed docks on resume too.
                    self._reject_unphysical_affinity(lig.id, affinity)
                tier1_results.append(
                    {
                        "ligand": lig,
                        "affinity": affinity,
                        "sile": float(rec.get("sile", 0.0)),
                        "le": float(rec.get("le", 0.0)),
                        "lle": float(rec.get("lle", 0.0)),
                        "run_dir": run_dir,
                    }
                )
            else:
                pending_items.append(lig)

        log.info(
            "Tier 1: %d completed from checkpoint, %d pending",
            len(tier1_results),
            len(pending_items),
        )
        # P1-10: state the effective search depth once, up front.  Without it a
        # log cannot distinguish a "fast pass" run from a "balance" one, and the
        # whole point of making depth configurable is that the two are no longer
        # interchangeable pieces of evidence.
        #
        # ``self.engine`` is read defensively: some callers build a runner via
        # ``__new__`` and stub the tier-1 worker (the ratio/cap log assertions do
        # exactly that), and an audit log line must never be the reason a run
        # fails.  ``getattr`` also keeps this honest for the engine-less case -
        # the depth is still reported, only the Uni-Dock translation is "n/a".
        _engine_name = getattr(getattr(self, "engine", None), "manifest", None)
        log.info(
            "Tier 1 search depth: exhaustiveness=%d (engine=%s, --search_mode=%s)",
            self._tier1_exhaustiveness(),
            getattr(_engine_name, "name", "unknown"),
            search_mode_for_exhaustiveness(self._tier1_exhaustiveness())
            if getattr(_engine_name, "name", "") == "unidock"
            else "n/a",
        )

        # 2. Dock pending items
        pending_ids = [lig.id for lig in pending_items]
        if pending_items and not self._cancel_requested:
            if self._use_native_batch():
                self._run_tier1_batch(pending_items, tier1_dir, tier1_results, total, t_start)
            else:
                self._run_tier1_workers(pending_items, tier1_dir, tier1_results, total, t_start)
        self._record_tier_truncation(1, pending_ids, {r["ligand"].id for r in tier1_results})
        self._tier_failed[1] = len(self._dock_failed_ids)

        # 3. Filter to physically usable scores (P0a-3: positives never rank)
        valid = [r for r in tier1_results if _affinity_is_physical(r["affinity"])]
        valid.sort(key=lambda x: x["sile"], reverse=True)

        if not self.config.enable_tiered_funnel:
            return valid

        # Apply the P1-9 dual-track promotion: SILE Top X% ∪ Affinity Top Y%,
        # then the tier1_max_candidates cap.  ``tier1_affinity_ratio = 0``
        # reproduces the pre-P1 SILE-only cut-off exactly.
        keep_ratio = self.config.tier1_keep_ratio
        affinity_ratio = float(getattr(self.config, "tier1_affinity_ratio", 0.0) or 0.0)
        tcm_mode = bool(getattr(self.config, "tcm_mode", False))
        tcm_track = str(getattr(self.config, "tcm_track", TCM_TRACK_DUAL) or TCM_TRACK_DUAL)
        tcm_quota = float(getattr(self.config, "tcm_track_quota", 0.0) or 0.0)
        use_tcm_quota = tcm_mode and (tcm_track != TCM_TRACK_DUAL or tcm_quota > 0.0)
        if use_tcm_quota:
            passed_union, _, _ = select_tier1_promotions(
                valid,
                keep_ratio=keep_ratio,
                affinity_ratio=affinity_ratio,
                max_candidates=self.config.tier1_max_candidates,
            )
            k_budget = min(
                self.config.tier1_max_candidates,
                max(
                    len(passed_union),
                    max(1, min(len(valid), math.ceil(len(valid) * keep_ratio))),
                ),
            )
            passed, _ = select_with_tcm_track_quota(
                valid,
                k_budget,
                tcm_track=tcm_track,
                quota=tcm_quota,
                affinity_key="affinity",
            )
            passed_ids = {r["ligand"].id for r in passed}
            cut_detail = {
                r["ligand"].id: {
                    "sile": round(float(r.get("sile") or 0.0), 6),
                    "affinity": round(float(r.get("affinity") or 0.0), 6),
                    "tcm_track": tcm_track,
                    "tcm_track_quota": tcm_quota,
                    "n_valid": len(valid),
                }
                for r in valid
                if r["ligand"].id not in passed_ids
            }
            promo_stats = {
                "n_valid": len(valid),
                "kept_sile": len(passed),
                "kept_affinity": 0,
                "n_union": len(passed),
                "capped": len(valid) > k_budget,
            }
        else:
            passed, cut_detail, promo_stats = select_tier1_promotions(
                valid,
                keep_ratio=keep_ratio,
                affinity_ratio=affinity_ratio,
                max_candidates=self.config.tier1_max_candidates,
            )
        k = len(passed)
        if keep_ratio >= 1.0 and len(valid) > self.config.tier1_max_candidates:
            log.warning(
                "tier1 ratio 1.0 requested but %d candidates > max_candidates %d; "
                "raise --tier1-max or rely on --report-all",
                len(valid),
                self.config.tier1_max_candidates,
            )
        # P0a-3 / P1-9: every molecule the cut-off dropped gets an explicit
        # reason.  ``tier1_cutoff`` is mode-neutral: the survivor set is now a
        # *union* of two leaderboards, so claiming "tier1_sile" would be a false
        # audit trail for a molecule that lost the affinity leg.
        for lig_id, detail in cut_detail.items():
            detail = dict(detail)
            detail["tier1_keep_ratio"] = keep_ratio
            detail["tier1_affinity_ratio"] = affinity_ratio
            detail["tier1_max_candidates"] = self.config.tier1_max_candidates
            self._record_eliminated(lig_id, TIER1_CUTOFF, detail, tier=1)
        log.info(
            "Tier 1 complete: %d/%d passed cutoff (dual-track=%s, n_valid=%d, "
            "kept_sile=%d, kept_affinity=%d, union=%d, capped=%s, k=%d)",
            len(passed),
            total,
            affinity_ratio > 0.0,
            promo_stats["n_valid"],
            promo_stats["kept_sile"],
            promo_stats["kept_affinity"],
            promo_stats["n_union"],
            promo_stats.get("capped", False),
            k,
        )
        return passed

    def _tier1_dock_params(self, *, cpu: int | None = None) -> DockParams:
        """``DockParams`` for the Tier-1 cheap pass (P1-10 search depth).

        Single source of truth: the CPU worker pool and the GPU batch path used
        to hard-code ``exhaustiveness=4`` in two separate places, so a depth
        change could silently apply to one of them.  The depth comes from
        :attr:`ScreeningConfig.tier1_exhaustiveness`; ``num_modes=1`` stays
        because Tier 1 only needs the best pose (Tier 2 is what asks for 9).

        ``cpu`` is only meaningful for the CPU pool (the GPU adapter does not
        forward ``--cpu``); passing ``None`` for the batch path is deliberate.
        """
        depth = self._tier1_exhaustiveness()
        kwargs: dict[str, Any] = {
            "exhaustiveness": depth,
            "num_modes": 1,
            "scoring": "vina",
            "seed": self.config.tier1_seed,
        }
        if cpu is not None:
            kwargs["cpu"] = cpu
        return DockParams(**kwargs)

    def _run_tier1_workers(
        self,
        pending: list[PreparedLigand],
        work_dir: Path,
        results: list[dict[str, Any]],
        total: int,
        t_start: float,
    ) -> None:
        """Executes Tier 1 single docks across multi-core worker thread pool."""
        workers, cpu_per_job = calculate_cpu_workers(
            self.config.cpu, self.cpu_per_job, len(pending)
        )
        box = self.config.box or Box(center=(0, 0, 0), size=(20, 20, 20))
        params = self._tier1_dock_params(cpu=cpu_per_job)

        def _do_dock(lig: PreparedLigand) -> dict[str, Any]:
            # Hard abort re-raises; cooperative cancel raises _CooperativeCancel.
            self._abort_gate()
            sub_dir = work_dir / f"dock_{lig.id}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            try:
                res = self._dock_single_safe(lig, box, params, sub_dir)
            except BaseException as exc:
                self._record_hard_abort(exc, lig.id)
                self._cancel_requested = True
                raise
            top_aff = res.top_affinity if res.top_affinity is not None else 999.0
            run_dir = str(res.run_dir) if res.run_dir else str(sub_dir)
            if not res.poses or top_aff >= FULL_LIBRARY_AFFINITY_SENTINEL:
                self._mark_dock_failed(lig.id, reason="sentinel_or_missing_pose")
            else:
                # P0a-3: positive affinity = failed dock, never a tier-1 score.
                self._reject_unphysical_affinity(lig.id, top_aff)
            n_heavy = self._get_heavy_atom_count(lig)
            clogp = getattr(lig.qc_profile, "clogp", None) if lig.qc_profile else None
            effs = self._ligand_efficiencies(top_aff, n_heavy, clogp)
            extra_audit = self._routing_audit_for(lig)
            if self.config.enable_tiered_funnel and self._scratch_policy() != SCRATCH_POLICY_KEEP:
                pose_file = _find_pose_file_in_dir(run_dir, lig.id)
                if self._pose_archive_instance().archive_and_clean_dir(
                    tier=1,
                    ligand_id=lig.id,
                    scratch_dir=sub_dir,
                    pose_file=pose_file,
                    seed=params.seed,
                    affinity=(top_aff if _affinity_is_physical(top_aff) else None),
                ):
                    extra_audit["scratch_compacted"] = True
            self.checkpoint.record_tier1(
                ligand_id=lig.id,
                affinity=top_aff,
                sile=float(effs["sile"] or 0.0),
                le=float(effs["le"] or 0.0),
                lle=float(effs["lle"] or 0.0),
                run_dir=run_dir,
                n_modes=len(res.poses),
                extra=extra_audit,
            )
            return {
                "ligand": lig,
                "affinity": top_aff,
                "sile": float(effs["sile"] or 0.0),
                "le": float(effs["le"] or 0.0),
                "lle": float(effs["lle"] or 0.0),
                "run_dir": run_dir,
            }

        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_lig = {executor.submit(_do_dock, lig): lig for lig in pending}
            for fut in as_completed(future_to_lig):
                lig = future_to_lig[fut]
                try:
                    res_dict = fut.result()
                    results.append(res_dict)
                except (KeyboardInterrupt, SystemExit, GeneratorExit) as exc:
                    self._record_hard_abort(exc, lig.id)
                    self._cancel_requested = True
                    self._mark_dock_failed(lig.id)
                    executor.shutdown(wait=False, cancel_futures=True)
                    break
                except _CooperativeCancel:
                    self._cancel_requested = True
                    break
                except Exception as exc:
                    self._mark_dock_failed(lig.id)
                    log.warning("Tier 1 worker error on %s: %s", lig.id, exc)
                if self._cancel_requested:
                    break
                self._emit_progress(
                    1, "Tier 1: HTVS Fast Docking", len(results), total, lig.id, t_start
                )
        self._raise_pending_abort()

    def _run_tier1_batch(
        self,
        pending: list[PreparedLigand],
        work_dir: Path,
        results: list[dict[str, Any]],
        total: int,
        t_start: float,
    ) -> None:
        """Executes Tier 1 GPU batch docking via engine.dock_batch()."""
        box = self.config.box or Box(center=(0, 0, 0), size=(20, 20, 20))
        params = self._tier1_dock_params()

        for chunk_idx in range(0, len(pending), self.batch_size):
            if self._cancel_requested:
                break
            chunk = pending[chunk_idx : chunk_idx + self.batch_size]
            batch_work_dir = work_dir / f"batch_{chunk_idx // self.batch_size}"
            batch_work_dir.mkdir(parents=True, exist_ok=True)

            try:
                # P0b-6: auto-split routes macrocycles to Vina here; flexible
                # sends the whole chunk to Vina (primary list empty).
                batch_res = self._dock_batch_routed(chunk, batch_work_dir, box, params)
            except Exception as exc:
                log.warning("Tier 1 dock_batch failed: %s; falling back to worker pool", exc)
                self._run_tier1_workers(chunk, work_dir, results, total, t_start)
                continue

            for lig in chunk:
                dock_res = batch_res.get(lig.id)
                top_aff = (
                    dock_res.top_affinity
                    if dock_res and dock_res.top_affinity is not None
                    else 999.0
                )
                # Unified per-ligand run directory: DockResult.run_dir (Uni-Dock now
                # guarantees <run_dir>/out.pdbqt) with the documented layout fallback.
                run_dir = (
                    str(dock_res.run_dir)
                    if dock_res is not None and dock_res.run_dir
                    else str(batch_work_dir / f"dock_{lig.id}")
                )
                pose_file = _find_pose_file_in_dir(run_dir, lig.id)
                if pose_file is None:
                    pose_file = _find_pose_file_in_dir(batch_work_dir / f"dock_{lig.id}", lig.id)
                if not dock_res or not dock_res.poses or top_aff >= FULL_LIBRARY_AFFINITY_SENTINEL:
                    self._mark_dock_failed(lig.id, reason="sentinel_or_missing_pose")
                else:
                    # P0a-3: GPU-batch path applies the same positive-affinity rule.
                    self._reject_unphysical_affinity(lig.id, top_aff)
                n_heavy = self._get_heavy_atom_count(lig)
                clogp = getattr(lig.qc_profile, "clogp", None) if lig.qc_profile else None
                effs = self._ligand_efficiencies(top_aff, n_heavy, clogp)
                extra_audit = self._routing_audit_for(lig)
                if (
                    self.config.enable_tiered_funnel
                    and self._scratch_policy() != SCRATCH_POLICY_KEEP
                    and self._pose_archive_instance().archive_and_clean_dir(
                        tier=1,
                        ligand_id=lig.id,
                        scratch_dir=batch_work_dir / f"dock_{lig.id}",
                        pose_file=pose_file,
                        seed=params.seed,
                        affinity=(top_aff if _affinity_is_physical(top_aff) else None),
                    )
                ):
                    extra_audit["scratch_compacted"] = True
                self.checkpoint.record_tier1(
                    ligand_id=lig.id,
                    affinity=top_aff,
                    sile=float(effs["sile"] or 0.0),
                    le=float(effs["le"] or 0.0),
                    lle=float(effs["lle"] or 0.0),
                    run_dir=run_dir,
                    n_modes=len(dock_res.poses) if dock_res else 0,
                    extra=extra_audit,
                )
                results.append(
                    {
                        "ligand": lig,
                        "affinity": top_aff,
                        "sile": float(effs["sile"] or 0.0),
                        "le": float(effs["le"] or 0.0),
                        "lle": float(effs["lle"] or 0.0),
                        "run_dir": run_dir,
                    }
                )
                self._emit_progress(
                    1, "Tier 1: HTVS Fast GPU Batch", len(results), total, lig.id, t_start
                )

    # -----------------------------------------------------------------------
    # Tier 2 Implementation
    # -----------------------------------------------------------------------

    def _run_tier2(
        self,
        tier1_passed: list[dict[str, Any]],
        completed: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Tier 2: SP Balanced multi-seed docking & physical convergence filtering."""
        tier2_dir = self.out_dir / "tier2"
        tier2_dir.mkdir(parents=True, exist_ok=True)
        total = len(tier1_passed)
        t_start = time.time()
        if not self.config.tier2_seeds:
            self.config.tier2_seeds = generate_seeds(3)
        seeds = self.config.tier2_seeds
        box = self.config.box or Box(center=(0, 0, 0), size=(20, 20, 20))

        tier2_results: list[dict[str, Any]] = []
        pending_items: list[dict[str, Any]] = []

        # 1. Recover completed from checkpoint
        for r in tier1_passed:
            lig = r["ligand"]
            if lig.id in completed:
                rec = completed[lig.id]
                mean_aff = float(rec.get("affinity_mean", r["affinity"]))
                if rec.get("has_unphysical_seed"):
                    # Resume parity with the fresh path: one positive seed made the
                    # whole ligand a failed dock, even though the surviving-seed
                    # mean below is physical.
                    self._mark_dock_failed(lig.id, reason="unphysical_positive")
                    continue
                if not _affinity_is_physical(mean_aff):
                    # P0a-3: a resumed tier-2 record whose mean is positive (or the
                    # 999 sentinel) is a failed dock, not a result to converge on.
                    self._reject_unphysical_affinity(lig.id, mean_aff)
                    continue
                seed_dirs = [
                    str(d) for d in (rec.get("seed_run_dirs") or [r.get("run_dir", "")]) if d
                ]
                seed_affs = [float(a) for a in (rec.get("seed_affinities") or []) if a is not None]
                best_pose: Path | None = None
                for seed_dir in seed_dirs:
                    best_pose = _find_pose_file_in_dir(seed_dir, lig.id)
                    if best_pose is not None:
                        break
                if best_pose is None:
                    delivered_pose = self.out_dir / "poses" / f"pose_{lig.id}.pdbqt"
                    if delivered_pose.is_file():
                        best_pose = delivered_pose
                tier2_results.append(
                    {
                        "ligand": lig,
                        "affinity_mean": mean_aff,
                        "affinity_std": float(rec.get("affinity_std", 0.0)),
                        "pose_rmsd_seed": rec.get("pose_rmsd_seed"),
                        "is_converged": bool(rec.get("is_converged", True)),
                        "sile": float(rec.get("sile", r["sile"]) or 0.0),
                        "le": float(rec.get("le", r.get("le", 0.0)) or 0.0),
                        "n_heavy": rec.get("n_heavy"),
                        "run_dir": seed_dirs[0]
                        if seed_dirs
                        else r.get("run_dir", str(tier2_dir / f"dock_{lig.id}")),
                        "seed_run_dirs": seed_dirs,
                        "seed_affinities": seed_affs,
                        "affinity_seed0": seed_affs[0] if seed_affs else None,
                        # P0a-3 audit fields restored from the checkpoint so a resumed
                        # run classifies its eliminations from the same evidence.
                        "affinity_corrected": rec.get("affinity_corrected"),
                        "strain_energy": float(rec.get("strain_energy", 0.0) or 0.0),
                        "best_pose_path": str(best_pose) if best_pose is not None else None,
                        "is_strain_ok": bool(rec.get("is_strain_ok", True)),
                        # P1-9 tiering: a P0 checkpoint has none of these keys, so
                        # the ledger falls back to the live policy it reads from the
                        # config (see the eliminated_by block below).
                        "chemotype": rec.get("chemotype"),
                        "strain_mode": rec.get("strain_mode"),
                        "strain_threshold": rec.get("strain_threshold"),
                        "strain_hard_cap": rec.get("strain_hard_cap"),
                    }
                )
            else:
                pending_items.append(r)

        log.info(
            "Tier 2: %d completed from checkpoint, %d pending",
            len(tier2_results),
            len(pending_items),
        )

        # 2. Multi-seed docking for pending items (native GPU batching or CPU pool)
        pending_ids = [row["ligand"].id for row in pending_items]
        if pending_items and not self._cancel_requested:
            if self._use_native_batch():
                self._run_tier2_batch(
                    pending_items, tier2_dir, tier2_results, total, t_start, box, seeds
                )
            else:
                _, cpu_per_job = calculate_cpu_workers(
                    self.config.cpu, self.cpu_per_job, len(pending_items)
                )
                self._effective_dock_cpu = cpu_per_job
                self._run_tier2_workers(
                    pending_items, tier2_dir, tier2_results, total, t_start, box, seeds, cpu_per_job
                )

        self._record_tier_truncation(2, pending_ids, {r["ligand"].id for r in tier2_results})
        # Failures attributable to tier 2 = total so far minus tier 1's own count.
        self._tier_failed[2] = len(self._dock_failed_ids) - self._tier_failed[1]

        # 3. Convergence & Strain QC filtering (strict: no "pad up to 3" back door)
        # P0a-3: only a usable row may converge - a physical (dG <= 0) mean *and* no
        # failed-dock flag.  A ligand with one positive seed has a physical surviving
        # mean but is still a failed dock, and used to slip through here.
        converged = [
            r
            for r in tier2_results
            if self._tier2_row_is_usable(r) and r["is_converged"] and r.get("is_strain_ok", True)
        ]
        if not converged and tier2_results:
            # Only when *nothing* passed the strict QC: keep the single best penalised
            # candidate and flag it loudly instead of silently waiving the thresholds
            # (report P0-2.2 / Task Fix 3.2.2).
            # Only results with a *real* affinity may be resurrected.  The 999.0
            # sentinel marks a failed dock; promoting one would put the same
            # molecule in both the dock_failed and docked_success buckets and make
            # the funnel claim a candidate it never measured (T18-F1).
            fallback_pool = [r for r in tier2_results if self._tier2_row_is_usable(r)]
            if not fallback_pool:
                # Nothing usable at all: do not manufacture a candidate.  The funnel
                # must report this honestly (dock_failed + filtered, no success).
                log.error(
                    "Tier 2: every candidate failed to dock (all affinity >= 900); "
                    "refusing to promote a failed result — reporting 0 candidates",
                )
                converged = []
            else:
                fallback_pool.sort(key=lambda x: x.get("sile", 0.0), reverse=True)
                fallback = fallback_pool[0]
                fallback["qc_fallback_warning"] = "UNCONVERGED_OR_HIGH_STRAIN"
                converged = [fallback]
                log.warning(
                    "Tier 2: no candidate passed convergence/strain QC; degrading to best "
                    "SILE candidate %s with HIGH_STRAIN_UNCONVERGED_FALLBACK warning",
                    fallback["ligand"].id,
                )

        converged.sort(key=lambda x: x["sile"], reverse=True)

        # P0a-3: give every molecule tier 2 dropped an explicit ``eliminated_by``.
        # Before this, the 65 MKK4 glycosides vanished between tier 2 and the final
        # table with no way to tell strain from convergence from the ratio cut.
        # A molecule without a physical mean is already ``dock_failed`` (recorded
        # once at evaluation time), so it is not counted a second time here.
        converged_ids = {r["ligand"].id for r in converged}
        for row in tier2_results:
            lig_id = row["ligand"].id
            if lig_id in converged_ids or not self._tier2_row_is_usable(row):
                # Already a failed dock (sentinel / positive seed): recorded once in
                # the ``dock_failed`` bucket, never re-labelled as a QC elimination.
                continue
            if not row.get("is_converged", True):
                self._record_eliminated(
                    lig_id,
                    "tier2_convergence",
                    {
                        "affinity_mean": round(float(row["affinity_mean"]), 6),
                        "affinity_std": round(float(row.get("affinity_std", 0.0)), 6),
                        "pose_rmsd_seed": row.get("pose_rmsd_seed"),
                        "max_sigma_dG": self.config.max_sigma_dG,
                        "max_rmsd_seed": self.config.max_rmsd_seed,
                    },
                    tier=2,
                )
            elif not row.get("is_strain_ok", True):
                lig = row.get("ligand")
                chemotype = row.get("chemotype") or classify_chemotype(
                    lig, getattr(lig, "id", "") or ""
                )
                self._record_eliminated(
                    lig_id,
                    "tier2_strain",
                    {
                        "strain_energy": round(float(row.get("strain_energy", 0.0) or 0.0), 6),
                        "affinity_corrected": row.get("affinity_corrected"),
                        # P1-9 tiering: the P0 field stays (readers and old
                        # post-mortems key on it) and the mode/threshold/cap that
                        # actually rejected this molecule are added next to it.
                        "max_strain_kcal": self.config.max_strain_kcal,
                        "strain_mode": row.get("strain_mode") or self.config.strain_mode,
                        "strain_threshold": row.get("strain_threshold")
                        if row.get("strain_threshold") is not None
                        else self.config.strain_threshold_for(chemotype),
                        "strain_hard_cap": row.get("strain_hard_cap")
                        if row.get("strain_hard_cap") is not None
                        else self.config.strain_cap_for(chemotype),
                        "chemotype": chemotype,
                        "reason": row.get("strain_reject_reason") or "strain_above_threshold",
                    },
                    tier=2,
                )

        if not self.config.enable_tiered_funnel:
            return converged

        # Apply Tier 2 keep ratio (default 2% of original ready library)
        n_base = len(self.ligand_dict)
        keep_ratio = self.config.tier2_keep_ratio
        k = max(1, min(len(converged), math.ceil(n_base * keep_ratio)))
        k = min(k, self.config.tier2_max_candidates)
        if keep_ratio >= 1.0 and len(converged) > self.config.tier2_max_candidates:
            log.warning(
                "tier2 ratio 1.0 requested but %d candidates > max_candidates %d; "
                "raise --tier2-max or rely on --report-all",
                len(converged),
                self.config.tier2_max_candidates,
            )
        passed = converged[:k]
        tcm_mode = bool(getattr(self.config, "tcm_mode", False))
        tcm_track = str(getattr(self.config, "tcm_track", TCM_TRACK_DUAL) or TCM_TRACK_DUAL)
        tcm_quota = float(getattr(self.config, "tcm_track_quota", 0.0) or 0.0)
        if tcm_mode and (tcm_track != TCM_TRACK_DUAL or tcm_quota > 0.0):
            passed, track_reps = select_with_tcm_track_quota(
                converged,
                k,
                tcm_track=tcm_track,
                quota=tcm_quota,
                affinity_key="affinity_mean",
            )
            self._track_rep_ids = track_reps
        # P0a-3: the ratio/max-cap survivors cut here are ``tier2_ratio`` losses.
        passed_ids = {r["ligand"].id for r in passed}
        for rank, row in enumerate(converged, start=1):
            lig_id = row["ligand"].id
            if lig_id in passed_ids:
                continue
            self._record_eliminated(
                lig_id,
                "tier2_ratio",
                {
                    "sile": round(float(row.get("sile", 0.0)), 6),
                    "rank": rank,
                    "kept": k,
                    "n_converged": len(converged),
                    "tier2_keep_ratio": keep_ratio,
                    "tier2_max_candidates": self.config.tier2_max_candidates,
                },
                tier=2,
            )
        log.info("Tier 2 complete: %d/%d passed convergence & cutoff (k=%d)", len(passed), total, k)
        if not self._cancel_requested and self._scratch_policy() != SCRATCH_POLICY_KEEP:
            archive = self._pose_archive_instance()
            for row in tier2_results:
                lig_id = row["ligand"].id
                if lig_id in passed_ids:
                    continue
                seed_affs = list(row.get("seed_affinities") or [])
                for idx_s, s_dir in enumerate(row.get("seed_run_dirs") or []):
                    seed_val = seeds[idx_s] if idx_s < len(seeds) else None
                    aff_val = seed_affs[idx_s] if idx_s < len(seed_affs) else None
                    p_file = _find_pose_file_in_dir(s_dir, lig_id)
                    archive.archive_and_clean_dir(
                        tier=2,
                        ligand_id=lig_id,
                        scratch_dir=s_dir,
                        pose_file=p_file,
                        seed=seed_val,
                        affinity=(aff_val if _affinity_is_physical(aff_val) else None),
                    )
                safe_rmtree(tier2_dir / f"dock_{lig_id}", root_guard=self.out_dir)
        return passed

    # --- Tier 2 helpers -----------------------------------------------------

    def _tier2_row_is_usable(self, row: dict[str, Any]) -> bool:
        """May this tier-2 row be ranked/converged at all?

        Requires a physical mean (``dG <= 0``) **and** that the ligand is not in
        ``_dock_failed_ids``.  The second half matters for mixed-seed results: a
        ligand whose seeds were ``[-8.0, +2.0, -8.1]`` keeps a physical mean, but
        the positive seed already made it a failed dock (contract §三), so it must
        not converge, rank by SILE, or be resurrected by the fallback pool.
        """
        lig_id = str(row["ligand"].id)
        return (
            _affinity_is_physical(row.get("affinity_mean")) and lig_id not in self._dock_failed_ids
        )

    def _tier2_seed_from_dock_result(
        self,
        lig: PreparedLigand,
        dock_res: DockResult | None,
        fallback_dir: Path,
    ) -> tuple[float, Chem.Mol | None, Path | None]:
        """Converts one seed's DockResult into (affinity, restored pose, pose path)."""
        if dock_res is None or not dock_res.poses:
            return 999.0, None, None
        affinity = float(dock_res.top_affinity)
        run_dir = Path(dock_res.run_dir) if dock_res.run_dir else fallback_dir
        pose_file = _find_pose_file_in_dir(run_dir, lig.id)
        if pose_file is None:
            pose_file = _find_pose_file_in_dir(fallback_dir, lig.id)
        pose_mol = load_pose_mol(pose_file) if pose_file is not None else None
        # Restore bond orders/aromaticity *before* RMSD & strain evaluation so both
        # the docked energy and the global-minimum baseline share one force field
        # (Task Fix 3.2.1 / P1-3).
        restored = restore_pose_mol_with_template(pose_mol, lig.smiles)
        return affinity, restored, pose_file

    def _evaluate_tier2_ligand(
        self,
        lig: PreparedLigand,
        tier1_row: dict[str, Any],
        lig_t2_dir: Path,
        seed_dirs: list[str],
        affinities: list[float],
        poses_mols: list[Chem.Mol | None],
        pose_files: list[Path | None],
    ) -> dict[str, Any]:
        """Computes convergence, strain-corrected affinity and efficiencies for Tier 2."""
        # P0a-3: a positive seed affinity is a failed dock - it must not enter the
        # multi-seed mean/std, the convergence test or the strain-corrected SILE.
        default_sd = seed_dirs[-1] if seed_dirs else str(lig_t2_dir)
        valid_pairs = [
            (
                orig_idx,
                a,
                poses_mols[orig_idx] if orig_idx < len(poses_mols) else None,
                seed_dirs[orig_idx] if orig_idx < len(seed_dirs) else default_sd,
            )
            for orig_idx, a in enumerate(affinities)
            if _affinity_is_physical(a)
        ]
        valid_affs = [a for _idx, a, _m, _sd in valid_pairs]
        # Poses are paired with their own affinity, so the strain is measured on a
        # *physical* seed instead of whichever pose happens to be seed 0.
        valid_mols = [m for _idx, _a, m, _sd in valid_pairs if m is not None]
        configured_seeds = list(getattr(self.config, "tier2_seeds", []) or [])
        distinct_configured_seeds = len({int(s) for s in configured_seeds if s is not None})
        valid_seed_labels: list[int] | None = None
        parsed_seeds: list[int] = []
        for orig_idx, _a, m, _sd in valid_pairs:
            if m is None:
                continue
            if orig_idx < len(configured_seeds):
                parsed_seeds.append(int(configured_seeds[orig_idx]))
            else:
                parsed_seeds.append(orig_idx)
        if len(parsed_seeds) == len(valid_mols):
            valid_seed_labels = parsed_seeds

        # "Positive affinity = failed dock" applies to the *ligand*, not only to
        # the seeds it is averaged over: one unphysical seed means the engine
        # produced a non-result for this molecule, so it must not converge, rank
        # by SILE or be resurrected by the tier-2 fallback (contract §三).
        positive_seeds = [
            a
            for a in affinities
            if a is not None and _tier1_affinity_is_valid(a) and a > FULL_LIBRARY_AFFINITY_MAX
        ]
        has_unphysical_seed = bool(positive_seeds)
        if has_unphysical_seed:
            self._mark_dock_failed(lig.id, reason="unphysical_positive")
            log.warning(
                "Tier 2: %s produced %d/%d positive seed affinity(ies) (max %.3f); "
                "recorded as dock_failed and excluded from convergence/SILE",
                lig.id,
                len(positive_seeds),
                len(affinities),
                max(positive_seeds),
            )

        if valid_affs:
            conv_kwargs: dict[str, Any] = {
                "max_sigma_dG": self.config.max_sigma_dG,
                "max_rmsd_seed": self.config.max_rmsd_seed,
            }
            if distinct_configured_seeds >= 2:
                conv_kwargs["min_distinct_seeds"] = distinct_configured_seeds
                if valid_seed_labels is not None:
                    conv_kwargs["seeds"] = valid_seed_labels
            mean_aff, std_aff, mean_rmsd, is_conv = compute_multiseed_convergence(
                valid_mols,
                valid_affs,
                **conv_kwargs,
            )
        else:
            mean_aff, std_aff, mean_rmsd, is_conv = 999.0, 0.0, 999.0, False
            self._mark_dock_failed(
                lig.id,
                reason="unphysical_positive" if has_unphysical_seed else "sentinel_or_missing_pose",
            )

        # Conformational strain & strain-corrected affinity (Task Fix 3.2.1).
        # P1-9 tiers the decision instead of vetoing at the advisory line: the
        # chemotype-resolved threshold/cap and the mode decide whether the pose
        # leaves the funnel, while ``corr_aff`` stays the affinity SILE consumes in
        # *both* modes (a penalty mode that stopped feeding the corrected affinity
        # into SILE would be a no-op wearing a new flag).
        #
        # Measured basis and the counter-evidence that must travel with the
        # ``penalty`` default ("a hard strain veto deletes a whole chemotype" is a
        # size/flexibility artefact, but removing the veto rescues exactly ONE
        # glycoside and the real bottleneck is the SILE size bias) are documented
        # on ``ScreeningConfig.strain_mode`` and in
        # ``scoring_rigor.evaluate_strain_verdict``.
        chemotype = classify_chemotype(lig, lig.id)
        strain_threshold = self.config.strain_threshold_for(chemotype)
        strain_cap = self.config.strain_cap_for(chemotype)
        is_strain_ok = True
        strain_e = 0.0
        corr_aff: float | None = None
        strain_reject_reason: str | None = None
        strain_above_threshold = False
        # The cap that was actually in force for this decision.  In ``veto`` mode
        # the verdict collapses it onto the threshold, so reporting the configured
        # 16 kcal/mol there would describe a bound the run never used.
        strain_cap_effective = strain_cap
        if valid_mols:
            top_mol = valid_mols[0]
            min_e = lig.min_energy_kcal or (
                lig.qc_profile.min_energy_kcal if lig.qc_profile else None
            )
            try:
                strain_solvent = str(getattr(self.config, "strain_solvent", "obc2") or "obc2")
                strain_e, corr_aff, is_high_strain, _strain_method, soft_exempt = (
                    evaluate_solvent_strain(
                        top_mol,
                        global_min_energy=min_e,
                        affinity=mean_aff,
                        high_strain_threshold=strain_threshold,
                        strain_solvent=strain_solvent,
                        strain_mode=self.config.strain_mode,
                        chemotype=chemotype,
                    )
                )
                # Only a pose whose atoms really are the ligand atoms may *reject*
                # a candidate on strain grounds: a chemically incompatible
                # placeholder pose would otherwise produce a bogus high-strain veto.
                pose_real = pose_coords_are_real(top_mol)
                verdict = evaluate_strain_verdict(
                    strain_e,
                    mode=self.config.strain_mode,
                    threshold=strain_threshold,
                    hard_cap=strain_cap,
                    pose_is_real=pose_real,
                    soft_exempt=soft_exempt,
                )
                # ``is_high_strain`` is kept in the picture so the P0 veto path
                # stays bit-identical: in ``veto`` mode it is the same predicate,
                # and a future threshold source that disagrees with the returned
                # flag must not silently stop vetoing.
                is_strain_ok = verdict.is_strain_ok and not (
                    verdict.mode == STRAIN_MODE_VETO and pose_real and is_high_strain
                )
                strain_reject_reason = verdict.reason
                strain_above_threshold = verdict.above_threshold
                strain_cap_effective = verdict.hard_cap
                if not is_strain_ok:
                    log.info(
                        "Tier 2: %s rejected on strain (ΔE=%.2f, mode=%s, "
                        "threshold=%.2f, hard_cap=%.2f, chemotype=%s)",
                        lig.id,
                        strain_e,
                        verdict.mode,
                        strain_threshold,
                        strain_cap,
                        chemotype,
                    )
                elif strain_above_threshold:
                    log.info(
                        "Tier 2: %s kept with a strain penalty (ΔE=%.2f > threshold "
                        "%.2f, hard_cap %.2f, chemotype=%s)",
                        lig.id,
                        strain_e,
                        strain_threshold,
                        strain_cap,
                        chemotype,
                    )
            except Exception as exc:  # 降级兜底 - strain QC is best effort
                log.warning("Strain energy calculation failed for %s: %s", lig.id, exc)

        # The strain penalty must actually drive the SILE ranking (P0-2.1).
        eff_affinity = corr_aff if corr_aff is not None else mean_aff
        n_heavy = self._get_heavy_atom_count(lig)
        clogp = getattr(lig.qc_profile, "clogp", None) if lig.qc_profile else None
        effs = self._ligand_efficiencies(eff_affinity, n_heavy, clogp)
        new_sile = float(effs["sile"] or tier1_row.get("sile", 0.0))

        best_pose_path: str | None = None
        for pose_file in pose_files:  # seed[0] is the primary seed: preferred delivery
            if pose_file is not None:
                best_pose_path = str(pose_file)
                break
        affinity_seed0 = (
            affinities[0] if affinities and _affinity_is_physical(affinities[0]) else None
        )

        # P0a-3: persist the values the tier-2 decision used (strain, corrected
        # affinity, strain verdict, SILE/LE/n_heavy) - without them the MKK4
        # post-mortem could not tell strain from convergence from the ratio cut.
        self.checkpoint.record_tier2(
            ligand_id=lig.id,
            affinity_mean=mean_aff,
            affinity_std=std_aff,
            pose_rmsd_seed=mean_rmsd,
            is_converged=is_conv,
            seed_affinities=affinities,
            seed_run_dirs=seed_dirs,
            strain_energy=strain_e,
            affinity_corrected=corr_aff,
            is_strain_ok=is_strain_ok,
            sile=new_sile,
            le=float(effs["le"] or 0.0),
            n_heavy=n_heavy,
            has_unphysical_seed=has_unphysical_seed,
            # P1-9: persist the resolved strain policy so a resume reproduces the
            # same tier-2 verdict instead of re-deriving it from the live config.
            chemotype=chemotype,
            strain_mode=self.config.strain_mode,
            strain_threshold=strain_threshold,
            strain_hard_cap=strain_cap_effective,
        )

        return {
            "ligand": lig,
            "affinity_mean": mean_aff,
            "affinity_std": std_aff,
            "pose_rmsd_seed": mean_rmsd,
            "is_converged": is_conv,
            "is_strain_ok": is_strain_ok,
            "strain_energy": strain_e,
            # P1-9: persist *why* the strain decision went the way it did, so the
            # ledger, the report and a later audit all see the threshold/cap/mode
            # that actually applied to this chemotype.
            "chemotype": chemotype,
            "strain_mode": self.config.strain_mode,
            "strain_threshold": strain_threshold,
            "strain_hard_cap": strain_cap_effective,
            "strain_reject_reason": strain_reject_reason,
            "strain_above_threshold": strain_above_threshold,
            "affinity_corrected": corr_aff,
            "affinity_seed0": affinity_seed0,
            "seed_affinities": affinities,
            "seed_run_dirs": seed_dirs,
            "sile": new_sile,
            "le": float(effs["le"] or 0.0),
            "lle": float(effs["lle"] or 0.0),
            "run_dir": seed_dirs[0] if seed_dirs else str(lig_t2_dir),
            "best_pose_path": best_pose_path,
        }

    def _run_tier2_workers(
        self,
        pending: list[dict[str, Any]],
        tier2_dir: Path,
        results: list[dict[str, Any]],
        total: int,
        t_start: float,
        box: Box,
        seeds: list[int],
        cpu_per_job: int,
    ) -> None:
        """CPU path: per-ligand multi-seed docking across the worker thread pool."""
        workers = calculate_cpu_workers(self.config.cpu, self.cpu_per_job, len(pending))[0]

        def _do_multiseed(row: dict[str, Any]) -> dict[str, Any]:
            lig = row["ligand"]
            self._abort_gate()  # hard abort re-raises; cancel -> _CooperativeCancel
            lig_t2_dir = tier2_dir / f"dock_{lig.id}"
            lig_t2_dir.mkdir(parents=True, exist_ok=True)
            affinities: list[float] = []
            poses_mols: list[Chem.Mol | None] = []
            seed_dirs: list[str] = []
            pose_files: list[Path | None] = []
            for seed in seeds:
                self._abort_gate()
                seed_dir = lig_t2_dir / f"seed_{seed}"
                seed_dir.mkdir(parents=True, exist_ok=True)
                seed_dirs.append(str(seed_dir))
                params = DockParams(
                    exhaustiveness=8, num_modes=9, cpu=cpu_per_job, scoring="vina", seed=seed
                )
                try:
                    dock_res = self._dock_single_safe(lig, box, params, seed_dir)
                except BaseException as exc:
                    self._record_hard_abort(exc, lig.id)
                    self._cancel_requested = True
                    raise
                affinity, pose_mol, pose_file = self._tier2_seed_from_dock_result(
                    lig, dock_res, seed_dir
                )
                affinities.append(affinity)
                poses_mols.append(pose_mol)
                pose_files.append(pose_file)
            return self._evaluate_tier2_ligand(
                lig, row, lig_t2_dir, seed_dirs, affinities, poses_mols, pose_files
            )

        with ThreadPoolExecutor(max_workers=workers) as executor:
            fut_map = {executor.submit(_do_multiseed, r): r for r in pending}
            for fut in as_completed(fut_map):
                row = fut_map[fut]
                try:
                    results.append(fut.result())
                except (KeyboardInterrupt, SystemExit, GeneratorExit) as exc:
                    self._record_hard_abort(exc, row["ligand"].id)
                    self._cancel_requested = True
                    self._mark_dock_failed(row["ligand"].id)
                    executor.shutdown(wait=False, cancel_futures=True)
                    break
                except _CooperativeCancel:
                    self._cancel_requested = True
                    break
                except Exception as exc:  # 降级兜底 - isolate one ligand's failure
                    self._mark_dock_failed(row["ligand"].id)
                    log.warning("Tier 2 error on %s: %s", row["ligand"].id, exc)
                if self._cancel_requested:
                    break
                self._emit_progress(
                    2,
                    "Tier 2: SP Balanced Multi-Seed",
                    len(results),
                    total,
                    row["ligand"].id,
                    t_start,
                )
        self._raise_pending_abort()

    def _run_tier2_batch(
        self,
        pending: list[dict[str, Any]],
        tier2_dir: Path,
        results: list[dict[str, Any]],
        total: int,
        t_start: float,
        box: Box,
        seeds: list[int],
    ) -> None:
        """GPU path: one chunked native ``dock_batch()`` call per random seed (P1-4)."""
        accumulated: dict[str, dict[str, Any]] = {
            row["ligand"].id: {
                "row": row,
                "lig_t2_dir": tier2_dir / f"dock_{row['ligand'].id}",
                "affinities": [],
                "poses_mols": [],
                "seed_dirs": [],
                "pose_files": [],
            }
            for row in pending
        }

        for seed in seeds:
            for chunk_idx in range(0, len(pending), self.batch_size):
                if self._cancel_requested:
                    break
                chunk = pending[chunk_idx : chunk_idx + self.batch_size]
                batch_dir = tier2_dir / f"seed_{seed}" / f"batch_{chunk_idx // self.batch_size}"
                batch_dir.mkdir(parents=True, exist_ok=True)
                batch_tuples = [(row["ligand"].id, Path(row["ligand"].pdbqt_path)) for row in chunk]
                params = DockParams(exhaustiveness=8, num_modes=9, scoring="vina", seed=seed)
                try:
                    # P0b-6: same routing as tier 1, per seed.
                    batch_res = self._dock_batch_routed(
                        [row["ligand"] for row in chunk], batch_dir, box, params
                    )
                except Exception as exc:  # 降级兜底 - isolate batch failure per seed
                    log.warning("Tier 2 dock_batch (seed=%s) failed: %s", seed, exc)
                    batch_res = self._salvage_batch_results(batch_tuples, batch_dir, box, params)
                for row in chunk:
                    lig = row["ligand"]
                    bucket = accumulated[lig.id]
                    seed_dir = batch_dir / f"dock_{lig.id}"
                    seed_dir.mkdir(parents=True, exist_ok=True)
                    bucket["seed_dirs"].append(str(seed_dir))
                    affinity, pose_mol, pose_file = self._tier2_seed_from_dock_result(
                        lig, batch_res.get(lig.id), batch_dir
                    )
                    bucket["affinities"].append(affinity)
                    bucket["poses_mols"].append(pose_mol)
                    bucket["pose_files"].append(pose_file)

        for bucket in accumulated.values():
            if self._cancel_requested:
                break
            lig = bucket["row"]["ligand"]
            try:
                results.append(
                    self._evaluate_tier2_ligand(
                        lig,
                        bucket["row"],
                        bucket["lig_t2_dir"],
                        bucket["seed_dirs"],
                        bucket["affinities"],
                        bucket["poses_mols"],
                        bucket["pose_files"],
                    )
                )
            except Exception as exc:  # 降级兜底 - isolate one ligand's failure
                self._mark_dock_failed(lig.id)
                log.warning("Tier 2 (batch) error on %s: %s", lig.id, exc)
            self._emit_progress(
                2, "Tier 2: SP Balanced GPU Batch", len(results), total, lig.id, t_start
            )

    # -----------------------------------------------------------------------
    # Tier 3 Implementation
    # -----------------------------------------------------------------------

    def _run_tier3(
        self,
        tier2_passed: list[dict[str, Any]],
        completed: dict[str, dict[str, Any]],
    ) -> list[ScreeningCandidateRow]:
        """Tier 3: XP Rescoring, MMFF94s strain, GNINA CNN score, ECR ranking & clustering."""
        tier3_dir = self.out_dir / "tier3"
        tier3_dir.mkdir(parents=True, exist_ok=True)
        total = len(tier2_passed)
        t_start = time.time()

        candidates: list[ScreeningCandidateRow] = []
        pending_items: list[dict[str, Any]] = []

        # 1. Recover completed from checkpoint
        for r in tier2_passed:
            lig = r["ligand"]
            if lig.id in completed:
                c_data = completed[lig.id].get("candidate", {})
                try:
                    recovered = ScreeningCandidateRow(**c_data)
                except Exception:
                    pending_items.append(r)
                    continue
                # P0a-3: a candidate restored from an older checkpoint with a
                # positive affinity is a failed dock; it must not re-enter the
                # final table just because the checkpoint says tier 3.
                if self._reject_unphysical_affinity(lig.id, recovered.affinity_mean):
                    continue
                # P0a-4: re-run the pose gate on resume.  A checkpoint written by an
                # older run (or under --posecheck-gate warn) must not let a broken
                # pose bypass the gate just because it is already "a candidate".
                blocking_alert = self._gate_resumed_candidate(lig, recovered)
                if blocking_alert is not None:
                    self._record_posecheck_gated(
                        lig.id,
                        blocking_alert,
                        tier=3,
                        detail={
                            "resumed": True,
                            "affinity_mean": round(float(recovered.affinity_mean), 3),
                        },
                    )
                    continue
                candidates.append(recovered)
            else:
                pending_items.append(r)

        log.info(
            "Tier 3: %d completed from checkpoint, %d pending", len(candidates), len(pending_items)
        )
        # P1-11: the PLIP budget is a *run-level* Top-N, not a per-resume-session
        # count.  Candidates restored from the checkpoint already occupy their
        # slots (their PLIP columns are whatever the checkpoint recorded - a
        # resume never re-runs PLIP, same rule as re-adjudicating strain), so the
        # pending items start counting after them.
        n_recovered = len(candidates)

        # Check GNINA availability once. The probe itself may fail (broken install,
        # missing GPU): that is a *configuration* fact the user can see through
        # /api/engines, so it is logged once instead of being stamped on every
        # candidate row. Per-row GNINA_RESCORE_UNAVAILABLE / GNINA_CNN_MISSING
        # markers are reserved for runs that were actually attempted (GN-08/GN-03).
        gnina_eng: DockEngine | None = None
        if self.config.enable_gnina_rescore:
            try:
                g = _sr_hook("get_engine", get_engine)("gnina")
                if g is not None:
                    ok, why = g.is_available()
                    if ok:
                        gnina_eng = g
                    else:
                        log.warning(
                            "Tier 3: GNINA CNN rescore enabled but engine unavailable: %s", why
                        )
                else:
                    log.warning("Tier 3: GNINA CNN rescore enabled but no gnina engine registered")
            except Exception as exc:  # 降级兜底 - 探测失败必须留痕，不得静默跳过
                log.warning("Tier 3: GNINA availability probe failed: %s", exc)

        # 2. Evaluate rigor properties on pending items
        pending_ids = [r["ligand"].id for r in pending_items]
        for item_index, r in enumerate(pending_items):
            if self._cancel_requested:
                break
            lig = r["ligand"]
            run_dir = Path(r.get("run_dir") or self.out_dir / "tier3" / f"dock_{lig.id}")
            top_pose_file = (
                Path(r["best_pose_path"])
                if r.get("best_pose_path")
                else _find_pose_file_in_dir(run_dir, lig.id)
            )
            pose_mol, top_pose_file = self._restore_pose_for_ligand(lig, top_pose_file)

            # A. Strain energy (bond orders restored above: one force field for both
            #    the docked pose and the relaxed global-minimum baseline)
            min_energy = lig.min_energy_kcal
            if min_energy is None and lig.qc_profile:
                min_energy = lig.qc_profile.min_energy_kcal

            strain_e = 0.0
            corr_aff: float | None = None
            strain_method = ""
            strain_tiering_alert: str | None = None
            tier3_chemotype = classify_chemotype(lig, lig.id)
            tier3_threshold = self.config.strain_threshold_for(tier3_chemotype)
            if pose_mol is not None:
                soft_exempt = False
                strain_solvent = str(getattr(self.config, "strain_solvent", "obc2") or "obc2")
                try:
                    strain_e, corr_aff, _, strain_method, soft_exempt = evaluate_solvent_strain(
                        pose_mol,
                        global_min_energy=min_energy,
                        affinity=r["affinity_mean"],
                        high_strain_threshold=tier3_threshold,
                        strain_solvent=strain_solvent,
                        strain_mode=self.config.strain_mode,
                        chemotype=tier3_chemotype,
                    )
                except Exception as exc:
                    log.warning("Strain energy calculation failed for %s: %s", lig.id, exc)
                pose_real = pose_coords_are_real(pose_mol)
                if not pose_real:
                    log.debug(
                        "Tier 3 strain for %s computed on a template-anchored conformer "
                        "(pose was not template-restorable); reporting only, no veto",
                        lig.id,
                    )
                # P1-9: a candidate that only survived because the strain was
                # penalised instead of vetoed must say so in the delivered table.
                # Otherwise "kept" and "clean" would look identical to a reader.
                tier3_verdict = evaluate_strain_verdict(
                    strain_e,
                    mode=self.config.strain_mode,
                    threshold=tier3_threshold,
                    hard_cap=self.config.strain_cap_for(tier3_chemotype),
                    pose_is_real=pose_real,
                    soft_exempt=soft_exempt,
                )
                if soft_exempt and strain_e > tier3_threshold:
                    strain_tiering_alert = (
                        "STRAIN_ENERGY_SOFT: ΔE_strain="
                        f"{strain_e:.2f} kcal/mol（{strain_method} 糖苷/多羟基软豁免，"
                        f"chemotype={tier3_chemotype}）"
                    )
                elif tier3_verdict.above_threshold:
                    _tier3_cap = tier3_verdict.hard_cap
                    strain_tiering_alert = (
                        "STRAIN_PENALIZED: ΔE_strain="
                        f"{strain_e:.2f} kcal/mol 超过阈值 {tier3_threshold:.2f}，"
                        "已按张力修正后亲和力参与 SILE 排序但未否决"
                        f"（strain_mode=penalty，hard_cap={_tier3_cap:.2f}，"
                        f"chemotype={tier3_chemotype}）"
                    )

            # B. Ligand efficiencies on the strain-corrected affinity (P0-2.1)
            eff_affinity = corr_aff if corr_aff is not None else r["affinity_mean"]
            n_heavy = self._get_heavy_atom_count(lig)
            clogp = getattr(lig.qc_profile, "clogp", None) if lig.qc_profile else None
            effs = self._ligand_efficiencies(eff_affinity, n_heavy, clogp)

            # C. Anchor residues match (P1-11: contact / hbond / typed)
            #
            # Deferred to step G below: the interaction analysis must only run for
            # a pose that already passed the PoseCheck gate (F), otherwise a
            # rejected pose would pay for a multi-second PLIP subprocess.  The
            # variables are declared here so the row assembly sees one definition.
            plip_counts: dict[str, int] | None = None
            plip_motif_score: float | None = None
            plip_bidentate_hit: bool | None = None
            plip_matched_motifs = ""
            analysis = None
            analysis_degraded: str | None = None
            anchor_degraded: str | None = None
            anchor_ratio = 1.0
            anchor_mode = str(getattr(self.config, "anchor_mode", "contact") or "contact")
            typed_anchors = list(getattr(self.config, "anchor_typed", None) or [])
            try:
                _plip_top_n = int(getattr(self.config, "plip_tier3_top_n", 100) or 0)
            except (TypeError, ValueError):
                _plip_top_n = 100
            # Cost bound: only the first ``plip_tier3_top_n`` Tier-3 candidates
            # (already the top ``tier2_max_candidates`` by SILE) get the PLIP
            # subprocess.  With the production default (tier2_max=100,
            # plip_tier3_top_n=100) that is exactly "Top <= 100".
            plip_requested = self._plip_tier3_enabled() and (n_recovered + item_index) < _plip_top_n

            # D. GNINA CNN score rescore: in-place refinement of the *verified* Tier 2
            #    pose (--minimize) instead of a fresh low-exhaustiveness global search.
            #    A failed rescore is a scientific degradation, never a silent skip:
            #    gnina_cnn_rescore() hands back a marker that lands in the candidate
            #    Alerts column (GN-08/GN-03).
            #
            #    P0b-6: GNINA cannot read a `G0`/`CG0` PDBQT, so a Meeko-rebuilt
            #    pose is handed over as the closed-ring SDF (the staging rule keeps
            #    the `.sdf` extension).  GNINA's *output* pose is deliberately NOT
            #    adopted: it re-orders atoms and can drop a ring bond, so the
            #    delivered pose stays the docked one that the P0a-4 gate measured.
            #    Adopting it would require the template coordinate mapping first.
            cnn_score: float | None = None
            cnn_affinity: float | None = None
            gnina_degraded: str | None = None
            gnina_ligand = top_pose_file
            if lig.id in self._meeko_reconstructed_ids and pose_mol is not None:
                gnina_ligand = write_closed_ring_sdf(pose_mol, run_dir / f"pose_{lig.id}_gnina.sdf")
            if gnina_eng is not None and pose_mol is not None:
                # An unmeasurable pose is not worth a GPU rescore: the gate rejects
                # it either way, and GNINA must never be handed a G0 PDBQT.
                cnn_score, cnn_affinity, gnina_degraded = _sr_hook(
                    "gnina_cnn_rescore", gnina_cnn_rescore
                )(
                    gnina_eng,
                    self.receptor_pdbqt,
                    lig.id,
                    gnina_ligand,
                    self.config.box,
                    run_dir,
                    reference_smiles=getattr(lig, "smiles", None),
                )

            # E. Assemble Candidate Row
            alerts: list[str] = []
            if lig.qc_profile:
                alerts.extend(lig.qc_profile.pains_alerts)
                alerts.extend(lig.qc_profile.tcm_warnings)
            if gnina_degraded:
                alerts.append(gnina_degraded)
            if r.get("qc_fallback_warning"):
                alerts.append(
                    "HIGH_STRAIN_UNCONVERGED_FALLBACK: 无任何分子通过多 seed 收敛/张力能 "
                    "QC，已按惩罚后 SILE 降级保留该分子，请人工复核构象真实性"
                )
            if strain_tiering_alert:
                alerts.append(strain_tiering_alert)

            smi = lig.smiles or ""
            if not smi and pose_mol is not None:
                try:
                    smi = Chem.MolToSmiles(Chem.RemoveHs(pose_mol))
                except Exception:
                    smi = ""

            # F. Real PoseBusters / builtin geometry QC (P1-5)
            posebusters_ok, qc_alerts = self._pose_geometry_qc(lig.id, pose_mol, run_dir)
            alerts.extend(qc_alerts)
            # P0a-4 bond-length gate: a broken pose is eliminated here, before
            # ECR/clustering and before the final table (posecheck_gate="warn"
            # keeps the previous alert-only behaviour).
            blocking_alert = self._posecheck_gate_blocks(qc_alerts)
            if blocking_alert is not None:
                self._record_posecheck_gated(
                    lig.id,
                    blocking_alert,
                    tier=3,
                    detail={
                        "affinity_mean": round(float(r["affinity_mean"]), 3),
                        "strain_energy": round(strain_e, 3),
                    },
                )
                continue

            # G. Interaction analysis + anchor verdict (P1-11), after the pose gate.
            #
            # The analysis runs *once* per surviving candidate and serves both the
            # anchor verdict and the four PLIP_* counters.  Failure policy:
            #
            #   * PLIP unavailable/failed -> the anchor verdict degrades to the P0
            #     ``contact`` rule and the degradation is written to ``Alerts``;
            #     contact results are NEVER labelled hbond/typed.
            #   * the four ``PLIP_*`` columns stay ``None`` (empty CSV cells) in
            #     every degraded case - a measured 0 and "not measured" differ.
            if pose_mol is not None and plip_requested:
                analysis = self._analyse_tier3_interactions(lig.id, pose_mol, run_dir)
                if analysis is None:
                    analysis_degraded = marker(PLIP_UNAVAILABLE, "PLIP 分析未产生结果")
                elif str(getattr(analysis, "source", "builtin")) != "plip":
                    # Builtin geometry ran instead of PLIP: usable as a geometric
                    # interaction list, but it is not a PLIP measurement, so the
                    # four columns stay empty.
                    detail = "; ".join(getattr(analysis, "warnings", None) or []) or "PLIP 不可用"
                    analysis_degraded = marker(PLIP_UNAVAILABLE, detail[:240])
                else:
                    plip_interactions = list(getattr(analysis, "interactions", []) or [])
                    plip_counts = count_plip_interactions(
                        plip_interactions,
                        self.config.anchor_residues,
                    )
                    motif_specs = getattr(self.config, "anchor_motifs", None) or []
                    if motif_specs:
                        plip_motif_score, plip_bidentate_hit, plip_matched_motifs = (
                            evaluate_anchor_motifs(plip_interactions, motif_specs)
                        )

            # Effective anchor mode.  A semantic mode (``hbond`` / ``typed``)
            # promises *interaction-typed* evidence; when that evidence is missing
            # the verdict must fall back to the P0 4 Å contact rule and say so.
            # Contact results are never relabelled as hbond/typed.
            #
            # "Missing" covers three cases, all of them explicit in Alerts:
            #   * the PLIP pass was out of scope (after ``plip_tier3_top_n`` /
            #     disabled) -> no interaction list at all;
            #   * PLIP failed and no builtin analysis exists -> no list;
            #   * PLIP failed and the builtin geometry fallback produced a list.
            #     That list is a *geometric approximation*, not PLIP chemistry -
            #     the contract says a degraded run must degrade to contact for a
            #     semantic mode, so the builtin list is deliberately NOT used to
            #     certify a typed verdict either.
            effective_anchor_mode = anchor_mode
            semantic_degraded = anchor_mode in ("hbond", "typed") and (
                not plip_requested or analysis_degraded is not None
            )
            if semantic_degraded:
                effective_anchor_mode = "contact"
                if not plip_requested:
                    reason = (
                        "PLIP 未运行（本候选不在 PLIP Top-N 内 "
                        f"plip_tier3_top_n={_plip_top_n}，或 --no-plip-tier3 关闭）"
                    )
                else:
                    reason = f"PLIP 不可用或分析失败（{analysis_degraded}）"
                anchor_degraded = marker(
                    ANCHOR_MODE_DEGRADED,
                    f"anchor_mode={anchor_mode} 降级为 contact 4Å 接触判定：{reason}；"
                    "本次 anchor_match_ratio 不是 typed 语义",
                )
            anchor_ratio = evaluate_anchor_match(
                self.protein_pdb or self.receptor_pdbqt,
                pose_mol,
                self.config.anchor_residues,
                mode=effective_anchor_mode,
                interactions=(
                    list(getattr(analysis, "interactions", []) or [])
                    if analysis is not None
                    else None
                ),
                typed_anchors=typed_anchors,
            )
            # P1-11: a degraded PLIP analysis is visible on every affected row.
            # "PLIP_* columns empty" alone would not tell a reader *why*.
            if analysis_degraded:
                alerts.append(analysis_degraded)
            if anchor_degraded:
                alerts.append(anchor_degraded)

            staged_pose_path = top_pose_file
            if top_pose_file is not None and Path(top_pose_file).is_file():
                poses_stage_dir = self.out_dir / "poses"
                poses_stage_dir.mkdir(parents=True, exist_ok=True)
                dest_pdbqt = poses_stage_dir / f"pose_{lig.id}.pdbqt"
                try:
                    if Path(top_pose_file).resolve() != dest_pdbqt.resolve():
                        shutil.copyfile(top_pose_file, dest_pdbqt)
                    staged_pose_path = dest_pdbqt
                except OSError:
                    staged_pose_path = top_pose_file

            cand = ScreeningCandidateRow(
                rank=0,
                ligand_id=lig.id,
                ligand_name=lig.name or lig.id,
                derivative_type=getattr(lig, "derivative_type", "original"),
                parent_id=getattr(lig, "parent_id", None),
                smiles=smi,
                affinity_mean=round(r["affinity_mean"], 3),
                affinity_std=round(r["affinity_std"], 3),
                affinity_seed0=(
                    round(r["affinity_seed0"], 3) if r.get("affinity_seed0") is not None else None
                ),
                pose_rmsd_seed=round(r["pose_rmsd_seed"], 3)
                if r["pose_rmsd_seed"] is not None
                else None,
                le=float(effs["le"] or 0.0),
                sile=float(effs["sile"] or 0.0),
                lle=float(effs["lle"] or 0.0),
                strain_energy=round(strain_e, 3),
                affinity_corrected=round(corr_aff, 3) if corr_aff is not None else None,
                cnn_score=cnn_score,
                cnn_affinity=cnn_affinity,
                anchor_match_ratio=anchor_ratio,
                posebusters_ok=posebusters_ok,
                # P1-11: ``None`` (not 0) when PLIP never measured this pose - the
                # exporter writes an empty cell and the reader must not see a fake
                # "0 hydrogen bonds".
                plip_hbonds=None if plip_counts is None else plip_counts["hbonds"],
                plip_anchor_hbonds=None if plip_counts is None else plip_counts["anchor_hbonds"],
                plip_hydrophobic=None if plip_counts is None else plip_counts["hydrophobic"],
                plip_pi_salt_bridge=None if plip_counts is None else plip_counts["pi_salt_bridge"],
                strain_method=strain_method,
                geometry_defect_gate=geometry_defect_gate_status(alerts),
                plip_motif_score=plip_motif_score,
                plip_bidentate_hit=plip_bidentate_hit,
                plip_matched_motifs=plip_matched_motifs,
                tcm_track=classify_tcm_track(
                    lig, lig.id, getattr(lig, "derivative_type", "original")
                ),
                ecr_score=0.0,
                ecr_rank=0,
                cluster_id=0,
                is_cluster_rep=False,
                best_pose_path=str(staged_pose_path) if staged_pose_path is not None else None,
                alerts=alerts,
            )
            candidates.append(cand)
            self.checkpoint.record_tier3(lig.id, cand.model_dump())
            self._emit_progress(
                3, "Tier 3: XP Rescoring & Rigor", len(candidates), total, lig.id, t_start
            )

        # A gated ligand *was* evaluated (and eliminated) in tier 3, so it must not
        # be reported as truncated/abandoned when a cancel hits the same run.
        self._record_tier_truncation(
            3, pending_ids, {c.ligand_id for c in candidates} | set(self._posecheck_gated_ids)
        )

        if not candidates:
            return []

        # 3. Exponential Consensus Ranking (ECR)
        self._apply_ecr(candidates)

        # 4. Murcko Scaffold Butina Diversity Clustering
        mols = [Chem.MolFromSmiles(c.smiles) if c.smiles else None for c in candidates]
        assign_clusters_to_candidates(candidates, mols, cutoff=0.4)

        # P1-12: ``is_cluster_rep`` keeps the P0 "best member by ECR" meaning; the
        # new ``is_clean_cluster_rep`` additionally requires a PAINS-clean verdict,
        # so the verdict must be resolved first.
        resolve_pains_clean(candidates, self.ligand_dict)
        select_cluster_representatives(candidates)
        assign_tcm_track_ranks(candidates, self.ligand_dict, getattr(self, "_track_rep_ids", None))

        log.info("Tier 3 complete: %d candidates ranked and clustered", len(candidates))
        return candidates
