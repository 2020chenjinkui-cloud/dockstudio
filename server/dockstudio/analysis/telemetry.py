"""Live streaming telemetry, early-stop anomaly guard, and final agent_manifest.json writer.

Supports high-throughput server runs driven by autonomous AI Agents:
1. Atomically updates ``<out_dir>/live_telemetry.json`` (``.tmp`` -> ``os.replace``) during execution
   so concurrent sidecar/Agent readers never observe torn JSON.
2. Optionally streams newline-delimited JSON events (``--jsonl-events``) free of ANSI codes.
3. Supports early graceful termination (``--fail-fast-on-anomaly``) when an early sample batch
   demonstrates catastrophic failure (e.g., >50% ``dock_failed`` due to a misplaced search box).
4. Writes ``<out_dir>/agent_manifest.json`` on finalization with full funnel conservation proof,
   data dictionary, Top-K preview, degradations, and deterministic self-correction prescriptions.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import __version__
from ..degradation import LEDGER
from ..logging import get_logger
from ..models import ScreeningFunnelReport
from .diagnostics import diagnose_screening_run, load_run_snapshot

log = get_logger("analysis.telemetry")

TELEMETRY_SCHEMA_VERSION = "1.0.0"
AGENT_MANIFEST_SCHEMA_VERSION = "1.0.0"

SCREENING_DATA_DICTIONARY: dict[str, Any] = {
    "csv_contract": {
        "encoding": "utf-8-sig (UTF-8 with BOM)",
        "quoting": "csv.QUOTE_ALL",
        "id_columns": ["Ligand_ID", "Parent_ID", "Parent_IDs"],
        "parent_ids_format": "JSON string array (parse with json.loads; '[]' is non-empty string for original ligands)",
        "empty_cell_semantics": "null / unmeasured (PLIP_* or CNN_* blank means not measured, never 0)",
    },
    "ranking_semantics": {
        "Rank": "Global Exponential Consensus Ranking (ECR) rank across all delivered candidates (NOT pure affinity rank).",
        "Track": "'parent' (original/stereoisomer) vs 'aglycone' (TCM hydrolysed derivative).",
        "Rank_By_Affinity": "1-based pure affinity rank within each Track (0 = unranked).",
        "Rank_By_ECR": "1-based ECR rank within each Track (0 = unranked).",
        "Is_Cluster_Rep": "Best ECR member in Murcko/Butina cluster (chemistry-agnostic).",
        "Is_Clean_Cluster_Rep": "Best PAINS-clean member in cluster (falls back to dirty best only if entire cluster has PAINS=0; verify PAINS_Clean column).",
    },
    "resume_invariants": (
        "checkpoint.jsonl and eliminated.jsonl preserve historical measurements verbatim. "
        "Changing box coordinates, strain policy, macrocycle_mode, or pH requires a clean --out directory."
    ),
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        log.debug("atomic telemetry write skipped (%s): %s", path, exc)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


class LiveTelemetryTracker:
    """Thread-safe live telemetry aggregator attached to ``ScreeningRunner``."""

    def __init__(
        self,
        out_dir: Path,
        *,
        total_pool: int,
        engine_name: str,
        flush_interval_sec: float = 1.5,
        event_sink: Callable[[dict[str, Any]], None] | None = None,
        fail_fast_on_anomaly: bool = False,
        anomaly_min_samples: int = 50,
        anomaly_max_fail_rate: float = 0.50,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.telemetry_path = self.out_dir / "live_telemetry.json"
        self.total_pool = max(0, int(total_pool))
        self.engine_name = engine_name
        self.flush_interval_sec = max(0.0, float(flush_interval_sec))
        self.event_sink = event_sink
        self.fail_fast_on_anomaly = bool(fail_fast_on_anomaly)
        self.anomaly_min_samples = max(5, int(anomaly_min_samples))
        self.anomaly_max_fail_rate = float(anomaly_max_fail_rate)

        self._lock = threading.Lock()
        self._started_ts = time.time()
        self._started_iso = datetime.now(timezone.utc).isoformat()
        self._last_flush = 0.0
        self.run_status = "initializing"
        self.current_tier = 0
        self.stage_name = "init"
        self.current_count = 0
        self.stage_total = self.total_pool
        self.speed_mol_per_sec = 0.0
        self.eta_seconds = 0.0
        self.current_ligand_id = ""
        self.active_anomalies: list[dict[str, Any]] = []
        self.triggered_fail_fast: dict[str, Any] | None = None

    def emit_event(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.event_sink is None:
            return
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event_type,
            "run_dir": str(self.out_dir),
            **payload,
        }
        try:
            self.event_sink(record)
        except Exception:
            pass

    def on_run_started(self, config_summary: dict[str, Any]) -> None:
        with self._lock:
            self.run_status = "running"
            self.stage_name = "started"
        self.emit_event(
            "run.started",
            {"total_pool": self.total_pool, "engine": self.engine_name, **config_summary},
        )
        self.flush(force=True)

    def on_progress(
        self,
        *,
        tier: int,
        stage_name: str,
        current: int,
        total: int,
        current_ligand_id: str,
        speed_mol_per_sec: float,
        eta_seconds: float,
        dock_failed_count: int = 0,
        eliminated_by: dict[str, str] | None = None,
        cancel_callback: Callable[[], None] | None = None,
    ) -> None:
        now = time.time()
        trigger_event: dict[str, Any] | None = None
        should_flush = False
        with self._lock:
            self.run_status = "running"
            self.current_tier = int(tier)
            self.stage_name = stage_name
            self.current_count = int(current)
            self.stage_total = int(total)
            self.current_ligand_id = str(current_ligand_id)
            self.speed_mol_per_sec = float(speed_mol_per_sec)
            self.eta_seconds = float(eta_seconds)

            if tier == 1 and current >= self.anomaly_min_samples:
                fail_rate = dock_failed_count / max(1, current)
                if fail_rate > self.anomaly_max_fail_rate:
                    anomaly = {
                        "code": "EARLY_HIGH_DOCK_FAILURE_RATE",
                        "tier": tier,
                        "evaluated": current,
                        "dock_failed": dock_failed_count,
                        "dock_failed_rate": round(fail_rate, 4),
                        "threshold": self.anomaly_max_fail_rate,
                    }
                    if not any(a["code"] == anomaly["code"] for a in self.active_anomalies):
                        self.active_anomalies.append(anomaly)
                        trigger_event = anomaly
                        should_flush = True
                    if self.fail_fast_on_anomaly and self.triggered_fail_fast is None:
                        self.triggered_fail_fast = anomaly
                        self.run_status = "aborted_on_anomaly"
                        should_flush = True
                        if cancel_callback is not None:
                            cancel_callback()

            if current in (1, total) or (now - self._last_flush) >= self.flush_interval_sec:
                should_flush = True

        if trigger_event is not None:
            self.emit_event("anomaly.detected", trigger_event)

        if should_flush:
            self.flush(
                force=True,
                dock_failed_count=dock_failed_count,
                eliminated_by=eliminated_by,
            )
            self.emit_event(
                "tier.progress",
                {
                    "tier": tier,
                    "stage_name": stage_name,
                    "current": current,
                    "total": total,
                    "speed_mol_per_sec": speed_mol_per_sec,
                    "eta_seconds": eta_seconds,
                    "dock_failed": dock_failed_count,
                },
            )

    def on_tier_completed(
        self,
        *,
        tier: int,
        n_in: int,
        n_out: int,
        dock_failed_count: int,
        eliminated_by: dict[str, str] | None = None,
    ) -> None:
        self.emit_event(
            "tier.completed",
            {
                "tier": tier,
                "n_in": n_in,
                "n_out": n_out,
                "dock_failed": dock_failed_count,
            },
        )
        self.flush(
            force=True,
            dock_failed_count=dock_failed_count,
            eliminated_by=eliminated_by,
        )

    def on_finalized(
        self,
        report: ScreeningFunnelReport,
        *,
        eliminated_by: dict[str, str] | None = None,
    ) -> None:
        with self._lock:
            if self.triggered_fail_fast is not None:
                self.run_status = "aborted_on_anomaly"
            elif report.n_aborted > 0:
                self.run_status = "truncated"
            elif not report.exports_ok:
                self.run_status = "export_failed"
            else:
                self.run_status = "completed"
        self.flush(
            force=True,
            dock_failed_count=report.n_dock_failed,
            eliminated_by=eliminated_by,
        )
        self.emit_event(
            "run.completed",
            {
                "run_status": self.run_status,
                "n_raw": report.n_raw,
                "n_ready": report.n_ready,
                "n_docked_success": report.n_docked_success,
                "n_dock_failed": report.n_dock_failed,
                "n_aborted": report.n_aborted,
                "is_conserved": report.is_conserved,
                "exports_ok": report.exports_ok,
            },
        )

    def flush(
        self,
        *,
        force: bool = False,
        dock_failed_count: int = 0,
        eliminated_by: dict[str, str] | None = None,
    ) -> None:
        now = time.time()
        with self._lock:
            if not force and (now - self._last_flush) < self.flush_interval_sec:
                return
            self._last_flush = now
            elim_hist = dict(Counter((eliminated_by or {}).values()))
            payload = {
                "schema_version": TELEMETRY_SCHEMA_VERSION,
                "dockstudio_version": __version__,
                "run_dir": str(self.out_dir),
                "engine": self.engine_name,
                "run_status": self.run_status,
                "started_at": self._started_iso,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": round(max(0.0, now - self._started_ts), 2),
                "progress": {
                    "tier": self.current_tier,
                    "stage_name": self.stage_name,
                    "current": self.current_count,
                    "total": self.stage_total,
                    "total_pool": self.total_pool,
                    "current_ligand_id": self.current_ligand_id,
                    "speed_mol_per_sec": self.speed_mol_per_sec,
                    "eta_seconds": self.eta_seconds,
                },
                "live_counts": {
                    "dock_failed": int(dock_failed_count),
                    "eliminated_by_histogram": elim_hist,
                },
                "degradations": LEDGER.as_rows(),
                "active_anomalies": list(self.active_anomalies),
                "triggered_fail_fast": self.triggered_fail_fast,
            }
        _atomic_write_json(self.telemetry_path, payload)


def write_agent_manifest(
    run_dir: Path,
    report: ScreeningFunnelReport | None = None,
    *,
    pocket_probe: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Build and persist ``<run_dir>/agent_manifest.json`` summarizing results & diagnostics."""
    root = Path(run_dir).resolve()
    snap = load_run_snapshot(root)
    diag = diagnose_screening_run(root, snapshot=snap, pocket_probe=pocket_probe)

    top_preview: list[dict[str, Any]] = []
    if report is not None and report.candidates:
        for c in report.candidates[:10]:
            top_preview.append(
                {
                    "rank": c.rank,
                    "ligand_id": str(c.ligand_id),
                    "ligand_name": c.ligand_name,
                    "derivative_type": c.derivative_type,
                    "track": c.track,
                    "rank_by_affinity": c.rank_by_affinity,
                    "rank_by_ecr": c.rank_by_ecr,
                    "affinity_mean_kcal_mol": round(float(c.affinity_mean), 3),
                    "affinity_std_kcal_mol": round(float(c.affinity_std), 3),
                    "pose_rmsd_seed_a": (
                        round(float(c.pose_rmsd_seed), 3) if c.pose_rmsd_seed is not None else None
                    ),
                    "sile": round(float(c.sile), 3),
                    "strain_energy_kcal_mol": round(float(c.strain_energy), 3),
                    "ecr_score": round(float(c.ecr_score), 4),
                    "cluster_id": c.cluster_id,
                    "is_cluster_rep": c.is_cluster_rep,
                    "is_clean_cluster_rep": c.is_clean_cluster_rep,
                    "pains_clean": c.pains_clean,
                    "plip_hbonds": c.plip_hbonds,
                    "plip_anchor_hbonds": c.plip_anchor_hbonds,
                    "plip_bidentate_hit": c.plip_bidentate_hit,
                    "alerts": list(c.alerts),
                    "pose_sdf": f"poses/pose_{c.ligand_id}.sdf",
                }
            )
    else:
        for r in snap["delivered_rows"][:10]:
            lid = str(r.get("Ligand_ID") or "")
            top_preview.append(
                {
                    "rank": int(r["Rank"]) if (r.get("Rank") or "").isdigit() else 0,
                    "ligand_id": lid,
                    "ligand_name": r.get("Ligand_Name") or lid,
                    "track": r.get("Track") or "parent",
                    "rank_by_affinity": r.get("Rank_By_Affinity") or "",
                    "rank_by_ecr": r.get("Rank_By_ECR") or "",
                    "affinity_mean_kcal_mol": r.get("Affinity_Mean_kcal_mol") or "",
                    "sile": r.get("SILE") or "",
                    "strain_energy_kcal_mol": r.get("Strain_Energy_kcal_mol") or "",
                    "ecr_score": r.get("ECR_Score") or "",
                    "cluster_id": r.get("Cluster_ID") or "",
                    "is_clean_cluster_rep": r.get("Is_Clean_Cluster_Rep") == "1",
                    "pains_clean": (
                        None if r.get("PAINS_Clean", "") == "" else (r.get("PAINS_Clean") == "1")
                    ),
                    "plip_hbonds": r.get("PLIP_HBonds") or None,
                    "plip_anchor_hbonds": r.get("PLIP_Anchor_HBonds") or None,
                    "alerts": [a.strip() for a in (r.get("Alerts") or "").split(";") if a.strip()],
                    "pose_sdf": f"poses/pose_{lid}.sdf",
                }
            )

    funnel_block: dict[str, Any]
    if report is not None:
        funnel_block = {
            "n_raw": report.n_raw,
            "n_aglycone_generated": report.n_aglycone_generated,
            "n_ready": report.n_ready,
            "n_docking_pool": report.n_docking_pool,
            "n_tier1_in": report.n_tier1_in,
            "n_tier1_out": report.n_tier1_out,
            "n_tier2_in": report.n_tier2_in,
            "n_tier2_out": report.n_tier2_out,
            "n_tier3_in": report.n_tier3_in,
            "n_tier3_out": report.n_tier3_out,
            "n_funnel_filtered": report.n_funnel_filtered,
            "n_posecheck_gated": report.n_posecheck_gated,
            "n_dock_failed": report.n_dock_failed,
            "n_docked_success": report.n_docked_success,
            "n_aborted": report.n_aborted,
            "n_prep_timeout": report.n_prep_timeout,
            "is_balanced": report.is_balanced,
            "is_conserved": report.is_conserved,
            "exports_ok": report.exports_ok,
        }
    else:
        funnel_block = dict(snap["funnel"])

    manifest = {
        "schema_version": AGENT_MANIFEST_SCHEMA_VERSION,
        "dockstudio_version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(root),
        "run_state": snap["run_state"],
        "health_status": diag["health_status"],
        "configuration": snap["conf"],
        "funnel": funnel_block,
        "export_status": snap["export_status"],
        "chemotype_retention": snap["chemotypes"],
        "score_quantiles": snap["score_quantiles"],
        "eliminations_summary": {
            "total_records": snap["eliminations"]["total_records"],
            "by_reason": snap["eliminations"]["by_reason"],
            "unphysical_positive_count": snap["eliminations"]["unphysical_positive_count"],
            "by_chemotype": snap["eliminations"]["by_chemotype"],
        },
        "top_candidates_preview": top_preview,
        "degradations": LEDGER.as_rows(),
        "diagnostics": diag,
        "artifacts": {
            "screening_results_csv": "screening_results.csv"
            if (root / "screening_results.csv").is_file()
            else None,
            "full_library_scores_csv": "full_library_scores.csv"
            if (root / "full_library_scores.csv").is_file()
            else None,
            "funnel_csv": "funnel.csv" if (root / "funnel.csv").is_file() else None,
            "funnel_by_chemotype_csv": "funnel_by_chemotype.csv"
            if (root / "funnel_by_chemotype.csv").is_file()
            else None,
            "checkpoint_jsonl": "checkpoint.jsonl"
            if (root / "checkpoint.jsonl").is_file()
            else None,
            "eliminated_jsonl": "eliminated.jsonl"
            if (root / "eliminated.jsonl").is_file()
            else None,
            "conf_txt": "conf.txt" if (root / "conf.txt").is_file() else None,
            "live_telemetry_json": "live_telemetry.json"
            if (root / "live_telemetry.json").is_file()
            else None,
            "inputs_pdbqt_dir": "inputs_pdbqt" if (root / "inputs_pdbqt").is_dir() else None,
            "intermediate_poses_archive": "intermediate_poses.jsonl.gz"
            if (root / "intermediate_poses.jsonl.gz").is_file()
            else None,
            "orthogonal_consensus_csv": "orthogonal_consensus_3d.csv"
            if (root / "orthogonal_consensus_3d.csv").is_file()
            else None,
            "pocket_relaxation_csv": "pocket_relaxation.csv"
            if (root / "pocket_relaxation.csv").is_file()
            else None,
            "refinement_manifest_json": "refinement_manifest.json"
            if (root / "refinement_manifest.json").is_file()
            else None,
            "al_manifest_json": "al_manifest.json"
            if (root / "al_manifest.json").is_file()
            else None,
        },
        "data_dictionary": SCREENING_DATA_DICTIONARY,
    }
    manifest_path = root / "agent_manifest.json"
    _atomic_write_json(manifest_path, manifest)
    return manifest_path, manifest
