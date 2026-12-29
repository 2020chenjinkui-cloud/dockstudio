"""CSV exporters, dual-track/TCM ranking, Tier-1 promotion, and chemotype funnel accounting.

Extracted from :mod:`dockstudio.core.screen_runner` (P1-2 modular split).
Uses logger ``dockstudio.core.screen_runner`` for full ``caplog`` compatibility.
"""

from __future__ import annotations

import csv
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from rdkit import Chem

from ..logging import get_logger
from ..models import (
    TCM_TRACK_AGLYCONE,
    TCM_TRACK_DUAL,
    TCM_TRACK_GLYCOSIDE,
    TCM_TRACK_NON_GLYCOSIDE,
    PreparedLigand,
    ScreeningCandidateRow,
    ScreeningFunnelReport,
)
from .screen_checkpoint import FUNNEL_ELIMINATED_BY, CheckpointState

log = get_logger("core.screen_runner")


def _csv_safe(value: Any) -> str:
    """Neutralize spreadsheet formula injection in exported text cells."""
    s = str(value) if value is not None else ""
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


# ---------------------------------------------------------------------------
# CSV Exporters
# ---------------------------------------------------------------------------


def export_funnel_csv(report: ScreeningFunnelReport, csv_path: Path) -> Path:
    """Exports stage loss accounting CSV strictly matching /verify T5 expectations."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for stage, count in report.to_funnel_rows():
            writer.writerow([stage, count])
    return csv_path


#: ``screening_results.csv`` header (P1-8).  The first 26 columns are the
#: pre-P1 layout **in the same order** - they are consumed by ``verify`` and by
#: external spreadsheet workflows, so they are never renamed or reordered.  The
#: P1-8 / P1-11 / P1-12 columns are appended after them.
SCREENING_RESULTS_CSV_COLUMNS: tuple[str, ...] = (
    # --- legacy columns (unchanged names and order) ---
    "Rank",  # ECR composite rank - NOT the affinity rank; see the module note
    "Ligand_ID",
    "Ligand_Name",
    "Derivative_Type",
    "Parent_ID",
    "Affinity_Mean_kcal_mol",
    "Affinity_Std",
    "Affinity",
    "Pose_RMSD_Seed_A",
    "SILE",
    "LE",
    "LLE",
    "Strain_Energy_kcal_mol",
    "CNN_Score",
    "CNN_Affinity",
    "Anchor_Match_Ratio",
    "PoseBusters_OK",
    "ECR_Score",
    "ECR_Rank",
    "Cluster_ID",
    "Is_Cluster_Rep",
    "Alerts",
    "InChIKey",
    "SMILES",
    "Affinity_Corrected",
    "Best_Pose_Path",
    # --- P1-8 dual-track ranking ---
    "Track",
    "Rank_By_Affinity",
    "Rank_By_ECR",
    # --- P1-12 PAINS-clean cluster representation ---
    "PAINS_Clean",
    "Is_Clean_Cluster_Rep",
    # --- P1-11 PLIP typed interaction counts ---
    "PLIP_HBonds",
    "PLIP_Anchor_HBonds",
    "PLIP_Hydrophobic",
    "PLIP_Pi_SaltBridge",
    # --- P1.5 MD-feedback columns (§9.2) ---
    "Strain_Method",
    "Geometry_Defect_Gate",
    "PLIP_Motif_Score",
    "PLIP_Bidentate_Hit",
    "PLIP_Matched_Motifs",
    "TCM_Track",
    "Track_Rank",
    "Is_Track_Rep",
)

#: Operational (non-structural) alert prefixes: these describe *analysis
#: machinery*, not the molecule, so they must not make a chemically clean
#: candidate look "not clean" in ``PAINS_Clean``.
_NON_STRUCTURAL_ALERT_PREFIXES: tuple[str, ...] = (
    "posecheck_",
    "gnina_",
    "plip_",
    "anchor_mode_degraded",
    "high_strain_unconverged_fallback",
    "strain_energy_soft",
    "strain_penalized",
)


def candidate_track(candidate: ScreeningCandidateRow) -> str:
    """``parent`` or ``aglycone`` track for one candidate (P1-8).

    The track is a function of ``derivative_type`` and of nothing else: TCM
    hydrolysis products are the only aglycone rows, and every ``original`` /
    ``stereoisomer`` row belongs to the parent track.  Keeping one definition
    makes the CSV label and the ranking partition impossible to disagree.
    """
    return (
        "aglycone"
        if str(getattr(candidate, "derivative_type", "") or "") == "aglycone"
        else "parent"
    )


def resolve_pains_clean(
    candidates: list[ScreeningCandidateRow],
    ligand_dict: dict[str, PreparedLigand] | None = None,
) -> list[ScreeningCandidateRow]:
    """Fill ``pains_clean`` on every row that does not have a verdict yet (P1-12).

    Must run **before** :func:`select_cluster_representatives`: the clean-
    representative pick reads this field, and a row whose verdict is still
    ``None`` cannot compete for ``is_clean_cluster_rep``.

    Precedence: the ligand's QC profile is authoritative (it is the assessment
    the preparation stage actually ran); the ``Alerts`` cell is the documented
    fallback for rows restored from an older checkpoint.  A pre-set value is never
    overwritten - a caller that already decided must win.

    ``None`` (not ``False``) is preserved when no assessment exists at all: the
    CSV writes an empty cell, because "we never checked" and "we checked and it is
    dirty" are different facts about a molecule.
    """
    ligs = ligand_dict or {}
    for candidate in candidates:
        if getattr(candidate, "pains_clean", None) is not None:
            continue
        lig = ligs.get(candidate.ligand_id)
        verdict = pains_clean_from_profile(getattr(lig, "qc_profile", None) if lig else None)
        if verdict is None:
            # No QC profile: fall back to the alerts we do have.  An old row with
            # no alerts at all still has a (possibly empty) list; treat that as
            # "no structural warning recorded" - the documented heuristic.
            verdict = pains_clean_from_alerts(candidate.alerts)
        candidate.pains_clean = verdict
    return candidates


def select_cluster_representatives(
    candidates: list[ScreeningCandidateRow],
    *,
    fall_back_to_dirty: bool = True,
) -> None:
    """Designate one representative per Murcko/Butina cluster (P1-12).

    Two verdicts are written, and they answer different questions:

    * ``is_cluster_rep`` - **unchanged P0 semantics**: the highest-ECR member of
      the cluster, regardless of chemistry.  Every cluster always has exactly one
      such flag, so downstream code that counts clusters keeps working.
    * ``is_clean_cluster_rep`` - the cluster's representative *among its
      PAINS-clean members*.  This is what a chemist wants in a hit list: the best
      molecule of a scaffold that is not a known assay interferent.

    The clean pick requires an explicit clean verdict.  ``pains_clean is None``
    means "no PAINS assessment was recorded" (an old checkpoint, or a ligand that
    never went through QC); treating that as clean would promote unassessed
    molecules into a column whose entire purpose is to assert cleanliness.  Those
    rows therefore compete only for ``is_cluster_rep``.

    ``fall_back_to_dirty=True`` makes a cluster with *no* clean member fall back to
    its best member (by ECR) for ``is_clean_cluster_rep`` - otherwise a run where
    every cluster is dirty would deliver an empty clean column that reads
    identically to "the feature is broken".  The fallback is still falsifiable:
    the row's own ``PAINS_Clean`` column says 0, so a reader sees "best available,
    but flagged".  Set ``False`` to require a genuinely clean pick.

    Rows are mutated in place; the caller keeps ownership of the list.
    """
    if not candidates:
        return
    clusters: dict[int, list[ScreeningCandidateRow]] = {}
    for cand in candidates:
        cand.is_cluster_rep = False
        cand.is_clean_cluster_rep = False
        clusters.setdefault(cand.cluster_id, []).append(cand)

    def _rank_key(x: ScreeningCandidateRow) -> tuple[int, float, float, str]:
        return (
            x.ecr_rank if x.ecr_rank > 0 else 999999,
            -float(x.ecr_score or 0.0),
            float(x.affinity_mean or 0.0),
            str(x.ligand_id),
        )

    for members in clusters.values():
        ordered = sorted(members, key=_rank_key)
        # P0 semantics: the cluster always has exactly one representative.
        ordered[0].is_cluster_rep = True
        clean = [c for c in ordered if getattr(c, "pains_clean", None) is True]
        if clean:
            clean[0].is_clean_cluster_rep = True
        elif fall_back_to_dirty:
            ordered[0].is_clean_cluster_rep = True


def pains_clean_from_alerts(alerts: list[str] | None) -> bool:
    """Conservative PAINS/TCM-clean verdict derived from the ``Alerts`` cell.

    Clean means: no structural warning at all.  Structural alerts (PAINS / Brenk
    descriptions such as ``phenol_ester`` and the TCM warnings such as
    ``Catechol_Polyphenol``) are the ones that matter; operational diagnostics
    (PoseCheck findings, GNINA degradation markers, PLIP availability notes) say
    nothing about the chemistry and are ignored.  An *unrecognised* alert is
    treated as "not proven clean" - a candidate is never declared clean just
    because the classifier failed to recognise a warning.
    """
    for alert in alerts or ():
        text = str(alert or "").strip()
        if not text:
            continue
        lower = text.lower()
        if any(lower.startswith(prefix) for prefix in _NON_STRUCTURAL_ALERT_PREFIXES):
            continue
        return False
    return True


def pains_clean_from_profile(qc_profile: Any) -> bool | None:
    """Exact PAINS/TCM-clean verdict from the ligand QC profile (``None`` if absent)."""
    if qc_profile is None:
        return None
    try:
        return not bool(
            getattr(qc_profile, "has_pains", False)
            or getattr(qc_profile, "has_brenk", False)
            or getattr(qc_profile, "tcm_alerts", None)
            or getattr(qc_profile, "tcm_warnings", None)
        )
    except Exception:  # 降级兜底 - an unusable profile falls back to the alert heuristic
        return None


def assign_dual_track_ranks(
    candidates: list[ScreeningCandidateRow],
    ligand_dict: dict[str, PreparedLigand] | None = None,
) -> list[ScreeningCandidateRow]:
    """Populate P1-8 track + per-track ``Rank_By_Affinity`` / ``Rank_By_ECR``.

    The two tracks are ranked **independently**: the parent leaderboard numbers
    1..N_parent and the aglycone leaderboard numbers 1..N_aglycone.  Merging them
    into one list (the old behaviour) let the 797 TCM aglycones push every parent
    glycoside out of the visible top of the table even when the glycoside was the
    better binder.

    Ranking rules:

    * only *physically usable* affinities (``dG <= 0`` and below the sentinel) are
      ranked; anything else gets ``0`` = "unranked" rather than a fake position;
    * ranks are **ordinal and consecutive** (ties never skip a number) with a
      deterministic tie-break (affinity, then ECR score, then ligand id) so the
      same input always produces the same table.

    Also fills ``pains_clean`` when it is still unknown (old checkpoint / hand-built
    row): the ligand QC profile is authoritative; the ``Alerts`` cell is the
    documented fallback.  ``pains_clean`` is never overwritten when already set.
    """
    if not candidates:
        return candidates
    ligs = ligand_dict or {}

    resolve_pains_clean(candidates, ligs)
    for candidate in candidates:
        candidate.track = candidate_track(candidate)

    for track in ("parent", "aglycone"):
        rows = [c for c in candidates if c.track == track]
        if not rows:
            continue
        # Rank_By_Affinity: lower (more negative) is better, physical values only.
        physical = [c for c in rows if _affinity_is_physical(c.affinity_mean)]
        physical.sort(
            key=lambda c: (float(c.affinity_mean), -float(c.ecr_score or 0.0), c.ligand_id)
        )
        for position, candidate in enumerate(physical, start=1):
            candidate.rank_by_affinity = position
        for candidate in rows:
            if not _affinity_is_physical(candidate.affinity_mean):
                candidate.rank_by_affinity = 0
        # Rank_By_ECR: higher composite score is better.
        by_ecr = sorted(
            rows,
            key=lambda c: (-float(c.ecr_score or 0.0), float(c.affinity_mean), c.ligand_id),
        )
        for position, candidate in enumerate(by_ecr, start=1):
            candidate.rank_by_ecr = position

    return candidates


def classify_tcm_track(
    lig: PreparedLigand | None,
    ligand_id: str = "",
    derivative_type: str = "original",
) -> str:
    """Bucket one molecule into ``glycoside | aglycone | non_glycoside`` (P1.5 §9.2.5)."""
    lid = str(ligand_id or "")
    deriv = str(
        getattr(lig, "derivative_type", derivative_type) if lig is not None else derivative_type
    )
    if deriv == "aglycone" or lid.endswith("_aglycone"):
        return TCM_TRACK_AGLYCONE
    if classify_chemotype(lig, lid) == CHEMOTYPE_GLYCOSIDE:
        return TCM_TRACK_GLYCOSIDE
    return TCM_TRACK_NON_GLYCOSIDE


def assign_tcm_track_ranks(
    candidates: list[ScreeningCandidateRow],
    ligand_dict: dict[str, PreparedLigand] | None = None,
    track_rep_ids: set[str] | None = None,
) -> list[ScreeningCandidateRow]:
    """Populate ``tcm_track``, ``track_rank`` and ``is_track_rep`` (P1.5 §9.2.5)."""
    if not candidates:
        return candidates
    ligs = ligand_dict or {}
    reps = set(track_rep_ids or ())
    buckets: dict[str, list[ScreeningCandidateRow]] = {}
    for cand in candidates:
        lig = ligs.get(cand.ligand_id)
        track = classify_tcm_track(lig, cand.ligand_id, cand.derivative_type)
        cand.tcm_track = track
        buckets.setdefault(track, []).append(cand)

    for track_rows in buckets.values():
        ordered = sorted(
            track_rows,
            key=lambda c: (-float(c.ecr_score or 0.0), float(c.affinity_mean or 0.0), c.ligand_id),
        )
        for pos, cand in enumerate(ordered, start=1):
            cand.track_rank = pos
            cand.is_track_rep = bool(cand.ligand_id in reps or pos == 1)
    return candidates


def select_with_tcm_track_quota(
    rows: list[dict[str, Any]],
    k: int,
    *,
    tcm_track: str = TCM_TRACK_DUAL,
    quota: float = 0.5,
    affinity_key: str = "affinity_mean",
    sile_key: str = "sile",
) -> tuple[list[dict[str, Any]], set[str]]:
    """Select top-``k`` rows with TCM glycoside/aglycone track quota (P1.5 §9.2.5).

    Returns ``(selected_rows, quota_representative_ids)``.
    """
    if not rows or k <= 0:
        return [], set()

    def _aff(row: dict[str, Any]) -> float:
        val = row.get(affinity_key)
        if val is None:
            val = row.get("affinity_mean", row.get("affinity", 0.0))
        return float(val if val is not None else 0.0)

    def _sile(row: dict[str, Any]) -> float:
        return float(row.get(sile_key, 0.0) or 0.0)

    def _track_of(row: dict[str, Any]) -> str:
        lig = row.get("ligand")
        lid = str(getattr(lig, "id", "") or row.get("ligand_id", ""))
        return classify_tcm_track(lig, lid)

    mode = str(tcm_track or TCM_TRACK_DUAL).strip().lower()
    if mode == TCM_TRACK_GLYCOSIDE:
        gly = [r for r in rows if _track_of(r) == TCM_TRACK_GLYCOSIDE]
        gly.sort(key=lambda r: (_aff(r), -_sile(r), r["ligand"].id))
        selected = gly[:k]
        return selected, {r["ligand"].id for r in selected[:1]}
    if mode == TCM_TRACK_AGLYCONE:
        agly = [r for r in rows if _track_of(r) == TCM_TRACK_AGLYCONE]
        agly.sort(key=lambda r: (-_sile(r), _aff(r), r["ligand"].id))
        selected = agly[:k]
        return selected, {r["ligand"].id for r in selected[:1]}

    gly_bucket = sorted(
        (r for r in rows if _track_of(r) == TCM_TRACK_GLYCOSIDE),
        key=lambda r: (_aff(r), -_sile(r), r["ligand"].id),
    )
    other_bucket = sorted(
        (r for r in rows if _track_of(r) != TCM_TRACK_GLYCOSIDE),
        key=lambda r: (-_sile(r), _aff(r), r["ligand"].id),
    )
    q = max(0.0, min(1.0, float(quota)))
    if len(rows) <= k or q <= 0.0:
        ordered = sorted(rows, key=lambda r: (-_sile(r), _aff(r), r["ligand"].id))[:k]
        reps: set[str] = set()
        if gly_bucket:
            reps.add(gly_bucket[0]["ligand"].id)
        if other_bucket:
            reps.add(other_bucket[0]["ligand"].id)
        return ordered, reps

    if q <= 0.5:
        reserve_gly = min(
            len(gly_bucket), max(1 if gly_bucket and k >= 2 else 0, math.floor(k * q))
        )
        reserve_other = min(
            len(other_bucket), max(1 if other_bucket and k >= 2 else 0, math.floor(k * q))
        )
    else:
        reserve_gly = min(len(gly_bucket), math.floor(k * q))
        reserve_other = min(len(other_bucket), max(0, k - reserve_gly))

    picked: list[dict[str, Any]] = []
    picked_ids: set[str] = set()
    for r in gly_bucket[:reserve_gly] + other_bucket[:reserve_other]:
        lid = r["ligand"].id
        if lid not in picked_ids:
            picked.append(r)
            picked_ids.add(lid)
    quota_reps = set(picked_ids)

    if len(picked) < k:
        remainder = sorted(
            (r for r in rows if r["ligand"].id not in picked_ids),
            key=lambda r: (-_sile(r), _aff(r), r["ligand"].id),
        )
        for r in remainder:
            if len(picked) >= k:
                break
            picked.append(r)
            picked_ids.add(r["ligand"].id)
    return picked[:k], quota_reps


def export_screening_results_csv(candidates: list[ScreeningCandidateRow], csv_path: Path) -> Path:
    """Exports the final candidate table (P1-8 export layer).

    ``Rank`` is the **ECR composite rank** (a consensus of affinity, SILE, CNN
    score and anchor match), *not* the affinity rank.  A molecule ranked #1 here
    can be #7 by pure binding energy; read ``Rank_By_Affinity`` for the affinity
    leaderboard.  This caveat is repeated in the README because the historical
    column name invites exactly that misreading.

    Ranking is **dual-track**: ``Track`` is ``parent`` or ``aglycone`` and
    ``Rank_By_Affinity`` / ``Rank_By_ECR`` restart at 1 inside each track (see
    :func:`assign_dual_track_ranks`).  ``ECR_Rank`` / ``Rank`` stay global for
    backward compatibility with older tooling.

    The ``Affinity`` compatibility column carries the **primary-seed** single-run
    docking score (``affinity_seed0``) so that /verify T1 - which re-docks with
    ``seed = tier2_seeds[0]`` from conf.txt - reproduces it bit-for-bit; the
    multi-seed mean stays available in ``Affinity_Mean_kcal_mol``.

    Serialisation hardening (P1-8, same contract as ``full_library_scores.csv``):

    * UTF-8 **with BOM** and ``csv.QUOTE_ALL`` - Excel otherwise rewrites a
      purely numeric-looking id (``40091e33`` -> ``4.01E+37``) and destroys the
      join key to every other delivery table;
    * text cells still pass through :func:`_csv_safe` (formula-injection
      neutralisation); the ``="id"`` trick is deliberately **not** used because
      it makes ids unparseable for pandas / R / ``verify``;
    * numeric cells are fixed-decimal plain numbers (``_fmt_num``) so
      ``float(cell)`` works in every reader that honours the quoting.

    Existing columns are never removed or reordered - P1 columns are appended.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    # Recompute defensively: the exporter is a public function and is also called
    # directly (tests, ad-hoc replays) with rows that never went through finalize.
    assign_dual_track_ranks(candidates)
    assign_tcm_track_ranks(candidates)

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(list(SCREENING_RESULTS_CSV_COLUMNS))
        for position, c in enumerate(candidates, start=1):
            inchikey = getattr(c, "inchikey", "") or ""
            if not inchikey and c.smiles:
                try:
                    m = Chem.MolFromSmiles(c.smiles)
                    if m is not None:
                        inchikey = Chem.MolToInchiKey(m)
                except Exception:
                    pass
            affinity_compat = c.affinity_seed0 if c.affinity_seed0 is not None else c.affinity_mean
            # ``Rank`` is the global ECR composite rank (legacy semantics); the
            # per-track ranks live in the appended Rank_By_* columns.
            overall_rank = c.ecr_rank if c.ecr_rank and c.ecr_rank > 0 else position
            pains_clean = getattr(c, "pains_clean", None)
            writer.writerow(
                [
                    overall_rank,
                    _csv_safe(c.ligand_id),
                    _csv_safe(c.ligand_name or ""),
                    _csv_safe(c.derivative_type),
                    _csv_safe(c.parent_id or ""),
                    _fmt_num(c.affinity_mean, 3),
                    _fmt_num(c.affinity_std, 3),
                    _fmt_num(affinity_compat, 3),  # Affinity alias mirrors the primary seed
                    _fmt_num(c.pose_rmsd_seed, 3),
                    _fmt_num(c.sile, 4),
                    _fmt_num(c.le, 4),
                    _fmt_num(c.lle, 4),
                    _fmt_num(c.strain_energy, 3),
                    _fmt_num(c.cnn_score, 4),
                    _fmt_num(c.cnn_affinity, 4),
                    _fmt_num(c.anchor_match_ratio, 2),
                    1 if c.posebusters_ok else 0,
                    _fmt_num(c.ecr_score, 5),
                    int(c.ecr_rank or 0),
                    int(c.cluster_id or 0),
                    1 if c.is_cluster_rep else 0,
                    _csv_safe(";".join(c.alerts)),
                    _csv_safe(inchikey),
                    _csv_safe(c.smiles or ""),
                    _fmt_num(c.affinity_corrected, 3),
                    _csv_safe(c.best_pose_path or ""),
                    # --- P1-8 appended columns ---
                    c.track,
                    int(c.rank_by_affinity or 0),
                    int(c.rank_by_ecr or 0),
                    # Unknown PAINS status (very old checkpoint without alerts) is
                    # written as an empty cell, never as a false "clean".
                    ("" if pains_clean is None else (1 if pains_clean else 0)),
                    1 if getattr(c, "is_clean_cluster_rep", False) else 0,
                    "" if c.plip_hbonds is None else int(c.plip_hbonds),
                    "" if c.plip_anchor_hbonds is None else int(c.plip_anchor_hbonds),
                    "" if c.plip_hydrophobic is None else int(c.plip_hydrophobic),
                    "" if c.plip_pi_salt_bridge is None else int(c.plip_pi_salt_bridge),
                    # --- P1.5 MD-feedback columns ---
                    _csv_safe(getattr(c, "strain_method", "") or ""),
                    _csv_safe(getattr(c, "geometry_defect_gate", "PASS") or "PASS"),
                    _fmt_num(getattr(c, "plip_motif_score", None), 4),
                    (
                        ""
                        if getattr(c, "plip_bidentate_hit", None) is None
                        else (1 if c.plip_bidentate_hit else 0)
                    ),
                    _csv_safe(getattr(c, "plip_matched_motifs", "") or ""),
                    _csv_safe(getattr(c, "tcm_track", TCM_TRACK_NON_GLYCOSIDE)),
                    int(getattr(c, "track_rank", 0) or 0),
                    1 if getattr(c, "is_track_rep", False) else 0,
                ]
            )
    return csv_path


#: Sentinel affinity used by the docking engines / runner for "no usable pose"
#: (see ``_run_tier1_workers``).  Anything at or above this value is a failed dock,
#: never a score.
FULL_LIBRARY_AFFINITY_SENTINEL = 900.0

#: Column header of ``full_library_scores.csv`` (P0a-2).  One row per ligand that
#: entered the docking pool, regardless of how the funnel trimmed it - the
#: delivered ``screening_results.csv`` only carries the survivors, which for the
#: MKK4 run was 100 of 6,489 scored molecules.
FULL_LIBRARY_CSV_COLUMNS: tuple[str, ...] = (
    "Ligand_ID",
    "Name",
    "Derivative_Type",
    "Parent_ID",
    # JSON array of *all* parents (P0b-7): one aglycone can be hydrolysed from
    # several glycosides, and a single Parent_ID column silently drops the rest.
    "Parent_IDs",
    "Tier1_Affinity",
    "Tier2_Affinity_Mean",
    "Tier2_Affinity_Std",
    "Tier2_RMSD_Seed",
    "Tier2_Converged",
    "Reached_Tier3",
    "Status",
)

#: ``Status`` vocabulary of ``full_library_scores.csv``.
#:
#: ``dock_failed`` absorbs every molecule without a *physically usable* score:
#: the 900 sentinel / missing pose (engine failure) **and** a positive binding
#: free energy.  The plan's contract (§三 / §4.3 ②) is explicit that a positive
#: affinity is a failed dock - it used to be exported as ``unphysical_positive``,
#: which kept a +349.6 kcal/mol "hit" visible as a scored molecule.
STATUS_DOCK_FAILED = "dock_failed"
STATUS_TIER1_ONLY = "tier1_only"
STATUS_TIER2 = "tier2"
STATUS_TIER3 = "tier3"

#: Highest affinity (kcal/mol) that can still be a real binding score.  Vina-style
#: scoring is negative for a favourable pose; ``0 < dG < 900`` is numerically
#: finite but physically meaningless, so it must never rank or converge.
FULL_LIBRARY_AFFINITY_MAX = 0.0


def _tier1_affinity_is_valid(affinity: float | None) -> bool:
    """A tier-1 affinity is a *recorded* score only below the 900 sentinel."""
    return affinity is not None and affinity < FULL_LIBRARY_AFFINITY_SENTINEL


def _affinity_is_physical(affinity: float | None) -> bool:
    """Is this a usable binding score (``dG <= 0`` and below the sentinel)?

    Positive affinities are excluded here rather than only in the CSV: they must
    not enter SILE ranking, multi-seed convergence, the strain-corrected mean or
    the tier-2 fallback pool.  ``0.0`` stays physical (it is not positive).
    """
    if affinity is None:
        return False
    try:
        value = float(affinity)
    except (TypeError, ValueError):
        return False
    return value <= FULL_LIBRARY_AFFINITY_MAX and value < FULL_LIBRARY_AFFINITY_SENTINEL


def select_tier1_promotions(
    valid: list[dict[str, Any]],
    keep_ratio: float,
    affinity_ratio: float,
    max_candidates: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """``SILE Top X% ∪ Affinity Top Y%`` tier-1 promotion (P1-9).

    Pure SILE (``-dG / N_heavy^0.3``) is size-biased: a 420-550 Da inhibitor with
    a far better binding energy still loses to a small fragment on efficiency.
    The MKK4 run lost whole chemotypes that way.  Taking the **union** of an
    efficiency leaderboard and a raw-affinity leaderboard keeps both signals.

    Contract:

    * both legs are computed over the *same* ``valid`` pool (physically usable
      scores only - the caller filters positive affinities out beforehand);
    * each leg keeps ``ceil(len(valid) * ratio)`` molecules, at least 1;
    * the union is then capped at ``max_candidates``.  When the cap actually
      binds, survivors are filled in **three ordered tiers** (see the note below
      for why the SILE leg comes first);
    * ``affinity_ratio <= 0`` reproduces the pre-P1 single-track behaviour
      exactly (SILE leg only), so the old result stays reachable.

    Cap-binding priority (the cap binds when ``len(union) > max_candidates``):

    1. **SILE-leg winners first**, ordered by SILE rank.  The SILE leg *is* the
       pre-P1 gate, so its survivors are exactly what the old cut-off promoted.
    2. **Then affinity-leg winners**, ordered by affinity rank (best binder
       first) - the signal the new leg exists to contribute.
    3. **Ligand id as the final deterministic tie-break**, so the same input
       always yields the same table.

    Rule 1 is not a preference, it is an invariant: filling the cap any other
    way (e.g. by rank-sum across the two legs) silently drops molecules the P0
    cut-off kept - measured at **120 of 944 P0 survivors** on the real
    6,489-molecule MKK4 universe - which would be a regression disguised as an
    "additive" dual-track promotion.  Ordering SILE winners first makes the
    result a **monotone superset of the P0 survivors: zero P0 losses**, pinned
    by ``test_dual_track_is_a_monotone_superset_of_the_p0_survivors``.

    Args:
        valid: tier-1 rows, each a dict with ``ligand``/``affinity``/``sile``.
        keep_ratio: SILE-leg fraction (``tier1_keep_ratio``, default 0.15).
        affinity_ratio: affinity-leg fraction (``tier1_affinity_ratio``).
        max_candidates: hard cap (``tier1_max_candidates``).

    Returns:
        ``(promoted_rows, detail_by_ligand_id, stats)``.  ``detail`` carries the
        numbers the decision used (``sile_rank`` / ``affinity_rank`` /
        ``kept_sile`` / ``kept_affinity`` / ``n_union`` / ``n_valid``) for the
        audit ledger; ``stats`` carries the same aggregate counts for logging.
    """
    n_valid = len(valid)
    if n_valid == 0:
        return [], {}, {"n_valid": 0, "n_union": 0, "kept_sile": 0, "kept_affinity": 0, "kept": 0}

    # --- leg 1: efficiency (higher SILE is better) ---
    by_sile = sorted(
        valid,
        key=lambda r: (
            -float(r.get("sile") or 0.0),
            float(r.get("affinity") or 0.0),
            r["ligand"].id,
        ),
    )
    k_sile = max(1, min(n_valid, math.ceil(n_valid * keep_ratio)))

    # --- leg 2: raw affinity (more negative is better) ---
    dual = float(affinity_ratio) > 0.0
    if dual:
        by_affinity = sorted(
            valid,
            key=lambda r: (
                float(r.get("affinity") or 0.0),
                -float(r.get("sile") or 0.0),
                r["ligand"].id,
            ),
        )
        k_affinity = max(1, min(n_valid, math.ceil(n_valid * float(affinity_ratio))))
    else:
        by_affinity = []
        k_affinity = 0

    sile_ids = [r["ligand"].id for r in by_sile[:k_sile]]
    affinity_ids = [r["ligand"].id for r in by_affinity[:k_affinity]]
    kept_sile = set(sile_ids)
    kept_affinity = set(affinity_ids)
    union_ids = kept_sile | kept_affinity

    # Per-ligand rank detail is needed for both the cap decision and the ledger.
    sile_rank = {r["ligand"].id: i for i, r in enumerate(by_sile, start=1)}
    affinity_rank = {r["ligand"].id: i for i, r in enumerate(by_affinity, start=1)}
    row_by_id = {r["ligand"].id: r for r in valid}

    if len(union_ids) > max_candidates:
        # The cap binds.  Priority order, and the reason for each rule:
        #
        # 1. SILE-leg winners first.  The SILE leg is the pre-P1 gate, so its
        #    survivors are exactly what the old code would have promoted.  A
        #    "union" that could push a molecule out of a set the old cut-off kept
        #    is not a union - it would silently regress the P0 result while
        #    claiming to only add molecules.  This keeps the change monotone:
        #    every P0 survivor survives.
        # 2. Then affinity-leg winners, ordered by affinity rank (best binder
        #    first), which is the signal the new leg exists to contribute.
        # 3. Deterministic tie-break on ligand id so the same input always
        #    yields the same table.
        def _cap_key(lig_id: str) -> tuple[int, float, str]:
            in_sile = lig_id in kept_sile
            if in_sile:
                return (0, float(sile_rank.get(lig_id, n_valid + 1)), lig_id)
            return (1, float(affinity_rank.get(lig_id, n_valid + 1)), lig_id)

        promoted_ids = sorted(union_ids, key=_cap_key)[:max_candidates]
    else:
        promoted_ids = sorted(union_ids, key=lambda lid: (sile_rank.get(lid, n_valid + 1), lid))

    # Keep the historical output ordering (SILE descending) so downstream tiers
    # and every existing test see the same sequence they always did.
    promoted_ids = sorted(promoted_ids, key=lambda lid: sile_rank.get(lid, n_valid + 1))
    promoted = [row_by_id[lid] for lid in promoted_ids]

    detail: dict[str, dict[str, Any]] = {}
    for lig_id in union_ids - set(promoted_ids):
        # In the union but cut by the cap: still a tier-1 cut-off elimination.
        detail[lig_id] = {
            "sile": round(float(row_by_id[lig_id].get("sile") or 0.0), 6),
            "sile_rank": sile_rank.get(lig_id, 0),
            "affinity_rank": affinity_rank.get(lig_id, 0),
            "kept_sile": lig_id in kept_sile,
            "kept_affinity": lig_id in kept_affinity,
            "n_union": len(union_ids),
            "n_valid": n_valid,
            "kept": len(promoted_ids),
            "capped_by": max_candidates,
        }
    for lig_id, row in row_by_id.items():
        if lig_id in union_ids:
            continue
        detail[lig_id] = {
            "sile": round(float(row.get("sile") or 0.0), 6),
            "sile_rank": sile_rank.get(lig_id, 0),
            "affinity_rank": affinity_rank.get(lig_id, 0),
            "kept_sile": False,
            "kept_affinity": False,
            "n_union": len(union_ids),
            "n_valid": n_valid,
            "kept": len(promoted_ids),
        }
    stats = {
        "n_valid": n_valid,
        "n_union": len(union_ids),
        "kept_sile": len(kept_sile),
        "kept_affinity": len(kept_affinity),
        "kept": len(promoted_ids),
        "capped": len(union_ids) > max_candidates,
    }
    return promoted, detail, stats


def _fmt_num(value: float | None, digits: int = 3) -> str:
    """Fixed-decimal rendering of a numeric cell; empty string for missing.

    Numeric cells deliberately bypass :func:`_csv_safe`: it would prefix a
    negative affinity (``-8.5``) with an apostrophe and turn the column into
    text for every downstream consumer.
    """
    if value is None:
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return ""


def classify_full_library_status(
    ligand_id: str,
    tier1_affinity: float | None,
    has_tier2: bool,
    has_tier3: bool,
    dock_failed_ids: set[str] | frozenset[str] = frozenset(),
) -> str:
    """Derive the per-ligand ``Status`` cell (priority order).

    * ``dock_failed``          - tier-1 affinity missing / >= 900 sentinel, the
                                  runner flagged the ligand as a failed dock, or
                                  the affinity is positive (``> 0 kcal/mol``): a
                                  positive binding free energy is not a score and
                                  is routed to ``dock_failed`` at runtime, so the
                                  export must not present it as a molecule that
                                  merely "reached tier 1".
    * ``tier3`` / ``tier2`` / ``tier1_only`` - deepest tier the ligand reached.
    """
    if not _tier1_affinity_is_valid(tier1_affinity) or str(ligand_id) in dock_failed_ids:
        return STATUS_DOCK_FAILED
    if not _affinity_is_physical(tier1_affinity):
        return STATUS_DOCK_FAILED
    if has_tier3:
        return STATUS_TIER3
    if has_tier2:
        return STATUS_TIER2
    return STATUS_TIER1_ONLY


def export_full_library_csv(
    checkpoint_state: CheckpointState | dict[int, dict[str, dict[str, Any]]],
    ligand_dict: dict[str, PreparedLigand] | None,
    out_path: Path,
    dock_failed_ids: set[str] | frozenset[str] = frozenset(),
) -> tuple[Path, int]:
    """Export one row per docked ligand (``full_library_scores.csv``, P0a-2).

    The row set is exactly the tier-1 checkpoint records - i.e. every molecule
    that was actually docked, which is what /verify T5 and the P0a acceptance
    rule ("rows == checkpoint tier-1 records") expect.  Ligands without a tier-1
    record (run aborted before docking them) are *not* invented here; they stay
    in ``funnel.csv`` as the ``aborted`` bucket.

    Tier-2 / tier-3 columns come from the respective checkpoint tiers so a
    molecule eliminated by the tier-2 ratio cut still carries its multi-seed
    score.  Text columns go through :func:`_csv_safe`; numeric columns do not.

    File encoding is UTF-8 **with BOM** and every field is quoted
    (``csv.QUOTE_ALL``): Excel would otherwise rewrite a purely numeric-looking
    ligand id (``40091e33`` -> ``4.01E+37``) and silently destroy the join key to
    the delivery tables.  Quoting the text id columns is the plan's prescribed
    defence; it deliberately does *not* use the ``="id"`` trick, which would make
    every id unparseable for pandas/R/``verify``.  Numeric cells stay fixed-decimal
    plain numbers (``_fmt_num``), so ``float(cell)`` still works for every reader
    that honours the quoting (the BOM is consumed by ``encoding="utf-8-sig"``).
    """
    by_tier = checkpoint_state if isinstance(checkpoint_state, dict) else {}
    tier1: dict[str, dict[str, Any]] = dict(by_tier.get(1, {}) or {})
    tier2: dict[str, dict[str, Any]] = dict(by_tier.get(2, {}) or {})
    tier3: dict[str, dict[str, Any]] = dict(by_tier.get(3, {}) or {})
    ligs = ligand_dict or {}
    failed_ids = {str(x) for x in (dock_failed_ids or ())}

    rows: list[tuple[tuple[int, float, str], list[str]]] = []
    for lig_id in sorted(tier1):
        rec = tier1[lig_id] or {}
        raw_aff = rec.get("affinity")
        try:
            aff1: float | None = float(raw_aff) if raw_aff is not None else None
        except (TypeError, ValueError):
            aff1 = None
        rec2 = tier2.get(lig_id) or {}
        rec3_present = lig_id in tier3
        status = classify_full_library_status(lig_id, aff1, bool(rec2), rec3_present, failed_ids)

        lig = ligs.get(lig_id)
        if lig is None:
            name, dtype, parent_id, parent_ids = lig_id, "original", None, []
        else:
            name = getattr(lig, "name", None) or lig_id
            dtype = getattr(lig, "derivative_type", "original") or "original"
            parent_id = getattr(lig, "parent_id", None)
            # ``parent_ids`` is added by P0b-7; until then a ligand has at most its
            # single ``parent_id``.  Always a JSON array so the cell is machine
            # parseable (``[]`` for an original molecule, never an empty string).
            parent_ids = list(getattr(lig, "parent_ids", None) or [])
            if not parent_ids and parent_id:
                parent_ids = [str(parent_id)]

        aff2_mean = rec2.get("affinity_mean")
        aff2_std = rec2.get("affinity_std")
        rmsd = rec2.get("pose_rmsd_seed")
        converged = rec2.get("is_converged")

        row = [
            _csv_safe(lig_id),
            _csv_safe(name or ""),
            _csv_safe(dtype or "original"),
            _csv_safe(parent_id or ""),
            _csv_safe(json.dumps([str(x) for x in parent_ids], ensure_ascii=False)),
            _fmt_num(aff1),
            _fmt_num(aff2_mean),
            _fmt_num(aff2_std),
            _fmt_num(rmsd),
            "" if converged is None else (1 if converged else 0),
            1 if rec3_present else 0,
            _csv_safe(status),
        ]
        # Sort: physical scores ascending (best first); failed / positive "scores"
        # go to the bottom (they are not results, so they must not outrank one).
        sort_aff = aff1 if _affinity_is_physical(aff1) else float("inf")
        rows.append(((0 if sort_aff != float("inf") else 1, sort_aff, lig_id), row))

    rows.sort(key=lambda item: item[0])

    n_missing_meta = sum(1 for lid in tier1 if lid not in ligs)
    if n_missing_meta:
        log.warning(
            "full_library_scores.csv: %d tier-1 ligand(s) have no PreparedLigand metadata "
            "(Name/Derivative_Type fall back to the ligand id / 'original')",
            n_missing_meta,
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # UTF-8 BOM + QUOTE_ALL: see the docstring - the BOM is what makes Excel read
    # the file as UTF-8, QUOTE_ALL keeps every text id in one quoted cell.
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(list(FULL_LIBRARY_CSV_COLUMNS))
        for _, row in rows:
            writer.writerow(row)
    log.info(
        "full_library_scores.csv: exported %d row(s) from %d tier-1 checkpoint record(s) -> %s",
        len(rows),
        len(tier1),
        out_path,
    )
    return out_path, len(rows)


# ---------------------------------------------------------------------------
# Chemotype-stratified funnel retention (P0a-3, plan v2 §4.3 ④)
# ---------------------------------------------------------------------------

CHEMOTYPE_PLAIN = "plain"
CHEMOTYPE_GLYCOSIDE = "glycoside"
CHEMOTYPE_AGLYCONE = "aglycone"
CHEMOTYPE_MACROCYCLE = "macrocycle"

#: Reporting order of the chemotype table (one row per class, always present so a
#: zero-retention class is visible instead of silently missing).
CHEMOTYPE_ORDER: tuple[str, ...] = (
    CHEMOTYPE_PLAIN,
    CHEMOTYPE_GLYCOSIDE,
    CHEMOTYPE_AGLYCONE,
    CHEMOTYPE_MACROCYCLE,
)

#: A ring with at least this many atoms is a macrocycle (the MKK4 run's 101
#: ``>= 12``-membered rings were the ones Meeko broke and the engines mangled).
MACROCYCLE_MIN_RING_SIZE = 12

#: ``funnel_by_chemotype.csv`` header (P0a-3).  ``N_*`` are molecule counts,
#: ``Retention_*`` are ``N_x / N_Input`` as fixed-decimal numbers (empty when
#: ``N_Input == 0`` so the cell never becomes a bogus 0/0).
FUNNEL_BY_CHEMOTYPE_COLUMNS: tuple[str, ...] = (
    "Chemotype",
    "N_Input",
    "N_Tier1_Scored",
    "N_Tier2_Scored",
    "N_Tier3_Scored",
    "N_Delivered",
    "N_Dock_Failed",
    "N_Eliminated",
    "Retention_Tier1",
    "Retention_Tier2",
    "Retention_Tier3",
    "Retention_Delivered",
    # P1-12 coverage gate (appended - the 12 columns above are unchanged).
    "Flag",
)

#: P1-12 coverage gate: a chemotype losing more than ``1 - 5%`` of a stage's input
#: is reported, but only once the stage's input is large enough for the rate to
#: mean anything.  Both numbers are deliberately explicit rather than "tuned":
#: at ``n = 30`` a 5% rate is 1.5 molecules, so below that a single elimination
#: flips the verdict between 0% and 3.3% and the flag would be noise.
COVERAGE_MIN_STAGE_INPUT = 30
COVERAGE_MIN_RETENTION = 0.05
#: ``Flag`` cell values.  Empty = nothing to report (the common case), which keeps
#: the column quiet and greppable.
COVERAGE_FLAG_OK = ""
COVERAGE_FLAG_LOW = "COVERAGE_LOW"


@lru_cache(maxsize=8192)
def _largest_ring_size(smiles: str) -> int:
    """Size of the largest ring in ``smiles`` (0 when it cannot be parsed)."""
    if not smiles:
        return 0
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:  # 降级兜底 - chemotype reporting must never break a run
        return 0
    if mol is None:
        return 0
    rings = mol.GetRingInfo().AtomRings()
    return max((len(ring) for ring in rings), default=0)


def classify_chemotype(lig: PreparedLigand | None, ligand_id: str = "") -> str:
    """Bucket one ligand into ``plain / glycoside / aglycone / macrocycle``.

    Precedence is ``aglycone > glycoside > macrocycle > plain``, and each level
    consults both the metadata and the id suffix the library writes
    (``<hex>_glycoside`` / ``<hex>_aglycone``): the derivative marker is
    authoritative for aglycones (they are derived *from* a glycoside and would
    otherwise be double-counted), a sugar-bearing ligand stays a glycoside, and a
    large ring without either feature is a macrocycle.  A molecule with two
    features is counted exactly once, so the class counts always sum to the input.
    """
    lid = str(ligand_id or "")
    derivative = getattr(lig, "derivative_type", "original") if lig is not None else "original"
    profile = getattr(lig, "qc_profile", None) if lig is not None else None

    # Each level consults *both* the metadata and the id suffix the library
    # writes (``<hex>_glycoside`` / ``<hex>_aglycone``): a manifest can be
    # metadata-light or carry a stale ``is_glycoside`` flag, and the suffix is
    # the only signal that survives that gap.  The suffix tests must therefore
    # sit *before* the ring test - that test returns, and used to swallow every
    # suffix signal for macrocyclic ligands (P0b-6 / t7).
    if derivative == "aglycone" or lid.endswith("_aglycone"):
        return CHEMOTYPE_AGLYCONE
    if bool(getattr(profile, "is_glycoside", False)) or lid.endswith("_glycoside"):
        return CHEMOTYPE_GLYCOSIDE
    if lig is not None and (
        _largest_ring_size(getattr(lig, "smiles", None) or "") >= MACROCYCLE_MIN_RING_SIZE
    ):
        return CHEMOTYPE_MACROCYCLE
    return CHEMOTYPE_PLAIN


def _fmt_rate(numerator: int, denominator: int, digits: int = 4) -> str:
    if denominator <= 0:
        return ""
    return f"{numerator / denominator:.{digits}f}"


def evaluate_coverage_gate(
    counts_by_chemotype: dict[str, dict[str, int]],
) -> dict[str, dict[str, Any]]:
    """Per-chemotype per-stage coverage verdict (P1-12).

    The MKK4 delivery lost an entire chemotype (0/100 glycosides) and the only
    artefacts recorded it as a *retention number*, not as a finding - a reader had
    to notice that ``glycoside 0.0000`` was unlike the other rows.  This gate turns
    that into an explicit flag.

    For each chemotype and each stage, the *stage input* is the previous stage's
    survivor count (tier-1 input = ``N_Input``).  The stage is flagged when

        ``retention < COVERAGE_MIN_RETENTION`` **and** ``stage_input >= COVERAGE_MIN_STAGE_INPUT``

    Both halves matter: without the rate test every small chemotype looks broken,
    and without the input test a chemotype of 4 molecules where 1 survives to
    tier-3 would be flagged at 25%-of-nothing.  The thresholds are exposed as
    module constants so a project can point at them instead of re-deriving them.

    Delivered coverage is measured against ``N_Input`` (the whole chemotype), which
    is what a reviewer means by "did any of this chemotype make it through".

    Args:
        counts_by_chemotype: ``{chemotype: {...counts...}}`` as built by
            :func:`export_funnel_by_chemotype_csv`.

    Returns:
        ``{chemotype: {"flag": str, "stages": {stage: {...}}}}`` where ``stages``
        carries ``input``/``kept``/``retention``/``flagged`` for every stage.
    """
    # (label, numerator key, denominator key, denominator fallback key)
    stages: tuple[tuple[str, str], ...] = (
        ("tier1", "input"),
        ("tier2", "tier1"),
        ("tier3", "tier2"),
        ("delivered", "input"),
    )
    verdicts: dict[str, dict[str, Any]] = {}
    for name, c in counts_by_chemotype.items():
        stage_info: dict[str, dict[str, Any]] = {}
        flagged_stages: list[str] = []
        for stage, denom_key in stages:
            kept = int(c.get(stage, 0))
            denom = int(c.get(denom_key, 0))
            retention = (kept / denom) if denom > 0 else None
            low = (
                retention is not None
                and denom >= COVERAGE_MIN_STAGE_INPUT
                and retention < COVERAGE_MIN_RETENTION
            )
            stage_info[stage] = {
                "input": denom,
                "kept": kept,
                "retention": retention,
                "flagged": low,
            }
            if low:
                flagged_stages.append(stage)
        verdicts[name] = {
            "flag": COVERAGE_FLAG_LOW if flagged_stages else COVERAGE_FLAG_OK,
            "stages": stage_info,
            "flagged_stages": flagged_stages,
        }
    return verdicts


def export_funnel_by_chemotype_csv(
    checkpoint_state: CheckpointState | dict[int, dict[str, dict[str, Any]]],
    ligand_dict: dict[str, PreparedLigand] | None,
    out_path: Path,
    delivered_ids: set[str] | frozenset[str] | None = None,
    dock_failed_ids: set[str] | frozenset[str] | None = None,
    eliminated_by: dict[str, str] | None = None,
) -> tuple[Path, int]:
    """Write per-chemotype retention rates (``funnel_by_chemotype.csv``, P0a-3).

    The table answers the question the MKK4 post-mortem could not: *at which
    stage does each chemotype disappear?*  For that run the answer was "完整糖苷
    Top 100 存活 0/100", but with no chemotype-stratified ledger the cause could
    only be inferred.  One row per chemotype (all four always present), counts from
    the checkpoint + the elimination ledger, rates as ``count / N_Input``.
    """
    by_tier = checkpoint_state if isinstance(checkpoint_state, dict) else {}
    tier1: dict[str, dict[str, Any]] = dict(by_tier.get(1, {}) or {})
    tier2: dict[str, dict[str, Any]] = dict(by_tier.get(2, {}) or {})
    tier3: dict[str, dict[str, Any]] = dict(by_tier.get(3, {}) or {})
    ligs = ligand_dict or {}
    delivered = {str(x) for x in (delivered_ids or ())}
    failed = {str(x) for x in (dock_failed_ids or ())}
    eliminated = dict(eliminated_by or {})

    chemotype_of: dict[str, str] = {
        str(lid): classify_chemotype(lig, str(lid)) for lid, lig in ligs.items()
    }

    def _bucket(ligand_id: str) -> str:
        # A tier-1 record without PreparedLigand metadata (manifest gap) is still
        # counted: classify from the id suffix instead of dropping the row.
        return chemotype_of.get(str(ligand_id)) or classify_chemotype(None, str(ligand_id))

    counts: dict[str, dict[str, int]] = {
        name: {
            "input": 0,
            "tier1": 0,
            "tier2": 0,
            "tier3": 0,
            "delivered": 0,
            "failed": 0,
            "eliminated": 0,
        }
        for name in CHEMOTYPE_ORDER
    }
    for lid in ligs:
        counts[_bucket(lid)]["input"] += 1
    for lid in tier1:
        counts[_bucket(lid)]["tier1"] += 1
    for lid in tier2:
        counts[_bucket(lid)]["tier2"] += 1
    for lid in tier3:
        counts[_bucket(lid)]["tier3"] += 1
    for lid in delivered:
        counts[_bucket(lid)]["delivered"] += 1
    for lid in failed:
        counts[_bucket(lid)]["failed"] += 1
    for lid, reason in eliminated.items():
        if reason in FUNNEL_ELIMINATED_BY:
            counts[_bucket(lid)]["eliminated"] += 1

    # P1-12 coverage gate: flag a chemotype that a stage nearly wiped out.
    coverage = evaluate_coverage_gate(counts)

    rows: list[list[str]] = []
    for name in CHEMOTYPE_ORDER:
        c = counts[name]
        rows.append(
            [
                name,
                str(c["input"]),
                str(c["tier1"]),
                str(c["tier2"]),
                str(c["tier3"]),
                str(c["delivered"]),
                str(c["failed"]),
                str(c["eliminated"]),
                _fmt_rate(c["tier1"], c["input"]),
                _fmt_rate(c["tier2"], c["input"]),
                _fmt_rate(c["tier3"], c["input"]),
                _fmt_rate(c["delivered"], c["input"]),
                coverage[name]["flag"],
            ]
        )

    for name in CHEMOTYPE_ORDER:
        verdict = coverage[name]
        if verdict["flag"] != COVERAGE_FLAG_LOW:
            continue
        detail = ", ".join(
            f"{stage} {verdict['stages'][stage]['kept']}/{verdict['stages'][stage]['input']}"
            f" = {verdict['stages'][stage]['retention']:.4f}"
            for stage in verdict["flagged_stages"]
        )
        log.warning(
            "COVERAGE_LOW: chemotype %r loses more than %.0f%% of a stage with "
            "input >= %d (%s). This is a coverage finding, not just a low number - "
            "check whether the chemotype is being systematically excluded.",
            name,
            (1.0 - COVERAGE_MIN_RETENTION) * 100,
            COVERAGE_MIN_STAGE_INPUT,
            detail,
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(list(FUNNEL_BY_CHEMOTYPE_COLUMNS))
        writer.writerows(rows)
    log.info("funnel_by_chemotype.csv: %d chemotype row(s) -> %s", len(rows), out_path)
    return out_path, len(rows)
