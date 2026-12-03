"""t5 / P1-9 C counterfactual: veto -> penalty tiering on the real 971 tier-2 rows.

Runs the *product* decision function (``evaluate_strain_verdict``) over the 971
tier-2 rows that t2 measured on kui-server (three real Uni-Dock seeds, same
engine/params as production), and asks the only question the default change is
entitled to answer: which molecules does the 8 kcal/mol veto delete that the
16 kcal/mol hard cap keeps, and does that change the delivered top-100?

Nothing here re-docks anything: the recorded ``strain_energy`` /
``affinity_corrected`` / ``sile`` / ``is_converged`` are t2's measured values.

Run:
    cd server && python ../scripts/p1_strain_counterfactual.py
    PYTHONPATH=<worktree>/server python scripts/p1_strain_counterfactual.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import dockstudio
from dockstudio.analysis.scoring_rigor import (
    STRAIN_MODE_PENALTY,
    STRAIN_MODE_VETO,
    evaluate_strain_verdict,
)

# t1/P1_BASELINE discipline: a bare ``python`` from the worktree root silently
# imports the main tree's P0 code.  Print and assert the resolved file.
print(f"IMPORT dockstudio.__file__ = {dockstudio.__file__}")
assert "dockstudio-p1" in str(dockstudio.__file__), (
    "resolved the wrong tree - run from server/ or set PYTHONPATH=<worktree>/server"
)

#: Default evidence directory (t5's measured inputs).  Overridable with
#: ``--qa-dir`` / ``$P1_QA_DIR`` so this script stays runnable on any machine
#: that has the two files - a hardcoded absolute path is exactly the defect
#: P0's ``check_nonp0.py`` was called out for.
DEFAULT_QA_DIR = Path("/Volumes/e-pan/分子对接/qa_p1_strain")
ROWS_NAME = "tier2_results.json"
CLASSIFICATION_NAME = "classification.json"

VETO_THRESHOLD = 8.0
PENALTY_CAP = 16.0
K = 100  # production tier2_max_candidates


def resolve_qa_dir(cli_value: str | None) -> Path:
    """Pick the evidence directory: ``--qa-dir`` > ``$P1_QA_DIR`` > default.

    Fails with a readable message (not a traceback) when the directory or one of
    its two inputs is missing - the whole point of making this configurable is
    that the default path is *not* assumed to exist everywhere.
    """
    if cli_value:
        qa_dir = Path(cli_value)
    elif os.environ.get("P1_QA_DIR"):
        qa_dir = Path(os.environ["P1_QA_DIR"])
    else:
        qa_dir = DEFAULT_QA_DIR

    if not qa_dir.is_dir():
        raise SystemExit(
            f"[p1_strain_counterfactual] evidence dir not found: {qa_dir}\n"
            f"  pass --qa-dir <dir> (or set P1_QA_DIR) pointing at the directory that "
            f"holds {ROWS_NAME} and {CLASSIFICATION_NAME}."
        )
    missing = [n for n in (ROWS_NAME, CLASSIFICATION_NAME) if not (qa_dir / n).is_file()]
    if missing:
        raise SystemExit(
            f"[p1_strain_counterfactual] {qa_dir} is missing {', '.join(missing)}.\n"
            f"  that directory must contain both t5 evidence files."
        )
    return qa_dir


def _load(qa_dir: Path) -> tuple[list[dict], dict]:
    rows_path = qa_dir / ROWS_NAME
    classification_path = qa_dir / CLASSIFICATION_NAME
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    classification = json.loads(classification_path.read_text(encoding="utf-8"))
    print(
        f"INPUT {rows_path} sha256={hashlib.sha256(rows_path.read_bytes()).hexdigest()[:16]} rows={len(rows)}"
    )
    print(
        f"INPUT {classification_path} sha256={hashlib.sha256(classification_path.read_bytes()).hexdigest()[:16]}"
    )
    return rows, classification


def _chemotype(ligand_id: str) -> str:
    return "glycoside" if str(ligand_id).endswith("_glycoside") else "other"


def _qc(rows: list[dict], mode: str) -> list[dict]:
    """Rows accepted by tier-2 QC under ``mode`` (convergence + strain verdict)."""
    kept = []
    for row in rows:
        strain = float(row.get("strain_energy") or 0.0)
        verdict = evaluate_strain_verdict(
            strain,
            mode=mode,
            threshold=VETO_THRESHOLD,
            hard_cap=PENALTY_CAP,
            pose_is_real=True,
        )
        if row.get("is_converged") and verdict.is_strain_ok:
            kept.append(
                {
                    "ligand_id": row["ligand_id"],
                    "sile": float(row.get("sile") or 0.0),
                    "strain": strain,
                    "affinity_mean": row.get("affinity_mean"),
                    "affinity_corrected": row.get("affinity_corrected"),
                    "chemotype": _chemotype(row["ligand_id"]),
                    "mode": verdict.mode,
                    "above_threshold": verdict.above_threshold,
                }
            )
    return kept


def _top(kept: list[dict], k: int) -> list[dict]:
    return sorted(kept, key=lambda r: r["sile"], reverse=True)[:k]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="p1_strain_counterfactual",
        description="P1-9 veto->penalty counterfactual over t5's measured tier-2 rows.",
    )
    parser.add_argument(
        "--qa-dir",
        default=None,
        help=f"directory holding {ROWS_NAME} and {CLASSIFICATION_NAME} "
        f"(default: $P1_QA_DIR, else {DEFAULT_QA_DIR})",
    )
    args = parser.parse_args(argv)

    qa_dir = resolve_qa_dir(args.qa_dir)
    rows, classification = _load(qa_dir)

    veto_kept = _qc(rows, STRAIN_MODE_VETO)
    penalty_kept = _qc(rows, STRAIN_MODE_PENALTY)
    veto_top = _top(veto_kept, K)
    penalty_top = _top(penalty_kept, K)

    veto_ids = {r["ligand_id"] for r in veto_kept}
    penalty_ids = {r["ligand_id"] for r in penalty_kept}

    print("\n== 1. QC acceptance (convergence + strain verdict) ==")
    print(f"n_tier2              = {len(rows)}")
    print(
        f"veto    (strain>8 rejects)   : n_qc={len(veto_kept):4d}  glycoside={sum(r['chemotype'] == 'glycoside' for r in veto_kept)}"
    )
    print(
        f"penalty (strain>16 rejects)  : n_qc={len(penalty_kept):4d}  glycoside={sum(r['chemotype'] == 'glycoside' for r in penalty_kept)}"
    )
    print(f"rescued by the higher line   : {len(penalty_ids - veto_ids)}")
    print(
        f"lost by the higher line      : {len(veto_ids - penalty_ids)} (must be 0: a cap >= the veto line is a monotone superset)"
    )

    # t2's own number for the converged-and-QC-passing population, as a control.
    print(
        f"t2 classification.json n_converged_qc = {classification['n_converged_qc']} (veto-era definition)"
    )

    print("\n== 2. Which molecules cross, and how far ==")
    rescued = sorted(
        (r for r in penalty_kept if r["ligand_id"] not in veto_ids),
        key=lambda r: r["sile"],
        reverse=True,
    )
    for r in rescued:
        print(
            f"  RESCUED {r['ligand_id']:<22} strain={r['strain']:7.2f} "
            f"sile={r['sile']:.4f} chemotype={r['chemotype']}"
        )
    print(f"  rescued glycosides = {sum(r['chemotype'] == 'glycoside' for r in rescued)}")

    print("\n== 3. Delivered top-100 (k=100, ranked by corrected SILE) ==")
    v_ids = {r["ligand_id"] for r in veto_top}
    p_ids = {r["ligand_id"] for r in penalty_top}
    print(
        f"veto    top100: glycoside={sum(r['chemotype'] == 'glycoside' for r in veto_top)} "
        f"sile_cutoff={veto_top[-1]['sile']:.4f}"
    )
    print(
        f"penalty top100: glycoside={sum(r['chemotype'] == 'glycoside' for r in penalty_top)} "
        f"sile_cutoff={penalty_top[-1]['sile']:.4f}"
    )
    print(f"overlap veto/penalty top100 = {len(v_ids & p_ids)}/100")
    entered = sorted(p_ids - v_ids)
    print(f"molecules entering the top100 under penalty: {len(entered)} -> {entered[:10]}")

    print("\n== 4. Glycosides: the counter-evidence the report must carry ==")
    glyco_rescued = [r for r in rescued if r["chemotype"] == "glycoside"]
    print(f"rescue candidates (all chemotypes) = {len(rescued)}")
    print(f"of which glycosides                = {len(glyco_rescued)}")
    glyco_in_penalty_top = [r for r in penalty_top if r["chemotype"] == "glycoside"]
    glyco_in_veto_top = [r for r in veto_top if r["chemotype"] == "glycoside"]
    print(f"glycosides in veto top100     = {len(glyco_in_veto_top)}")
    print(f"glycosides in penalty top100  = {len(glyco_in_penalty_top)}")
    for r in glyco_in_penalty_top:
        print(
            f"  GLYCOSIDE IN TOP100 {r['ligand_id']} strain={r['strain']:.2f} "
            f"sile={r['sile']:.4f} above_threshold={r['above_threshold']}"
        )

    print("\n== 5. Strain distribution by chemotype (the size artefact) ==")
    for label, subset in (
        ("glycoside", [r for r in rows if _chemotype(r["ligand_id"]) == "glycoside"]),
        ("other", [r for r in rows if _chemotype(r["ligand_id"]) != "glycoside"]),
    ):
        strains = sorted(float(r.get("strain_energy") or 0.0) for r in subset)
        if not strains:
            continue
        median = strains[len(strains) // 2]
        print(
            f"  {label:<9} n={len(strains):4d} median={median:6.2f} "
            f"max={strains[-1]:6.2f} n>8={sum(s > 8 for s in strains):4d} n>16={sum(s > 16 for s in strains):3d}"
        )
    top100_strains = sorted(r["strain"] for r in veto_top)
    print(
        f"  veto top100 strain: median={top100_strains[len(top100_strains) // 2]:.2f} max={top100_strains[-1]:.2f}"
    )

    print("\n== 6. Reason buckets among every tier-2 row (production order: convergence first) ==")
    reasons = Counter()
    for row in rows:
        classification_reason = classification["reasons"].get(row["ligand_id"], [None, None])[0]
        if not row.get("is_converged"):
            reasons["tier2_convergence"] += 1
        elif not evaluate_strain_verdict(
            float(row.get("strain_energy") or 0.0),
            mode=STRAIN_MODE_VETO,
            threshold=VETO_THRESHOLD,
            hard_cap=PENALTY_CAP,
        ).is_strain_ok:
            reasons["tier2_strain (veto)"] += 1
        else:
            reasons["passed QC"] += 1
        if classification_reason and classification_reason not in reasons:
            reasons[f"t2-recorded:{classification_reason}"] += 1
    for name, count in sorted(reasons.items()):
        print(f"  {name:<28} {count:4d}")

    print("\n== 7. Headline (machine-checkable) ==")
    print(f"RESCUED_TOTAL={len(rescued)}")
    print(f"RESCUED_GLYCOSIDE={len(glyco_rescued)}")
    print(f"GLYCOSIDE_IN_VETO_TOP100={len(glyco_in_veto_top)}")
    print(f"GLYCOSIDE_IN_PENALTY_TOP100={len(glyco_in_penalty_top)}")
    print(f"LOST_TOTAL={len(veto_ids - penalty_ids)}")
    if len(veto_ids - penalty_ids):
        print("MONOTONICITY VIOLATED - the cap is stricter than the veto line")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
