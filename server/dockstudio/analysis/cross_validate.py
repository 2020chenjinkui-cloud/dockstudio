"""Cross-conformation consistency matrix (P2-13).

Docking the same ligands against two receptor conformations (MKK4: ``8YP5`` vs
``3ALN``) is only informative if the two result tables are compared on *identical
molecules*.  :func:`build_cross_matrix` joins any number of ``screening_results.csv``
files on the ligand's InChIKey skeleton (first 14 characters; stereo/charge layers
differ between preparation routes) and reports, per ligand and per run,

* affinity / CNN score / anchor ratio / PLIP anchor H-bonds / ECR rank,
* the affinity spread across conformations and a ``consistent`` flag
  (present in every run **and** spread <= ``max_affinity_spread``),

plus run-level agreement: Spearman rank correlation of the affinities for each pair,
top-N overlap and the fraction of bidentate-hinge hits that survive in every run.

This compares result *tables*; it does not dock.  Each run keeps its own receptor,
box and seeds - the provenance lives in the run directory, not here.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

AFFINITY_COL = "Affinity_Mean_kcal_mol"
METRIC_COLUMNS: tuple[tuple[str, str], ...] = (
    ("affinity", AFFINITY_COL),
    ("cnn", "CNN_Score"),
    ("anchor", "Anchor_Match_Ratio"),
    ("plip_anchor_hb", "PLIP_Anchor_HBonds"),
    ("motif", "PLIP_Motif_Score"),
    ("ecr_rank", "ECR_Rank"),
)


@dataclass(frozen=True)
class RunTable:
    label: str
    path: Path
    rows: dict[str, dict[str, str]]  # ligand key -> row


def ligand_key(row: dict[str, str]) -> str:
    """InChIKey skeleton when available, otherwise the ligand name."""
    ik = (row.get("InChIKey") or "").strip()
    if len(ik) >= 14:
        return ik[:14]
    return (row.get("Ligand_Name") or row.get("Ligand_ID") or "").strip()


def load_run_table(label: str, path: Path) -> RunTable:
    """Load one ``screening_results.csv`` (or a run directory containing it)."""
    p = Path(path)
    if p.is_dir():
        p = p / "screening_results.csv"
    if not p.is_file():
        raise FileNotFoundError(f"screening_results.csv not found: {p}")
    with open(p, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or AFFINITY_COL not in reader.fieldnames:
            raise ValueError(f"{p} is not a screening_results.csv (no {AFFINITY_COL} column)")
        rows: dict[str, dict[str, str]] = {}
        for row in reader:
            key = ligand_key(row)
            if key and key not in rows:  # first occurrence wins (table is rank-ordered)
                rows[key] = row
    return RunTable(label=label, path=p, rows=rows)


def _num(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        x = float(value)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float | None:
    """Spearman rho with average ranks; ``None`` when undefined (n<3 or constant)."""
    if len(x) != len(y) or len(x) < 3:
        return None
    rx, ry = _ranks(x), _ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return None if den == 0 else round(num / den, 4)


def build_cross_matrix(
    tables: list[RunTable],
    *,
    top_n: int = 10,
    max_affinity_spread: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join the run tables and return ``(matrix_rows, summary)``."""
    if len(tables) < 2:
        raise ValueError("cross-validation needs at least two result tables")
    labels = [t.label for t in tables]
    if len(set(labels)) != len(labels):
        raise ValueError(f"run labels must be unique, got {labels}")

    keys: list[str] = []
    seen: set[str] = set()
    for t in tables:
        for k in t.rows:
            if k not in seen:
                seen.add(k)
                keys.append(k)

    matrix: list[dict[str, Any]] = []
    for key in keys:
        entry: dict[str, Any] = {"ligand_key": key}
        affs: list[float] = []
        present = 0
        bidentate: list[bool | None] = []
        for t in tables:
            row = t.rows.get(key)
            if row is None:
                for short, _ in METRIC_COLUMNS:
                    entry[f"{t.label}.{short}"] = None
                bidentate.append(None)
                continue
            present += 1
            entry.setdefault("name", row.get("Ligand_Name", ""))
            for short, col in METRIC_COLUMNS:
                entry[f"{t.label}.{short}"] = _num(row.get(col))
            a = _num(row.get(AFFINITY_COL))
            if a is not None:
                affs.append(a)
            raw_bi = (row.get("PLIP_Bidentate_Hit") or "").strip()
            bidentate.append(None if raw_bi == "" else raw_bi == "1")
        entry["n_runs_present"] = present
        entry["affinity_spread"] = round(max(affs) - min(affs), 3) if len(affs) >= 2 else None
        entry["affinity_mean"] = round(statistics.fmean(affs), 3) if affs else None
        entry["consistent"] = bool(
            present == len(tables)
            and entry["affinity_spread"] is not None
            and entry["affinity_spread"] <= max_affinity_spread
        )
        entry["bidentate_all_runs"] = (
            all(b is True for b in bidentate) if all(b is not None for b in bidentate) else None
        )
        entry["bidentate_any_run"] = any(b is True for b in bidentate)
        matrix.append(entry)

    common = [m for m in matrix if m["n_runs_present"] == len(tables)]
    pairs: list[dict[str, Any]] = []
    for a, b in itertools.combinations(tables, 2):
        shared = [
            m
            for m in matrix
            if m.get(f"{a.label}.affinity") is not None and m.get(f"{b.label}.affinity") is not None
        ]
        xs = [m[f"{a.label}.affinity"] for m in shared]
        ys = [m[f"{b.label}.affinity"] for m in shared]
        top_a = {
            m["ligand_key"] for m in sorted(shared, key=lambda m: m[f"{a.label}.affinity"])[:top_n]
        }
        top_b = {
            m["ligand_key"] for m in sorted(shared, key=lambda m: m[f"{b.label}.affinity"])[:top_n]
        }
        pairs.append(
            {
                "pair": [a.label, b.label],
                "n_shared": len(shared),
                "spearman_affinity": spearman(xs, ys),
                "top_n": top_n,
                "top_n_overlap": len(top_a & top_b),
                "mean_abs_affinity_delta": round(
                    statistics.fmean(abs(x - y) for x, y in zip(xs, ys)), 3
                )
                if shared
                else None,
            }
        )
    any_bi = [m for m in common if m["bidentate_any_run"]]
    retained = [m for m in any_bi if m["bidentate_all_runs"] is True]
    summary = {
        "runs": [{"label": t.label, "path": str(t.path), "n_ligands": len(t.rows)} for t in tables],
        "n_union": len(matrix),
        "n_common_all_runs": len(common),
        "n_consistent": sum(1 for m in matrix if m["consistent"]),
        "max_affinity_spread": max_affinity_spread,
        "pairs": pairs,
        "bidentate_hits_any_run": len(any_bi),
        "bidentate_retained_all_runs": len(retained),
        "bidentate_retention": round(len(retained) / len(any_bi), 3) if any_bi else None,
    }
    return matrix, summary


def write_cross_matrix(
    matrix: list[dict[str, Any]], summary: dict[str, Any], out_dir: Path
) -> tuple[Path, Path]:
    """Write ``cross_validation_matrix.csv`` (BOM + QUOTE_ALL) and ``cross_validation_summary.json``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    for row in matrix:
        for k in row:
            if k not in columns:
                columns.append(k)
    csv_path = out / "cross_validation_matrix.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, quoting=csv.QUOTE_ALL)
        writer.writerow(columns)
        for row in matrix:
            writer.writerow(["" if row.get(c) is None else row.get(c) for c in columns])
    json_path = out / "cross_validation_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return csv_path, json_path
