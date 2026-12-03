"""MD post-analysis QC (P2-15 / §9.2.6): dual-scope metrics with verified numbering.

A whole-chain RMSD/RMSF is dominated by disordered termini and long loops (MKK4:
residues 316-318 reach 8-11 Å) and says almost nothing about the kinase fold.
:func:`analyze_md` therefore always reports **both** scopes side by side:

* global - ``full_bb_rmsd_A`` / ``full_ca_rmsf_A`` / ``prot_rg_A``;
* domain - ``core_domain_rmsf_A`` (default UniProt 102-367 minus the 250-285
  loop), ``hinge_rmsf_A`` (178-181) and the excluded ``flex_loop_termini_rmsf_A``.

Numbering is checked, not assumed: the ``tpr_resid`` -> ``uniprot_resid`` offset
of the RMSF table must be one constant (MKK4: ``+79``) and, when a
``residue_mapping.json`` from :mod:`md_export` is supplied, must equal the mapping's
offset - a +79 shift applied to the wrong residue would silently report GLU179 as
another residue's hydrogen bond.

Pure ``csv`` + ``statistics``: no pandas / MDAnalysis dependency, so the numbers
can be reproduced from the ``analysis/*.csv`` files an MD run already wrote.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

#: MKK4 kinase-domain defaults (UniProt numbering), the ranges used by the 9-system study.
DEFAULT_CORE_RANGE: tuple[int, int] = (102, 367)
DEFAULT_CORE_EXCLUDE: tuple[int, int] = (250, 285)
DEFAULT_HINGE_RANGE: tuple[int, int] = (178, 181)
DEFAULT_WINDOW_NS: tuple[float, float] = (10.0, 20.0)


def parse_range(text: str | Sequence[int]) -> tuple[int, int]:
    """``"102-367"`` / ``(102, 367)`` -> ``(102, 367)`` with ``lo <= hi`` enforced."""
    if isinstance(text, str):
        parts = text.replace("..", "-").replace(":", "-").split("-")
        if len(parts) != 2:
            raise ValueError(f"range must look like '102-367', got {text!r}")
        lo, hi = int(parts[0]), int(parts[1])
    else:
        lo, hi = int(text[0]), int(text[1])
    if lo > hi:
        raise ValueError(f"range start {lo} is greater than end {hi}")
    return lo, hi


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 3) if values else None


def _std(values: list[float]) -> float | None:
    return round(statistics.stdev(values), 3) if len(values) > 1 else None


def _float(row: dict[str, str], key: str) -> float | None:
    raw = row.get(key)
    if raw is None or raw == "":
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def check_residue_offset(
    rows: list[dict[str, str]],
    mapping_json: Path | None = None,
) -> dict[str, Any]:
    """Verify that ``uniprot_resid - tpr_resid`` is one constant (and matches the mapping)."""
    offsets = set()
    for row in rows:
        try:
            offsets.add(int(row["uniprot_resid"]) - int(row["tpr_resid"]))
        except (KeyError, ValueError):
            continue
    info: dict[str, Any] = {
        "constant": len(offsets) == 1,
        "offset": next(iter(offsets)) if len(offsets) == 1 else None,
        "distinct_offsets": sorted(offsets),
        "mapping_agrees": None,
    }
    if mapping_json is not None:
        mapping = json.loads(Path(mapping_json).read_text(encoding="utf-8"))
        # md_export stores ``offset = resnum - md_index``; the RMSF table stores
        # ``uniprot - tpr`` - the same quantity.
        map_offset = mapping.get("offset")
        info["mapping_offset"] = map_offset
        info["mapping_agrees"] = bool(
            info["constant"] and map_offset is not None and map_offset == info["offset"]
        )
    return info


def analyze_md(
    rmsf_csv: Path,
    timeseries_csv: Path | None = None,
    *,
    core_range: tuple[int, int] = DEFAULT_CORE_RANGE,
    core_exclude: tuple[int, int] | None = DEFAULT_CORE_EXCLUDE,
    hinge_range: tuple[int, int] = DEFAULT_HINGE_RANGE,
    window_ns: tuple[float, float] | None = DEFAULT_WINDOW_NS,
    residue_mapping: Path | None = None,
) -> dict[str, Any]:
    """Dual-scope MD QC from an ``ca_rmsf.csv`` (+ optional ``timeseries.csv``)."""
    rows = _read_csv(Path(rmsf_csv))
    if not rows:
        raise ValueError(f"empty RMSF table: {rmsf_csv}")
    for column in ("uniprot_resid", "rmsf_A"):
        if column not in rows[0]:
            raise ValueError(f"RMSF table {rmsf_csv} lacks required column {column!r}")

    c_lo, c_hi = core_range

    def in_exclude(resid: int) -> bool:
        return core_exclude is not None and core_exclude[0] <= resid <= core_exclude[1]

    all_vals: list[float] = []
    core_vals: list[float] = []
    hinge_vals: list[float] = []
    flex_vals: list[float] = []
    ranked: list[tuple[float, str]] = []
    for row in rows:
        try:
            resid = int(row["uniprot_resid"])
        except ValueError:
            continue
        rmsf = _float(row, "rmsf_A")
        if rmsf is None:
            continue
        all_vals.append(rmsf)
        ranked.append((rmsf, f"{row.get('resname', '')}{resid}"))
        is_core = c_lo <= resid <= c_hi and not in_exclude(resid)
        if is_core:
            core_vals.append(rmsf)
        else:
            flex_vals.append(rmsf)
        if hinge_range[0] <= resid <= hinge_range[1]:
            hinge_vals.append(rmsf)
    ranked.sort(reverse=True)

    report: dict[str, Any] = {
        "n_residues": len(all_vals),
        "core_range": list(core_range),
        "core_exclude": list(core_exclude) if core_exclude else None,
        "hinge_range": list(hinge_range),
        # scope 1: whole chain (kept for comparability with older reports)
        "full_ca_rmsf_A": _mean(all_vals),
        # scope 2: structured domain and pocket
        "core_domain_rmsf_A": _mean(core_vals),
        "hinge_rmsf_A": _mean(hinge_vals),
        "flex_loop_termini_rmsf_A": _mean(flex_vals),
        "n_core": len(core_vals),
        "n_hinge": len(hinge_vals),
        "top3_rmsf": [f"{label}:{value:.2f}" for value, label in ranked[:3]],
        "residue_offset": check_residue_offset(rows, residue_mapping),
    }

    if timeseries_csv is not None:
        ts = _read_csv(Path(timeseries_csv))
        lo, hi = window_ns if window_ns is not None else (-math.inf, math.inf)
        bb: list[float] = []
        lig: list[float] = []
        rg: list[float] = []
        for row in ts:
            t = _float(row, "time_ns")
            if t is None or not (lo <= t <= hi):
                continue
            for column, bucket in (
                ("prot_bb_rmsd_A", bb),
                ("lig_rmsd_A", lig),
                ("prot_rg_A", rg),
            ):
                value = _float(row, column)
                if value is not None:
                    bucket.append(value)
        report.update(
            {
                "window_ns": list(window_ns) if window_ns is not None else None,
                "n_frames": len(bb),
                "full_bb_rmsd_A": _mean(bb),
                "full_bb_rmsd_sd_A": _std(bb),
                "lig_rmsd_A": _mean(lig),
                "lig_rmsd_sd_A": _std(lig),
                "prot_rg_A": _mean(rg),
            }
        )
    return report


def format_md_report(report: dict[str, Any]) -> str:
    """Compact two-scope text table for the CLI."""
    lines = [
        "scope     metric                       value",
        f"global    full_ca_rmsf_A               {report['full_ca_rmsf_A']}",
        (
            f"domain    core_domain_rmsf_A           {report['core_domain_rmsf_A']}"
            f"   (n={report['n_core']}, {report['core_range']} minus {report['core_exclude']})"
        ),
        f"pocket    hinge_rmsf_A                 {report['hinge_rmsf_A']}   {report['hinge_range']}",
        f"excluded  flex_loop_termini_rmsf_A     {report['flex_loop_termini_rmsf_A']}",
    ]
    if "full_bb_rmsd_A" in report:
        lines += [
            (
                f"global    full_bb_rmsd_A               {report['full_bb_rmsd_A']}"
                f" ± {report['full_bb_rmsd_sd_A']}  (window {report['window_ns']} ns, n={report['n_frames']})"
            ),
            f"global    prot_rg_A                    {report['prot_rg_A']}",
            f"ligand    lig_rmsd_A                   {report['lig_rmsd_A']} ± {report['lig_rmsd_sd_A']}",
        ]
    off = report["residue_offset"]
    lines.append(
        f"numbering offset (uniprot - tpr) = {off['offset']}  constant={off['constant']}"
        + (f"  mapping_agrees={off['mapping_agrees']}" if off["mapping_agrees"] is not None else "")
    )
    lines.append("top3 RMSF: " + "; ".join(report["top3_rmsf"]))
    return "\n".join(lines)
