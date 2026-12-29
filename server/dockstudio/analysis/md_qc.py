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

import numpy as np
from scipy import stats as scipy_stats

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


# ---------------------------------------------------------------------------
# Chodera (JCTC 2016) automatic equilibration & autocorrelation statistics
# ---------------------------------------------------------------------------


def statistical_inefficiency(values: Sequence[float]) -> float:
    """Estimate statistical inefficiency ``g >= 1.0`` via FFT autocorrelation.

    Uses ``pymbar.timeseries.statistical_inefficiency`` when available, otherwise
    a zero-dependency NumPy FFT autocorrelation with initial positive cutoff.
    """
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n < 3:
        return 1.0
    var = float(np.var(arr, ddof=1))
    if not math.isfinite(var) or var <= 1e-12:
        return 1.0
    try:
        from pymbar import timeseries  # type: ignore[import-not-found]

        return max(1.0, float(timeseries.statistical_inefficiency(arr, fast=True)))
    except Exception:
        pass
    centered = arr - float(np.mean(arr))
    size = 1 << (2 * n - 1).bit_length()
    fft_x = np.fft.rfft(centered, n=size)
    acf = np.fft.irfft(fft_x * np.conjugate(fft_x), n=size)[:n]
    denom = float(acf[0])
    if not math.isfinite(denom) or denom <= 1e-12:
        return 1.0
    c = acf / denom
    g = 1.0
    for t in range(1, n - 1):
        if c[t] <= 0.0:
            break
        g += 2.0 * (1.0 - t / n) * float(c[t])
    return max(1.0, float(g))


def detect_equilibration(
    values: Sequence[float],
    time_ns: Sequence[float] | None = None,
    *,
    exact: bool = False,
) -> dict[str, Any]:
    """Chodera (JCTC 2016) automated equilibration detection & decorrelated SE.

    Maximizes effective sample size ``N_eff = (N - t0) / g`` over candidate
    discard points ``t0`` (using a coarse-then-local scan when ``N > 512`` and
    ``not exact``).  Refuses to fabricate ``g`` or ``N_eff`` when series length
    < 10, variance is degenerate, or sampling intervals are non-uniform.
    """
    raw = np.asarray(values, dtype=float)
    idx = np.flatnonzero(np.isfinite(raw))
    x = raw[idx]
    n = len(x)
    base: dict[str, Any] = {
        "t0_idx": None,
        "t0_ns": None,
        "g": None,
        "neff": None,
        "mean": round(float(np.mean(x)), 4) if n else None,
        "sd": round(float(np.std(x, ddof=1)), 4) if n > 1 else None,
        "se": None,
        "n": n,
        "n_total": len(raw),
        "status": "descriptive_only",
        "method": "chodera_jctc2016_numpy",
        "scan": "not_assessed",
        "scan_stride": None,
    }
    if (
        n < 10
        or (base["sd"] is not None and base["sd"] < 1e-12)
        or (len(idx) > 1 and np.ptp(np.diff(idx)) > 0)
    ):
        return base
    ts_arr: np.ndarray | None = None
    if time_ns is not None:
        ts_arr = np.asarray(time_ns, dtype=float)
        dt = np.diff(ts_arr[idx])
        if (
            np.any(~np.isfinite(dt))
            or np.any(dt <= 0)
            or (len(dt) > 1 and not np.allclose(dt, dt[0], rtol=1e-4, atol=1e-9))
        ):
            return base

    used_pymbar = False
    try:
        from pymbar import timeseries  # type: ignore[import-not-found]

        if exact or n <= 512:
            t0, g, _neff = timeseries.detect_equilibration(x)
            scan, stride = "exact", 1
        else:
            stride = math.ceil(n / 256)
            coarse, _, _ = timeseries.detect_equilibration(x, nskip=stride)
            best = (-1.0, 0, 1.0)
            for t in range(max(0, coarse - stride + 1), min(n - 9, coarse + stride)):
                gt = float(timeseries.statistical_inefficiency(x[t:], fast=True))
                score = (n - t) / gt
                if score > best[0]:
                    best = (score, t, gt)
            t0, g = int(best[1]), float(best[2])
            scan = "coarse_then_local"
        used_pymbar = True
    except Exception:
        stride = 1 if (exact or n <= 512) else math.ceil(n / 256)
        scan = "exact" if stride == 1 else "coarse_then_local"
        candidates = range(0, n - 9, stride)
        best_neff = -1.0
        best_t0 = 0
        best_g = 1.0
        for t in candidates:
            gt = statistical_inefficiency(x[t:])
            neff_t = (n - t) / gt
            if neff_t > best_neff:
                best_neff, best_t0, best_g = neff_t, t, gt
        if stride > 1:
            for t in range(max(0, best_t0 - stride + 1), min(n - 9, best_t0 + stride)):
                gt = statistical_inefficiency(x[t:])
                neff_t = (n - t) / gt
                if neff_t > best_neff:
                    best_neff, best_t0, best_g = neff_t, t, gt
        t0, g = int(best_t0), float(best_g)

    y = x[t0:]
    if len(y) < 10 or not math.isfinite(g) or g < 1.0:
        return base
    sd_y = float(np.std(y, ddof=1))
    neff = len(y) / g
    se = sd_y / math.sqrt(neff) if neff > 0 else float("nan")
    t0_global = int(idx[t0])
    t0_ns = (
        round(float(ts_arr[t0_global]), 4)
        if (ts_arr is not None and math.isfinite(ts_arr[t0_global]))
        else None
    )
    return {
        "t0_idx": t0_global,
        "t0_ns": t0_ns,
        "g": round(float(g), 3),
        "neff": round(float(neff), 2),
        "mean": round(float(np.mean(y)), 4),
        "sd": round(sd_y, 4),
        "se": round(float(se), 4),
        "n": len(y),
        "n_total": len(raw),
        "status": "estimated",
        "method": "pymbar" if used_pymbar else "chodera_jctc2016_numpy",
        "scan": scan,
        "scan_stride": stride,
    }


def aggregate_replicas(replica_means: Sequence[float]) -> dict[str, Any]:
    """Cross-replica summary: mean, SD, SE, and Student-t 95% CI (Grossfield et al. 2018)."""
    vals = [float(v) for v in replica_means if v is not None and math.isfinite(float(v))]
    n = len(vals)
    if n == 0:
        return {
            "n_replicas": 0,
            "mean": None,
            "sd": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    mean = float(np.mean(vals))
    if n == 1:
        return {
            "n_replicas": 1,
            "mean": round(mean, 4),
            "sd": None,
            "se": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    sd = float(np.std(vals, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
    half = t_crit * se
    return {
        "n_replicas": n,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "se": round(se, 4),
        "ci95_low": round(mean - half, 4),
        "ci95_high": round(mean + half, 4),
    }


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
        equilibration: dict[str, Any] = {}
        ts_all = [
            (val if (val := _float(row, "time_ns")) is not None else float("nan")) for row in ts
        ]
        for col in ("prot_bb_rmsd_A", "lig_rmsd_A", "lig_pocket_rmsd_A", "prot_rg_A"):
            if col not in ts[0]:
                continue
            vals_all = [
                (_float(row, col) if _float(row, col) is not None else float("nan")) for row in ts
            ]
            equilibration[col] = detect_equilibration(vals_all, ts_all)

        report.update(
            {
                "window_ns": list(window_ns) if window_ns is not None else None,
                "n_frames": len(bb),
                "full_bb_rmsd_A": _mean(bb),
                "full_bb_rmsd_sd_A": _std(bb),
                "lig_rmsd_A": _mean(lig),
                "lig_rmsd_sd_A": _std(lig),
                "prot_rg_A": _mean(rg),
                "equilibration": equilibration,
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
        for metric_name, eq in (report.get("equilibration") or {}).items():
            if eq.get("status") == "estimated":
                lines.append(
                    f"equil     {metric_name:<26} {eq['mean']} ± {eq['se']} "
                    f"(t0={eq['t0_ns']} ns, g={eq['g']}, Neff={eq['neff']})"
                )
    off = report["residue_offset"]
    lines.append(
        f"numbering offset (uniprot - tpr) = {off['offset']}  constant={off['constant']}"
        + (f"  mapping_agrees={off['mapping_agrees']}" if off["mapping_agrees"] is not None else "")
    )
    lines.append("top3 RMSF: " + "; ".join(report["top3_rmsf"]))
    return "\n".join(lines)
