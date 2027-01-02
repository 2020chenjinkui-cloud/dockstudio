"""Geometric pocket detection on a 1 Å grid (pure numpy/scipy, no OpenBabel).

Method ("builtin_grid"): rasterize protein heavy atoms into a grid padded by
4 Å; free voxels are those 2.0–6.5 Å from the nearest atom (clear of the
protein but still near its surface). Each free voxel gets a *burial index* =
number of protein atoms within a 12 Å sphere (a depth/concavity proxy — high
inside pocket mouths and buried grooves, low on flat surfaces). Voxels above
the 90th percentile are clustered by 6-connectivity; clusters ≥ 20 voxels are
reported as pockets ranked by voxel count. Each pocket box = cluster envelope
with 4 Å padding, clamped to 15–40 Å per side.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..logging import get_logger
from ..models import Box, Pocket, PocketResponse, PreparationError

log = get_logger("analysis.pockets")

_GRID_STEP = 1.0
_CLEAR_MIN = 2.0  # voxels closer than this to an atom are protein volume
_CLEAR_MAX = 6.5  # voxels farther than this are solvent, not pocket candidates
_BURIAL_R = 12.0  # sphere radius for the burial index
_BURIAL_Q = 0.90  # keep free voxels above this burial-index quantile
_MIN_POCKET_POINTS = 20
_BOX_MIN = 15.0
_BOX_MAX = 40.0
_PADDING = 4.0
_MARGIN = 4.0


def _load_protein_coords(pdb_path: Path) -> np.ndarray:
    coords: list[list[float]] = []
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ATOM  ") and len(line) >= 54:
            element = line[76:78].strip().upper() if len(line) >= 78 else ""
            if not element:
                element = line[12:16].strip().lstrip("0123456789")[:1].upper()
            if element == "H":
                continue
            try:
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except ValueError:
                continue
    if not coords:
        raise PreparationError(f"no protein atoms found in {pdb_path.name}")
    return np.asarray(coords, dtype=np.float64)


def detect_pockets(pdb_path: Path, top_n: int = 5) -> list[Pocket]:
    """Detect pockets in a protein PDB; returns ranked pocket boxes."""
    coords = _load_protein_coords(pdb_path)
    tree = cKDTree(coords)

    lo = coords.min(axis=0) - _MARGIN
    hi = coords.max(axis=0) + _MARGIN
    shape = np.ceil((hi - lo) / _GRID_STEP).astype(int) + 1
    atom_grid = np.zeros(shape, dtype=bool)
    idx = np.clip(np.round((coords - lo) / _GRID_STEP).astype(int), 0, shape - 1)
    atom_grid[tuple(idx.T)] = True
    # distance (in Å) from each grid voxel to the nearest protein atom
    dist = ndimage.distance_transform_edt(~atom_grid) * _GRID_STEP

    free_idx = np.argwhere((dist >= _CLEAR_MIN) & (dist < _CLEAR_MAX))
    if len(free_idx) == 0:
        return []
    world = lo + free_idx * _GRID_STEP
    from ..accel import voxel_burial_counts as _rs_voxel_burial

    burial_rs = _rs_voxel_burial(coords, world, _BURIAL_R)
    if burial_rs is not None:
        burial = burial_rs
    else:
        burial = tree.query_ball_point(world, r=_BURIAL_R, return_length=True)
    threshold = max(float(np.quantile(burial, _BURIAL_Q)), 80.0)
    candidates = free_idx[burial >= threshold]

    mask = np.zeros(shape, dtype=bool)
    if len(candidates):
        mask[tuple(candidates.T)] = True
    structure6 = ndimage.generate_binary_structure(3, 1)
    labels, n_clusters = ndimage.label(mask, structure=structure6)

    pockets: list[Pocket] = []
    for cid in range(1, n_clusters + 1):
        member = np.argwhere(labels == cid)
        if len(member) < _MIN_POCKET_POINTS:
            continue
        w = lo + member * _GRID_STEP
        center = w.mean(axis=0)
        size = np.clip((w.max(axis=0) + _PADDING) - (w.min(axis=0) - _PADDING), _BOX_MIN, _BOX_MAX)
        pockets.append(
            Pocket(
                id=0,
                center=tuple(round(float(c), 3) for c in center),  # type: ignore[arg-type]
                size=tuple(round(float(s), 3) for s in size),  # type: ignore[arg-type]
                score=0.0,
                n_points=len(member),
            )
        )
    pockets.sort(key=lambda p: p.n_points, reverse=True)
    top = pockets[: max(1, top_n)]
    if top:
        max_pts = top[0].n_points
        for rank, p in enumerate(top, start=1):
            p.id = rank
            p.score = round(p.n_points / max_pts, 3)
    log.info("pockets in %s: %d kept of %d clusters", pdb_path.name, len(top), n_clusters)
    return top


def pocket_response(
    receptor_id: str, protein_pdb: Path, cache_dir: Path, top_n: int = 5
) -> PocketResponse:
    """Detect pockets with per-(receptor_id, top_n) JSON caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"pockets_top{top_n}.json"
    cached = _load_cache(cache_path, receptor_id)
    if cached is not None:
        return cached
    pockets = detect_pockets(protein_pdb, top_n=top_n)
    response = PocketResponse(receptor_id=receptor_id, pockets=pockets)
    cache_path.write_text(response.model_dump_json(indent=2), encoding="utf-8")
    return response


def _load_cache(cache_path: Path, receptor_id: str) -> PocketResponse | None:
    if not cache_path.is_file():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if data.get("receptor_id") == receptor_id:
            return PocketResponse(**data)
    except (OSError, json.JSONDecodeError, ValueError):
        pass
    return None


# ---------------------------------------------------------------------------
# Homologous binding-site transfer (sequence alignment + Kabsch Cα overlay)
# ---------------------------------------------------------------------------

_THREE_TO_ONE: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "HID": "H",
    "HIE": "H",
    "HIP": "H",
    "HSD": "H",
    "HSE": "H",
    "HSP": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "MSE": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


def _extract_chain_ca(pdb_path: Path) -> dict[str, list[tuple[str, str, np.ndarray]]]:
    """Return ``{chain: [(reskey, aa1, ca_xyz), ...]}`` from the first MODEL of ``pdb_path``."""
    chains: dict[str, list[tuple[str, str, np.ndarray]]] = {}
    seen: set[tuple[str, str]] = set()
    for line in Path(pdb_path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  ") or len(line) < 54:
            continue
        if line[12:16].strip() != "CA":
            continue
        alt = line[16:17]
        if alt not in (" ", "A", ""):
            continue
        resname = line[17:20].strip().upper()
        aa1 = _THREE_TO_ONE.get(resname)
        if aa1 is None:
            continue
        chain = line[21:22].strip().upper() or "_"
        reskey = f"{line[22:26].strip()}{line[26:27].strip()}"
        if (chain, reskey) in seen:
            continue
        try:
            xyz = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                dtype=np.float64,
            )
        except ValueError:
            continue
        seen.add((chain, reskey))
        chains.setdefault(chain, []).append((reskey, aa1, xyz))
    return chains


def _nw_align(seq_a: str, seq_b: str) -> list[tuple[int, int]]:
    """Needleman-Wunsch global alignment (Rust fast-path with exact pure-Python fallback)."""
    n, m = len(seq_a), len(seq_b)
    if n == 0 or m == 0:
        return []
    from ..accel import nw_align as _rs_nw_align

    rs_pairs = _rs_nw_align(seq_a, seq_b)
    if rs_pairs is not None:
        return rs_pairs
    match_score, mismatch_score, gap_score = 2, -1, -2
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1, dtype=np.int32) * gap_score
    dp[0, :] = np.arange(m + 1, dtype=np.int32) * gap_score
    for i in range(1, n + 1):
        ca = seq_a[i - 1]
        prev_row = dp[i - 1]
        cur_row = dp[i]
        for j in range(1, m + 1):
            diag = prev_row[j - 1] + (match_score if ca == seq_b[j - 1] else mismatch_score)
            up = prev_row[j] + gap_score
            left = cur_row[j - 1] + gap_score
            cur_row[j] = diag if (diag >= up and diag >= left) else (max(up, left))
    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        score = match_score if seq_a[i - 1] == seq_b[j - 1] else mismatch_score
        if dp[i, j] == dp[i - 1, j - 1] + score:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif dp[i, j] == dp[i - 1, j] + gap_score:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def _kabsch_align(
    points_p: np.ndarray, points_q: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute rigid transform ``x' = R @ (x - t_p) + t_q`` mapping ``P -> Q``."""
    p = np.asarray(points_p, dtype=np.float64)
    q = np.asarray(points_q, dtype=np.float64)
    t_p = p.mean(axis=0)
    t_q = q.mean(axis=0)
    h = (p - t_p).T @ (q - t_q)
    u, _s, vt = np.linalg.svd(h)
    d = 1.0 if float(np.linalg.det(vt.T @ u.T)) >= 0.0 else -1.0
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    aligned = (r @ (p - t_p).T).T + t_q
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - q) ** 2, axis=1))))
    return r, t_p, t_q, rmsd


def transfer_site_from_reference(
    target_pdb: Path,
    ref_pdb: Path,
    ref_center: tuple[float, float, float],
    *,
    ref_size: tuple[float, float, float] = (22.5, 22.5, 22.5),
    pocket_radius: float = 12.0,
    max_ca_rmsd: float = 2.0,
    min_coverage: float = 0.70,
    ref_ligand_coords: np.ndarray | list[tuple[float, float, float]] | None = None,
) -> dict[str, Any]:
    """Transfer a curated binding site from a homologous reference PDB onto ``target_pdb``.

    Finds the chain in ``ref_pdb`` nearest to ``ref_center``, aligns it globally to
    every chain in ``target_pdb`` to pick the closest homolog, then superposes
    aligned Cα atoms within ``pocket_radius`` Å of ``ref_center`` via Kabsch SVD.
    Accepts only when ``pocket_ca_rmsd_A <= max_ca_rmsd`` and ``pocket_coverage >= min_coverage``.
    """
    ref_chains = _extract_chain_ca(Path(ref_pdb))
    tgt_chains = _extract_chain_ca(Path(target_pdb))
    if not ref_chains or not tgt_chains:
        return {"accepted": False, "reason": "missing_ca_atoms", "evidence": None}

    rc = np.asarray(ref_center, dtype=np.float64)
    ref_chain = min(
        ref_chains,
        key=lambda ch: min(float(np.linalg.norm(xyz - rc)) for _rk, _aa, xyz in ref_chains[ch]),
    )
    ref_res = ref_chains[ref_chain]
    ref_seq = "".join(aa for _rk, aa, _xyz in ref_res)

    best_match: tuple[float, str, list[tuple[int, int]]] | None = None
    for tch, tres in tgt_chains.items():
        tseq = "".join(aa for _rk, aa, _xyz in tres)
        aligned = _nw_align(ref_seq, tseq)
        if not aligned:
            continue
        n_ident = sum(1 for ia, ib in aligned if ref_seq[ia] == tseq[ib])
        identity = n_ident / max(len(ref_seq), len(tseq))
        if best_match is None or identity > best_match[0]:
            best_match = (identity, tch, aligned)

    if best_match is None:
        return {"accepted": False, "reason": "alignment_failed", "evidence": None}

    seq_identity, target_chain, aligned = best_match
    tgt_res = tgt_chains[target_chain]
    pair_map = dict(aligned)

    pocket_ref_idx = [
        idx
        for idx, (_rk, _aa, xyz) in enumerate(ref_res)
        if float(np.linalg.norm(xyz - rc)) <= pocket_radius
    ]
    if len(pocket_ref_idx) < 4:
        return {
            "accepted": False,
            "reason": f"too_few_reference_pocket_ca({len(pocket_ref_idx)})",
            "evidence": None,
            "ref_chain": ref_chain,
            "target_chain": target_chain,
            "seq_identity": round(seq_identity, 4),
        }

    mapped_pairs = [(i, pair_map[i]) for i in pocket_ref_idx if i in pair_map]
    coverage = len(mapped_pairs) / len(pocket_ref_idx)
    if len(mapped_pairs) < 4 or coverage < min_coverage:
        return {
            "accepted": False,
            "reason": f"pocket_coverage_too_low({coverage:.2f}<{min_coverage:.2f})",
            "evidence": None,
            "ref_chain": ref_chain,
            "target_chain": target_chain,
            "seq_identity": round(seq_identity, 4),
            "pocket_coverage": round(coverage, 4),
        }

    p_pts = np.array([ref_res[i][2] for i, _ in mapped_pairs], dtype=np.float64)
    q_pts = np.array([tgt_res[j][2] for _, j in mapped_pairs], dtype=np.float64)
    r_mat, t_p, t_q, ca_rmsd = _kabsch_align(p_pts, q_pts)

    if ca_rmsd > max_ca_rmsd:
        return {
            "accepted": False,
            "reason": f"pocket_ca_rmsd_too_high({ca_rmsd:.3f}>{max_ca_rmsd:.3f})",
            "evidence": None,
            "ref_chain": ref_chain,
            "target_chain": target_chain,
            "seq_identity": round(seq_identity, 4),
            "pocket_coverage": round(coverage, 4),
            "pocket_ca_rmsd_A": round(ca_rmsd, 3),
        }

    new_center = (r_mat @ (rc - t_p)) + t_q
    center_tuple = tuple(round(float(v), 3) for v in new_center)
    size_tuple = tuple(round(float(min(max(s, 22.5), 30.0)), 1) for s in ref_size)
    transformed_lig: list[list[float]] | None = None
    if ref_ligand_coords is not None:
        lig_arr = np.asarray(ref_ligand_coords, dtype=np.float64)
        if lig_arr.ndim == 2 and lig_arr.shape[1] == 3 and len(lig_arr):
            lig_t = (r_mat @ (lig_arr - t_p).T).T + t_q
            transformed_lig = [[round(float(x), 3) for x in row] for row in lig_t]

    return {
        "accepted": True,
        "evidence": "A",
        "method": "homologous_transfer",
        "box": Box(center=center_tuple, size=size_tuple),  # type: ignore[arg-type]
        "ref_chain": ref_chain,
        "target_chain": target_chain,
        "seq_identity": round(seq_identity, 4),
        "n_ref_pocket_ca": len(pocket_ref_idx),
        "n_aligned_pocket_ca": len(mapped_pairs),
        "pocket_coverage": round(coverage, 4),
        "pocket_ca_rmsd_A": round(ca_rmsd, 3),
        "transformed_ligand_coords": transformed_lig,
    }


# ---------------------------------------------------------------------------
# Declarative site evidence & docking confidence tier engine (A/B/C/D)
# ---------------------------------------------------------------------------

DOCKING_CHECK_RULES: tuple[dict[str, Any], ...] = (
    {
        "check_id": "protocol",
        "label": "方案验证 (重对接 RMSD)",
        "metric": "protocol_rmsd",
        "op": "<=",
        "threshold": 2.0,
        "unit": "Å",
        "applies_to": ("A", "B", "C"),
        "required_for": ("A",),
    },
    {
        "check_id": "seeds",
        "label": "多种子收敛 (最大两两 RMSD)",
        "metric": "seed_max_rmsd",
        "op": "<=",
        "threshold": 2.0,
        "unit": "Å",
        "applies_to": ("A", "B", "C"),
        "required_for": ("A", "B", "C"),
    },
    {
        "check_id": "scoring",
        "label": "打分函数一致性 RMSD",
        "metric": "cross_score_rmsd",
        "op": "<=",
        "threshold": 2.5,
        "unit": "Å",
        "applies_to": ("A", "B", "C"),
        "required_for": ("A", "B", "C"),
    },
    {
        "check_id": "pose",
        "label": "PoseBusters 构象合理性",
        "metric": "pose_valid",
        "op": "==",
        "threshold": True,
        "unit": "",
        "applies_to": ("A", "B", "C"),
        "required_for": ("A", "B", "C"),
    },
    {
        "check_id": "pocket_rank",
        "label": "预测口袋排名一致 (Top-1)",
        "metric": "pocket_best_is_rank1",
        "op": "==",
        "threshold": True,
        "unit": "",
        "applies_to": ("C",),
        "required_for": ("C",),
    },
    {
        "check_id": "pocket_lead",
        "label": "预测口袋领先优势",
        "metric": "pocket_lead_kcal",
        "op": ">=",
        "threshold": 1.0,
        "unit": "kcal/mol",
        "applies_to": ("C",),
        "required_for": ("C",),
    },
)

DOCKING_TIER_RULES: tuple[dict[str, Any], ...] = (
    ("A", 0, 0, 3, True, "高", "high", "实验位点，各项必需检查均通过"),
    ("A", 0, 0, 0, False, "中", "medium", "实验位点，检查未做全且未发现失败项"),
    ("A", 1, 1, 0, False, "中", "medium", "实验位点，存在 1 项检查未通过"),
    ("A", 2, 99, 0, False, "低", "low", "实验位点，存在 2 项及以上检查未通过"),
    ("B", 0, 0, 3, True, "高", "high", "注释/文献位点，必需检查全部通过"),
    ("B", 0, 0, 0, False, "中", "medium", "注释/文献位点，检查未做全且未发现失败项"),
    ("B", 1, 1, 0, False, "中", "medium", "注释/文献位点，存在 1 项检查未通过"),
    ("B", 2, 99, 0, False, "低", "low", "注释/文献位点，存在 2 项及以上检查未通过"),
    ("C", 0, 0, 5, True, "中", "medium", "预测口袋，必需检查全部通过"),
    ("C", 0, 99, 0, False, "低", "low", "预测口袋，存在失败项或检查未做全"),
    ("D", 0, 99, 0, False, "仅探索", "exploratory", "整蛋白盲对接，缺乏结合位点先验证据"),
)  # type: ignore[assignment]


def _eval_rule(op: str, value: Any, threshold: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if op == "==":
        return isinstance(value, bool) and value is bool(threshold)
    num = float(value)
    thr = float(threshold)
    if op == "<=":
        return num <= thr
    if op == ">=":
        return num >= thr
    raise ValueError(f"unsupported check operator: {op}")


def evaluate_docking_tier(
    evidence: Literal["A", "B", "C", "D"],
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate docking confidence tier from site evidence grade (A/B/C/D) and QC metrics."""
    ev = str(evidence).strip().upper()
    if ev not in ("A", "B", "C", "D"):
        raise ValueError(f"invalid site evidence level {evidence!r}; expected A/B/C/D")
    vals = dict(metrics or {})
    checks_out: list[dict[str, Any]] = []
    n_done = 0
    n_failed = 0
    n_required_missing = 0
    for rule in DOCKING_CHECK_RULES:
        if ev not in rule["applies_to"]:
            continue
        required = ev in rule["required_for"]
        raw = vals.get(rule["metric"])
        passed = _eval_rule(rule["op"], raw, rule["threshold"])
        if passed is None:
            status = "missing"
            if required:
                n_required_missing += 1
        elif passed:
            status = "pass"
            n_done += 1
        else:
            status = "fail"
            n_done += 1
            n_failed += 1
        checks_out.append(
            {
                "check_id": rule["check_id"],
                "label": rule["label"],
                "metric": rule["metric"],
                "value": raw,
                "threshold": f"{rule['op']} {rule['threshold']} {rule['unit']}".strip(),
                "required": required,
                "status": status,
            }
        )
    all_required_done = n_required_missing == 0
    tier_zh, tier_en, meaning = "低", "low", "检查未通过"
    for r_ev, min_f, max_f, min_d, req_complete, t_zh, t_en, desc in DOCKING_TIER_RULES:  # type: ignore[misc]
        if r_ev != ev:
            continue
        if not (min_f <= n_failed <= max_f):
            continue
        if n_done < min_d:
            continue
        if req_complete and not all_required_done:
            continue
        tier_zh, tier_en, meaning = t_zh, t_en, desc
        break
    return {
        "evidence": ev,
        "tier": tier_zh,
        "tier_en": tier_en,
        "meaning": meaning,
        "n_done": n_done,
        "n_failed": n_failed,
        "n_required_missing": n_required_missing,
        "all_required_done": all_required_done,
        "checks": checks_out,
    }
