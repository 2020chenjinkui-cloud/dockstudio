"""Surrogate-Guided Active Learning Virtual Screening Engine (Direction 3).

Scales virtual screening to 10k–1M+ molecule libraries by iteratively docking
informative subsets while training an uncertainty-calibrated Morgan-fingerprint
bootstrap Ridge surrogate ensemble:

1. **Round 0 (Diversity Seeding)**: MaxMin Tanimoto chemical-space seeding
   (deterministic given ``seed``) so initial training points span distinct
   scaffolds across the library.
2. **Bootstrap Morgan-Ridge Ensemble**: Fits ``n_estimators`` (default 16)
   regularized primal Ridge regressors over 1024-bit Morgan (ECFP4) + normalized
   2D physicochemical descriptors via Cholesky factorization (O(D^3) independent
   of library size N, scoring 100k molecules in < 50 ms with pure NumPy/SciPy).
3. **Acquisition Functions**:
   - ``ucb`` (default): Lower Confidence Bound on binding energy
     ``acq(x) = -mu(x) + kappa * sigma(x)`` (balances strong predicted binders
     with high epistemic uncertainty).
   - ``ei``: Closed-form Gaussian Expected Improvement over best observed ΔG.
   - ``greedy``: Pure exploitation ``-mu(x)``.
4. **Full Reproducibility & Audit Trail**:
   - Reuses :class:`ScreeningRunner` per round (preserving pH 7.4 protonation,
     TCM dual-track, PoseCheck gate, and ``--scratch-policy compact``).
   - Exports ``al_rounds_metrics.csv``, ``al_surrogate_predictions.csv`` (UTF-8
     BOM + ``QUOTE_ALL``, string ``Ligand_ID``), ``al_manifest.json``, plus
     consolidated ``screening_results.csv``, ``funnel.csv``, ``poses/``, and
     ``inputs_pdbqt/`` compatible with ``dockstudio inspect`` and
     ``dockstudio verify --recalculate``.
"""

from __future__ import annotations

import csv
import io
import json
import math
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import erf
from scipy.stats import pearsonr, spearmanr

from ..config import get_settings
from ..engines import DockEngine, get_engine
from ..logging import get_logger
from ..models import Box, PreparedLibrary, PreparedLigand, ScreeningCandidateRow, ScreeningConfig
from ..prep.library import (
    DEFAULT_MACROCYCLE_MODE,
    DEFAULT_PHYSIOLOGICAL_PH,
    DEFAULT_PREP_TIMEOUT_S,
    Library2DPool,
    Pool2DEntry,
    parse_library_2d_pool,
    prepare_2d_batch_to_3d,
)
from ..seeds import SEED_MAX, derive_tier2_seeds, generate_seed
from .orchestrator import PrepareRegistry
from .screen_runner import (
    ScreeningRunner,
    assign_clusters_to_candidates,
    assign_dual_track_ranks,
    assign_tcm_track_ranks,
    export_funnel_csv,
    export_screening_results_csv,
    resolve_pains_clean,
    select_cluster_representatives,
)

log = get_logger("core.active_learning")

ACQUISITION_MODES: tuple[str, ...] = ("ucb", "ei", "greedy")
DEFAULT_ACQUISITION = "ucb"
TARGET_MODES: tuple[str, ...] = ("affinity", "sile", "penalized")
DEFAULT_TARGET = "affinity"
SURROGATE_MODES: tuple[str, ...] = ("auto", "tanimoto_gp", "ridge")
DEFAULT_SURROGATE = "auto"
TANIMOTO_GP_MAX_TRAIN = 2500
CHECKPOINT_FILENAME = "al_checkpoint.jsonl"

AL_ROUNDS_CSV_COLUMNS: tuple[str, ...] = (
    "Round",
    "Selection_Strategy",
    "Batch_Selected",
    "Batch_Valid_Scores",
    "Cumulative_Docked",
    "Cumulative_Fraction",
    "Best_Affinity_So_Far_kcal_mol",
    "Top10_Mean_Affinity_kcal_mol",
    "Prospective_RMSE_kcal_mol",
    "Prospective_Pearson_r",
    "Prospective_Spearman_rho",
    "Round_Elapsed_Sec",
)

AL_PREDICTIONS_CSV_COLUMNS: tuple[str, ...] = (
    "Rank",
    "Ligand_ID",
    "Ligand_Name",
    "Derivative_Type",
    "Was_Docked",
    "Docked_Round",
    "Observed_Affinity_kcal_mol",
    "Observed_SILE",
    "Predicted_Affinity_Mean_kcal_mol",
    "Predicted_Affinity_Std_kcal_mol",
    "Acquisition_Score",
    "Target_Mode",
    "SMILES",
)


def _csv_safe(val: Any) -> str:
    s = str(val) if val is not None else ""
    if s and s[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + s
    return s


def _fmt_num(val: float | None, digits: int = 3) -> str:
    if val is None:
        return ""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return ""
    return f"{f:.{digits}f}" if math.isfinite(f) else ""


def _write_bom_csv(path: Path, headers: tuple[str, ...], rows: list[list[Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.writer(buf, quoting=csv.QUOTE_ALL, lineterminator="\n")
    writer.writerow(list(headers))
    for r in rows:
        writer.writerow(["" if c is None else str(c) for c in r])
    path.write_bytes(("\ufeff" + buf.getvalue()).encode("utf-8"))
    return path


# ---------------------------------------------------------------------------
# Molecular Featurization & MaxMin Tanimoto Diversity Seeding
# ---------------------------------------------------------------------------


def featurize_ligands(
    ligands: list[PreparedLigand],
    *,
    fp_bits: int = 1024,
    radius: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Build feature matrix X (N, fp_bits + 4) and binary bit matrix B (N, fp_bits)."""
    n = len(ligands)
    bits_mat = np.zeros((n, fp_bits), dtype=np.float32)
    extra_mat = np.zeros((n, 4), dtype=np.float32)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_bits)

    for idx, lig in enumerate(ligands):
        mol = Chem.MolFromSmiles(lig.smiles) if lig.smiles else None
        if mol is not None:
            fp_arr = gen.GetFingerprintAsNumPy(mol)
            bits_mat[idx] = fp_arr.astype(np.float32)
            n_heavy = float(mol.GetNumHeavyAtoms())
            n_rot = float(rdMolDescriptors.CalcNumRotatableBonds(mol))
            n_rings = float(rdMolDescriptors.CalcNumRings(mol))
            mw = float(Descriptors.MolWt(mol))
        else:
            n_heavy = float(lig.qc_profile.heavy_atoms) if lig.qc_profile else 20.0
            n_rot = float(lig.n_rotatable_bonds or 3)
            n_rings = 2.0
            mw = n_heavy * 13.5
        extra_mat[idx, 0] = n_heavy / 50.0
        extra_mat[idx, 1] = n_rot / 15.0
        extra_mat[idx, 2] = n_rings / 6.0
        extra_mat[idx, 3] = mw / 600.0

    full_x = np.hstack([bits_mat, extra_mat])
    return full_x, bits_mat


def maxmin_diversity_select(
    bits_mat: np.ndarray,
    k: int,
    *,
    seed: int | None = None,
) -> list[int]:
    """Greedy MaxMin Tanimoto diversity sampling of ``k`` indices.

    Defaults to drawing a fresh starting index seed from the OS CSPRNG; pass
    an explicit integer ``seed`` for deterministic replay.
    """
    n = bits_mat.shape[0]
    if k >= n:
        return list(range(n))
    if k <= 0:
        return []

    eff_seed = generate_seed() if seed is None else int(seed)
    rng = np.random.default_rng(eff_seed)
    first = int(rng.integers(0, n))
    from ..accel import maxmin_tanimoto_select as _rs_maxmin

    rs_sel = _rs_maxmin(bits_mat, k, first)
    if rs_sel is not None:
        return rs_sel

    bit_counts = np.sum(bits_mat, axis=1)
    selected = [first]
    min_dist = np.full(n, 2.0, dtype=np.float32)
    min_dist[first] = -1.0

    for _ in range(1, k):
        last_vec = bits_mat[selected[-1]]
        last_cnt = bit_counts[selected[-1]]
        dot = bits_mat @ last_vec
        denom = bit_counts + last_cnt - dot
        sim = np.where(denom > 0.0, dot / np.maximum(denom, 1e-8), 0.0)
        dist = 1.0 - sim
        min_dist = np.minimum(min_dist, dist)
        for s_idx in selected:
            min_dist[s_idx] = -1.0
        next_idx = int(np.argmax(min_dist))
        selected.append(next_idx)
        min_dist[next_idx] = -1.0

    return selected


# ---------------------------------------------------------------------------
# Bootstrap Morgan-Ridge Surrogate Ensemble
# ---------------------------------------------------------------------------


@dataclass
class BootstrapRidgeSurrogate:
    """Fast bootstrap ensemble of L2-regularized linear models over Morgan + 2D features."""

    n_estimators: int = 16
    alpha: float = 10.0
    seed: int | None = None
    _weights: np.ndarray | None = None  # shape (D + 1, M)

    def __post_init__(self) -> None:
        if self.seed is None:
            self.seed = generate_seed()

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> BootstrapRidgeSurrogate:
        n_samples, n_feat = x_train.shape
        x_aug = np.hstack([x_train.astype(np.float64), np.ones((n_samples, 1), dtype=np.float64)])
        y_vec = y_train.astype(np.float64)

        reg_diag = np.full(n_feat + 1, float(self.alpha), dtype=np.float64)
        reg_diag[-1] = 1e-4  # unpenalized bias term

        eff_seed = generate_seed() if self.seed is None else int(self.seed)
        rng = np.random.default_rng(eff_seed)
        weights = np.zeros((n_feat + 1, self.n_estimators), dtype=np.float64)
        for m in range(self.n_estimators):
            if m == 0 or n_samples < 4:
                idx = np.arange(n_samples)
            else:
                idx = rng.integers(0, n_samples, size=n_samples)
            xm = x_aug[idx]
            ym = y_vec[idx]
            a_mat = xm.T @ xm + np.diag(reg_diag)
            b_vec = xm.T @ ym
            c_fac = cho_factor(a_mat, lower=True, check_finite=False)
            weights[:, m] = cho_solve(c_fac, b_vec, check_finite=False)

        self._weights = weights
        return self

    def predict(self, x_query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(pred_mean, pred_std)`` in kcal/mol."""
        if self._weights is None:
            raise RuntimeError("Surrogate must be fit before calling predict()")
        n_q = x_query.shape[0]
        x_aug = np.hstack([x_query.astype(np.float64), np.ones((n_q, 1), dtype=np.float64)])
        preds = x_aug @ self._weights  # (N_q, M)
        mean = np.mean(preds, axis=1)
        std = np.std(preds, axis=1, ddof=1) if preds.shape[1] > 1 else np.zeros(n_q)
        return mean, std


def compute_acquisition_scores(
    pred_mean: np.ndarray,
    pred_std: np.ndarray,
    *,
    mode: str = DEFAULT_ACQUISITION,
    best_y: float = -7.0,
    kappa: float = 1.5,
    xi: float = 0.05,
) -> np.ndarray:
    """Compute higher-is-better acquisition score for minimizing ΔG (more negative = stronger)."""
    acq_mode = str(mode or DEFAULT_ACQUISITION).strip().lower()
    if acq_mode not in ACQUISITION_MODES:
        raise ValueError(f"acquisition must be one of {ACQUISITION_MODES}, got {mode!r}")

    if acq_mode == "greedy":
        return -pred_mean
    if acq_mode == "ucb":
        return -pred_mean + float(kappa) * pred_std

    # Expected Improvement for minimization: improvement I = max(0, best_y - xi - Y)
    sigma = np.maximum(pred_std, 1e-6)
    imp = float(best_y) - float(xi) - pred_mean
    z = imp / sigma
    cdf = 0.5 * (1.0 + erf(z / math.sqrt(2.0)))
    pdf = (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * z * z)
    ei = imp * cdf + sigma * pdf
    return np.where(pred_std > 1e-6, ei, np.maximum(0.0, imp))


# ---------------------------------------------------------------------------
# Active Learning Virtual Screening Runner
# ---------------------------------------------------------------------------


def featurize_pool_entries(
    entries: list[Pool2DEntry],
    *,
    fp_bits: int = 1024,
    radius: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Build feature matrix X (N, fp_bits + 4) and binary bit matrix B (N, fp_bits) from 2D pool."""
    n = len(entries)
    bits_mat = np.zeros((n, fp_bits), dtype=np.float32)
    extra_mat = np.zeros((n, 4), dtype=np.float32)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_bits)

    for idx, entry in enumerate(entries):
        mol = (
            entry.mol_2d
            if entry.mol_2d is not None
            else (Chem.MolFromSmiles(entry.smiles) if entry.smiles else None)
        )
        if mol is not None:
            fp_arr = gen.GetFingerprintAsNumPy(mol)
            bits_mat[idx] = fp_arr.astype(np.float32)
            n_heavy = float(entry.heavy_atoms or mol.GetNumHeavyAtoms())
            n_rot = float(entry.rotatable_bonds or rdMolDescriptors.CalcNumRotatableBonds(mol))
            n_rings = float(rdMolDescriptors.CalcNumRings(mol))
            mw = float(Descriptors.MolWt(mol))
        else:
            n_heavy = float(entry.heavy_atoms or 20.0)
            n_rot = float(entry.rotatable_bonds or 3.0)
            n_rings = 2.0
            mw = n_heavy * 13.5
        extra_mat[idx, 0] = n_heavy / 50.0
        extra_mat[idx, 1] = n_rot / 15.0
        extra_mat[idx, 2] = n_rings / 6.0
        extra_mat[idx, 3] = mw / 600.0

    full_x = np.hstack([bits_mat, extra_mat])
    return full_x, bits_mat


def _compute_sile(affinity_kcal_mol: float, n_heavy: int, exponent: float = 0.3) -> float:
    return round(float(-affinity_kcal_mol) / (max(1, int(n_heavy)) ** float(exponent)), 4)


def _compute_penalized_target(
    affinity_kcal_mol: float,
    *,
    mw: float,
    clogp: float,
    strain_corrected: float | None = None,
    pains_clean: bool = True,
) -> float:
    """Minimize-oriented penalized binding objective curbing MW/LogP/PAINS bias."""
    if float(affinity_kcal_mol) >= 0.0:
        return 0.0
    base = (
        float(strain_corrected)
        if (strain_corrected is not None and math.isfinite(float(strain_corrected)))
        else float(affinity_kcal_mol)
    )
    mw_pen = 0.5 * max(0.0, (float(mw) - 500.0) / 100.0)
    logp_pen = 0.35 * max(0.0, float(clogp) - 5.0)
    pains_pen = 1.0 if not pains_clean else 0.0
    return round(min(0.0, base + mw_pen + logp_pen + pains_pen), 4)


@dataclass
class TanimotoGPSurrogate:
    """Exact Gaussian Process surrogate with PSD Tanimoto + RBF-2D product-sum kernel.

    Implemented in pure NumPy/SciPy (no sklearn/gpytorch dependency). Uses Cholesky
    factorization with empirical-Bayes noise selection via exact log marginal
    likelihood and chunked prediction for memory-bounded scoring of large pools.
    """

    tanimoto_weight: float = 0.85
    rbf_lengthscale: float = 1.0
    noise_grid: tuple[float, ...] = (0.02, 0.05, 0.15, 0.30)
    chunk_size: int = 4096
    jitter: float = 1e-6
    fp_bits: int = 1024
    _x_train: np.ndarray | None = None
    _chol_l: np.ndarray | None = None
    _alpha: np.ndarray | None = None
    _mean_y: float = 0.0
    _signal_var: float = 1.0
    _noise_var: float = 0.05
    _best_lml: float = float("-inf")

    def _kernel(self, x_a: np.ndarray, x_b: np.ndarray) -> np.ndarray:
        a = np.asarray(x_a, dtype=np.float64)
        b = np.asarray(x_b, dtype=np.float64)
        fp_dim = min(int(self.fp_bits), a.shape[1], b.shape[1])

        a_fp = a[:, :fp_dim]
        b_fp = b[:, :fp_dim]
        k_tan: np.ndarray | None = None
        if np.all((a_fp == 0.0) | (a_fp == 1.0)) and np.all((b_fp == 0.0) | (b_fp == 1.0)):
            from ..accel import tanimoto_kernel_matrix as _rs_tan_kernel

            k_tan = _rs_tan_kernel(a_fp, b_fp)
        if k_tan is None:
            dot = a_fp @ b_fp.T
            na = np.sum(a_fp * a_fp, axis=1, keepdims=True)
            nb = np.sum(b_fp * b_fp, axis=1, keepdims=True).T
            denom = na + nb - dot
            both_zero = (na == 0.0) & (nb == 0.0)
            k_tan = np.where(
                denom > 0.0,
                dot / np.maximum(denom, 1e-12),
                np.where(both_zero, 1.0, 0.0),
            )

        if a.shape[1] > fp_dim and b.shape[1] > fp_dim:
            a_ex = a[:, fp_dim:]
            b_ex = b[:, fp_dim:]
            sq_a = np.sum(a_ex * a_ex, axis=1, keepdims=True)
            sq_b = np.sum(b_ex * b_ex, axis=1, keepdims=True).T
            d2 = np.maximum(0.0, sq_a + sq_b - 2.0 * (a_ex @ b_ex.T))
            ls = max(1e-6, float(self.rbf_lengthscale))
            k_rbf = np.exp(-d2 / (2.0 * ls * ls))
            w = float(np.clip(self.tanimoto_weight, 0.0, 1.0))
            return w * k_tan + (1.0 - w) * k_rbf
        return k_tan

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> TanimotoGPSurrogate:
        x_tr = np.asarray(x_train, dtype=np.float64)
        y_vec = np.asarray(y_train, dtype=np.float64)
        n = x_tr.shape[0]
        if n == 0:
            raise ValueError("Cannot fit TanimotoGPSurrogate on empty training set")

        mean_y = float(np.mean(y_vec))
        y_c = y_vec - mean_y
        signal_var = max(0.25, float(np.var(y_vec)))
        k_base = self._kernel(x_tr, x_tr)
        diag_idx = np.diag_indices(n)

        best_lml = float("-inf")
        best_l: np.ndarray | None = None
        best_alpha: np.ndarray | None = None
        best_noise_var = float(self.noise_grid[0]) * signal_var

        jitter_ladder = (
            float(self.jitter),
            max(float(self.jitter), 1e-4),
            max(float(self.jitter), 1e-2),
        )
        const_term = -0.5 * n * math.log(2.0 * math.pi)
        for ratio in self.noise_grid:
            nv = max(1e-8, float(ratio) * signal_var)
            for jit in jitter_ladder:
                k_mat = signal_var * k_base.copy()
                k_mat[diag_idx] += nv + jit
                try:
                    chol_l = np.linalg.cholesky(k_mat)
                except np.linalg.LinAlgError:
                    continue
                alpha = cho_solve((chol_l, True), y_c, check_finite=False)
                log_det = 2.0 * float(np.sum(np.log(np.diag(chol_l))))
                lml = -0.5 * float(np.dot(y_c, alpha)) - 0.5 * log_det + const_term
                if math.isfinite(lml) and lml > best_lml:
                    best_lml = lml
                    best_l = chol_l
                    best_alpha = alpha
                    best_noise_var = nv
                break

        if best_l is None or best_alpha is None:
            raise np.linalg.LinAlgError(
                "TanimotoGPSurrogate Cholesky failed across all noise/jitter candidates"
            )

        self._x_train = x_tr
        self._chol_l = best_l
        self._alpha = best_alpha
        self._mean_y = mean_y
        self._signal_var = signal_var
        self._noise_var = best_noise_var
        self._best_lml = best_lml
        return self

    def predict(self, x_query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(pred_mean, pred_std)`` in target units using chunked inference."""
        if self._x_train is None or self._chol_l is None or self._alpha is None:
            raise RuntimeError("TanimotoGPSurrogate must be fit before calling predict()")
        x_q = np.asarray(x_query, dtype=np.float64)
        n_q = x_q.shape[0]
        if n_q == 0:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

        means = np.empty(n_q, dtype=np.float64)
        stds = np.empty(n_q, dtype=np.float64)
        step = max(1, int(self.chunk_size))
        for start in range(0, n_q, step):
            end = min(n_q, start + step)
            chunk = x_q[start:end]
            k_q_tr = self._signal_var * self._kernel(chunk, self._x_train)
            means[start:end] = self._mean_y + k_q_tr @ self._alpha
            v = solve_triangular(self._chol_l, k_q_tr.T, lower=True, check_finite=False)
            var = np.maximum(0.0, self._signal_var - np.sum(v * v, axis=0))
            stds[start:end] = np.sqrt(var)
        return means, stds


def _append_checkpoint(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


def _load_checkpoint(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            log.warning("Skipping truncated/corrupt AL checkpoint line in %s", path)
            break
        if isinstance(obj, dict) and "round" in obj:
            records.append(obj)
    return records


def run_active_learning_screen(
    *,
    receptor_pdbqt: Path,
    protein_pdb: Path | None,
    receptor_id: str,
    library_path: Path | None = None,
    prepared_library: PreparedLibrary | None = None,
    ligands_by_id: dict[str, PreparedLigand] | None = None,
    box: Box,
    out_dir: Path,
    engine: DockEngine | str = "vina",
    init_batch_size: int = 20,
    batch_per_round: int = 20,
    max_rounds: int = 3,
    acquisition: str = DEFAULT_ACQUISITION,
    target: str = DEFAULT_TARGET,
    surrogate_model: str = DEFAULT_SURROGATE,
    kappa: float = 1.5,
    surrogate_alpha: float = 8.0,
    n_estimators: int = 16,
    seed: int | None = None,
    tcm_mode: bool = True,
    tiered_per_round: bool = False,
    cpu: int = 4,
    cpu_per_job: int = 2,
    prep_workers: int = 1,
    prep_timeout: float = DEFAULT_PREP_TIMEOUT_S,
    macrocycle_mode: str = DEFAULT_MACROCYCLE_MODE,
    physiological_ph: float | None = DEFAULT_PHYSIOLOGICAL_PH,
    posecheck_gate: str = "error",
    plateau_patience: int = 2,
    resume: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute multi-round Surrogate-Guided Active Learning virtual screening.

    When ``library_path`` is supplied (without ``prepared_library``), the library is
    cleaned purely in 2D first (:func:`parse_library_2d_pool`) and 3D conformer/PDBQT
    preparation runs lazily *only* for molecules selected in each round
    (:func:`prepare_2d_batch_to_3d`), avoiding wasted 3D compute on the 85–95% of
    molecules pruned by the surrogate.  Progress is checkpointed after every round
    to ``al_checkpoint.jsonl`` so ``resume=True`` continues cleanly without redocking.
    """
    acq_mode = str(acquisition or DEFAULT_ACQUISITION).strip().lower()
    if acq_mode not in ACQUISITION_MODES:
        raise ValueError(f"acquisition must be one of {ACQUISITION_MODES}, got {acquisition!r}")
    target_mode = str(target or DEFAULT_TARGET).strip().lower()
    if target_mode not in TARGET_MODES:
        raise ValueError(f"target must be one of {TARGET_MODES}, got {target!r}")
    surrogate_req = str(surrogate_model or DEFAULT_SURROGATE).strip().lower()
    if surrogate_req not in SURROGATE_MODES:
        raise ValueError(
            f"surrogate_model must be one of {SURROGATE_MODES}, got {surrogate_model!r}"
        )

    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t0_global = time.time()

    settings = get_settings()
    _registry = PrepareRegistry(settings)

    lazy_3d_prep = False
    pool_2d: Library2DPool | None = None
    entry_by_id: dict[str, Pool2DEntry] = {}
    lig_map: dict[str, PreparedLigand] = {}
    prepared_ligands_dir = out_dir / "prepared_ligands"

    if prepared_library is None:
        if library_path is None or not Path(library_path).is_file():
            raise FileNotFoundError(f"未提供有效的配体库文件: {library_path}")
        lazy_3d_prep = True
        pool_2d = parse_library_2d_pool(
            content=Path(library_path).read_bytes(),
            filename=Path(library_path).name,
            tcm_mode=tcm_mode,
            physiological_ph=physiological_ph,
        )
        pool_id = pool_2d.id
        entry_by_id = {e.id: e for e in pool_2d.entries}
        ordered_ids = [e.id for e in pool_2d.entries]
        n_raw = pool_2d.n_raw
        n_desalt_fail = pool_2d.n_desalt_fail
        n_dedup = pool_2d.n_dedup
        n_chiral_fail = pool_2d.n_chiral_fail
        n_ready_base = pool_2d.n_ready_2d
        n_aglycone_base = pool_2d.n_aglycone_generated
        base_prep_fail = 0
        base_prep_timeout = 0
        x_all, bits_all = featurize_pool_entries(pool_2d.entries)
    else:
        lig_map = dict(ligands_by_id or {})
        if not lig_map:
            lib_manifest = Path(prepared_library.path) / "library_manifest.json"
            if lib_manifest.is_file():
                raw_m = json.loads(lib_manifest.read_text(encoding="utf-8"))
                for item in raw_m.get("ligands") or []:
                    pl = PreparedLigand(**item)
                    lig_map[pl.id] = pl
        pool_id = prepared_library.id
        ordered_ids = [lid for lid in prepared_library.ligand_ids if lid in lig_map]
        ordered_ligs = [lig_map[lid] for lid in ordered_ids]
        n_raw = prepared_library.n_raw
        n_desalt_fail = prepared_library.n_desalt_fail
        n_dedup = prepared_library.n_dedup
        n_chiral_fail = prepared_library.n_chiral_fail
        n_ready_base = prepared_library.n_ready
        n_aglycone_base = max(0, len(ordered_ids) - prepared_library.n_ready)
        base_prep_fail = prepared_library.n_prep_fail
        base_prep_timeout = prepared_library.n_prep_timeout
        x_all, bits_all = featurize_ligands(ordered_ligs)

    n_pool = len(ordered_ids)
    if n_pool == 0:
        raise ValueError("配体库中无任何可用分子，无法启动主动学习筛选")

    def _heavy_atoms_of(lid: str) -> int:
        if lid in entry_by_id and entry_by_id[lid].heavy_atoms:
            return int(entry_by_id[lid].heavy_atoms)
        if lid in lig_map and lig_map[lid].qc_profile and lig_map[lid].qc_profile.heavy_atoms:
            return int(lig_map[lid].qc_profile.heavy_atoms)
        smi = (
            entry_by_id[lid].smiles
            if lid in entry_by_id
            else (lig_map[lid].smiles if lid in lig_map else None)
        )
        mol = Chem.MolFromSmiles(smi) if smi else None
        return int(mol.GetNumHeavyAtoms()) if mol is not None else 20

    def _meta_of(lid: str) -> tuple[str, str, str]:
        if lid in entry_by_id:
            e = entry_by_id[lid]
            return e.name or lid, e.derivative_type, e.smiles or ""
        lig = lig_map[lid]
        return lig.name or lid, lig.derivative_type, lig.smiles or ""

    physchem_by_id: dict[str, tuple[float, float]] = {}
    for lid in ordered_ids:
        mol_2d: Chem.Mol | None = None
        if lid in entry_by_id and entry_by_id[lid].mol_2d is not None:
            mol_2d = entry_by_id[lid].mol_2d
        else:
            _, _, smi_p = _meta_of(lid)
            mol_2d = Chem.MolFromSmiles(smi_p) if smi_p else None
        if mol_2d is not None:
            physchem_by_id[lid] = (float(Descriptors.MolWt(mol_2d)), float(Crippen.MolLogP(mol_2d)))
        else:
            physchem_by_id[lid] = (float(_heavy_atoms_of(lid)) * 13.5, 2.5)

    def _pains_clean_of(lid: str, cand: ScreeningCandidateRow | None = None) -> bool:
        if cand is not None and getattr(cand, "pains_clean", None) is not None:
            return bool(cand.pains_clean)
        lig = lig_map.get(lid)
        if lig is not None and lig.qc_profile is not None:
            return not bool(lig.qc_profile.has_pains)
        return True

    resolved_eng = get_engine(engine) if isinstance(engine, str) else engine
    if resolved_eng is None:
        resolved_eng = get_engine("vina")
    assert resolved_eng is not None

    observed_affinity: dict[str, float] = {}
    observed_sile: dict[str, float] = {}
    observed_target: dict[str, float] = {}
    docked_round_by_id: dict[str, int] = {}
    prep_failed_ids: set[str] = set()
    prep_timeout_ids: set[str] = set()
    all_candidates_by_id: dict[str, ScreeningCandidateRow] = {}
    total_dock_failed = 0
    total_posecheck_gated = 0
    total_prep_failed = base_prep_fail
    total_prep_timeout = base_prep_timeout
    rounds_history: list[dict[str, Any]] = []
    rounds_csv_rows: list[list[Any]] = []

    poses_root = out_dir / "poses"
    poses_root.mkdir(parents=True, exist_ok=True)
    inputs_root = out_dir / "inputs_pdbqt"
    inputs_root.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / CHECKPOINT_FILENAME

    explicit_seed = seed is not None
    ckpt_records: list[dict[str, Any]] | None = None
    ckpt_seed: int | None = None
    if resume and checkpoint_path.is_file():
        ckpt_records = _load_checkpoint(checkpoint_path)
        for rec in ckpt_records:
            if rec.get("seed") is not None:
                ckpt_seed = int(rec["seed"])
                break
    effective_seed = (
        int(seed)
        if seed is not None
        else (ckpt_seed if ckpt_seed is not None else generate_seed())
    )
    round_tier2_seeds = derive_tier2_seeds(effective_seed, explicit=explicit_seed)

    def _make_surrogate(n_train: int) -> tuple[TanimotoGPSurrogate | BootstrapRidgeSurrogate, str]:
        use_gp = surrogate_req == "tanimoto_gp" or (
            surrogate_req == "auto" and n_train <= TANIMOTO_GP_MAX_TRAIN
        )
        if use_gp:
            return TanimotoGPSurrogate(fp_bits=1024), "TanimotoKernelGP"
        return (
            BootstrapRidgeSurrogate(
                n_estimators=max(4, int(n_estimators)),
                alpha=float(surrogate_alpha),
                seed=effective_seed,
            ),
            "BootstrapMorganRidgeEnsemble",
        )

    last_surrogate_name = (
        "TanimotoKernelGP"
        if surrogate_req in ("auto", "tanimoto_gp")
        else "BootstrapMorganRidgeEnsemble"
    )
    surrogate: TanimotoGPSurrogate | BootstrapRidgeSurrogate = _make_surrogate(0)[0]

    k_init = max(1, min(n_pool, int(init_batch_size)))
    k_step = max(1, int(batch_per_round))
    total_rounds = 1 + max(0, int(max_rounds))  # Round 0 + up to max_rounds acquisition rounds
    prev_top10_ids: set[str] = set()
    stale_rounds = 0
    start_round = 0
    resumed_from_round: int | None = None

    if resume and checkpoint_path.is_file():
        assert ckpt_records is not None
        for rec in ckpt_records:
            ckpt_pool_id = rec.get("pool_id")
            if ckpt_pool_id and ckpt_pool_id != pool_id:
                raise ValueError(
                    f"Checkpoint pool_id ({ckpt_pool_id}) 与当前配体库 ({pool_id}) 不匹配，无法安全续跑。"
                )
            r_num = int(rec["round"])
            for lid, aff in (rec.get("round_observed_affinity") or {}).items():
                observed_affinity[str(lid)] = float(aff)
            for lid, sile_v in (rec.get("round_observed_sile") or {}).items():
                observed_sile[str(lid)] = float(sile_v)
            for lid, tv in (rec.get("round_observed_target") or {}).items():
                observed_target[str(lid)] = float(tv)
            for lid in rec.get("batch_docked_ids") or []:
                docked_round_by_id[str(lid)] = r_num
            for lid in rec.get("batch_prep_failed_ids") or []:
                prep_failed_ids.add(str(lid))
            for lid in rec.get("batch_prep_timeout_ids") or []:
                prep_timeout_ids.add(str(lid))
            total_prep_failed += int(rec.get("round_prep_failed", 0))
            total_prep_timeout += int(rec.get("round_prep_timeout", 0))
            total_dock_failed += int(rec.get("round_dock_failed", 0))
            total_posecheck_gated += int(rec.get("round_posecheck_gated", 0))
            for raw_lig in rec.get("round_prepared_ligands") or []:
                pl = PreparedLigand(**raw_lig)
                lig_map[pl.id] = pl
            for raw_cand in rec.get("round_candidates") or []:
                cc = ScreeningCandidateRow(**raw_cand)
                all_candidates_by_id[cc.ligand_id] = cc
            if "r_summary" in rec:
                rounds_history.append(rec["r_summary"])
            if "r_csv_row" in rec:
                rounds_csv_rows.append(rec["r_csv_row"])
            resumed_from_round = r_num
            start_round = r_num + 1

        if resumed_from_round is not None:
            log.info(
                "Resumed Active Learning run from round %d (%d molecules already docked)",
                resumed_from_round,
                len(docked_round_by_id),
            )
            prev_top10_ids = {
                lid
                for lid, _sc in sorted(
                    ((k, v) for k, v in observed_target.items() if v < 0.0),
                    key=lambda kv: (kv[1], kv[0]),
                )[:10]
            }
    elif not resume and checkpoint_path.is_file():
        checkpoint_path.unlink()

    def _target_from_aff_sile(
        aff_val: float,
        sile_val: float | None,
        lid: str,
        *,
        strain_corrected: float | None = None,
        pains_clean: bool | None = None,
    ) -> float:
        if target_mode == "sile":
            if sile_val is not None:
                return -float(sile_val)
            if aff_val < 0.0:
                return -_compute_sile(aff_val, _heavy_atoms_of(lid))
            return 0.0
        if target_mode == "penalized":
            mw_v, logp_v = physchem_by_id.get(lid, (float(_heavy_atoms_of(lid)) * 13.5, 2.5))
            pc_v = _pains_clean_of(lid) if pains_clean is None else bool(pains_clean)
            return _compute_penalized_target(
                aff_val,
                mw=mw_v,
                clogp=logp_v,
                strain_corrected=strain_corrected,
                pains_clean=pc_v,
            )
        return float(aff_val)

    for r_idx in range(start_round, total_rounds):
        attempted_ids = set(docked_round_by_id.keys()) | prep_failed_ids | prep_timeout_ids
        unscreened_indices = [i for i, lid in enumerate(ordered_ids) if lid not in attempted_ids]
        if not unscreened_indices:
            break

        t_round = time.time()
        pre_preds_mean: dict[str, float] = {}
        if r_idx == 0:
            strategy = "maxmin_diversity_seed"
            sub_bits = bits_all[unscreened_indices]
            rel_sel = maxmin_diversity_select(
                sub_bits, min(k_init, len(unscreened_indices)), seed=effective_seed
            )
            chosen_indices = [unscreened_indices[j] for j in rel_sel]
        else:
            strategy = f"surrogate_{acq_mode}"
            train_indices = [i for i, lid in enumerate(ordered_ids) if lid in observed_target]
            if len(train_indices) >= 2:
                x_tr = x_all[train_indices]
                y_tr = np.array(
                    [observed_target[ordered_ids[i]] for i in train_indices], dtype=float
                )
                surrogate, last_surrogate_name = _make_surrogate(len(train_indices))
                surrogate.fit(x_tr, y_tr)
                best_y = float(np.min(y_tr))
                p_mean, p_std = surrogate.predict(x_all[unscreened_indices])
                for loc_i, glob_i in enumerate(unscreened_indices):
                    pre_preds_mean[ordered_ids[glob_i]] = float(p_mean[loc_i])
                acq = compute_acquisition_scores(
                    p_mean,
                    p_std,
                    mode=acq_mode,
                    best_y=best_y,
                    kappa=kappa,
                )
                order = np.argsort(-acq)[: min(k_step, len(unscreened_indices))]
                chosen_indices = [unscreened_indices[int(j)] for j in order]
            else:
                sub_bits = bits_all[unscreened_indices]
                rel_sel = maxmin_diversity_select(
                    sub_bits,
                    min(k_step, len(unscreened_indices)),
                    seed=((effective_seed - 1 + r_idx) % SEED_MAX) + 1,
                )
                chosen_indices = [unscreened_indices[j] for j in rel_sel]

        batch_ids = [ordered_ids[i] for i in chosen_indices]
        new_prepared_ligands: list[PreparedLigand] = []
        round_prep_failed_ids: list[str] = []
        round_prep_timeout_ids: list[str] = []
        round_prep_failed = 0
        round_prep_timeout = 0

        if lazy_3d_prep:
            to_prepare = [entry_by_id[lid] for lid in batch_ids if lid not in lig_map]
            if to_prepare:
                new_map, pf_cnt, pt_cnt, failed_recs = prepare_2d_batch_to_3d(
                    to_prepare,
                    prepared_ligands_dir,
                    prep_workers=prep_workers,
                    prep_timeout=prep_timeout,
                    macrocycle_mode=macrocycle_mode,
                )
                lig_map.update(new_map)
                new_prepared_ligands = list(new_map.values())
                round_prep_failed = pf_cnt
                round_prep_timeout = pt_cnt
                total_prep_failed += pf_cnt
                total_prep_timeout += pt_cnt
                for frec in failed_recs:
                    fid = str(frec["id"])
                    if frec.get("bucket") == "prep_timeout":
                        prep_timeout_ids.add(fid)
                        round_prep_timeout_ids.append(fid)
                    else:
                        prep_failed_ids.add(fid)
                        round_prep_failed_ids.append(fid)
                    observed_affinity[fid] = 0.0
                    observed_target[fid] = 0.0

        batch_lig_map = {lid: lig_map[lid] for lid in batch_ids if lid in lig_map}
        round_dir = out_dir / "al_rounds" / f"round_{r_idx:02d}"
        round_observed_affinity: dict[str, float] = {
            fid: 0.0 for fid in (round_prep_failed_ids + round_prep_timeout_ids)
        }
        round_observed_sile: dict[str, float] = {}
        round_observed_target: dict[str, float] = {
            fid: 0.0 for fid in (round_prep_failed_ids + round_prep_timeout_ids)
        }
        round_docked_ids: list[str] = []
        round_candidates_saved: list[ScreeningCandidateRow] = []
        round_dock_failed = 0
        round_posecheck_gated = 0
        valid_in_batch = 0
        prospective_obs: list[float] = []
        prospective_pred: list[float] = []

        if batch_lig_map:
            round_cfg = ScreeningConfig(
                receptor_id=receptor_id,
                library_id=f"{pool_id}_r{r_idx}",
                box=box,
                tcm_mode=tcm_mode,
                tcm_deglycosylation=False,  # already derived once during 2D pool/prep
                enable_tiered_funnel=bool(tiered_per_round),
                tier1_keep_ratio=0.50 if tiered_per_round else 1.0,
                tier2_keep_ratio=0.50 if tiered_per_round else 1.0,
                tier1_seed=effective_seed,
                tier2_seeds=list(round_tier2_seeds),
                enable_plip_tier3=False,
                enable_gnina_rescore=False,
                posecheck_gate=posecheck_gate,
                scratch_policy="compact",
                engine=resolved_eng.manifest.name,
                cpu=cpu,
            )
            runner = ScreeningRunner(
                config=round_cfg,
                receptor_pdbqt=receptor_pdbqt,
                protein_pdb=protein_pdb,
                ligands=batch_lig_map,
                out_dir=round_dir,
                engine=resolved_eng,
                cpu_per_job=cpu_per_job,
            )
            rep = runner.run()
            round_dock_failed = rep.n_dock_failed
            round_posecheck_gated = rep.n_posecheck_gated
            total_dock_failed += rep.n_dock_failed
            total_posecheck_gated += rep.n_posecheck_gated

            # Persist round-0 conf.txt immediately so /verify works even after resume cleanup
            if r_idx == 0 and (round_dir / "conf.txt").is_file():
                shutil.copyfile(round_dir / "conf.txt", out_dir / "conf.txt")

            full_scores_csv = round_dir / "full_library_scores.csv"
            if full_scores_csv.is_file():
                with full_scores_csv.open("r", encoding="utf-8-sig", newline="") as fh:
                    for row in csv.DictReader(fh):
                        lid = str((row.get("Ligand_ID") or "").strip()).lstrip("'")
                        if not lid:
                            continue
                        docked_round_by_id[lid] = r_idx
                        round_docked_ids.append(lid)
                        score_str = (
                            row.get("Tier2_Affinity_Mean") or row.get("Tier1_Affinity") or ""
                        ).strip()
                        sile_str = (row.get("SILE") or "").strip()
                        status = (row.get("Status") or "").strip()
                        if status != "dock_failed" and score_str:
                            try:
                                val = float(score_str)
                                sile_v: float | None = None
                                if sile_str:
                                    try:
                                        sile_v = float(sile_str)
                                    except ValueError:
                                        sile_v = None
                                if val <= 0.0:
                                    if sile_v is None and val < 0.0:
                                        sile_v = _compute_sile(val, _heavy_atoms_of(lid))
                                    observed_affinity[lid] = val
                                    round_observed_affinity[lid] = val
                                    if sile_v is not None:
                                        observed_sile[lid] = sile_v
                                        round_observed_sile[lid] = sile_v
                                    t_val = _target_from_aff_sile(val, sile_v, lid)
                                    observed_target[lid] = t_val
                                    round_observed_target[lid] = t_val
                                    valid_in_batch += 1
                                    if lid in pre_preds_mean:
                                        prospective_obs.append(t_val)
                                        prospective_pred.append(pre_preds_mean[lid])
                                else:
                                    observed_affinity[lid] = 0.0
                                    round_observed_affinity[lid] = 0.0
                                    observed_target[lid] = 0.0
                                    round_observed_target[lid] = 0.0
                            except ValueError:
                                pass
                        else:
                            observed_affinity[lid] = 0.0
                            round_observed_affinity[lid] = 0.0
                            observed_target[lid] = 0.0
                            round_observed_target[lid] = 0.0

            for cand in rep.candidates:
                cid = cand.ligand_id
                if cid not in docked_round_by_id:
                    docked_round_by_id[cid] = r_idx
                    round_docked_ids.append(cid)
                aff_c = float(cand.affinity_mean)
                sile_c = (
                    float(cand.sile)
                    if cand.sile is not None
                    else _compute_sile(aff_c, _heavy_atoms_of(cid))
                )
                t_val_c = _target_from_aff_sile(
                    aff_c,
                    sile_c,
                    cid,
                    strain_corrected=getattr(cand, "affinity_corrected", None),
                    pains_clean=_pains_clean_of(cid, cand),
                )
                observed_affinity[cid] = aff_c
                round_observed_affinity[cid] = aff_c
                observed_sile[cid] = sile_c
                round_observed_sile[cid] = sile_c
                observed_target[cid] = t_val_c
                round_observed_target[cid] = t_val_c

                for ext in (".sdf", ".pdbqt"):
                    src_p = round_dir / "poses" / f"pose_{cid}{ext}"
                    if src_p.is_file():
                        shutil.copyfile(src_p, poses_root / f"pose_{cid}{ext}")
                src_in = round_dir / "inputs_pdbqt" / f"ligand_{cid}.pdbqt"
                if src_in.is_file():
                    shutil.copyfile(src_in, inputs_root / f"ligand_{cid}.pdbqt")
                elif cid in lig_map and Path(lig_map[cid].pdbqt_path).is_file():
                    shutil.copyfile(lig_map[cid].pdbqt_path, inputs_root / f"ligand_{cid}.pdbqt")

                cand_copy = cand.model_copy(deep=True)
                if (poses_root / f"pose_{cid}.sdf").is_file():
                    cand_copy.best_pose_path = f"poses/pose_{cid}.sdf"
                elif (poses_root / f"pose_{cid}.pdbqt").is_file():
                    cand_copy.best_pose_path = f"poses/pose_{cid}.pdbqt"
                all_candidates_by_id[cid] = cand_copy
                round_candidates_saved.append(cand_copy)

        rmse_val: float | None = None
        pearson_val: float | None = None
        spearman_val: float | None = None
        if len(prospective_obs) >= 3:
            obs_arr = np.array(prospective_obs, dtype=float)
            prd_arr = np.array(prospective_pred, dtype=float)
            rmse_val = round(float(np.sqrt(np.mean((obs_arr - prd_arr) ** 2))), 4)
            if float(np.std(obs_arr)) > 1e-8 and float(np.std(prd_arr)) > 1e-8:
                pr, _ = pearsonr(obs_arr, prd_arr)
                sr, _ = spearmanr(obs_arr, prd_arr)
                if math.isfinite(float(pr)):
                    pearson_val = round(float(pr), 4)
                if math.isfinite(float(sr)):
                    spearman_val = round(float(sr), 4)

        phys_scores = sorted(v for v in observed_affinity.values() if v < 0.0)
        best_so_far = round(phys_scores[0], 3) if phys_scores else None
        top10_mean = round(float(np.mean(phys_scores[:10])), 3) if phys_scores else None
        cum_docked = len(docked_round_by_id)
        cum_frac = round(cum_docked / float(n_pool), 4)
        elapsed_r = round(time.time() - t_round, 2)

        r_summary = {
            "round": r_idx,
            "selection_strategy": strategy,
            "batch_selected": len(batch_ids),
            "batch_valid_scores": valid_in_batch,
            "batch_prep_failed": round_prep_failed,
            "batch_prep_timeout": round_prep_timeout,
            "cumulative_docked": cum_docked,
            "cumulative_fraction": cum_frac,
            "best_affinity_so_far_kcal_mol": best_so_far,
            "top10_mean_affinity_kcal_mol": top10_mean,
            "prospective_rmse_kcal_mol": rmse_val,
            "prospective_pearson_r": pearson_val,
            "prospective_spearman_rho": spearman_val,
            "round_elapsed_sec": elapsed_r,
        }
        r_csv_row = [
            str(r_idx),
            _csv_safe(strategy),
            str(len(batch_ids)),
            str(valid_in_batch),
            str(cum_docked),
            _fmt_num(cum_frac, 4),
            _fmt_num(best_so_far, 3),
            _fmt_num(top10_mean, 3),
            _fmt_num(rmse_val, 4),
            _fmt_num(pearson_val, 4),
            _fmt_num(spearman_val, 4),
            _fmt_num(elapsed_r, 2),
        ]
        rounds_history.append(r_summary)
        rounds_csv_rows.append(r_csv_row)

        # Persist round checkpoint atomically before moving on
        _append_checkpoint(
            checkpoint_path,
            {
                "pool_id": pool_id,
                "seed": effective_seed,
                "round": r_idx,
                "r_summary": r_summary,
                "r_csv_row": r_csv_row,
                "batch_ids": batch_ids,
                "batch_docked_ids": round_docked_ids,
                "batch_prep_failed_ids": round_prep_failed_ids,
                "batch_prep_timeout_ids": round_prep_timeout_ids,
                "round_prep_failed": round_prep_failed,
                "round_prep_timeout": round_prep_timeout,
                "round_dock_failed": round_dock_failed,
                "round_posecheck_gated": round_posecheck_gated,
                "round_observed_affinity": round_observed_affinity,
                "round_observed_sile": round_observed_sile,
                "round_observed_target": round_observed_target,
                "round_prepared_ligands": [
                    pl.model_dump(mode="json") for pl in new_prepared_ligands
                ],
                "round_candidates": [c.model_dump(mode="json") for c in round_candidates_saved],
            },
        )
        if progress_callback is not None:
            progress_callback(r_summary)

        cur_top10_ids = {
            lid
            for lid, _sc in sorted(
                ((k, v) for k, v in observed_target.items() if v < 0.0),
                key=lambda kv: (kv[1], kv[0]),
            )[:10]
        }
        if r_idx >= 1 and cur_top10_ids and cur_top10_ids == prev_top10_ids:
            stale_rounds += 1
            if plateau_patience > 0 and stale_rounds >= plateau_patience:
                log.info(
                    "Active learning converged early at round %d (Top-10 unchanged for %d rounds)",
                    r_idx,
                    stale_rounds,
                )
                break
        else:
            stale_rounds = 0
        prev_top10_ids = cur_top10_ids

    # 2. Final surrogate fit on ALL docked observations -> score entire library
    final_train_idx = [i for i, lid in enumerate(ordered_ids) if lid in observed_target]
    if len(final_train_idx) >= 2:
        y_final = np.array([observed_target[ordered_ids[i]] for i in final_train_idx], dtype=float)
        surrogate, last_surrogate_name = _make_surrogate(len(final_train_idx))
        surrogate.fit(x_all[final_train_idx], y_final)
        full_pred_mean, full_pred_std = surrogate.predict(x_all)
        best_y_final = float(np.min(y_final))
        full_acq = compute_acquisition_scores(
            full_pred_mean, full_pred_std, mode=acq_mode, best_y=best_y_final, kappa=kappa
        )
    else:
        full_pred_mean = np.zeros(n_pool, dtype=float)
        full_pred_std = np.zeros(n_pool, dtype=float)
        full_acq = np.zeros(n_pool, dtype=float)

    ranking_indices = sorted(
        range(n_pool),
        key=lambda i: (
            observed_target[ordered_ids[i]]
            if (ordered_ids[i] in observed_target and observed_target[ordered_ids[i]] < 0.0)
            else float(full_pred_mean[i]),
            ordered_ids[i],
        ),
    )
    pred_csv_rows: list[list[Any]] = []
    for rank_pos, idx in enumerate(ranking_indices, start=1):
        lid = ordered_ids[idx]
        lname, deriv_type, smi = _meta_of(lid)
        was_docked = lid in docked_round_by_id
        obs_val = observed_affinity.get(lid)
        obs_clean = obs_val if (obs_val is not None and obs_val < 0.0) else None
        obs_sile_val = observed_sile.get(lid)
        obs_sile_clean = obs_sile_val if (obs_val is not None and obs_val < 0.0) else None
        pred_csv_rows.append(
            [
                str(rank_pos),
                _csv_safe(lid),
                _csv_safe(lname),
                _csv_safe(deriv_type),
                "1" if was_docked else "0",
                str(docked_round_by_id[lid]) if was_docked else "",
                _fmt_num(obs_clean, 3),
                _fmt_num(obs_sile_clean, 4),
                _fmt_num(float(full_pred_mean[idx]), 3),
                _fmt_num(float(full_pred_std[idx]), 3),
                _fmt_num(float(full_acq[idx]), 4),
                _csv_safe(target_mode),
                _csv_safe(smi),
            ]
        )

    rounds_csv_path = _write_bom_csv(
        out_dir / "al_rounds_metrics.csv", AL_ROUNDS_CSV_COLUMNS, rounds_csv_rows
    )
    preds_csv_path = _write_bom_csv(
        out_dir / "al_surrogate_predictions.csv", AL_PREDICTIONS_CSV_COLUMNS, pred_csv_rows
    )

    # 3. Consolidate standard delivery package
    final_candidates = list(all_candidates_by_id.values())
    if final_candidates:
        from ..analysis.scoring_rigor import compute_exponential_consensus_ranking

        compute_exponential_consensus_ranking(final_candidates)
        mols = [Chem.MolFromSmiles(c.smiles) if c.smiles else None for c in final_candidates]
        assign_clusters_to_candidates(final_candidates, mols, cutoff=0.4)
        resolve_pains_clean(final_candidates, lig_map)
        select_cluster_representatives(final_candidates)
        assign_dual_track_ranks(final_candidates, lig_map)
        assign_tcm_track_ranks(final_candidates, lig_map)
    export_screening_results_csv(final_candidates, out_dir / "screening_results.csv")

    rec_dest = out_dir / "receptor.pdbqt"
    if Path(receptor_pdbqt).is_file() and rec_dest.resolve() != Path(receptor_pdbqt).resolve():
        shutil.copyfile(receptor_pdbqt, rec_dest)
    if protein_pdb is not None and Path(protein_pdb).is_file():
        pdb_dest = out_dir / "receptor_protein.pdb"
        if pdb_dest.resolve() != Path(protein_pdb).resolve():
            shutil.copyfile(protein_pdb, pdb_dest)

    n_success = len(final_candidates)
    n_3d_prepared = len(lig_map) if lazy_3d_prep else n_pool
    prep_3d_saved_pct = round((1.0 - n_3d_prepared / float(n_pool)) * 100.0, 2)
    round_prep_losses = (len(prep_failed_ids) + len(prep_timeout_ids)) if lazy_3d_prep else 0
    n_al_filtered = max(0, n_pool - round_prep_losses - total_dock_failed - n_success)
    from ..models import ScreeningFunnelReport

    al_report = ScreeningFunnelReport(
        n_raw=n_raw,
        n_aglycone_generated=n_aglycone_base,
        n_desalt_fail=n_desalt_fail,
        n_dedup=n_dedup,
        n_chiral_fail=n_chiral_fail,
        n_prep_fail=total_prep_failed,
        n_prep_timeout=total_prep_timeout,
        n_ready=max(
            0, n_ready_base - (total_prep_failed + total_prep_timeout if lazy_3d_prep else 0)
        ),
        n_tier1_in=len(docked_round_by_id),
        n_tier1_out=n_success,
        n_tier2_in=n_success,
        n_tier2_out=n_success,
        n_tier3_in=n_success,
        n_tier3_out=n_success,
        n_tier1_filtered=n_al_filtered,
        n_tier2_filtered=0,
        n_funnel_filtered=n_al_filtered,
        n_dock_failed=total_dock_failed,
        n_docked_success=n_success,
        n_posecheck_gated=total_posecheck_gated,
        funnel_csv_path=str(out_dir / "funnel.csv"),
        results_csv_path=str(out_dir / "screening_results.csv"),
        candidates=final_candidates,
    )
    export_funnel_csv(al_report, out_dir / "funnel.csv")

    r0_conf = out_dir / "al_rounds" / "round_00" / "conf.txt"
    if r0_conf.is_file():
        shutil.copyfile(r0_conf, out_dir / "conf.txt")

    compute_saved_pct = round((1.0 - len(docked_round_by_id) / float(n_pool)) * 100.0, 2)
    shutil.rmtree(out_dir / "al_rounds", ignore_errors=True)

    surrogate_meta: dict[str, Any] = {
        "requested": surrogate_req,
        "model": last_surrogate_name,
        "kernel": "Tanimoto+RBF2D" if last_surrogate_name == "TanimotoKernelGP" else "LinearMorgan",
        "fp_radius": 2,
        "fp_bits": 1024,
        "extra_2d_features": 4,
        "target": target_mode,
    }
    if last_surrogate_name == "TanimotoKernelGP" and isinstance(surrogate, TanimotoGPSurrogate):
        surrogate_meta["tanimoto_weight"] = float(surrogate.tanimoto_weight)
        surrogate_meta["rbf_lengthscale"] = float(surrogate.rbf_lengthscale)
        surrogate_meta["noise_var"] = round(float(surrogate._noise_var), 6)
        surrogate_meta["log_marginal_likelihood"] = (
            round(float(surrogate._best_lml), 4) if math.isfinite(surrogate._best_lml) else None
        )
    else:
        surrogate_meta["n_estimators"] = int(n_estimators)
        surrogate_meta["alpha"] = float(surrogate_alpha)

    manifest = {
        "schema_version": "1.2.0",
        "mode": "active_learning_virtual_screening",
        "out_dir": str(out_dir),
        "engine": resolved_eng.manifest.name,
        "seed": effective_seed,
        "acquisition": acq_mode,
        "target": target_mode,
        "kappa": float(kappa),
        "surrogate": surrogate_meta,
        "budget": {
            "n_raw": n_raw,
            "n_docking_pool": n_pool,
            "n_actually_docked": len(docked_round_by_id),
            "n_surrogate_skipped": n_pool - len(docked_round_by_id),
            "compute_saved_percent": compute_saved_pct,
            "lazy_3d_prep": lazy_3d_prep,
            "n_3d_prepared": n_3d_prepared,
            "prep_3d_saved_percent": prep_3d_saved_pct,
            "n_prep_failed": total_prep_failed,
            "n_prep_timeout": total_prep_timeout,
            "n_delivered_candidates": n_success,
            "n_dock_failed": total_dock_failed,
            "funnel_is_conserved": al_report.is_conserved,
            "target": target_mode,
            "resumed_from_round": resumed_from_round,
        },
        "rounds": rounds_history,
        "elapsed_seconds": round(time.time() - t0_global, 2),
        "artifacts": {
            "screening_results_csv": "screening_results.csv",
            "al_rounds_metrics_csv": rounds_csv_path.name,
            "al_surrogate_predictions_csv": preds_csv_path.name,
            "al_checkpoint_jsonl": checkpoint_path.name,
            "funnel_csv": "funnel.csv",
            "poses_dir": "poses",
            "inputs_pdbqt_dir": "inputs_pdbqt",
        },
        "top_candidates_preview": [
            {
                "rank": c.ecr_rank or idx,
                "ligand_id": c.ligand_id,
                "ligand_name": c.ligand_name,
                "affinity_kcal_mol": c.affinity_mean,
                "sile": c.sile,
                "ecr_score": c.ecr_score,
                "docked_round": docked_round_by_id.get(c.ligand_id, 0),
            }
            for idx, c in enumerate(final_candidates[:10], start=1)
        ],
    }
    if target_mode == "penalized":
        manifest["penalized_formula"] = (
            "min(0, base_dg + 0.5*max(0,(MW-500)/100) + 0.35*max(0,cLogP-5) + 1.0*(not PAINS_Clean))"
        )
    (out_dir / "al_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest
