"""Parity tests verifying exact agreement between Rust C-ABI accelerator and pure-Python fallback."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dockstudio import accel
from dockstudio.analysis.pockets import _load_protein_coords, _nw_align, detect_pockets
from dockstudio.core.active_learning import TanimotoGPSurrogate, maxmin_diversity_select

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
REPO_ROOT = Path(__file__).resolve().parents[2]
FAST_BIN_CANDIDATES = [
    REPO_ROOT / "crates" / "dockstudio-rs" / "target" / "release" / "dockstudio-fast",
]


def test_accel_graceful_fallback_on_missing_or_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCKSTUDIO_DISABLE_RUST", "1")
    st = accel.accel_status()
    assert st["backend"] == "python"
    assert st["rust_available"] is False
    assert accel.nw_align("ACDE", "ACE") is None

    monkeypatch.delenv("DOCKSTUDIO_DISABLE_RUST", raising=False)
    monkeypatch.setenv("DOCKSTUDIO_RS_LIB", "/nonexistent/does_not_exist.so")
    st2 = accel.accel_status()
    assert st2["backend"] == "python"
    assert st2["rust_available"] is False


def test_rust_vs_python_exact_parity_when_built(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOCKSTUDIO_DISABLE_RUST", raising=False)
    monkeypatch.delenv("DOCKSTUDIO_RS_LIB", raising=False)
    if not accel.is_rust_available():
        pytest.skip("Rust shared library not built on this host (pure-Python fallback active)")

    # 1. Needleman-Wunsch exact pair-list parity
    rng = np.random.default_rng(123)
    alphabet = list("ACDEFGHIKLMNPQRSTVWY")
    seq_a = "".join(rng.choice(alphabet, size=140))
    seq_b = "".join(rng.choice(alphabet, size=125))
    rs_pairs = accel.nw_align(seq_a, seq_b)
    monkeypatch.setenv("DOCKSTUDIO_DISABLE_RUST", "1")
    py_pairs = _nw_align(seq_a, seq_b)
    assert rs_pairs == py_pairs

    # 2. MaxMin Tanimoto exact index parity
    bits = (rng.random((250, 512)) < 0.08).astype(np.float32)
    monkeypatch.delenv("DOCKSTUDIO_DISABLE_RUST", raising=False)
    rs_sel = maxmin_diversity_select(bits, 35, seed=7)
    monkeypatch.setenv("DOCKSTUDIO_DISABLE_RUST", "1")
    py_sel = maxmin_diversity_select(bits, 35, seed=7)
    assert rs_sel == py_sel

    # 3. Tanimoto GP kernel parity (< 1e-12)
    bits_a = bits[:40].astype(np.float64)
    bits_b = bits[40:95].astype(np.float64)
    bits_a[0, :] = 0.0
    bits_b[0, :] = 0.0  # exercise both_zero -> 1.0
    gp = TanimotoGPSurrogate(fp_bits=512)
    monkeypatch.delenv("DOCKSTUDIO_DISABLE_RUST", raising=False)
    rs_k = gp._kernel(bits_a, bits_b)
    monkeypatch.setenv("DOCKSTUDIO_DISABLE_RUST", "1")
    py_k = gp._kernel(bits_a, bits_b)
    assert np.max(np.abs(rs_k - py_k)) < 1e-12

    # 4. 3D voxel burial exact integer counts + detect_pockets parity on real 1HSG.pdb
    pdb = FIXTURES_DIR / "1HSG.pdb"
    coords = _load_protein_coords(pdb)
    queries = coords[::5] + np.array([1.2, -0.7, 0.4])
    monkeypatch.delenv("DOCKSTUDIO_DISABLE_RUST", raising=False)
    rs_counts = accel.voxel_burial_counts(coords, queries, 8.0)
    from scipy.spatial import cKDTree

    py_counts = cKDTree(coords).query_ball_point(queries, r=8.0, return_length=True)
    assert rs_counts is not None
    assert np.array_equal(rs_counts, py_counts.astype(np.uint32))

    monkeypatch.delenv("DOCKSTUDIO_DISABLE_RUST", raising=False)
    p_rs = detect_pockets(pdb, top_n=5)
    monkeypatch.setenv("DOCKSTUDIO_DISABLE_RUST", "1")
    p_py = detect_pockets(pdb, top_n=5)
    assert [p.model_dump() for p in p_rs] == [p.model_dump() for p in p_py]


def test_dockstudio_fast_cli_sha256_and_bench(tmp_path: Path) -> None:
    bin_path = next((p for p in FAST_BIN_CANDIDATES if p.is_file()), None)
    if bin_path is None:
        pytest.skip("dockstudio-fast binary not built on this host")

    sample = tmp_path / "payload.bin"
    data = b"dockstudio-v2.3-rust-sha256-check\n" * 4096
    sample.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()

    proc = subprocess.run([str(bin_path), "sha256", str(sample)], capture_output=True, text=True, check=True)
    assert proc.stdout.strip().startswith(expected)

    bench = subprocess.run(
        [str(bin_path), "bench", "--n", "100", "--bits", "256", "--k", "10"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert '"ok":true' in bench.stdout
