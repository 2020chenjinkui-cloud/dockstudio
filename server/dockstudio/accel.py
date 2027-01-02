"""Optional Rust C-ABI accelerator bridge with transparent pure-Python fallback.

Zero Python-version lock-in (uses stdlib ``ctypes`` instead of PyO3/maturin).
If the shared library is missing, disabled via ``DOCKSTUDIO_DISABLE_RUST=1``, or
incompatible with the host glibc, every function gracefully returns ``None`` so
callers execute their existing pure-Python/NumPy/SciPy path identically.
"""

from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path
from typing import Any

import numpy as np


def _lib_filenames() -> list[str]:
    system = platform.system().lower()
    if system == "darwin":
        return ["libdockstudio_rs.dylib"]
    if system == "windows":
        return ["dockstudio_rs.dll", "libdockstudio_rs.dll"]
    return ["libdockstudio_rs.so"]


def _candidate_paths() -> list[Path]:
    env_override = os.environ.get("DOCKSTUDIO_RS_LIB", "").strip()
    if env_override:
        return [Path(env_override).expanduser()]
    repo_root = Path(__file__).resolve().parents[2]
    names = _lib_filenames()
    candidates: list[Path] = []
    for name in names:
        candidates.append(repo_root / "crates" / "dockstudio-rs" / "target" / "release" / name)
        candidates.append(Path(__file__).resolve().parent / "native" / name)
        candidates.append(repo_root / "resources" / "lib" / name)
    return candidates


def _configure_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.ds_version.restype = ctypes.c_char_p
    lib.ds_version.argtypes = []

    lib.ds_nw_align.restype = ctypes.c_int
    lib.ds_nw_align.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
    ]

    lib.ds_maxmin_tanimoto.restype = ctypes.c_int
    lib.ds_maxmin_tanimoto.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
    ]

    lib.ds_tanimoto_kernel.restype = ctypes.c_int
    lib.ds_tanimoto_kernel.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double),
    ]

    lib.ds_voxel_burial_counts.restype = ctypes.c_int
    lib.ds_voxel_burial_counts.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    return lib


def _load_library() -> tuple[ctypes.CDLL | None, str | None, str | None]:
    if os.environ.get("DOCKSTUDIO_DISABLE_RUST", "").strip() == "1":
        return None, None, "disabled_by_env"
    last_err: str | None = None
    for path in _candidate_paths():
        if not path.is_file():
            continue
        try:
            lib = _configure_lib(ctypes.CDLL(str(path)))
            return lib, str(path.resolve()), None
        except OSError as exc:
            last_err = f"{type(exc).__name__}: {exc}"
    return None, None, last_err or "library_not_found"


_CACHED_KEY: tuple[str, str] | None = None
_CACHED_STATE: tuple[ctypes.CDLL | None, str | None, str | None] = (None, None, None)


def _get_lib() -> tuple[ctypes.CDLL | None, str | None, str | None]:
    global _CACHED_KEY, _CACHED_STATE
    key = (
        os.environ.get("DOCKSTUDIO_DISABLE_RUST", "").strip(),
        os.environ.get("DOCKSTUDIO_RS_LIB", "").strip(),
    )
    if key != _CACHED_KEY:
        _CACHED_STATE = _load_library()
        _CACHED_KEY = key
    return _CACHED_STATE


def is_rust_available() -> bool:
    lib, _, _ = _get_lib()
    return lib is not None


def accel_status() -> dict[str, Any]:
    lib, path, err = _get_lib()
    ver: str | None = None
    if lib is not None:
        raw = lib.ds_version()
        ver = raw.decode("utf-8", errors="replace") if raw else None
    return {
        "backend": "rust" if lib is not None else "python",
        "rust_available": lib is not None,
        "rust_version": ver,
        "library_path": path,
        "fallback_reason": None if lib is not None else err,
    }


def nw_align(seq_a: str, seq_b: str) -> list[tuple[int, int]] | None:
    lib, _, _ = _get_lib()
    if lib is None:
        return None
    ba = seq_a.encode("ascii", errors="replace")
    bb = seq_b.encode("ascii", errors="replace")
    cap = max(1, len(ba) + len(bb))
    out_i = np.empty(cap, dtype=np.int32)
    out_j = np.empty(cap, dtype=np.int32)
    n_pairs = int(
        lib.ds_nw_align(
            ba,
            len(ba),
            bb,
            len(bb),
            out_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_j.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            cap,
        )
    )
    if n_pairs < 0:
        return None
    return [(int(out_i[idx]), int(out_j[idx])) for idx in range(n_pairs)]


def maxmin_tanimoto_select(
    bits_mat: np.ndarray, k: int, first_idx: int
) -> list[int] | None:
    lib, _, _ = _get_lib()
    if lib is None:
        return None
    arr = np.ascontiguousarray(bits_mat != 0, dtype=np.uint8)
    if arr.ndim != 2:
        return None
    n_rows, n_bits = arr.shape
    expected = min(int(k), int(n_rows))
    if expected <= 0:
        return []
    out = np.empty(expected, dtype=np.int32)
    written = int(
        lib.ds_maxmin_tanimoto(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_rows,
            n_bits,
            expected,
            int(first_idx),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            expected,
        )
    )
    if written < 0:
        return None
    return [int(v) for v in out[:written]]


def tanimoto_kernel_matrix(a_bits: np.ndarray, b_bits: np.ndarray) -> np.ndarray | None:
    lib, _, _ = _get_lib()
    if lib is None:
        return None
    if a_bits.ndim != 2 or b_bits.ndim != 2 or a_bits.shape[1] != b_bits.shape[1]:
        return None
    a_u8 = np.ascontiguousarray(a_bits != 0, dtype=np.uint8)
    b_u8 = np.ascontiguousarray(b_bits != 0, dtype=np.uint8)
    n_a, n_bits = a_u8.shape
    n_b = b_u8.shape[0]
    out = np.empty((n_a, n_b), dtype=np.float64)
    if n_a == 0 or n_b == 0:
        return out
    rc = int(
        lib.ds_tanimoto_kernel(
            a_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_a,
            b_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_b,
            n_bits,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    )
    return out if rc == 0 else None


def voxel_burial_counts(
    atoms_xyz: np.ndarray, query_xyz: np.ndarray, radius: float
) -> np.ndarray | None:
    lib, _, _ = _get_lib()
    if lib is None:
        return None
    atoms = np.ascontiguousarray(atoms_xyz, dtype=np.float64)
    queries = np.ascontiguousarray(query_xyz, dtype=np.float64)
    if atoms.ndim != 2 or atoms.shape[1] != 3 or queries.ndim != 2 or queries.shape[1] != 3:
        return None
    n_atoms = atoms.shape[0]
    n_queries = queries.shape[0]
    out = np.empty(n_queries, dtype=np.uint32)
    if n_queries == 0:
        return out
    rc = int(
        lib.ds_voxel_burial_counts(
            atoms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if n_atoms > 0 else None,
            n_atoms,
            queries.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_queries,
            float(radius),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        )
    )
    return out if rc == 0 else None
