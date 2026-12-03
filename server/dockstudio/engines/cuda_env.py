"""CUDA runtime environment helpers (P2-14): GPU pinning and pip-wheel library discovery.

Two multi-tenant lessons from the MKK4 deployment are encoded here instead of
living in a hand-written ``gnina.wrapper.sh``:

* **GPU pinning** - ``--gpu-id`` is validated and written to
  ``CUDA_VISIBLE_DEVICES`` for the whole process, so every GPU engine child
  (Uni-Dock / GNINA / Boltz) inherits the same single-card view.  Nothing here
  *forces* a card: the caller decides; ``doctor`` reports when no pinning exists.
* **cuDNN / cuBLAS / NVRTC discovery** - the pip ``nvidia-*-cu12`` wheels put their
  shared objects under ``site-packages/nvidia/<pkg>/lib``.  GNINA fails to start
  unless those directories are on ``LD_LIBRARY_PATH``; they are discovered here
  and merged in (existing entries stay first, nothing is duplicated).
"""

from __future__ import annotations

import os
import re
import site
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

#: ``nvidia/<package>/lib`` sub-packages GNINA / Uni-Dock may need at run time.
NVIDIA_LIB_PACKAGES: tuple[str, ...] = ("cudnn", "cublas", "cuda_nvrtc", "cuda_runtime")

_GPU_ID_RE = re.compile(r"^\d+(,\d+)*$")


def parse_gpu_id(value: str | int | None) -> str | None:
    """Validate a ``--gpu-id`` value; ``None``/empty means "do not pin".

    Accepts ``"0"`` or a comma list (``"0,1"``).  Anything else (``"all"``,
    ``"-1"``, ``"0;1"``, ``"GPU-xxxx"``) is a configuration error rather than a
    silent pass-through into ``CUDA_VISIBLE_DEVICES``.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if not _GPU_ID_RE.match(text):
        raise ValueError(
            f"gpu_id must be a device index or comma list like '0' / '0,1', got {value!r}"
        )
    ids = text.split(",")
    if len(set(ids)) != len(ids):
        raise ValueError(f"gpu_id lists a device twice: {value!r}")
    return text


def apply_gpu_id(
    value: str | int | None,
    environ: dict[str, str] | None = None,
) -> str | None:
    """Pin ``CUDA_VISIBLE_DEVICES`` to ``value`` and return the applied string."""
    gpu = parse_gpu_id(value)
    if gpu is None:
        return None
    target = os.environ if environ is None else environ
    target["CUDA_VISIBLE_DEVICES"] = gpu
    return gpu


def _candidate_site_dirs(prefixes: Iterable[str | Path] | None) -> list[Path]:
    dirs: list[Path] = []
    if prefixes is not None:
        for prefix in prefixes:
            p = Path(prefix)
            dirs.append(p)
            dirs.extend(sorted(p.glob("lib/python*/site-packages")))
        return dirs
    try:
        dirs.extend(Path(p) for p in site.getsitepackages())
    except Exception:  # pragma: no cover - exotic interpreters
        pass
    try:
        dirs.append(Path(site.getusersitepackages()))
    except Exception:  # pragma: no cover
        pass
    for entry in sys.path:
        if entry.endswith("site-packages"):
            dirs.append(Path(entry))
    return dirs


def discover_nvidia_lib_dirs(prefixes: Iterable[str | Path] | None = None) -> list[Path]:
    """Existing ``site-packages/nvidia/{cudnn,cublas,cuda_nvrtc,cuda_runtime}/lib`` dirs.

    ``prefixes`` (tests / explicit env roots) may be either a ``site-packages``
    directory or an environment prefix; ``None`` scans the running interpreter.
    Result order is deterministic and de-duplicated.
    """
    found: list[Path] = []
    seen: set[str] = set()
    for site_dir in _candidate_site_dirs(prefixes):
        for pkg in NVIDIA_LIB_PACKAGES:
            lib = site_dir / "nvidia" / pkg / "lib"
            key = str(lib)
            if key not in seen and lib.is_dir():
                seen.add(key)
                found.append(lib)
    return found


def build_ld_library_path(
    existing: str | None,
    extra_dirs: Iterable[str | Path],
) -> str:
    """Merge ``extra_dirs`` after ``existing`` entries, without duplicates."""
    parts = [p for p in (existing or "").split(os.pathsep) if p]
    for directory in extra_dirs:
        text = str(directory)
        if text and text not in parts:
            parts.append(text)
    return os.pathsep.join(parts)


def gpu_engine_env(
    base: Mapping[str, str] | None = None,
    prefixes: Iterable[str | Path] | None = None,
) -> dict[str, str] | None:
    """Full child environment with the pip CUDA libraries on ``LD_LIBRARY_PATH``.

    Returns ``None`` when nothing needs adding, so engines keep inheriting the
    parent environment unchanged (``subprocess`` replaces, not merges, a dict).
    """
    dirs = discover_nvidia_lib_dirs(prefixes)
    if not dirs:
        return None
    env = dict(os.environ if base is None else base)
    merged = build_ld_library_path(env.get("LD_LIBRARY_PATH"), dirs)
    if merged == env.get("LD_LIBRARY_PATH", ""):
        return None
    env["LD_LIBRARY_PATH"] = merged
    return env
