"""Environment & GPU isolation diagnostics (`dockstudio doctor`, P2-14)."""

from __future__ import annotations

import importlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from ...accel import accel_status
from ...analysis.report import find_3dmol_bundle
from ...engines import available_engines
from ...engines.cuda_env import discover_nvidia_lib_dirs
from ..ui import console, make_pane

_CORE_PACKAGES: tuple[tuple[str, str], ...] = (
    ("rdkit", "RDKit"),
    ("meeko", "Meeko"),
    ("openbabel", "OpenBabel"),
    ("plip", "PLIP"),
    ("posebusters", "PoseBusters"),
    ("openmm", "OpenMM"),
    ("prolif", "ProLIF"),
)


def _probe_nvidia_smi() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False, "gpus": [], "error": "nvidia-smi not found"}
    try:
        proc = subprocess.run(
            [exe, "-L"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "gpus": [], "error": str(exc)}
    gpus = [
        line.strip() for line in (proc.stdout or "").splitlines() if line.strip().startswith("GPU")
    ]
    return {
        "available": proc.returncode == 0 and bool(gpus),
        "gpus": gpus,
        "error": (proc.stderr or "").strip() if proc.returncode != 0 else "",
    }


def _find_3dmol_bundle() -> Path | None:
    return find_3dmol_bundle()


def collect_doctor_checks() -> dict[str, Any]:
    """Collect read-only environment, GPU isolation, and engine checks."""
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    nvidia_smi = _probe_nvidia_smi()
    nvidia_libs = [str(p) for p in discover_nvidia_lib_dirs()]

    engines_info: list[dict[str, Any]] = []
    for eng in available_engines():
        ok, reason = eng.is_available()
        engines_info.append(
            {
                "name": eng.manifest.name,
                "version": eng.manifest.version,
                "available": ok,
                "requires_gpu": eng.manifest.requires_gpu,
                "supports_flex_residues": eng.manifest.supports_flex_residues,
                "reason": reason or "",
            }
        )

    packages_info: list[dict[str, Any]] = []
    for mod_name, label in _CORE_PACKAGES:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            packages_info.append(
                {"name": label, "module": mod_name, "available": True, "version": str(ver)}
            )
        except Exception as exc:
            packages_info.append(
                {
                    "name": label,
                    "module": mod_name,
                    "available": False,
                    "version": "",
                    "error": str(exc),
                }
            )

    bundle_3dmol = _find_3dmol_bundle()
    pymol_ok = shutil.which("pymol") is not None
    if not pymol_ok:
        try:
            importlib.import_module("pymol")
            pymol_ok = True
        except Exception:
            pymol_ok = False

    vina_ok = any(e["name"] == "vina" and e["available"] for e in engines_info)
    rdkit_ok = any(p["module"] == "rdkit" and p["available"] for p in packages_info)

    gpu_isolated = bool(cuda_visible is not None and cuda_visible.strip() != "")
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpu_isolation": {
            "cuda_visible_devices": cuda_visible,
            "pinned": gpu_isolated,
            "nvidia_smi": nvidia_smi,
            "nvidia_lib_dirs": nvidia_libs,
        },
        "engines": engines_info,
        "packages": packages_info,
        "viewer_assets": {
            "offline_3dmol_js": str(bundle_3dmol) if bundle_3dmol else None,
            "pymol_available": pymol_ok,
        },
        "accelerator": accel_status(),
        "healthy": bool(vina_ok and rdkit_ok),
    }


def run_doctor(*, json_output: bool = False) -> int:
    """Print environment/GPU/engine diagnostics (`dockstudio doctor`)."""
    report = collect_doctor_checks()
    if json_output:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["healthy"] else 1

    from rich.text import Text

    lines = Text()
    gpu = report["gpu_isolation"]
    pin_str = (
        f"CUDA_VISIBLE_DEVICES={gpu['cuda_visible_devices']} (已隔离)"
        if gpu["pinned"]
        else "未设置 CUDA_VISIBLE_DEVICES（多租户服务器建议传入 --gpu-id 0）"
    )
    lines.append(f"• 平台 / Python: {report['platform']} · {report['python']}\n", style="#FFFFFF")
    lines.append(f"• GPU 隔离: {pin_str}\n", style="#4EBA65" if gpu["pinned"] else "#FFC107")
    lines.append(
        f"• NVIDIA GPUs: {len(gpu['nvidia_smi']['gpus'])} visible · "
        f"pip CUDA libs: {len(gpu['nvidia_lib_dirs'])} dirs\n",
        style="#B1B9F9",
    )
    lines.append("\n[计算引擎]\n", style="bold #D77757")
    for eng in report["engines"]:
        badge = "✓" if eng["available"] else "✗"
        detail = eng["version"] or eng["reason"]
        lines.append(
            f"  {badge} {eng['name']:10s} {detail}\n",
            style="#4EBA65" if eng["available"] else "#999999",
        )
    lines.append("\n[科学包与可视化依赖]\n", style="bold #D77757")
    for pkg in report["packages"]:
        badge = "✓" if pkg["available"] else "✗"
        lines.append(
            f"  {badge} {pkg['name']:12s} {pkg['version'] or 'missing'}\n",
            style="#4EBA65" if pkg["available"] else "#999999",
        )
    assets = report["viewer_assets"]
    lines.append(
        f"  {'✓' if assets['offline_3dmol_js'] else '✗'} 3Dmol-min.js {assets['offline_3dmol_js'] or 'not found (CDN fallback)'}\n",
        style="#4EBA65" if assets["offline_3dmol_js"] else "#FFC107",
    )
    lines.append(
        f"  {'✓' if assets['pymol_available'] else '✗'} PyMOL        {'available' if assets['pymol_available'] else 'not found'}\n",
        style="#4EBA65" if assets["pymol_available"] else "#999999",
    )
    console.print(make_pane("DockStudio 环境与算力自检 (doctor)", lines))
    return 0 if report["healthy"] else 1
