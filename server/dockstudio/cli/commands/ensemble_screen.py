"""CLI handler for ``dockstudio ensemble-screen`` (Multi-Conformation Ensemble HTVS)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from rich.table import Table
from rich.text import Text

from ...config import get_settings
from ...core.active_learning import DEFAULT_ACQUISITION, DEFAULT_SURROGATE, DEFAULT_TARGET
from ...core.ensemble_screen import DEFAULT_TEMPERATURE_K, run_ensemble_screen
from ...prep.receptor import DEFAULT_WATER_MAX_BFACTOR, DEFAULT_WATER_MIN_HBONDS
from ..ui import COLOR_SUCCESS, console, make_header, make_pane
from .screen import parse_box_coords, resolve_physiological_ph


def _parse_receptor_specs(specs: list[str]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for raw in specs:
        if "=" not in raw:
            raise ValueError(f"--receptor 需要 LABEL=PATH 格式，收到 {raw!r}")
        label, path_str = raw.split("=", 1)
        lbl = label.strip()
        p_str = path_str.strip()
        if not lbl or not p_str:
            raise ValueError(f"--receptor LABEL 与 PATH 均不能为空，收到 {raw!r}")
        out.append((lbl, Path(p_str).expanduser().resolve()))
    return out


def _parse_weights(raw: str | None) -> list[float] | None:
    if not raw or not raw.strip():
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return [float(p) for p in parts]


def _render_ensemble_rich(manifest: dict[str, Any]) -> None:
    console.print(make_header())
    meta = Text()
    meta.append(f"输出目录: {manifest['out_dir']}\n", style="#CCCCCC")
    meta.append(
        f"模式: {manifest['mode']} · 引擎: {manifest['engine']} · 构象数: {manifest['n_conformations']} · "
        f"温度: {manifest['temperature_k']:.2f} K · 保留水: {manifest['keep_waters']}\n",
        style="#93A5FF",
    )
    meta.append(
        f"融合分子数: {manifest['n_fused_ligands']} · 选择性分布: {manifest['selectivity_counts']}\n",
        style=f"bold {COLOR_SUCCESS}",
    )
    console.print(make_pane("多构象系综筛选 (Boltzmann Ensemble HTVS)", meta))

    ctable = Table(box=None, show_header=True, header_style="bold #FFFFFF", expand=True)
    ctable.add_column("构象标签", width=18, style="bold #D77757")
    ctable.add_column("权重", justify="right", width=8)
    ctable.add_column("对齐模式", width=20)
    ctable.add_column("Cα RMSD", justify="right", width=10)
    ctable.add_column("保留水", justify="right", width=8)
    ctable.add_column("打分分子数", justify="right", width=12)
    ctable.add_column("耗时(s)", justify="right", width=10)
    for c in manifest.get("conformations") or []:
        rmsd = c.get("ca_rmsd_a")
        ctable.add_row(
            str(c["label"]),
            f"{c['weight']:.3f}",
            str(c["alignment_mode"]),
            f"{rmsd:.3f}Å" if isinstance(rmsd, (int, float)) else "—",
            str(c.get("n_kept_waters", 0)),
            str(c.get("n_scored_ligands", 0)),
            f"{c.get('elapsed_sec', 0):.1f}",
        )
    console.print(make_pane("各构象对齐与执行统计", ctable))

    top = manifest.get("top_candidates_preview") or []
    if top:
        ttable = Table(box=None, show_header=True, header_style="bold #FFFFFF", expand=True)
        ttable.add_column("Rank", width=7, style="bold #D77757")
        ttable.add_column("名称", width=20)
        ttable.add_column("ΔG_Boltz", justify="right", width=12)
        ttable.add_column("Best ΔG", justify="right", width=12)
        ttable.add_column("最优构象", width=16)
        ttable.add_column("选择性分类", width=22)
        for item in top:
            ttable.add_row(
                f"#{item['rank']}",
                str(item["ligand_name"])[:19],
                f"{item['boltzmann_dg_kcal_mol']:.3f}",
                f"{item['best_dg_kcal_mol']:.3f}",
                str(item["best_conformation"]),
                str(item["selectivity_class"]),
            )
        console.print(make_pane(f"系综 Boltzmann 融合 Top-{len(top)}", ttable))


def run_ensemble_screen_cli(
    *,
    receptor_specs: list[str],
    library_path: Path,
    box_center_str: str | None,
    box_size_str: str = "22.5,22.5,22.5",
    out_dir: Path | None = None,
    mode: str = "screen",
    weights_str: str | None = None,
    temperature_k: float = DEFAULT_TEMPERATURE_K,
    align_receptors: bool = True,
    keep_waters: str = "none",
    keep_metals: str = "none",
    water_max_bfactor: float = DEFAULT_WATER_MAX_BFACTOR,
    water_min_hbonds: int = DEFAULT_WATER_MIN_HBONDS,
    engine_name: str = "vina",
    seed: int | None = None,
    cpu: int = 4,
    cpu_per_job: int = 2,
    prep_workers: int = 1,
    tcm_mode: bool = True,
    tiered: bool = False,
    no_ph_correction: bool = False,
    posecheck_gate: str = "warn",
    resume: bool = False,
    init_batch_size: int = 20,
    batch_per_round: int = 20,
    max_rounds: int = 3,
    acquisition: str = DEFAULT_ACQUISITION,
    target: str = DEFAULT_TARGET,
    surrogate_model: str = DEFAULT_SURROGATE,
    kappa: float = 1.5,
    plateau_patience: int = 2,
    json_output: bool = False,
) -> int:
    """Execute ``dockstudio ensemble-screen``."""
    settings = get_settings()
    try:
        receptors = _parse_receptor_specs(receptor_specs)
        weights = _parse_weights(weights_str)
        box = parse_box_coords(box_center_str, box_size_str)
        lib_p = Path(library_path).expanduser().resolve()
        if not lib_p.is_file():
            raise FileNotFoundError(f"配体库文件不存在: {lib_p}")
        dest = (
            Path(out_dir).expanduser().resolve()
            if out_dir
            else (settings.data_dir / "screens" / f"ensemble_{int(time.time())}")
        )
        ph = resolve_physiological_ph(7.4, no_ph_correction)
        manifest = run_ensemble_screen(
            receptors=receptors,
            library_path=lib_p,
            ref_box=box,
            out_dir=dest,
            mode=mode,
            weights=weights,
            temperature_k=temperature_k,
            align_receptors=align_receptors,
            keep_waters=keep_waters,
            keep_metals=keep_metals,
            water_max_bfactor=water_max_bfactor,
            water_min_hbonds=water_min_hbonds,
            engine=engine_name,
            seed=seed,
            tcm_mode=tcm_mode,
            tiered=tiered,
            cpu=cpu,
            cpu_per_job=cpu_per_job,
            prep_workers=prep_workers,
            physiological_ph=ph,
            posecheck_gate=posecheck_gate,
            resume=resume,
            init_batch_size=init_batch_size,
            batch_per_round=batch_per_round,
            max_rounds=max_rounds,
            acquisition=acquisition,
            target=target,
            surrogate_model=surrogate_model,
            kappa=kappa,
            plateau_patience=plateau_patience,
        )
    except (FileNotFoundError, ValueError) as exc:
        if json_output:
            print(json.dumps({"ok": False, "exit_code": 2, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"ensemble-screen 参数错误: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        if json_output:
            print(json.dumps({"ok": False, "exit_code": 1, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"ensemble-screen 运行失败: {exc}", file=sys.stderr)
        return 1

    payload = {"ok": True, "exit_code": 0, **manifest}
    if json_output:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _render_ensemble_rich(manifest)
    return 0
