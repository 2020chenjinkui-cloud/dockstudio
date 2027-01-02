"""CLI handler for ``dockstudio al-screen`` (Surrogate-Guided Active Learning Screening)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from rich.table import Table
from rich.text import Text

from ...config import get_settings
from ...core.active_learning import (
    DEFAULT_ACQUISITION,
    DEFAULT_SURROGATE,
    DEFAULT_TARGET,
    run_active_learning_screen,
)
from ..ui import COLOR_SUCCESS, console, make_header, make_pane
from .screen import _resolve_receptor_files, parse_box_coords, resolve_physiological_ph


def _render_al_rich(manifest: dict[str, Any]) -> None:
    console.print(make_header())
    b = manifest["budget"]
    meta = Text()
    meta.append(f"输出目录: {manifest['out_dir']}\n", style="#CCCCCC")
    meta.append(
        f"引擎: {manifest['engine']} · 代理: {manifest.get('surrogate', {}).get('model', 'auto')} · "
        f"优化目标: {manifest.get('target', 'affinity').upper()} · "
        f"采集函数: {manifest['acquisition'].upper()} (κ={manifest['kappa']}) · 随机种子: {manifest['seed']}\n",
        style="#93A5FF",
    )
    lazy_tag = ""
    if b.get("lazy_3d_prep"):
        lazy_tag = f" · 惰性 3D 准备 {b.get('n_3d_prepared', '?')} (省 {b.get('prep_3d_saved_percent', 0):.1f}%)"
    meta.append(
        f"算力审计: 全库池 {b['n_docking_pool']} 分子 → 实际对接 {b['n_actually_docked']} 分子 "
        f"(节省 {b['compute_saved_percent']:.1f}% 对接算力){lazy_tag} · 漏斗守恒={b['funnel_is_conserved']}\n",
        style=f"bold {COLOR_SUCCESS}",
    )
    console.print(make_pane("主动学习代理虚拟筛选 (Active Learning HTVS)", meta))

    rtable = Table(box=None, show_header=True, header_style="bold #FFFFFF", expand=True)
    rtable.add_column("Round", width=7, style="bold #D77757")
    rtable.add_column("采样策略", width=24)
    rtable.add_column("本轮对接", justify="right", width=10)
    rtable.add_column("累计比例", justify="right", width=10)
    rtable.add_column("当前最优 ΔG", justify="right", width=14)
    rtable.add_column("Top10 均值 ΔG", justify="right", width=14)
    rtable.add_column("前瞻 RMSE", justify="right", width=12)
    rtable.add_column("Spearman ρ", justify="right", width=12)
    for r in manifest.get("rounds") or []:
        best_a = r.get("best_affinity_so_far_kcal_mol")
        t10_a = r.get("top10_mean_affinity_kcal_mol")
        rmse = r.get("prospective_rmse_kcal_mol")
        rho = r.get("prospective_spearman_rho")
        rtable.add_row(
            f"R{r['round']}",
            r["selection_strategy"],
            f"{r['batch_valid_scores']}/{r['batch_selected']}",
            f"{r['cumulative_fraction'] * 100:.1f}%",
            f"{best_a:.2f}" if isinstance(best_a, float) else "—",
            f"{t10_a:.2f}" if isinstance(t10_a, float) else "—",
            f"{rmse:.3f}" if isinstance(rmse, float) else "—",
            f"{rho:.3f}" if isinstance(rho, float) else "—",
        )
    console.print(make_pane("逐轮主动学习富集轨迹", rtable))

    top = manifest.get("top_candidates_preview") or []
    if top:
        ttable = Table(box=None, show_header=True, header_style="bold #FFFFFF", expand=True)
        ttable.add_column("Rank", width=7, style="bold #D77757")
        ttable.add_column("Ligand_ID", width=14)
        ttable.add_column("名称", width=20)
        ttable.add_column("捕获轮次", justify="center", width=10)
        ttable.add_column("ΔG (kcal/mol)", justify="right", width=14)
        ttable.add_column("SILE", justify="right", width=10)
        ttable.add_column("ECR", justify="right", width=10)
        for c in top:
            ttable.add_row(
                f"#{c['rank']}",
                str(c["ligand_id"]),
                str(c["ligand_name"])[:19],
                f"R{c['docked_round']}",
                f"{c['affinity_kcal_mol']:.3f}",
                f"{c['sile']:.3f}",
                f"{c['ecr_score']:.4f}",
            )
        console.print(make_pane(f"主动学习捕获 Top-{len(top)} 命中分子", ttable))


def run_al_screen_cli(
    *,
    receptor_path: Path,
    library_path: Path,
    box_center_str: str | None,
    box_size_str: str = "22.5,22.5,22.5",
    out_dir: Path | None = None,
    engine_name: str = "vina",
    init_batch_size: int = 20,
    batch_per_round: int = 20,
    max_rounds: int = 3,
    acquisition: str = DEFAULT_ACQUISITION,
    target: str = DEFAULT_TARGET,
    surrogate_model: str = DEFAULT_SURROGATE,
    kappa: float = 1.5,
    seed: int | None = None,
    tcm_mode: bool = True,
    tiered_per_round: bool = False,
    cpu: int = 4,
    cpu_per_job: int = 2,
    prep_workers: int = 1,
    no_ph_correction: bool = False,
    posecheck_gate: str = "error",
    plateau_patience: int = 2,
    resume: bool = False,
    json_output: bool = False,
) -> int:
    """Execute ``dockstudio al-screen``."""
    settings = get_settings()
    try:
        rec_p = Path(receptor_path).expanduser().resolve()
        lib_p = Path(library_path).expanduser().resolve()
        if not rec_p.is_file():
            raise FileNotFoundError(f"受体文件不存在: {rec_p}")
        if not lib_p.is_file():
            raise FileNotFoundError(f"配体库文件不存在: {lib_p}")
        box = parse_box_coords(box_center_str, box_size_str)
        rec_pdbqt, rec_pdb, rec_id, _ = _resolve_receptor_files(rec_p, settings)
        dest = (
            Path(out_dir).expanduser().resolve()
            if out_dir
            else (settings.data_dir / "screens" / f"al_screen_{int(time.time())}")
        )
        ph = resolve_physiological_ph(7.4, no_ph_correction)
        manifest = run_active_learning_screen(
            receptor_pdbqt=rec_pdbqt,
            protein_pdb=rec_pdb,
            receptor_id=rec_id,
            library_path=lib_p,
            box=box,
            out_dir=dest,
            engine=engine_name,
            init_batch_size=init_batch_size,
            batch_per_round=batch_per_round,
            max_rounds=max_rounds,
            acquisition=acquisition,
            target=target,
            surrogate_model=surrogate_model,
            kappa=kappa,
            seed=seed,
            tcm_mode=tcm_mode,
            tiered_per_round=tiered_per_round,
            cpu=cpu,
            cpu_per_job=cpu_per_job,
            prep_workers=prep_workers,
            physiological_ph=ph,
            posecheck_gate=posecheck_gate,
            plateau_patience=plateau_patience,
            resume=resume,
        )
    except (FileNotFoundError, ValueError) as exc:
        if json_output:
            print(json.dumps({"ok": False, "exit_code": 2, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"al-screen 参数错误: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        if json_output:
            print(json.dumps({"ok": False, "exit_code": 1, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"al-screen 运行失败: {exc}", file=sys.stderr)
        return 1

    payload = {"ok": True, "exit_code": 0, **manifest}
    if json_output:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _render_al_rich(manifest)
    return 0
