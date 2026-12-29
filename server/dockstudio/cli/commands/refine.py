"""CLI handler for ``dockstudio refine`` (Physics-AI 3D orthogonal consensus & pocket relaxation)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from rich.table import Table
from rich.text import Text

from ...analysis.orthogonal_refine import refine_screening_run
from ..ui import COLOR_ERROR, COLOR_SUCCESS, COLOR_WARNING, console, make_header, make_pane


def _render_refine_rich(summary: dict[str, Any]) -> None:
    console.print(make_header())
    meta = Text()
    meta.append(f"目标路径: {summary['target_path']}\n", style="#CCCCCC")
    meta.append(f"输出目录: {summary['out_dir']}\n", style="#CCCCCC")
    meta.append(
        f"受体文件: {summary['receptor_used']} · 评估候选数: {summary['n_candidates_evaluated']}\n",
        style="#93A5FF",
    )
    console.print(make_pane("科研级后处理与正交精修 (Refine)", meta))

    orth = summary.get("orthogonal_3d") or {}
    if orth.get("enabled"):
        recs = orth.get("records") or []
        otable = Table(box=None, show_header=True, header_style="bold #FFFFFF", expand=True)
        otable.add_column("Ligand_ID", width=14, style="bold #D77757")
        otable.add_column("名称", width=18)
        otable.add_column("对齐模式 (Cα)", width=18)
        otable.add_column("原位 RMSD (Å)", justify="right", width=14)
        otable.add_column("叠合 RMSD (Å)", justify="right", width=14)
        otable.add_column("质心偏移 (Å)", justify="right", width=13)
        otable.add_column("正交一致性结论", width=24)
        for r in recs:
            st = r["consensus_status"]
            col = (
                COLOR_SUCCESS
                if st == "HIGH_CONSENSUS"
                else (COLOR_WARNING if st == "MODERATE_POCKET_AGREEMENT" else COLOR_ERROR)
            )
            inp = r.get("consensus_inplace_rmsd_a")
            sup = r.get("consensus_superposed_rmsd_a")
            csh = r.get("centroid_shift_a")
            otable.add_row(
                r["ligand_id"],
                str(r["ligand_name"])[:17],
                f"{r['alignment_mode']} ({r['matched_ca_count']})",
                f"{inp:.2f}" if isinstance(inp, float) else "—",
                f"{sup:.2f}" if isinstance(sup, float) else "—",
                f"{csh:.2f}" if isinstance(csh, float) else "—",
                f"[{col}]{st}[/{col}]",
            )
        console.print(
            make_pane(
                f"物理-AI 三维正交构象一致性 ({len(recs)} 条, 高共识 {orth['high_consensus_count']} 条)",
                otable,
                subtitle=str(orth.get("csv_path") or ""),
            )
        )

    rel = summary.get("pocket_relaxation") or {}
    if rel.get("enabled"):
        recs = rel.get("records") or []
        rtable = Table(box=None, show_header=True, header_style="bold #FFFFFF", expand=True)
        rtable.add_column("Ligand_ID", width=14, style="bold #D77757")
        rtable.add_column("引擎/力场", width=24)
        rtable.add_column("重原子位移(Å)", justify="right", width=13)
        rtable.add_column("碰撞 前→后", justify="center", width=12)
        rtable.add_column("最近接触 前→后(Å)", justify="center", width=18)
        rtable.add_column("张力能 前→后", justify="center", width=16)
        rtable.add_column("氢键 前→后", justify="center", width=12)
        for r in recs:
            mc_b = r.get("min_contact_before_a")
            mc_a = r.get("min_contact_after_a")
            hb_b = r.get("hbonds_before")
            hb_a = r.get("hbonds_after")
            rtable.add_row(
                r["ligand_id"],
                f"{r['backend_method']} ({r['force_field']})",
                f"{r['relax_heavy_rmsd_a']:.2f}",
                f"{r['clash_count_before']} → {r['clash_count_after']}",
                (
                    f"{mc_b:.2f} → {mc_a:.2f}"
                    if isinstance(mc_b, float) and isinstance(mc_a, float)
                    else "—"
                ),
                f"{r['strain_before_kcal_mol']:.1f} → {r['strain_after_kcal_mol']:.1f}",
                f"{hb_b if hb_b is not None else '—'} → {hb_a if hb_a is not None else '—'}",
            )
        console.print(
            make_pane(
                f"口袋约束短程力场弛豫 ({len(recs)} 条, 消除碰撞 {rel['clashes_relieved_total']} 处)",
                rtable,
                subtitle=str(rel.get("csv_path") or ""),
            )
        )


def run_refine(
    target_path: Path,
    *,
    out_dir: Path | None = None,
    receptor_path: Path | None = None,
    boltz_dir: Path | None = None,
    top_n: int = 10,
    enable_relax: bool = True,
    backend: str = "auto",
    max_steps: int = 150,
    restraint_k: float = 2.0,
    pocket_shell_a: float = 8.0,
    rescore_vina: bool = False,
    json_output: bool = False,
) -> int:
    """Execute ``dockstudio refine``."""
    try:
        summary = refine_screening_run(
            target_path,
            out_dir=out_dir,
            receptor_path=receptor_path,
            boltz_dir=boltz_dir,
            top_n=top_n,
            enable_relax=enable_relax,
            backend=backend,
            max_steps=max_steps,
            restraint_k=restraint_k,
            pocket_shell_a=pocket_shell_a,
            rescore_vina=rescore_vina,
        )
    except (FileNotFoundError, ValueError) as exc:
        if json_output:
            print(json.dumps({"ok": False, "exit_code": 2, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"refine 参数错误: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        if json_output:
            print(json.dumps({"ok": False, "exit_code": 1, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"refine 运行失败: {exc}", file=sys.stderr)
        return 1

    payload = {"ok": True, "exit_code": 0, **summary}
    if json_output:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _render_refine_rich(summary)
    return 0
