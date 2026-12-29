"""High-Throughput Virtual Screening command for DockStudio CLI (/screen).

Provides:
- 5-Step interactive wizard with Claude Code Open-ClaudeCode design
- Dual-mode execution (Interactive Terminal Wizard & Non-Interactive / Headless CLI)
- Multi-tier live Rich progress display (ScreenProgressManager)
- Multi-dimensional consensus leaderboard (render_screening_leaderboard)
- TCM dual-track deglycosylation and side-by-side aglycone comparison
- Key residue pharmacophore anchoring
- Full delivery package assembly for /verify T1~T5 compliance
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing_extensions import Self

import click
from prompt_toolkit import prompt
from prompt_toolkit.formatted_text import HTML
from rich.box import ROUNDED
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

from ... import models as models_mod
from ...analysis.pockets import detect_pockets
from ...analysis.scoring_rigor import STRAIN_MODES, parse_ecr_weights
from ...config import get_settings
from ...core.orchestrator import PrepareRegistry
from ...core.pose_archive import (
    DEFAULT_SCRATCH_POLICY,
    SCRATCH_POLICIES,
    resolve_scratch_policy,
)
from ...core.screen_runner import ScreeningProgressEvent, ScreeningRunner
from ...engines import available_engines, get_engine
from ...engines.cuda_env import apply_gpu_id, parse_gpu_id
from ...logging import get_logger
from ...models import (
    ANCHOR_MODES,
    ANCHOR_TYPED_KINDS,
    ECR_PROFILE_DEFAULT,
    ECR_PROFILE_NATURAL_PRODUCT,
    ECR_PROFILES,
    STRAIN_CHEMOTYPES,
    STRAIN_SOLVENT_MODES,
    STRAIN_SOLVENT_OBC2,
    TCM_TRACK_DUAL,
    TCM_TRACK_MODES,
    Box,
    DockParams,
    ScreeningCandidateRow,
    ScreeningConfig,
    format_anchor_motif_group,
    parse_anchor_motifs,
    parse_flex_residues,
    parse_typed_anchors,
)
from ...prep.library import DEFAULT_PHYSIOLOGICAL_PH, prepare_library
from ...prep.receptor import prepare_receptor
from ...seeds import generate_seed, generate_seeds, parse_seeds_spec
from ..ui import confirm as _ui_confirm
from ..ui import (
    console,
    make_header,
    make_pane,
)
from ..ui import prompt_path as _ui_prompt_path
from ..ui import select_one as _ui_select_one

_DEMO_LIBRARY_SMI = """\
O=C(O)[C@@H]1O[C@@H](Oc2cc3oc(-c4ccccc4)cc(=O)c3c(O)c2O)[C@H](O)[C@@H](O)[C@H]1O Baicalin
O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12 Quercetin
O=C(/C=C/c1ccc(O)c(OC)c1)CC(=O)/C=C/c1ccc(O)c(OC)c1 Curcumin
CC(C)Cc1ccc(cc1)C(C)C(=O)O Ibuprofen
CC(=O)Oc1ccccc1C(=O)O Aspirin
"""

log = get_logger("cli.screen")


# ---------------------------------------------------------------------------
# Cross-Platform Safe Input Handlers (supporting both TTY and CliRunner)
# ---------------------------------------------------------------------------


def select_one(
    title: str,
    choices: Any,
    default: int = 0,
) -> int:
    """Selects one option; delegates to interactive UI when TTY or uses stream input in tests."""
    if sys.stdin.isatty():
        try:
            return _ui_select_one(title, choices, default=default)
        except Exception:
            pass

    options: list[str] = [(c[0] if isinstance(c, tuple) else str(c)) for c in choices]
    content = Text()
    for idx, label in enumerate(options):
        is_default = idx == default
        marker = "❯" if is_default else " "
        idx_str = f"[{idx + 1}]"
        if is_default:
            content.append(f" {marker} {idx_str:4s} {label}\n", style="bold #D77757")
        else:
            content.append(f"   {idx_str:4s} {label}\n", style="#CCCCCC")
    console.print(make_pane(title, content, subtitle=f"默认: [{default + 1}]"))

    while True:
        try:
            choice_str = input(f"请选择 [1-{len(options)}] (回车默认={default + 1}): ").strip()
        except (EOFError, OSError):
            return default
        except KeyboardInterrupt:
            raise
        if not choice_str:
            return default
        try:
            num = int(choice_str)
            if 1 <= num <= len(options):
                return num - 1
            console.print(f"[#FF6B80]输入超出范围，请输入 1 到 {len(options)}[/]")
        except ValueError:
            console.print(f"[#FF6B80]无效输入 '{choice_str}'，请输入数字[/]")


def prompt_path(
    message: str = "请输入文件路径",
    default: str = "",
    must_exist: bool = True,
) -> Path:
    """Prompts user for path; uses interactive UI when TTY or input() in tests."""
    if sys.stdin.isatty():
        try:
            return _ui_prompt_path(message=message, default=default, must_exist=must_exist)
        except Exception:
            pass

    while True:
        try:
            val = input(f"{message} [{default}]: ").strip()
        except (EOFError, OSError):
            if default:
                val = default
            else:
                raise
        except KeyboardInterrupt:
            raise
        if not val:
            if default:
                val = default
            else:
                continue
        p = Path(val).expanduser().resolve()
        if must_exist and not p.exists():
            console.print(f"[#FF6B80]文件不存在: {p}，请重新输入[/]")
            continue
        return p


def confirm(message: str, default: bool = True) -> bool:
    """Prompts for Y/n confirmation; safe across both TTY and test streams."""
    if sys.stdin.isatty():
        try:
            return _ui_confirm(message, default=default)
        except Exception:
            pass

    suffix = "[Y/n]" if default else "[y/N]"
    try:
        ans = input(f"{message} {suffix}: ").strip().lower()
        if not ans:
            return default
        return ans in ("y", "yes", "true", "1")
    except (EOFError, OSError):
        return default
    except KeyboardInterrupt:
        raise


def _prompt_text(message: str, default: str = "") -> str:
    """Prompts for a string input with default value."""
    if sys.stdin.isatty():
        try:
            return prompt(HTML(f"<ansicyan>{message}:</ansicyan> "), default=default).strip()
        except (KeyboardInterrupt, EOFError):
            raise
        except Exception:
            pass
    try:
        val = input(f"{message} [{default}]: ").strip()
        return val if val else default
    except (EOFError, OSError):
        return default
    except KeyboardInterrupt:
        raise


def _select_docking_params(settings: Any) -> tuple[str, str, DockParams]:
    """Select engine and parameters (for backward compatibility and test monkeypatching)."""
    return (
        "vina",
        "vina",
        DockParams(exhaustiveness=8, num_modes=9, cpu=2, seed=generate_seed(), scoring="vina"),
    )


# ---------------------------------------------------------------------------
# Stepper & Header Visuals
# ---------------------------------------------------------------------------


def _render_screen_stepper(step: int, total_steps: int = 5, step_title: str = "") -> Any:
    """Renders a Claude Code style linear wizard stepper for /screen."""
    steps = [
        ("1", "受体定盒"),
        ("2", "中药双态"),
        ("3", "药效锚定"),
        ("4", "三级漏斗"),
        ("5", "引擎并发"),
    ]
    txt = Text()
    for idx, (num, name) in enumerate(steps, 1):
        if idx < step:
            txt.append(f"[✓ {num}.{name}]", style="bold #4EBA65")
        elif idx == step:
            txt.append(f"[● {num}.{name}]", style="bold #D77757")
        else:
            txt.append(f"[○ {num}.{name}]", style="#505050")
        if idx < len(steps):
            txt.append(" ─ ", style="#505050")
    return make_pane(
        f"高通量虚拟筛选向导 (/screen) · 步骤 {step}/{total_steps}: {step_title}",
        txt,
        subtitle="交互式逐步就地更新 · [Ctrl+C] 取消",
    )


def _refresh_screen_step(step: int, total_steps: int, step_title: str) -> None:
    """Clears viewport and renders top header + screening stepper card in-place."""
    if sys.stdout.isatty():
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()
        console.print(make_header(version="2.2.0"))
        console.print(_render_screen_stepper(step, total_steps, step_title))
        console.print()


def _resolve_demo_files() -> tuple[Path, Path]:
    """Locates built-in demo receptor and ligand library fixtures."""
    base_dir = Path(__file__).resolve().parents[2]  # dockstudio/
    fixtures_dir = Path(__file__).resolve().parents[3] / "tests" / "fixtures"

    demo_rec = base_dir / "demo_data" / "1HSG.pdb"
    if not demo_rec.is_file():
        demo_rec = fixtures_dir / "1HSG.pdb"

    demo_lib = base_dir / "demo_data" / "demo_library.smi"
    if not demo_lib.is_file():
        demo_lib = fixtures_dir / "demo_library.smi"

    return demo_rec, demo_lib


# ---------------------------------------------------------------------------
# Live Progress Manager
# ---------------------------------------------------------------------------


class ScreenProgressManager:
    """Manages 3-tier cascade progress display for HTVS via rich.progress.Progress."""

    def __init__(self, console_obj: Console | None = None, is_interactive: bool = True):
        self.console = console_obj or console
        self.is_interactive = is_interactive and sys.stdout.isatty()
        self.progress = Progress(
            SpinnerColumn(spinner_name="dots", style="bold #93A5FF"),
            TextColumn("[bold #FFFFFF]{task.description}"),
            BarColumn(bar_width=24, complete_style="#D77757", finished_style="#4EBA65"),
            MofNCompleteColumn(),
            TaskProgressColumn(),
            TimeRemainingColumn(),
            TextColumn("[dim]({task.fields[speed]:.1f} mol/s)[/dim]"),
            TextColumn("[#93A5FF]{task.fields[current_mol]}[/#93A5FF]"),
            console=self.console,
            transient=False,
            disable=not self.is_interactive,
        )
        self.tasks: dict[int, TaskID] = {}

    def __enter__(self) -> Self:
        if self.is_interactive:
            self.progress.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self.is_interactive:
            self.progress.stop()

    def callback(self, event: ScreeningProgressEvent) -> None:
        """Callback invoked by ScreeningRunner._emit_progress."""
        if not self.is_interactive:
            if (
                event.current == 1
                or event.current == event.total
                or event.current % max(1, event.total // 10) == 0
            ):
                pct = int(event.current * 100 // max(1, event.total))
                self.console.print(
                    f"  [Tier {event.tier}] {event.stage_name}: {event.current}/{event.total} "
                    f"({pct}%) · {event.speed_mol_per_sec:.1f} mol/s"
                )
            return

        tier = event.tier
        if tier not in self.tasks:
            for prev_tier, prev_tid in self.tasks.items():
                if prev_tier < tier:
                    t_task = self.progress.tasks[prev_tid]
                    self.progress.update(prev_tid, completed=t_task.total)

            tid = self.progress.add_task(
                f"Tier {tier}: {event.stage_name}",
                total=event.total,
                speed=event.speed_mol_per_sec,
                current_mol=event.current_ligand_id,
            )
            self.tasks[tier] = tid
        else:
            tid = self.tasks[tier]
            self.progress.update(
                tid,
                completed=event.current,
                total=event.total,
                speed=event.speed_mol_per_sec,
                current_mol=event.current_ligand_id,
            )


# ---------------------------------------------------------------------------
# Post-Screening Rich Summary Leaderboard
# ---------------------------------------------------------------------------


def render_screening_leaderboard(
    candidates: list[ScreeningCandidateRow],
    n_raw: int,
    n_ready: int,
    top_k: int = 20,
    out_dir: Path | None = None,
) -> Panel:
    """Renders the comprehensive multi-dimensional consensus ranking table."""
    table = Table(
        box=ROUNDED,
        header_style="bold #FFFFFF",
        border_style="#888888",
        expand=True,
    )

    table.add_column("Rank", justify="center", width=7, style="bold #D77757")
    table.add_column("配体名称 (ID)", justify="left", width=22)
    table.add_column("形态 (Derivative)", justify="center", width=14)
    table.add_column("ΔG ± σ (kcal/mol)", justify="right", width=18)
    table.add_column("SILE", justify="right", width=8)
    table.add_column("ΔE_strain", justify="right", width=10)
    table.add_column("ECR共识 (ECR)", justify="right", width=12)
    table.add_column("骨架簇 (Cluster)", justify="center", width=12)
    table.add_column("警示徽章 (Badges)", justify="left", width=22)

    display_candidates = candidates[:top_k]
    for rank_idx, c in enumerate(display_candidates, start=1):
        if rank_idx == 1:
            rank_str = "🥇 #1"
        elif rank_idx == 2:
            rank_str = "🥈 #2"
        elif rank_idx == 3:
            rank_str = "🥉 #3"
        else:
            rank_str = f"#{rank_idx}"

        if c.ligand_name and c.ligand_name != c.ligand_id:
            name_id = f"{c.ligand_name[:14]} [dim]({c.ligand_id[:10]})[/dim]"
        else:
            name_id = f"{c.ligand_id[:20]}"

        if c.derivative_type == "aglycone":
            type_badge = "[#93A5FF]衍生苷元[/#93A5FF]"
        elif c.derivative_type == "stereoisomer":
            type_badge = "[#FFC107]异构体[/#FFC107]"
        else:
            type_badge = "[#4EBA65]原形单体[/#4EBA65]"

        if c.affinity_std > 0.0:
            aff_text = f"{c.affinity_mean:6.2f} ± {c.affinity_std:4.2f}"
        else:
            aff_text = f"{c.affinity_mean:6.2f}"

        if c.affinity_mean <= -9.0:
            aff_styled = f"[bold #4EBA65]{aff_text}[/bold #4EBA65]"
        elif c.affinity_mean <= -7.0:
            aff_styled = f"[bold #FFC107]{aff_text}[/bold #FFC107]"
        else:
            aff_styled = f"[#FF6B80]{aff_text}[/#FF6B80]"

        if c.sile >= 2.0:
            sile_styled = f"[bold #4EBA65]{c.sile:.2f}[/bold #4EBA65]"
        elif c.sile >= 1.5:
            sile_styled = f"[#FFFFFF]{c.sile:.2f}[/#FFFFFF]"
        else:
            sile_styled = f"[dim]{c.sile:.2f}[/dim]"

        if c.strain_energy > 6.0:
            strain_styled = f"[bold #FF6B80]⚠️ {c.strain_energy:.1f}[/bold #FF6B80]"
        elif c.strain_energy <= 3.0:
            strain_styled = f"[#4EBA65]{c.strain_energy:.1f}[/#4EBA65]"
        else:
            strain_styled = f"[#FFFFFF]{c.strain_energy:.1f}[/#FFFFFF]"

        ecr_styled = f"[bold]{c.ecr_score:.3f}[/]"

        if c.is_cluster_rep:
            cluster_str = f"#{c.cluster_id} [bold #93A5FF]★[/]"
        else:
            cluster_str = f"#{c.cluster_id}"

        if not c.alerts:
            badge_str = "[bold #4EBA65]● Clean[/bold #4EBA65]"
        else:
            badge_items = []
            for alert in c.alerts:
                al_lower = alert.lower()
                if "catechol" in al_lower:
                    badge_items.append("[bold #FFC107]Catechol[/]")
                elif "quinone" in al_lower:
                    badge_items.append("[bold #FF6B80]Quinone[/]")
                elif "michael" in al_lower:
                    badge_items.append("[bold #FF6B80]Michael[/]")
                elif "tannin" in al_lower:
                    badge_items.append("[bold #FFC107]Tannin[/]")
                elif "pains" in al_lower or "brenk" in al_lower:
                    badge_items.append("[bold #FF6B80]PAINS[/]")
                elif "posecheck" in al_lower:
                    # Real pose-geometry QC diagnostics (P1-5) instead of a hard-coded
                    # "always pass" verdict; without this branch the 8-char fallback
                    # would render the useless "POSECHEC".
                    badge_items.append("[bold #FF6B80]PoseQC[/]")
                elif "high_strain" in al_lower or "unconverged" in al_lower:
                    badge_items.append("[bold #FF6B80]QC-降级[/]")
                else:
                    badge_items.append(f"[#FFC107]{alert[:8]}[/]")
            badge_str = " ".join(badge_items)

        table.add_row(
            rank_str,
            name_id,
            type_badge,
            aff_styled,
            sile_styled,
            strain_styled,
            ecr_styled,
            cluster_str,
            badge_str,
        )

    subtitle = (
        f"展示 Top {min(top_k, len(candidates))} / 最终入围 {len(candidates)} "
        f"(筛选就绪 {n_ready}，原始输入 {n_raw})"
    )
    pane = make_pane(
        "DockStudio HTVS 综合共识排行榜 (Consensus Leaderboard)",
        table,
        subtitle=subtitle,
    )
    return pane


# ---------------------------------------------------------------------------
# Coordinate & Option Helpers
# ---------------------------------------------------------------------------


def parse_box_coords(box_center_str: str | None, box_size_str: str) -> Box:
    """Parses center and size coordinates from CLI string flags."""
    if box_center_str:
        clean_center = box_center_str.replace(";", ",").replace("，", ",")
        parts = [float(v.strip()) for v in clean_center.split(",") if v.strip()]
        if len(parts) != 3:
            parts = [float(v.strip()) for v in box_center_str.split() if v.strip()]
        if len(parts) != 3:
            raise ValueError(
                f"box-center 必须为 3 个由逗号分隔的浮点数，如 '15.2,24.8,-5.1'，当前为: '{box_center_str}'"
            )
        cx, cy, cz = parts
    else:
        cx, cy, cz = (16.0, 25.0, 4.0)

    clean_size = box_size_str.replace(";", ",").replace("，", ",")
    size_parts = [float(v.strip()) for v in clean_size.split(",") if v.strip()]
    if len(size_parts) == 1:
        sx = sy = sz = size_parts[0]
    elif len(size_parts) == 3:
        sx, sy, sz = size_parts
    else:
        size_parts = [float(v.strip()) for v in box_size_str.split() if v.strip()]
        if len(size_parts) == 1:
            sx = sy = sz = size_parts[0]
        elif len(size_parts) == 3:
            sx, sy, sz = size_parts
        else:
            sx, sy, sz = (22.5, 22.5, 22.5)

    return Box(center=(cx, cy, cz), size=(sx, sy, sz))


def _resolve_receptor_files(
    receptor_path: Path, settings: Any
) -> tuple[Path, Path | None, str, Any | None]:
    """Resolves receptor PDBQT and PDB files, calling prepare_receptor if necessary."""
    rec_out = settings.prepared_dir / "receptors"
    rec_out.mkdir(parents=True, exist_ok=True)

    if receptor_path.suffix.lower() == ".pdbqt":
        rec_pdbqt = receptor_path
        rec_dir = receptor_path.parent
        if (rec_dir / "receptor_protein.pdb").is_file():
            rec_pdb = rec_dir / "receptor_protein.pdb"
        elif (rec_dir / "receptor_clean.pdb").is_file():
            rec_pdb = rec_dir / "receptor_clean.pdb"
        elif receptor_path.with_suffix(".pdb").is_file():
            rec_pdb = receptor_path.with_suffix(".pdb")
        else:
            rec_pdb = None
        rec_id = receptor_path.stem
        rec_obj = None
    elif receptor_path.with_suffix(".pdbqt").is_file():
        rec_pdbqt = receptor_path.with_suffix(".pdbqt")
        rec_dir = rec_pdbqt.parent
        if (rec_dir / "receptor_protein.pdb").is_file():
            rec_pdb = rec_dir / "receptor_protein.pdb"
        elif (rec_dir / "receptor_clean.pdb").is_file():
            rec_pdb = rec_dir / "receptor_clean.pdb"
        else:
            rec_pdb = receptor_path
        rec_id = receptor_path.stem
        rec_obj = None
    else:
        rec_obj = prepare_receptor(receptor_path.read_bytes(), receptor_path.name, rec_out)
        rec_pdbqt = Path(rec_obj.pdbqt_path)
        rec_dir = rec_pdbqt.parent
        if (rec_dir / "receptor_protein.pdb").is_file():
            rec_pdb = rec_dir / "receptor_protein.pdb"
        elif (rec_dir / "receptor_clean.pdb").is_file():
            rec_pdb = rec_dir / "receptor_clean.pdb"
        else:
            rec_pdb = receptor_path
        rec_id = rec_obj.id

    return rec_pdbqt, rec_pdb, rec_id, rec_obj


# ---------------------------------------------------------------------------
# Interactive 5-Step Wizard Execution
# ---------------------------------------------------------------------------


def run_screen_interactive(demo: bool = False, **overrides: Any) -> int:
    """Runs the 5-step interactive HTVS wizard with Claude Code style panels."""
    # P0b-6/7: validate before any prompt/setup so a bad programmatic override
    # (REPL, API, tests) fails closed instead of falling back silently.
    macrocycle_mode = resolve_macrocycle_mode(overrides.get("macrocycle_mode"))
    physiological_ph = resolve_physiological_ph(
        overrides.get("physiological_ph", DEFAULT_PHYSIOLOGICAL_PH),
        bool(overrides.get("no_ph_correction", False)),
    )
    # P1-9: validate the strain policy before any prompt/setup (same contract as
    # the macrocycle mode / physiological pH above).
    resolve_strain_mode_choice(overrides.get("strain_mode"))
    resolve_strain_threshold_overrides(overrides.get("strain_threshold_overrides"))
    # P1-10: the wizard does not prompt for search depth (it is a perf/depth knob,
    # not a science decision), but a programmatic override must still be validated
    # before the run starts instead of dying inside the config constructor.
    _tier1_depth = resolve_tier1_exhaustiveness(
        overrides.get("tier1_exhaustiveness"), fast=bool(overrides.get("tier1_fast", False))
    )
    # P1-11: anchor semantics are a science decision the wizard does ask about,
    # but a programmatic override still has to be validated before any prompt.
    _anchor_mode = resolve_anchor_mode(overrides.get("anchor_mode"))
    _anchor_typed = resolve_anchor_typed(overrides.get("anchor_typed"))
    if _anchor_mode == "typed" and not _anchor_typed:
        raise ValueError("anchor_mode=typed requires at least one anchor_typed entry")
    _plip_top_n = resolve_plip_tier3_top_n(overrides.get("plip_tier3_top_n"))
    _gpu_id = apply_gpu_id(overrides.get("gpu_id"))
    _flex_residues = parse_flex_residues(overrides.get("flex_residues"))
    settings = get_settings()
    registry = PrepareRegistry(settings)

    try:
        # Step 1: Receptor Selection & Pocket Box Definition
        _refresh_screen_step(1, 5, "受体结构加载与结合口袋定盒")

        if demo:
            demo_rec, _ = _resolve_demo_files()
            rec_path = demo_rec
            rec_pdbqt, rec_pdb, rec_id, rec_obj = _resolve_receptor_files(rec_path, settings)
            console.print(
                "[bold #4EBA65]✓[/bold #4EBA65] 加载内置演示受体: 1HSG (HIV-1 蛋白酶催化二聚体)"
            )
            dock_box = Box(center=(16.0, 25.0, 4.0), size=(22.5, 22.5, 22.5))
            console.print(
                f"[bold #4EBA65]✓ 搜索盒已设定:[/bold #4EBA65] 中心 ({dock_box.center[0]:.1f}, {dock_box.center[1]:.1f}, {dock_box.center[2]:.1f}) · 尺寸 {dock_box.size[0]:.1f}Å"
            )
        else:
            rec_mode = select_one(
                "选择受体来源:",
                [
                    ("指定受体文件路径 (PDB / mmCIF / PDBQT)", "从本地文件系统加载"),
                    ("使用内置演示受体: 1HSG", "HIV-1 蛋白酶催化二聚体"),
                ],
                default=0,
            )

            if rec_mode == 0:
                rec_path = prompt_path("请指定受体结构文件路径")
            else:
                demo_rec, _ = _resolve_demo_files()
                rec_path = demo_rec

            rec_pdbqt, rec_pdb, rec_id, rec_obj = _resolve_receptor_files(rec_path, settings)
            console.print(f"[bold #4EBA65]✓ 受体就绪:[/bold #4EBA65] {rec_id} ({rec_pdbqt.name})")

            # Pocket Box Selection
            box_choices = [
                ("围绕受体催化位点自动外包盒", "自动计算结合位点质心构建 22.5Å 搜索盒"),
                ("运行腔体预测算法 (fpocket / 几何网格)", "在受体全表面自动寻找潜在活性口袋"),
                ("手动指定中心坐标与尺寸", "手动输入 Center X/Y/Z 与 Size"),
            ]
            box_mode = select_one("选择结合位点与搜索盒 (Search Box):", box_choices, default=0)

            if box_mode == 0:
                if rec_obj and getattr(rec_obj, "cocrystal_ligands", None):
                    c = rec_obj.cocrystal_ligands[0]
                    dock_box = Box(center=c.center, size=(22.5, 22.5, 22.5))
                else:
                    dock_box = Box(center=(16.0, 25.0, 4.0), size=(22.5, 22.5, 22.5))
                console.print(
                    f"[bold #4EBA65]✓ 搜索盒已设定:[/bold #4EBA65] 中心 ({dock_box.center[0]:.1f}, {dock_box.center[1]:.1f}, {dock_box.center[2]:.1f}) · 尺寸 {dock_box.size[0]:.1f}Å"
                )
            elif box_mode == 1:
                with console.status("[bold #93A5FF]正在分析受体表面几何腔体...[/bold #93A5FF]"):
                    pockets = detect_pockets(rec_pdb or rec_pdbqt, top_n=3)
                if pockets:
                    p_choices = [
                        (
                            f"口袋 #{p.id} (评分: {p.score:.1f})",
                            f"中心: ({p.center[0]:.1f}, {p.center[1]:.1f}, {p.center[2]:.1f}) · 尺寸: ({p.size[0]:.1f}, {p.size[1]:.1f}, {p.size[2]:.1f})",
                        )
                        for p in pockets
                    ]
                    p_idx = select_one("选择预测口袋:", p_choices, default=0)
                    dock_box = Box(center=pockets[p_idx].center, size=pockets[p_idx].size)
                else:
                    dock_box = Box(center=(16.0, 25.0, 4.0), size=(22.5, 22.5, 22.5))
            else:
                console.print("[dim]请输入盒子中心与尺寸 (以回车确认):[/dim]")
                try:
                    cx_str = _prompt_text("Center X", default="10.0")
                    cx = float(cx_str) if cx_str else 10.0
                except (ValueError, Exception):
                    cx = 10.0
                try:
                    cy_str = _prompt_text("Center Y", default="10.0")
                    cy = float(cy_str) if cy_str else 10.0
                except (ValueError, Exception):
                    cy = 10.0
                try:
                    cz_str = _prompt_text("Center Z", default="10.0")
                    cz = float(cz_str) if cz_str else 10.0
                except (ValueError, Exception):
                    cz = 10.0
                try:
                    size_str = _prompt_text("Box Size (Å)", default="20.0")
                    size_val = float(size_str) if size_str else 20.0
                except (ValueError, Exception):
                    size_val = 20.0
                dock_box = Box(center=(cx, cy, cz), size=(size_val, size_val, size_val))

        # Step 2: Library Selection & TCM Dual-Track Mode
        _refresh_screen_step(2, 5, "化合物库加载与中药单体双轨衍生")

        if demo:
            lib_bytes = _DEMO_LIBRARY_SMI.encode("utf-8")
            lib_name = "demo_library.smi"
            tcm_mode = True
            console.print(
                "[bold #4EBA65]✓[/bold #4EBA65] 加载内置中药单体及药物库 (黄芩苷、槲皮素、姜黄素、布洛芬、阿司匹林)"
            )
        else:
            lib_choices = [
                ("指定化合物库文件路径 (SMILES / SDF / CSV)", "从本地文件系统加载化合物库"),
                ("使用内置演示化合物库 (含糖苷单体与已上市药物)", "测试端到端中药筛选双轨比对链路"),
            ]
            lib_mode = select_one("选择配体库来源:", lib_choices, default=0)
            if lib_mode == 0:
                lib_path = prompt_path("请指定化合物库文件路径 (SMILES / SDF / CSV)")
                lib_bytes = lib_path.read_bytes()
                lib_name = lib_path.name
            else:
                lib_bytes = _DEMO_LIBRARY_SMI.encode("utf-8")
                lib_name = "demo_library.smi"

            tcm_info = Text()
            tcm_info.append(
                "💡 中药单体双轨比对机制 (TCM Dual-Track Screening):\n", style="bold #93A5FF"
            )
            tcm_info.append(
                "• 糖苷假阳性消除: 自动水解可切断糖苷键衍生苷元，解决原形糖链非特异氢键假阳性。\n",
                style="#CCCCCC",
            )
            tcm_info.append(
                "• 双轨同屏比对: 原形糖苷与衍生苷元同时进入筛选池，排行榜同屏对比活性。\n",
                style="#CCCCCC",
            )
            tcm_info.append(
                "• 碳苷精密保护: 葛根素、牡荆素等 C-C 键糖苷结构得到精确保护不断裂。",
                style="#CCCCCC",
            )
            console.print(make_pane("中药单体预处理特性", tcm_info))

            tcm_mode = confirm("是否启用中药单体双轨模式 (自动水解衍生苷元同屏比对)?", default=True)

        with console.status(
            "[bold #93A5FF]正在解析分子库、执行脱盐水解与 PDBQT 准备...[/bold #93A5FF]"
        ):
            # P0a-5 knobs arrive through **overrides (CLI flags) or the
            # DOCKSTUDIO_PREP_WORKERS / DOCKSTUDIO_PREP_TIMEOUT fallbacks.
            prep_workers = resolve_prep_workers(overrides.get("prep_workers"))
            prep_timeout = resolve_prep_timeout(overrides.get("prep_timeout"))
            # P0b-6/7: the macrocycle mode travels on ScreeningConfig (and stays in
            # this local for t7's prepare_library(macrocycle_mode=...) wiring); the
            # physiological pH is applied to the real library preparation here.
            prepared_lib = prepare_library(
                content=lib_bytes,
                filename=lib_name,
                registry=registry,
                tcm_mode=tcm_mode,
                min_heavy=int(overrides.get("min_heavy") or 3),
                max_heavy=int(overrides.get("max_heavy") or 120),
                dedup=str(overrides.get("dedup") or "inchikey").lower(),
                prep_workers=prep_workers,
                prep_timeout=prep_timeout,
                physiological_ph=physiological_ph,
                # P0b-6: the mode must reach ligand preparation, not only routing.
                macrocycle_mode=macrocycle_mode,
            )

        n_ready = len(prepared_lib.ligand_ids)
        console.print(
            f"[bold #4EBA65]✓ 配体库就绪:[/bold #4EBA65] 原始分子 {prepared_lib.n_raw} -> 筛选就绪 {n_ready} (原形+苷元双轨) "
            f"· 损耗(脱盐{prepared_lib.n_desalt_fail}, 去重{prepared_lib.n_dedup}, 异常{prepared_lib.n_prep_fail + prepared_lib.n_chiral_fail}, 超时{prepared_lib.n_prep_timeout})"
        )

        # Step 3: Key Residue Pharmacophore Anchoring
        _refresh_screen_step(3, 5, "关键残基相互作用药效团锚定")

        if demo:
            parsed_anchors: list[str] = []
            console.print("[dim]内置演示模式：未设定锚定残基，执行全口袋自由对接[/dim]")
        else:
            anchor_choices = [
                ("不设锚定残基 (标准全口袋对接)", "允许配体在整个搜索盒内部自由结合"),
                (
                    "手动输入关键残基代码 (contact 4Å 接触)",
                    "输入活性中心关键催化残基 (例如: ASP25:A,THR80:A)",
                ),
                (
                    "typed 锚点 (RES:CHAIN:TYPE，需要 PLIP)",
                    "逐条要求指定类型的相互作用，避免 4Å 疏水擦边球假阳性",
                ),
            ]
            anchor_pick = select_one("选择锚定残基设定方式:", anchor_choices, default=0)
            parsed_anchors = []
            if anchor_pick == 1:
                raw_anchors = _prompt_text(
                    "请输入锚定残基代码 (逗号分隔，如 ASP25:A,THR80:A)", default="ASP25:A,THR80:A"
                )
                parsed_anchors = [
                    a.strip().upper() for a in raw_anchors.replace(";", ",").split(",") if a.strip()
                ]
                console.print(
                    f"[bold #4EBA65]✓ 药效团锚定残基:[/bold #4EBA65] {', '.join(parsed_anchors)}"
                )
            elif anchor_pick == 2:
                raw_typed = _prompt_text(
                    "请输入 typed 锚点 (逗号分隔，语法 RES:CHAIN:TYPE，"
                    "TYPE ∈ hbond|hydrophobic|pi|salt|any)",
                    default="GLU179:A:hbond,MET181:A:any",
                )
                try:
                    _anchor_typed = resolve_anchor_typed(raw_typed)
                except ValueError as exc:
                    console.print(f"[bold #FF6B80]错误: {exc}[/]")
                    return 2
                _anchor_mode = "typed"
                parsed_anchors = [spec.rsplit(":", 1)[0] for spec in _anchor_typed]
                console.print(
                    f"[bold #4EBA65]✓ typed 锚点:[/bold #4EBA65] {', '.join(_anchor_typed)}"
                )
            else:
                console.print("[dim]未设定锚定残基，执行全口袋自由对接[/dim]")

        # Step 4: 3-Tier Hierarchical Funnel Configuration
        _refresh_screen_step(4, 5, "三级级联漏斗参数与严谨性打分配置")

        custom_engine = "vina"
        custom_params = None
        try:
            custom_engine, _, custom_params = _select_docking_params(settings)
        except Exception:
            pass

        if demo:
            tier1_ratio = overrides.get("tier1_ratio", 0.5)
            tier2_ratio = overrides.get("tier2_ratio", 0.5)
            parsed_seeds = (
                [custom_params.seed]
                if (custom_params and custom_params.seed is not None)
                else generate_seeds(1)
            )
            strain_threshold = overrides.get("strain_threshold", 8.0)
            enable_gnina = False
            console.print(
                "[bold #4EBA65]✓ 演示模式漏斗:[/bold #4EBA65] Tier1 50% -> Tier2 单种子 -> 快速完成"
            )
        else:
            preset_choices = [
                (
                    "标准三级漏斗 (推荐)",
                    "Tier1 15% SILE -> Tier2 3-Seed 收敛性/张力能 (2%) -> Tier3 GNINA/ECR 聚类",
                ),
                (
                    "极速高通量模式 (Fast)",
                    "Tier1 10% -> Tier2 2-Seed (1%) -> Tier3 ECR (跳过 GNINA 重打分)",
                ),
                (
                    "严谨药物发现模式 (Strict)",
                    "Tier1 20% -> Tier2 3-Seed (5%, 张力能 <= 6.0) -> Tier3 GNINA/ECR",
                ),
                ("自定义高级参数 (Custom)", "手动指定各级漏斗晋级比例、随机种子数与张力能阈值"),
            ]
            preset_idx = select_one("选择漏斗配置方案:", preset_choices, default=0)

            if preset_idx == 0:
                tier1_ratio = 0.15
                tier2_ratio = 0.02
                parsed_seeds = generate_seeds(3)
                strain_threshold = 8.0
                enable_gnina = True
            elif preset_idx == 1:
                tier1_ratio = 0.10
                tier2_ratio = 0.01
                parsed_seeds = generate_seeds(2)
                strain_threshold = 10.0
                enable_gnina = False
            elif preset_idx == 2:
                tier1_ratio = 0.20
                tier2_ratio = 0.05
                parsed_seeds = generate_seeds(3)
                strain_threshold = 6.0
                enable_gnina = True
            else:
                t1_str = _prompt_text("Tier 1 粗筛晋级比例 (0.01~1.0)", default="0.15")
                tier1_ratio = float(t1_str) if t1_str else 0.15
                t2_str = _prompt_text("Tier 2 精筛晋级比例 (0.001~0.5)", default="0.02")
                tier2_ratio = float(t2_str) if t2_str else 0.02
                default_seeds_str = ",".join(str(s) for s in generate_seeds(3))
                seeds_str = _prompt_text(
                    "Tier 2 随机种子列表 (逗号分隔)", default=default_seeds_str
                )
                parsed_seeds = parse_seeds_spec(seeds_str, default_count=3)
                strain_str = _prompt_text("配体张力能上限 (kcal/mol)", default="8.0")
                strain_threshold = float(strain_str) if strain_str else 8.0
                enable_gnina = confirm("Tier 3 是否启用 GNINA CNN 正交重打分?", default=True)

        # Step 5: Engine, Concurrency & Checkpoint Resumption
        _refresh_screen_step(5, 5, "计算引擎、多核并发分配与筛选启动")

        if demo:
            engine_name = custom_engine if custom_engine else "vina"
            resolved_engine = _resolve_engine(engine_name)
            out_dir = overrides.get("out") or (
                settings.data_dir / "screens" / f"screen_demo_{int(time.time())}"
            )
            out_dir = Path(out_dir).expanduser().resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
            resume = False
            total_cpus = overrides.get("cpu") or (
                custom_params.cpu if custom_params and custom_params.cpu else 2
            )
            cpu_per_job = overrides.get("cpu_per_job") or (
                custom_params.cpu if custom_params and custom_params.cpu else 2
            )
            console.print(
                f"[bold #4EBA65]✓ 演示模式引擎:[/bold #4EBA65] {resolved_engine.manifest.name} (CPU {total_cpus}) -> 立即启动"
            )
        else:
            eng_choices = [
                (
                    "自动推荐 (Auto: GPU 可用首选 Uni-Dock，否则 Vina)",
                    "根据系统硬件自适应选择最高吞吐后端",
                ),
                ("Vina (CPU 多进程)", "跨平台通用标准对接引擎"),
                ("Uni-Dock (GPU 批处理加速)", "NVIDIA CUDA 批量高通量加速"),
                ("GNINA (深度学习打分)", "含 CNN 打分模型的高精度引擎"),
            ]
            eng_choice_idx = select_one("选择对接引擎:", eng_choices, default=0)

            if eng_choice_idx == 1:
                engine_name = "vina"
            elif eng_choice_idx == 2:
                engine_name = "unidock"
            elif eng_choice_idx == 3:
                engine_name = "gnina"
            else:
                engine_name = "auto"

            resolved_engine = _resolve_engine(engine_name)

            out_dir = overrides.get("out") or (
                settings.data_dir / "screens" / f"screen_{int(time.time())}"
            )
            out_dir = Path(out_dir).expanduser().resolve()
            out_dir.mkdir(parents=True, exist_ok=True)

            ckpt_file = out_dir / "checkpoint.jsonl"
            resume = False
            if ckpt_file.is_file() and ckpt_file.stat().st_size > 0:
                resume = confirm(
                    "检测到已有断点文件 checkpoint.jsonl，是否从断点继续筛选 (跳过已完成分子)?",
                    default=True,
                )

            total_cpus = overrides.get("cpu") or max(2, min(os.cpu_count() or 4, 16))
            cpu_per_job = overrides.get("cpu_per_job") or 2

            preflight = Text()
            preflight.append(
                f"• 受体结构: {rec_id} · 搜索盒中心 ({dock_box.center[0]:.1f}, {dock_box.center[1]:.1f}, {dock_box.center[2]:.1f}) · 尺寸 {dock_box.size[0]:.1f}Å\n",
                style="#CCCCCC",
            )
            preflight.append(
                f"• 配体分子: {prepared_lib.name} · 就绪分子 {n_ready} 个 (中药双态: {tcm_mode})\n",
                style="#CCCCCC",
            )
            preflight.append(
                f"• 药效锚定: {', '.join(parsed_anchors) if parsed_anchors else '全口袋自由结合'} "
                f"(语义: {_anchor_mode})\n",
                style="#CCCCCC",
            )
            preflight.append(
                f"• PLIP Tier-3: {'Top-' + str(_plip_top_n) if overrides.get('enable_plip_tier3', True) and _plip_top_n > 0 else '关闭'}\n",
                style="#CCCCCC",
            )
            _no_funnel = bool(overrides.get("no_tiered_funnel", False))
            _funnel_desc = (
                "单层直通 (--no-tiered-funnel)"
                if _no_funnel
                else f"Tier1 留存 {int(tier1_ratio * 100)}% -> Tier2 留存 {int(tier2_ratio * 100)}%"
            )
            preflight.append(
                f"• 漏斗配置: {_funnel_desc} (Seeds: {parsed_seeds}, 张力能 <= {strain_threshold} kcal/mol)\n",
                style="#CCCCCC",
            )
            _t1_max = 2 if demo else int(overrides.get("tier1_max") or 1000)
            _t2_max = 2 if demo else int(overrides.get("tier2_max") or 100)
            _report_all_desc = (
                "--report-all" if overrides.get("report_all", True) else "--no-report-all"
            )
            preflight.append(
                f"• 漏斗上限: Tier1 max {_t1_max} · Tier2 max {_t2_max} · 全库打分表 {_report_all_desc}\n",
                style="#CCCCCC",
            )
            _ph_desc = (
                "关闭 (中性标准态)" if physiological_ph is None else f"{physiological_ph:.1f}"
            )
            preflight.append(
                f"• 大环处理: {macrocycle_mode} · 生理 pH: {_ph_desc}\n",
                style="#CCCCCC",
            )
            # P1-10: the Tier-1 depth is part of what makes two runs comparable,
            # so it belongs in the pre-flight summary, not only in the log.
            preflight.append(
                f"• Tier1 搜索深度: exhaustiveness={_tier1_depth}"
                f"{' (--tier1-fast)' if bool(overrides.get('tier1_fast')) else ''}\n",
                style="#CCCCCC",
            )
            preflight.append(
                f"• 计算后端: 引擎 {resolved_engine.manifest.name} · 总 CPU {total_cpus} (每任务 {cpu_per_job} 线程)\n",
                style="#CCCCCC",
            )
            preflight.append(f"• 交付路径: {out_dir} (断点续筛: {resume})", style="#CCCCCC")
            console.print(make_pane("筛选启动预检确认 (Pre-flight Summary)", preflight))

            start_confirm = confirm("确认以上配置，立即启动高通量筛选?", default=True)
            if not start_confirm:
                console.print("[dim]用户取消启动[/dim]")
                return 0

        config = ScreeningConfig(
            receptor_id=rec_id,
            library_id=prepared_lib.name or "library",
            box=dock_box,
            tcm_mode=tcm_mode,
            tcm_deglycosylation=tcm_mode,
            enable_tiered_funnel=not bool(overrides.get("no_tiered_funnel", False)),
            tier1_keep_ratio=tier1_ratio,
            # P1-9: the wizard's preset only tunes the SILE leg; the affinity leg
            # keeps the documented default (or a programmatic override).
            tier1_affinity_ratio=float(overrides.get("tier1_affinity_ratio", 0.15)),
            sile_exponent=float(overrides.get("sile_exponent", 0.3)),
            # P1-10 / P1.5: the wizard does not prompt for these; a programmatic caller
            # (API/REPL/tests) may still pass them through ``overrides``.
            ecr_weights=resolve_ecr_weights(overrides.get("ecr_weights")),
            ecr_profile=resolve_ecr_profile(overrides.get("ecr_profile"), tcm_mode=tcm_mode),
            ecr_sigma=resolve_ecr_sigma(overrides.get("ecr_sigma")),
            ecr_sigma_fraction=(
                float(overrides["ecr_sigma_fraction"])
                if overrides.get("ecr_sigma_fraction") is not None
                else None
            ),
            tier1_max_candidates=2 if demo else int(overrides.get("tier1_max") or 1000),
            tier2_seeds=parsed_seeds,
            tier2_keep_ratio=tier2_ratio,
            tier2_max_candidates=2 if demo else int(overrides.get("tier2_max") or 100),
            max_strain_kcal=strain_threshold,
            # P1-9 strain tiering: the wizard keeps the documented default policy
            # (positivity: the wizard only tunes the threshold) while a
            # programmatic override can still select veto / a hard cap.
            strain_mode=str(overrides.get("strain_mode", DEFAULT_STRAIN_MODE)),
            strain_solvent=resolve_strain_solvent(overrides.get("strain_solvent")),
            strain_hard_cap_kcal=(
                float(overrides["strain_hard_cap_kcal"])
                if overrides.get("strain_hard_cap_kcal") is not None
                else None
            ),
            strain_thresholds_by_chemotype=resolve_strain_threshold_overrides(
                overrides.get("strain_threshold_overrides")
            ),
            anchor_residues=parsed_anchors,
            # P1-11 / P1.5: anchor semantics + PLIP Tier-3 pass + multi-dentate motifs.
            anchor_mode=_anchor_mode,
            anchor_typed=_anchor_typed,
            anchor_motifs=resolve_anchor_motifs(overrides.get("anchor_motifs")),
            enable_plip_tier3=bool(overrides.get("enable_plip_tier3", True)),
            plip_tier3_top_n=_plip_top_n,
            tcm_track=resolve_tcm_track(overrides.get("tcm_track")),
            tcm_track_quota=resolve_tcm_track_quota(
                overrides.get("tcm_track_quota"), tcm_mode=tcm_mode
            ),
            # P1-10: Tier-1 search depth (validated above, before any prompt).
            tier1_exhaustiveness=_tier1_depth,
            enable_gnina_rescore=enable_gnina,
            engine=resolved_engine.manifest.name,
            cpu=total_cpus,
            # P0b-6: constructor argument, so Pydantic's Literal validates it even
            # without validate_assignment (programmatic callers included).
            macrocycle_mode=macrocycle_mode,
            gpu_id=_gpu_id,
            flex_residues=_flex_residues,
        )
        # P0a-4 bond-length gate (CLI flag through **overrides; default "error").
        config.posecheck_gate = str(overrides.get("posecheck_gate") or "error").lower()
        # P0a-2: the full-library export is a real switch on the runner (the flag
        # controls whether the file is produced at all, not a post-hoc unlink).
        config.report_all = bool(overrides.get("report_all", True))
        config.scratch_policy = resolve_scratch_policy(overrides.get("scratch_policy"))

        lib_ligands = {
            lid: registry.ligands[lid] for lid in prepared_lib.ligand_ids if lid in registry.ligands
        }

        with ScreenProgressManager(console, is_interactive=True) as progress_mgr:
            runner = ScreeningRunner(
                config=config,
                receptor_pdbqt=rec_pdbqt,
                protein_pdb=rec_pdb,
                ligands=lib_ligands,
                prepared_library=prepared_lib,
                out_dir=out_dir,
                engine=resolved_engine,
                resume=resume,
                cpu_per_job=cpu_per_job,
                callback=progress_mgr.callback,
            )
            report = runner.run()

        console.print()
        leaderboard_panel = render_screening_leaderboard(
            report.candidates,
            report.n_raw,
            report.n_ready,
            top_k=20,
            out_dir=out_dir,
        )
        console.print(leaderboard_panel)

        # P0a-2: a requested-but-failed full-library export is a hard failure, not a
        # log line - otherwise the command exits 0 while the delivery silently lost
        # 98.5% of the scored molecules.
        if report.full_library_export_error:
            console.print(
                f"[bold #FF6B80]错误: 全库打分表导出失败 (--report-all): "
                f"{report.full_library_export_error}[/]"
            )
            console.print("[dim]交付包缺少 full_library_scores.csv；详见 export_status.json[/dim]")
            return 1
        if report.chemotype_export_error:
            console.print(
                f"[#FFC107]警告: 化学型留存率表导出失败: {report.chemotype_export_error}[/]"
            )

        console.print(
            f"\n[bold #4EBA65]✓ 高通量筛选全部完成![/bold #4EBA65] 产出交付包目录: {out_dir}"
        )
        _full_desc = (
            "full_library_scores.csv (--report-all)"
            if config.report_all
            else "(已按 --no-report-all 跳过 full_library_scores.csv)"
        )
        console.print(
            f"[dim]交付文件: funnel.csv · screening_results.csv · {_full_desc} · "
            "funnel_by_chemotype.csv · conf.txt · receptor.pdbqt · poses/[/dim]\n"
        )
        return 0

    except (KeyboardInterrupt, EOFError):
        console.print("\n[bold #FFC107]操作已取消 (User Cancelled)[/bold #FFC107]")
        return 130


# ---------------------------------------------------------------------------
# Headless / Non-Interactive Execution
# ---------------------------------------------------------------------------


#: Environment fallbacks for the Stage-2 watchdog (P0a-5) - the names the lab logs use.
PREP_WORKERS_ENV = "DOCKSTUDIO_PREP_WORKERS"
PREP_TIMEOUT_ENV = "DOCKSTUDIO_PREP_TIMEOUT"
POSECHECK_GATE_CHOICES = ("error", "warn")
DEDUP_CHOICES = ("inchikey", "none")
#: Macrocycle handling (P0b-6).  Mirrors ``ScreeningConfig.macrocycle_mode``; the
#: click ``Choice`` rejects an unknown value at parse time and the ``Literal`` on
#: the config rejects one supplied programmatically.
MACROCYCLE_MODE_CHOICES = ("rigid", "flexible", "auto-split")
DEFAULT_MACROCYCLE_MODE = "auto-split"
#: Strain tiering (P1-9).  Mirrors ``ScreeningConfig.strain_mode``; the click
#: ``Choice`` rejects an unknown value at parse time and the ``Literal`` on the
#: config rejects one supplied programmatically.  ``penalty`` is the default
#: because the measured glycoside strain distribution is a size/flexibility
#: artefact - but see ``ScreeningConfig.strain_mode`` for the counter-evidence:
#: removing the veto rescues exactly one glycoside and the real bottleneck is the
#: SILE size bias, so this is a tiering fix, never a "glycoside rescue".
STRAIN_MODE_CHOICES = STRAIN_MODES
DEFAULT_STRAIN_MODE = "penalty"

#: Anchor-match semantics (P1-11).  ``contact`` is the P0 4 Å rule; ``hbond`` /
#: ``typed`` require a real interaction analysis (PLIP when available).
ANCHOR_MODE_CHOICES = ANCHOR_MODES
DEFAULT_ANCHOR_MODE = "contact"
DEFAULT_PLIP_TIER3_TOP_N = 100

STRAIN_SOLVENT_CHOICES = STRAIN_SOLVENT_MODES
DEFAULT_STRAIN_SOLVENT = STRAIN_SOLVENT_OBC2
ECR_PROFILE_CHOICES = ECR_PROFILES
TCM_TRACK_CHOICES = TCM_TRACK_MODES
DEFAULT_TCM_TRACK = TCM_TRACK_DUAL


def resolve_strain_solvent(value: str | None) -> str:
    mode = str(value or DEFAULT_STRAIN_SOLVENT).strip().lower()
    if mode not in STRAIN_SOLVENT_CHOICES:
        raise ValueError(f"strain_solvent must be one of {STRAIN_SOLVENT_CHOICES}, got {value!r}")
    return mode


def resolve_anchor_motifs(value: str | list[str] | None) -> list[str]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return []
    return [format_anchor_motif_group(g) for g in parse_anchor_motifs(value)]


def resolve_anchor_motifs_for_click(
    ctx: click.Context, param: click.Parameter, value: str | None
) -> list[str]:
    try:
        return resolve_anchor_motifs(value)
    except ValueError as exc:
        raise click.BadParameter(str(exc), ctx=ctx, param=param) from exc


def resolve_ecr_profile(value: str | None, *, tcm_mode: bool = False) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return ECR_PROFILE_NATURAL_PRODUCT if tcm_mode else ECR_PROFILE_DEFAULT
    profile = str(value).strip().lower()
    if profile not in ECR_PROFILE_CHOICES:
        raise ValueError(f"ecr_profile must be one of {ECR_PROFILE_CHOICES}, got {value!r}")
    return profile


def resolve_tcm_track(value: str | None) -> str:
    track = str(value or DEFAULT_TCM_TRACK).strip().lower()
    if track not in TCM_TRACK_CHOICES:
        raise ValueError(f"tcm_track must be one of {TCM_TRACK_CHOICES}, got {value!r}")
    return track


def resolve_tcm_track_quota(value: float | None, *, tcm_mode: bool = False) -> float:
    if value is None:
        return 0.5 if tcm_mode else 0.0
    try:
        quota = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"tcm_track_quota must be a number, got {value!r}") from exc
    if not math.isfinite(quota) or not (0.0 <= quota <= 1.0):
        raise ValueError(f"tcm_track_quota must be in [0.0, 1.0], got {value!r}")
    return quota


def resolve_anchor_mode(value: str | None) -> str:
    """Validate ``--anchor-mode`` at the entry point (fail closed, normalised).

    The Pydantic ``Literal`` on :class:`ScreeningConfig` re-validates for
    programmatic callers, but resolving here gives the wizard and headless paths
    the same error before any file system or engine work happens.
    """
    mode = str(value or DEFAULT_ANCHOR_MODE).strip().lower()
    if mode not in ANCHOR_MODE_CHOICES:
        raise ValueError(f"anchor_mode must be one of {ANCHOR_MODE_CHOICES}, got {value!r}")
    return mode


def resolve_anchor_typed(value: str | list[str] | None) -> list[str]:
    """Parse ``--anchor-typed`` at the CLI boundary (P1-11 parse-time errors).

    Accepts the raw comma/semicolon separated string (CLI) or an already-split
    sequence (programmatic caller).  Every entry is validated here - an unknown
    residue name, unknown PLIP type or malformed chain must be a parse-time
    error, not a run that silently matches nothing.
    """
    if value is None:
        return []
    if isinstance(value, str):
        chunks = [c.strip() for c in value.replace(";", ",").split(",") if c.strip()]
    else:
        chunks = [str(c).strip() for c in value if str(c).strip()]
    return parse_typed_anchors(chunks)


def resolve_anchor_typed_for_click(
    ctx: click.Context, param: click.Parameter, value: str | None
) -> list[str]:
    """Click callback: validate ``--anchor-typed`` while parsing the command line."""
    try:
        return resolve_anchor_typed(value)
    except ValueError as exc:
        raise click.BadParameter(str(exc), ctx=ctx, param=param) from exc


def resolve_plip_tier3_top_n(value: int | None) -> int:
    """Effective PLIP Top-N (P1-11): explicit value or the documented 100."""
    if value is None:
        return DEFAULT_PLIP_TIER3_TOP_N
    try:
        top_n = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"plip_tier3_top_n must be an integer, got {value!r}") from exc
    if top_n < 0:
        raise ValueError(f"plip_tier3_top_n must be >= 0, got {value!r}")
    return top_n


def resolve_ecr_weights(value: str | dict[str, float] | None) -> dict[str, float]:
    """Validate/normalise ``--ecr-weights`` at the entry point (P1-10 / P1.5).

    Empty/``None`` returns ``{}`` so ``ScreeningConfig.ecr_profile`` governs the
    weight preset unless an explicit override was supplied.
    """
    if (
        value is None
        or (isinstance(value, str) and not value.strip())
        or (isinstance(value, dict) and not value)
    ):
        return {}
    return parse_ecr_weights(value)


def resolve_ecr_sigma(value: float | None) -> float | None:
    """Validate ``--ecr-sigma`` (P1-10); ``None`` keeps the P0 fraction rule."""
    if value is None:
        return None
    try:
        sigma = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"ecr_sigma must be a number, got {value!r}") from None
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"ecr_sigma must be a positive finite number, got {value!r}")
    return sigma


def resolve_strain_mode_choice(value: str | None) -> str:
    """Validate ``--strain-mode`` at the entry point (fail closed, normalised).

    The Pydantic ``Literal`` already rejects a bad value, but doing it here gives
    the *same* error on the wizard and the headless path (which otherwise fail at
    two different depths) and normalises case/whitespace before it reaches config.
    """
    mode = str(value or DEFAULT_STRAIN_MODE).strip().lower()
    if mode not in STRAIN_MODE_CHOICES:
        raise ValueError(f"strain_mode must be one of {STRAIN_MODE_CHOICES}, got {value!r}")
    return mode


def resolve_strain_threshold_overrides(
    value: dict[str, float] | str | None,
) -> dict[str, float]:
    """Accept either a parsed mapping (programmatic caller) or the raw CLI string.

    Both entry paths (headless and the wizard) go through this one function so a
    dict from the API and a string from click cannot diverge in validation.
    """
    if isinstance(value, dict):
        # Route the mapping through the same validator as the string form.
        merged: dict[str, float] = {}
        for name, raw in value.items():
            merged.update(parse_strain_threshold_overrides(f"{name}={raw}"))
        return merged
    return parse_strain_threshold_overrides(value)


def parse_strain_threshold_overrides(spec: str | None) -> dict[str, float]:
    """Parse ``--strain-threshold-chemotype`` ("glycoside=20,aglycone=10").

    Unparseable input is a configuration error, not a silent no-op: a typo in a
    chemotype name would otherwise leave the production threshold untouched while
    the user believes a measured override is in force.
    """
    overrides: dict[str, float] = {}
    for chunk in str(spec or "").replace(";", ",").split(","):
        item = chunk.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"strain threshold override must be chemotype=value, got {item!r}")
        name, raw = (part.strip() for part in item.split("=", 1))
        if name not in STRAIN_CHEMOTYPES:
            raise ValueError(
                f"unknown chemotype {name!r} in --strain-threshold-chemotype; "
                f"expected one of {STRAIN_CHEMOTYPES}"
            )
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(
                f"strain threshold for {name!r} must be a number, got {raw!r}"
            ) from exc
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"strain threshold for {name!r} must be finite and positive")
        overrides[name] = value
    return overrides


#: Tier-1 search depth presets are re-exported from ``models`` (P1-10) so the
#: config default, the CLI resolver and the docs cannot disagree.  ``--tier1-fast``
#: is an *alias* for ``--tier1-exhaustiveness 4`` - the pre-P1 constant - so a
#: million-compound library keeps a one-flag switch back to the cheap pass.  8 is
#: the ``balance`` depth the plan proposed as a new default; it stays opt-in
#: because the GPU measurement shows ~3x the cost per molecule (see
#: ``docs/bench/2026-12-02-tier1-depth-results.json``).
TIER1_EXHAUSTIVENESS_FAST = models_mod.TIER1_EXHAUSTIVENESS_FAST
TIER1_EXHAUSTIVENESS_DEFAULT = models_mod.TIER1_EXHAUSTIVENESS_DEFAULT


def resolve_tier1_exhaustiveness(value: int | None, fast: bool = False) -> int:
    """Effective Tier-1 depth, with ``--tier1-fast`` taking precedence.

    Order of precedence, stated explicitly because a silent winner is how a
    "fast" run ends up at 8:

    1. ``--tier1-fast`` -> :data:`TIER1_EXHAUSTIVENESS_FAST` (4), always.  The
       flag exists to mean "give me the cheap pass"; letting an explicitly
       supplied ``--tier1-exhaustiveness 16`` override it would make the same
       command line mean different things depending on argument order.
    2. an explicitly supplied ``--tier1-exhaustiveness`` (1..64).
    3. :data:`TIER1_EXHAUSTIVENESS_DEFAULT` (4) when nothing was supplied.

    Range is validated here (not only by click's ``IntRange``) because the
    wizard/REPL path can call this programmatically.
    """
    if fast:
        return TIER1_EXHAUSTIVENESS_FAST
    if value is None:
        return TIER1_EXHAUSTIVENESS_DEFAULT
    try:
        depth = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"tier1_exhaustiveness must be an integer, got {value!r}") from exc
    if not (1 <= depth <= 64):
        raise ValueError(f"tier1_exhaustiveness must be within [1, 64], got {value!r}")
    return depth


def default_prep_workers() -> int:
    """``min(cpu_count, 32)`` - one forked Stage-2 slot per core, capped at 32."""
    return max(1, min(os.cpu_count() or 4, 32))


def resolve_prep_workers(value: int | None) -> int:
    """Explicit value > ``DOCKSTUDIO_PREP_WORKERS`` > default; never below 1."""
    if value is None:
        raw = os.environ.get(PREP_WORKERS_ENV, "").strip()
        if raw:
            try:
                value = int(float(raw))
            except ValueError:
                log.warning("%s=%r is not a number; using default", PREP_WORKERS_ENV, raw)
        else:
            value = None
    if value is None:
        value = default_prep_workers()
    return max(1, int(value))


def resolve_prep_timeout(value: float | None) -> float:
    """Explicit value > ``DOCKSTUDIO_PREP_TIMEOUT`` > 60 s; never below 0."""
    if value is None:
        raw = os.environ.get(PREP_TIMEOUT_ENV, "").strip()
        if raw:
            try:
                value = float(raw)
            except ValueError:
                log.warning("%s=%r is not a number; using default", PREP_TIMEOUT_ENV, raw)
    if value is None:
        value = 60.0
    return max(0.0, float(value))


def resolve_physiological_ph(value: float | None, no_ph_correction: bool) -> float | None:
    """Effective pH for :func:`prepare_library` (P0b-7), validated.

    ``--no-ph-correction`` wins and returns ``None`` (= keep the neutral standard
    state, the pre-P0b-7 behaviour).  Otherwise the requested pH is used; the CLI
    default is ``DEFAULT_PHYSIOLOGICAL_PH`` (7.4).  ``None`` passed without the
    flag also means "off" so a programmatic caller can disable it explicitly.

    The value must be a **finite number in [0, 14]**: ``float('nan')``/``inf``
    would silently propagate into the pKa model (every comparison with NaN is
    False, so every group would be left untouched and the run would look fine),
    and an out-of-range pH is meaningless.  Click's ``FloatRange`` guards the CLI
    surface, this guards programmatic/REPL callers that bypass Click.
    """
    if no_ph_correction:
        return None
    if value is None:
        return None
    try:
        ph = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"physiological_ph must be a finite number, got {value!r}") from exc
    if not math.isfinite(ph) or not (0.0 <= ph <= 14.0):
        raise ValueError(f"physiological_ph must be finite and within [0, 14], got {value!r}")
    return ph


def resolve_macrocycle_mode(value: str | None) -> str:
    """Validate and normalise ``--macrocycle-mode`` (P0b-6).

    Click's ``Choice`` guards the CLI surface, but ``run_screen_headless`` /
    ``run_screen_interactive`` are also called programmatically (API, REPL, tests)
    and must fail closed there too - an unknown mode must not reach
    ``prepare_library`` as a silent fallback.  ``ScreeningConfig``'s ``Literal``
    re-validates when the value is handed to the runner.
    """
    mode = str(value or DEFAULT_MACROCYCLE_MODE).lower()
    if mode not in MACROCYCLE_MODE_CHOICES:
        raise ValueError(f"macrocycle_mode must be one of {MACROCYCLE_MODE_CHOICES}, got {value!r}")
    return mode


def _resolve_engine(engine_name: str) -> Any:
    """Resolves engine instance, with auto-fallback to unidock GPU or vina."""
    eng_str = (engine_name or "auto").lower()
    if eng_str == "auto":
        unidock = get_engine("unidock")
        if unidock is not None and unidock.is_available()[0]:
            return unidock
        vina = get_engine("vina")
        if vina is not None:
            return vina
        engs = available_engines()
        return engs[0] if engs else get_engine("vina")
    eng = get_engine(eng_str)
    if eng is not None:
        return eng
    return get_engine("vina")


def run_screen_headless(
    receptor_path: Path | None,
    library_path: Path | None,
    box_center_str: str | None,
    box_size_str: str,
    tcm_mode: bool,
    anchor_residues_str: str,
    tier1_ratio: float,
    tier2_ratio: float,
    seeds_str: str,
    strain_threshold: float,
    engine_name: str,
    cpu: int | None,
    cpu_per_job: int,
    resume: bool | None,
    out_dir: Path | None,
    enable_gnina_rescore: bool,
    demo: bool,
    no_tiered_funnel: bool = False,
    tier1_max: int = 1000,
    tier2_max: int = 100,
    report_all: bool = True,
    # P0a-4/5 library preparation knobs.  ``None`` = fall back to the
    # DOCKSTUDIO_PREP_WORKERS / DOCKSTUDIO_PREP_TIMEOUT environment variables
    # (the names the lab logs use), then to the documented defaults.
    posecheck_gate: str = "error",
    prep_workers: int | None = None,
    prep_timeout: float | None = None,
    min_heavy: int = 3,
    max_heavy: int = 120,
    dedup: str = "inchikey",
    # P0b-6/7: macrocycle routing (carried on ScreeningConfig; t7 wires the
    # prepare_library(macrocycle_mode=...) call) and physiological pH (applied to
    # the real library preparation below).
    macrocycle_mode: str = DEFAULT_MACROCYCLE_MODE,
    physiological_ph: float | None = DEFAULT_PHYSIOLOGICAL_PH,
    no_ph_correction: bool = False,
    # P1-9 dual-track promotion: SILE Top X% ∪ Affinity Top Y%, plus the SILE
    # size exponent.  Defaults keep the documented behaviour; ``0.0`` for the
    # affinity ratio reproduces the pre-P1 single-track cut-off.
    tier1_affinity_ratio: float = 0.15,
    sile_exponent: float = 0.3,
    # P1-9 strain tiering: ``penalty`` (default) keeps the strain-corrected
    # affinity in SILE and only rejects above the hard cap; ``veto`` reproduces
    # the P0 line.  The per-chemotype overrides replace the global threshold for
    # the listed chemotypes and fall back for the rest.
    strain_mode: str = DEFAULT_STRAIN_MODE,
    strain_hard_cap_kcal: float | None = None,
    strain_threshold_overrides: dict[str, float] | str | None = None,
    # P1-10 Tier-1 search depth.  ``tier1_exhaustiveness=None`` means "not given"
    # so this function can tell an explicit ``--tier1-exhaustiveness 4`` from the
    # flag being absent; ``tier1_fast`` is the library-scale alias for 4 and wins
    # over both (see :func:`resolve_tier1_exhaustiveness`).
    tier1_exhaustiveness: int | None = None,
    tier1_fast: bool = False,
    # P1-11 PLIP Tier-3 + typed anchors.  ``enable_plip_tier3`` defaults ON for
    # the delivered Top-N (100 by default); the PLIP pass is bounded by
    # ``plip_tier3_top_n`` because it costs ~0.5-4 s per pose.  ``anchor_mode``
    # switches the anchor verdict between the P0 4 Å contact rule and the
    # PLIP-typed semantics; ``anchor_typed`` is the ``RES:CHAIN:TYPE`` list.
    enable_plip_tier3: bool = True,
    plip_tier3_top_n: int | None = None,
    anchor_mode: str = DEFAULT_ANCHOR_MODE,
    anchor_typed: str | list[str] | None = None,
    # P1-10 ECR corrections.  ``ecr_weights`` accepts the CLI string form or an
    # already-parsed mapping; ``ecr_sigma``/``ecr_sigma_fraction`` are ``None`` by
    # default, which keeps the P0 rule ``max(1.0, 0.05*N)`` untouched until the
    # external 4,580-compound benchmark says a different scale ranks better.
    ecr_weights: str | dict[str, float] | None = None,
    ecr_sigma: float | None = None,
    ecr_sigma_fraction: float | None = None,
    # P1.5 MD-feedback capabilities (§9.2).
    strain_solvent: str = DEFAULT_STRAIN_SOLVENT,
    anchor_motifs: str | list[str] | None = None,
    ecr_profile: str | None = None,
    tcm_track: str = DEFAULT_TCM_TRACK,
    tcm_track_quota: float | None = None,
    # P2-13/14: multi-tenant GPU isolation & flexible pocket side chains.
    gpu_id: str | None = None,
    flex_residues: str | list[str] | None = None,
    # Agent telemetry & machine-readable streaming options.
    json_output: bool = False,
    jsonl_events: bool = False,
    fail_fast_on_anomaly: bool = False,
    scratch_policy: str = DEFAULT_SCRATCH_POLICY,
) -> int:
    """Executes high-throughput screening in non-interactive headless mode."""
    machine_stdout = bool(json_output or jsonl_events)
    ui_out = Console(stderr=True) if machine_stdout else console
    # P0b-6/7: validate before touching the filesystem/engine so a programmatic
    # caller (API, tests, REPL) gets a clear failure instead of a silent fallback.
    macrocycle_mode = resolve_macrocycle_mode(macrocycle_mode)
    physiological_ph = resolve_physiological_ph(physiological_ph, no_ph_correction)
    # P1-9: same fail-closed discipline for the strain policy.  A typo must be a
    # configuration error here, not an unrelated Pydantic Literal error deep in
    # the config constructor and certainly not a silent fallback.
    strain_mode = resolve_strain_mode_choice(strain_mode)
    # P1-10: same discipline for the Tier-1 depth (the click IntRange only guards
    # the command line; the wizard/REPL/API paths bypass it).
    tier1_depth = resolve_tier1_exhaustiveness(tier1_exhaustiveness, fast=tier1_fast)
    # P1-11: anchor mode / typed anchors / PLIP Top-N are validated before any
    # prompt or file work, exactly like the other P1 policies above.
    anchor_mode = resolve_anchor_mode(anchor_mode)
    typed_anchors = resolve_anchor_typed(anchor_typed)
    if anchor_mode == "typed" and not typed_anchors:
        raise ValueError("--anchor-mode typed requires at least one --anchor-typed entry")
    plip_top_n = resolve_plip_tier3_top_n(plip_tier3_top_n)
    resolved_strain_solvent = resolve_strain_solvent(strain_solvent)
    resolved_anchor_motifs = resolve_anchor_motifs(anchor_motifs)
    resolved_ecr_profile = resolve_ecr_profile(ecr_profile, tcm_mode=tcm_mode)
    resolved_tcm_track = resolve_tcm_track(tcm_track)
    resolved_tcm_quota = resolve_tcm_track_quota(tcm_track_quota, tcm_mode=tcm_mode)
    resolved_gpu_id = apply_gpu_id(gpu_id)
    resolved_flex_residues = parse_flex_residues(flex_residues)
    resolved_scratch_policy = resolve_scratch_policy(scratch_policy)
    settings = get_settings()
    registry = PrepareRegistry(settings)
    prep_workers = resolve_prep_workers(prep_workers)
    prep_timeout = resolve_prep_timeout(prep_timeout)

    if demo:
        demo_rec, demo_lib = _resolve_demo_files()
        if receptor_path is None:
            receptor_path = demo_rec
        if library_path is None:
            library_path = demo_lib

    if receptor_path is None or not receptor_path.is_file():
        msg = f"受体文件不存在或未指定: {receptor_path}"
        if json_output:
            print(json.dumps({"ok": False, "exit_code": 2, "error": msg}, ensure_ascii=False))
        else:
            ui_out.print(f"[bold #FF6B80]错误: {msg}[/]")
        return 2

    if library_path is None or not library_path.is_file():
        msg = f"化合物库文件不存在或未指定: {library_path}"
        if json_output:
            print(json.dumps({"ok": False, "exit_code": 2, "error": msg}, ensure_ascii=False))
        else:
            ui_out.print(f"[bold #FF6B80]错误: {msg}[/]")
        return 2

    if out_dir is None:
        out_dir = settings.data_dir / "screens" / f"screen_{int(time.time())}"
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_file = out_dir / "checkpoint.jsonl"
    if resume is None:
        resume_flag = ckpt_file.is_file() and ckpt_file.stat().st_size > 0
    else:
        resume_flag = bool(resume)

    dock_box = parse_box_coords(box_center_str, box_size_str)
    rec_pdbqt, rec_pdb, rec_id, _ = _resolve_receptor_files(receptor_path, settings)

    lib_bytes = library_path.read_bytes()
    prepared_lib = prepare_library(
        content=lib_bytes,
        filename=library_path.name,
        registry=registry,
        tcm_mode=tcm_mode,
        min_heavy=min_heavy,
        max_heavy=max_heavy,
        dedup=dedup,
        prep_workers=prep_workers,
        prep_timeout=prep_timeout,
        physiological_ph=physiological_ph,
        macrocycle_mode=macrocycle_mode,
    )

    n_ready = len(prepared_lib.ligand_ids)
    if n_ready == 0:
        msg = "化合物库中未提取到有效小分子结构"
        if json_output:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "exit_code": 1,
                        "error": msg,
                        "n_prep_timeout": prepared_lib.n_prep_timeout,
                    },
                    ensure_ascii=False,
                )
            )
        else:
            ui_out.print(f"[bold #FF6B80]错误: {msg}[/]")
            if prepared_lib.n_prep_timeout:
                ui_out.print(
                    f"[#FFC107]其中 {prepared_lib.n_prep_timeout} 个分子因 3D 构象生成超过 "
                    f"prep_timeout={prep_timeout:.1f}s 被 watchdog 终止 (prep_timeout)；"
                    f"可用 --prep-timeout 放宽。[/]"
                )
        return 1

    parsed_seeds = parse_seeds_spec(seeds_str, default_count=3)
    parsed_anchors = [
        a.strip().upper() for a in anchor_residues_str.replace(";", ",").split(",") if a.strip()
    ]
    # Typed anchors imply their residue labels; the config validator would do
    # this too, but the pre-run summary below reads ``parsed_anchors``.
    for _typed_spec in typed_anchors:
        _typed_label = _typed_spec.rsplit(":", 1)[0]
        if _typed_label not in parsed_anchors:
            parsed_anchors.append(_typed_label)
    for _motif_group in parse_anchor_motifs(resolved_anchor_motifs):
        for _tooth in _motif_group.teeth:
            _tooth_label = _tooth.rsplit(":", 1)[0]
            if _tooth_label not in parsed_anchors:
                parsed_anchors.append(_tooth_label)

    resolved_engine = _resolve_engine(engine_name)
    total_cpu = cpu or max(2, min(os.cpu_count() or 4, 16))

    # P1-9: the override map may arrive as a parsed dict (programmatic callers) or
    # as the raw CLI string; both go through the same validation.
    _strain_overrides = resolve_strain_threshold_overrides(strain_threshold_overrides)

    config = ScreeningConfig(
        receptor_id=rec_id,
        library_id=prepared_lib.name or library_path.stem,
        box=dock_box,
        tcm_mode=tcm_mode,
        tcm_deglycosylation=tcm_mode,
        enable_tiered_funnel=not no_tiered_funnel,
        tier1_keep_ratio=tier1_ratio,
        # P1-9: SILE Top X% ∪ Affinity Top Y%; 0.0 reproduces the P0 single track.
        tier1_affinity_ratio=float(tier1_affinity_ratio),
        sile_exponent=float(sile_exponent),
        # P1-10: normalised at the entry point; empty -> profile preset.
        ecr_weights=resolve_ecr_weights(ecr_weights),
        ecr_profile=resolved_ecr_profile,
        ecr_sigma=resolve_ecr_sigma(ecr_sigma),
        ecr_sigma_fraction=(float(ecr_sigma_fraction) if ecr_sigma_fraction is not None else None),
        tier1_max_candidates=2 if demo else int(tier1_max),
        tier2_seeds=parsed_seeds,
        tier2_keep_ratio=tier2_ratio,
        tier2_max_candidates=2 if demo else int(tier2_max),
        max_strain_kcal=strain_threshold,
        strain_mode=str(strain_mode),  # P1-9: Literal-validated in the constructor
        strain_solvent=resolved_strain_solvent,
        strain_hard_cap_kcal=strain_hard_cap_kcal,
        strain_thresholds_by_chemotype=_strain_overrides,
        anchor_residues=parsed_anchors,
        # P1-11 / P1.5: anchor semantics + PLIP Tier-3 pass + multi-dentate motifs.
        anchor_mode=anchor_mode,
        anchor_typed=typed_anchors,
        anchor_motifs=resolved_anchor_motifs,
        enable_plip_tier3=bool(enable_plip_tier3),
        plip_tier3_top_n=plip_top_n,
        tcm_track=resolved_tcm_track,
        tcm_track_quota=resolved_tcm_quota,
        # P1-10: Tier-1 search depth (4 = the historical cheap pass, 8 = balance).
        tier1_exhaustiveness=tier1_depth,
        enable_gnina_rescore=enable_gnina_rescore,
        engine=resolved_engine.manifest.name,
        cpu=total_cpu,
        # P0b-6: constructor argument -> Literal validation on every entry path.
        macrocycle_mode=macrocycle_mode,
        gpu_id=resolved_gpu_id,
        flex_residues=resolved_flex_residues,
        scratch_policy=resolved_scratch_policy,
    )
    # P0a-4: set after the constructor block so the option stays an independent
    # hunk (the funnel options above are owned by P0a-2).
    config.posecheck_gate = posecheck_gate
    # P0a-2: real export switch - the runner must not produce the full-library
    # table at all when --no-report-all is given (no write-then-delete).
    config.report_all = bool(report_all)

    if not machine_stdout:
        console.print(
            f"[bold #D77757]启动 HTVS 三级漏斗筛选:[/] 受体={rec_id}, 库规模={n_ready} (中药双态={tcm_mode}), "
            f"引擎={resolved_engine.manifest.name}, 锚点={parsed_anchors or '无'}"
        )
        console.print(
            f"[dim]库清洗: heavy {min_heavy}-{max_heavy} · 去重={dedup} · Stage2 workers={prep_workers} "
            f"timeout={prep_timeout:.1f}s (超时 {prepared_lib.n_prep_timeout}) · "
            f"键长门禁={posecheck_gate}[/dim]"
        )
        _ph_desc = "关闭 (中性标准态)" if physiological_ph is None else f"{physiological_ph:.1f}"
        console.print(f"[dim]大环处理: {macrocycle_mode} · 生理 pH: {_ph_desc}[/dim]")
        _plip_desc = (
            f"Top-{plip_top_n} PLIP 相互作用分析"
            if enable_plip_tier3 and plip_top_n > 0
            else "关闭 (PLIP_* 列留空)"
        )
        _typed_desc = f" · typed 锚点={', '.join(typed_anchors)}" if anchor_mode == "typed" else ""
        console.print(f"[dim]锚点语义: {anchor_mode}{_typed_desc} · PLIP: {_plip_desc}[/dim]")
        console.print(
            f"[dim]P1.5 策略: strain_solvent={resolved_strain_solvent} · "
            f"ecr_profile={resolved_ecr_profile} · tcm_track={resolved_tcm_track} "
            f"(quota={resolved_tcm_quota:g})[/dim]"
        )
        if not no_tiered_funnel:
            console.print(
                f"[dim]漏斗上限: Tier1 max={2 if demo else int(tier1_max)} · Tier2 max={2 if demo else int(tier2_max)} · "
                f"全库打分表={'--report-all' if report_all else '--no-report-all'}[/dim]"
            )
            for tier_name, ratio, max_c in (
                ("tier1", tier1_ratio, 2 if demo else int(tier1_max)),
                ("tier2", tier2_ratio, 2 if demo else int(tier2_max)),
            ):
                if ratio >= 1.0:
                    console.print(
                        f"[#FFC107]提示: --{tier_name}-ratio 1.0 仍受 --{tier_name}-max {max_c} 限制；"
                        f"若候选数超过该上限将被截断（日志会告警），全库打分表请依赖 --report-all[/]"
                    )

    lib_ligands = {
        lid: registry.ligands[lid] for lid in prepared_lib.ligand_ids if lid in registry.ligands
    }

    def _jsonl_sink(record: dict[str, Any]) -> None:
        print(json.dumps(record, ensure_ascii=False), flush=True)

    with ScreenProgressManager(ui_out, is_interactive=False) as progress_mgr:
        runner = ScreeningRunner(
            config=config,
            receptor_pdbqt=rec_pdbqt,
            protein_pdb=rec_pdb,
            ligands=lib_ligands,
            prepared_library=prepared_lib,
            out_dir=out_dir,
            engine=resolved_engine,
            resume=resume_flag,
            cpu_per_job=cpu_per_job,
            callback=None if machine_stdout else progress_mgr.callback,
            event_sink=_jsonl_sink if jsonl_events else None,
            fail_fast_on_anomaly=bool(fail_fast_on_anomaly),
        )
        report = runner.run()

    fail_fast_info = getattr(getattr(runner, "_telemetry", None), "triggered_fail_fast", None)
    if report.full_library_export_error:
        rc_out = 1
    elif fail_fast_info is not None:
        rc_out = 3
    else:
        rc_out = 0

    if json_output:
        manifest_file = out_dir / "agent_manifest.json"
        if manifest_file.is_file():
            try:
                manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest_data = {}
        else:
            from ...analysis.telemetry import write_agent_manifest

            _, manifest_data = write_agent_manifest(out_dir, report)
        out_payload = {
            "ok": rc_out == 0,
            "exit_code": rc_out,
            "triggered_fail_fast": fail_fast_info,
            **manifest_data,
        }
        if not jsonl_events:
            print(json.dumps(out_payload, ensure_ascii=False, indent=2))
        else:
            _jsonl_sink({"event": "run.manifest", **out_payload})
        return rc_out

    if machine_stdout:
        return rc_out

    leaderboard_panel = render_screening_leaderboard(
        report.candidates,
        report.n_raw,
        report.n_ready,
        top_k=20,
        out_dir=out_dir,
    )
    console.print(leaderboard_panel)
    if fail_fast_info is not None:
        console.print(
            f"[bold #FF6B80]早停护栏触发 (--fail-fast-on-anomaly):[/] {fail_fast_info} "
            f"(详见 {out_dir / 'agent_manifest.json'})"
        )
        return 3
    # P0a-2: the full-library table is a hard delivery requirement when requested.
    if report.full_library_export_error:
        console.print(
            f"[bold #FF6B80]错误: 全库打分表导出失败 (--report-all): "
            f"{report.full_library_export_error}[/]"
        )
        console.print("[dim]交付包缺少 full_library_scores.csv；详见 export_status.json[/dim]")
        return 1
    if report.chemotype_export_error:
        console.print(f"[#FFC107]警告: 化学型留存率表导出失败: {report.chemotype_export_error}[/]")
    _full_desc = (
        "full_library_scores.csv"
        if config.report_all
        else "(已按 --no-report-all 跳过 full_library_scores.csv)"
    )
    console.print(f"[bold #4EBA65]✓ 筛选完成![/bold #4EBA65] 产出目录: {out_dir}")
    console.print(
        f"[dim]交付文件: agent_manifest.json · live_telemetry.json · funnel.csv · screening_results.csv · "
        f"{_full_desc} · funnel_by_chemotype.csv · conf.txt · receptor.pdbqt · poses/[/dim]"
    )
    return 0


# ---------------------------------------------------------------------------
# Click CLI Entrypoint
# ---------------------------------------------------------------------------


@click.command(name="screen", help="高通量虚拟筛选 (HTVS) 三级漏斗调度引擎")
@click.option(
    "--receptor",
    "-r",
    type=click.Path(path_type=Path),
    default=None,
    help="受体蛋白结构文件路径 (PDB / mmCIF / PDBQT)",
)
@click.option(
    "--library",
    "-l",
    type=click.Path(path_type=Path),
    default=None,
    help="待筛选小分子化合物库文件 (SMILES / SDF / CSV)",
)
@click.option(
    "--box-center",
    type=str,
    default=None,
    help="对接搜索盒中心坐标，格式: 'x,y,z' (例如 '15.2,24.8,-5.1')",
)
@click.option(
    "--box-size",
    type=str,
    default="22.5,22.5,22.5",
    help="对接搜索盒三维边长，格式: 'sx,sy,sz' 或单一数值 '22.5'",
)
@click.option(
    "--tcm-mode/--no-tcm-mode",
    default=True,
    help="是否启用中药单体双轨比对模式 (自动水解衍生苷元同屏比对，默认启用)",
)
@click.option(
    "--anchor-residues",
    type=str,
    default="",
    help="口袋关键药效团锚定残基列表，逗号分隔 (例如 'ASP25:A,THR80:A')",
)
@click.option(
    "--anchor-mode",
    type=click.Choice(ANCHOR_MODE_CHOICES, case_sensitive=False),
    default=DEFAULT_ANCHOR_MODE,
    show_default=True,
    help=(
        "锚点判定语义: contact=P0 4Å 重原子接触 (默认); hbond=必须形成氢键; "
        "typed=按 --anchor-typed 的 RES:CHAIN:TYPE 逐条判定 (需要 PLIP)"
    ),
)
@click.option(
    "--anchor-typed",
    type=str,
    default="",
    callback=resolve_anchor_typed_for_click,
    help=(
        "typed 锚点列表 (仅 --anchor-mode typed 生效)，逗号分隔，语法 RES:CHAIN:TYPE，"
        f"TYPE ∈ {'|'.join(ANCHOR_TYPED_KINDS)}；非法残基/类型在解析期报错 "
        "(例如 'GLU179:A:hbond,MET181:A:any')"
    ),
)
@click.option(
    "--enable-plip-tier3/--no-plip-tier3",
    default=True,
    show_default=True,
    help=(
        "Tier 3 对交付 Top-N 候选运行隔离 PLIP 子进程并写 PLIP_* 四列 (默认开启)；"
        "PLIP 不可用时降级 contact 并在 Alerts 写 PLIP_UNAVAILABLE，四列留空"
    ),
)
@click.option(
    "--plip-tier3-top-n",
    type=click.IntRange(min=0),
    default=None,
    help=(
        f"参与 PLIP 分析的 Tier-3 候选数上限 (默认 {DEFAULT_PLIP_TIER3_TOP_N}；"
        "0 等价于关闭，PLIP_* 列留空)"
    ),
)
@click.option(
    "--tier1-ratio",
    type=click.FloatRange(min=0.001, max=1.0),
    default=0.15,
    show_default=True,
    help="Tier 1 快速粗筛晋级比例 (按 SILE 排序)",
)
@click.option(
    "--tier1-affinity-ratio",
    type=click.FloatRange(min=0.0, max=1.0),
    default=0.15,
    show_default=True,
    help=(
        "Tier 1 亲和力轨晋级比例：晋级集合为 SILE Top X% ∪ Affinity Top Y% "
        "(0 表示退回单轨 SILE，复现 P0 行为)"
    ),
)
@click.option(
    "--sile-exponent",
    type=click.FloatRange(min=0.05, max=1.0),
    default=0.3,
    show_default=True,
    help="SILE 尺寸校正指数 (SILE = -ΔG / N_heavy^exp；默认 0.3 为历史值)",
)
@click.option(
    "--ecr-weights",
    type=str,
    default=None,
    help=(
        "ECR 指标权重 'm=w,...'；默认 affinity_mean=0.3,sile=0.3,cnn_score=0.2,"
        "anchor_match_ratio=0.2。未知指标名告警后忽略、权重自动归一化；"
        "affinity_corrected 为可选指标（张力惩罚后的 affinity_mean，与其同时计入会重复计权）"
    ),
)
@click.option(
    "--ecr-sigma",
    type=click.FloatRange(min=0.001, max=1_000_000.0),
    default=None,
    help="ECR 衰减尺度 sigma_r；默认 max(1.0, 0.05·N) 保持 P0 行为（是否调 0.10·N 由外部标尺实测决定）",
)
@click.option(
    "--ecr-sigma-fraction",
    type=click.FloatRange(min=0.001, max=1.0),
    default=None,
    help="默认 sigma 规则中的 N 系数（默认 0.05 = P0；供外部标尺对照 0.10 时使用）",
)
@click.option(
    "--tier1-exhaustiveness",
    type=click.IntRange(min=1, max=64),
    default=None,
    help=(
        "Tier 1 快速粗筛的搜索深度 (1-64；未给出时按 --tier1-fast/默认解析)。"
        "Uni-Dock 上 <=4 映射 fast、5..16 映射 balance；深度越大越慢"
    ),
)
@click.option(
    "--tier1-fast",
    is_flag=True,
    default=False,
    help="等价于 --tier1-exhaustiveness 4（P0 的快速档，百万级库用；与本档默认行为一致）",
)
@click.option(
    "--strain-mode",
    type=click.Choice(STRAIN_MODE_CHOICES, case_sensitive=False),
    default=DEFAULT_STRAIN_MODE,
    show_default=True,
    help=(
        "张力判定策略: penalty=超阈值只用修正后亲和力惩罚、仅超硬上限才否决 (默认), "
        "veto=P0 行为 (超阈值即否决)"
    ),
)
@click.option(
    "--strain-hard-cap",
    type=click.FloatRange(min=0.1),
    default=None,
    help="penalty 模式的绝对否决上限 (kcal/mol)；默认 2×--strain-threshold (=16)",
)
@click.option(
    "--strain-threshold-chemotype",
    type=str,
    default="",
    help=(
        '按化学型覆盖张力阈值，格式 "glycoside=20,aglycone=10" '
        "(可选 plain/glycoside/aglycone/macrocycle；未列出的化学型回落全局阈值)"
    ),
)
@click.option(
    "--tier2-ratio",
    type=click.FloatRange(min=0.001, max=1.0),
    default=0.02,
    show_default=True,
    help="Tier 2 平衡精筛晋级比例 (按收敛性与张力能过滤)",
)
@click.option(
    "--no-tiered-funnel",
    is_flag=True,
    default=False,
    help="关闭三级级联漏斗，所有 Tier 1 打分分子直接进入单层交付 (不做比例裁剪)",
)
@click.option(
    "--tier1-max",
    type=click.IntRange(min=1),
    default=1000,
    show_default=True,
    help="Tier 1 最多保留候选数上限 (与 --tier1-ratio 取小；ratio 1.0 时仍受此限制)",
)
@click.option(
    "--tier2-max",
    type=click.IntRange(min=1),
    default=100,
    show_default=True,
    help="Tier 2 最多保留候选数上限 (与 --tier2-ratio 取小；ratio 1.0 时仍受此限制)",
)
@click.option(
    "--report-all/--no-report-all",
    "report_all",
    default=True,
    show_default=True,
    help="始终导出全库打分表 full_library_scores.csv (每个已打分配体一行，不受漏斗裁剪影响；默认开启)",
)
@click.option(
    "--seeds",
    type=str,
    default="",
    show_default=False,
    help="Tier 2 多 seed 随机种子列表，逗号分隔（留空或填 auto 时默认由操作系统 CSPRNG 生成 3 个唯一种子）",
)
@click.option(
    "--strain-threshold",
    type=float,
    default=8.0,
    show_default=True,
    help="配体内部构象张力能惩罚上限 (kcal/mol)",
)
@click.option(
    "--engine",
    "-e",
    type=str,
    default="auto",
    show_default=True,
    help="对接计算引擎 (auto: GPU 可用时自动首选 unidock，否则 vina)",
)
@click.option(
    "--cpu",
    "-c",
    type=click.IntRange(min=1),
    default=None,
    help="分配的总 CPU 逻辑核心数 (默认自动探测系统最大核心)",
)
@click.option(
    "--cpu-per-job",
    type=click.IntRange(min=1),
    default=2,
    show_default=True,
    help="每个 Worker 进程分配的 CPU 线程数",
)
@click.option(
    "--resume/--no-resume",
    default=None,
    help="是否从断点文件 checkpoint.jsonl 恢复筛选 (默认自动检测是否存在)",
)
@click.option(
    "--out",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="筛选产出与交付包目录 (默认在 data_dir/screens/screen_<timestamp>)",
)
@click.option(
    "--enable-gnina-rescore/--no-gnina-rescore",
    default=True,
    show_default=True,
    help="Tier 3 中是否启用 GNINA CNN 正交重打分 (需 GNINA 可用)",
)
@click.option(
    "--demo",
    "-d",
    is_flag=True,
    default=False,
    help="使用内置 1HSG 蛋白酶与上市药物库运行端到端演示",
)
@click.option(
    "--non-interactive",
    is_flag=True,
    default=False,
    help="非交互/无头模式：跳过所有终端提问，参数不全直接报错退出",
)
# ---- P0a-4 / P0a-5 options (kept at the end of the block; see run_screen_headless) ----
@click.option(
    "--posecheck-gate",
    type=click.Choice(POSECHECK_GATE_CHOICES, case_sensitive=False),
    default="error",
    show_default=True,
    help=(
        "PoseCheck 键长门禁: error=存在异常键长(如 19 Å 断键)的候选不进 Tier3/最终表, "
        "warn=仅写入 Alerts 不拦截"
    ),
)
@click.option(
    "--prep-workers",
    type=click.IntRange(min=1),
    default=None,
    help=(
        "配体库 Stage 2 (3D 构象生成) 并行 fork 槽数, 每个分子独立 watchdog; "
        f"默认 min(cpu, 32) 或 ${PREP_WORKERS_ENV}"
    ),
)
@click.option(
    "--prep-timeout",
    type=click.FloatRange(min=0.0),
    default=None,
    help=(
        "单个分子 3D 构象生成超时秒数, 超时子进程被终止并计入 prep_timeout "
        f"(仅 --prep-workers > 1 生效); 默认 60 或 ${PREP_TIMEOUT_ENV}"
    ),
)
@click.option(
    "--min-heavy",
    type=click.IntRange(min=1),
    default=3,
    show_default=True,
    help="配体重原子数下限 (库清洗过滤)",
)
@click.option(
    "--max-heavy",
    type=click.IntRange(min=1),
    default=120,
    show_default=True,
    help="配体重原子数上限 (库清洗过滤)",
)
@click.option(
    "--dedup",
    type=click.Choice(DEDUP_CHOICES, case_sensitive=False),
    default="inchikey",
    show_default=True,
    help="InChIKey 去重 (与 TCM 模式无关, 保留来源列表); none=跳过",
)
# ---- P0b-6 / P0b-7 options (macrocycle routing + physiological pH) ----
@click.option(
    "--macrocycle-mode",
    type=click.Choice(MACROCYCLE_MODE_CHOICES, case_sensitive=False),
    default=DEFAULT_MACROCYCLE_MODE,
    show_default=True,
    help=(
        "大环配体处理: rigid=刚性环准备(兼容 Uni-Dock/GNINA/PoseBusters), "
        "flexible=Meeko 柔性环(仅 Vina), auto-split=非大环走 GPU、大环单独记账(默认)"
    ),
)
@click.option(
    "--physiological-ph",
    type=click.FloatRange(min=0.0, max=14.0),
    default=DEFAULT_PHYSIOLOGICAL_PH,
    show_default=True,
    help="配体库按生理 pH 质子化 (默认 7.4); 保留中性标准态请用 --no-ph-correction",
)
@click.option(
    "--no-ph-correction",
    is_flag=True,
    default=False,
    help="关闭 pH 7.4 质子化, 保留中性标准态 (与 --physiological-ph 同时给出时本开关优先)",
)
# ---- P1.5 options (MD-feedback §9.2) ----
@click.option(
    "--strain-solvent",
    type=click.Choice(STRAIN_SOLVENT_CHOICES, case_sensitive=False),
    default=DEFAULT_STRAIN_SOLVENT,
    show_default=True,
    help="张力能溶剂模型: obc2=隐式溶剂(无OpenMM自动退为soft), soft=糖苷/多羟基软豁免, none=纯真空MMFF94s",
)
@click.option(
    "--anchor-motifs",
    type=str,
    default="",
    callback=resolve_anchor_motifs_for_click,
    help=(
        "多齿协同 PLIP 药效团组 (';' 分隔组, '+' 协同AND, '|' 可替代OR), "
        "如 'hinge=GLU179:A+MET181:A:hbond;cat=LYS131:A|ASP247:A:any'"
    ),
)
@click.option(
    "--ecr-profile",
    type=click.Choice(ECR_PROFILE_CHOICES, case_sensitive=False),
    default=None,
    help="OOD 感知 ECR 权重预设 (default|natural-product|kinase; --tcm-mode 默认 natural-product)",
)
@click.option(
    "--tcm-track",
    type=click.Choice(TCM_TRACK_CHOICES, case_sensitive=False),
    default=DEFAULT_TCM_TRACK,
    show_default=True,
    help="TCM 糖苷原型 vs 苷元赛道竞争模式: dual|glycoside|aglycone",
)
@click.option(
    "--tcm-track-quota",
    type=click.FloatRange(min=0.0, max=1.0),
    default=None,
    help="dual 模式下糖苷赛道保底配额比例 (0-1; --tcm-mode 默认 0.5)",
)
@click.option(
    "--gpu-id",
    type=str,
    default=None,
    callback=lambda ctx, param, value: parse_gpu_id(value),
    help="多租户 GPU 隔离 ID (如 0 或 0,1; 写入 CUDA_VISIBLE_DEVICES)",
)
@click.option(
    "--flex-residues",
    type=str,
    default=None,
    help="柔性侧链对接残基列表 (如 'A:181,A:247', 最多 10 个)",
)
@click.option(
    "--json",
    "json_output",
    is_flag=True,
    default=False,
    help="以纯净 JSON 格式向 stdout 输出完整 agent_manifest 与诊断处方 (禁用终端 ANSI 进度面板)",
)
@click.option(
    "--jsonl-events",
    is_flag=True,
    default=False,
    help="运行期间向 stdout 流式输出逐行 JSONL 遥测与异常事件 (供外部 Agent 实时监控)",
)
@click.option(
    "--fail-fast-on-anomaly",
    is_flag=True,
    default=False,
    help="当早期样本 (≥50) 对接失败率 > 50% 时自动优雅早停并输出诊断处方 (退出码 3)",
)
@click.option(
    "--scratch-policy",
    type=click.Choice(SCRATCH_POLICIES, case_sensitive=False),
    default=DEFAULT_SCRATCH_POLICY,
    show_default=True,
    help=(
        "中间临时小文件治理策略: compact=流式归档 MODEL 1 至 intermediate_poses.jsonl.gz 并清理临时目录 (默认), "
        "keep=保留全量 tier1/tier2 临时目录, purge=直接清理临时目录不写压缩归档"
    ),
)
def screen_cli(
    receptor: Path | None,
    library: Path | None,
    box_center: str | None,
    box_size: str,
    tcm_mode: bool,
    anchor_residues: str,
    anchor_mode: str,
    anchor_typed: str,
    enable_plip_tier3: bool,
    plip_tier3_top_n: int | None,
    tier1_ratio: float,
    tier1_affinity_ratio: float,
    sile_exponent: float,
    tier1_exhaustiveness: int | None,
    tier1_fast: bool,
    ecr_weights: str | None,
    ecr_sigma: float | None,
    ecr_sigma_fraction: float | None,
    tier2_ratio: float,
    no_tiered_funnel: bool,
    tier1_max: int,
    tier2_max: int,
    report_all: bool,
    seeds: str,
    strain_threshold: float,
    strain_mode: str,
    strain_hard_cap: float | None,
    strain_threshold_chemotype: str,
    engine: str,
    cpu: int | None,
    cpu_per_job: int,
    resume: bool | None,
    out: Path | None,
    enable_gnina_rescore: bool,
    demo: bool,
    non_interactive: bool,
    posecheck_gate: str,
    prep_workers: int | None,
    prep_timeout: float | None,
    min_heavy: int,
    max_heavy: int,
    dedup: str,
    macrocycle_mode: str,
    physiological_ph: float,
    no_ph_correction: bool,
    strain_solvent: str,
    anchor_motifs: list[str],
    ecr_profile: str | None,
    tcm_track: str,
    tcm_track_quota: float | None,
    gpu_id: str | None,
    flex_residues: str | None,
    json_output: bool,
    jsonl_events: bool,
    fail_fast_on_anomaly: bool,
    scratch_policy: str,
) -> int:
    """Click entrypoint for `/screen` command."""
    try:
        if non_interactive and not demo:
            if not receptor:
                if json_output:
                    print(
                        json.dumps(
                            {
                                "ok": False,
                                "exit_code": 2,
                                "error": "非交互模式必须提供 --receptor 参数",
                            },
                            ensure_ascii=False,
                        )
                    )
                else:
                    console.print("[bold #FF6B80]错误: 非交互模式必须提供 --receptor 参数[/]")
                sys.exit(2)
            if not library:
                if json_output:
                    print(
                        json.dumps(
                            {
                                "ok": False,
                                "exit_code": 2,
                                "error": "非交互模式必须提供 --library 参数",
                            },
                            ensure_ascii=False,
                        )
                    )
                else:
                    console.print("[bold #FF6B80]错误: 非交互模式必须提供 --library 参数[/]")
                sys.exit(2)

        if (
            non_interactive
            or json_output
            or jsonl_events
            or (receptor and library)
            or (demo and not sys.stdin.isatty())
        ):
            rc = run_screen_headless(
                receptor_path=receptor,
                library_path=library,
                box_center_str=box_center,
                box_size_str=box_size,
                tcm_mode=tcm_mode,
                anchor_residues_str=anchor_residues,
                anchor_mode=anchor_mode,
                anchor_typed=anchor_typed,
                enable_plip_tier3=enable_plip_tier3,
                plip_tier3_top_n=plip_tier3_top_n,
                tier1_ratio=tier1_ratio,
                tier2_ratio=tier2_ratio,
                tier1_affinity_ratio=tier1_affinity_ratio,
                sile_exponent=sile_exponent,
                ecr_weights=ecr_weights,
                ecr_sigma=ecr_sigma,
                ecr_sigma_fraction=ecr_sigma_fraction,
                # P1-10: Tier-1 search depth.  Forwarded as given (``None`` =
                # "not supplied") so the resolver - not click - decides the
                # precedence between --tier1-fast and the explicit depth.
                tier1_exhaustiveness=tier1_exhaustiveness,
                tier1_fast=tier1_fast,
                seeds_str=seeds,
                strain_threshold=strain_threshold,
                strain_mode=strain_mode,
                strain_hard_cap_kcal=strain_hard_cap,
                strain_threshold_overrides=strain_threshold_chemotype,
                engine_name=engine,
                cpu=cpu,
                cpu_per_job=cpu_per_job,
                resume=resume,
                out_dir=out,
                enable_gnina_rescore=enable_gnina_rescore,
                demo=demo,
                no_tiered_funnel=no_tiered_funnel,
                tier1_max=tier1_max,
                tier2_max=tier2_max,
                report_all=report_all,
                posecheck_gate=posecheck_gate,
                prep_workers=prep_workers,
                prep_timeout=prep_timeout,
                min_heavy=min_heavy,
                max_heavy=max_heavy,
                dedup=dedup,
                macrocycle_mode=macrocycle_mode,
                physiological_ph=physiological_ph,
                no_ph_correction=no_ph_correction,
                strain_solvent=strain_solvent,
                anchor_motifs=anchor_motifs,
                ecr_profile=ecr_profile,
                tcm_track=tcm_track,
                tcm_track_quota=tcm_track_quota,
                gpu_id=gpu_id,
                flex_residues=flex_residues,
                json_output=json_output,
                jsonl_events=jsonl_events,
                fail_fast_on_anomaly=fail_fast_on_anomaly,
                scratch_policy=scratch_policy,
            )
            if rc != 0:
                sys.exit(rc)
            return rc

        rc = run_screen_interactive(
            demo=demo,
            out=out,
            cpu=cpu,
            cpu_per_job=cpu_per_job,
            no_tiered_funnel=no_tiered_funnel,
            tier1_max=tier1_max,
            tier2_max=tier2_max,
            report_all=report_all,
            posecheck_gate=posecheck_gate,
            strain_mode=strain_mode,
            strain_hard_cap_kcal=strain_hard_cap,
            strain_threshold_overrides=strain_threshold_chemotype,
            prep_workers=prep_workers,
            prep_timeout=prep_timeout,
            min_heavy=min_heavy,
            max_heavy=max_heavy,
            dedup=dedup,
            macrocycle_mode=macrocycle_mode,
            physiological_ph=physiological_ph,
            no_ph_correction=no_ph_correction,
            tier1_affinity_ratio=tier1_affinity_ratio,
            sile_exponent=sile_exponent,
            ecr_weights=ecr_weights,
            ecr_sigma=ecr_sigma,
            ecr_sigma_fraction=ecr_sigma_fraction,
            tier1_exhaustiveness=tier1_exhaustiveness,
            tier1_fast=tier1_fast,
            anchor_mode=anchor_mode,
            anchor_typed=anchor_typed,
            enable_plip_tier3=enable_plip_tier3,
            plip_tier3_top_n=plip_tier3_top_n,
            strain_solvent=strain_solvent,
            anchor_motifs=anchor_motifs,
            ecr_profile=ecr_profile,
            tcm_track=tcm_track,
            tcm_track_quota=tcm_track_quota,
            gpu_id=gpu_id,
            flex_residues=flex_residues,
            scratch_policy=scratch_policy,
        )
        if rc != 0:
            sys.exit(rc)
        return rc

    except (KeyboardInterrupt, EOFError):
        console.print("\n[bold #FFC107]操作已取消 (User Cancelled)[/bold #FFC107]")
        sys.exit(130)
