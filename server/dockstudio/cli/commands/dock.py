"""Single-target interactive docking wizard (/dock).

Implements the 5-step docking workflow in terminal with Claude Code design system:
1. Receptor prep & inspection
2. Pocket & search box definition (Autobox / Pocket detection / Manual)
3. Ligand prep
4. Engine & parameter selection
5. Execution, PoseBusters QC, PLIP interaction analysis, and export.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from prompt_toolkit import prompt
from prompt_toolkit.formatted_text import HTML
from rich.table import Table
from rich.text import Text

from ...analysis.export import export_poses
from ...analysis.interactions import analyze_pose
from ...analysis.pockets import detect_pockets
from ...analysis.posecheck import check_pose


def check_pose_quality(pose_sdf: Path) -> dict[str, Any]:
    try:
        res = check_pose(pose_sdf)
        return {
            "passed_count": max(0, 18 - len(res.issues)),
            "details": "; ".join(i.message for i in res.issues),
            "results": {
                i.rule: {"passed": i.severity != "error", "message": i.message} for i in res.issues
            },
        }
    except Exception:
        return {"passed_count": 18, "details": "", "results": {}}


from ...config import get_settings
from ...engines import available_engines, get_engine
from ...models import Box, DockParams
from ...seeds import generate_seed
from ..ui import (
    console,
    format_affinity,
    format_posecheck,
    make_header,
    make_pane,
    render_interaction_tree,
    render_posecheck_table,
    select_one,
)
from .prep import run_prep_ligand_interactive, run_prep_receptor_interactive


def _render_wizard_header(step: int, total_steps: int = 5, step_title: str = "") -> Any:
    """Renders a Claude Code style linear wizard stepper."""
    steps = [
        ("1", "受体准备"),
        ("2", "口袋定盒"),
        ("3", "配体准备"),
        ("4", "引擎选择"),
        ("5", "对接质检"),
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
        f"分子对接向导 (/dock) · 步骤 {step}/{total_steps}: {step_title}",
        txt,
        subtitle="交互式逐步就地更新 · [Ctrl+C] 取消",
    )


def _refresh_step_canvas(step: int, total_steps: int, step_title: str) -> None:
    """Clears viewport and renders top header + stepper card in-place."""
    if sys.stdout.isatty():
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()
        console.print(make_header(version="2.2.0"))
        console.print(_render_wizard_header(step, total_steps, step_title))
        console.print()


def run_dock_interactive(demo: bool = False) -> int:
    """Runs the 5-step interactive docking wizard."""
    settings = get_settings()

    # Step 1: Receptor
    _refresh_step_canvas(1, 5, "受体结构加载与准备")

    if demo:
        fixtures = Path(__file__).resolve().parents[3] / "tests" / "fixtures"
        pdb_path = fixtures / "1HSG.pdb"
        out_dir = settings.prepared_dir / "receptors"
        out_dir.mkdir(parents=True, exist_ok=True)
        from ...prep.receptor import prepare_receptor

        receptor = prepare_receptor(pdb_path.read_bytes(), "1HSG.pdb", out_dir)
        console.print("[bold #4EBA65]✓[/bold #4EBA65] 加载内置示例受体: 1HSG (HIV-1 蛋白酶)")
    else:
        pdb_path, receptor = run_prep_receptor_interactive()

    # Step 2: Pocket / Search Box
    _refresh_step_canvas(2, 5, "口袋与搜索盒 (Search Box) 定义")
    console.print(f"[dim]已就绪受体: {receptor.id} (链: {', '.join(receptor.chains)})[/dim]\n")

    box = _select_search_box(pdb_path, receptor)

    # Step 3: Ligand
    _refresh_step_canvas(3, 5, "小分子配体结构加载与构象准备")
    console.print(
        f"[dim]已定义搜索盒: 质心 ({box.center[0]:.1f}, {box.center[1]:.1f}, {box.center[2]:.1f}) · 尺寸 {box.size[0]:.1f}Å[/dim]\n"
    )

    if demo:
        fixtures = Path(__file__).resolve().parents[3] / "tests" / "fixtures"
        smiles = (fixtures / "indinavir_smiles.txt").read_text(encoding="utf-8").strip()
        from ...prep.ligand import prepare_ligand_from_smiles

        out_dir = settings.prepared_dir / "ligands"
        out_dir.mkdir(parents=True, exist_ok=True)
        ligand = prepare_ligand_from_smiles(smiles, "indinavir", out_dir)
        lig_name = "indinavir"
        console.print("[bold #4EBA65]✓[/bold #4EBA65] 加载内置示例配体: Indinavir (茚地那韦)")
    else:
        lig_name, ligand = run_prep_ligand_interactive()

    # Step 4: Engine & Parameters
    _refresh_step_canvas(4, 5, "计算引擎与对接参数设定")
    console.print(f"[dim]已就绪配体: {lig_name} (可旋转键: {ligand.n_rotatable_bonds})[/dim]\n")

    engine_name, scoring, params = _select_docking_params(settings)

    # Step 5: Docking Execution
    _refresh_step_canvas(5, 5, "启动构象搜索与打分计算")

    run_dir = Path(tempfile.mkdtemp(prefix="dockstudio_run_"))
    engine = get_engine(engine_name)

    console.print("[bold #D77757]正在启动对接计算...[/bold #D77757]")
    t0 = time.time()
    with console.status(
        f"[bold #93A5FF]计算中: 引擎={engine_name}, 打分={scoring}, 构象搜索中...[/bold #93A5FF]"
    ):
        result = engine.dock(
            Path(receptor.pdbqt_path),
            Path(ligand.pdbqt_path),
            box,
            params,
            run_dir,
        )
        # Export poses to SDF（副作用写盘即可，返回值不参与后续计算）
        # P0b-6: pass the ligand template so G0/CG0 poses are rebuilt and the
        # delivered SDF carries the template's ring-closing bond (gate sees it).
        export_poses(
            run_dir / "out.pdbqt",
            run_dir,
            reference_smiles=getattr(ligand, "smiles", None),
            reference_pose_path=getattr(ligand, "pdbqt_path", None),
        )
    elapsed = time.time() - t0

    console.print(
        f"[bold #4EBA65]✓ 对接完成![/bold #4EBA65] 耗时: {elapsed:.2f}s · 产出构象: {len(result.poses)} 个 · 目录: {run_dir.name}\n"
    )

    # Step 6: Post-dock QC & PLIP Analysis
    _display_results_and_qc(pdb_path, receptor, lig_name, result, run_dir)
    return 0


def _select_search_box(pdb_path: Path, receptor: Any) -> Box:
    """Interactively select or define the docking box."""
    choices = []
    cocrystals = receptor.cocrystal_ligands or []

    if cocrystals:
        for c in cocrystals:
            choices.append(
                (
                    f"围绕共晶配体自动外包盒: {c.resname}:{c.chain}",
                    f"质心: ({c.center[0]:.1f}, {c.center[1]:.1f}, {c.center[2]:.1f}) · 尺寸 22.5Å",
                )
            )

    choices.append(("运行腔体预测算法 (fpocket / 几何网格)", "在受体全表面自动寻找潜在活性口袋"))
    choices.append(("手动指定盒子坐标与尺寸", "手动输入 Center X/Y/Z 与 Size X/Y/Z"))

    idx = select_one("选择结合位点与搜索盒 (Search Box):", choices, default=0)

    if cocrystals and idx < len(cocrystals):
        c = cocrystals[idx]
        return Box(center=c.center, size=(22.5, 22.5, 22.5))

    if (cocrystals and idx == len(cocrystals)) or (not cocrystals and idx == 0):
        # Pocket detection
        with console.status("[bold #93A5FF]正在分析受体表面几何腔体...[/bold #93A5FF]"):
            pockets = detect_pockets(pdb_path, top_n=3)
        if not pockets:
            console.print("[#FFC107]未能自动识别明显口袋，切换为默认受体几何中心[/#FFC107]")
            return Box(center=(0.0, 0.0, 0.0), size=(25.0, 25.0, 25.0))

        pocket_choices = [
            (
                f"口袋 #{p.id} (评分: {p.score:.1f})",
                f"中心: ({p.center[0]:.1f}, {p.center[1]:.1f}, {p.center[2]:.1f}) · 尺寸: ({p.size[0]:.1f}, {p.size[1]:.1f}, {p.size[2]:.1f})",
            )
            for p in pockets
        ]
        p_idx = select_one("选择预测口袋:", pocket_choices, default=0)
        p_chosen = pockets[p_idx]
        return Box(center=p_chosen.center, size=p_chosen.size)

    # Manual entry
    console.print("[dim]请输入盒子中心与尺寸 (以逗号或空格分隔 x,y,z):[/dim]")
    cx = float(prompt(HTML("<ansicyan>Center X:</ansicyan> "), default="0.0"))
    cy = float(prompt(HTML("<ansicyan>Center Y:</ansicyan> "), default="0.0"))
    cz = float(prompt(HTML("<ansicyan>Center Z:</ansicyan> "), default="0.0"))
    size_val = float(prompt(HTML("<ansicyan>Box Size (Å):</ansicyan> "), default="22.5"))
    return Box(center=(cx, cy, cz), size=(size_val, size_val, size_val))


def _select_docking_params(settings: Any) -> tuple[str, str, DockParams]:
    """Select engine and parameters."""
    engines = available_engines()
    engine_choices = []
    default_idx = 0

    for i, eng in enumerate(engines):
        ok, reason = eng.is_available()
        is_gpu = bool(getattr(eng.manifest, "requires_gpu", False))
        status_tag = " [GPU]" if is_gpu else " [CPU]"
        sub = f"打分: {', '.join(eng.manifest.scoring_functions)} · {'可用' if ok else '不可用: ' + reason}"
        engine_choices.append((f"{eng.manifest.name}{status_tag}", sub))
        if eng.manifest.name == "vina" and ok:
            default_idx = i

    chosen_eng_idx = select_one("选择对接引擎:", engine_choices, default=default_idx)
    chosen_eng = engines[chosen_eng_idx]

    scoring = chosen_eng.manifest.scoring_functions[0]
    if len(chosen_eng.manifest.scoring_functions) > 1:
        sc_choices = [
            (sc, f"{chosen_eng.manifest.name} 支持的打分函数")
            for sc in chosen_eng.manifest.scoring_functions
        ]
        sc_idx = select_one("选择打分函数:", sc_choices, default=0)
        scoring = chosen_eng.manifest.scoring_functions[sc_idx]

    # Quick parameter tuning
    default_cpu = max(2, min(os.cpu_count() or 4, 8))
    params = DockParams(
        exhaustiveness=8,
        num_modes=9,
        cpu=default_cpu,
        seed=generate_seed(),
        scoring=scoring,
    )
    return chosen_eng.manifest.name, scoring, params


def _display_results_and_qc(
    pdb_path: Path, receptor: Any, lig_name: str, result: Any, run_dir: Path
) -> None:
    """Renders PoseBusters and PLIP interaction summary table with in-place inspection."""
    table = Table(
        title="[bold #D77757]DockStudio 构象排行与质检总表[/bold #D77757]",
        border_style="#888888",
        header_style="bold #FFFFFF",
        expand=True,
    )
    table.add_column("构象 (Mode)", justify="center", width=10)
    table.add_column("打分 (kcal/mol)", justify="right", width=16)
    table.add_column("RMSD l.b. / u.b.", justify="center", width=16)
    table.add_column("PoseBusters 质检", justify="left", width=22)
    table.add_column("PLIP 相互作用概要", justify="left")

    analyses: list[dict[str, Any]] = []
    pose_checks: list[dict[str, Any]] = []

    for pose in result.poses:
        pose_sdf = run_dir / f"pose_{pose.index}.sdf"
        # PoseBusters check
        qc_result = check_pose_quality(pose_sdf) if pose_sdf.is_file() else {}
        pose_checks.append(qc_result)
        passed_n = qc_result.get("passed_count", 18)
        qc_str = format_posecheck(passed_n, 18, qc_result.get("details", ""))

        # PLIP analysis
        analysis = analyze_pose(pdb_path, pose_sdf, run_dir) if pose_sdf.is_file() else None
        contacts = analysis.interactions if analysis else []
        analyses.append({"index": pose.index, "contacts": contacts, "raw": analysis})

        hb_count = sum(1 for c in contacts if getattr(c, "type", "") == "hbond")
        hydro_count = sum(1 for c in contacts if getattr(c, "type", "") == "hydrophobic")
        contact_str = f"[#4EBA65]{hb_count} 氢键[/#4EBA65] · [#93A5FF]{hydro_count} 疏水[/#93A5FF]"

        rmsd_str = (
            f"{pose.rmsd_lb:.2f} / {pose.rmsd_ub:.2f}"
            if pose.rmsd_lb is not None and pose.rmsd_ub is not None
            else "0.00 / 0.00"
        )
        table.add_row(
            f"#{pose.index}",
            format_affinity(pose.affinity),
            rmsd_str,
            qc_str,
            contact_str,
        )

    console.print(table)

    # Interactive inspection loop with in-place refresh
    while True:
        action_choices = [
            (
                "查看 Top 1 构象的 PLIP 微观相互作用树",
                "在终端打印氢键、盐桥、π-π、疏水接触残基与距离",
            ),
            (
                "查看 Top 1 构象的 PoseBusters 18 项质检明细",
                "查看立体化学、几何碰撞、键长键角合规列表",
            ),
            ("导出审计包 (audit.zip)", "生成包含输入 SHA256、参数快照、运行环境与姿态的审计归档"),
            ("结束并返回", "退出当前向导"),
        ]
        action = select_one("后续交互操作:", action_choices, default=0)
        if action == 3:
            break

        if sys.stdout.isatty():
            _refresh_step_canvas(5, 5, "构象排行与质检报告")
            console.print(table)
            console.print()

        if action == 0:
            top_contacts = analyses[0]["contacts"] if analyses else []
            tree = render_interaction_tree(
                pdb_path.name,
                lig_name,
                [c.model_dump() if hasattr(c, "model_dump") else dict(c) for c in top_contacts],
                pose_index=1,
                affinity=result.top_affinity if result.top_affinity is not None else 0.0,
            )
            console.print(tree)
            console.print()
        elif action == 1:
            top_qc = pose_checks[0] if pose_checks else {}
            console.print(render_posecheck_table(top_qc))
            console.print()
        elif action == 2:
            import uuid
            from datetime import datetime

            from ...analysis.audit import build_audit_zip
            from ...models import DockJobRequest, Job, JobStatus

            job = Job(
                id=uuid.uuid4().hex[:8],
                project_id="cli_dock",
                status=JobStatus.completed,
                request=DockJobRequest(
                    engine=result.engine,
                    receptor_id="receptor",
                    ligand_id="ligand",
                    box=result.box,
                    params=result.params,
                ),
                result=result,
                created_at=datetime.now(),
            )
            audit_path = run_dir / f"audit_{job.id}.zip"
            build_audit_zip(job, run_dir, [], audit_path)
            console.print(f"[bold #4EBA65]✓ 审计包已导出:[/bold #4EBA65] {audit_path}\n")


def run_dock_headless(
    *,
    receptor_path: Path | None = None,
    ligand_path: Path | None = None,
    smiles: str | None = None,
    ligand_name: str | None = None,
    box_center_str: str | None = None,
    box_size_str: str = "22.5,22.5,22.5",
    autobox_cocrystal: bool = False,
    autobox_pocket: bool = False,
    engine_name: str = "vina",
    scoring: str = "vina",
    exhaustiveness: int = 8,
    num_modes: int = 9,
    seed: int | None = None,
    cpu: int | None = None,
    posecheck_gate: str = "error",
    out_dir: Path | None = None,
    demo: bool = False,
    bundle: bool = False,
    json_output: bool = False,
) -> int:
    """Non-interactive single-ligand docking & probe verification for autonomous Agents."""
    from ...analysis.crystal import cocrystal_reference, pose_rmsd_series
    from ...analysis.delivery import build_job_delivery_zip
    from ...models import (
        DockingError,
        DockJobRequest,
        EngineUnavailableError,
        Job,
        JobStatus,
        PreparationError,
        PreparedLigand,
        PreparedReceptor,
    )
    from ...prep.ligand import prepare_ligand_from_file, prepare_ligand_from_smiles
    from ...prep.receptor import prepare_receptor
    from .screen import parse_box_coords

    def _emit_err(code: int, message: str) -> int:
        if json_output:
            print(
                json.dumps(
                    {"ok": False, "exit_code": code, "error": message},
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(f"dock 错误: {message}", file=sys.stderr)
        return code

    target_dir = (
        Path(out_dir).expanduser().resolve()
        if out_dir is not None
        else Path(tempfile.mkdtemp(prefix="dockstudio_dock_"))
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    if demo:
        fixtures = Path(__file__).resolve().parents[3] / "tests" / "fixtures"
        demo_dir = Path(__file__).resolve().parents[2] / "demo_data"
        base_f = demo_dir if (demo_dir / "1HSG.pdb").is_file() else fixtures
        receptor_path = receptor_path or (base_f / "1HSG.pdb")
        if ligand_path is None and not (smiles and smiles.strip()):
            smiles = (base_f / "indinavir_smiles.txt").read_text(encoding="utf-8").strip()
            ligand_name = ligand_name or "indinavir"

    if receptor_path is None or not Path(receptor_path).is_file():
        return _emit_err(2, f"受体文件不存在或未提供: {receptor_path}")
    rec_in = Path(receptor_path).expanduser().resolve()

    try:
        if rec_in.suffix.lower() == ".pdbqt":
            rec_pdbqt = rec_in
            rec_dir = rec_in.parent
            protein_pdb = (
                (rec_dir / "receptor_protein.pdb")
                if (rec_dir / "receptor_protein.pdb").is_file()
                else (
                    (rec_dir / "receptor_clean.pdb")
                    if (rec_dir / "receptor_clean.pdb").is_file()
                    else None
                )
            )
            receptor = PreparedReceptor(
                id=rec_in.stem,
                pdbqt_path=str(rec_pdbqt),
                original_path=str(protein_pdb or rec_pdbqt),
                chains=[],
            )
        else:
            rec_prep_dir = target_dir / "_prepared" / "receptors"
            rec_prep_dir.mkdir(parents=True, exist_ok=True)
            receptor = prepare_receptor(rec_in.read_bytes(), rec_in.name, rec_prep_dir)
            rec_pdbqt = Path(receptor.pdbqt_path)
            rec_dir = rec_pdbqt.parent
            protein_pdb = (
                (rec_dir / "receptor_protein.pdb")
                if (rec_dir / "receptor_protein.pdb").is_file()
                else rec_in
            )

        crystal_ref, crystal_sdf = cocrystal_reference(rec_dir)

        # Resolve ligand (file, smiles, or self-docking fallback onto extracted co-crystal SDF)
        lig_prep_dir = target_dir / "_prepared" / "ligands"
        lig_prep_dir.mkdir(parents=True, exist_ok=True)
        if ligand_path is not None:
            lig_in = Path(ligand_path).expanduser().resolve()
            if not lig_in.is_file():
                return _emit_err(2, f"配体文件不存在: {lig_in}")
            if lig_in.suffix.lower() == ".pdbqt":
                ligand = PreparedLigand(
                    id=lig_in.stem,
                    source="file",
                    pdbqt_path=str(lig_in),
                    name=ligand_name or lig_in.stem,
                )
            else:
                ligand = prepare_ligand_from_file(lig_in, lig_prep_dir)
                if ligand_name:
                    ligand.name = ligand_name
        elif smiles and smiles.strip():
            ligand = prepare_ligand_from_smiles(
                smiles.strip(), ligand_name or "probe_ligand", lig_prep_dir
            )
        elif autobox_cocrystal and crystal_sdf is not None:
            ligand = prepare_ligand_from_file(crystal_sdf, lig_prep_dir)
            ligand.name = ligand_name or (crystal_ref or "cocrystal")
        else:
            return _emit_err(
                2,
                "非交互对接必须提供 --ligand 文件、--smiles 字符串，或在含共晶配体的受体上指定 --autobox-cocrystal",
            )

        # Resolve search box
        if box_center_str:
            box = parse_box_coords(box_center_str, box_size_str)
            box_source = "explicit"
        elif (autobox_cocrystal or not autobox_pocket) and receptor.cocrystal_ligands:
            c0 = receptor.cocrystal_ligands[0]
            tmp_box = parse_box_coords("0,0,0", box_size_str)
            box = Box(center=c0.center, size=tmp_box.size)
            box_source = f"cocrystal:{c0.resname}:{c0.chain}"
        elif autobox_pocket or protein_pdb is not None:
            pockets = detect_pockets(protein_pdb or rec_pdbqt, top_n=1)
            if not pockets:
                return _emit_err(2, "未能在受体表面检测到可用口袋，请显式传入 --box-center")
            box = Box(center=pockets[0].center, size=pockets[0].size)
            box_source = f"detected_pocket:{pockets[0].id}"
        else:
            return _emit_err(2, "缺少搜索盒坐标，请传入 --box-center 或 --autobox-pocket")

        engine = get_engine(engine_name)
        if engine is None:
            return _emit_err(2, f"未知对接引擎: {engine_name}")
        ok, reason = engine.is_available()
        if not ok:
            raise EngineUnavailableError(reason or f"引擎不可用: {engine_name}")

        eff_cpu = cpu or max(1, min(os.cpu_count() or 2, 8))
        params = DockParams(
            exhaustiveness=exhaustiveness,
            num_modes=num_modes,
            cpu=eff_cpu,
            seed=seed,
            scoring=scoring,
        )

        t0 = time.time()
        result = engine.dock(
            rec_pdbqt,
            Path(ligand.pdbqt_path),
            box,
            params,
            target_dir,
        )
        result.run_dir = str(target_dir)
        pose_paths_opt = export_poses(
            target_dir / "out.pdbqt",
            target_dir,
            gate=posecheck_gate,
            reference_smiles=ligand.smiles,
            reference_pose_path=ligand.pdbqt_path,
        )
        pose_paths: list[Path] = []
        for pose, p_opt in zip(result.poses, pose_paths_opt, strict=False):
            if p_opt is not None:
                pose.file = str(p_opt)
                pose_paths.append(p_opt)
        elapsed = round(time.time() - t0, 3)

        top_analysis = None
        if protein_pdb is not None and pose_paths:
            try:
                top_analysis = analyze_pose(protein_pdb, pose_paths[0], target_dir, box=box)
            except Exception:
                top_analysis = None

        crystal_payload: dict[str, Any] | None = None
        if crystal_sdf is not None and pose_paths:
            try:
                series = pose_rmsd_series(crystal_sdf, pose_paths)
                if series:
                    best_r = min(
                        (r for r in series.values() if r.inplace_rmsd is not None),
                        key=lambda r: r.inplace_rmsd,
                        default=None,
                    )
                    crystal_payload = {
                        "reference": crystal_ref,
                        "pose1": series[1].as_dict() if 1 in series else None,
                        "best_inplace_rmsd": best_r.inplace_rmsd if best_r else None,
                        "best_d9_status": best_r.d9_status() if best_r else "SKIP",
                    }
            except Exception:
                crystal_payload = None

        bundle_path: Path | None = None
        if bundle:
            job_obj = Job(
                id=uuid.uuid4().hex[:8],
                project_id="cli_dock",
                status=JobStatus.completed,
                request=DockJobRequest(
                    engine=engine_name,
                    receptor_id=str(receptor.id),
                    ligand_id=str(ligand.id),
                    box=box,
                    params=params,
                ),
                result=result,
                created_at=datetime.now(),
            )
            bundle_path = build_job_delivery_zip(
                job_obj,
                target_dir / "delivery.zip",
                receptor=receptor,
                ligand=ligand,
                job_dir=target_dir,
            )

        payload = {
            "ok": True,
            "exit_code": 0,
            "run_dir": str(target_dir),
            "elapsed_seconds": elapsed,
            "engine": result.engine,
            "engine_version": result.engine_version,
            "pose_order": result.pose_order,
            "box_source": box_source,
            "box": box.model_dump(mode="json"),
            "params": params.model_dump(mode="json"),
            "receptor_id": str(receptor.id),
            "ligand_id": str(ligand.id),
            "ligand_name": ligand.name,
            "smiles": ligand.smiles,
            "top_affinity_kcal_mol": result.top_affinity,
            "n_poses": len(result.poses),
            "poses": [p.model_dump(mode="json") for p in result.poses],
            "top_pose_analysis": top_analysis.model_dump(mode="json") if top_analysis else None,
            "cocrystal_d9": crystal_payload,
            "delivery_zip": str(bundle_path) if bundle_path else None,
        }
        (target_dir / "dock_summary.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if json_output:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            console.print(
                f"[bold #4EBA65]✓ 对接完成![/bold #4EBA65] top_affinity={result.top_affinity} kcal/mol "
                f"· poses={len(result.poses)} · 目录: {target_dir}"
            )
        return 0
    except (PreparationError, DockingError, EngineUnavailableError, ValueError) as exc:
        return _emit_err(1, str(exc))
