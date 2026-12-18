"""DockStudio Unified Command-Line Interface and Terminal Agent Package.

Provides:
- Subcommand parsing and dispatch (serve, engines, demo, prep, dock, screen, verify, audit, view, agent)
- Backward compatibility exports (_cmd_audit, _cmd_engines, _cmd_demo, main)
- Interactive Agent REPL launch on bare invocation in TTY
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from ..config import Settings, get_settings
from ..engines import available_engines
from ..models import Box, DockParams
from .agent import (
    run_agent_repl,
    run_screen_cli,
    screen_args_need_cli,
)


def _cmd_engines() -> int:
    """Print engines and availability to stdout (backward compatible)."""
    for engine in available_engines():
        ok, reason = engine.is_available()
        status = "可用" if ok else f"不可用: {reason}"
        print(f"{engine.manifest.name:8s} v{engine.manifest.version:12s} {status}")
        print(f"         homepage: {engine.manifest.homepage}")
        print(f"         scoring:  {', '.join(engine.manifest.scoring_functions)}")
    return 0


def _cmd_demo() -> int:
    """End-to-end demo on the bundled 1HSG fixture in a scratch data dir (backward compatible)."""
    from ..analysis.export import export_poses
    from ..engines.vina import VinaEngine
    from ..prep.ligand import prepare_ligand_from_smiles
    from ..prep.receptor import prepare_receptor

    fixtures = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
    if not fixtures.is_dir():
        print(f"fixtures not found next to the package: {fixtures}", file=sys.stderr)
        return 1
    data_dir = Path(tempfile.mkdtemp(prefix="dockstudio_demo_"))
    print(f"demo data dir: {data_dir}")
    settings = Settings(data_dir=data_dir)

    receptor = prepare_receptor(
        (fixtures / "1HSG.pdb").read_bytes(), "1HSG.pdb", settings.prepared_dir / "receptors"
    )
    print(f"receptor prepared: {receptor.id} chains={receptor.chains}")
    smiles = (fixtures / "indinavir_smiles.txt").read_text(encoding="utf-8").strip()
    ligand = prepare_ligand_from_smiles(smiles, "indinavir", settings.prepared_dir / "ligands")
    print(f"ligand prepared: {ligand.id} rotatable={ligand.n_rotatable_bonds}")

    engine = VinaEngine(settings)
    ok, reason = engine.is_available()
    if not ok:
        print(f"vina unavailable: {reason}", file=sys.stderr)
        return 1
    mk1 = receptor.cocrystal_ligands[0]
    run_dir = data_dir / "runs" / "demo"
    result = engine.dock(
        Path(receptor.pdbqt_path),
        Path(ligand.pdbqt_path),
        Box(center=mk1.center, size=(22.5, 22.5, 22.5)),
        DockParams(exhaustiveness=4, num_modes=5),
        run_dir,
    )
    export_poses(
        run_dir / "out.pdbqt",
        run_dir,
        reference_smiles=getattr(ligand, "smiles", None),
        reference_pose_path=getattr(ligand, "pdbqt_path", None),
    )
    print(f"dock finished: {len(result.poses)} poses in {run_dir}")
    for pose in result.poses:
        print(f"  pose {pose.index}: affinity = {pose.affinity:.2f} kcal/mol")
    print(f"top affinity: {result.top_affinity:.2f} kcal/mol")
    return 0


def _cmd_audit(job_id: str) -> int:
    """Print the audit Markdown chain for one job (scans all projects). Backward compatible."""
    import json

    from ..analysis.audit import build_audit_markdown
    from ..core.events import EventLog
    from ..core.project import ProjectStore

    settings = get_settings()
    store = ProjectStore(settings)
    job = store.find_job(job_id)
    if job is None:
        print(
            f"未找到任务 {job_id}：请确认 job_id 来自 /api/jobs 或项目目录，"
            f"当前 data_dir={settings.data_dir}",
            file=sys.stderr,
        )
        return 2
    events = [
        e
        for e in EventLog(store.root / job.project_id).read()
        if (e.get("subject") or {}).get("id") in (job.id, job.project_id)
    ]
    sidecar = store.job_dir(job.project_id, job.id) / "inputs.sha256.json"
    input_hashes: dict = {}
    if sidecar.is_file():
        try:
            input_hashes = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            input_hashes = {}
    project = store.get(job.project_id)
    print(
        build_audit_markdown(
            job, events, input_hashes, project_name=(project.name if project else job.project_id)
        )
    )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    """Construct the unified argparse argument parser."""
    parser = argparse.ArgumentParser(
        prog="dockstudio",
        description="DockStudio: 面向无头 Linux 服务器与 SSH 终端的分子对接智能体 (CLI Terminal Agent)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-v", "--version", action="version", version="%(prog)s 2.1.0")

    sub = parser.add_subparsers(dest="command", help="子命令清单")

    # 1. serve
    serve_p = sub.add_parser("serve", help="启动 FastAPI + Uvicorn 后端服务")
    serve_p.add_argument("--host", default="127.0.0.1", help="监听地址 (默认 127.0.0.1)")
    serve_p.add_argument("--port", type=int, default=8000, help="监听端口 (默认 8000)")
    serve_p.add_argument("--reload", action="store_true", help="启用代码热重载 (开发模式)")

    # 2. engines
    sub.add_parser(
        "engines", help="探查硬件算力与计算引擎可用性 (CPU/GPU, Vina, Uni-Dock, GNINA 等)"
    )

    # 3. demo
    sub.add_parser("demo", help="在内置 1HSG 蛋白酶上执行全流程端到端演示对接")

    # 4. prep
    prep_p = sub.add_parser("prep", help="受体 / 配体预处理向导")
    prep_p.add_argument(
        "target", nargs="?", choices=["receptor", "ligand"], help="准备目标 (receptor 或 ligand)"
    )
    prep_p.add_argument("-i", "--input", help="输入文件路径 (PDB 或 SDF/SMILES)")
    # P0a-1 receptor correctness gates (--strict-receptor default on, --his-states, --box-*, --allow-bad-res)
    from .commands.prep import add_receptor_prep_args

    add_receptor_prep_args(prep_p)

    # 5. dock
    dock_p = sub.add_parser("dock", help="启动单分子高精度对接五步向导")
    dock_p.add_argument("--demo", action="store_true", help="使用内置 1HSG 示例运行向导")

    # 6. screen
    # Bare `screen` / `screen --demo` stay on the legacy interactive wizard; every other
    # flag (18 non-interactive filter options) is forwarded verbatim to click's
    # `screen_cli` from `main()` instead of being parsed here.
    screen_p = sub.add_parser(
        "screen",
        help="启动高通量虚拟筛选 (交互向导, 或 --non-interactive 无头全参数模式)",
    )
    screen_p.add_argument(
        "--demo", "-d", action="store_true", help="使用内置 1HSG + 示例药物分子库运行向导"
    )

    # 7. verify
    verify_p = sub.add_parser("verify", help="运行 T1~T5 自动化交付物数值验收套件")
    verify_p.add_argument("path", help="待核算交付包路径 (目录或 .zip 压缩包)")
    verify_p.add_argument(
        "--recalculate",
        "-r",
        action="store_true",
        help="调用本地 Vina 引擎执行 T1/T2 真实重对接验算",
    )

    # 8. audit
    audit_p = sub.add_parser("audit", help="查看不可篡改事件链与 SHA256 完整性指纹")
    audit_p.add_argument("job_id_or_path", help="任务 ID (8位十六进制) 或项目/工作目录路径")
    audit_p.add_argument(
        "--markdown", action="store_true", help="以原始 Markdown 格式输出 (向后兼容模式)"
    )

    # 9. view
    view_p = sub.add_parser("view", help="启动即用即焚内网 Web 3D 快速预览 / 终端 ASCII 查看")
    view_p.add_argument("path", help="待预览的结构文件路径 (PDB/PDBQT/SDF)")
    view_p.add_argument("--port", type=int, default=0, help="HTTP 监听端口 (默认 0 自动分配)")
    view_p.add_argument("--ascii", action="store_true", help="仅在终端以 ASCII / 相互作用树展示")

    # 10. agent
    sub.add_parser("agent", help="启动交互式 REPL 智能体")

    # 11. doctor (P2-14)
    doc_p = sub.add_parser("doctor", help="环境与 GPU 隔离/依赖自检")
    doc_p.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # 12. cross-validate (P2-13)
    cv_p = sub.add_parser("cross-validate", help="多构象筛选结果跨表一致性对比")
    cv_p.add_argument(
        "--run", action="append", required=True, help="运行条目 LABEL=PATH (可重复指定)"
    )
    cv_p.add_argument("--out", default="cross_validation", help="输出目录 (默认 cross_validation)")
    cv_p.add_argument("--top-n", type=int, default=10, help="Top-N 重叠截断 (默认 10)")
    cv_p.add_argument("--max-spread", type=float, default=1.0, help="打分最大波动容忍 (kcal/mol)")
    cv_p.add_argument("--json", action="store_true", help="输出 JSON 汇总")

    # 13. export-md (P2-15)
    ex_p = sub.add_parser("export-md", help="导出 MD 准备包与 residue_mapping.json")
    ex_p.add_argument("--receptor", required=True, help="受体 PDB 文件")
    ex_p.add_argument("--ligands", nargs="+", required=True, help="候选配体 SDF 文件列表")
    ex_p.add_argument("--out", required=True, help="MD 导出目录")
    ex_p.add_argument("--chain", default=None, help="限定受体链 ID")
    ex_p.add_argument(
        "--posecheck-gate",
        choices=["error", "warn"],
        default="error",
        help="PoseCheck 键长门禁策略 (默认 error 阻断)",
    )
    ex_p.add_argument("--json", action="store_true", help="输出 JSON manifest")

    # 14. md-analyze (P2-15 / §9.2.6)
    md_p = sub.add_parser("md-analyze", help="MD 稳定性全局/结构域核心双口径后处理")
    md_p.add_argument("--rmsf", required=True, help="C-alpha RMSF CSV (ca_rmsf.csv)")
    md_p.add_argument("--timeseries", default=None, help="时间序列 RMSD/Rg CSV (timeseries.csv)")
    md_p.add_argument("--core", default="102-367", help="核心结构域残基范围 (默认 102-367)")
    md_p.add_argument(
        "--exclude", default="250-285", help="核心区中剔除的无序 loop 范围 (默认 250-285)"
    )
    md_p.add_argument("--hinge", default="178-181", help="Hinge 残基范围 (默认 178-181)")
    md_p.add_argument("--window", default="10-20", help="统计时间窗口 ns (默认 10-20)")
    md_p.add_argument("--mapping", default=None, help="residue_mapping.json 路径")
    md_p.add_argument("--json", action="store_true", help="输出 JSON 报告")

    # 15. report (P3-16)
    rep_p = sub.add_parser("report", help="生成离线 Top-N 3D 审阅页面与 PyMOL 脚本")
    rep_p.add_argument("run_dir", help="筛选产出目录路径")
    rep_p.add_argument("--offline-viewer", action="store_true", help="构建自包含离线 3D 审阅包")
    rep_p.add_argument("--out", default=None, help="输出目录 (默认 <run_dir>/review_bundle)")
    rep_p.add_argument("--top-n", type=int, default=20, help="展示 Top-N 候选数 (默认 20)")
    rep_p.add_argument("--cocrystal", default=None, help="共晶配体参考文件 (SDF/PDB)")
    rep_p.add_argument("--receptor", default=None, help="干净受体 PDB 文件路径 (默认自动探测)")
    rep_p.add_argument("--cross-val", default=None, help="多构象交叉验证 cross_validation_matrix.csv 路径")
    rep_p.add_argument("--boltz-csv", default=None, help="Boltz-2 汇总 CSV 路径")
    rep_p.add_argument("--boltz-dir", default=None, help="Boltz-2 predictions 目录，用于叠加对齐后的 3D 配体构象")
    rep_p.add_argument("--no-plip", action="store_true", help="跳过逐分子 PLIP 3D 相互作用计算")
    rep_p.add_argument("--no-2d", action="store_true", help="跳过二维结构图生成（可显著减小 HTML 体积）")
    rep_p.add_argument("--pse", action="store_true", help="若可用则调用 headless PyMOL 导出 .pse")
    rep_p.add_argument("--json", action="store_true", help="输出 JSON 结果")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Unified entrypoint for dockstudio command-line tool."""
    parser = _build_parser()

    args_list = list(argv) if argv is not None else sys.argv[1:]
    if not args_list:
        if sys.stdin.isatty():
            return run_agent_repl()
        parser.print_help()
        return 0

    # `dockstudio screen` owns click's full 18-option non-interactive surface
    # (--receptor / --library / --box-center / --tcm-mode / --anchor-residues /
    # --tier1-ratio / --tier2-ratio / --seeds / --strain-threshold / --engine / --cpu /
    # --cpu-per-job / --resume / --out / --non-interactive ...).  Forward any argument
    # vector that goes beyond the bare wizard flags (--demo / -d) verbatim to `screen_cli`
    # before argparse sees it, so no filter flag is rejected or lost and
    # `dockstudio screen --help` renders click's complete option list.
    if args_list[0] == "screen" and screen_args_need_cli(args_list[1:]):
        return run_screen_cli(args_list[1:], prog_name="dockstudio screen")

    args = parser.parse_args(args_list)

    if args.command == "agent":
        return run_agent_repl()

    if args.command == "serve":
        from ..api.app import main as serve

        serve()
        return 0

    if args.command == "engines":
        from .commands.engines import run_engines_command

        return run_engines_command()

    if args.command == "demo":
        return _cmd_demo()

    if args.command == "prep":
        from .commands.prep import (
            receptor_kwargs_from_args,
            run_prep_ligand_interactive,
            run_prep_receptor_interactive,
        )

        target = (args.target or "").lower()
        if target == "receptor":
            from ..models import PreparationError

            in_p = Path(args.input) if args.input else None
            try:
                kwargs = receptor_kwargs_from_args(args)
            except ValueError as exc:
                print(f"参数错误: {exc}", file=sys.stderr)
                return 2
            try:
                run_prep_receptor_interactive(in_p, **kwargs)
            except PreparationError as exc:
                # A gate hit (HD=0, strict-mode meeko failure, in-box incomplete side chain,
                # unknown --chain) must exit non-zero with the reason, not a traceback.
                print(f"受体准备失败: {exc}", file=sys.stderr)
                return 1
            return 0
        if target == "ligand":
            run_prep_ligand_interactive()
            return 0
        from .ui import select_one

        choice = select_one(
            "选择准备目标:",
            [
                ("受体蛋白准备 (Receptor Prep)", "清洗、加氢、指派电荷、转 PDBQT"),
                ("小分子配体准备 (Ligand Prep)", "SMILES/SDF 质子化、低能 3D 构象生成"),
            ],
        )
        if choice == 0:
            run_prep_receptor_interactive()
        else:
            run_prep_ligand_interactive()
        return 0

    if args.command == "dock":
        from .commands.dock import run_dock_interactive

        return run_dock_interactive(demo=args.demo)

    if args.command == "screen":
        # Only reached for bare `dockstudio screen` / `dockstudio screen --demo|-d`:
        # every richer argument vector was already delegated to click's `screen_cli`
        # above.  Delegate the bare vector too (P0b-6/7), so the wizard entry point
        # and the argument-bearing one share exactly one set of defaults instead of
        # argparse dropping every flag it does not know.  The REPL's own `/screen`
        # path (cli/agent.py) intentionally keeps calling run_screen_interactive
        # directly with just the demo flag.
        return run_screen_cli(args_list[1:], prog_name="dockstudio screen")

    if args.command == "verify":
        from .commands.verify import run_verify

        target_path = Path(args.path).expanduser().resolve()
        opts = {"recalculate": True} if getattr(args, "recalculate", False) else None
        return run_verify(target_path, options=opts)

    if args.command == "audit":
        if args.markdown:
            return _cmd_audit(args.job_id_or_path)
        from .commands.audit import run_audit

        return run_audit(args.job_id_or_path)

    if args.command == "view":
        from .commands.view import run_view

        target_path = Path(args.path).expanduser().resolve()
        return run_view(target_path, port=args.port, ascii_mode=args.ascii)

    if args.command == "doctor":
        from .commands.doctor import run_doctor

        return run_doctor(json_output=bool(args.json))

    if args.command == "cross-validate":
        import json

        from ..analysis.cross_validate import build_cross_matrix, load_run_table, write_cross_matrix

        tables = []
        for spec in args.run:
            if "=" not in spec:
                print(f"参数错误: --run 需要 LABEL=PATH 格式，收到 {spec!r}", file=sys.stderr)
                return 2
            label, raw_path = spec.split("=", 1)
            tables.append(load_run_table(label.strip(), Path(raw_path).expanduser().resolve()))
        matrix, summary = build_cross_matrix(
            tables, top_n=args.top_n, max_affinity_spread=args.max_spread
        )
        csv_p, json_p = write_cross_matrix(matrix, summary, Path(args.out).expanduser().resolve())
        if args.json:
            print(
                json.dumps(
                    {"csv_path": str(csv_p), "json_path": str(json_p), "summary": summary},
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(f"cross-validate complete: {csv_p} ({len(matrix)} ligands)")
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "export-md":
        import json

        from ..analysis.md_export import export_md_bundle
        from ..models import DockingError

        try:
            manifest = export_md_bundle(
                Path(args.receptor).expanduser().resolve(),
                [Path(p).expanduser().resolve() for p in args.ligands],
                Path(args.out).expanduser().resolve(),
                chain=args.chain,
                gate=args.posecheck_gate,
            )
        except DockingError as exc:
            print(f"MD 导出被阻断: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(manifest, ensure_ascii=False, indent=2))
        else:
            print(
                f"export-md complete: ok={manifest['n_ligands_ok']} "
                f"blocked={manifest['n_ligands_blocked']} offset={manifest['residue_offset']}"
            )
        return 0

    if args.command == "md-analyze":
        import json

        from ..analysis.md_qc import analyze_md, format_md_report, parse_range

        win_parts = [p.strip() for p in str(args.window).replace(",", "-").split("-") if p.strip()]
        window_ns = (float(win_parts[0]), float(win_parts[-1])) if len(win_parts) >= 2 else None
        report = analyze_md(
            Path(args.rmsf).expanduser().resolve(),
            Path(args.timeseries).expanduser().resolve() if args.timeseries else None,
            core_range=parse_range(args.core),
            core_exclude=parse_range(args.exclude) if args.exclude else None,
            hinge_range=parse_range(args.hinge),
            window_ns=window_ns,
            residue_mapping=Path(args.mapping).expanduser().resolve() if args.mapping else None,
        )
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(format_md_report(report))
        return 0

    if args.command == "report":
        import json

        from ..analysis.report import build_offline_review_bundle

        info = build_offline_review_bundle(
            Path(args.run_dir).expanduser().resolve(),
            Path(args.out).expanduser().resolve() if args.out else None,
            top_n=args.top_n,
            cocrystal_path=Path(args.cocrystal).expanduser().resolve() if args.cocrystal else None,
            receptor_path=Path(args.receptor).expanduser().resolve() if args.receptor else None,
            cross_val_csv=Path(args.cross_val).expanduser().resolve() if args.cross_val else None,
            boltz_csv=Path(args.boltz_csv).expanduser().resolve() if args.boltz_csv else None,
            boltz_dir=Path(args.boltz_dir).expanduser().resolve() if args.boltz_dir else None,
            compute_plip=not bool(args.no_plip),
            with_2d=not bool(args.no_2d),
            export_pse=bool(args.pse),
        )
        if args.json:
            print(json.dumps(info, ensure_ascii=False, indent=2))
        else:
            print(
                f"report complete: {info['hit_viewer_html']} (hits={info['n_hits']}, "
                f"inlined_3dmol={info['inlined_3dmol']}, pml={info['pymol_script']})"
            )
        return 0

    parser.print_help()
    return 2


__all__ = [
    "_cmd_audit",
    "_cmd_demo",
    "_cmd_engines",
    "main",
    "run_agent_repl",
]
