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

from .. import __version__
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
    parser.add_argument("-v", "--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", help="子命令清单")

    # 1. serve
    serve_p = sub.add_parser("serve", help="启动 FastAPI + Uvicorn 后端服务")
    serve_p.add_argument("--host", default="127.0.0.1", help="监听地址 (默认 127.0.0.1)")
    serve_p.add_argument("--port", type=int, default=8000, help="监听端口 (默认 8000)")
    serve_p.add_argument("--reload", action="store_true", help="启用代码热重载 (开发模式)")

    # 2. engines
    eng_p = sub.add_parser(
        "engines", help="探查硬件算力与计算引擎可用性 (CPU/GPU, Vina, Uni-Dock, GNINA 等)"
    )
    eng_p.add_argument("--json", action="store_true", help="输出机器可读 JSON 格式")

    # 3. demo
    sub.add_parser("demo", help="在内置 1HSG 蛋白酶上执行全流程端到端演示对接")

    # 4. prep
    prep_p = sub.add_parser("prep", help="受体 / 配体预处理向导 (支持 --non-interactive --json)")
    prep_p.add_argument(
        "target", nargs="?", choices=["receptor", "ligand"], help="准备目标 (receptor 或 ligand)"
    )
    prep_p.add_argument("-i", "--input", help="输入文件路径 (PDB 或 SDF/MOL2)")
    prep_p.add_argument(
        "--smiles", default=None, help="配体 SMILES 字符串 (prep ligand 非交互模式)"
    )
    prep_p.add_argument("--name", default=None, help="配体名称 (默认 ligand)")
    prep_p.add_argument("--out", default=None, help="输出目录 (默认 prepared/{receptors,ligands})")
    prep_p.add_argument("--non-interactive", action="store_true", help="无头非交互模式")
    prep_p.add_argument("--json", action="store_true", help="输出机器可读 JSON 格式")
    # P0a-1 receptor correctness gates (--strict-receptor default on, --his-states, --box-*, --allow-bad-res)
    from .commands.prep import add_receptor_prep_args

    add_receptor_prep_args(prep_p)

    # 5. dock
    dock_p = sub.add_parser(
        "dock", help="单分子高精度对接 (交互向导，或 --non-interactive / --json 无头快测)"
    )
    dock_p.add_argument("--demo", action="store_true", help="使用内置 1HSG 示例运行")
    dock_p.add_argument("-r", "--receptor", default=None, help="受体 PDB / PDBQT 文件路径")
    dock_p.add_argument("-l", "--ligand", default=None, help="配体 SDF / MOL2 / PDBQT 文件路径")
    dock_p.add_argument("--smiles", default=None, help="直接传入配体 SMILES 进行无头对接")
    dock_p.add_argument("--name", default=None, help="配体名称")
    dock_p.add_argument("--box-center", default=None, help="搜索盒中心坐标 'x,y,z'")
    dock_p.add_argument("--box-size", default="22.5,22.5,22.5", help="搜索盒尺寸 'sx,sy,sz'")
    dock_p.add_argument(
        "--autobox-cocrystal",
        action="store_true",
        help="围绕共晶配体自动定盒(未指定配体时自动重对接共晶参考)",
    )
    dock_p.add_argument("--autobox-pocket", action="store_true", help="运行几何腔体检测自动定盒")
    dock_p.add_argument("-e", "--engine", default="vina", help="对接引擎 (默认 vina)")
    dock_p.add_argument("--scoring", default="vina", help="打分函数 (默认 vina)")
    dock_p.add_argument("--exhaustiveness", type=int, default=8, help="搜索深度 (默认 8)")
    dock_p.add_argument("--num-modes", type=int, default=9, help="最大姿态数 (默认 9)")
    dock_p.add_argument("--seed", type=int, default=None, help="随机种子 (默认 OS CSPRNG)")
    dock_p.add_argument("-c", "--cpu", type=int, default=None, help="CPU 核心数")
    dock_p.add_argument(
        "--posecheck-gate",
        choices=["error", "warn"],
        default="error",
        help="PoseCheck 键长门禁策略 (默认 error)",
    )
    dock_p.add_argument("-o", "--out", default=None, help="输出目录")
    dock_p.add_argument("--bundle", action="store_true", help="同时在输出目录打包完整 delivery.zip")
    dock_p.add_argument("--non-interactive", action="store_true", help="无头非交互模式")
    dock_p.add_argument("--json", action="store_true", help="输出纯净 JSON 结果")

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
    verify_p = sub.add_parser("verify", help="运行 T1~T6 自动化交付物数值验收套件")
    verify_p.add_argument("path", help="待核算交付包路径 (目录或 .zip 压缩包)")
    verify_p.add_argument(
        "--recalculate",
        "-r",
        action="store_true",
        help="调用本地 Vina 引擎执行 T1/T2 真实重对接验算",
    )
    verify_p.add_argument("--json", action="store_true", help="输出机器可读 JSON 验收报告")

    # 8. audit
    audit_p = sub.add_parser("audit", help="查看不可篡改事件链与 SHA256 完整性指纹")
    audit_p.add_argument("job_id_or_path", help="任务 ID (8位十六进制) 或项目/工作目录路径")
    audit_p.add_argument(
        "--markdown", action="store_true", help="以原始 Markdown 格式输出 (向后兼容模式)"
    )
    audit_p.add_argument("--json", action="store_true", help="输出机器可读 JSON 审计结果")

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
    rep_p.add_argument(
        "--cross-val", default=None, help="多构象交叉验证 cross_validation_matrix.csv 路径"
    )
    rep_p.add_argument("--boltz-csv", default=None, help="Boltz-2 汇总 CSV 路径")
    rep_p.add_argument(
        "--boltz-dir", default=None, help="Boltz-2 predictions 目录，用于叠加对齐后的 3D 配体构象"
    )
    rep_p.add_argument("--no-plip", action="store_true", help="跳过逐分子 PLIP 3D 相互作用计算")
    rep_p.add_argument(
        "--no-2d", action="store_true", help="跳过二维结构图生成（可显著减小 HTML 体积）"
    )
    rep_p.add_argument("--pse", action="store_true", help="若可用则调用 headless PyMOL 导出 .pse")
    rep_p.add_argument("--json", action="store_true", help="输出 JSON 结果")

    # 16. inspect (Agent live/post-run slice query, single-ligand trace & diagnostics)
    ins_p = sub.add_parser("inspect", help="大吞吐筛选结果切片查询、单分子穿透与异常诊断纠错处方")
    ins_p.add_argument("run_dir", help="筛选产出目录路径")
    ins_p.add_argument(
        "--view",
        choices=[
            "overview",
            "diagnostics",
            "top",
            "eliminated",
            "chemotypes",
            "clusters",
            "ligand",
        ],
        default="overview",
        help="查询视图 (默认 overview 含诊断处方)",
    )
    ins_p.add_argument("--ligand-id", default=None, help="按配体 ID 单分子全生命周期穿透追踪")
    ins_p.add_argument(
        "--chemotype",
        choices=["plain", "glycoside", "aglycone", "macrocycle"],
        default=None,
        help="按化学型过滤",
    )
    ins_p.add_argument(
        "--track", choices=["parent", "aglycone"], default=None, help="按排名分轨过滤"
    )
    ins_p.add_argument(
        "--eliminated-by", default=None, help="按淘汰死因词条过滤 (--view eliminated)"
    )
    ins_p.add_argument("--only-clean", action="store_true", help="仅保留 PAINS_Clean=1 的候选")
    ins_p.add_argument("--cluster-reps-only", action="store_true", help="仅保留骨架簇代表分子")
    ins_p.add_argument(
        "--from-full-library",
        action="store_true",
        help="在 --view top 下从全库表 full_library_scores.csv 而非交付表切片",
    )
    ins_p.add_argument(
        "--sort",
        choices=["ecr", "affinity", "sile", "strain"],
        default="ecr",
        help="候选排序维度 (默认 ecr)",
    )
    ins_p.add_argument("--limit", type=int, default=20, help="返回最大记录条数 (默认 20)")
    ins_p.add_argument(
        "--no-pocket-probe", action="store_true", help="诊断盒子偏移时跳过受体几何口袋探测"
    )
    ins_p.add_argument("--json", action="store_true", help="输出纯净 JSON 供 Agent 解析")

    # 17. refine (Direction 4: Physics-AI 3D orthogonal consensus & pocket relaxation)
    ref_p = sub.add_parser(
        "refine",
        help="物理-AI 三维正交构象比对 (Boltz-2/AF3 vs Vina) 与口袋力场短程弛豫",
    )
    ref_p.add_argument("target_path", help="筛选产出目录路径或单个姿态 SDF 文件路径")
    ref_p.add_argument("--out", default=None, help="输出目录 (默认就地写入筛选目录)")
    ref_p.add_argument("--receptor", default=None, help="显式指定受体 PDB/PDBQT 文件路径")
    ref_p.add_argument(
        "--boltz-dir",
        default=None,
        help="Boltz-2 / AI 复合物预测目录 (含 *.cif/*.pdb/*.sdf 及 affinity/confidence JSON)",
    )
    ref_p.add_argument("--top-n", type=int, default=10, help="处理 Top-N 命中分子数 (默认 10)")
    ref_p.add_argument(
        "--no-relax", action="store_true", help="跳过口袋力场短程能量弛豫 (仅计算 3D 正交共识)"
    )
    ref_p.add_argument(
        "--backend",
        choices=["auto", "openmm", "rdkit"],
        default="auto",
        help="力场弛豫引擎 (auto: 有 OpenMM 用 OBC2，否则用内置 RDKit MMFF94s+口袋软核势)",
    )
    ref_p.add_argument(
        "--max-steps", type=int, default=150, help="L-BFGS-B 最大弛豫步数 (默认 150)"
    )
    ref_p.add_argument(
        "--restraint-k",
        type=float,
        default=2.0,
        help="配体重原子谐振位置约束力常数 kcal/mol/Å² (默认 2.0)",
    )
    ref_p.add_argument(
        "--pocket-shell",
        type=float,
        default=8.0,
        help="纳入分子间非键势的口袋原子截断半径 Å (默认 8.0)",
    )
    ref_p.add_argument(
        "--rescore-vina",
        action="store_true",
        help="弛豫前后额外调用 Vina --score_only 对比打分",
    )
    ref_p.add_argument("--json", action="store_true", help="输出纯净 JSON 结果")

    # 18. al-screen (Direction 3: Surrogate-Guided Active Learning Screening)
    al_p = sub.add_parser(
        "al-screen",
        help="摩根指纹代理模型引导的主动学习高通量筛选 (节省 60%%~95%% 对接算力)",
    )
    al_p.add_argument("-r", "--receptor", required=True, help="受体 PDB / PDBQT 文件路径")
    al_p.add_argument(
        "-l", "--library", required=True, help="化合物库文件路径 (SMILES / SDF / CSV)"
    )
    al_p.add_argument("--box-center", required=True, help="搜索盒中心坐标 'x,y,z'")
    al_p.add_argument("--box-size", default="22.5,22.5,22.5", help="搜索盒尺寸 'sx,sy,sz'")
    al_p.add_argument("-o", "--out", default=None, help="输出目录")
    al_p.add_argument("-e", "--engine", default="vina", help="对接引擎 (默认 vina)")
    al_p.add_argument(
        "--init-batch", type=int, default=20, help="第 0 轮 MaxMin 多样性种子抽样数 (默认 20)"
    )
    al_p.add_argument(
        "--batch-size", type=int, default=20, help="后续每轮代理模型采集对接分子数 (默认 20)"
    )
    al_p.add_argument(
        "--rounds", type=int, default=3, help="代理采集迭代轮数 (默认 3，不含第 0 轮)"
    )
    al_p.add_argument(
        "--acquisition",
        choices=["ucb", "ei", "greedy"],
        default="ucb",
        help="采集函数: ucb=不确定性探索平衡 (默认), ei=期望改进, greedy=纯利用",
    )
    al_p.add_argument(
        "--target",
        choices=["affinity", "sile", "penalized"],
        default="affinity",
        help="代理模型优化目标: affinity=结合能 ΔG (默认), sile=尺寸无关配体效率 SILE, penalized=去偏置惩罚目标",
    )
    al_p.add_argument(
        "--surrogate",
        choices=["auto", "tanimoto_gp", "ridge"],
        default="auto",
        help="代理模型: auto=样本<=2500 用 Tanimoto GP 否则用 Ridge (默认), tanimoto_gp=精确核高斯过程, ridge=Bootstrap 岭回归",
    )
    al_p.add_argument(
        "--resume", action="store_true", help="从 al_checkpoint.jsonl 断点续跑后续轮次"
    )
    al_p.add_argument("--kappa", type=float, default=1.5, help="UCB 探索系数 κ (默认 1.5)")
    al_p.add_argument(
        "--seed", type=int, default=None, help="随机种子 (默认 OS CSPRNG，传入整数可确定性复现)"
    )
    al_p.add_argument("--no-tcm-mode", action="store_true", help="关闭中药糖苷双轨衍生")
    al_p.add_argument(
        "--tiered-per-round", action="store_true", help="每轮内部额外启用三级漏斗裁剪"
    )
    al_p.add_argument("-c", "--cpu", type=int, default=4, help="总 CPU 核心数 (默认 4)")
    al_p.add_argument("--cpu-per-job", type=int, default=2, help="单任务 CPU 线程数 (默认 2)")
    al_p.add_argument("--prep-workers", type=int, default=1, help="配体库 3D 准备并行槽数 (默认 1)")
    al_p.add_argument("--no-ph-correction", action="store_true", help="关闭生理 pH 7.4 质子化")
    al_p.add_argument(
        "--posecheck-gate",
        choices=["error", "warn"],
        default="error",
        help="PoseCheck 键长门禁策略 (默认 error)",
    )
    al_p.add_argument(
        "--plateau-patience", type=int, default=2, help="Top-10 命中连续不变早停轮数 (默认 2)"
    )
    al_p.add_argument("--json", action="store_true", help="输出纯净 JSON 结果")

    # 19. mcp (Direction 3: Native Standard MCP JSON-RPC 2.0 Server over stdio)
    mcp_p = sub.add_parser(
        "mcp",
        help="启动原生 Model Context Protocol (MCP) JSON-RPC 2.0 服务端 (stdio)",
    )
    mcp_p.add_argument(
        "--list-tools", action="store_true", help="打印注册的全部 MCP Tools 与 JSON Schema"
    )
    mcp_p.add_argument(
        "--call-tool", default=None, help="单次直接调用指定 MCP Tool 名称 (调试/自检用)"
    )
    mcp_p.add_argument("--args", default=None, help="配合 --call-tool 传入的 JSON 参数对象字符串")
    mcp_p.add_argument("--json", action="store_true", help="输出 JSON 格式")

    # 20. ensemble-screen (P2-2: Multi-Conformation Boltzmann Ensemble HTVS)
    ens_p = sub.add_parser(
        "ensemble-screen",
        help="多构象系综筛选一键编排（口袋 Cα Kabsch 自动叠合映射 + Boltzmann 自由能融合）",
    )
    ens_p.add_argument(
        "-r",
        "--receptor",
        action="append",
        required=True,
        help="受体构象条目 LABEL=PATH (至少指定 2 次，第 1 个为参考系)",
    )
    ens_p.add_argument(
        "-l", "--library", required=True, help="化合物库文件路径 (SMILES / SDF / CSV)"
    )
    ens_p.add_argument("--box-center", required=True, help="参考构象搜索盒中心 'x,y,z'")
    ens_p.add_argument("--box-size", default="22.5,22.5,22.5", help="搜索盒尺寸 'sx,sy,sz'")
    ens_p.add_argument("-o", "--out", default=None, help="输出目录")
    ens_p.add_argument(
        "--mode",
        choices=["screen", "al-screen"],
        default="screen",
        help="单构象运行模式: screen (默认, 共享配体库3D准备) 或 al-screen (主动学习)",
    )
    ens_p.add_argument("--weights", default=None, help="各构象先验权重，逗号分隔 (如 '0.7,0.3')")
    ens_p.add_argument(
        "--temperature", type=float, default=298.15, help="Boltzmann 融合温度 K (默认 298.15)"
    )
    ens_p.add_argument("--no-align", action="store_true", help="关闭口袋 Cα Kabsch 自动盒映射")
    ens_p.add_argument(
        "--keep-waters",
        default="none",
        help="保守结晶水保留策略: none|pocket|all 或 'A:324,A:332'",
    )
    ens_p.add_argument(
        "--water-max-bfactor", type=float, default=40.0, help="结晶水最大 B 因子阈值 (默认 40.0)"
    )
    ens_p.add_argument(
        "--water-min-hbonds", type=int, default=2, help="pocket 模式下最小极性氢键接触数 (默认 2)"
    )
    ens_p.add_argument(
        "--keep-metals", choices=["none", "auto", "all"], default="none", help="金属辅因子保留策略"
    )
    ens_p.add_argument("-e", "--engine", default="vina", help="对接引擎 (默认 vina)")
    ens_p.add_argument(
        "--seed", type=int, default=None, help="随机种子 (默认 OS CSPRNG，传入整数可确定性复现)"
    )
    ens_p.add_argument("-c", "--cpu", type=int, default=4, help="总 CPU 核心数 (默认 4)")
    ens_p.add_argument("--cpu-per-job", type=int, default=2, help="单任务 CPU 线程数 (默认 2)")
    ens_p.add_argument(
        "--prep-workers", type=int, default=1, help="配体库 3D 准备并行槽数 (默认 1)"
    )
    ens_p.add_argument("--no-tcm-mode", action="store_true", help="关闭中药糖苷双轨衍生")
    ens_p.add_argument("--tiered", action="store_true", help="启用三级漏斗裁剪")
    ens_p.add_argument("--no-ph-correction", action="store_true", help="关闭生理 pH 7.4 质子化")
    ens_p.add_argument(
        "--posecheck-gate", choices=["error", "warn"], default="warn", help="PoseCheck 门禁策略"
    )
    ens_p.add_argument("--resume", action="store_true", help="断点续跑")
    ens_p.add_argument("--init-batch", type=int, default=20, help="[al-screen] 第 0 轮种子抽样数")
    ens_p.add_argument("--batch-size", type=int, default=20, help="[al-screen] 每轮采集对接数")
    ens_p.add_argument("--rounds", type=int, default=3, help="[al-screen] 采集迭代轮数")
    ens_p.add_argument(
        "--acquisition", choices=["ucb", "ei", "greedy"], default="ucb", help="[al-screen] 采集函数"
    )
    ens_p.add_argument(
        "--target",
        choices=["affinity", "sile", "penalized"],
        default="affinity",
        help="[al-screen] 优化目标",
    )
    ens_p.add_argument(
        "--surrogate",
        choices=["auto", "tanimoto_gp", "ridge"],
        default="auto",
        help="[al-screen] 代理模型",
    )
    ens_p.add_argument("--kappa", type=float, default=1.5, help="[al-screen] UCB 探索系数 κ")
    ens_p.add_argument("--plateau-patience", type=int, default=2, help="[al-screen] 早停耐心轮数")
    ens_p.add_argument("--json", action="store_true", help="输出纯净 JSON 结果")

    # 21. estimate (v2.3 preflight screening estimator)
    est_p = sub.add_parser(
        "estimate",
        help="快速 2D 预检与算力估算（化合物规模/化学型/受体阻塞项/推荐工作流与引擎）",
    )
    est_p.add_argument("-l", "--library", required=True, help="化合物库路径 (SMI/CSV/TSV/SDF)")
    est_p.add_argument("-r", "--receptor", default=None, help="可选受体路径 (PDB/PDBQT/CIF)")
    est_p.add_argument("--box-size", default="22.5,22.5,22.5", help="搜索盒尺寸 'sx,sy,sz'")
    est_p.add_argument("-e", "--engine", default="auto", help="指定或自动选择引擎 (默认 auto)")
    est_p.add_argument("--tcm-mode", action="store_true", default=True, help="启用中药糖苷双轨估算")
    est_p.add_argument("--no-tcm-mode", action="store_true", help="关闭中药糖苷双轨估算")
    est_p.add_argument("-c", "--cpu", type=int, default=4, help="预计使用的 CPU 核数 (默认 4)")
    est_p.add_argument("--json", action="store_true", help="输出机器可读 JSON 格式")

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

        serve(host=args.host, port=int(args.port), reload=bool(args.reload))
        return 0

    if args.command == "engines":
        from .commands.engines import run_engines_command

        return run_engines_command(json_output=bool(getattr(args, "json", False)))

    if args.command == "demo":
        return _cmd_demo()

    if args.command == "prep":
        import json

        from .commands.prep import (
            receptor_kwargs_from_args,
            run_prep_ligand_headless,
            run_prep_ligand_interactive,
            run_prep_receptor,
            run_prep_receptor_interactive,
        )

        target = (args.target or "").lower()
        json_out = bool(getattr(args, "json", False))
        non_inter = bool(getattr(args, "non_interactive", False)) or json_out
        out_p = Path(args.out).expanduser().resolve() if getattr(args, "out", None) else None
        if target == "receptor":
            from ..models import PreparationError

            in_p = Path(args.input).expanduser().resolve() if args.input else None
            if non_inter and in_p is None:
                msg = "prep receptor 非交互模式必须提供 -i/--input 文件路径"
                if json_out:
                    print(
                        json.dumps({"ok": False, "exit_code": 2, "error": msg}, ensure_ascii=False)
                    )
                else:
                    print(f"参数错误: {msg}", file=sys.stderr)
                return 2
            try:
                kwargs = receptor_kwargs_from_args(args)
            except ValueError as exc:
                if json_out:
                    print(
                        json.dumps(
                            {"ok": False, "exit_code": 2, "error": str(exc)}, ensure_ascii=False
                        )
                    )
                else:
                    print(f"参数错误: {exc}", file=sys.stderr)
                return 2
            try:
                if non_inter and in_p is not None:
                    rec = run_prep_receptor(in_p, out_dir=out_p, quiet=json_out, **kwargs)
                    if json_out:
                        print(
                            json.dumps(
                                {
                                    "ok": True,
                                    "exit_code": 0,
                                    "receptor": rec.model_dump(mode="json"),
                                },
                                ensure_ascii=False,
                                indent=2,
                            )
                        )
                else:
                    run_prep_receptor_interactive(in_p, **kwargs)
            except (PreparationError, OSError) as exc:
                if json_out:
                    print(
                        json.dumps(
                            {"ok": False, "exit_code": 1, "error": str(exc)}, ensure_ascii=False
                        )
                    )
                else:
                    print(f"受体准备失败: {exc}", file=sys.stderr)
                return 1
            return 0
        if target == "ligand":
            from ..models import PreparationError

            if non_inter or args.input or getattr(args, "smiles", None):
                in_l = Path(args.input).expanduser().resolve() if args.input else None
                try:
                    lig = run_prep_ligand_headless(
                        input_path=in_l,
                        smiles=getattr(args, "smiles", None),
                        name=getattr(args, "name", None),
                        out_dir=out_p,
                        quiet=json_out,
                    )
                    if json_out:
                        print(
                            json.dumps(
                                {"ok": True, "exit_code": 0, "ligand": lig.model_dump(mode="json")},
                                ensure_ascii=False,
                                indent=2,
                            )
                        )
                    return 0
                except (ValueError, FileNotFoundError) as exc:
                    if json_out:
                        print(
                            json.dumps(
                                {"ok": False, "exit_code": 2, "error": str(exc)}, ensure_ascii=False
                            )
                        )
                    else:
                        print(f"参数错误: {exc}", file=sys.stderr)
                    return 2
                except PreparationError as exc:
                    if json_out:
                        print(
                            json.dumps(
                                {"ok": False, "exit_code": 1, "error": str(exc)}, ensure_ascii=False
                            )
                        )
                    else:
                        print(f"配体准备失败: {exc}", file=sys.stderr)
                    return 1
            run_prep_ligand_interactive()
            return 0
        if non_inter:
            msg = "prep 非交互模式必须指定目标: receptor 或 ligand"
            if json_out:
                print(json.dumps({"ok": False, "exit_code": 2, "error": msg}, ensure_ascii=False))
            else:
                print(f"参数错误: {msg}", file=sys.stderr)
            return 2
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
        from .commands.dock import run_dock_headless, run_dock_interactive

        use_headless = bool(
            getattr(args, "non_interactive", False)
            or getattr(args, "json", False)
            or getattr(args, "receptor", None)
            or getattr(args, "ligand", None)
            or getattr(args, "smiles", None)
            or getattr(args, "bundle", False)
        )
        if use_headless:
            return run_dock_headless(
                receptor_path=Path(args.receptor) if args.receptor else None,
                ligand_path=Path(args.ligand) if args.ligand else None,
                smiles=args.smiles,
                ligand_name=args.name,
                box_center_str=args.box_center,
                box_size_str=args.box_size,
                autobox_cocrystal=bool(args.autobox_cocrystal),
                autobox_pocket=bool(args.autobox_pocket),
                engine_name=args.engine,
                scoring=args.scoring,
                exhaustiveness=args.exhaustiveness,
                num_modes=args.num_modes,
                seed=args.seed,
                cpu=args.cpu,
                posecheck_gate=args.posecheck_gate,
                out_dir=Path(args.out) if args.out else None,
                demo=bool(args.demo),
                bundle=bool(args.bundle),
                json_output=bool(args.json),
            )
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
        opts: dict[str, bool] = {}
        if getattr(args, "recalculate", False):
            opts["recalculate"] = True
        if getattr(args, "json", False):
            opts["json"] = True
        return run_verify(target_path, options=opts or None)

    if args.command == "audit":
        if args.markdown:
            return _cmd_audit(args.job_id_or_path)
        from .commands.audit import run_audit

        opts_a = {"json": True} if getattr(args, "json", False) else None
        return run_audit(args.job_id_or_path, options=opts_a)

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

    if args.command == "inspect":
        from .commands.inspect_run import run_inspect

        return run_inspect(
            Path(args.run_dir).expanduser().resolve(),
            view=args.view,
            ligand_id=args.ligand_id,
            chemotype=args.chemotype,
            track=args.track,
            eliminated_by=args.eliminated_by,
            only_clean=bool(args.only_clean),
            cluster_reps_only=bool(args.cluster_reps_only),
            from_full_library=bool(args.from_full_library),
            sort_by=args.sort,
            limit=args.limit,
            pocket_probe=not bool(args.no_pocket_probe),
            json_output=bool(args.json),
        )

    if args.command == "refine":
        from .commands.refine import run_refine

        return run_refine(
            Path(args.target_path).expanduser().resolve(),
            out_dir=Path(args.out).expanduser().resolve() if args.out else None,
            receptor_path=Path(args.receptor).expanduser().resolve() if args.receptor else None,
            boltz_dir=Path(args.boltz_dir).expanduser().resolve() if args.boltz_dir else None,
            top_n=args.top_n,
            enable_relax=not bool(args.no_relax),
            backend=args.backend,
            max_steps=args.max_steps,
            restraint_k=args.restraint_k,
            pocket_shell_a=args.pocket_shell,
            rescore_vina=bool(args.rescore_vina),
            json_output=bool(args.json),
        )

    if args.command == "al-screen":
        from .commands.al_screen import run_al_screen_cli

        return run_al_screen_cli(
            receptor_path=Path(args.receptor),
            library_path=Path(args.library),
            box_center_str=args.box_center,
            box_size_str=args.box_size,
            out_dir=Path(args.out) if args.out else None,
            engine_name=args.engine,
            init_batch_size=args.init_batch,
            batch_per_round=args.batch_size,
            max_rounds=args.rounds,
            acquisition=args.acquisition,
            target=args.target,
            surrogate_model=args.surrogate,
            kappa=args.kappa,
            seed=args.seed,
            tcm_mode=not bool(args.no_tcm_mode),
            tiered_per_round=bool(args.tiered_per_round),
            cpu=args.cpu,
            cpu_per_job=args.cpu_per_job,
            prep_workers=args.prep_workers,
            no_ph_correction=bool(args.no_ph_correction),
            posecheck_gate=args.posecheck_gate,
            plateau_patience=args.plateau_patience,
            resume=bool(args.resume),
            json_output=bool(args.json),
        )

    if args.command == "mcp":
        from ..mcp_server import run_mcp_command

        return run_mcp_command(
            list_tools=bool(args.list_tools),
            call_tool=args.call_tool,
            args_json=args.args,
            json_output=bool(args.json),
        )

    if args.command == "estimate":
        import json

        from ..analysis.estimator import estimate_screening_plan

        tcm = not bool(args.no_tcm_mode)
        est = estimate_screening_plan(
            library_path=Path(args.library),
            receptor_path=Path(args.receptor) if args.receptor else None,
            box_size=str(args.box_size),
            engine=str(args.engine),
            tcm_mode=tcm,
            cpu=int(args.cpu),
        )
        if args.json:
            print(json.dumps(est, ensure_ascii=False, indent=2))
        else:
            status = "READY" if est["ready"] else "BLOCKED"
            print(
                f"estimate [{status}]: records={est['library']['n_total_records']} "
                f"effective_pool={est['effective_pool_estimate']} "
                f"recommended={est['recommended_workflow']} ({est['recommended_engine']}) "
                f"eta={est['estimated_runtime_minutes']['min']}-{est['estimated_runtime_minutes']['max']} min"
            )
            for b in est["blockers"]:
                print(f"  [BLOCKER] {b}")
            for w in est["warnings"]:
                print(f"  [WARN] {w}")
        return 0 if est["ready"] else 1

    if args.command == "ensemble-screen":
        from .commands.ensemble_screen import run_ensemble_screen_cli

        return run_ensemble_screen_cli(
            receptor_specs=list(args.receptor or []),
            library_path=Path(args.library),
            box_center_str=args.box_center,
            box_size_str=args.box_size,
            out_dir=Path(args.out) if args.out else None,
            mode=args.mode,
            weights_str=args.weights,
            temperature_k=args.temperature,
            align_receptors=not bool(args.no_align),
            keep_waters=args.keep_waters,
            keep_metals=args.keep_metals,
            water_max_bfactor=args.water_max_bfactor,
            water_min_hbonds=args.water_min_hbonds,
            engine_name=args.engine,
            seed=args.seed,
            cpu=args.cpu,
            cpu_per_job=args.cpu_per_job,
            prep_workers=args.prep_workers,
            tcm_mode=not bool(args.no_tcm_mode),
            tiered=bool(args.tiered),
            no_ph_correction=bool(args.no_ph_correction),
            posecheck_gate=args.posecheck_gate,
            resume=bool(args.resume),
            init_batch_size=args.init_batch,
            batch_per_round=args.batch_size,
            max_rounds=args.rounds,
            acquisition=args.acquisition,
            target=args.target,
            surrogate_model=args.surrogate,
            kappa=args.kappa,
            plateau_patience=args.plateau_patience,
            json_output=bool(args.json),
        )

    parser.print_help()
    return 2


__all__ = [
    "_cmd_audit",
    "_cmd_demo",
    "_cmd_engines",
    "main",
    "run_agent_repl",
]
