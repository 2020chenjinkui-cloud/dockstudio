"""Self-contained HTML report for a finished docking job (3Dmol.js via CDN).

M3 ("report v2"): optional section filtering (`sections`) and custom title."""

from __future__ import annotations

import csv
import html
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from .. import __version__
from ..models import DockJobRequest, DockResult, Interaction, PoseAnalysis, Project
from .crystal import (
    D9_THRESHOLD_A,
    INPLACE_METRIC,
    METRIC_LABELS_ZH,
    SUPERPOSED_METRIC,
    CrystalPoseRmsd,
)

ALL_SECTIONS = (
    "snapshot",
    "redocking",
    "scores",
    "interactions",
    "diagram",
    "viewer3d",
    "disclaimer",
)


def _esc(text: object) -> str:
    return html.escape(str(text))


def _js_json(text: str) -> str:
    """JSON for a JS string literal inside <script>: also neutralize </script>."""
    return json.dumps(text, ensure_ascii=False).replace("</", "<\\/")


def _fmt(value: object, ndigits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{ndigits}f}"
    return _esc(value)


_TYPE_LABELS = {
    "hbond": "氢键",
    "hydrophobic": "疏水接触",
    "pi_stacking": "π 堆积",
    "salt_bridge": "盐桥",
    "halogen": "卤键",
    "water_bridge": "水桥",
}


def _interactions_rows(interactions: list[Interaction]) -> str:
    if not interactions:
        return '<tr><td colspan="4" class="muted">未检测到相互作用</td></tr>'
    rows = []
    for i in interactions:
        rows.append(
            "<tr>"
            f"<td>{_esc(_TYPE_LABELS.get(i.type, i.type))}</td>"
            f"<td>{_esc(i.residue)}</td>"
            f"<td>{_fmt(i.distance)} Å</td>"
            f'<td class="muted">{_esc(i.detail)}</td>'
            "</tr>"
        )
    return "\n".join(rows)


def _poses_rows(result: DockResult) -> str:
    rows = []
    for pose in result.poses:
        rows.append(
            "<tr>"
            f"<td>{pose.index}</td>"
            f"<td><b>{pose.affinity:.2f}</b></td>"
            f"<td>{_fmt(pose.rmsd_lb)}</td>"
            f"<td>{_fmt(pose.rmsd_ub)}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def _pose_check_html(analysis: PoseAnalysis | None) -> str:
    if analysis is None or analysis.pose_check is None:
        return ""
    pc = analysis.pose_check
    badge = "✅ 通过" if pc.ok else "❌ 未通过"
    rows = (
        "".join(
            f"<tr><td>{_esc(i.rule)}</td><td>{_esc(i.severity)}</td><td>{_esc(i.message)}</td></tr>"
            for i in pc.issues
        )
        or '<tr><td colspan="3" class="muted">未发现问题</td></tr>'
    )
    return (
        f"<h3>姿态质检（{_esc(pc.source)}）：{badge}</h3>"
        f"<table><tr><th>规则</th><th>级别</th><th>说明</th></tr>{rows}</table>"
    )


def find_3dmol_bundle() -> Path | None:
    """Locate a local ``3Dmol-min.js`` bundle for offline/airgapped HTML viewers."""
    env_path = os.environ.get("DOCKSTUDIO_3DMOL_JS")
    if env_path and Path(env_path).is_file():
        return Path(env_path)
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "resources" / "js" / "3Dmol-min.js")
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "resources" / "js" / "3Dmol-min.js")
        candidates.append(exe_dir / "_internal" / "resources" / "js" / "3Dmol-min.js")
    repo_root = Path(__file__).resolve().parents[3]
    candidates.extend(
        [
            repo_root / "resources" / "js" / "3Dmol-min.js",
            repo_root / "apps" / "web" / "node_modules" / "3dmol" / "build" / "3Dmol-min.js",
        ]
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def _3dmol_script_tag(*, offline: bool = False) -> tuple[str, bool]:
    """Return ``(<script ...> tag, is_inlined)`` for 3Dmol.js."""
    if offline:
        bundle = find_3dmol_bundle()
        if bundle is not None:
            js = bundle.read_text(encoding="utf-8", errors="replace").replace("</", "<\\/")
            return f"<script>{js}</script>", True
    return '<script src="https://3Dmol.org/build/3Dmol-min.js"></script>', False


_WEBGL_TROUBLESHOOT_ZH = (
    "无法初始化 3D 视图：浏览器未检测到可用的 WebGL / WebGL2 硬件加速或 3Dmol 脚本未就绪。"
    "请尝试：1) 在 Chrome/Edge 设置中开启「使用硬件加速模式」；"
    "2) 更新显卡驱动或改用非无头图形终端浏览器打开；"
    "3) 若处于内网离线环境，请使用 --offline-viewer 打包本地 resources/js/3Dmol-min.js，"
    "或直接用 PyMOL 打开配套 inspect_top_hits.pml。"
)


def _inline_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _redocking_html(
    reference: str | None,
    series: dict[int, CrystalPoseRmsd] | None,
) -> str:
    """D9 block: the in-place verdict per pose, with the auxiliary metric beside it.

    Both numbers are always labelled with the function that produced them, so a
    reader cannot mistake the superimpose-first value for the verdict.
    """
    if not reference:
        return (
            "<h2>共晶配体自对接对照（D9）</h2>\n"
            '<p class="muted">该受体没有可用的共晶配体，D9 不适用（SKIP）。</p>\n'
        )
    if not series:
        return (
            "<h2>共晶配体自对接对照（D9）</h2>\n"
            f'<p class="muted">参考配体 {_esc(reference)}，但姿态文件缺失，无法计算（SKIP）。</p>\n'
        )

    rows = []
    for idx in sorted(series):
        r = series[idx]
        verdict = r.d9_status()
        badge = {"PASS": "✅ PASS", "FAIL": "❌ FAIL", "SKIP": "— SKIP"}[verdict]
        rows.append(
            "<tr>"
            f"<td>{idx}</td>"
            f"<td><b>{_fmt(r.inplace_rmsd, 3)}</b></td>"
            f"<td>{badge}</td>"
            f'<td class="muted">{_fmt(r.superposed_rmsd, 3)}</td>'
            "</tr>"
        )
    rows_html = "\n".join(rows)
    best = min(
        (r for r in series.values() if r.inplace_rmsd is not None),
        key=lambda r: r.inplace_rmsd,
        default=None,
    )
    best_line = (
        f"<p>best-of-{len(series)}（按 D9 原位口径取最优）：<b>{_fmt(best.inplace_rmsd, 3)} Å</b>"
        f" → {best.d9_status()}</p>\n"
        if best is not None
        else ""
    )
    return (
        "<h2>共晶配体自对接对照（D9）</h2>\n"
        "<table>\n"
        '<tr><th style="width:auto"># 姿态</th>'
        '<th style="width:auto">原位 RMSD (Å)</th>'
        f'<th style="width:auto">D9 判定 (≤ {D9_THRESHOLD_A:.1f} Å)</th>'
        '<th style="width:auto">叠合 RMSD (Å，辅助)</th></tr>\n'
        f"{rows_html}\n</table>\n"
        f"{best_line}"
        f'<p class="muted">参考配体：{_esc(reference)}。判据口径 <code>{_esc(INPLACE_METRIC)}</code>'
        f"（{_esc(METRIC_LABELS_ZH[INPLACE_METRIC])}，rdMolAlign.CalcRMS，不叠合）；"
        f"辅助口径 <code>{_esc(SUPERPOSED_METRIC)}</code>"
        f"（{_esc(METRIC_LABELS_ZH[SUPERPOSED_METRIC])}，rdMolAlign.GetBestRMS）"
        "对刚体位移不敏感，不可用作 D9 结论。</p>\n"
    )


def _ensure_protein_pdb(rec_path: Path | None, work_dir: Path) -> Path | None:
    """Return a clean PDB protein file for interaction analysis, converting PDBQT when needed."""
    if rec_path is None or not rec_path.is_file():
        return None
    if rec_path.suffix.lower() == ".pdb":
        return rec_path
    # Prefer sibling/parent prepared PDB files first
    search_bases = [rec_path.parent, work_dir.parent]
    for base in search_bases:
        if not base.is_dir():
            continue
        for name in ("receptor_protein.pdb", "receptor_clean.pdb", "original.pdb"):
            cand = base / name
            if cand.is_file():
                return cand
        for prep_cand in sorted(base.glob("prep_*/*/receptor_protein.pdb")):
            if prep_cand.is_file():
                return prep_cand
    # Convert PDBQT -> minimal valid PDB (cols 1..54 + inferred element cols 77..78)
    pdb_lines: list[str] = []
    for line in rec_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            ad_type = line[77:].strip().upper() if len(line) >= 78 else ""
            if ad_type in ("HD", "HS", "H"):
                elem = "H"
            elif ad_type in ("A", "C"):
                elem = "C"
            elif ad_type in ("NA", "NS", "N"):
                elem = "N"
            elif ad_type in ("OA", "OS", "O"):
                elem = "O"
            elif ad_type in ("SA", "S"):
                elem = "S"
            elif ad_type in ("CL", "BR", "FE", "MG", "ZN", "MN", "CA", "CU", "NI", "CO"):
                elem = ad_type[:2]
            elif ad_type:
                elem = ad_type[0]
            else:
                raw_name = line[12:16].strip().lstrip("0123456789")
                elem = raw_name[:1].upper() if raw_name else "C"
            core = line[:54]
            pdb_lines.append(f"{core:<54s}  1.00  0.00          {elem:>2s}")
    if not pdb_lines:
        return None
    pdb_lines.append("END")
    work_dir.mkdir(parents=True, exist_ok=True)
    out_pdb = work_dir / "_rec_from_pdbqt.pdb"
    out_pdb.write_text("\n".join(pdb_lines) + "\n", encoding="utf-8")
    return out_pdb


def _extract_cocrystal_fallback_pdb(pdb_path: Path | None) -> str:
    """Extract the largest non-water/non-ion HETATM ligand block from a PDB as fallback reference."""
    if pdb_path is None or not pdb_path.is_file() or pdb_path.suffix.lower() != ".pdb":
        return ""
    skip_res = {"HOH", "WAT", "DOD", "SO4", "PO4", "GOL", "EDO", "PEG", "DMS", "CL", "NA", "K", "MG", "ZN", "CA", "FE", "MN", "CO", "NI", "CU", "ACE", "NME"}
    groups: dict[tuple[str, str, str], list[str]] = {}
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("HETATM") or len(line) < 54:
            continue
        resn = line[17:20].strip().upper()
        if resn in skip_res:
            continue
        chain = line[21:22].strip()
        resi = line[22:26].strip()
        groups.setdefault((resn, chain, resi), []).append(line)
    if not groups:
        return ""
    best_lines = max(groups.values(), key=len)
    if len(best_lines) < 6:
        return ""
    return "\n".join(best_lines + ["END"]) + "\n"


def _discover_cocrystal(
    root: Path,
    rec_path: Path | None,
    cocrystal_path: Path | None = None,
) -> tuple[str, str]:
    """Return ``(ref_text, ref_fmt)`` searching explicit path, run dir, receptor dir, and sibling prep dirs."""
    if cocrystal_path is not None and cocrystal_path.is_file():
        return _inline_file(cocrystal_path), cocrystal_path.suffix.lstrip(".").lower() or "sdf"

    search_dirs: list[Path] = [root, root / "receptor", root.parent]
    if rec_path is not None:
        search_dirs.append(rec_path.parent)
    for base in (root, root.parent):
        if base.is_dir():
            for d in sorted(base.glob("prep_*/*")):
                if d.is_dir():
                    search_dirs.append(d)
    seen: set[Path] = set()
    for base in search_dirs:
        if not base.is_dir():
            continue
        rb = base.resolve()
        if rb in seen:
            continue
        seen.add(rb)
        for candidate in [base / "crystal_ligand.sdf", *sorted(base.glob("cocrystal_*.sdf"))]:
            if candidate.is_file():
                return _inline_file(candidate), "sdf"
    fb = _extract_cocrystal_fallback_pdb(rec_path)
    if fb:
        return fb, "pdb"
    return "", "sdf"


def generate_report(
    project: Project,
    request: DockJobRequest,
    result: DockResult,
    pose_analyses: list[PoseAnalysis],
    receptor_pdb_path: Path,
    pose_sdf_paths: list[Path],
    receptor_name: str,
    ligand_name: str,
    sections: list[str] | None = None,
    title: str | None = None,
    diagram_svg: str = "",
    crystal_reference: str | None = None,
    crystal_rmsd_series: dict[int, CrystalPoseRmsd] | None = None,
    *,
    crystal_sdf_path: Path | None = None,
    offline_3dmol: bool = True,
) -> str:
    """Render a modern self-contained interactive HTML report (all poses + co-crystal + 3D HUD).

    `sections` selects a subset of ALL_SECTIONS (default: all)."""
    want = set(sections) if sections else set(ALL_SECTIONS)
    top_analysis = pose_analyses[0] if pose_analyses else None
    receptor_pdb = _inline_file(receptor_pdb_path)
    top_pose_sdf = _inline_file(pose_sdf_paths[0]) if pose_sdf_paths else ""
    report_title = (title or "").strip()[:80] or f"{project.name} 分子对接报告"

    # Discover co-crystal SDF for the interactive 3D overlay toggle
    crystal_text = ""
    crystal_fmt = "sdf"
    if crystal_sdf_path is not None and crystal_sdf_path.is_file():
        crystal_text = _inline_file(crystal_sdf_path)
        crystal_fmt = crystal_sdf_path.suffix.lstrip(".").lower() or "sdf"
    elif receptor_pdb_path is not None:
        crystal_text, crystal_fmt = _discover_cocrystal(
            Path(receptor_pdb_path).parent, receptor_pdb_path, None
        )

    # Inline ALL poses + per-pose interaction coordinates for live pose switching
    analyses_by_idx = {a.pose_index: a for a in pose_analyses}
    all_poses_payload: list[dict[str, Any]] = []
    for idx, pose in enumerate(result.poses, start=1):
        p_sdf = _inline_file(pose_sdf_paths[idx - 1]) if idx - 1 < len(pose_sdf_paths) else ""
        ana = analyses_by_idx.get(pose.index)
        c_list: list[dict[str, Any]] = []
        if ana is not None:
            for item in ana.interactions:
                c_list.append(
                    {
                        "type": item.type,
                        "residue": item.residue,
                        "distance": round(float(item.distance), 2) if item.distance is not None else None,
                        "angle": item.angle,
                        "detail": item.detail,
                        "p_coords": item.protein_coords,
                        "l_coords": item.ligand_coords,
                    }
                )
        d9_obj = crystal_rmsd_series.get(pose.index) if crystal_rmsd_series else None
        all_poses_payload.append(
            {
                "index": pose.index,
                "affinity": round(float(pose.affinity), 3),
                "rmsd_lb": pose.rmsd_lb,
                "rmsd_ub": pose.rmsd_ub,
                "sdf": p_sdf,
                "d9_inplace": d9_obj.inplace_rmsd if d9_obj else None,
                "d9_status": d9_obj.d9_status() if d9_obj else "",
                "contacts": c_list,
            }
        )

    box = result.box
    params = result.params
    engine_line = (
        f"{_esc(result.engine)} {_esc(result.engine_version)} · 打分函数 {_esc(params.scoring)}"
    )
    snapshot_rows = [
        ("项目", project.name),
        ("生成时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ("引擎", engine_line),
        ("受体", receptor_name),
        ("配体", ligand_name),
        ("受体 ID", request.receptor_id),
        ("配体 ID", request.ligand_id),
        ("盒子中心", f"({box.center[0]:.2f}, {box.center[1]:.2f}, {box.center[2]:.2f}) Å"),
        ("盒子尺寸", f"{box.size[0]:.1f} × {box.size[1]:.1f} × {box.size[2]:.1f} Å"),
        (
            "采样参数",
            f"exhaustiveness={params.exhaustiveness}, num_modes={params.num_modes}, "  # noqa: ISC004
            f"energy_range={params.energy_range}, cpu={params.cpu}, seed={params.seed}",
        ),
    ]
    snapshot_html = "\n".join(
        f"<tr><th>{_esc(k)}</th><td>{_esc(v)}</td></tr>" for k, v in snapshot_rows
    )
    NOW_TAG = datetime.now().strftime("%Y-%m-%d %H:%M")

    # KPI summary strip
    top_aff = min((p.affinity for p in result.poses), default=None)
    best_d9 = (
        min(
            (r for r in crystal_rmsd_series.values() if r.inplace_rmsd is not None),
            key=lambda r: r.inplace_rmsd,
            default=None,
        )
        if crystal_rmsd_series
        else None
    )
    d9_kpi = f"{best_d9.inplace_rmsd:.3f} Å" if best_d9 is not None else "SKIP"
    d9_cls = (
        "kpi-ok"
        if (best_d9 is not None and best_d9.d9_status() == "PASS")
        else ("kpi-bad" if best_d9 is not None else "")
    )
    pc_top = top_analysis.pose_check if top_analysis else None
    pc_kpi = ("PASS" if pc_top.ok else "FAIL") if pc_top is not None else "—"
    pc_cls = "kpi-ok" if (pc_top and pc_top.ok) else ("kpi-bad" if pc_top else "")
    n_inter = len(top_analysis.interactions) if top_analysis else 0

    redocking_block = ""
    if "redocking" in want:
        redocking_block = f'<section class="card">\n{_redocking_html(crystal_reference, crystal_rmsd_series)}\n</section>\n'

    snapshot_block = ""
    if "snapshot" in want:
        snapshot_block = f'<section class="card">\n<h2>任务快照</h2>\n<table class="kv-tbl">\n{snapshot_html}\n</table>\n</section>\n'

    scores_block = ""
    if "scores" in want:
        interactive_rows = "\n".join(
            f'<tr class="pose-row{" active" if i == 0 else ""}" data-pose-idx="{pose.index}">'
            f"<td><b>#{pose.index}</b></td>"
            f"<td><b>{pose.affinity:.2f}</b></td>"
            f"<td>{_fmt(pose.rmsd_lb)}</td>"
            f"<td>{_fmt(pose.rmsd_ub)}</td>"
            "</tr>"
            for i, pose in enumerate(result.poses)
        )
        scores_block = (
            '<section class="card">\n'
            "<h2>姿态打分</h2>\n<table>\n"
            '<tr><th style="width:auto">#</th><th style="width:auto">打分 (kcal/mol)</th>\n'
            '    <th style="width:auto">RMSD 下界 (Å)</th><th style="width:auto">RMSD 上界 (Å)</th></tr>\n'
            f"{interactive_rows}\n</table>\n"
            f'<p class="muted">共 {len(result.poses)} 个姿态，按打分升序；点击任意行可在 3D 视窗中实时切换。</p>\n'
            "</section>\n"
        )

    interactions_block = ""
    if "interactions" in want:
        warnings_html = "".join(
            f'<p class="muted">警告: {_esc(w)}</p>'
            for w in (top_analysis.warnings if top_analysis else [])
        )
        inter_rows = (
            "\n".join(
                f'<tr class="inter-row" data-res="{_esc(it.residue)}">'
                f"<td>{_esc(_TYPE_LABELS.get(it.type, it.type))}</td>"
                f"<td><b>{_esc(it.residue)}</b></td>"
                f"<td>{_fmt(it.distance)} Å</td>"
                f'<td class="muted">{_esc(it.detail)}</td>'
                "</tr>"
                for it in (top_analysis.interactions if top_analysis else [])
            )
            or '<tr><td colspan="4" class="muted">未检测到相互作用</td></tr>'
        )
        interactions_block = (
            '<section class="card">\n'
            f"<h2>Top 姿态相互作用（{_esc(top_analysis.source if top_analysis else 'n/a')} 分析）</h2>\n"
            "<table>\n"
            '<tr><th style="width:auto">类型</th><th style="width:auto">残基</th>\n'
            '    <th style="width:auto">距离</th><th style="width:auto">备注</th></tr>\n'
            f"{inter_rows}\n</table>\n"
            f"{warnings_html}\n{_pose_check_html(top_analysis)}\n"
            "</section>\n"
        )

    diagram_block = ""
    if "diagram" in want and diagram_svg:
        diagram_block = f'<section class="card">\n<h2>2D 相互作用示意图</h2>\n<div class="diagram-box">{diagram_svg}</div>\n</section>\n'

    viewer_block = ""
    if "viewer3d" in want:
        receptor_json = _js_json(receptor_pdb)
        pose_json = _js_json(top_pose_sdf)
        crystal_json = _js_json(crystal_text)
        poses_json = _js_json(json.dumps(all_poses_payload, ensure_ascii=False))
        script_tag, _ = _3dmol_script_tag(offline=offline_3dmol)
        webgl_msg = _js_json(_WEBGL_TROUBLESHOOT_ZH)
        pose_pills = "".join(
            f'<button type="button" class="pill-btn{" on" if i == 0 else ""}" data-pose-idx="{p["index"]}">'
            f"#{p['index']} ({p['affinity']:.2f})</button>"
            for i, p in enumerate(all_poses_payload)
        )
        viewer_block = (
            '<section class="card viewer-card">\n'
            '<div class="sec-hdr"><h2>3D 结合模式</h2>'
            f'<div class="pose-pills" id="posePills">{pose_pills}</div></div>\n'
            f"{script_tag}\n"
            '<div id="viewer-webgl-alert" class="alert" style="display:none;"></div>\n'
            '<div class="viewer-stage">\n'
            '  <div class="hud">\n'
            '    <button type="button" class="hbtn on" id="rShowDocked">对接构象</button>\n'
            '    <button type="button" class="hbtn on" id="rShowRef">共晶对照</button>\n'
            '    <button type="button" class="hbtn" id="rLoadRef">+ 加载共晶</button>\n'
            '    <input type="file" id="rRefFile" accept=".sdf,.pdb,.mol,.mol2,.pdbqt" hidden />\n'
            '    <button type="button" class="hbtn on" id="rShowPocket">5Å 口袋侧链</button>\n'
            '    <button type="button" class="hbtn on" id="rContacts">作用虚线</button>\n'
            '    <button type="button" class="hbtn on" id="rLabels">残基标签</button>\n'
            '    <button type="button" class="hbtn" id="rSurface">表面</button>\n'
            '    <select id="rRecStyle" class="hsel" aria-label="受体样式"><option value="cartoon">飘带</option><option value="line">细线</option><option value="hide">隐藏</option></select>\n'
            '    <button type="button" class="hbtn" id="rReset">复位</button>\n'
            '    <button type="button" class="hbtn" id="rTheme">深色</button>\n'
            '    <button type="button" class="hbtn" id="rPng">PNG</button>\n'
            "  </div>\n"
            '  <div id="viewer"></div>\n'
            '  <div id="rStatus" class="r-status">准备就绪</div>\n'
            "</div>\n"
            "<script>\n(function() {\n"
            f"  const webglErrMsg = {webgl_msg};\n"
            "  const alertBox = document.getElementById('viewer-webgl-alert');\n"
            "  const canvas = document.createElement('canvas');\n"
            "  const gl = canvas.getContext('webgl2') || canvas.getContext('webgl') || canvas.getContext('experimental-webgl');\n"
            "  if (!gl || typeof $3Dmol === 'undefined') {\n"
            "    if (alertBox) { alertBox.style.display = 'block'; alertBox.textContent = webglErrMsg; }\n"
            "    return;\n"
            "  }\n"
            f"  const receptorPDB = {receptor_json};\n"
            f"  const poseSDF = {pose_json};\n"
            f"  const crystalSDF = {crystal_json};\n"
            f"  const crystalFmt = {_js_json(crystal_fmt)};\n"
            f"  const allPoses = JSON.parse({poses_json});\n"
            "  const POLAR = new Set(['N','O','S','F','CL','BR']);\n"
            "  const st = { poseIdx: allPoses.length ? allPoses[0].index : 1, docked: true, ref: true, pocket: true, contacts: true, labels: true, surface: false, recStyle: 'cartoon', dark: false };\n"
            "  if (typeof $3Dmol.setSyncSurface === 'function') $3Dmol.setSyncSurface(true);\n"
            "  const viewer = $3Dmol.createViewer('viewer', { backgroundColor: '#ffffff' });\n"
            "  const recModel = receptorPDB ? viewer.addModel(receptorPDB, 'pdb') : null;\n"
            "  let refModel = crystalSDF && crystalSDF.trim() ? viewer.addModel(crystalSDF, crystalFmt) : null;\n"
            "  let ligModel = null, activeLabels = [], activeShapes = [], prevResis = [];\n"
            "  const statusEl = document.getElementById('rStatus');\n"
            "  const setSt = (m) => { if (statusEl) statusEl.textContent = m; };\n"
            "  function cColor(t) { return t === 'hbond' ? '#d97706' : (t === 'pi_stacking' ? '#0891b2' : ((t === 'salt_bridge' || t === 'halogen') ? '#db2777' : '#2563eb')); }\n"
            "  function parseRes(lbl) { const m = /([A-Za-z]+)?\\s*(\\d+)(?::([A-Za-z0-9_]+))?/.exec(lbl || ''); return m ? { resi: parseInt(m[2], 10), chain: m[3] || '' } : null; }\n"
            "  function geomContacts() {\n"
            "    if (!recModel || !ligModel) return [];\n"
            "    const rA = recModel.selectedAtoms({ hetflag: false }), lA = ligModel.selectedAtoms({});\n"
            "    const bp = new Map(), bh = new Map();\n"
            "    for (const la of lA) {\n"
            "      const le = (la.elem || '').toUpperCase(); if (le === 'H') continue;\n"
            "      const lp = POLAR.has(le);\n"
            "      for (const ra of rA) {\n"
            "        const re = (ra.elem || '').toUpperCase(); if (re === 'H') continue;\n"
            "        const dx = ra.x - la.x, dy = ra.y - la.y, dz = ra.z - la.z, d2 = dx*dx + dy*dy + dz*dz;\n"
            "        if (d2 > 16 || d2 < 1.2) continue;\n"
            "        const d = Math.sqrt(d2), rk = (ra.resn || 'RES') + ra.resi + ':' + (ra.chain || 'A');\n"
            "        if (lp && POLAR.has(re) && d <= 3.5) { if (!bp.has(rk) || d < bp.get(rk).distance) bp.set(rk, { type:'hbond', residue:rk, distance:Number(d.toFixed(2)), p_coords:[ra.x,ra.y,ra.z], l_coords:[la.x,la.y,la.z] }); }\n"
            "        else if (le === 'C' && re === 'C' && d <= 4.0) { if (!bh.has(rk) || d < bh.get(rk).distance) bh.set(rk, { type:'hydrophobic', residue:rk, distance:Number(d.toFixed(2)), p_coords:[ra.x,ra.y,ra.z], l_coords:[la.x,la.y,la.z] }); }\n"
            "      }\n"
            "    }\n"
            "    return [...Array.from(bp.values()).sort((a,b)=>a.distance-b.distance).slice(0,8), ...Array.from(bh.values()).sort((a,b)=>a.distance-b.distance).slice(0,8)];\n"
            "  }\n"
            "  function curContacts(p) { const pre = (p && p.contacts || []).filter(c => c.p_coords && c.l_coords); return pre.length ? pre : geomContacts(); }\n"
            "  function nearResis(dist) {\n"
            "    if (!recModel || !ligModel) return [];\n"
            "    const r2 = dist*dist, rA = recModel.selectedAtoms({ hetflag: false }), lA = ligModel.selectedAtoms({});\n"
            "    const s = new Set();\n"
            "    for (const ra of rA) { for (const la of lA) { const dx=ra.x-la.x, dy=ra.y-la.y, dz=ra.z-la.z; if (dx*dx+dy*dy+dz*dz<=r2) { s.add(ra.resi); break; } } }\n"
            "    return Array.from(s);\n"
            "  }\n"
            "  function baseRecStyle() {\n"
            "    if (st.recStyle === 'hide') return {};\n"
            "    if (st.recStyle === 'line') return { line: { colorscheme: 'slate', opacity: 0.72 } };\n"
            "    return { cartoon: { color: st.dark ? '#64748b' : '#94a3b8', opacity: st.dark ? 0.74 : 0.85 } };\n"
            "  }\n"
            "  function clearOverlays() {\n"
            "    for (const sh of activeShapes) { try { viewer.removeShape(sh); } catch(_) {} } activeShapes = [];\n"
            "    viewer.removeAllShapes();\n"
            "    for (const lb of activeLabels) { try { viewer.removeLabel(lb); } catch(_) {} } activeLabels = [];\n"
            "    if (typeof viewer.removeAllLabels === 'function') { try { viewer.removeAllLabels(); } catch(_) {} }\n"
            "  }\n"
            "  function syncOverlays() {\n"
            "    const p = allPoses.find(x => x.index === st.poseIdx) || allPoses[0];\n"
            "    clearOverlays();\n"
            "    const bStyle = baseRecStyle();\n"
            "    if (recModel) {\n"
            "      const next = (st.pocket && st.recStyle !== 'hide') ? nearResis(5.0) : [];\n"
            "      const touched = Array.from(new Set([...prevResis, ...next]));\n"
            "      if (touched.length) viewer.setStyle({ model: recModel, resi: touched }, bStyle);\n"
            "      if (next.length) viewer.addStyle({ model: recModel, resi: next }, { ...bStyle, stick: { colorscheme: st.dark ? 'amino' : 'grayCarbon', radius: 0.12 } });\n"
            "      prevResis = next;\n"
            "    }\n"
            "    if (ligModel) {\n"
            "      ligModel.setStyle({}, st.docked ? { stick: { colorscheme: 'greenCarbon', radius: 0.23 } } : {});\n"
            "      if (st.docked && ligModel.show) ligModel.show(); if (!st.docked && ligModel.hide) ligModel.hide();\n"
            "    }\n"
            "    const refBtn = document.getElementById('rShowRef');\n"
            "    if (!refModel) { refBtn.classList.remove('on'); refBtn.textContent = '共晶 (未内置)'; }\n"
            "    else {\n"
            "      refBtn.classList.toggle('on', st.ref); refBtn.textContent = '共晶对照';\n"
            "      refModel.setStyle({}, st.ref ? { stick: { color: '#ec4899', radius: 0.17, opacity: 0.85 } } : {});\n"
            "      if (st.ref && refModel.show) refModel.show(); if (!st.ref && refModel.hide) refModel.hide();\n"
            "    }\n"
            "    const contacts = curContacts(p);\n"
            "    let nLines = 0, nLbl = 0;\n"
            "    if (st.contacts && contacts.length) {\n"
            "      const polar = contacts.filter(c => c.type !== 'hydrophobic');\n"
            "      const hydro = contacts.filter(c => c.type === 'hydrophobic').slice(0, 6);\n"
            "      const drawList = [...polar, ...hydro];\n"
            "      const groups = new Map();\n"
            "      for (const c of drawList) { const col = cColor(c.type); if (!groups.has(col)) groups.set(col, []); groups.get(col).push(c); }\n"
            "      for (const [col, items] of groups.entries()) {\n"
            "        const shp = viewer.addShape({ color: col });\n"
            "        for (const c of items) { shp.addDashedCylinder({ start:{x:c.p_coords[0],y:c.p_coords[1],z:c.p_coords[2]}, end:{x:c.l_coords[0],y:c.l_coords[1],z:c.l_coords[2]}, radius: c.type==='hydrophobic'?0.04:0.065, dashLength:0.24, gapLength:0.16 }); nLines++; }\n"
            "        activeShapes.push(shp);\n"
            "      }\n"
            "    }\n"
            "    if (st.labels && recModel) {\n"
            "      const bg = st.dark ? 'rgba(11,15,25,0.82)' : 'rgba(255,255,255,0.88)';\n"
            "      const seen = new Set();\n"
            "      for (const c of contacts.slice(0, 10)) {\n"
            "        const t = parseRes(c.residue); if (!t || seen.has(t.resi)) continue; seen.add(t.resi);\n"
            "        let ats = t.chain ? recModel.selectedAtoms({ chain: t.chain, resi: t.resi, atom: 'CA' }) : [];\n"
            "        if (!ats.length) ats = recModel.selectedAtoms({ resi: t.resi, atom: 'CA' });\n"
            "        const pos = ats.length ? { x: ats[0].x, y: ats[0].y, z: ats[0].z } : (c.p_coords ? { x:c.p_coords[0], y:c.p_coords[1], z:c.p_coords[2] } : null);\n"
            "        if (!pos) continue;\n"
            "        activeLabels.push(viewer.addLabel(c.residue, { position: pos, fontSize: 10.5, fontColor: cColor(c.type), backgroundColor: bg, backgroundOpacity: 0.85, borderThickness: 0 }));\n"
            "        nLbl++;\n"
            "      }\n"
            "    }\n"
            "    viewer.render();\n"
            "    setSt(`Pose #${st.poseIdx} (${p ? p.affinity.toFixed(2) : '—'} kcal/mol) · 虚线 ${nLines} · 标签 ${nLbl}`);\n"
            "  }\n"
            "  function loadPose(idx, zoom) {\n"
            "    const p = allPoses.find(x => x.index === idx) || allPoses[0];\n"
            "    const sdf = (p && p.sdf) ? p.sdf : poseSDF;\n"
            "    st.poseIdx = p ? p.index : 1;\n"
            "    if (ligModel) { viewer.removeModel(ligModel); ligModel = null; }\n"
            "    if (sdf) ligModel = viewer.addModel(sdf, 'sdf');\n"
            "    if (recModel) { viewer.setStyle({ model: recModel }, baseRecStyle()); prevResis = []; }\n"
            "    syncOverlays();\n"
            "    for (const el of document.querySelectorAll('[data-pose-idx]')) el.classList.toggle('on', Number(el.dataset.poseIdx) === st.poseIdx) || el.classList.toggle('active', Number(el.dataset.poseIdx) === st.poseIdx);\n"
            "    if (zoom && ligModel) viewer.zoomTo({ model: ligModel }, 240);\n"
            "  }\n"
            "  function toggleSurf(on) {\n"
            "    viewer.removeAllSurfaces();\n"
            "    if (on && recModel) {\n"
            "      const rs = nearResis(6.5);\n"
            "      if (rs.length) viewer.addSurface($3Dmol.SurfaceType.VDW, { opacity: 0.35, color: st.dark ? '#cbd5e1' : '#94a3b8' }, { model: recModel, hetflag: false, resi: rs });\n"
            "    }\n"
            "    viewer.render();\n"
            "  }\n"
            "  document.getElementById('rShowDocked').onclick = (e) => { st.docked = !st.docked; e.currentTarget.classList.toggle('on', st.docked); syncOverlays(); };\n"
            "  document.getElementById('rShowRef').onclick = () => { if (!refModel) { document.getElementById('rRefFile').click(); return; } st.ref = !st.ref; syncOverlays(); };\n"
            "  document.getElementById('rLoadRef').onclick = () => document.getElementById('rRefFile').click();\n"
            "  document.getElementById('rRefFile').onchange = (e) => {\n"
            "    const f = e.currentTarget.files && e.currentTarget.files[0]; if (!f) return;\n"
            "    const rd = new FileReader();\n"
            "    rd.onload = () => {\n"
            "      if (refModel) { try { viewer.removeModel(refModel); } catch(_) {} }\n"
            "      const ext = (f.name.split('.').pop() || 'sdf').toLowerCase();\n"
            "      refModel = viewer.addModel(String(rd.result || ''), ext === 'mol' ? 'sdf' : ext);\n"
            "      st.ref = true; syncOverlays();\n"
            "    };\n"
            "    rd.readAsText(f);\n"
            "  };\n"
            "  document.getElementById('rShowPocket').onclick = (e) => { st.pocket = !st.pocket; e.currentTarget.classList.toggle('on', st.pocket); syncOverlays(); };\n"
            "  document.getElementById('rContacts').onclick = (e) => { st.contacts = !st.contacts; e.currentTarget.classList.toggle('on', st.contacts); syncOverlays(); };\n"
            "  document.getElementById('rLabels').onclick = (e) => { st.labels = !st.labels; e.currentTarget.classList.toggle('on', st.labels); syncOverlays(); };\n"
            "  document.getElementById('rSurface').onclick = (e) => { st.surface = !st.surface; e.currentTarget.classList.toggle('on', st.surface); toggleSurf(st.surface); };\n"
            "  document.getElementById('rRecStyle').onchange = (e) => { st.recStyle = e.currentTarget.value; if (recModel) { viewer.setStyle({ model: recModel }, baseRecStyle()); prevResis = []; } syncOverlays(); };\n"
            "  document.getElementById('rReset').onclick = () => { if (ligModel) viewer.zoomTo({ model: ligModel }, 260); else viewer.zoomTo(); };\n"
            "  document.getElementById('rTheme').onclick = (e) => {\n"
            "    st.dark = !st.dark; document.body.classList.toggle('dark', st.dark);\n"
            "    e.currentTarget.textContent = st.dark ? '浅色' : '深色';\n"
            "    viewer.setBackgroundColor(st.dark ? '#0b0f19' : '#ffffff');\n"
            "    if (recModel) { viewer.setStyle({ model: recModel }, baseRecStyle()); prevResis = []; }\n"
            "    syncOverlays(); if (st.surface) toggleSurf(true);\n"
            "  };\n"
            "  document.getElementById('rPng').onclick = () => { const a = document.createElement('a'); a.href = viewer.pngURI(); a.download = 'dockstudio_pose_' + st.poseIdx + '.png'; a.click(); };\n"
            "  for (const el of document.querySelectorAll('[data-pose-idx]')) el.addEventListener('click', () => loadPose(Number(el.dataset.poseIdx), true));\n"
            "  for (const tr of document.querySelectorAll('.inter-row[data-res]')) tr.addEventListener('click', () => { const t = parseRes(tr.dataset.res); if (t && recModel) { viewer.zoomTo({ model: recModel, resi: [t.resi] }, 260); setSt('已定位残基 ' + tr.dataset.res); } });\n"
            "  window.__dockstudioReportDebug = { viewer, state: st, getCounts: () => ({ hasRec: !!recModel, hasRef: !!refModel, hasLig: !!ligModel, nShapes: activeShapes.length, nLabels: activeLabels.length }) };\n"
            "  loadPose(st.poseIdx, false);\n"
            "  if (ligModel) viewer.zoomTo({ model: ligModel }, 0); else viewer.zoomTo();\n"
            "  viewer.render();\n"
            "})();\n</script>\n"
            "</section>\n"
        )

    disclaimer_block = ""
    if "disclaimer" in want:
        disclaimer_block = (
            '<div class="disclaimer">\n<b>免责声明：</b>对接打分（kcal/mol）是经验打分函数的相对排序指标，\n'
            "<b>不是</b>实验结合亲和力实测值，仅可用于同一靶点同一配体系列内的相对比较。\n</div>\n"
        )

    kpi_html = (
        '<div class="kpi-strip">'
        f'<div class="kpi"><span class="kpi-l">Top 亲和力</span><span class="kpi-v">{f"{top_aff:.2f}" if top_aff is not None else "—"}<small> kcal/mol</small></span></div>'
        f'<div class="kpi {d9_cls}"><span class="kpi-l">D9 原位 RMSD</span><span class="kpi-v">{d9_kpi}</span></div>'
        f'<div class="kpi {pc_cls}"><span class="kpi-l">PoseCheck 门禁</span><span class="kpi-v">{pc_kpi}</span></div>'
        f'<div class="kpi"><span class="kpi-l">Top 姿态互作</span><span class="kpi-v">{n_inter}<small> 项</small></span></div>'
        f'<div class="kpi"><span class="kpi-l">共晶参考</span><span class="kpi-v">{"已内置" if crystal_text else "可导入"}</span></div>'
        "</div>"
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{_esc(report_title)} — DockStudio</title>
<style>
  :root {{
    --bg: #f1f5f9; --card: #ffffff; --ink: #0f172a; --ink2: #334155; --muted: #64748b;
    --border: #e2e8f0; --accent: #0284c7; --accent-soft: #e0f2fe;
    --ok: #059669; --ok-soft: #ecfdf5; --bad: #dc2626; --bad-soft: #fef2f2;
    --warn-bg: #fffbeb; --warn-bd: #fcd34d; --warn-tx: #92400e;
  }}
  body.dark {{
    --bg: #0f1420; --card: #151c2c; --ink: #eef3fc; --ink2: #bac7df; --muted: #7f91b2;
    --border: rgba(148,163,184,0.18); --accent: #38bdf8; --accent-soft: rgba(56,189,248,0.14);
    --ok: #34d399; --ok-soft: rgba(52,211,153,0.12); --bad: #f87171; --bad-soft: rgba(248,113,113,0.12);
    --warn-bg: rgba(251,191,36,0.12); --warn-bd: rgba(251,191,36,0.35); --warn-tx: #fde68a;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", "Microsoft YaHei", sans-serif;
         background: var(--bg); color: var(--ink); font-size: 13.5px; line-height: 1.55; -webkit-font-smoothing: antialiased; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 24px 20px 44px; }}
  .hero {{ background: linear-gradient(135deg, var(--card), color-mix(in srgb, var(--accent) 8%, var(--card)));
           border: 1px solid var(--border); border-radius: 14px; padding: 20px 24px; margin-bottom: 16px; }}
  .eyebrow {{ font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--accent); }}
  h1 {{ margin: 4px 0 6px; font-size: 1.65rem; font-weight: 750; letter-spacing: -0.02em; }}
  .hero-meta {{ color: var(--muted); font-size: 12.5px; }}
  .kpi-strip {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-top: 16px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; }}
  .kpi-l {{ display: block; font-size: 11px; color: var(--muted); font-weight: 600; }}
  .kpi-v {{ font-size: 1.25rem; font-weight: 750; font-variant-numeric: tabular-nums; }}
  .kpi-v small {{ font-size: 11px; font-weight: 500; color: var(--muted); }}
  .kpi-ok {{ border-color: color-mix(in srgb, var(--ok) 45%, transparent); background: var(--ok-soft); }}
  .kpi-ok .kpi-v {{ color: var(--ok); }}
  .kpi-bad {{ border-color: color-mix(in srgb, var(--bad) 45%, transparent); background: var(--bad-soft); }}
  .kpi-bad .kpi-v {{ color: var(--bad); }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; margin-bottom: 14px; }}
  h2 {{ margin: 0 0 12px; font-size: 1.05rem; font-weight: 700; color: var(--accent); }}
  h3 {{ margin: 16px 0 8px; font-size: 0.96rem; }}
  table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 7px 10px; text-align: left; font-size: 12.5px; }}
  th {{ color: var(--muted); font-weight: 650; background: color-mix(in srgb, var(--bg) 60%, var(--card)); }}
  .kv-tbl th {{ width: 160px; }}
  .pose-row, .inter-row {{ cursor: pointer; transition: background 0.12s ease; }}
  .pose-row:hover, .inter-row:hover {{ background: var(--accent-soft); }}
  .pose-row.active {{ background: var(--accent-soft); font-weight: 650; }}
  .muted {{ color: var(--muted); font-size: 12px; }}
  .sec-hdr {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; }}
  .sec-hdr h2 {{ margin: 0; }}
  .pose-pills {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .pill-btn {{ height: 26px; padding: 0 9px; border-radius: 999px; border: 1px solid var(--border); background: var(--bg); color: var(--ink2); font-size: 11.5px; cursor: pointer; }}
  .pill-btn.on {{ background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 650; }}
  .viewer-stage {{ position: relative; border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }}
  .hud {{ display: flex; flex-wrap: wrap; gap: 5px; align-items: center; padding: 8px 10px;
          background: color-mix(in srgb, var(--bg) 75%, var(--card)); border-bottom: 1px solid var(--border); }}
  .hbtn, .hsel {{ height: 27px; padding: 0 10px; border-radius: 6px; border: 1px solid var(--border);
                  background: var(--card); color: var(--ink2); font-size: 11.5px; font-weight: 550; cursor: pointer; }}
  .hbtn.on {{ background: var(--accent-soft); border-color: var(--accent); color: var(--accent); font-weight: 650; }}
  #viewer {{ width: 100%; height: 480px; position: relative; }}
  .r-status {{ padding: 6px 12px; font-size: 11.5px; color: var(--muted); border-top: 1px solid var(--border); font-variant-numeric: tabular-nums; }}
  .diagram-box {{ display: flex; justify-content: center; overflow-x: auto; }}
  .alert {{ padding: 12px 14px; border: 1px solid var(--warn-bd); background: var(--warn-bg); color: var(--warn-tx); border-radius: 8px; margin-bottom: 10px; }}
  .disclaimer {{ background: var(--warn-bg); border: 1px solid var(--warn-bd); color: var(--warn-tx); border-radius: 10px; padding: 12px 16px; margin-top: 16px; font-size: 12.5px; }}
  .refs {{ font-size: 12px; color: var(--muted); padding-left: 18px; margin: 0; }}
  .refs li {{ margin: 4px 0; }}
  @media print {{ .hud, .pose-pills {{ display: none; }} .card {{ break-inside: avoid; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div class="eyebrow">DockStudio Interactive Delivery Report</div>
    <h1>{_esc(report_title)}</h1>
    <div class="hero-meta">受体：<b>{_esc(receptor_name)}</b> · 配体：<b>{_esc(ligand_name)}</b> · 引擎：{engine_line}</div>
    {kpi_html}
  </header>

  {viewer_block}
  {redocking_block}
  {scores_block}
  {interactions_block}
  {diagram_block}
  {snapshot_block}
  {disclaimer_block}

  <section class="card">
    <h2>引用</h2>
    <ul class="refs">
      <li>Eberhardt, J. et al. AutoDock Vina 1.2.0: New Docking Methods, Expanded Force Field, and Python Bindings. <i>J. Chem. Inf. Model.</i> 2021.</li>
      <li>Trott, O.; Olson, A. J. AutoDock Vina: Improving the Speed and Accuracy of Docking. <i>J. Comput. Chem.</i> 2010.</li>
      <li>Meeko — Forli Lab, Scripps Research. https://github.com/forlilab/meeko</li>
      <li>RDKit: Open-source cheminformatics. https://www.rdkit.org</li>
      <li>Salentin, S. et al. PLIP: fully automated protein-ligand interaction profiler. <i>Nucleic Acids Res.</i> 2015.</li>
      <li>Rego, N.; Koes, D. 3Dmol.js: molecular visualization with WebGL. <i>Bioinformatics</i> 2015.</li>
    </ul>
  </section>
  <p class="muted" style="text-align:center;">DockStudio v{_esc(__version__)} 生成 · {NOW_TAG}</p>
</div>
</body>
</html>
"""


_RES_TOKEN_RE = re.compile(r"([A-Z]{2,4})?\s*(\d+)(?::([A-Za-z0-9_]))?")


def _parse_highlight_residues(spec: str) -> list[dict[str, Any]]:
    seen: set[tuple[int, str]] = set()
    items: list[dict[str, Any]] = []
    for match in _RES_TOKEN_RE.finditer(spec or ""):
        resnum = int(match.group(2))
        chain = match.group(3) or ""
        key = (resnum, chain)
        if key in seen:
            continue
        seen.add(key)
        items.append({"resi": resnum, "chain": chain, "label": match.group(0)})
    return items


def _find_screening_pose(run_dir: Path, row: dict[str, str], idx: int) -> Path | None:
    lig_id = (row.get("Ligand_ID") or row.get("ID") or row.get("id") or "").strip()
    poses_dir = run_dir / "poses"
    # Prefer clean single-conformer Meeko-reconstructed SDFs under poses/ before raw multi-model PDBQT
    if poses_dir.is_dir():
        for name in (
            f"pose_{lig_id}.sdf",
            f"{lig_id}.sdf",
            f"{lig_id}_pose.sdf",
            f"pose_{idx}.sdf",
            f"pose_{idx:02d}.sdf",
        ):
            if lig_id or name.startswith("pose_"):
                p = poses_dir / name
                if p.is_file():
                    return p
    pose_rel = (
        row.get("Best_Pose_Path") or row.get("Pose_Path") or row.get("pose_path") or ""
    ).strip()
    if pose_rel:
        cand = Path(pose_rel)
        if not cand.is_absolute():
            cand = run_dir / cand
        if cand.is_file():
            return cand
    if poses_dir.is_dir() and lig_id:
        for name in (f"pose_{lig_id}.pdbqt", f"{lig_id}.pdbqt"):
            p = poses_dir / name
            if p.is_file():
                return p
    return None


def _extract_model1_pdbqt(text: str) -> str:
    """Keep only MODEL 1 when a PDBQT file contains multiple docking modes."""
    if "MODEL " not in text:
        return text
    lines: list[str] = []
    in_model = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("MODEL "):
            if in_model:
                break
            in_model = True
            lines.append(line)
            continue
        lines.append(line)
        if s == "ENDMDL":
            break
    return "\n".join(lines) + "\n"


def _resolve_run_receptor(run_dir: Path, receptor_path: Path | None = None) -> Path | None:
    if receptor_path is not None and receptor_path.is_file():
        return receptor_path
    for base in (run_dir, run_dir.parent):
        for name in ("receptor_protein.pdb", "original.pdb", "receptor.pdb", "receptor.pdbqt"):
            p = base / name
            if p.is_file():
                return p
    for ext in ("*.pdb", "*.pdbqt"):
        matches = sorted(run_dir.glob(ext))
        if matches:
            return matches[0]
    return None


def _parse_conf_txt(run_dir: Path, rows: list[dict[str, str]]) -> dict[str, Any]:
    conf_path = run_dir / "conf.txt"
    cfg: dict[str, str] = {}
    if conf_path.is_file():
        for line in conf_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()

    def _f(key: str) -> float | None:
        try:
            return float(cfg[key]) if key in cfg else None
        except ValueError:
            return None

    cx, cy, cz = _f("center_x"), _f("center_y"), _f("center_z")
    sx, sy, sz = _f("size_x"), _f("size_y"), _f("size_z")
    box_center = [cx, cy, cz] if cx is not None and cy is not None and cz is not None else None
    box_size = [sx, sy, sz] if sx is not None and sy is not None and sz is not None else None

    motif_roles: dict[tuple[int, str], list[str]] = {}
    motifs_raw = cfg.get("anchor_motifs", "")
    for seg in motifs_raw.split(";"):
        seg = seg.strip()
        if "=" not in seg:
            continue
        m_name, spec = seg.split("=", 1)
        for tok in re.finditer(r"([A-Z]{2,4})?\s*(\d+)(?::([A-Za-z0-9_]))?", spec):
            resi = int(tok.group(2))
            ch = tok.group(3) or "A"
            motif_roles.setdefault((resi, ch), []).append(m_name.strip())

    anchors: list[dict[str, Any]] = []
    seen_anchors: set[tuple[int, str]] = set()
    anchor_raw = cfg.get("anchor_typed") or cfg.get("anchor_residues") or ""
    for tok in _RES_TOKEN_RE.finditer(anchor_raw):
        resi = int(tok.group(2))
        ch = tok.group(3) or "A"
        key = (resi, ch)
        if key in seen_anchors:
            continue
        seen_anchors.add(key)
        roles = motif_roles.get(key, [])
        res_name = tok.group(1) or ""
        role_tag = f" ({'/'.join(roles)})" if roles else ""
        anchors.append(
            {
                "resi": resi,
                "chain": ch,
                "label": f"{res_name}{resi}:{ch}{role_tag}",
                "roles": roles,
            }
        )

    if not anchors:
        # Infer up to 6 key residues from top rows' matched motifs when conf.txt lacks anchors
        for row in rows[:20]:
            spec = row.get("PLIP_Matched_Motifs") or ""
            for h in _parse_highlight_residues(spec):
                ch = h["chain"] or "A"
                key = (h["resi"], ch)
                if key in seen_anchors:
                    continue
                seen_anchors.add(key)
                anchors.append({"resi": h["resi"], "chain": ch, "label": h["label"], "roles": []})
                if len(anchors) >= 8:
                    break
            if len(anchors) >= 8:
                break

    return {
        "box_center": box_center,
        "box_size": box_size,
        "ecr_profile": cfg.get("ecr_profile", ""),
        "strain_solvent": cfg.get("strain_solvent", ""),
        "strain_mode": cfg.get("strain_mode", ""),
        "anchor_motifs": motifs_raw,
        "anchors": anchors,
    }


def _load_funnel_summary(run_dir: Path) -> dict[str, str]:
    p = run_dir / "funnel.csv"
    if not p.is_file():
        return {}
    out: dict[str, str] = {}
    with p.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if len(row) >= 2 and row[0].strip() and row[0].strip().lower() not in ("stage", "step"):
                out[row[0].strip()] = row[1].strip()
    return out


def _load_cofactors(run_dir: Path, rec_path: Path | None) -> list[dict[str, Any]]:
    candidates = [run_dir / "receptor_cofactors.json", run_dir.parent / "receptor_cofactors.json"]
    if rec_path is not None:
        candidates.append(rec_path.parent / "receptor_cofactors.json")
    for p in candidates:
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data
                if isinstance(data, dict):
                    return data.get("critical_metals") or data.get("cofactors") or [data]
            except (OSError, json.JSONDecodeError):
                continue
    return []


def _load_cross_val_map(run_dir: Path, cross_val_csv: Path | None) -> dict[str, Any]:
    path = cross_val_csv
    if path is None:
        for cand in (
            run_dir / "cross_validation" / "cross_validation_matrix.csv",
            run_dir.parent / "cross_validation" / "cross_validation_matrix.csv",
        ):
            if cand.is_file():
                path = cand
                break
    if path is None or not path.is_file():
        return {"secondary_label": "", "by_key": {}, "by_name": {}}

    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        aff_cols = [c for c in fieldnames if c.endswith(".affinity")]
        sec_label = ""
        if len(aff_cols) >= 2:
            sec_label = aff_cols[1][: -len(".affinity")]
        elif len(aff_cols) == 1:
            sec_label = aff_cols[0][: -len(".affinity")]

        by_key: dict[str, dict[str, Any]] = {}
        by_name: dict[str, dict[str, Any]] = {}
        for r in reader:
            item: dict[str, Any] = {
                "secondary_label": sec_label,
                "secondary_affinity": (r.get(f"{sec_label}.affinity") or "").strip()
                if sec_label
                else "",
                "secondary_cnn": (r.get(f"{sec_label}.cnn") or "").strip() if sec_label else "",
                "secondary_anchor": (r.get(f"{sec_label}.anchor") or "").strip()
                if sec_label
                else "",
                "secondary_hb": (r.get(f"{sec_label}.plip_anchor_hb") or "").strip()
                if sec_label
                else "",
                "secondary_motif": (r.get(f"{sec_label}.motif") or "").strip() if sec_label else "",
                "secondary_ecr_rank": (r.get(f"{sec_label}.ecr_rank") or "").strip()
                if sec_label
                else "",
                "affinity_spread": (r.get("affinity_spread") or "").strip(),
                "affinity_mean_cv": (r.get("affinity_mean") or "").strip(),
                "consistent": (r.get("consistent") or "").strip(),
                "bidentate_all_runs": (r.get("bidentate_all_runs") or "").strip(),
                "bidentate_any_run": (r.get("bidentate_any_run") or "").strip(),
            }
            lk = (r.get("ligand_key") or "").strip()
            nm = (r.get("name") or "").strip()
            if lk:
                by_key[lk] = item
            if nm:
                by_name[nm] = item
    return {"secondary_label": sec_label, "by_key": by_key, "by_name": by_name}


def _load_boltz_records(
    boltz_csv: Path | None,
) -> tuple[dict[str, dict[str, str]], list[str], list[dict[str, str]]]:
    if boltz_csv is None or not boltz_csv.is_file():
        return {}, [], []
    by_id: dict[str, dict[str, str]] = {}
    hit_ids: list[str] = []
    controls: list[dict[str, str]] = []
    with boltz_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        for raw in csv.DictReader(fh):
            r = {k: (v or "").strip() for k, v in raw.items() if k}
            kind = (r.get("Kind") or "hit").lower()
            lid = r.get("Ligand_ID") or r.get("ID") or ""
            if kind == "control":
                controls.append(r)
            elif lid:
                by_id[lid] = r
                hit_ids.append(lid)
    return by_id, hit_ids, controls


def _extract_boltz_dict(r: dict[str, str]) -> dict[str, Any]:
    ca_rmsd = ""
    for k, v in r.items():
        if k.startswith("Boltz_") and "CA_RMSD" in k and v:
            ca_rmsd = v
            break
    return {
        "bucket": r.get("Selection_Bucket", ""),
        "log_ic50": r.get("Boltz_log_ic50", ""),
        "binder_prob": r.get("Boltz_binder_prob", ""),
        "ligand_iptm": r.get("Boltz_ligand_iptm", ""),
        "confidence": r.get("Boltz_confidence", ""),
        "complex_plddt": r.get("Boltz_complex_plddt", ""),
        "ca_rmsd": ca_rmsd,
        "centroid_dist": r.get("Boltz_vs_Dock_Centroid_A", ""),
        "dock_rmsd": r.get("Boltz_vs_Dock_RMSD_A", ""),
    }


def _parse_pdb_ca_refs(
    rec_text: str,
) -> tuple[list[tuple[float, float, float]], dict[int, tuple[float, float, float]]]:
    ca_list: list[tuple[float, float, float]] = []
    ca_by_resi: dict[int, tuple[float, float, float]] = {}
    for line in rec_text.splitlines():
        if line.startswith("ATOM  ") and len(line) >= 54 and line[12:16].strip() == "CA":
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                ca_list.append(xyz)
                resi = int(line[22:26].strip())
                ca_by_resi.setdefault(resi, xyz)
            except ValueError:
                continue
    return ca_list, ca_by_resi


def _find_boltz_cif(boltz_dir: Path, lig_id: str) -> Path | None:
    if not boltz_dir.is_dir() or not lig_id:
        return None
    clean_id = lig_id.removeprefix("CTRL_")
    for cand_dir in sorted(boltz_dir.iterdir()):
        if not cand_dir.is_dir():
            continue
        dn = cand_dir.name
        if dn == lig_id or dn.endswith(f"_{lig_id}") or (clean_id and dn.endswith(f"_{clean_id}")):
            cifs = sorted(cand_dir.glob("*_model_0.cif"))
            if cifs:
                return cifs[0]
            any_cifs = sorted(cand_dir.glob("*.cif"))
            if any_cifs:
                return any_cifs[0]
    return None


def _extract_aligned_boltz_ligand_pdb(
    boltz_dir: Path | None,
    lig_id: str,
    ref_ca_list: list[tuple[float, float, float]],
    ref_ca_by_resi: dict[int, tuple[float, float, float]],
) -> str:
    if boltz_dir is None or not ref_ca_list:
        return ""
    cif_path = _find_boltz_cif(boltz_dir, lig_id)
    if cif_path is None:
        return ""
    try:
        import numpy as np
    except ImportError:
        return ""

    try:
        lines = cif_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""

    cif_ca: list[tuple[int | None, tuple[float, float, float]]] = []
    lig_atoms: list[tuple[str, str, tuple[float, float, float]]] = []
    i = 0
    n_lines = len(lines)
    while i < n_lines:
        if lines[i].strip() == "loop_":
            i += 1
            loop_cols: list[str] = []
            while i < n_lines and lines[i].lstrip().startswith("_atom_site."):
                loop_cols.append(lines[i].strip())
                i += 1
            if loop_cols:
                cols = {name: idx for idx, name in enumerate(loop_cols)}
                ch_idx = cols.get(
                    "_atom_site.auth_asym_id", cols.get("_atom_site.label_asym_id", 6)
                )
                at_idx = cols.get(
                    "_atom_site.label_atom_id", cols.get("_atom_site.auth_atom_id", 3)
                )
                el_idx = cols.get("_atom_site.type_symbol", 2)
                seq_idx = cols.get("_atom_site.auth_seq_id", cols.get("_atom_site.label_seq_id"))
                grp_idx = cols.get("_atom_site.group_PDB", 0)
                comp_idx = cols.get(
                    "_atom_site.label_comp_id", cols.get("_atom_site.auth_comp_id", 5)
                )
                x_idx = cols.get("_atom_site.Cartn_x")
                y_idx = cols.get("_atom_site.Cartn_y")
                z_idx = cols.get("_atom_site.Cartn_z")
                if x_idx is not None and y_idx is not None and z_idx is not None:
                    while i < n_lines:
                        ln = lines[i].strip()
                        if not ln or ln == "loop_" or ln.startswith(("#", "_")):
                            break
                        parts = ln.split()
                        if len(parts) >= len(loop_cols):
                            chain = parts[ch_idx]
                            atom_name = parts[at_idx].strip('"')
                            elem = parts[el_idx].upper()
                            grp = parts[grp_idx]
                            comp = parts[comp_idx].strip('"')
                            try:
                                xyz = (
                                    float(parts[x_idx]),
                                    float(parts[y_idx]),
                                    float(parts[z_idx]),
                                )
                            except ValueError:
                                i += 1
                                continue
                            seq_num: int | None = None
                            if seq_idx is not None:
                                try:
                                    seq_num = int(parts[seq_idx])
                                except ValueError:
                                    seq_num = None
                            if chain == "A" and atom_name == "CA":
                                cif_ca.append((seq_num, xyz))
                            elif (
                                chain == "L"
                                or (grp == "HETATM" and comp not in ("HOH", "WAT", "MG", "ZN"))
                            ) and elem not in ("H", "D"):
                                lig_atoms.append((atom_name[:4], elem[:2], xyz))
                        i += 1
                    continue
        i += 1

    if not cif_ca or not lig_atoms:
        return ""

    if len(cif_ca) == len(ref_ca_list):
        p_arr = np.array([xyz for _, xyz in cif_ca], dtype=float)
        q_arr = np.array(ref_ca_list, dtype=float)
    else:
        pairs_p: list[tuple[float, float, float]] = []
        pairs_q: list[tuple[float, float, float]] = []
        for seq_num, xyz in cif_ca:
            if seq_num is not None and seq_num in ref_ca_by_resi:
                pairs_p.append(xyz)
                pairs_q.append(ref_ca_by_resi[seq_num])
        if len(pairs_p) < 10:
            return ""
        p_arr = np.array(pairs_p, dtype=float)
        q_arr = np.array(pairs_q, dtype=float)

    c_p = p_arr.mean(axis=0)
    c_q = q_arr.mean(axis=0)
    h_mat = (p_arr - c_p).T @ (q_arr - c_q)
    u_mat, _, vt_mat = np.linalg.svd(h_mat)
    d_sign = np.sign(np.linalg.det(vt_mat.T @ u_mat.T))
    rot = u_mat @ np.diag([1.0, 1.0, d_sign]) @ vt_mat

    pdb_lines: list[str] = []
    for serial, (aname, elem, xyz) in enumerate(lig_atoms, 1):
        tx, ty, tz = ((np.array(xyz, dtype=float) - c_p) @ rot + c_q).tolist()
        pdb_lines.append(
            f"HETATM{serial:5d} {aname:<4s} LIG Z   1    {tx:8.3f}{ty:8.3f}{tz:8.3f}  1.00  0.00          {elem:>2s}"
        )
    pdb_lines.append("END")
    return "\n".join(pdb_lines) + "\n"


def _compute_hit_contacts(
    rec_path: Path | None,
    pose_path: Path | None,
    work_dir: Path,
    *,
    use_plip: bool = True,
) -> list[dict[str, Any]]:
    if rec_path is None or pose_path is None:
        return []
    if pose_path.suffix.lower() != ".sdf":
        return []
    try:
        pose_head = pose_path.read_text(encoding="utf-8", errors="replace")
        if "M  END" not in pose_head and "V3000" not in pose_head:
            return []
    except OSError:
        return []

    pdb_for_analysis = _ensure_protein_pdb(rec_path, work_dir)
    if pdb_for_analysis is None:
        return []
    try:
        if "ATOM  " not in pdb_for_analysis.read_text(encoding="utf-8", errors="replace"):
            return []
    except OSError:
        return []

    try:
        from .interactions import analyze_pose_interactions_only

        analysis = analyze_pose_interactions_only(
            pdb_for_analysis, pose_path, work_dir, use_plip=use_plip
        )
    except Exception:
        return []

    out: list[dict[str, Any]] = []
    for item in analysis.interactions:
        out.append(
            {
                "type": item.type,
                "residue": item.residue,
                "distance": round(float(item.distance), 2) if item.distance is not None else None,
                "angle": item.angle,
                "detail": item.detail,
                "p_coords": item.protein_coords,
                "l_coords": item.ligand_coords,
            }
        )
    return out


#: Static assets of the offline viewer (HTML skeleton, CSS, JS). They are inlined at
#: build time so the delivered page stays a single, fully offline file.
_VIEWER_ASSET_DIR = Path(__file__).with_name("report_assets")
_VIEWER_ASSET_FILES = ("viewer.html", "viewer.css", "viewer.js")


def _read_viewer_asset(name: str) -> str:
    """Read one viewer asset, preferring ``importlib.resources`` (installed package)."""
    rel = f"report_assets/{name}"
    try:
        from importlib.resources import files

        return files("dockstudio.analysis").joinpath(rel).read_text(encoding="utf-8")
    except Exception:
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            frozen_path = Path(meipass) / "dockstudio" / "analysis" / "report_assets" / name
            if frozen_path.is_file():
                return frozen_path.read_text(encoding="utf-8")
        path = _VIEWER_ASSET_DIR / name
        if not path.is_file():
            expected = ", ".join(str(_VIEWER_ASSET_DIR / n) for n in _VIEWER_ASSET_FILES)
            raise FileNotFoundError(
                "offline viewer assets are missing; expected files: " + expected
            ) from None
        return path.read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def _viewer_template() -> str:
    """Assemble the viewer template: skeleton with CSS and JS inlined.

    A function rather than a module constant, so a missing asset fails loudly when a
    report is built instead of breaking ``import``.
    """
    html = _read_viewer_asset("viewer.html")
    css = _read_viewer_asset("viewer.css")
    js = _read_viewer_asset("viewer.js")
    for token in ("__VIEWER_CSS__", "__VIEWER_JS__"):
        if html.count(token) != 1:
            raise ValueError(f"viewer.html must contain exactly one {token}")
    return html.replace("__VIEWER_CSS__", css, 1).replace("__VIEWER_JS__", js, 1)


_MOL2D_W = 280
_MOL2D_H = 200
_MOL2D_TAG_RE = re.compile(r"<([a-zA-Z][a-zA-Z0-9]*)([^>]*?)(/?)>")
_MOL2D_STYLE_ATTR_RE = re.compile(r"\s*style='([^']*)'")
_MOL2D_CLASS_ATTR_RE = re.compile(r"\s*class='([^']*)'")


class _Mol2DRenderer:
    """Render 2D depictions as inline SVG with styles hoisted into shared classes.

    RDKit repeats the same handful of inline ``style`` attributes on every atom and
    bond. Hoisting them into one CSS block for the whole page removes ~45% of the
    bytes, which matters because every depiction is inlined into a single offline
    HTML file. Elements already carry a ``class`` attribute, so the hoisted class is
    merged into it - a second ``class`` attribute would be ignored by the parser.
    """

    def __init__(self) -> None:
        self.styles: list[str] = []
        self._index: dict[str, str] = {}

    def _class_for(self, style: str) -> str:
        cls = self._index.get(style)
        if cls is None:
            cls = f"m{len(self.styles)}"
            self._index[style] = cls
            self.styles.append(style)
        return cls

    def _tag(self, match: re.Match[str]) -> str:
        tag, attrs, slash = match.group(1), match.group(2), match.group(3)
        style_match = _MOL2D_STYLE_ATTR_RE.search(attrs)
        if not style_match:
            return match.group(0)
        cls = self._class_for(style_match.group(1))
        attrs = _MOL2D_STYLE_ATTR_RE.sub("", attrs, count=1)
        class_match = _MOL2D_CLASS_ATTR_RE.search(attrs)
        if class_match:
            merged = f"{class_match.group(1)} {cls}"
            attrs = _MOL2D_CLASS_ATTR_RE.sub(f" class='{merged}'", attrs, count=1)
        else:
            attrs = f"{attrs} class='{cls}'"
        return f"<{tag}{attrs}{slash}>"

    def _markup(self, mol: Any) -> str:
        from rdkit.Chem import Draw

        drawer = Draw.rdMolDraw2D.MolDraw2DSVG(_MOL2D_W, _MOL2D_H)
        opts = drawer.drawOptions()
        opts.clearBackground = False
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        raw = drawer.GetDrawingText()

        body = _MOL2D_TAG_RE.sub(self._tag, raw)
        body = re.sub(r"<\?xml[^>]*\?>", "", body)
        body = re.sub(r"</?svg[^>]*>", "", body).strip()
        return (
            f'<svg class="mol2d-svg" xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {_MOL2D_W} {_MOL2D_H}" preserveAspectRatio="xMidYMid meet" '
            f'role="img" aria-label="2D structure">{body}</svg>'
        )

    def render(self, pose_text: str, pose_fmt: str, smiles: str) -> tuple[str, str]:
        """Return ``(svg_markup, kind)``; kind is ``pose`` / ``smiles`` / ``none``."""
        from rdkit import Chem

        mol = None
        kind = "none"
        if pose_text:
            try:
                if pose_fmt == "sdf":
                    mol = Chem.MolFromMolBlock(pose_text, sanitize=True, removeHs=True)
                elif pose_fmt in ("pdb", "pdbqt"):
                    mol = Chem.MolFromPDBBlock(pose_text, sanitize=True, removeHs=True)
            except Exception:
                mol = None
            if mol is not None:
                kind = "pose"
        if mol is None and smiles:
            try:
                mol = Chem.MolFromSmiles(smiles)
            except Exception:
                mol = None
            if mol is not None:
                kind = "smiles"
        if mol is None:
            return "", "none"
        try:
            return self._markup(mol), kind
        except Exception:
            return "", "none"

    def css(self) -> str:
        # RDKit draws carbon in pure black, which disappears on the dark panel; the
        # hoisted styles are the only place that needs remapping (the few stray red
        # fills stay red, which reads fine on both themes).
        return "".join(
            f".mol2d .m{i}{{{style.replace('#000000', 'var(--mol2d-ink)')}}}"
            for i, style in enumerate(self.styles)
        )


def build_offline_review_bundle(
    run_dir: Path,
    out_dir: Path | None = None,
    *,
    top_n: int = 20,
    cocrystal_path: Path | None = None,
    receptor_path: Path | None = None,
    cross_val_csv: Path | None = None,
    boltz_csv: Path | None = None,
    boltz_dir: Path | None = None,
    compute_plip: bool = True,
    export_pse: bool = False,
    with_2d: bool = True,
) -> dict[str, Any]:
    """Generate a self-contained dark-mode offline 3D workbench & PyMOL script (P3-16)."""
    root = Path(run_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"screening run directory not found: {root}")
    target_dir = Path(out_dir).resolve() if out_dir is not None else (root / "review_bundle")
    target_dir.mkdir(parents=True, exist_ok=True)

    csv_path = root / "screening_results.csv"
    if not csv_path.is_file():
        csv_path = root / "energy.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"neither screening_results.csv nor energy.csv exists under {root}")

    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        for raw in csv.DictReader(fh):
            rows.append({k: (v or "").strip() for k, v in raw.items() if k})

    def _rank_key(item: tuple[int, dict[str, str]]) -> tuple[int, float]:
        idx, r = item
        try:
            return (0, float(r.get("Rank") or r.get("rank") or idx))
        except ValueError:
            return (1, float(idx))

    all_sorted_rows = [r for _, r in sorted(enumerate(rows, 1), key=_rank_key)]
    boltz_by_id, boltz_hit_ids, boltz_controls = _load_boltz_records(boltz_csv)
    boltz_id_set = set(boltz_hit_ids)

    selected_rows = list(all_sorted_rows[: max(1, int(top_n))])
    selected_ids = {(r.get("Ligand_ID") or r.get("ID") or "").strip() for r in selected_rows}
    if boltz_id_set:
        for r in all_sorted_rows:
            lid = (r.get("Ligand_ID") or r.get("ID") or "").strip()
            if lid and lid in boltz_id_set and lid not in selected_ids:
                selected_rows.append(r)
                selected_ids.add(lid)

    rec_path = _resolve_run_receptor(root, receptor_path)
    rec_text = _inline_file(rec_path) if rec_path is not None else ""
    rec_fmt = "pdb" if rec_path is not None and rec_path.suffix.lower() == ".pdb" else "pdbqt"
    ref_ca_list, ref_ca_by_resi = _parse_pdb_ca_refs(rec_text) if rec_text else ([], {})

    ref_text, ref_fmt = _discover_cocrystal(root, rec_path, cocrystal_path)

    conf_info = _parse_conf_txt(root, selected_rows)
    funnel_info = _load_funnel_summary(root)
    cofactor_info = _load_cofactors(root, rec_path)
    cv_info = _load_cross_val_map(root, cross_val_csv)

    hits: list[dict[str, Any]] = []
    controls_payload: list[dict[str, Any]] = []
    plip_work_dir = target_dir / "_plip_tmp"
    n_boltz_poses = 0
    mol2d = _Mol2DRenderer() if with_2d else None
    n_2d = 0
    pml_lines: list[str] = ["# DockStudio Top-Hits Inspection Script (P3-16)", "bg_color white"]
    if rec_path is not None:
        pml_lines += [
            f"load {rec_path}, receptor",
            "hide everything, receptor",
            "show cartoon, receptor",
            "color gray80, receptor",
        ]
    if ref_text and ref_fmt == "sdf":
        pml_lines += [
            "# Co-crystal reference bundled inside hit_viewer.html",
        ]
    elif cocrystal_path is not None and cocrystal_path.is_file():
        pml_lines += [
            f"load {cocrystal_path}, cocrystal",
            "show sticks, cocrystal",
            "color orange, cocrystal",
        ]

    for idx, row in enumerate(selected_rows, 1):
        lig_id = row.get("Ligand_ID") or row.get("ID") or row.get("id") or f"hit_{idx}"
        name = row.get("Ligand_Name") or row.get("Name") or row.get("name") or lig_id
        aff = row.get("Affinity_Mean_kcal_mol") or row.get("Affinity") or row.get("affinity") or ""
        ecr = row.get("ECR_Score") or row.get("ecr_score") or ""
        pains_raw = (row.get("PAINS_Clean") or "").strip().lower()
        pains_clean = pains_raw in ("true", "1", "yes") if pains_raw else True
        motifs = row.get("PLIP_Matched_Motifs") or row.get("Alerts") or ""
        plip_hb = (
            row.get("PLIP_Anchor_HBonds")
            or row.get("PLIP_HBonds")
            or row.get("PLIP_HBond_Count")
            or ""
        )
        track = row.get("Track") or ""
        pose_file = _find_screening_pose(root, row, idx)
        pose_text = _inline_file(pose_file) if pose_file is not None else ""
        pose_fmt = (
            pose_file.suffix.lstrip(".").lower()
            if pose_file is not None and pose_file.suffix
            else "sdf"
        )
        if pose_fmt == "pdbqt" and pose_text:
            pose_text = _extract_model1_pdbqt(pose_text)

        highlights = _parse_highlight_residues(motifs)
        contacts = _compute_hit_contacts(
            rec_path, pose_file, plip_work_dir / f"hit_{idx}", use_plip=compute_plip
        )

        inchikey = row.get("InChIKey") or ""
        ik14 = inchikey[:14]
        cv_item = cv_info["by_key"].get(ik14) or cv_info["by_name"].get(name) or {}

        boltz_row = boltz_by_id.get(lig_id)
        boltz_dict = _extract_boltz_dict(boltz_row) if boltz_row else {}
        boltz_pose_pdb = (
            _extract_aligned_boltz_ligand_pdb(boltz_dir, lig_id, ref_ca_list, ref_ca_by_resi)
            if boltz_dir is not None
            else ""
        )
        if boltz_pose_pdb:
            n_boltz_poses += 1

        svg2d, svg2d_kind = "", "none"
        if mol2d is not None:
            svg2d, svg2d_kind = mol2d.render(pose_text, pose_fmt, row.get("SMILES") or "")
            if svg2d:
                n_2d += 1

        bidentate_raw = (row.get("PLIP_Bidentate_Hit") or "").strip().lower()
        plip_bidentate = bidentate_raw in ("1", "true", "yes") or "hinge:2/2" in motifs
        rep_raw = (row.get("Is_Cluster_Rep") or "").strip().lower()
        is_cluster_rep = rep_raw in ("1", "true", "yes") if rep_raw else False

        hits.append(
            {
                "index": idx - 1,
                "key": f"hit_{lig_id}_{idx}",
                "kind": "hit",
                "rank": row.get("Rank") or str(idx),
                "ligand_id": lig_id,
                "name": name,
                "affinity": aff,
                "aff_std": row.get("Affinity_Std") or "",
                "pose_rmsd": row.get("Pose_RMSD_Seed_A") or "",
                "cnn_score": row.get("CNN_Score") or "",
                "cnn_affinity": row.get("CNN_Affinity") or "",
                "ecr": ecr,
                "ecr_rank": row.get("ECR_Rank") or row.get("Rank") or str(idx),
                "anchor_ratio": row.get("Anchor_Match_Ratio") or "",
                "strain": row.get("Strain_Energy_kcal_mol") or "",
                "strain_method": row.get("Strain_Method") or conf_info.get("strain_solvent", ""),
                "le": row.get("LE") or "",
                "lle": row.get("LLE") or "",
                "sile": row.get("SILE") or "",
                "cluster_id": row.get("Cluster_ID") or "",
                "is_cluster_rep": is_cluster_rep,
                "posebusters_ok": row.get("PoseBusters_OK") or "",
                "geom_gate": row.get("Geometry_Defect_Gate") or "",
                "pains_clean": pains_clean,
                "alerts": row.get("Alerts") or "",
                "inchikey": inchikey,
                "smiles": row.get("SMILES") or "",
                "plip_hbonds": row.get("PLIP_HBonds") or "",
                "plip_hbond": plip_hb,
                "plip_hydrophobic": row.get("PLIP_Hydrophobic") or "",
                "plip_pi_salt": row.get("PLIP_Pi_SaltBridge") or "",
                "plip_motif_score": row.get("PLIP_Motif_Score") or "",
                "plip_bidentate": plip_bidentate,
                "motifs": motifs,
                "track": track,
                "tcm_track": row.get("TCM_Track") or "",
                "pose_text": pose_text,
                "pose_fmt": pose_fmt,
                "svg2d": svg2d,
                "svg2d_kind": svg2d_kind,
                "boltz_pose_pdb": boltz_pose_pdb,
                "highlights": highlights,
                "contacts": contacts,
                "cross_val": cv_item,
                "boltz": boltz_dict,
            }
        )
        if pose_file is not None:
            safe_obj = re.sub(r"[^A-Za-z0-9_]", "_", f"hit_{idx}_{lig_id}")[:40]
            pml_lines += [
                f"load {pose_file}, {safe_obj}",
                f"show sticks, {safe_obj}",
            ]

    if plip_work_dir.exists():
        shutil.rmtree(plip_work_dir, ignore_errors=True)

    for c_idx, crow in enumerate(boltz_controls, 1):
        c_id = crow.get("Ligand_ID") or f"CTRL_{c_idx}"
        c_name = crow.get("Ligand_Name") or c_id
        c_boltz = _extract_boltz_dict(crow)
        c_pdb = (
            _extract_aligned_boltz_ligand_pdb(boltz_dir, c_id, ref_ca_list, ref_ca_by_resi)
            if boltz_dir is not None
            else ""
        )
        if c_pdb:
            n_boltz_poses += 1
        c_svg2d, c_svg2d_kind = "", "none"
        if mol2d is not None:
            c_svg2d, c_svg2d_kind = mol2d.render("", "", crow.get("SMILES") or "")
            if c_svg2d:
                n_2d += 1
        c_entry = {
            "index": len(hits),
            "key": f"ctrl_{c_id}",
            "kind": "control",
            "rank": "CTRL",
            "ligand_id": c_id,
            "name": c_name,
            "affinity": "",
            "cnn_score": "",
            "ecr": "",
            "pains_clean": True,
            "alerts": "",
            "smiles": crow.get("SMILES") or "",
            "motifs": "",
            "plip_bidentate": False,
            "is_cluster_rep": False,
            "pose_text": "",
            "pose_fmt": "pdb",
            "svg2d": c_svg2d,
            "svg2d_kind": c_svg2d_kind,
            "boltz_pose_pdb": c_pdb,
            "highlights": [],
            "contacts": [],
            "cross_val": {},
            "boltz": c_boltz,
        }
        hits.append(c_entry)
        controls_payload.append(c_entry)

    if hits:
        pml_lines.append("zoom")

    pml_path = target_dir / "inspect_top_hits.pml"
    pml_path.write_text("\n".join(pml_lines) + "\n", encoding="utf-8", newline="\n")

    script_tag, inlined_js = _3dmol_script_tag(offline=True)
    html_path = target_dir / "hit_viewer.html"
    n_hits_only = sum(1 for h in hits if h["kind"] != "control")
    bundle_payload = {
        "run_name": root.name,
        "rec_fmt": rec_fmt,
        "ref_fmt": ref_fmt,
        "box_center": conf_info["box_center"],
        "anchors": conf_info["anchors"],
        "funnel": funnel_info,
        "cofactors": cofactor_info,
        "cross_val_label": cv_info["secondary_label"],
        "hits": hits,
        "controls": controls_payload,
    }
    bundle_json = json.dumps(bundle_payload, ensure_ascii=False).replace("</", "<\\/")
    sub_parts = [f"离线 PLIP + 3Dmol 审阅工作台 · 主库 {n_hits_only} 个"]
    if controls_payload:
        sub_parts.append(f"对照 {len(controls_payload)} 个")
    if inlined_js:
        sub_parts.append("完全离线可用")

    mol2d_css = mol2d.css() if mol2d is not None else ""
    html_doc = (
        _viewer_template()
        .replace("__PAGE_TITLE__", _esc(f"DockStudio 离线 3D 审阅工作台 — {root.name}"))
        .replace("__THREEDMOL_TAG__", script_tag)
        .replace("__HEADER_TITLE__", _esc(f"{root.name} · 候选分子三维复核"))
        .replace("__HEADER_SUB__", _esc(" · ".join(sub_parts)))
        .replace("__REC_DATA__", rec_text.replace("</", "<\\/"))
        .replace("__REF_DATA__", ref_text.replace("</", "<\\/"))
        .replace("__BUNDLE_JSON__", bundle_json)
        .replace("__WEBGL_ERR_JSON__", _js_json(_WEBGL_TROUBLESHOOT_ZH))
        .replace("/*__MOL2D_CSS__*/", mol2d_css)
    )
    html_path.write_text(html_doc, encoding="utf-8", newline="\n")

    pse_path: Path | None = None
    pse_error: str | None = None
    if export_pse:
        pymol_bin = shutil.which("pymol")
        if not pymol_bin:
            pse_error = "未检测到 pymol 可执行文件，已跳过 .pse 导出（保留 inspect_top_hits.pml）"
        else:
            candidate_pse = target_dir / "inspect_top_hits.pse"
            try:
                proc = subprocess.run(
                    [pymol_bin, "-c", "-q", str(pml_path), "-d", f"save {candidate_pse}"],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                if proc.returncode == 0 and candidate_pse.is_file():
                    pse_path = candidate_pse
                else:
                    pse_error = (
                        proc.stderr or proc.stdout or f"pymol exited {proc.returncode}"
                    ).strip()[:240]
            except (OSError, subprocess.TimeoutExpired) as exc:
                pse_error = str(exc)

    return {
        "run_dir": str(root),
        "out_dir": str(target_dir),
        "hit_viewer_html": str(html_path),
        "pymol_script": str(pml_path),
        "n_hits": n_hits_only,
        "n_controls": len(controls_payload),
        "n_boltz_poses": n_boltz_poses,
        "n_2d": n_2d,
        "two_d_enabled": bool(with_2d),
        "inlined_3dmol": inlined_js,
        "has_cocrystal": bool(ref_text),
        "pse_path": str(pse_path) if pse_path is not None else None,
        "pse_error": pse_error,
    }
