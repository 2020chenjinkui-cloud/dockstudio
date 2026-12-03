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
from datetime import datetime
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
    repo_root = Path(__file__).resolve().parents[3]
    candidates = [
        repo_root / "resources" / "js" / "3Dmol-min.js",
        repo_root / "apps" / "web" / "node_modules" / "3dmol" / "build" / "3Dmol-min.js",
    ]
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
    offline_3dmol: bool = False,
) -> str:
    """Render a self-contained HTML report (structures inlined as text).

    `sections` selects a subset of ALL_SECTIONS (default: all)."""
    want = set(sections) if sections else set(ALL_SECTIONS)
    top_analysis = pose_analyses[0] if pose_analyses else None
    receptor_pdb = _inline_file(receptor_pdb_path)
    top_pose_sdf = _inline_file(pose_sdf_paths[0]) if pose_sdf_paths else ""
    report_title = (title or "").strip()[:80] or f"{project.name} 分子对接报告"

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

    redocking_block = ""
    if "redocking" in want:
        redocking_block = _redocking_html(crystal_reference, crystal_rmsd_series)

    snapshot_block = ""
    if "snapshot" in want:
        snapshot_block = f"<h2>任务快照</h2>\n<table>\n{snapshot_html}\n</table>\n"

    scores_block = ""
    if "scores" in want:
        scores_block = (
            "<h2>姿态打分</h2>\n<table>\n"
            '<tr><th style="width:auto">#</th><th style="width:auto">打分 (kcal/mol)</th>\n'
            '    <th style="width:auto">RMSD 下界 (Å)</th><th style="width:auto">RMSD 上界 (Å)</th></tr>\n'
            f"{_poses_rows(result)}\n</table>\n"
            f'<p class="muted">共 {len(result.poses)} 个姿态，按打分升序。</p>\n'
        )

    interactions_block = ""
    if "interactions" in want:
        warnings_html = "".join(
            f'<p class="muted">警告: {_esc(w)}</p>'
            for w in (top_analysis.warnings if top_analysis else [])
        )
        interactions_block = (
            f"<h2>Top 姿态相互作用（{_esc(top_analysis.source if top_analysis else 'n/a')} 分析）</h2>\n"
            "<table>\n"
            '<tr><th style="width:auto">类型</th><th style="width:auto">残基</th>\n'
            '    <th style="width:auto">距离</th><th style="width:auto">备注</th></tr>\n'
            f"{_interactions_rows(top_analysis.interactions if top_analysis else [])}\n</table>\n"
            f"{warnings_html}\n{_pose_check_html(top_analysis)}\n"
        )

    diagram_block = ""
    if "diagram" in want and diagram_svg:
        diagram_block = f"<h2>2D 相互作用示意图</h2>\n{diagram_svg}\n"

    viewer_block = ""
    if "viewer3d" in want:
        receptor_json = _js_json(receptor_pdb)
        pose_json = _js_json(top_pose_sdf)
        script_tag, _ = _3dmol_script_tag(offline=offline_3dmol)
        webgl_msg = _js_json(_WEBGL_TROUBLESHOOT_ZH)
        viewer_block = (
            "<h2>3D 结合模式</h2>\n"
            f"{script_tag}\n"
            '<div id="viewer-webgl-alert" style="display:none;padding:12px;border:1px solid #d97706;'
            'background:#fffbeb;color:#92400e;border-radius:6px;margin:8px 0;"></div>\n'
            '<div id="viewer"></div>\n'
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
            '  const viewer = $3Dmol.createViewer("viewer", {backgroundColor: "white"});\n'
            "  if (receptorPDB) {\n"
            '    viewer.addModel(receptorPDB, "pdb");\n'
            '    viewer.setStyle({model: 0}, {cartoon: {color: "spectrum"}});\n'
            "  }\n"
            "  if (poseSDF) {\n"
            '    viewer.addModel(poseSDF, "sdf");\n'
            '    viewer.setStyle({model: 1}, {stick: {colorscheme: "greenCarbon"}});\n'
            "  }\n"
            "  viewer.zoomTo();\n"
            "  viewer.render();\n"
            "})();\n</script>\n"
        )

    disclaimer_block = ""
    if "disclaimer" in want:
        disclaimer_block = (
            '<div class="disclaimer">\n<b>免责声明：</b>对接打分（kcal/mol）是经验打分函数的相对排序指标，\n'
            "<b>不是</b>实验结合亲和力实测值，仅可用于同一靶点同一配体系列内的相对比较。\n</div>\n"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>{_esc(report_title)} — DockStudio</title>
<style>
  :root {{ color-scheme: light; }}
  body {{ font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
         max-width: 960px; margin: 0 auto; padding: 24px; color: #1f2328; }}
  h1 {{ font-size: 1.6rem; border-bottom: 2px solid #2563eb; padding-bottom: 8px; }}
  h2 {{ font-size: 1.15rem; margin-top: 28px; color: #1e40af; }}
  h3 {{ font-size: 1.0rem; margin-top: 18px; color: #334; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 8px; }}
  th, td {{ border: 1px solid #d0d7de; padding: 6px 10px; text-align: left;
           font-size: 0.92rem; }}
  th {{ background: #f6f8fa; width: 160px; }}
  .muted {{ color: #6e7781; }}
  #viewer {{ width: 100%; height: 420px; position: relative; border: 1px solid #d0d7de;
             border-radius: 6px; }}
  .disclaimer {{ background: #fff8e6; border: 1px solid #f0c36d; border-radius: 6px;
                 padding: 10px 14px; margin-top: 24px; font-size: 0.9rem; }}
  .refs {{ font-size: 0.85rem; color: #444; }}
  .refs li {{ margin: 4px 0; }}
  @media print {{ #viewer {{ page-break-inside: avoid; }} }}
</style>
</head>
<body>
<h1>{_esc(report_title)}</h1>

{snapshot_block}
{redocking_block}
{scores_block}
{interactions_block}
{diagram_block}
{viewer_block}
{disclaimer_block}

<h2>引用</h2>
<ul class="refs">
  <li>Eberhardt, J. et al. AutoDock Vina 1.2.0: New Docking Methods, Expanded Force Field,
      and Python Bindings. <i>J. Chem. Inf. Model.</i> 2021.</li>
  <li>Trott, O.; Olson, A. J. AutoDock Vina: Improving the Speed and Accuracy of Docking.
      <i>J. Comput. Chem.</i> 2010.</li>
  <li>Meeko — Forli Lab, Scripps Research. https://github.com/forlilab/meeko</li>
  <li>RDKit: Open-source cheminformatics. https://www.rdkit.org</li>
  <li>Salentin, S. et al. PLIP: fully automated protein-ligand interaction profiler.
      <i>Nucleic Acids Res.</i> 2015.</li>
  <li>Rego, N.; Koes, D. 3Dmol.js: molecular visualization with WebGL.
      <i>Bioinformatics</i> 2015.</li>
</ul>

<p class="muted">DockStudio v{_esc(__version__)} 生成 · {NOW_TAG}</p>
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
    pose_rel = (
        row.get("Best_Pose_Path") or row.get("Pose_Path") or row.get("pose_path") or ""
    ).strip()
    if pose_rel:
        cand = Path(pose_rel)
        if not cand.is_absolute():
            cand = run_dir / cand
        if cand.is_file():
            return cand
    lig_id = (row.get("Ligand_ID") or row.get("ID") or row.get("id") or "").strip()
    poses_dir = run_dir / "poses"
    if poses_dir.is_dir():
        for name in (
            f"{lig_id}.sdf",
            f"pose_{lig_id}.sdf",
            f"{lig_id}_pose.sdf",
            f"{lig_id}.pdbqt",
            f"pose_{lig_id}.pdbqt",
            f"pose_{idx}.sdf",
            f"pose_{idx:02d}.sdf",
        ):
            if lig_id or name.startswith("pose_"):
                p = poses_dir / name
                if p.is_file():
                    return p
    return None


def _resolve_run_receptor(run_dir: Path) -> Path | None:
    for name in ("receptor_protein.pdb", "original.pdb", "receptor.pdb", "receptor.pdbqt"):
        p = run_dir / name
        if p.is_file():
            return p
    for ext in ("*.pdb", "*.pdbqt"):
        matches = sorted(run_dir.glob(ext))
        if matches:
            return matches[0]
    return None


def build_offline_review_bundle(
    run_dir: Path,
    out_dir: Path | None = None,
    *,
    top_n: int = 20,
    cocrystal_path: Path | None = None,
    export_pse: bool = False,
) -> dict[str, Any]:
    """Generate a self-contained offline 3D viewer (``hit_viewer.html``) & PyMOL script (P3-16)."""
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

    sorted_rows = [r for _, r in sorted(enumerate(rows, 1), key=_rank_key)][: max(1, int(top_n))]

    rec_path = _resolve_run_receptor(root)
    rec_text = _inline_file(rec_path) if rec_path is not None else ""
    rec_fmt = "pdb" if rec_path is not None and rec_path.suffix.lower() == ".pdb" else "pdbqt"

    ref_path = cocrystal_path
    if ref_path is None:
        for candidate in [root / "crystal_ligand.sdf", *sorted(root.glob("cocrystal_*.sdf"))]:
            if candidate.is_file():
                ref_path = candidate
                break
    ref_text = _inline_file(ref_path) if ref_path is not None and ref_path.is_file() else ""
    ref_fmt = (
        ref_path.suffix.lstrip(".").lower() if ref_path is not None and ref_path.suffix else "sdf"
    )

    hits: list[dict[str, Any]] = []
    pml_lines: list[str] = ["# DockStudio Top-Hits Inspection Script (P3-16)", "bg_color white"]
    if rec_path is not None:
        pml_lines += [
            f"load {rec_path}, receptor",
            "hide everything, receptor",
            "show cartoon, receptor",
            "color gray80, receptor",
        ]
    if ref_path is not None and ref_path.is_file():
        pml_lines += [
            f"load {ref_path}, cocrystal",
            "show sticks, cocrystal",
            "color orange, cocrystal",
        ]

    for idx, row in enumerate(sorted_rows, 1):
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
        highlights = _parse_highlight_residues(motifs)
        hits.append(
            {
                "index": idx - 1,
                "rank": row.get("Rank") or str(idx),
                "ligand_id": lig_id,
                "name": name,
                "affinity": aff,
                "ecr": ecr,
                "pains_clean": pains_clean,
                "plip_hbond": plip_hb,
                "motifs": motifs,
                "track": track,
                "pose_text": pose_text,
                "pose_fmt": pose_fmt,
                "highlights": highlights,
            }
        )
        if pose_file is not None:
            safe_obj = re.sub(r"[^A-Za-z0-9_]", "_", f"hit_{idx}_{lig_id}")[:40]
            pml_lines += [
                f"load {pose_file}, {safe_obj}",
                f"show sticks, {safe_obj}",
            ]

    if hits:
        pml_lines.append("zoom")

    pml_path = target_dir / "inspect_top_hits.pml"
    pml_path.write_text("\n".join(pml_lines) + "\n", encoding="utf-8", newline="\n")

    script_tag, inlined_js = _3dmol_script_tag(offline=True)
    html_path = target_dir / "hit_viewer.html"
    hits_json = json.dumps(hits, ensure_ascii=False).replace("</", "<\\/")
    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>DockStudio 离线 Top-{len(hits)} 构象审阅工作台</title>
{script_tag}
<style>
  body {{ font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif; margin: 0; display: grid;
          grid-template-columns: 440px 1fr; height: 100vh; color: #18181b; background: #f8fafc; }}
  aside {{ overflow-y: auto; border-right: 1px solid #cbd5e1; padding: 14px; background: #ffffff; }}
  main {{ position: relative; display: flex; flex-direction: column; }}
  #viewport {{ flex: 1; width: 100%; position: relative; }}
  .toolbar {{ display: flex; gap: 12px; align-items: center; flex-wrap: wrap; padding: 8px 12px;
              background: #f1f5f9; border-bottom: 1px solid #cbd5e1; font-size: 13px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 12px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 6px 5px; text-align: left; cursor: pointer; }}
  tr.active {{ background: #dbeafe; font-weight: 600; }}
  tr.hidden-row {{ display: none; }}
  .alert {{ display: none; padding: 12px; margin: 12px; border: 1px solid #d97706;
            background: #fffbeb; color: #92400e; border-radius: 6px; }}
  .badge {{ display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px; }}
  .badge-clean {{ background: #dcfce7; color: #166534; }}
  .badge-warn {{ background: #fee2e2; color: #991b1b; }}
</style>
</head>
<body>
<aside>
  <h2 style="margin:0 0 8px;font-size:16px;">Top-{len(hits)} 候选构象审阅（{_esc(root.name)}）</h2>
  <label style="font-size:13px;"><input type="checkbox" id="painsFilter"> 仅看 PAINS-Clean</label>
  <table id="hitsTable">
    <thead><tr><th>#</th><th>化合物</th><th>Aff</th><th>ECR</th><th>PAINS</th><th>PLIP</th></tr></thead>
    <tbody></tbody>
  </table>
</aside>
<main>
  <div class="toolbar">
    <span id="statusText">准备就绪</span>
    <label><input type="checkbox" id="showCocrystal" checked> 共晶对照</label>
    <label><input type="checkbox" id="showPocket" checked> 口袋 / PLIP 锚点高亮</label>
    <button type="button" id="btnZoom">聚焦当前构象</button>
    <span style="margin-left:auto;color:#64748b;">PyMOL: inspect_top_hits.pml</span>
  </div>
  <div id="webglAlert" class="alert"></div>
  <div id="viewport"></div>
</main>
<script type="text/plain" id="recData">{rec_text}</script>
<script type="text/plain" id="cocrystalData">{ref_text}</script>
<script type="application/json" id="hitsMeta">{hits_json}</script>
<script>
(function() {{
  const webglErr = {_js_json(_WEBGL_TROUBLESHOOT_ZH)};
  const recFmt = {_js_json(rec_fmt)};
  const refFmt = {_js_json(ref_fmt)};
  const hits = JSON.parse(document.getElementById("hitsMeta").textContent || "[]");
  const tbody = document.querySelector("#hitsTable tbody");
  let viewer = null, recModel = null, refModel = null, ligModel = null, activeIdx = 0;

  function renderTable() {{
    const cleanOnly = document.getElementById("painsFilter").checked;
    tbody.innerHTML = "";
    hits.forEach((h, i) => {{
      if (cleanOnly && !h.pains_clean) return;
      const tr = document.createElement("tr");
      if (i === activeIdx) tr.className = "active";
      tr.innerHTML = `<td>${{h.rank}}</td><td>${{h.name}}</td><td>${{h.affinity}}</td><td>${{h.ecr}}</td>` +
        `<td><span class="badge ${{h.pains_clean ? "badge-clean" : "badge-warn"}}">${{h.pains_clean ? "Clean" : "Alert"}}</span></td>` +
        `<td>${{h.plip_hbond || "-"}} ${{h.motifs || ""}}</td>`;
      tr.onclick = () => selectHit(i);
      tbody.appendChild(tr);
    }});
  }}

  function selectHit(idx) {{
    activeIdx = idx;
    renderTable();
    if (!viewer || !hits[idx]) return;
    const h = hits[idx];
    if (ligModel) viewer.removeModel(ligModel);
    ligModel = null;
    if (h.pose_text) {{
      ligModel = viewer.addModel(h.pose_text, h.pose_fmt || "sdf");
      viewer.setStyle({{model: ligModel}}, {{stick: {{colorscheme: "greenCarbon", radius: 0.24}}}});
    }}
    updateStyles(h);
    document.getElementById("statusText").textContent = `${{h.ligand_id}} | Aff=${{h.affinity}} | ${{h.motifs || "无 motif"}}`;
    if (ligModel) viewer.zoomTo({{model: ligModel}}, 600);
    viewer.render();
  }}

  function updateStyles(h) {{
    if (!viewer) return;
    if (recModel) {{
      viewer.setStyle({{model: recModel}}, {{cartoon: {{color: "spectrum", opacity: 0.85}}}});
      if (document.getElementById("showPocket").checked) {{
        if (ligModel) {{
          viewer.addStyle({{model: recModel, within: {{distance: 5.0, sel: {{model: ligModel}}}}}},
                          {{stick: {{colorscheme: "amino", radius: 0.14}}}});
        }}
        (h.highlights || []).forEach(r => {{
          const sel = r.chain ? {{model: recModel, resi: r.resi, chain: r.chain}} : {{model: recModel, resi: r.resi}};
          viewer.addStyle(sel, {{stick: {{colorscheme: "magentaCarbon", radius: 0.2}}}});
        }});
      }}
    }}
    if (refModel) {{
      const showRef = document.getElementById("showCocrystal").checked;
      viewer.setStyle({{model: refModel}}, showRef ? {{stick: {{colorscheme: "orangeCarbon", radius: 0.18}}}} : {{}});
    }}
  }}

  renderTable();
  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl2") || canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
  if (!gl || typeof $3Dmol === "undefined") {{
    const box = document.getElementById("webglAlert");
    box.style.display = "block";
    box.textContent = webglErr;
    return;
  }}
  viewer = $3Dmol.createViewer("viewport", {{backgroundColor: "white"}});
  const recText = document.getElementById("recData").textContent.trim();
  if (recText) recModel = viewer.addModel(recText, recFmt);
  const refText = document.getElementById("cocrystalData").textContent.trim();
  if (refText) refModel = viewer.addModel(refText, refFmt);
  document.getElementById("painsFilter").onchange = renderTable;
  document.getElementById("showCocrystal").onchange = () => updateStyles(hits[activeIdx] || {{}});
  document.getElementById("showPocket").onchange = () => updateStyles(hits[activeIdx] || {{}});
  document.getElementById("btnZoom").onclick = () => ligModel ? viewer.zoomTo({{model: ligModel}}, 600) : viewer.zoomTo();
  if (hits.length > 0) selectHit(0);
}})();
</script>
</body>
</html>
"""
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
        "n_hits": len(hits),
        "inlined_3dmol": inlined_js,
        "has_cocrystal": bool(ref_text),
        "pse_path": str(pse_path) if pse_path is not None else None,
        "pse_error": pse_error,
    }
