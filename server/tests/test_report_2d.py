"""2D depiction wiring: inline SVG per molecule, shared style classes, --no-2d switch."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from dockstudio.analysis.report import build_offline_review_bundle
from dockstudio.cli import main as cli_main

SCREENING_COLUMNS = [
    "Rank", "Ligand_ID", "Ligand_Name", "Affinity_Mean_kcal_mol", "Affinity",
    "CNN_Score", "ECR_Score", "InChIKey", "SMILES", "Best_Pose_Path",
]


def _make_run(tmp_path: Path) -> Path:
    run = tmp_path / "screen_demo"
    (run / "poses").mkdir(parents=True)
    (run / "receptor.pdb").write_text(
        "ATOM      1  CA  GLU A 179       0.000   0.000   0.000  1.00 20.00           C\n"
        "ATOM      2  CA  MET A 181       2.000   0.000   0.000  1.00 20.00           C\nEND\n",
        encoding="utf-8",
    )
    # a real SDF so the depiction comes from the pose, not from SMILES
    sdf = (
        "mol1\n  DockStudio\n\n"
        "  3  2  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    1.2990    0.7500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    2.5981   -0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0\n  2  3  1  0\nM  END\n"
    )
    (run / "poses" / "pose_abc1.sdf").write_text(sdf, encoding="utf-8")
    with (run / "screening_results.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SCREENING_COLUMNS)
        w.writeheader()
        for rank, lid, smi in (("1", "abc1", "CCO"), ("2", "xyz2", "c1ccccc1O")):
            row = {c: "" for c in SCREENING_COLUMNS}
            row.update({
                "Rank": rank, "Ligand_ID": lid, "Ligand_Name": f"Cmpd_{lid}",
                "Affinity_Mean_kcal_mol": "-9.8", "Affinity": "-9.8",
                "CNN_Score": "0.91", "ECR_Score": "0.35",
                "InChIKey": "AAAAAAAAAAAAAA-BBBBBBBBBB-N", "SMILES": smi,
                "Best_Pose_Path": f"poses/pose_{lid}.sdf",
            })
            w.writerow(row)
    return run


def _payload(html_path: Path) -> dict:
    text = html_path.read_text(encoding="utf-8")
    m = re.search(r'<script type="application/json" id="hitsMeta">(.*?)</script>', text, re.S)
    assert m is not None
    return json.loads(m.group(1).replace("<\\/", "</"))


def test_2d_depictions_are_inlined_and_styles_hoisted(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    out = tmp_path / "bundle"
    info = build_offline_review_bundle(run, out, top_n=5, compute_plip=False, with_2d=True)

    assert info["two_d_enabled"] is True
    assert info["n_2d"] >= 1
    payload = _payload(Path(info["hit_viewer_html"]))
    by_id = {h["ligand_id"]: h for h in payload["hits"]}
    assert by_id["abc1"]["svg2d_kind"] == "pose"
    assert by_id["abc1"]["svg2d"].startswith("<svg class=\"mol2d-svg\"")
    assert "style=" not in by_id["abc1"]["svg2d"], "styles must be hoisted into shared classes"
    # a second class attribute on the same tag is ignored by the HTML parser, which
    # silently drops every hoisted style (bonds disappear)
    assert not re.search(r"<[^>]*class='[^']*'[^>]*class='", by_id["abc1"]["svg2d"])
    assert re.search(r"class='[^']*\bm\d+\b", by_id["abc1"]["svg2d"])

    html = Path(info["hit_viewer_html"]).read_text(encoding="utf-8")
    assert ".mol2d .m0{" in html
    assert "var(--mol2d-ink)" in html
    assert "/*__MOL2D_CSS__*/" not in html


def test_no_2d_switch_drops_depictions(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    out = tmp_path / "bundle_no2d"
    info = build_offline_review_bundle(run, out, top_n=5, compute_plip=False, with_2d=False)

    assert info["two_d_enabled"] is False
    assert info["n_2d"] == 0
    payload = _payload(Path(info["hit_viewer_html"]))
    assert all(not h["svg2d"] for h in payload["hits"])
    html = Path(info["hit_viewer_html"]).read_text(encoding="utf-8")
    assert "/*__MOL2D_CSS__*/" not in html


def test_cli_no_2d_flag(tmp_path: Path, capsys) -> None:
    run = _make_run(tmp_path)
    out = tmp_path / "cli_bundle"
    rc = cli_main([
        "report", str(run), "--offline-viewer", "--top-n", "5",
        "--no-plip", "--no-2d", "--out", str(out), "--json",
    ])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["two_d_enabled"] is False
    assert info["n_2d"] == 0
