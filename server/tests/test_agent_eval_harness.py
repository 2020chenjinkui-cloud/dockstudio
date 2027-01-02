"""Reproducible Agent Eval Harness verifying multi-step scientific workflows over stdio & HTTP MCP."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from dockstudio.api.app import create_app
from dockstudio.config import Settings
from dockstudio.mcp_server import serve_mcp_stdio

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _stdio_call(req: dict[str, Any]) -> dict[str, Any]:
    out_buf = io.BytesIO()
    assert serve_mcp_stdio(io.BytesIO((json.dumps(req) + "\n").encode()), out_buf) == 0
    lines = [ln for ln in out_buf.getvalue().decode().splitlines() if ln.strip()]
    return json.loads(lines[-1])


def test_eval_scenario_1_preflight_and_site_tier_over_stdio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCKSTUDIO_DATA_DIR", str(tmp_path / "data"))
    smi = tmp_path / "eval_lib.smi"
    smi.write_text("c1ccccc1 Benzene\nCCO Ethanol\nCC(=O)O Acetic\n", encoding="utf-8")

    # 1. Estimate -> recommend 'dock'
    est = _stdio_call(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "dockstudio_estimate",
                "arguments": {"library_path": str(smi), "receptor_path": str(FIXTURES_DIR / "1HSG.pdb")},
            },
        }
    )
    assert est["result"]["isError"] is False
    assert est["result"]["structuredContent"]["recommended_workflow"] == "dock"

    # 2. Homologous site transfer -> accepted=True
    tr = _stdio_call(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "dockstudio_transfer_site",
                "arguments": {
                    "ref_receptor_path": str(FIXTURES_DIR / "1HSG.pdb"),
                    "target_receptor_path": str(FIXTURES_DIR / "1HSG.pdb"),
                    "ref_ligand_resname": "MK1",
                },
            },
        }
    )
    assert tr["result"]["structuredContent"]["accepted"] is True

    # 3. Confidence tier grading -> 'high'
    tier = _stdio_call(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "dockstudio_evaluate_tier",
                "arguments": {
                    "evidence": tr["result"]["structuredContent"]["evidence"],
                    "protocol_rmsd": 0.95,
                    "seed_max_rmsd": 0.6,
                    "cross_score_rmsd": 1.1,
                    "pose_valid": True,
                },
            },
        }
    )
    assert tier["result"]["structuredContent"]["tier_en"] == "high"


def test_eval_scenario_2_http_mcp_real_vina_d9_redock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vina_bin = os.environ.get("DOCKSTUDIO_VINA")
    if not vina_bin or not Path(vina_bin).is_file():
        pytest.skip("DOCKSTUDIO_VINA not configured")

    monkeypatch.setenv("DOCKSTUDIO_MCP_TOKEN", "eval-token-123")
    monkeypatch.setenv("DOCKSTUDIO_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.setenv("DOCKSTUDIO_DATA_DIR", str(tmp_path / "data"))

    rec_copy = tmp_path / "1HSG.pdb"
    rec_copy.write_bytes((FIXTURES_DIR / "1HSG.pdb").read_bytes())

    app = create_app(Settings(data_dir=tmp_path / "data"))
    headers = {"Authorization": "Bearer eval-token-123"}
    with TestClient(app) as client:
        r_dock = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "dockstudio_dock",
                    "arguments": {
                        "receptor_path": str(rec_copy),
                        "autobox_cocrystal": True,
                        "engine": "vina",
                        "exhaustiveness": 4,
                        "num_modes": 5,
                        "seed": 42,
                        "cpu": 4,
                        "out_dir": str(tmp_path / "redock_out"),
                    },
                },
            },
        )
        assert r_dock.status_code == 200
        res = r_dock.json()["result"]
        assert res["isError"] is False, f"dock failed: {res}"
        sc = res["structuredContent"]
        assert sc["ok"] is True
        assert sc["n_poses"] >= 1
        assert sc["top_affinity_kcal_mol"] < -5.0
        d9 = sc.get("cocrystal_d9") or {}
        assert d9.get("reference")
        pose1 = d9.get("pose1") or {}
        assert pose1.get("metric") == "inplace_calc_rms"
        best_rmsd = d9.get("best_inplace_rmsd")
        assert best_rmsd is not None and best_rmsd > 0.0
        # At fast unit-test exhaustiveness=4, verify honest D9 threshold semantics (not a flaky score target)
        expected_status = "PASS" if best_rmsd <= 2.0 else "FAIL"
        assert d9.get("best_d9_status") == expected_status
