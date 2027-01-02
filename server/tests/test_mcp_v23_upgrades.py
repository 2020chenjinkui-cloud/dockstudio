"""Tests for DockStudio v2.3 MCP protocol upgrades, persistence, and new tool surface."""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from dockstudio.mcp_server import (
    MCP_PROMPTS,
    MCP_RESOURCE_TEMPLATES,
    MCP_TOOLS,
    McpTaskManager,
    dispatch_mcp_tool,
    handle_jsonrpc_message,
    serve_mcp_stdio,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def test_mcp_27_tools_annotations_and_output_schema() -> None:
    assert len(MCP_TOOLS) == 27
    names = {t["name"] for t in MCP_TOOLS}
    expected_new = {
        "dockstudio_doctor",
        "dockstudio_audit",
        "dockstudio_estimate",
        "dockstudio_task_list",
        "dockstudio_cross_validate",
        "dockstudio_export_md",
        "dockstudio_md_analyze",
        "dockstudio_report",
        "dockstudio_transfer_site",
        "dockstudio_evaluate_tier",
        "dockstudio_interaction_tanimoto",
    }
    assert expected_new <= names
    for tool in MCP_TOOLS:
        ann = tool["annotations"]
        assert set(ann.keys()) == {"readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"}
        assert isinstance(ann["readOnlyHint"], bool)
        assert ann["openWorldHint"] is False
        out_schema = tool["outputSchema"]
        assert out_schema["type"] == "object"
        assert "ok" in out_schema["required"]


def test_mcp_initialize_prompts_templates_and_progress_notifications() -> None:
    init_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26"},
        }
    )
    assert init_resp is not None
    assert init_resp["result"]["protocolVersion"] == "2025-03-26"
    caps = init_resp["result"]["capabilities"]
    assert "tools" in caps and "resources" in caps and "prompts" in caps

    plist = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "prompts/list"})
    assert plist is not None
    assert len(plist["result"]["prompts"]) == len(MCP_PROMPTS) == 4

    pget = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "prompts/get",
            "params": {
                "name": "diagnose_and_recover_sop",
                "arguments": {"failed_run_dir": "/tmp/a", "clean_out_dir": "/tmp/b"},
            },
        }
    )
    assert pget is not None
    assert "requires_clean_out_dir" in pget["result"]["messages"][0]["content"]["text"]

    tlist = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 4, "method": "resources/templates/list"})
    assert tlist is not None
    assert len(tlist["result"]["resourceTemplates"]) == len(MCP_RESOURCE_TEMPLATES) == 3

    accel_res = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "resources/read",
            "params": {"uri": "dockstudio://system/accel-status"},
        }
    )
    assert accel_res is not None
    parsed = json.loads(accel_res["result"]["contents"][0]["text"])
    assert parsed["backend"] in ("rust", "python")

    # Verify progressToken emits notifications/progress over stdio, and omitting emits none
    reqs_with_tok = [
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "dockstudio_evaluate_tier",
                "arguments": {"evidence": "A", "protocol_rmsd": 1.1, "seed_max_rmsd": 0.9, "cross_score_rmsd": 1.3, "pose_valid": True},
                "_meta": {"progressToken": "tok-42"},
            },
        }
    ]
    out_buf = io.BytesIO()
    assert serve_mcp_stdio(io.BytesIO((json.dumps(reqs_with_tok[0]) + "\n").encode()), out_buf) == 0
    frames = [json.loads(ln) for ln in out_buf.getvalue().decode().splitlines() if ln.strip()]
    assert len(frames) == 3
    assert frames[0]["method"] == "notifications/progress"
    assert frames[0]["params"]["progressToken"] == "tok-42"
    assert frames[0]["params"]["progress"] == 0.0
    assert frames[1]["params"]["progress"] == 100.0
    assert frames[2]["id"] == 10
    assert frames[2]["result"]["structuredContent"]["tier_en"] == "high"

    # Without progressToken -> exactly 1 frame
    req_no_tok = {
        "jsonrpc": "2.0",
        "id": 11,
        "method": "tools/call",
        "params": {"name": "dockstudio_evaluate_tier", "arguments": {"evidence": "D"}},
    }
    out_buf2 = io.BytesIO()
    assert serve_mcp_stdio(io.BytesIO((json.dumps(req_no_tok) + "\n").encode()), out_buf2) == 0
    frames2 = [json.loads(ln) for ln in out_buf2.getvalue().decode().splitlines() if ln.strip()]
    assert len(frames2) == 1
    assert frames2[0]["result"]["structuredContent"]["tier_en"] == "exploratory"


def test_mcp_new_tools_doctor_estimate_transfer_tier_and_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCKSTUDIO_DATA_DIR", str(tmp_path / "data"))

    ok_doc, doc = dispatch_mcp_tool("dockstudio_doctor", {})
    assert ok_doc is True
    assert "accelerator" in doc and doc["accelerator"]["backend"] in ("rust", "python")

    smi = tmp_path / "lib.smi"
    smi.write_text(
        "c1ccccc1 Benzene\n"
        "CC(=O)Oc1ccccc1C(=O)O Aspirin\n"
        "C1CCCCCCCCCCCCC1 Cyclotetradecane\n",
        encoding="utf-8",
    )
    ok_est, est = dispatch_mcp_tool(
        "dockstudio_estimate",
        {"library_path": str(smi), "receptor_path": str(FIXTURES_DIR / "1HSG.pdb"), "tcm_mode": True},
    )
    assert est["ok"] is True
    assert est["library"]["n_total_records"] == 3
    assert est["library"]["n_macrocycles_est"] == 1
    assert est["recommended_workflow"] == "dock"
    # When vina is available on host, preflight must be ready=True (ok_est=True)
    if (est.get("engines_available", {}).get("vina") or {}).get("available"):
        assert ok_est is True

    # Homologous site transfer (self-transfer on 1HSG using MK1 HETATM ligand centroid)
    ok_tr, tr = dispatch_mcp_tool(
        "dockstudio_transfer_site",
        {
            "ref_receptor_path": str(FIXTURES_DIR / "1HSG.pdb"),
            "target_receptor_path": str(FIXTURES_DIR / "1HSG.pdb"),
            "ref_ligand_resname": "MK1",
        },
    )
    assert ok_tr is True
    assert tr["accepted"] is True
    assert tr["pocket_ca_rmsd_A"] < 0.5

    # SQLite task persistence across two distinct McpTaskManager instances
    db_file = tmp_path / "data" / "agent_jobs.db"
    mgr1 = McpTaskManager(db_path=db_file)
    run_dir = tmp_path / "persisted_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    # Persist a synthetic completed record directly via registry and launch a tiny real CLI task
    info = mgr1.start_cli_task("engines", ["engines", "--json"], run_dir)
    assert info["ok"] is True
    tid = info["task_id"]
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        ok_s, st = mgr1.get_status(task_id=tid)
        assert ok_s is True
        if st["status"] != "running":
            break
        time.sleep(0.1)
    assert st["status"] == "completed"

    # Brand new manager instance (empty in-memory dict!) resolves task_id from SQLite alone
    mgr2 = McpTaskManager(db_path=db_file)
    ok_s2, st2 = mgr2.get_status(task_id=tid)
    assert ok_s2 is True
    assert st2["status"] == "completed"
    assert st2["run_dir"] == str(run_dir.resolve())

    ok_ls, ls_data = mgr2.list_tasks()
    assert ok_ls is True
    assert any(t["task_id"] == tid for t in ls_data["tasks"])


def test_mcp_md_analyze_and_audit_tools(tmp_path: Path) -> None:
    rmsf = tmp_path / "ca_rmsf.csv"
    rmsf.write_text(
        "uniprot_resid,rmsf_A\n"
        + "\n".join(f"{r},{1.0 + (0.2 if r % 10 == 0 else 0.0):.3f}" for r in range(1, 51))
        + "\n",
        encoding="utf-8",
    )
    ok_md, md_res = dispatch_mcp_tool(
        "dockstudio_md_analyze",
        {"rmsf_path": str(rmsf), "core": "1-40", "hinge": "41-50"},
    )
    assert ok_md is True, f"md_analyze failed: {md_res}"
    assert "core" in json.dumps(md_res).lower()

    ok_aud, aud_res = dispatch_mcp_tool("dockstudio_audit", {"path": str(tmp_path)})
    # Directory has no job.json -> clean structured failure (exit != 0), never crashes
    assert isinstance(ok_aud, bool)
    assert isinstance(aud_res, dict)
    _ = sys.executable


def test_mcp_resource_template_manifest_top_and_ligand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCKSTUDIO_DATA_DIR", str(tmp_path / "data"))
    from dockstudio.mcp_server import TASK_MANAGER

    run_dir = tmp_path / "tpl_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "agent_manifest.json").write_text(
        json.dumps({"run_state": "completed", "engine": "vina"}), encoding="utf-8"
    )
    (run_dir / "screening_results.csv").write_text(
        "Ligand_ID,Ligand_Name,Affinity_Mean_kcal_mol,ECR_Score,Chemotype\n"
        "lig1,MolA,-8.5,0.92,plain\n"
        "lig2,MolB,-7.1,0.75,aglycone\n",
        encoding="utf-8-sig",
    )
    tid = "deadbeef0001"
    TASK_MANAGER.registry.upsert_task(
        {
            "task_id": tid,
            "command": "screen",
            "argv": [],
            "pid": None,
            "status": "completed",
            "run_dir": str(run_dir.resolve()),
            "meta_path": str((run_dir / "mcp_task.json").resolve()),
            "log_path": str((run_dir / "mcp_task.log").resolve()),
            "started_at": "2027-01-01T00:00:00Z",
            "ended_at": "2027-01-01T00:01:00Z",
            "exit_code": 0,
        }
    )

    r_man = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "resources/read",
            "params": {"uri": f"dockstudio://tasks/{tid}/manifest"},
        }
    )
    assert r_man is not None
    assert json.loads(r_man["result"]["contents"][0]["text"])["manifest"]["engine"] == "vina"

    r_top = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "resources/read",
            "params": {"uri": f"dockstudio://tasks/{tid}/top/1"},
        }
    )
    assert r_top is not None
    assert "MolA" in r_top["result"]["contents"][0]["text"]
