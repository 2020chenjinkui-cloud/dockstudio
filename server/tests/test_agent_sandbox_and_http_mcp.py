"""Security & orchestration tests: path sandbox, GPU lease lock, Streamable HTTP /mcp, auto-heal."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dockstudio.api.app import create_app
from dockstudio.config import Settings
from dockstudio.core.agent_registry import AgentRegistry
from dockstudio.mcp_server import _resolve_remediation_overrides, dispatch_mcp_tool


def test_path_sandbox_blocks_traversal_symlink_and_null_byte(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    secret = outside / "secret.pdb"
    secret.write_text("ATOM\n", encoding="utf-8")

    escape_link = allowed / "link_to_secret.pdb"
    escape_link.symlink_to(secret)

    monkeypatch.setenv("DOCKSTUDIO_ALLOWED_ROOTS", str(allowed))

    # Traversal outside allowed root
    ok, res = dispatch_mcp_tool(
        "dockstudio_detect_pockets",
        {"receptor_path": str(allowed / ".." / "outside" / "secret.pdb")},
    )
    assert ok is False
    assert res["code"] == "PATH_SANDBOX_VIOLATION"

    # Symlink escaping allowed root
    ok2, res2 = dispatch_mcp_tool(
        "dockstudio_detect_pockets",
        {"receptor_path": str(escape_link)},
    )
    assert ok2 is False
    assert res2["code"] == "PATH_SANDBOX_VIOLATION"

    # Null byte injection
    ok3, res3 = dispatch_mcp_tool(
        "dockstudio_detect_pockets",
        {"receptor_path": f"{allowed}/ok.pdb\x00.txt"},
    )
    assert ok3 is False
    assert res3["code"] == "PATH_SANDBOX_VIOLATION"

    # Labeled list path validation (receptors=["A=/etc/passwd", ...])
    ok4, res4 = dispatch_mcp_tool(
        "dockstudio_cross_validate",
        {"runs": [f"A={secret}", f"B={allowed}/b"], "out_dir": str(allowed / "out")},
    )
    assert ok4 is False
    assert res4["code"] == "PATH_SANDBOX_VIOLATION"


def test_gpu_lease_lock_mutual_exclusion_and_stale_reclaim(tmp_path: Path) -> None:
    reg = AgentRegistry(db_path=tmp_path / "agent_jobs.db")
    my_pid = os.getpid()

    ok1, gpu1, holder1 = reg.acquire_gpu_lease("0", "task_a", my_pid)
    assert ok1 is True and gpu1 == "0" and holder1 is None

    # Second live task cannot steal GPU 0
    ok2, gpu2, holder2 = reg.acquire_gpu_lease("0", "task_b", my_pid)
    assert ok2 is False and gpu2 is None
    assert holder2 is not None and holder2["task_id"] == "task_a"

    # Auto mode picks GPU 1 when GPU 0 is leased
    ok3, gpu3, _ = reg.acquire_gpu_lease("auto", "task_b", my_pid, candidate_gpus=["0", "1"])
    assert ok3 is True and gpu3 == "1"

    # Explicit release frees GPU 0
    assert reg.release_gpu_lease("task_a") == 1
    ok4, gpu4, _ = reg.acquire_gpu_lease("0", "task_c", my_pid)
    assert ok4 is True and gpu4 == "0"

    # Simulate dead owner PID -> auto-reclaim
    reg.update_gpu_lease_pid("0", "task_c", 99999999)
    reclaimed = reg.reclaim_stale_gpu_leases()
    assert "0" in reclaimed
    ok5, gpu5, _ = reg.acquire_gpu_lease("0", "task_d", my_pid)
    assert ok5 is True and gpu5 == "0"


def test_streamable_http_mcp_auth_origin_and_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCKSTUDIO_MCP_TOKEN", "s3cr3t-tok-xyz")
    monkeypatch.setenv("DOCKSTUDIO_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.setenv("DOCKSTUDIO_DATA_DIR", str(tmp_path / "data"))

    app = create_app(Settings(data_dir=tmp_path / "data"))
    with TestClient(app) as client:
        # Missing token -> 401
        r_no_auth = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert r_no_auth.status_code == 401

        # Wrong token -> 401
        r_bad = client.post(
            "/mcp",
            headers={"Authorization": "Bearer wrong"},
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert r_bad.status_code == 401

        # Disallowed Origin (DNS-rebinding defense) -> 403
        r_origin = client.post(
            "/mcp",
            headers={
                "Authorization": "Bearer s3cr3t-tok-xyz",
                "Origin": "https://evil.attacker.example",
            },
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert r_origin.status_code == 403

        # Valid initialize -> 200 + Mcp-Session-Id
        headers = {"Authorization": "Bearer s3cr3t-tok-xyz"}
        r_init = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26"},
            },
        )
        assert r_init.status_code == 200
        sid = r_init.headers.get("mcp-session-id")
        assert sid
        assert r_init.json()["result"]["protocolVersion"] == "2025-03-26"

        # Pure notification -> 202 empty body
        r_notif = client.post(
            "/mcp",
            headers={**headers, "Mcp-Session-Id": sid},
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        assert r_notif.status_code == 202

        # GET /mcp -> 405 Method Not Allowed
        assert client.get("/mcp", headers=headers).status_code == 405

        # Health endpoint
        r_health = client.get("/api/mcp/health", headers=headers)
        assert r_health.status_code == 200
        hdata = r_health.json()
        assert hdata["n_tools"] == 27
        assert hdata["auth_enabled"] is True
        assert hdata["sandbox_enabled"] is True

        # Sandbox blocks outside path via HTTP /mcp too
        r_sb = client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "dockstudio_detect_pockets",
                    "arguments": {"receptor_path": "/etc/passwd"},
                },
            },
        )
        assert r_sb.status_code == 200
        assert r_sb.json()["result"]["isError"] is True
        assert r_sb.json()["result"]["structuredContent"]["code"] == "PATH_SANDBOX_VIOLATION"

        # DELETE session -> 204
        assert client.delete("/mcp", headers={**headers, "Mcp-Session-Id": sid}).status_code == 204


def test_http_mcp_fail_closed_for_forwarded_non_loopback_without_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DOCKSTUDIO_MCP_TOKEN", raising=False)
    monkeypatch.delenv("DOCKSTUDIO_MCP_ALLOW_UNAUTHENTICATED", raising=False)
    app = create_app(Settings(data_dir=tmp_path / "data"))
    with TestClient(app) as client:
        r = client.post(
            "/mcp",
            headers={"X-Forwarded-For": "203.0.113.44"},
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert r.status_code == 403


def test_apply_remediation_from_enforces_clean_out_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prev = tmp_path / "failed_run"
    prev.mkdir()
    clean = tmp_path / "clean_run"
    clean.mkdir()

    def _fake_diag(_run_dir: Path, *, pocket_probe: bool = False) -> dict:
        return {
            "health_status": "degraded",
            "findings": [
                {
                    "code": "MOCK_ISSUE",
                    "remediation": {
                        "requires_clean_out_dir": True,
                        "cli_overrides": {
                            "--tier1-exhaustiveness": "8",
                            "--evil-flag": "rm -rf /",
                        },
                    },
                }
            ],
        }

    monkeypatch.setattr("dockstudio.mcp_server.diagnose_screening_run", _fake_diag)

    with pytest.raises(ValueError, match="requires_clean_out_dir"):
        _resolve_remediation_overrides(prev, prev)

    extra, audit = _resolve_remediation_overrides(prev, clean)
    assert extra == ["--tier1-exhaustiveness", "8"]
    assert audit["applied_overrides"] == {"--tier1-exhaustiveness": "8"}
    assert audit["ignored_overrides"] == {"--evil-flag": "rm -rf /"}
