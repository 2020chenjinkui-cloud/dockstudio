"""Tests for P2-14: GPU isolation (--gpu-id), cuda_env discovery, fetch_engines.sh, doctor."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from dockstudio.cli import main as cli_main
from dockstudio.engines import cuda_env, gnina, unidock


def test_parse_and_apply_gpu_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert cuda_env.parse_gpu_id(None) is None
    assert cuda_env.parse_gpu_id("0") == "0"
    assert cuda_env.parse_gpu_id("0,1") == "0,1"
    with pytest.raises(ValueError):
        cuda_env.parse_gpu_id("gpu0")
    with pytest.raises(ValueError):
        cuda_env.parse_gpu_id("-1")

    env: dict[str, str] = {}
    assert cuda_env.apply_gpu_id("0", env) == "0"
    assert env["CUDA_VISIBLE_DEVICES"] == "0"


def test_discover_nvidia_lib_dirs_finds_pip_nvidia(tmp_path: Path) -> None:
    cudnn_lib = tmp_path / "lib" / "python3.11" / "site-packages" / "nvidia" / "cudnn" / "lib"
    cublas_lib = tmp_path / "lib" / "python3.11" / "site-packages" / "nvidia" / "cublas" / "lib"
    cudnn_lib.mkdir(parents=True)
    cublas_lib.mkdir(parents=True)

    found = cuda_env.discover_nvidia_lib_dirs(prefixes=[tmp_path])
    assert cudnn_lib in found
    assert cublas_lib in found

    env = cuda_env.gpu_engine_env(
        base={"LD_LIBRARY_PATH": "/existing/lib"},
        prefixes=[tmp_path],
    )
    assert env is not None
    parts = env["LD_LIBRARY_PATH"].split(os.pathsep)
    assert str(cudnn_lib) in parts
    assert parts[0] == "/existing/lib"


def test_gnina_and_unidock_subprocess_env_inherit_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nv_lib = tmp_path / "lib" / "python3.11" / "site-packages" / "nvidia" / "cudnn" / "lib"
    nv_lib.mkdir(parents=True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(cuda_env, "_candidate_site_dirs", lambda prefixes=None: [nv_lib.parents[2]])

    g_env = gnina.GninaEngine()._subprocess_env()
    u_env = unidock.UniDockEngine()._subprocess_env()
    assert g_env is not None and str(nv_lib) in g_env["LD_LIBRARY_PATH"]
    assert u_env is not None and str(nv_lib) in u_env["LD_LIBRARY_PATH"]


def test_cli_doctor_json_reports_checks(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["doctor", "--json"])
    assert rc in (0, 1)
    payload = json.loads(capsys.readouterr().out)
    assert "engines" in payload
    assert "packages" in payload
    assert "gpu_isolation" in payload
    assert "viewer_assets" in payload
    names = {e["name"] for e in payload["engines"]}
    assert {"vina", "unidock", "gnina"} <= names


def test_fetch_engines_sh_syntax_and_local_file_flag() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "scripts" / "fetch_engines.sh"
    assert script.is_file()
    syntax = subprocess.run(
        ["bash", "-n", str(script)], capture_output=True, text=True, check=False
    )
    assert syntax.returncode == 0, syntax.stderr
    text = script.read_text(encoding="utf-8")
    assert "--local-file" in text
    assert "curl" in text and "-C -" in text
