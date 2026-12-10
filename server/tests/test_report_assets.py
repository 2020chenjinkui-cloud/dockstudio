"""Offline viewer asset wiring: files load, placeholders assemble, failures are loud."""

from __future__ import annotations

from pathlib import Path

import pytest

from dockstudio.analysis import report as R


def test_viewer_assets_exist_and_are_non_empty() -> None:
    for name in R._VIEWER_ASSET_FILES:
        text = R._read_viewer_asset(name)
        assert text.strip(), f"{name} is empty"


def test_skeleton_has_exactly_one_css_and_js_slot() -> None:
    skeleton = R._read_viewer_asset("viewer.html")
    assert skeleton.count("__VIEWER_CSS__") == 1
    assert skeleton.count("__VIEWER_JS__") == 1


def test_assembled_template_keeps_build_placeholders() -> None:
    tpl = R._viewer_template()
    for token in (
        "__PAGE_TITLE__",
        "__THREEDMOL_TAG__",
        "__HEADER_TITLE__",
        "__HEADER_SUB__",
        "__REC_DATA__",
        "__REF_DATA__",
        "__BUNDLE_JSON__",
        "__WEBGL_ERR_JSON__",
    ):
        assert tpl.count(token) == 1, token
    # the inlined assets must not leave their own slots behind
    assert "__VIEWER_CSS__" not in tpl
    assert "__VIEWER_JS__" not in tpl


def test_assembled_template_is_single_file_and_offline() -> None:
    tpl = R._viewer_template()
    assert tpl.count("<style>") == 1
    assert tpl.count("</style>") == 1
    # exactly one inline script block, plus the three data payload tags
    assert tpl.count("\n<script>\n") == 1
    assert tpl.count('<script type="text/plain"') == 2
    assert tpl.count('<script type="application/json"') == 1
    assert tpl.count("</script>") == 4
    assert "https://3Dmol.org" not in tpl
    assert "cdnjs.cloudflare.com" not in tpl


def test_assembly_is_cached() -> None:
    R._viewer_template.cache_clear()
    first = R._viewer_template()
    second = R._viewer_template()
    assert first is second


def test_missing_asset_raises_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.resources as ir

    def boom(*_a: object, **_k: object) -> object:
        raise FileNotFoundError("package resources unavailable")

    monkeypatch.setattr(ir, "files", boom)
    monkeypatch.setattr(R, "_VIEWER_ASSET_DIR", tmp_path / "nope")
    R._viewer_template.cache_clear()
    try:
        with pytest.raises(FileNotFoundError) as exc:
            R._viewer_template()
        message = str(exc.value)
        assert "offline viewer assets are missing" in message
        for name in R._VIEWER_ASSET_FILES:
            assert name in message
    finally:
        R._viewer_template.cache_clear()


def test_broken_skeleton_placeholder_count_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    real = R._read_viewer_asset

    def fake(name: str) -> str:
        if name == "viewer.html":
            return "<html><body>no slots here</body></html>"
        return real(name)

    monkeypatch.setattr(R, "_read_viewer_asset", fake)
    R._viewer_template.cache_clear()
    try:
        with pytest.raises(ValueError) as exc:
            R._viewer_template()
        assert "__VIEWER_CSS__" in str(exc.value)
    finally:
        R._viewer_template.cache_clear()
