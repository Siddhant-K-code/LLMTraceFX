"""Compatibility contract for the original Modal analyzer entrypoint."""

from __future__ import annotations

import sys
import types

import pytest
from _fakes import imported_app


def test_legacy_app_uses_modal_1_5_compatible_decorators() -> None:
    with imported_app({}, app_module="llmtracefx.modal_app") as (_, fake):
        app = fake._fake_apps[0]
        analyze = app.registrations["analyze_trace_modal"]
        web = app.registrations["web_app"]

        assert analyze.function_kwargs["gpu"] == "A10G"
        assert "keep_warm" not in web.function_kwargs
        assert web.function_kwargs["min_containers"] == 1
        assert web.asgi_app_kwargs == {}


def test_legacy_image_copies_the_local_package_into_the_image() -> None:
    with imported_app({}, app_module="llmtracefx.modal_app") as (_, fake):
        image = fake._fake_images[0]

        assert "plotly==7.0.0" in image.pip_packages[0]
        assert image.local_dirs == [("./llmtracefx", "/app/llmtracefx")]
        assert image.local_dir_options == [{"copy": True}]
        assert image.working_directory == "/app"


def _hydrated_stand_in() -> tuple[types.SimpleNamespace, object]:
    """A function object shaped like modal.Function, with a marker for .aio."""
    aio = object()
    return types.SimpleNamespace(remote=types.SimpleNamespace(aio=aio)), aio


def test_web_app_registers_its_own_gpu_function_with_the_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("fastapi")
    from llmtracefx.api import serve

    monkeypatch.setattr(serve, "_gpu_analyze", None)
    with imported_app({}, app_module="llmtracefx.modal_app") as (module, _):
        # The function object is read from this module when web_app runs, so
        # in a container it is the copy the container hydrated (#312).
        function, aio = _hydrated_stand_in()
        monkeypatch.setattr(module, "analyze_trace_modal", function)

        assert module.web_app() is serve.app
        assert serve._gpu_analyze is aio


def test_run_server_registers_its_own_gpu_function_before_serving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("fastapi")
    from llmtracefx.api import serve

    monkeypatch.setattr(serve, "_gpu_analyze", None)
    served: list[tuple[object, object]] = []
    uvicorn = types.ModuleType("uvicorn")
    uvicorn.run = lambda app, **_: served.append((app, serve._gpu_analyze))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)
    with imported_app({}, app_module="llmtracefx.modal_app") as (module, _):
        function, aio = _hydrated_stand_in()
        monkeypatch.setattr(module, "analyze_trace_modal", function)

        module.run_server()

    assert served == [(serve.app, aio)]
