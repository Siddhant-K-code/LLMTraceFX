"""The legacy console scripts refuse cleanly when the legacy extra is missing."""

from __future__ import annotations

import sys
from collections.abc import Callable

import pytest

from llmtracefx import legacy_entrypoints

_ABSENT = "llmtracefx_test_absent_module"


def test_missing_dependency_exits_with_an_install_hint(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        legacy_entrypoints.require_legacy_extra("llmtracefx", ("json", _ABSENT))

    assert excinfo.value.code == legacy_entrypoints.LEGACY_EXTRA_EXIT_CODE
    err = capsys.readouterr().err
    assert f"missing: {_ABSENT}" in err
    assert "json" not in err.split("missing:")[1].splitlines()[0]
    assert 'llmtracefx[legacy]"' in err


@pytest.mark.parametrize(
    ("entrypoint", "modules_attr", "legacy_module"),
    [
        (legacy_entrypoints.analyzer, "_ANALYZER_MODULES", "llmtracefx.main"),
        (legacy_entrypoints.serve, "_SERVE_MODULES", "llmtracefx.api.serve"),
        (
            legacy_entrypoints.dashboard,
            "_DASHBOARD_MODULES",
            "llmtracefx.realtime_dashboard",
        ),
    ],
)
def test_entrypoint_refuses_before_importing_legacy_code(
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: Callable[[], None],
    modules_attr: str,
    legacy_module: str,
) -> None:
    monkeypatch.setattr(legacy_entrypoints, modules_attr, (_ABSENT,))
    monkeypatch.delitem(sys.modules, legacy_module, raising=False)

    with pytest.raises(SystemExit) as excinfo:
        entrypoint()

    assert excinfo.value.code == legacy_entrypoints.LEGACY_EXTRA_EXIT_CODE
    assert legacy_module not in sys.modules
