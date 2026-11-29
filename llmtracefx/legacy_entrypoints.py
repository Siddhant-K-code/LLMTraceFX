"""Console entry points for the legacy analyzer, local API, and dashboard.

Their third-party dependencies live in the optional ``legacy`` extra so the
current toolkit installs with the standard library only. Each entry point
checks for the modules its legacy code imports before importing it, and exits
with an install hint instead of a ``ModuleNotFoundError`` traceback. A
third-party module missing from those lists is caught while the legacy code is
imported and gets the same hint.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Sequence
from typing import NoReturn

LEGACY_EXTRA_EXIT_CODE = 2

_ANALYZER_MODULES = ("aiohttp", "plotly")
_SERVE_MODULES = ("fastapi", "uvicorn", "aiohttp", "plotly", "multipart")
_DASHBOARD_MODULES = ("streamlit", "plotly", "pandas", "numpy", "requests")


def missing_modules(modules: Sequence[str]) -> list[str]:
    """Return the names in ``modules`` that cannot be imported, in order."""
    return [name for name in modules if importlib.util.find_spec(name) is None]


def require_legacy_extra(command: str, modules: Sequence[str]) -> None:
    """Exit with an install hint when a legacy dependency is missing."""
    missing = missing_modules(modules)
    if missing:
        _exit_with_install_hint(command, missing)


def _exit_with_install_hint(command: str, missing: Sequence[str]) -> NoReturn:
    print(
        f"{command} is a legacy command and needs the optional 'legacy' extra "
        f"(missing: {', '.join(missing)}).\n"
        'Install it with: uv tool install "llmtracefx[legacy]"\n'
        '  or: pip install "llmtracefx[legacy]"\n'
        "  or, in a clone: uv sync --extra legacy\n"
        "The current workflow is llmtracefx-optimizer, which needs no extra.",
        file=sys.stderr,
    )
    raise SystemExit(LEGACY_EXTRA_EXIT_CODE)


def _run_legacy(command: str, modules: Sequence[str], legacy_module: str) -> None:
    require_legacy_extra(command, modules)
    try:
        main = importlib.import_module(legacy_module).main
    except ModuleNotFoundError as exc:
        missing = (exc.name or "").partition(".")[0]
        if not missing or missing == "llmtracefx":
            raise
        _exit_with_install_hint(command, [missing])
    main()


def analyzer() -> None:
    """Run the legacy token trace analyzer (``llmtracefx``)."""
    _run_legacy("llmtracefx", _ANALYZER_MODULES, "llmtracefx.main")


def serve() -> None:
    """Run the legacy FastAPI surface (``llmtracefx-serve``)."""
    _run_legacy("llmtracefx-serve", _SERVE_MODULES, "llmtracefx.api.serve")


def dashboard() -> None:
    """Run the legacy Streamlit dashboard (``llmtracefx-dashboard``)."""
    _run_legacy(
        "llmtracefx-dashboard", _DASHBOARD_MODULES, "llmtracefx.realtime_dashboard"
    )
