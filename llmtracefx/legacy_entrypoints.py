"""Console entry points for the legacy analyzer, local API, and dashboard.

Their third-party dependencies live in the optional ``legacy`` extra so the
current toolkit installs with the standard library only. Each entry point
checks for the modules its legacy code imports before importing it, and exits
with an install hint instead of a ``ModuleNotFoundError`` traceback.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence

LEGACY_EXTRA_EXIT_CODE = 2

_ANALYZER_MODULES = ("aiohttp", "plotly")
_SERVE_MODULES = ("fastapi", "uvicorn")
_DASHBOARD_MODULES = ("streamlit", "plotly", "pandas", "numpy", "requests")


def missing_modules(modules: Sequence[str]) -> list[str]:
    """Return the names in ``modules`` that cannot be imported, in order."""
    return [name for name in modules if importlib.util.find_spec(name) is None]


def require_legacy_extra(command: str, modules: Sequence[str]) -> None:
    """Exit with an install hint when a legacy dependency is missing."""
    missing = missing_modules(modules)
    if not missing:
        return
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


def analyzer() -> None:
    """Run the legacy token trace analyzer (``llmtracefx``)."""
    require_legacy_extra("llmtracefx", _ANALYZER_MODULES)
    from .main import main

    main()


def serve() -> None:
    """Run the legacy FastAPI surface (``llmtracefx-serve``)."""
    require_legacy_extra("llmtracefx-serve", _SERVE_MODULES)
    from .api.serve import main

    main()


def dashboard() -> None:
    """Run the legacy Streamlit dashboard (``llmtracefx-dashboard``)."""
    require_legacy_extra("llmtracefx-dashboard", _DASHBOARD_MODULES)
    from .realtime_dashboard import main

    main()
