"""Shared pytest configuration.

The legacy analyzer, API, and dashboard depend on the optional ``legacy``
extra. Their test modules import those packages at module scope, so they are
left out of collection when the extra is not installed. CI installs the extra
and runs them.
"""

from __future__ import annotations

import importlib.util

_LEGACY_PACKAGES = ("aiohttp", "fastapi", "numpy", "pandas", "plotly", "streamlit")
_LEGACY_TEST_MODULES = (
    "test_api.py",
    "test_api_status.py",
    "test_integration.py",
    "test_numpy_compatibility.py",
)

_MISSING_LEGACY_PACKAGES = [
    name for name in _LEGACY_PACKAGES if importlib.util.find_spec(name) is None
]

collect_ignore = list(_LEGACY_TEST_MODULES) if _MISSING_LEGACY_PACKAGES else []


def pytest_report_header() -> str | None:
    if not _MISSING_LEGACY_PACKAGES:
        return None
    return (
        "legacy extra not installed (missing: "
        f"{', '.join(_MISSING_LEGACY_PACKAGES)}); not collecting "
        f"{', '.join(_LEGACY_TEST_MODULES)}"
    )
