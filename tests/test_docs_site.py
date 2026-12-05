"""Checks that keep the docs site config in step with the docs it builds.

The strict Zensical build in .github/workflows/docs.yml catches broken links
and anchors. These checks cover what it does not: a page that exists but is
missing from the navigation, and a logo copy that has drifted from the brand
original.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def _nav_pages(entries: list[object]) -> list[str]:
    pages: list[str] = []
    for entry in entries:
        if isinstance(entry, str):
            pages.append(entry)
        elif isinstance(entry, dict):
            for value in entry.values():
                if isinstance(value, list):
                    pages.extend(_nav_pages(value))
                else:
                    pages.append(value)
        else:
            raise AssertionError(f"unexpected nav entry: {entry!r}")
    return [page for page in pages if not page.startswith(("http://", "https://"))]


def _config() -> dict:
    return tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))


def test_nav_lists_every_docs_page_once() -> None:
    nav = _nav_pages(_config()["project"]["nav"])
    pages = sorted(path.relative_to(DOCS).as_posix() for path in DOCS.rglob("*.md"))

    assert len(nav) == len(set(nav)), "zensical.toml nav lists a page twice"
    missing = sorted(set(pages) - set(nav))
    assert not missing, (
        f"docs pages missing from the nav in zensical.toml: {missing}. A new "
        "CLI page from scripts/generate_cli_reference.py needs a nav entry too."
    )
    unknown = sorted(set(nav) - set(pages))
    assert not unknown, f"zensical.toml nav names pages that do not exist: {unknown}"


def test_site_logo_and_favicon_match_the_brand_assets() -> None:
    theme = _config()["project"]["theme"]
    for setting, original in (
        ("logo", "llmtracefx-mark.svg"),
        ("favicon", "llmtracefx-icon.svg"),
    ):
        copy = DOCS / theme[setting]
        assert (
            copy.read_bytes() == (ROOT / "assets" / "brand" / original).read_bytes()
        ), (
            f"{copy.relative_to(ROOT)} differs from assets/brand/{original}; "
            "copy the brand file over it"
        )
