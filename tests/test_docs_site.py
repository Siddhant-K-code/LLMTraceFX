"""Checks that keep the docs site config in step with the docs it builds.

The strict Zensical build in .github/workflows/docs.yml catches broken links
and anchors. These checks cover what it does not: a page that exists but is
missing from the navigation, a logo copy that has drifted from the brand
original, and a README link to a moved section, a missing file, or a docs
site page or anchor that does not exist.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SITE = "https://siddhant-k-code.github.io/LLMTraceFX/"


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


def _anchors(path: Path, slug: Callable[[str], str]) -> set[str]:
    anchors: set[str] = set()
    in_fence = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        elif not in_fence and (match := re.match(r"#{1,6} (.+)$", line)):
            anchors.add(slug(match.group(1)))
    return anchors


def _github_slug(heading: str) -> str:
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def _site_slug(heading: str) -> str:
    text = re.sub(r"[^\w\s-]", "", heading).strip().lower()
    return re.sub(r"[-\s]+", "-", text)


def test_readme_links_resolve() -> None:
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)\s]+)\)", text)
    targets += re.findall(r'(?:href|src|srcset)="([^"]+)"', text)
    assert targets
    broken = []
    for target in targets:
        if target.startswith(SITE):
            page, _, anchor = target[len(SITE) :].partition("#")
            page = page.strip("/")
            path = DOCS / f"{page}.md" if page else DOCS / "index.md"
            if not path.is_file():
                path = DOCS / page / "index.md"
            if not path.is_file() or (
                anchor and anchor not in _anchors(path, _site_slug)
            ):
                broken.append(target)
        elif target.startswith(("http://", "https://", "mailto:")):
            continue
        else:
            relative, _, anchor = target.partition("#")
            path = (ROOT / relative) if relative else readme
            if not path.exists() or (
                anchor
                and path.suffix == ".md"
                and anchor not in _anchors(path, _github_slug)
            ):
                broken.append(target)
    assert not broken, (
        f"README links that do not resolve: {broken}. A section moved to "
        f"docs/ is linked as {SITE}<page>/#<anchor>."
    )
