#!/usr/bin/env python3
"""Draft release notes grouped by area from the commits since the last tag.

Every change lands on ``main`` as one squash commit, ``Title (#N)``, whose
body starts with a one-paragraph changelog (the repository allows only
squash merges). This script walks those commits from the latest ``vX.Y.Z``
tag to ``HEAD``, skips the ``Release X.Y.Z (#N)`` commits, and prints
Markdown in the release-notes layout: "What's new" grouped by area, then
"Dependencies", then "Upgrade".

A commit's area is the one whose source files it changes the most lines in.
Docs pages, tests, CI and lockfile changes only decide the area when no
source file changed, so a feature with its docs and tests still lands under
the feature. The docs generator and site config count as source for Docs.
A Python module in the package that no area lists counts toward Other, and
a script toward tooling, so a new module or script outvotes the nav line
its docs page adds to zensical.toml.

Usage:
    uv run python scripts/release_notes.py                  # since the last tag
    uv run python scripts/release_notes.py --since v1.60.0  # explicit range
    uv run python scripts/release_notes.py > notes.md

The output is a draft: read it, merge related bullets and add an upgrade note
for any behavior change before publishing. docs/releasing.md has the process.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field

OPT = "llmtracefx/optimizer/"
DOCS = "Docs"
TOOLING = "Tests, CI and tooling"
OTHER = "Other"

# Display order. Each scored area lists path prefixes; the longest matching
# prefix wins, so a file maps to exactly one area. Docs pages do not score,
# since features ship with long docs, but the docs build and generator do.
SCORED_AREAS: dict[str, tuple[str, ...]] = {
    "Collect and measure": (
        f"{OPT}collectors/",
        f"{OPT}server_metrics/",
        f"{OPT}instruments/",
        f"{OPT}gpu_energy/",
        f"{OPT}load/",
        f"{OPT}ollama_exporter.py",
        f"{OPT}schema.py",
        f"{OPT}manifest.py",
        f"{OPT}_artifact_io.py",
        f"{OPT}runner.py",
        "llmtracefx/evidence/",
        "llmtracefx/hardware.py",
    ),
    "Import, replay and export": (
        f"{OPT}importers/",
        f"{OPT}parsers/",
        f"{OPT}replay/",
        f"{OPT}export/",
        f"{OPT}result_bundle.py",
    ),
    "Workloads": (f"{OPT}workloads/",),
    "Compare, tune and gate": (
        f"{OPT}compare/",
        f"{OPT}tune/",
        f"{OPT}doctor/",
        f"{OPT}gate.py",
        f"{OPT}optimize_summary.py",
        "action.yml",
    ),
    "Provider and engine audits": (
        f"{OPT}verify_provider/",
        f"{OPT}engine_audit/",
    ),
    "Cache audit": ("llmtracefx/cache_audit/", "llmtracefx/vllm_kv_truth/"),
    "Deploy and lab": (
        "llmtracefx/deploy/",
        f"{OPT}lab/",
        "llmtracefx/modal_app.py",
        "containers/",
        "spaces/",
        "scripts/deploy_space.py",
    ),
    DOCS: ("scripts/generate_cli_reference.py", "zensical.toml"),
}
AREA_ORDER = (*SCORED_AREAS, TOOLING, OTHER)
# Shared entry points every feature touches a little; they never score.
# _scrub.py is the caller-value scrubbing split out of cli.py so that every
# subcommand can import it without importing cli.
UNSCORED_SOURCE = (f"{OPT}cli.py", f"{OPT}_scrub.py", f"{OPT}__init__.py")

TOOLING_PREFIXES = (".github/", "scripts/", "tests/", "Makefile")
DEPENDENCY_FILES = ("pyproject.toml", "uv.lock", "llmtracefx/requirements.txt")

RELEASE_SUBJECT = re.compile(r"^Release \d+\.\d+\.\d+\b")
PR_SUFFIX = re.compile(r"\s*\(#(\d+)\)$")
DEPENDENCY_SUBJECT = re.compile(r"^(?:build|chore)\(deps(?:-dev)?\):\s*", re.I)
BUMP = re.compile(r"^bump (\S+) from (\S+) to (\S+)(?: in (\S+))?$", re.I)
TRAILER = re.compile(r"^[A-Z][A-Za-z-]+: |^(?:Closes|Fixes|Part of) #\d+\.?$")
UPGRADE = "```\nuv tool install --upgrade llmtracefx\n```"


@dataclass
class Commit:
    sha: str
    author: str
    subject: str
    body: str
    lines: dict[str, int] = field(default_factory=dict)


def _git(*args: str) -> str:
    return subprocess.run(
        ("git", *args), check=True, capture_output=True, text=True
    ).stdout


def latest_tag(until: str) -> str:
    return _git(
        "describe", "--tags", "--abbrev=0", "--match", "v[0-9]*.[0-9]*.[0-9]*", until
    ).strip()


def read_commits(since: str, until: str) -> list[Commit]:
    shas = _git("rev-list", "--reverse", f"{since}..{until}")
    commits = []
    for sha in shas.split():
        author, subject, body = _git(
            "show", "-s", "--format=%an%x00%s%x00%b", sha
        ).split("\0", 2)
        lines: dict[str, int] = {}
        for row in _git(
            "diff-tree", "--root", "-r", "--no-commit-id", "--numstat", sha
        ).splitlines():
            added, deleted, path = row.split("\t", 2)
            # Binary files report "-"; count them as one changed line.
            lines[path] = max(1, sum(int(n) for n in (added, deleted) if n.isdigit()))
        commits.append(Commit(sha, author, subject, body.strip(), lines))
    return commits


def scored_area(path: str) -> str | None:
    best: tuple[int, str] | None = None
    for area, prefixes in SCORED_AREAS.items():
        for prefix in prefixes:
            if path.startswith(prefix) and (best is None or len(prefix) > best[0]):
                best = (len(prefix), area)
    if best:
        return best[1]
    if path.startswith("scripts/"):
        return TOOLING
    if (
        path.startswith("llmtracefx/")
        and path.endswith(".py")
        and path not in UNSCORED_SOURCE
    ):
        return OTHER
    return None


def is_dependency_bump(commit: Commit) -> bool:
    return commit.author.startswith("dependabot") or bool(
        DEPENDENCY_SUBJECT.match(commit.subject)
    )


def classify(commit: Commit) -> str:
    """Return the area for a commit, or "Dependencies"."""
    if is_dependency_bump(commit):
        return "Dependencies"
    scores: dict[str, int] = {}
    for path, count in commit.lines.items():
        area = scored_area(path)
        if area:
            scores[area] = scores.get(area, 0) + count
    if scores:
        return max(AREA_ORDER, key=lambda area: scores.get(area, -1))
    paths = commit.lines.keys()
    if any(
        p.startswith("docs/") or ("/" not in p and p.endswith(".md")) for p in paths
    ):
        return DOCS
    if any(p.startswith(TOOLING_PREFIXES) for p in paths):
        return TOOLING
    if paths and all(p in DEPENDENCY_FILES for p in paths):
        return "Dependencies"
    return OTHER


def entry(commit: Commit) -> str:
    match = PR_SUFFIX.search(commit.subject)
    subject = PR_SUFFIX.sub("", commit.subject)
    ref = f"(#{match.group(1)})" if match else f"({commit.sha[:8]})"
    if is_dependency_bump(commit):
        bare = DEPENDENCY_SUBJECT.sub("", subject)
        bump = BUMP.match(bare)
        if bump:
            name, old, new, where = bump.groups()
            text = f"{name} {old} to {new}" + (f" in `{where}`" if where else "")
        else:
            text = bare[:1].upper() + bare[1:]
        return f"- {text}. {ref}"
    paragraph = commit.body.split("\n\n", 1)[0].strip()
    lines = [line for line in paragraph.splitlines() if not TRAILER.match(line)]
    # A body that is only trailers, or a list of squashed commit subjects, is
    # not a changelog; fall back to the PR title.
    if not lines or lines[0].startswith(("* ", "- ")):
        text = subject
    else:
        text = " ".join(line.strip() for line in lines)
    if not text.endswith((".", "!", "?", ")")):
        text += "."
    return f"- {text} {ref}"


def render(commits: Sequence[Commit]) -> str:
    groups: dict[str, list[str]] = {}
    for commit in commits:
        if RELEASE_SUBJECT.match(commit.subject):
            continue
        groups.setdefault(classify(commit), []).append(entry(commit))
    out: list[str] = []
    areas = [area for area in AREA_ORDER if area in groups]
    if areas:
        out.append("## What's new\n")
        for area in areas:
            out.append(f"### {area}\n")
            out.append("\n".join(groups[area]) + "\n")
    if "Dependencies" in groups:
        out.append("## Dependencies\n")
        out.append("\n".join(groups["Dependencies"]) + "\n")
    out.append("## Upgrade\n")
    out.append(UPGRADE + "\n")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Draft release notes grouped by area from the commits since a tag."
    )
    parser.add_argument(
        "--since", help="tag or commit to start after (default: the latest vX.Y.Z tag)"
    )
    parser.add_argument("--until", default="HEAD", help="last commit (default: HEAD)")
    args = parser.parse_args(argv)
    try:
        since = args.since or latest_tag(args.until)
        commits = read_commits(since, args.until)
    except subprocess.CalledProcessError as error:
        print(error.stderr.strip() or error, file=sys.stderr)
        return 1
    print(f"{len(commits)} commits in {since}..{args.until}", file=sys.stderr)
    sys.stdout.write(render(commits))
    return 0


if __name__ == "__main__":
    sys.exit(main())
