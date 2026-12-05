from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "release_notes", ROOT / "scripts" / "release_notes.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


notes = _load_script()

BOT = "dependabot[bot]"


def _commit(
    repo: Path, subject: str, files: dict[str, int], body: str = "", author: str = "Dev"
) -> None:
    for path, lines in files.items():
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write("x\n" * lines)
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": author,
        "GIT_AUTHOR_EMAIL": "dev@example.invalid",
        "GIT_COMMITTER_NAME": "Dev",
        "GIT_COMMITTER_EMAIL": "dev@example.invalid",
    }
    message = subject + (f"\n\n{body}" if body else "")
    git = ("git", "-C", str(repo), "-c", "commit.gpgsign=false")
    subprocess.run((*git, "add", "-A"), check=True, env=env)
    subprocess.run((*git, "commit", "-q", "-m", message), check=True, env=env)


def _tag(repo: Path, tag: str) -> None:
    subprocess.run(("git", "-C", str(repo), "tag", tag), check=True)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    subprocess.run(("git", "init", "-q", str(tmp_path)), check=True)
    opt = "llmtracefx/optimizer"
    _commit(tmp_path, "Initial", {"README.md": 1})
    _tag(tmp_path, "v1.0.0")
    _commit(
        tmp_path,
        "Add a grader (#10)",
        {f"{opt}/workloads/graders.py": 10, "docs/workloads.md": 200, "tests/t.py": 50},
        "Workload packs gain a grader.\n\nCo-authored-by: A <a@example.invalid>",
    )
    _commit(
        tmp_path,
        "compare-ab: engine settings (#11)",
        {f"{opt}/compare/ab.py": 30, f"{opt}/workloads/probe.py": 5},
        "compare-ab checks engine settings",
    )
    _commit(
        tmp_path,
        "build(deps): bump filelock from 4.2.4 to 4.3.0 (#12)",
        {"uv.lock": 2},
        "Bumps filelock.\n\nSigned-off-by: dependabot[bot] <x@example.invalid>",
        author=BOT,
    )
    _commit(
        tmp_path,
        "build(deps): bump the actions group with 2 updates (#16)",
        {".github/workflows/ci.yml": 4},
        author=BOT,
    )
    _commit(tmp_path, "Release 1.1.0 (#13)", {"pyproject.toml": 1})
    _tag(tmp_path, "v1.1.0")
    _commit(
        tmp_path,
        "Fix a docs typo (#14)",
        {"docs/a.md": 1},
        "Co-authored-by: A <a@example.invalid>",
    )
    _commit(
        tmp_path,
        "Generate the CLI pages (#15)",
        {"scripts/generate_cli_reference.py": 50, "llmtracefx/cache_audit/a.py": 2},
        "Closes #219",
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_groups_by_area_skips_releases_and_formats_bumps(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert notes.main(["--since", "v1.0.0"]) == 0
    assert capsys.readouterr().out == (
        "## What's new\n\n"
        "### Workloads\n\n"
        "- Workload packs gain a grader. (#10)\n\n"
        "### Compare, tune and gate\n\n"
        "- compare-ab checks engine settings. (#11)\n\n"
        "### Docs\n\n"
        "- Fix a docs typo. (#14)\n"
        "- Generate the CLI pages. (#15)\n\n"
        "## Dependencies\n\n"
        "- filelock 4.2.4 to 4.3.0. (#12)\n"
        "- Bump the actions group with 2 updates. (#16)\n\n"
        "## Upgrade\n\n"
        "```\nuv tool install --upgrade llmtracefx\n```\n"
    )


def test_defaults_to_the_latest_tag(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert notes.main([]) == 0
    captured = capsys.readouterr()
    assert "2 commits in v1.1.0..HEAD" in captured.err
    assert "(#10)" not in captured.out and "(#15)" in captured.out


def test_unknown_revision_exits_1(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert notes.main(["--since", "v9.9.9"]) == 1
    assert capsys.readouterr().err


@pytest.mark.parametrize(
    ("subject", "body", "expected"),
    [
        ("Squash (#20)", "* first commit\n* second commit", "- Squash. (#20)"),
        ("Direct push", "", "- Direct push. (abcdef12)"),
        (
            "Two lines (#21)",
            "One change\nwrapped here.\n\nMore.",
            "- One change wrapped here. (#21)",
        ),
        ("Trailer (#22)", "A fix.\nCo-authored-by: A <a@x.invalid>", "- A fix. (#22)"),
    ],
)
def test_entry_text(subject: str, body: str, expected: str) -> None:
    commit = notes.Commit("abcdef1234", "Dev", subject, body, {"docs/a.md": 1})
    assert notes.entry(commit) == expected
