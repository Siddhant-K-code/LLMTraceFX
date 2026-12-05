from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pytest

import llmtracefx

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "generate_cli_reference", ROOT / "scripts" / "generate_cli_reference.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gen = _load_script()


def test_committed_cli_reference_matches_the_parsers() -> None:
    if not Path(llmtracefx.__file__).resolve().is_relative_to(ROOT):
        pytest.skip("llmtracefx is not imported from this checkout")
    stale = gen.stale_pages(gen.render_all())
    assert (
        not stale
    ), f"docs/cli/ is out of date ({', '.join(stale)}); run `{gen.REGENERATE}`"


def test_page_renders_each_action_portably() -> None:
    parser = argparse.ArgumentParser(prog="ignored", description="Do a thing.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run it")
    run.add_argument("source", metavar="SOURCE")
    run.add_argument("--mode", choices=["fast", "slow"], required=True)
    run.add_argument(
        "--out",
        type=Path,
        default=gen.REPO_ROOT / "output" / "run",
        help="written to %(default)s",
    )
    run.add_argument("--tag", action="append", help="tag <name>, as `<a|b>`")
    quiet = run.add_mutually_exclusive_group()
    quiet.add_argument("--quiet", action="store_true")
    quiet.add_argument("--verbose", action="store_true")
    run.add_argument("--secret", help=argparse.SUPPRESS)
    run.add_argument("rest", nargs=argparse.REMAINDER, metavar="...")
    commands.add_parser("bare")
    commands.add_parser("hidden", help=argparse.SUPPRESS)

    page = gen.render_script("tool", parser)

    assert "tool run --mode {fast,slow} [options] SOURCE ...\n" in page
    assert "| `SOURCE` | `SOURCE` | required |  |" in page
    assert "| `...` | `...` |  |  |" in page
    assert "| `--out` | `OUT` | `output/run` | written to output/run |" in page
    assert "| `--tag` | `TAG`, repeatable |  | tag &lt;name&gt;, as `<a\\|b>` |" in page
    assert "Use at most one of `--quiet` and `--verbose`." in page
    assert "| [`run`](#run) | Run it |" in page
    assert "## `bare`" in page
    assert "hidden" not in page and "--secret" not in page


def test_script_without_a_parser_builder_is_refused() -> None:
    with pytest.raises(gen.GenerationError, match="build_parser"):
        gen.render_all([gen.Script("llmtracefx-x", "json")])
