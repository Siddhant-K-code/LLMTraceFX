"""Caller-value scrubbing shared by every optimizer subcommand.

These helpers lived in ``llmtracefx.optimizer.cli``. The subcommand modules
(``collect-ollama``, ``sweep-api``, the backend sweeps and ``replay``) need
them too, and reached them with function-local imports of the CLI entry
module, which the CLI itself imports at module level. That made every one
of those modules part of an import cycle through ``cli``. Keeping the
scrubbers in this leaf module lets each subcommand import them directly.

``cli`` still owns the parser and installs the per-parse state through
``_argument_scrub_scope``; this module only reads it.
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from contextvars import ContextVar

from .collectors.openai_api import redact_text_for_dry_run

_MIN_SCRUBBED_ARGUMENT_CHARS = 4

#: Scrub state for one parse, held per context rather than in module
#: globals. ``main`` used to set globals and never restore them, so a
#: later ``build_parser().parse_args(...)`` in the same process inherited
#: a populated state that did not describe its own argv and echoed the
#: value it was given. A ``ContextVar`` is restored by its token on every
#: exit path and is not shared between threads.
_scrub_state: ContextVar[tuple[tuple[str, ...], tuple[str, ...]] | None] = ContextVar(
    "llmtracefx_argv_scrub_state", default=None
)


def _value_renderings(value: str) -> tuple[str, ...]:
    """Every spelling of ``value`` an argparse message may contain.

    argparse formats the offending token with ``%r`` in several of its
    messages, not ``%s``: ``invalid choice``, ``ignored explicit
    argument`` and every ``type=`` conversion failure among them.
    ``repr`` escapes each character for which ``str.isprintable()`` is
    false, so a value carrying a trailing newline, a zero-width space, a
    non-breaking space or a backslash never appears in the message in the
    form the caller typed. Replacing only the raw form would then match
    nothing and print the value in full. The escaped body is returned
    alongside the raw form so both spellings are covered; the surrounding
    quotes are left in place because they belong to the message.
    """
    quoted = repr(value)
    if len(value) < _MIN_SCRUBBED_ARGUMENT_CHARS:
        # Too short to replace as a bare substring: a two character value
        # occurs inside ordinary words, and blanking every occurrence
        # would destroy the message that makes the error actionable.
        # argparse always quotes the offending token in the messages that
        # repeat one, so the quoted spellings are both distinctive enough
        # to replace safely and sufficient to keep the guarantee.
        return (quoted, f'"{value}"')
    return (value, quoted[1:-1])


def _scrub_short_bare_tokens(message: str, values: Sequence[str]) -> str:
    """Replace short values only when they occupy a whole diagnostic token."""
    scrubbed = message
    for value in values:
        if not value or len(value) >= _MIN_SCRUBBED_ARGUMENT_CHARS:
            continue
        scrubbed = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(value)}(?![A-Za-z0-9_])",
            "[REDACTED]",
            scrubbed,
        )
    return scrubbed


def _scrub_argv_values(message: str) -> str:
    """Replace every caller-supplied value in ``message``.

    This program's own vocabulary is put beyond reach first, because a
    caller value can be a prefix of one: mistyping ``collect-ap`` would
    otherwise rewrite the valid ``collect-api`` in the list of choices and
    leave the caller without a correct spelling to copy. A literal is only
    protected when no value contains it, so a secret that happens to
    embed an option name is still replaced whole.
    """
    values, literals = _scrub_state.get() or ((), ())
    if not values:
        return message
    renderings = sorted(
        {rendering for value in values for rendering in _value_renderings(value)},
        key=len,
        reverse=True,
    )
    protected = {
        f"\x00PROTECTED{index}VALUE\x00": literal
        for index, literal in enumerate(literals)
        if not any(literal in rendering for rendering in renderings)
    }
    scrubbed = message
    for placeholder, literal in protected.items():
        scrubbed = scrubbed.replace(literal, placeholder)
    for rendering in renderings:
        scrubbed = scrubbed.replace(rendering, "[REDACTED]")
    scrubbed = _scrub_short_bare_tokens(scrubbed, values)
    for placeholder, literal in protected.items():
        scrubbed = scrubbed.replace(placeholder, literal)
    return scrubbed


def _scrubbed_detail(env_var: str | None, exc: BaseException) -> str:
    """The shared implementation behind every API-facing diagnostic."""
    credential = os.environ.get(env_var, "").strip() if env_var else ""
    return _scrub_argv_values(redact_text_for_dry_run(str(exc), credential or None))
