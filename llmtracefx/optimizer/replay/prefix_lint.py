"""Prefix-stability lint for recorded agent prompts.

A server reuses cached KV state only for the part of a prompt that is
byte-identical to an earlier prompt. An agent that writes the time, a request
id or a reshuffled tool list near the top of each prompt changes that prefix
every turn, so every turn recomputes the whole prompt. This lint reads the
content attributes of an OTel GenAI trace, compares each inference call with
the previous call of its session, and reports where the prefix first changed
and what the changed text looks like.

System instructions are checked first, then tool definitions, then input
messages. One finding is kept per call: the earliest change in that order.
System instructions and tool definitions are compared only when both calls
record them, since instrumentation may leave them off some calls. A call
whose input messages are a prefix of the previous call's, or extend them,
keeps the prefix.

Only kinds, causes, positions and counts are reported. Prompt text, trace ids
and conversation ids are compared in memory and never printed or stored.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from .formats import OTEL_GENAI, OtelInferenceSpan, OtelInferenceSpans, TraceFormatError

LINT_FORMATS = (OTEL_GENAI,)

SYSTEM_ATTRIBUTE = "gen_ai.system_instructions"
TOOLS_ATTRIBUTE = "gen_ai.tool.definitions"
MESSAGES_ATTRIBUTE = "gen_ai.input.messages"
CONVERSATION_ATTRIBUTE = "gen_ai.conversation.id"

SYSTEM_CHANGED = "system_changed"
TOOLS_REORDERED = "tools_reordered"
TOOLS_CHANGED = "tools_changed"
MESSAGES_DROPPED = "messages_dropped"
MESSAGE_INSERTED = "message_inserted"
MESSAGE_CHANGED = "message_changed"

TIMESTAMP = "timestamp"
UUID = "uuid"
HEX_ID = "hex_id"
RANDOM_ID = "random_id"
OTHER = "other"
VOLATILE_CAUSES = frozenset({TIMESTAMP, UUID, HEX_ID, RANDOM_ID})
"""Causes that are almost never intended: the text differs on every call."""

EXIT_CLEAN = 0
EXIT_ERROR = 1
EXIT_AVOIDABLE = 2

MAX_FINDINGS = 50
SUMMARY_FINDINGS = 10

_ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})
_TOKEN_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-:./+"
)
_UUID = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE
)
_TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"|[0-9]{1,2}/[0-9]{1,2}/[0-9]{2,4}"
    r"|[0-9]{1,2}:[0-9]{2}(?::[0-9]{2})?"
    # Unix time from 2001 to 2033 in seconds, ms, us or ns.
    r"|(?<![0-9])1[0-9]{9}(?:[0-9]{3}|[0-9]{6}|[0-9]{9})?(?![0-9])"
)
# Generated hex ids use one case; mixed case is left to _random_id.
_HEX = re.compile(r"[0-9a-f]{12,}|[0-9A-F]{12,}")
_ID_RUN = re.compile(r"[A-Za-z0-9_-]{16,}")
_MIN_ID_ALTERNATIONS = 3


def _random_id(token: str) -> bool:
    """A long run that keeps switching between letters and digits.

    Names such as ``get_weather_v2`` switch once or twice; generated tokens
    switch many times.
    """
    for found in _ID_RUN.finditer(token):
        run = found.group()
        switches = sum(
            1
            for left, right in pairwise(run)
            if left.isalnum() and right.isalnum() and left.isdigit() != right.isdigit()
        )
        if switches >= _MIN_ID_ALTERNATIONS:
            return True
    return False


_CAUSES: tuple[tuple[str, Callable[[str], bool]], ...] = (
    (UUID, lambda token: _UUID.search(token) is not None),
    (TIMESTAMP, lambda token: _TIMESTAMP.search(token) is not None),
    (HEX_ID, lambda token: _HEX.search(token) is not None),
    (RANDOM_ID, _random_id),
)


def _token_at(text: str, position: int) -> str:
    start = position
    while start > 0 and text[start - 1] in _TOKEN_CHARS:
        start -= 1
    end = position
    while end < len(text) and text[end] in _TOKEN_CHARS:
        end += 1
    return text[start:end]


def classify_change(before: str, after: str) -> str:
    """What the first changed token between two texts looks like."""
    position = 0
    limit = min(len(before), len(after))
    while position < limit and before[position] == after[position]:
        position += 1
    tokens = (_token_at(before, position), _token_at(after, position))
    for cause, matches in _CAUSES:
        if any(matches(token) for token in tokens if token):
            return cause
    return OTHER


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _content(value: Any) -> Any:
    """An attribute as data. Exporters write JSON strings or structured values."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, RecursionError):
            return value
    return value


@dataclass(frozen=True)
class _Call:
    where: str
    system: str | None
    tools: tuple[str, ...] | None
    messages: tuple[str, ...]
    roles: tuple[str, ...]


def _call(span: OtelInferenceSpan, interned: dict[str, str]) -> _Call | None:
    """The call's prompt parts, or None when it records no input messages."""
    attributes = span.attributes

    def intern(value: Any) -> str:
        text = _canonical(value)
        return interned.setdefault(text, text)

    messages = _content(attributes.get(MESSAGES_ATTRIBUTE))
    if not isinstance(messages, (list, tuple)):
        return None
    system = attributes.get(SYSTEM_ATTRIBUTE)
    tools = attributes.get(TOOLS_ATTRIBUTE)
    if tools is not None:
        tools = _content(tools)
        if not isinstance(tools, (list, tuple)):
            tools = (tools,)
    roles = tuple(
        (
            message["role"]
            if isinstance(message, Mapping)
            and isinstance(message.get("role"), str)
            and message["role"] in _ROLES
            else OTHER
        )
        for message in messages
    )
    return _Call(
        where=span.where,
        system=None if system is None else intern(_content(system)),
        tools=None if tools is None else tuple(intern(tool) for tool in tools),
        messages=tuple(intern(message) for message in messages),
        roles=roles,
    )


def _session_key(span: OtelInferenceSpan) -> tuple[str, str]:
    conversation = span.attributes.get(CONVERSATION_ATTRIBUTE)
    if isinstance(conversation, str) and conversation:
        return CONVERSATION_ATTRIBUTE, conversation
    return "traceId", span.trace_id


def _first_difference(left: tuple[str, ...], right: tuple[str, ...]) -> int | None:
    for index, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return index
    return None


def compare_calls(previous: _Call, current: _Call) -> dict[str, Any] | None:
    """The earliest change to the prompt prefix, or None when it was kept."""
    if (
        previous.system is not None
        and current.system is not None
        and previous.system != current.system
    ):
        return {
            "kind": SYSTEM_CHANGED,
            "cause": classify_change(previous.system, current.system),
        }
    if (
        previous.tools is not None
        and current.tools is not None
        and previous.tools != current.tools
    ):
        index = _first_difference(previous.tools, current.tools)
        if index is None:
            index = min(len(previous.tools), len(current.tools))
        if Counter(previous.tools) == Counter(current.tools):
            return {"kind": TOOLS_REORDERED, "tool_index": index}
        cause = OTHER
        if index < len(previous.tools) and index < len(current.tools):
            cause = classify_change(previous.tools[index], current.tools[index])
        return {"kind": TOOLS_CHANGED, "cause": cause, "tool_index": index}
    index = _first_difference(previous.messages, current.messages)
    if index is None:
        return None
    if previous.messages[index] in current.messages[index + 1 :]:
        return {
            "kind": MESSAGE_INSERTED,
            "message_index": index,
            "role": current.roles[index],
        }
    if current.messages[index] in previous.messages[index + 1 :]:
        return {
            "kind": MESSAGES_DROPPED,
            "message_index": index,
            "role": previous.roles[index],
        }
    return {
        "kind": MESSAGE_CHANGED,
        "cause": classify_change(previous.messages[index], current.messages[index]),
        "message_index": index,
        "role": current.roles[index],
    }


def avoidable(finding: Mapping[str, Any]) -> bool:
    """A break no agent means to make: volatile text or a reshuffled tool list."""
    return finding["kind"] == TOOLS_REORDERED or finding.get("cause") in VOLATILE_CAUSES


def lint_prefix(path: str | Path, fmt: str = OTEL_GENAI) -> dict[str, Any]:
    """Compare each inference call with the previous call of its session."""
    if fmt not in LINT_FORMATS:
        raise TraceFormatError(
            f"the prefix lint reads {', '.join(LINT_FORMATS)} traces, not {fmt!r}; "
            "other formats carry no prompt content"
        )
    spans = OtelInferenceSpans(path)
    sessions: dict[tuple[str, str], list[_Call | None]] = {}
    starts: dict[tuple[str, str], list[tuple[int, int]]] = {}
    interned: dict[str, str] = {}
    with_messages = 0
    for order, span in enumerate(spans):
        call = _call(span, interned)
        if call is not None:
            with_messages += 1
        key = _session_key(span)
        sessions.setdefault(key, []).append(call)
        starts.setdefault(key, []).append((span.start_ns, order))
    if not sessions:
        raise TraceFormatError(
            f"{spans.file_name}: the trace has no chat, text_completion or "
            "generate_content spans"
        )
    # Calls in start order, ties in file order, as replay orders a session.
    ordered: list[tuple[str, list[_Call | None]]] = []
    for key in sorted(sessions, key=lambda key: min(starts[key])):
        ranks = sorted(range(len(starts[key])), key=starts[key].__getitem__)
        ordered.append((key[0], [sessions[key][rank] for rank in ranks]))
    keyed: Counter[str] = Counter(kind for kind, _ in ordered)
    checked = kept = unchecked = 0
    kinds: Counter[str] = Counter()
    causes: Counter[str] = Counter()
    findings: list[dict[str, Any]] = []
    avoidable_breaks = 0
    for number, (_, calls) in enumerate(ordered):
        for turn in range(1, len(calls)):
            previous, current = calls[turn - 1], calls[turn]
            if previous is None or current is None:
                unchecked += 1
                continue
            checked += 1
            finding = compare_calls(previous, current)
            if finding is None:
                kept += 1
                continue
            kinds[finding["kind"]] += 1
            if "cause" in finding:
                causes[finding["cause"]] += 1
            if avoidable(finding):
                avoidable_breaks += 1
            if len(findings) < MAX_FINDINGS:
                findings.append(
                    {"session": number, "turn": turn, "where": current.where, **finding}
                )
    return {
        "format": fmt,
        "trace": {
            "file_name": spans.file_name,
            "sha256": spans.sha256,
            "size_bytes": spans.size_bytes,
        },
        "content_attributes": [SYSTEM_ATTRIBUTE, TOOLS_ATTRIBUTE, MESSAGES_ATTRIBUTE],
        "session_key": f"{CONVERSATION_ATTRIBUTE} when set, else traceId",
        "sessions": len(ordered),
        "sessions_keyed_by": dict(sorted(keyed.items())),
        "inference_calls": sum(len(calls) for calls in sessions.values()),
        "calls_with_input_messages": with_messages,
        "turn_pairs": {
            "checked": checked,
            "kept_prefix": kept,
            "broke_prefix": checked - kept,
            "unchecked_without_input_messages": unchecked,
        },
        "breaks": dict(sorted(kinds.items())),
        "causes": dict(sorted(causes.items())),
        "avoidable_breaks": avoidable_breaks,
        "findings": findings,
        "check_order": (
            "system instructions, then tool definitions, then input messages; "
            "the earliest change per call"
        ),
        "privacy": (
            "content is compared in memory; no prompt text, trace id or "
            "conversation id is printed or stored"
        ),
    }


def exit_code(document: Mapping[str, Any]) -> int:
    if not document["turn_pairs"]["checked"]:
        return EXIT_ERROR
    return EXIT_AVOIDABLE if document["avoidable_breaks"] else EXIT_CLEAN


def _finding_line(finding: Mapping[str, Any]) -> str:
    detail = [finding["kind"]]
    if "cause" in finding:
        detail.append(finding["cause"])
    if "message_index" in finding:
        detail.append(f"message {finding['message_index']} ({finding['role']})")
    if "tool_index" in finding:
        detail.append(f"tool {finding['tool_index']}")
    return (
        f"    session {finding['session']} turn {finding['turn']}: "
        f"{', '.join(detail)} [{finding['where']}]"
    )


def _counts(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{count} {name}" for name, count in counts.items())


def summary_lines(document: Mapping[str, Any]) -> list[str]:
    pairs = document["turn_pairs"]
    lines = [
        f"{document['trace']['file_name']}: {document['sessions']} sessions, "
        f"{document['inference_calls']} inference calls, "
        f"{document['calls_with_input_messages']} with {MESSAGES_ATTRIBUTE}",
        f"  turn pairs: {pairs['checked']} checked, {pairs['kept_prefix']} kept "
        f"the prefix, {pairs['unchecked_without_input_messages']} unchecked",
    ]
    if not pairs["checked"]:
        lines.append(
            "  nothing to check: no two calls of a session both carry "
            f"{MESSAGES_ATTRIBUTE}. Enable content capture in the "
            "instrumentation, for example "
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true"
        )
        return lines
    if document["breaks"]:
        lines.append(f"  prefix breaks: {_counts(document['breaks'])}")
    if document["causes"]:
        lines.append(f"  causes: {_counts(document['causes'])}")
    lines.append(
        f"  avoidable: {document['avoidable_breaks']} (a timestamp, id or "
        "reordered tool list changed the prefix)"
    )
    findings = document["findings"]
    if findings:
        lines.append("  first breaks:")
        lines.extend(_finding_line(f) for f in findings[:SUMMARY_FINDINGS])
        hidden = pairs["broke_prefix"] - min(len(findings), SUMMARY_FINDINGS)
        if hidden:
            lines.append(f"    and {hidden} more (--json lists up to {MAX_FINDINGS})")
    return lines
