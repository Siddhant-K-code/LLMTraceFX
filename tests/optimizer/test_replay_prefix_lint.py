"""Prefix-stability lint over OTel GenAI content attributes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from llmtracefx.optimizer import cli
from llmtracefx.optimizer.replay.formats import TraceFormatError
from llmtracefx.optimizer.replay.prefix_lint import (
    EXIT_AVOIDABLE,
    EXIT_CLEAN,
    EXIT_ERROR,
    classify_change,
    lint_prefix,
)

TRACE = "0af7651916cd43dd8448eb211c80319c"
OTHER_TRACE = "1af7651916cd43dd8448eb211c80319c"
SYSTEM = "You are a coding agent. Be brief."
TOOLS = [
    {"type": "function", "name": "read_file", "parameters": {"type": "object"}},
    {"type": "function", "name": "run_tests", "parameters": {"type": "object"}},
]


def _message(role: str, text: str) -> dict[str, Any]:
    return {"role": role, "parts": [{"type": "text", "content": text}]}


def _span(
    start: int,
    messages: list[dict[str, Any]] | None,
    *,
    system: str | None = SYSTEM,
    tools: list[dict[str, Any]] | None = TOOLS,
    trace: str = TRACE,
    conversation: str | None = None,
    structured: bool = False,
) -> dict[str, Any]:
    values: dict[str, Any] = {"gen_ai.operation.name": {"stringValue": "chat"}}
    if conversation is not None:
        values["gen_ai.conversation.id"] = {"stringValue": conversation}
    if system is not None:
        values["gen_ai.system_instructions"] = {
            "stringValue": json.dumps([{"type": "text", "content": system}])
        }
    if tools is not None:
        values["gen_ai.tool.definitions"] = {"stringValue": json.dumps(tools)}
    if messages is not None:
        if structured:
            values["gen_ai.input.messages"] = {
                "arrayValue": {
                    "values": [
                        {
                            "kvlistValue": {
                                "values": [
                                    {
                                        "key": "role",
                                        "value": {"stringValue": m["role"]},
                                    },
                                    {
                                        "key": "content",
                                        "value": {
                                            "stringValue": m["parts"][0]["content"]
                                        },
                                    },
                                ]
                            }
                        }
                        for m in messages
                    ]
                }
            }
        else:
            values["gen_ai.input.messages"] = {"stringValue": json.dumps(messages)}
    return {
        "traceId": trace,
        "spanId": f"{start:016x}",
        "startTimeUnixNano": str(start),
        "endTimeUnixNano": str(start + 1),
        "attributes": [{"key": key, "value": value} for key, value in values.items()],
    }


def _lint(*argv: str) -> object:
    with pytest.raises(SystemExit) as info:
        cli.main(["replay", "lint-prefix", *argv])
    return info.value.code


def _write(tmp_path: Path, *spans: dict[str, Any]) -> Path:
    path = tmp_path / "agent.otlp.jsonl"
    batch = {"resourceSpans": [{"scopeSpans": [{"spans": list(spans)}]}]}
    path.write_text(json.dumps(batch) + "\n", encoding="utf-8")
    return path


def _turns(*texts: str) -> list[list[dict[str, Any]]]:
    """Each turn's input: the history so far plus one more user message."""
    history: list[dict[str, Any]] = []
    turns = []
    for text in texts:
        history = [*history, _message("user", text)]
        turns.append(history)
        history = [*history, _message("assistant", f"answer to {text}")]
    return turns


@pytest.mark.parametrize(
    ("before", "after", "cause"),
    [
        ("Now: 2026-05-01T10:00:00Z. Go", "Now: 2026-05-01T10:00:07Z. Go", "timestamp"),
        ("time 9:59 ok", "time 10:00 ok", "timestamp"),
        ("ts=1767225600123;", "ts=1767225600999;", "timestamp"),
        (
            "req 123e4567-e89b-12d3-a456-426614174000",
            "req 9f1c2b3a-0d4e-4f5a-8b6c-7d8e9f0a1b2c",
            "uuid",
        ),
        ("trace deadbeef0042cafe", "trace 0123456789abcdef", "hex_id"),
        ("token k3J9xQ2mZ8pL4wR7", "token q7W2zR5tY8uP3sN6", "random_id"),
        ("key z9Y8x7W6v5U4t3S2", "key a1B2c3D4e5F6g7H8", "random_id"),
        ("call get_weather_v2 now", "call get_weather_v3 now", "other"),
        ("Be brief.", "Be thorough.", "other"),
    ],
)
def test_classify_change(before: str, after: str, cause: str) -> None:
    assert classify_change(before, after) == cause


def test_stable_agent_loop_keeps_its_prefix(tmp_path: Path) -> None:
    turns = _turns("fix the bug", "run tests", "commit")
    # A retry from an earlier point is a prefix of the previous prompt.
    path = _write(
        tmp_path,
        *(_span(1000 * (i + 1), messages) for i, messages in enumerate(turns)),
        _span(5000, turns[1]),
    )
    document = lint_prefix(path)
    assert document["sessions"] == 1
    assert document["turn_pairs"] == {
        "checked": 3,
        "kept_prefix": 3,
        "broke_prefix": 0,
        "unchecked_without_input_messages": 0,
    }
    assert document["breaks"] == {}
    assert document["avoidable_breaks"] == 0


def test_volatile_system_prompt_and_reordered_tools_are_avoidable(
    tmp_path: Path,
) -> None:
    turns = _turns("a", "b", "c", "d")
    path = _write(
        tmp_path,
        _span(1000, turns[0], system=f"{SYSTEM} Time: 2026-05-01 10:00:00"),
        _span(2000, turns[1], system=f"{SYSTEM} Time: 2026-05-01 10:00:09"),
        _span(3000, turns[2], system=f"{SYSTEM} Time: 2026-05-01 10:00:09"),
        _span(
            4000,
            turns[3],
            system=f"{SYSTEM} Time: 2026-05-01 10:00:09",
            tools=list(reversed(TOOLS)),
        ),
    )
    document = lint_prefix(path)
    assert document["breaks"] == {"system_changed": 1, "tools_reordered": 1}
    assert document["causes"] == {"timestamp": 1}
    assert document["avoidable_breaks"] == 2
    assert [f["turn"] for f in document["findings"]] == [1, 3]
    assert document["findings"][1]["tool_index"] == 0
    assert document["findings"][0]["where"].startswith("agent.otlp.jsonl:1: ")


def test_message_changes_are_located_by_index_and_role(tmp_path: Path) -> None:
    first = [_message("user", "hi"), _message("assistant", "hello")]
    path = _write(
        tmp_path,
        _span(
            1000, [*first, _message("user", "job 123e4567-e89b-12d3-a456-426614174000")]
        ),
        _span(
            2000, [*first, _message("user", "job 9f1c2b3a-0d4e-4f5a-8b6c-7d8e9f0a1b2c")]
        ),
        # Compaction: the oldest messages are dropped.
        _span(3000, first[1:]),
        _span(4000, [_message("user", "summary"), *first[1:]]),
    )
    document = lint_prefix(path)
    assert [
        (f["kind"], f.get("cause"), f["message_index"], f["role"])
        for f in document["findings"]
    ] == [
        ("message_changed", "uuid", 2, "user"),
        ("messages_dropped", None, 0, "user"),
        ("message_inserted", None, 0, "user"),
    ]
    assert document["avoidable_breaks"] == 1


def test_sessions_follow_conversation_id_then_trace_id(tmp_path: Path) -> None:
    turns = _turns("a", "b")
    path = _write(
        tmp_path,
        # Two subagents share a trace but not a conversation, interleaved.
        _span(1000, turns[0], conversation="parent"),
        _span(1500, turns[0], conversation="child", system="You are a reviewer."),
        _span(2000, turns[1], conversation="parent"),
        _span(2500, turns[1], conversation="child", system="You are a reviewer."),
        _span(3000, turns[0], trace=OTHER_TRACE),
    )
    document = lint_prefix(path)
    assert document["sessions"] == 3
    assert document["sessions_keyed_by"] == {
        "gen_ai.conversation.id": 2,
        "traceId": 1,
    }
    assert document["turn_pairs"]["checked"] == 2
    assert document["breaks"] == {}


def test_parts_missing_on_one_call_are_not_compared(tmp_path: Path) -> None:
    turns = _turns("a", "b", "c")
    path = _write(
        tmp_path,
        _span(1000, turns[0]),
        _span(2000, turns[1], system=None, tools=None),
        _span(3000, None),
    )
    document = lint_prefix(path)
    assert document["calls_with_input_messages"] == 2
    assert document["turn_pairs"]["checked"] == 1
    assert document["turn_pairs"]["kept_prefix"] == 1
    assert document["turn_pairs"]["unchecked_without_input_messages"] == 1


def test_structured_attribute_values_are_read(tmp_path: Path) -> None:
    turns = _turns("a", "b")
    path = _write(
        tmp_path,
        _span(1000, turns[0], structured=True),
        _span(2000, turns[1], structured=True),
    )
    document = lint_prefix(path)
    assert document["turn_pairs"]["kept_prefix"] == 1


def test_report_holds_no_content_or_ids(tmp_path: Path) -> None:
    secret = "SECRET-PROMPT-TEXT"
    path = _write(
        tmp_path,
        _span(1000, [_message("user", f"{secret} 10:00")], conversation="conv-SECRET"),
        _span(2000, [_message("user", f"{secret} 10:01")], conversation="conv-SECRET"),
    )
    text = json.dumps(lint_prefix(path))
    assert "SECRET" not in text
    assert TRACE not in text


def test_cli_exit_codes_and_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    turns = _turns("a", "b")
    clean = _write(tmp_path, _span(1000, turns[0]), _span(2000, turns[1]))
    assert _lint(str(clean), "--format", "otel-genai") == EXIT_CLEAN
    assert "1 checked, 1 kept the prefix" in capsys.readouterr().out

    noisy = _write(
        tmp_path,
        _span(1000, turns[0], system="Now 2026-05-01 10:00"),
        _span(2000, turns[1], system="Now 2026-05-01 10:05"),
    )
    assert _lint(str(noisy), "--format", "otel-genai") == EXIT_AVOIDABLE
    out = capsys.readouterr().out
    assert "prefix breaks: 1 system_changed" in out
    assert "session 0 turn 1: system_changed, timestamp" in out
    assert "10:05" not in out

    bare = _write(tmp_path, _span(1000, None), _span(2000, None))
    assert _lint(str(bare), "--format", "otel-genai", "--json") == EXIT_ERROR
    assert json.loads(capsys.readouterr().out)["turn_pairs"]["checked"] == 0


def test_refuses_traces_without_content_formats(tmp_path: Path) -> None:
    path = _write(tmp_path, _span(1000, None))
    with pytest.raises(TraceFormatError, match="no prompt content"):
        lint_prefix(path, "mooncake")
    empty = tmp_path / "empty.jsonl"
    empty.write_text(json.dumps({"resourceSpans": []}) + "\n", encoding="utf-8")
    with pytest.raises(TraceFormatError, match="no chat, text_completion"):
        lint_prefix(empty)


def test_odd_message_shapes_are_compared_not_refused(tmp_path: Path) -> None:
    odd: list[Any] = [{"role": ["user"], "content": "x"}, "bare", 7]
    path = _write(tmp_path, _span(1000, odd), _span(2000, [*odd, "next"]))
    document = lint_prefix(path)
    assert document["turn_pairs"]["kept_prefix"] == 1
