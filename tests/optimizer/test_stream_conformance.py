"""The SSE stream conformance corpus and the rules it exercises.

``fixtures/conformance/streams/streams.json`` lists recorded-shape streams
from OpenAI-compatible servers, how to cut each into network reads, and
what a conforming harness must make of it. Another harness can run the
same corpus: feed each ``.sse`` file in the stated reads and compare.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from llmtracefx.optimizer.collectors.openai_api import (
    APICollectionConfig,
    HTTPRequest,
    stream_chat_completion,
)
from llmtracefx.optimizer.collectors.stream_conformance import (
    BUFFERED_STREAM,
    REASONING_IN_CONTENT,
    STREAM_RULES,
    TOOL_CALL_IN_CONTENT,
    evaluate_stream,
    stream_conformance_from_dict,
)

CORPUS = Path(__file__).parent / "fixtures" / "conformance" / "streams"
MANIFEST = json.loads((CORPUS / "streams.json").read_text(encoding="utf-8"))
CASES = MANIFEST["cases"]
API_KEY_ENV = "STREAM_CORPUS_KEY"
ENVIRON = {API_KEY_ENV: "stream-corpus-key-not-a-credential"}
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
_EVENT_END = re.compile(rb"\r\n\r\n|\n\n|\r\r")


class _Clock:
    def __init__(self) -> None:
        self._now = 0.0

    def __call__(self) -> float:
        self._now += 0.001
        return self._now


class _Response:
    def __init__(self, reads: list[bytes]) -> None:
        self._reads = reads

    @property
    def status_code(self) -> int:
        return 200

    @property
    def headers(self) -> Mapping[str, str]:
        return {}

    def iter_bytes(self) -> Iterator[bytes]:
        yield from self._reads

    def close(self) -> None:
        return None


class _Transport:
    def __init__(self, reads: list[bytes]) -> None:
        self._reads = reads

    def open_stream(self, request: HTTPRequest) -> _Response:
        return _Response(self._reads)


def split_reads(raw: bytes, chunking: str) -> list[bytes]:
    """Cut a stream into network reads as the manifest describes.

    ``events`` is one read per SSE event, ``events:N`` N events per read,
    ``bytes:N`` fixed N-byte reads and ``whole`` the body in one read.
    """
    if chunking == "whole":
        return [raw]
    kind, _, size = chunking.partition(":")
    if kind == "bytes":
        step = int(size)
        return [raw[index : index + step] for index in range(0, len(raw), step)]
    if kind != "events":
        raise ValueError(f"unknown chunking {chunking!r}")
    events: list[bytes] = []
    start = 0
    for match in _EVENT_END.finditer(raw):
        events.append(raw[start : match.end()])
        start = match.end()
    if start < len(raw):
        events.append(raw[start:])
    per_read = int(size) if size else 1
    return [
        b"".join(events[index : index + per_read])
        for index in range(0, len(events), per_read)
    ]


def _config(tmp_path: Path, *, tools: bool) -> APICollectionConfig:
    return APICollectionConfig(
        run_id="stream-corpus",
        provider="local-test-server",
        endpoint="http://127.0.0.1:8000/v1/chat/completions",
        model_id="corpus-model",
        prompt="Explain a stack in one sentence.",
        output_dir=tmp_path / "unused",
        command_argv=("llmtracefx-optimizer", "collect-api"),
        credential_env_var=API_KEY_ENV,
        tools=(WEATHER_TOOL,) if tools else None,
    )


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_stream_corpus_case(case: dict[str, Any], tmp_path: Path) -> None:
    raw = (CORPUS / case["stream"]).read_bytes()
    reads = split_reads(raw, case.get("chunking", "events"))
    result = stream_chat_completion(
        _config(tmp_path, tools=case.get("tools", False)),
        transport=_Transport(reads),
        environ=ENVIRON,
        clock=_Clock(),
    )
    expect = case["expect"]
    evidence = result.evidence

    assert evidence.success is expect["success"], evidence.failure
    if "content" in expect:
        assert result.response_text == expect["content"]
    assert evidence.statistics.content_delta_count == expect["content_deltas"]
    if "reasoning_deltas" in expect:
        assert evidence.statistics.reasoning_delta_count == expect["reasoning_deltas"]
    if "tool_calls" in expect:
        assert [[call.name, call.arguments] for call in result.tool_calls] == expect[
            "tool_calls"
        ]

    conformance = evidence.stream_conformance
    assert conformance is not None
    assert list(conformance.rules_checked) == expect["checked"]
    assert list(conformance.tripped) == expect["trips"]
    persisted = evidence.to_dict()["stream_conformance"]
    assert persisted["status"] == (
        "inconclusive"
        if expect["trips"]
        else ("pass" if expect["checked"] else "not_checked")
    )
    assert stream_conformance_from_dict(persisted) == conformance


def test_every_rule_both_trips_and_passes_somewhere_in_the_corpus() -> None:
    assert MANIFEST["rules"] == list(STREAM_RULES)
    for rule in STREAM_RULES:
        assert any(rule in case["expect"]["trips"] for case in CASES), rule
        assert any(
            rule in case["expect"]["checked"] and rule not in case["expect"]["trips"]
            for case in CASES
        ), rule


def test_every_stream_file_is_in_the_manifest() -> None:
    listed = {case["stream"] for case in CASES}
    assert listed == {path.name for path in CORPUS.glob("*.sse")}


def test_findings_never_quote_the_answer_text() -> None:
    secret = "sk-corpus-SECRET-0123456789"
    conformance = evaluate_stream(
        content=f"<think>{secret}</think><tool_call>{secret}</tool_call>",
        generated_events=40,
        generated_reads=1,
        tools_offered=True,
        structured_tool_calls=0,
    )
    assert conformance.tripped == (
        REASONING_IN_CONTENT,
        BUFFERED_STREAM,
        TOOL_CALL_IN_CONTENT,
    )
    assert secret not in json.dumps(conformance.to_dict())


def test_structured_calls_clear_a_tool_marker_in_the_text() -> None:
    conformance = evaluate_stream(
        content="calling <tool_call> now",
        generated_events=3,
        generated_reads=3,
        tools_offered=True,
        structured_tool_calls=1,
    )
    assert conformance.rules_checked == (REASONING_IN_CONTENT, TOOL_CALL_IN_CONTENT)
    assert conformance.findings == ()


@pytest.mark.parametrize(
    "block",
    [
        [],
        {"rules_checked": "buffered-stream"},
        {"rules_checked": [], "findings": {}},
        {"rules_checked": [], "findings": [{"rule": "buffered-stream"}]},
    ],
)
def test_a_malformed_persisted_block_is_refused(block: Any) -> None:
    with pytest.raises(ValueError):
        stream_conformance_from_dict(block)
