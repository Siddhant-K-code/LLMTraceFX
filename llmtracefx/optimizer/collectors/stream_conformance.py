"""Conformance rules for one OpenAI-compatible stream.

A stream can parse cleanly and still not measure what its numbers claim.
A server without a reasoning parser returns the model's reasoning as
answer text, so the first content token is the first reasoning token. A
proxy that buffers the response releases every delta at once, so the
first-token time is when the buffer flushed, not when the model produced
anything. Neither is visible in the stream's grammar, so the SSE decoder
accepts both.

Each rule has a stable ID. A tripped rule marks the stream inconclusive
and is recorded in ``api_evidence.json``; ``compare`` leaves a run's
time-to-first-token out when a timing rule tripped on it. Messages use
this program's vocabulary only and never quote the answer text, which
can echo a credential.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

REASONING_IN_CONTENT = "reasoning-in-content"
BUFFERED_STREAM = "buffered-stream"
TOOL_CALL_IN_CONTENT = "tool-call-in-content"

STREAM_RULES = (REASONING_IN_CONTENT, BUFFERED_STREAM, TOOL_CALL_IN_CONTENT)

#: Rules that make the stream's client-side timing unusable.
TIMING_RULES = frozenset({REASONING_IN_CONTENT, BUFFERED_STREAM})

STATUS_PASS = "pass"
STATUS_INCONCLUSIVE = "inconclusive"
STATUS_NOT_CHECKED = "not_checked"

#: Below this many generated deltas a stream is too short to call buffered.
BUFFERED_MIN_GENERATED_EVENTS = 16
#: Mean generated deltas per network read at or above which it is buffered.
#: An unbuffered server writes one delta per HTTP chunk and the transport
#: returns at most one chunk per read, so a healthy stream averages close
#: to one. A buffering proxy re-chunks into 4-8 KiB blocks of 20 or more.
BUFFERED_MIN_EVENTS_PER_READ = 8.0

_EMPTY_THINK_BLOCK = re.compile(r"<think>\s*</think>")
_HARMONY_PREFIXES = ("<|channel|>", "<|start|>")
# Harmony with special tokens skipped: "analysis...assistantfinal...".
_HARMONY_SKIPPED = re.compile(r"analysis.*?assistantfinal", re.DOTALL)

_TOOL_CALL_MARKERS = (
    ("<tool_call>", "Hermes"),
    ("<|tool_call|>", "Granite/Phi"),
    ("[TOOL_CALLS]", "Mistral"),
    ("<|python_tag|>", "Llama 3"),
    ("<\uff5ctool\u2581calls\u2581begin\uff5c>", "DeepSeek"),
)


@dataclass(frozen=True)
class StreamFinding:
    rule: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"rule": self.rule, "message": self.message}


@dataclass(frozen=True)
class StreamConformance:
    """The stream rules that could be evaluated, and the ones that tripped."""

    rules_checked: tuple[str, ...] = ()
    findings: tuple[StreamFinding, ...] = ()

    @property
    def status(self) -> str:
        if self.findings:
            return STATUS_INCONCLUSIVE
        return STATUS_PASS if self.rules_checked else STATUS_NOT_CHECKED

    @property
    def tripped(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(finding.rule for finding in self.findings))

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "rules_checked": list(self.rules_checked),
            "findings": [finding.to_dict() for finding in self.findings],
        }


def evaluate_stream(
    *,
    content: str,
    generated_events: int,
    generated_reads: int,
    tools_offered: bool,
    structured_tool_calls: int,
) -> StreamConformance:
    """Check one stream.

    ``content`` is the raw joined ``delta.content`` text. It is read here
    and never copied into a finding. ``generated_events`` counts deltas
    that carried content, reasoning or tool-call text, and
    ``generated_reads`` the network reads that delivered at least one.
    """
    checked: list[str] = []
    findings: list[StreamFinding] = []

    if content:
        checked.append(REASONING_IN_CONTENT)
        form = _reasoning_markup(content)
        if form is not None:
            findings.append(
                StreamFinding(
                    REASONING_IN_CONTENT,
                    f"the answer text carries {form}, so the server returned "
                    "the model's reasoning as content rather than in a "
                    "separate reasoning field. The first content token, the "
                    "answer text and any output count derived from it include "
                    "the reasoning. Enable the server's reasoning parser (for "
                    "vLLM, --reasoning-parser) and collect again",
                )
            )

    if generated_events >= BUFFERED_MIN_GENERATED_EVENTS and generated_reads > 0:
        checked.append(BUFFERED_STREAM)
        per_read = generated_events / generated_reads
        if per_read >= BUFFERED_MIN_EVENTS_PER_READ:
            findings.append(
                StreamFinding(
                    BUFFERED_STREAM,
                    f"{generated_events} generated deltas arrived in "
                    f"{generated_reads} network reads ({per_read:.1f} per "
                    "read), so the stream was held back and released in "
                    "bulk: a proxy buffered the response (nginx "
                    "proxy_buffering), the server batched its writes, or this "
                    "client fell behind. The first-token time and the gaps "
                    "between tokens measure delivery, not generation",
                )
            )

    if tools_offered and content:
        checked.append(TOOL_CALL_IN_CONTENT)
        family = _tool_call_markup(content)
        if family is not None and structured_tool_calls == 0:
            findings.append(
                StreamFinding(
                    TOOL_CALL_IN_CONTENT,
                    f"tools were offered and the answer text carries a {family} "
                    "tool-call marker, but no structured tool_calls arrived, "
                    "so the server returned the call as text. Its tool-call "
                    "parser is off or does not match the model (for vLLM, "
                    "--enable-auto-tool-choice with the model's "
                    "--tool-call-parser); tool-call grading sees no call",
                )
            )

    return StreamConformance(rules_checked=tuple(checked), findings=tuple(findings))


def _reasoning_markup(content: str) -> str | None:
    text = _EMPTY_THINK_BLOCK.sub("", content).lstrip()
    if text.startswith("<think>"):
        return "<think> reasoning tags"
    # Templates that prefill "<think>" in the prompt (DeepSeek-R1-0528,
    # Qwen3) leave only the closing tag in the output. A closing tag ahead
    # of any opening one is that shape; an answer that merely discusses the
    # tags opens one first.
    close = text.find("</think>")
    if close >= 0 and "<think>" not in text[:close]:
        return "a closing </think> reasoning tag"
    if text.startswith(_HARMONY_PREFIXES):
        return "harmony channel markup"
    if _HARMONY_SKIPPED.match(text):
        return "harmony channel names with the special tokens stripped"
    return None


def _tool_call_markup(content: str) -> str | None:
    for marker, family in _TOOL_CALL_MARKERS:
        if marker in content:
            return family
    return None


def stream_conformance_from_dict(data: Any) -> StreamConformance | None:
    """Read a persisted block back, or ``None`` when it is absent.

    Raises ``ValueError`` on a malformed block. Unknown rule IDs are kept:
    a newer collector can add rules this reader does not know.
    """
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("stream_conformance must be an object")
    checked = data.get("rules_checked", [])
    if not isinstance(checked, list) or not all(
        isinstance(rule, str) for rule in checked
    ):
        raise ValueError("stream_conformance.rules_checked must be a list of strings")
    raw_findings = data.get("findings", [])
    if not isinstance(raw_findings, list):
        raise ValueError("stream_conformance.findings must be a list")
    findings: list[StreamFinding] = []
    for index, raw in enumerate(raw_findings):
        if not isinstance(raw, dict):
            raise ValueError(f"stream_conformance.findings[{index}] must be an object")
        rule = raw.get("rule")
        message = raw.get("message")
        if not isinstance(rule, str) or not isinstance(message, str):
            raise ValueError(
                f"stream_conformance.findings[{index}] must have string "
                "'rule' and 'message'"
            )
        findings.append(StreamFinding(rule, message))
    return StreamConformance(rules_checked=tuple(checked), findings=tuple(findings))
