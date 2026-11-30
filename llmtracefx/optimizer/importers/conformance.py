"""Conformance rules: structural checks across a whole imported run.

The importers refuse a malformed value field by field. These rules look at
the whole run for evidence that the source tool measured something other
than what its file states, even though every field is well formed. A rule
that trips does not refuse the import: the artifact is written with a
``conformance`` section that names the rule, the run is ``inconclusive``,
and the perf gate leaves it out.

Each check returns ``None`` when the rule does not apply to the run (the
tool, layout or file does not state what it needs), an empty list when it
passes, and one message per problem when it trips. Rule ids are stable; the
corpus under ``tests/optimizer/fixtures/conformance`` holds a case for each.
Only the standard library is imported here.
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from .artifact import (
    AIPERF_RECORDS_TOOL,
    AIPERF_TOOL,
    GUIDELLM_TOOL,
    SGLANG_BENCH_TOOL,
    TRTLLM_BENCH_TOOL,
    VLLM_BENCH_TOOL,
    ConformanceFinding,
    ImportedBenchmark,
    ImportedConformance,
)

REQUEST_COUNT_MISMATCH = "request-count-mismatch"
FIRST_TOKEN_AFTER_END = "first-token-after-end"
WARMUP_PROMPT_REUSE = "warmup-prompt-reuse"
TIMESTAMPS_OUT_OF_ORDER = "timestamps-out-of-order"


@dataclass(frozen=True)
class Rule:
    id: str
    title: str
    tools: tuple[str, ...]
    reference: str | None = None
    """An upstream report of the failure the rule catches."""


RULES: dict[str, Rule] = {
    rule.id: rule
    for rule in (
        Rule(
            REQUEST_COUNT_MISMATCH,
            "Completed, failed and incomplete requests add up to the request "
            "count the run declares.",
            (VLLM_BENCH_TOOL, AIPERF_TOOL, AIPERF_RECORDS_TOOL, GUIDELLM_TOOL),
            "kubernetes-sigs/inference-perf#913",
        ),
        Rule(
            FIRST_TOKEN_AFTER_END,
            "No request's first token arrives after the request ends.",
            (
                VLLM_BENCH_TOOL,
                AIPERF_TOOL,
                AIPERF_RECORDS_TOOL,
                GUIDELLM_TOOL,
                SGLANG_BENCH_TOOL,
                TRTLLM_BENCH_TOOL,
            ),
        ),
        Rule(
            WARMUP_PROMPT_REUSE,
            "Profiling requests do not re-send a warmup conversation.",
            (AIPERF_RECORDS_TOOL,),
            "ai-dynamo/aiperf#1656",
        ),
        Rule(
            TIMESTAMPS_OUT_OF_ORDER,
            "Each request's server acknowledgement falls between its start " "and end.",
            (AIPERF_RECORDS_TOOL,),
        ),
    )
}

Outcome = list[str] | None
# Slack for values a tool rounded before writing them: 0.1% plus 1 ms.
_RELATIVE_SLACK = 1.001
_ABSOLUTE_SLACK_MS = 1.0
_MS = {"ms": 1.0, "s": 1000.0}
# Legacy AIPerf dataset loaders that never replay on a file's own schedule.
# Trace loaders keep being added, so anything else is treated as a trace.
_AIPERF_UNTIMED_DATASETS = frozenset({None, "single_turn", "multi_turn", "random_pool"})
_LOCATION_STAT = re.compile(
    r"(mean|avg|average|median|min|minimum|max|maximum|p\d+(\.\d+)?)"
)


def first_token_after_end(ttft_ms: float, latency_ms: float) -> bool:
    return ttft_ms > latency_ms * _RELATIVE_SLACK + _ABSOLUTE_SLACK_MS


def _whole(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _guidellm_declared(load: Mapping[str, object]) -> int | None:
    constraints = [key for key in load if key.startswith("constraint.")]
    if constraints != ["constraint.max_requests"]:
        return None
    for phase in ("warmup", "cooldown"):
        for part in ("value", "percent"):
            if load.get(f"{phase}.{part}") not in (None, 0, 0.0):
                return None
    raw = load["constraint.max_requests"]
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return None
        args = parsed.get("args") if isinstance(parsed, dict) else None
        raw = args.get("count") if isinstance(args, dict) else None
    return _whole(raw)


def _declared_requests(item: ImportedBenchmark) -> tuple[int, str, bool] | None:
    """Return the declared count, its load key, and whether the run must reach it.

    vLLM's num_prompts and GuideLLM's max_requests are caps: a dataset shorter
    than the cap ends the run early (vLLM with --no-oversample or a timed
    trace), and neither file says so. Only a total above a cap is checked.
    """
    load = item.load
    tool = item.source.tool
    exact = True
    if tool == VLLM_BENCH_TOOL:
        key, exact = "num_prompts", False
    elif tool in (AIPERF_TOOL, AIPERF_RECORDS_TOOL):
        # A duration or session limit stops the run before the count does.
        if load.get("layout") == "phases":
            key = "requests"
            if load.get("type") == "fixed_schedule" or any(
                load.get(other) is not None for other in ("duration", "sessions")
            ):
                return None
        elif load.get("layout") == "loadgen":
            key = "request_count"
            if (
                load.get("benchmark_duration") is not None
                or load.get("timing_mode") == "fixed_schedule"
                or load.get("custom_dataset_type") not in _AIPERF_UNTIMED_DATASETS
            ):
                return None
        else:
            return None
    elif tool == GUIDELLM_TOOL:
        declared = _guidellm_declared(load)
        if declared is None:
            return None
        return declared, "constraint.max_requests", False
    else:
        return None
    declared = _whole(load.get(key))
    return None if declared is None else (declared, key, exact)


def check_request_count(item: ImportedBenchmark) -> Outcome:
    declared = _declared_requests(item)
    parts = {
        name: item.totals[f"{name}_requests"].value
        for name in ("completed", "failed", "incomplete")
        if f"{name}_requests" in item.totals
    }
    if declared is None or "completed" not in parts or "failed" not in parts:
        return None
    count, key, exact = declared
    sent = sum(parts.values())
    if sent == count or (sent < count and not exact):
        return []
    stated = ", ".join(f"{name} {value:g}" for name, value in parts.items())
    gap = (
        f"{count - sent:g} request(s) are missing from the results"
        if sent < count
        else f"{sent - count:g} more than declared, so the file may mix runs"
    )
    return [
        f"load.{key} declares {count} requests but the file accounts for "
        f"{sent:g} ({stated}); {gap}"
    ]


# TTFT metric, end-to-end latency metric, and whether both cover the same
# requests. When TTFT may cover fewer requests than latency (requests that
# produced no token), only the maximums are comparable.
_LATENCY_PAIRS = {
    VLLM_BENCH_TOOL: ("ttft_ms", "e2el_ms", True),
    SGLANG_BENCH_TOOL: ("ttft_ms", "e2e_latency_ms", True),
    TRTLLM_BENCH_TOOL: ("ttft_ms", "request_latency_ms", True),
    GUIDELLM_TOOL: ("time_to_first_token_ms", "request_latency", False),
    AIPERF_TOOL: ("time_to_first_token", "request_latency", False),
}


def check_first_token(item: ImportedBenchmark) -> Outcome:
    pair = _LATENCY_PAIRS.get(item.source.tool)
    if pair is None:
        return None
    ttft_name, latency_name, same_requests = pair
    ttft, latency = item.metrics.get(ttft_name), item.metrics.get(latency_name)
    if ttft is None or latency is None:
        return None
    if ttft.unit not in _MS or latency.unit not in _MS:
        return None
    compared = [
        stat
        for stat in ttft.stats
        if stat in latency.stats
        and _LOCATION_STAT.fullmatch(stat)
        and (same_requests or stat in ("max", "maximum"))
    ]
    if not compared:
        return None
    late = []
    for stat in compared:
        first = ttft.stats[stat].value * _MS[ttft.unit]
        end = latency.stats[stat].value * _MS[latency.unit]
        if first_token_after_end(first, end):
            late.append(
                f"{ttft_name}.{stat} {first:g} ms > {latency_name}.{stat} {end:g} ms"
            )
    if not late:
        return []
    return [
        "the first token arrives after the request ends: "
        + "; ".join(late[:3])
        + (f" (and {len(late) - 3} more)" if len(late) > 3 else "")
        + ". The tool's clocks or its TTFT accounting are wrong for this run"
    ]


_CHECKS: dict[str, Callable[[ImportedBenchmark], Outcome]] = {
    REQUEST_COUNT_MISMATCH: check_request_count,
    FIRST_TOKEN_AFTER_END: check_first_token,
}


def evaluate(
    item: ImportedBenchmark, extra: Mapping[str, Outcome] | None = None
) -> ImportedConformance:
    """Run every rule that applies; ``extra`` holds outcomes an importer
    computed from data the artifact does not keep (per-request records)."""
    outcomes = {rule: check(item) for rule, check in _CHECKS.items()}
    outcomes.update(extra or {})
    checked = tuple(rule for rule in RULES if outcomes.get(rule) is not None)
    return ImportedConformance(
        rules_checked=checked,
        findings=tuple(
            ConformanceFinding(rule, message)
            for rule in checked
            for message in outcomes[rule] or ()
        ),
    )


def with_conformance(
    item: ImportedBenchmark, extra: Mapping[str, Outcome] | None = None
) -> ImportedBenchmark:
    return dataclasses.replace(item, conformance=evaluate(item, extra))
