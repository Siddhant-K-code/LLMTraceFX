"""Import the request spans an inference engine wrote to its own OTLP trace.

The input is OTLP/JSON trace data as the OpenTelemetry Collector file
exporter writes it: one ``TracesData`` object per line, or a single object.
Each engine has its own span layout, so each is mapped from one layout
checked against a pinned upstream commit:

``vllm-otlp``
    vLLM writes one ``llm_request`` span per finished sequence, with
    instrumentation scope ``vllm.tracing.otel`` and per-request durations in
    seconds as ``gen_ai.latency.*`` attributes. Checked against
    vllm-project/vllm@1ae1b64 (v0.34.0): ``do_tracing`` in
    ``vllm/v1/engine/output_processor.py`` (L944 to L1004), the attribute
    names in ``vllm/tracing/utils.py`` (L15 to L44), the scope in
    ``vllm/tracing/otel.py`` (L180 to L210) and the timestamps in
    ``vllm/v1/metrics/stats.py`` (L271 to L280, L523 to L630).

The engine timed every value, so the per-request values are
``measured_native``. A span that is not the engine's request span is
ignored. A request whose timing is missing, not a number, negative, or a
value the engine also writes when it recorded nothing is left out of that
metric and counted in ``unresolved``; nothing is filled in.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from ._distribution import nearest_rank_metric
from .artifact import (
    DERIVED,
    MEASURED_NATIVE,
    METRIC_DIRECTIONS,
    VLLM_OTLP_TOOL,
    BenchmarkImportError,
    ImportedBenchmark,
    ImportedMetric,
    ImportedSource,
    ImportedTotal,
    parse_json_document,
)

_INTEGER = re.compile(r"-?[0-9]+")
_NON_FINITE = frozenset({"NaN", "Infinity", "-Infinity"})
_MALFORMED = object()
"""An attribute value that is not a scalar OTLP AnyValue."""

Timing = float | str
"""A per-request value in ms, or the reason it is unresolved."""


@dataclass(frozen=True)
class EngineLayout:
    """How one engine writes its per-request spans."""

    tool: str
    engine: str
    pin: str
    span_name: str
    scope_name: str
    timings: Callable[[Mapping[str, Any]], dict[str, Timing]]
    source_keys: Mapping[str, str]
    """Metric -> the span attribute it is read from."""
    common_notes: tuple[str, ...]
    notes: Mapping[str, tuple[str, ...]]
    input_tokens: str
    output_tokens: str
    failed_unresolved: str
    """Why the layout cannot tell which requests failed."""
    model_unresolved: str
    """Why the layout does not name the model."""
    request_id: str | None = None
    """The attribute that names the client request, when the layout has one."""


def looks_like_otlp_traces(text: str) -> bool:
    head = text.lstrip()[:4096]
    return head.startswith("{") and '"resourceSpans"' in head


def _documents(text: str) -> list[tuple[str, Any]]:
    try:
        return [("the file", parse_json_document(text, "the file"))]
    except BenchmarkImportError:
        pass
    documents = []
    for number, line in enumerate(text.splitlines(), 1):
        if line.strip():
            where = f"line {number}"
            documents.append((where, parse_json_document(line, where)))
    if not documents:
        raise BenchmarkImportError("holds no OTLP trace data")
    return documents


def _object(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise BenchmarkImportError(f"{where} must be a JSON object")
    return value


def _list(container: dict[str, Any], key: str, where: str) -> list[Any]:
    value = container.get(key, [])
    if not isinstance(value, list):
        raise BenchmarkImportError(f"{where}.{key} must be a list")
    return value


def _spans(
    documents: list[tuple[str, Any]],
) -> Iterator[tuple[str, str | None, dict[str, Any]]]:
    """Yield (where, instrumentation scope name, span) for every span."""
    for where, document in documents:
        if not isinstance(document, dict) or not isinstance(
            document.get("resourceSpans"), list
        ):
            raise BenchmarkImportError(
                f"{where} is not OTLP/JSON trace data (no resourceSpans list)"
            )
        for i, resource_spans in enumerate(document["resourceSpans"]):
            resource_where = f"{where}: resourceSpans[{i}]"
            resource_spans = _object(resource_spans, resource_where)
            for j, scope_spans in enumerate(
                _list(resource_spans, "scopeSpans", resource_where)
            ):
                scope_where = f"{resource_where}.scopeSpans[{j}]"
                scope_spans = _object(scope_spans, scope_where)
                scope = _object(scope_spans.get("scope", {}), f"{scope_where}.scope")
                name = scope.get("name")
                scope_name = name if isinstance(name, str) else None
                for k, span in enumerate(_list(scope_spans, "spans", scope_where)):
                    span_where = f"{scope_where}.spans[{k}]"
                    yield span_where, scope_name, _object(span, span_where)


def _any_value(raw: Any) -> Any:
    if not isinstance(raw, dict) or len(raw) != 1:
        return _MALFORMED
    ((kind, value),) = raw.items()
    if kind == "stringValue" and isinstance(value, str):
        return value
    if kind == "boolValue" and isinstance(value, bool):
        return value
    if kind == "intValue" and not isinstance(value, bool):
        if isinstance(value, int):
            return value
        if isinstance(value, str) and _INTEGER.fullmatch(value):
            return int(value)
    if kind == "doubleValue" and not isinstance(value, bool):
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str) and value in _NON_FINITE:
            return float(value.replace("Infinity", "inf"))
    return _MALFORMED


def _attributes(raw: Any, where: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, list):
        raise BenchmarkImportError(f"{where}.attributes must be a list")
    attributes: dict[str, Any] = {}
    for item in raw:
        key = item.get("key") if isinstance(item, dict) else None
        if not isinstance(key, str) or not key:
            raise BenchmarkImportError(f"{where}: an attribute needs a string key")
        if key in attributes:
            raise BenchmarkImportError(f"{where}: attribute {key!r} is repeated")
        attributes[key] = _any_value(item.get("value"))
    return attributes


def seconds_as_ms(attributes: Mapping[str, Any], key: str) -> Timing:
    """A non-negative duration in seconds as ms, or why it is unresolved."""
    if key not in attributes:
        return f"{key} is missing"
    value = attributes[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{key} is not a number"
    if not math.isfinite(value):
        return f"{key} is not finite"
    if value < 0:
        return f"{key} is negative"
    return float(value) * 1000.0


def _token_count(attributes: Mapping[str, Any], key: str) -> int | str:
    if key not in attributes:
        return f"{key} is missing"
    value = attributes[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return f"{key} is not a count"
    return value


def _left_out(reasons: Counter[str], total: int) -> str:
    detail = "; ".join(
        f"{reason} ({count})" for reason, count in sorted(reasons.items())
    )
    return f"left out {sum(reasons.values())} of {total} request spans: {detail}"


def import_engine_otlp(
    text: str,
    *,
    layout: EngineLayout,
    sha256: str,
    filename: str,
    model: str | None,
    importer_version: str | None,
) -> ImportedBenchmark:
    """Map the engine request spans in OTLP/JSON ``text`` with ``layout``."""
    requests: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    ignored = 0
    other_scopes: Counter[str] = Counter()
    for where, scope, span in _spans(_documents(text)):
        if span.get("name") != layout.span_name or scope != layout.scope_name:
            ignored += 1
            if span.get("name") == layout.span_name:
                other_scopes[repr(scope)] += 1
            continue
        trace_id, span_id = span.get("traceId"), span.get("spanId")
        if (
            isinstance(trace_id, str)
            and trace_id
            and isinstance(span_id, str)
            and span_id
        ):
            if (trace_id, span_id) in seen:
                raise BenchmarkImportError(
                    f"{where}: span {span_id} of trace {trace_id} appears more "
                    "than once; import each trace file once"
                )
            seen.add((trace_id, span_id))
        requests.append(_attributes(span.get("attributes"), where))
    if not requests:
        found = (
            f"; found {layout.span_name!r} spans with scope "
            + ", ".join(sorted(other_scopes))
            if other_scopes
            else ""
        )
        raise BenchmarkImportError(
            f"holds no {layout.engine} request spans ({layout.span_name!r} with "
            f"instrumentation scope {layout.scope_name!r}){found}"
        )
    if model is None or not model.strip():
        raise BenchmarkImportError(f"{layout.model_unresolved}; pass --model")

    total = len(requests)
    values: dict[str, list[float]] = {name: [] for name in layout.source_keys}
    reasons: dict[str, Counter[str]] = {name: Counter() for name in layout.source_keys}
    for attributes in requests:
        for name, timing in layout.timings(attributes).items():
            if isinstance(timing, str):
                reasons[name][timing] += 1
            else:
                values[name].append(timing)
    directions = METRIC_DIRECTIONS[layout.tool]
    metrics: dict[str, ImportedMetric] = {}
    unresolved: dict[str, str] = {}
    for name in directions:
        if reasons[name]:
            unresolved[name] = _left_out(reasons[name], total)
        if not values[name]:
            continue
        notes = layout.common_notes + layout.notes[name]
        if len(values[name]) != total:
            notes += (
                f"{len(values[name])} of {total} request spans carry a usable "
                "value; unresolved states why the others do not.",
            )
        metrics[name] = nearest_rank_metric(
            values[name],
            source_key=layout.source_keys[name],
            unit="ms",
            direction=directions[name],
            sample_provenance=MEASURED_NATIVE,
            mean_stat="mean",
            notes=notes,
        )
    if not metrics:
        raise BenchmarkImportError(
            f"none of the {total} {layout.engine} request spans carries a usable "
            "timing: " + "; ".join(f"{k}: {v}" for k, v in unresolved.items())
        )

    ids = Counter(
        attributes[layout.request_id]
        for attributes in requests
        if layout.request_id is not None
        and isinstance(attributes.get(layout.request_id), str)
    )
    shared = sum(count for count in ids.values() if count > 1)
    totals = {
        "completed_requests": ImportedTotal(
            total,
            "sequences" if shared else "requests",
            f"{layout.span_name} spans",
            DERIVED,
        )
    }
    unresolved["failed_requests"] = layout.failed_unresolved
    for name, key in (
        ("total_input_tokens", layout.input_tokens),
        ("total_output_tokens", layout.output_tokens),
    ):
        counts = [_token_count(attributes, key) for attributes in requests]
        bad = Counter(count for count in counts if isinstance(count, str))
        if shared and name == "total_input_tokens":
            unresolved[name] = (
                f"{shared} of {total} request spans share a {layout.request_id} "
                "with another span (n > 1 sampling, or a reused request id), so "
                "summing would count their prompt more than once; no total is "
                "written"
            )
        elif bad:
            unresolved[name] = _left_out(bad, total) + "; no total is written"
        else:
            totals[name] = ImportedTotal(
                sum(c for c in counts if isinstance(c, int)), "tokens", key, DERIVED
            )

    mapped = {*layout.source_keys.values(), layout.input_tokens, layout.output_tokens}
    if layout.request_id is not None:
        mapped.add(layout.request_id)
    unmapped = sorted({key for attributes in requests for key in attributes} - mapped)
    return ImportedBenchmark(
        source=ImportedSource(tool=layout.tool, sha256=sha256, filename=filename),
        model_id=model,
        endpoint={},
        load={},
        totals=totals,
        metrics=metrics,
        run={
            "engine": layout.engine,
            "span_layout": layout.pin,
            "ignored_spans": str(ignored),
            **({"spans_sharing_a_request_id": str(shared)} if shared else {}),
        },
        unmapped_keys=tuple(unmapped),
        importer_version=importer_version,
        unresolved=unresolved,
    )


_VLLM_TTFT = "gen_ai.latency.time_to_first_token"
_VLLM_E2E = "gen_ai.latency.e2e"
_VLLM_QUEUE = "gen_ai.latency.time_in_queue"
_VLLM_PREFILL = "gen_ai.latency.time_in_model_prefill"
_VLLM_DECODE = "gen_ai.latency.time_in_model_decode"
_VLLM_INFERENCE = "gen_ai.latency.time_in_model_inference"
_VLLM_COMPLETION = "gen_ai.usage.completion_tokens"


def _vllm_timings(attributes: Mapping[str, Any]) -> dict[str, Timing]:
    # stats.py sets first_token_latency and first_token_ts from the first
    # engine output, even one with no token (an engine core abort or error).
    # So a span with no completion token has no first token time: its TTFT,
    # prefill, decode and inference times end at that abort or error.
    # stats.py defaults every timestamp to 0.0. A queue time that is 0 or
    # negative means the QUEUED or SCHEDULED event was not recorded, and then
    # prefill and inference time subtract a 0 scheduled_ts, so they are a raw
    # monotonic timestamp rather than a duration.
    tokens = _token_count(attributes, _VLLM_COMPLETION)
    if tokens == 0:
        tokens = f"{_VLLM_COMPLETION} is 0"
    ttft = seconds_as_ms(attributes, _VLLM_TTFT)
    if isinstance(tokens, str):
        ttft = (
            f"{_VLLM_TTFT} has no output token to time ({tokens}; vLLM then "
            "times the first engine output, such as an abort or error)"
        )
    elif ttft == 0.0:
        ttft = f"{_VLLM_TTFT} is 0"
    queue = seconds_as_ms(attributes, _VLLM_QUEUE)
    if queue == 0.0:
        queue = f"{_VLLM_QUEUE} is 0 (vLLM writes 0 when no queue event was recorded)"
    e2e = seconds_as_ms(attributes, _VLLM_E2E)
    if e2e == 0.0:
        e2e = f"{_VLLM_E2E} is 0"
    no_first_token = (
        f"needs the first token time, and {ttft}" if isinstance(ttft, str) else None
    )
    no_schedule = (
        f"needs the scheduled time, and {queue}" if isinstance(queue, str) else None
    )

    def after(key: str, *needs: str | None) -> Timing:
        missing = next((need for need in needs if need is not None), None)
        return f"{key} {missing}" if missing else seconds_as_ms(attributes, key)

    return {
        "ttft_ms": ttft,
        "e2e_ms": e2e,
        "queue_time_ms": queue,
        "prefill_time_ms": after(_VLLM_PREFILL, no_first_token, no_schedule),
        "decode_time_ms": after(_VLLM_DECODE, no_first_token),
        "inference_time_ms": after(_VLLM_INFERENCE, no_first_token, no_schedule),
    }


VLLM_LAYOUT = EngineLayout(
    tool=VLLM_OTLP_TOOL,
    engine="vLLM",
    pin="vllm-project/vllm@1ae1b64807ff6be2a0d3f942dbad0a59a663a02a (v0.34.0)",
    span_name="llm_request",
    scope_name="vllm.tracing.otel",
    timings=_vllm_timings,
    source_keys={
        "ttft_ms": _VLLM_TTFT,
        "e2e_ms": _VLLM_E2E,
        "queue_time_ms": _VLLM_QUEUE,
        "prefill_time_ms": _VLLM_PREFILL,
        "decode_time_ms": _VLLM_DECODE,
        "inference_time_ms": _VLLM_INFERENCE,
    },
    common_notes=(
        "Per-request durations vLLM wrote to its llm_request OTLP span, in "
        "seconds, converted to ms. vLLM timed them, so the per-request values "
        "are measured_native.",
        "vLLM writes one llm_request span per sequence the engine core "
        "finished, so a request with n > 1 has one span per sequence, all "
        "with the same gen_ai.request.id. "
        "Requests the frontend aborted, for example on a client disconnect, "
        "get no span.",
        "LLMTraceFX computed these statistics; percentiles are nearest rank.",
    ),
    notes={
        "ttft_ms": (
            "From the request's arrival at the vLLM frontend to the engine "
            "iteration that returned its first output token.",
        ),
        "e2e_ms": (
            "From the request's arrival at the vLLM frontend to the engine "
            "iteration that finished it.",
        ),
        "queue_time_ms": (
            "From the request's first QUEUED to its first SCHEDULED engine "
            "core event.",
        ),
        "prefill_time_ms": (
            "From the request's first scheduling to its first output token, "
            "including any preemption in between.",
        ),
        "decode_time_ms": ("From the first to the last output token.",),
        "inference_time_ms": (
            "From the request's first scheduling to its last output token.",
        ),
    },
    input_tokens="gen_ai.usage.prompt_tokens",
    output_tokens=_VLLM_COMPLETION,
    failed_unresolved=(
        "vLLM's llm_request span does not record the finish reason, so "
        "requests the engine core aborted or failed are not told apart"
    ),
    model_unresolved="vLLM's llm_request span does not name the model",
    request_id="gen_ai.request.id",
)

ENGINE_LAYOUTS: dict[str, EngineLayout] = {VLLM_OTLP_TOOL: VLLM_LAYOUT}
