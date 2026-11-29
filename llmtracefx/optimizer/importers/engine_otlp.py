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

``sglang-otlp``
    SGLang writes one root span per request, named ``" Req <rid[:8]>"``
    with attribute ``module`` ``sglang::request`` and instrumentation scope
    ``sglang server``; a disaggregated server prefixes the name with its
    role, and those spans are not mapped. Checked against
    sgl-project/sglang@b6d4389 (v0.5.23): ``trace_req_start`` in
    ``python/sglang/srt/observability/trace.py`` (L574 to L607, scope at
    L263, attribute names at L879 to L898) and ``trace_async.py`` (L675 to
    L705), the latencies in ``convert_to_gen_ai_span_attrs`` in
    ``observability/req_time_stats.py`` (L448 to L459, L592 to L619), and the
    finish reason, model and token counts in ``convert_to_span_attrs`` in
    ``managers/tokenizer_manager.py`` (L3105 to L3130, L4267 to L4335).

``trtllm-otlp``
    TensorRT-LLM writes one ``llm_request`` span per finished request, with
    instrumentation scope ``trt.llm``, and only when the request has perf
    metrics. Checked against NVIDIA/TensorRT-LLM@e6ecd28 (1.4.0rc5):
    ``do_tracing`` in ``tensorrt_llm/executor/result.py`` (L940 to L1041,
    called at L544 to L546 and L644 to L655, finish reasons at L495 to
    L536), the attribute names in ``tensorrt_llm/llmapi/tracing.py`` (L137 to
    L160), the scope in ``tensorrt_llm/llmapi/llm.py`` (L543) and the
    latencies in ``process_req_perf_metrics`` in
    ``tensorrt_llm/metrics/perf_utils.py`` (L57 to L125).

The engine timed every value, so the per-request values are
``measured_native``. A span that is not the engine's request span is
ignored. A request whose timing is missing, not a number, negative, or a
value the engine also writes when it recorded nothing is left out of that
metric and counted in ``unresolved``; nothing is filled in.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._distribution import nearest_rank_metric
from .artifact import (
    DERIVED,
    MEASURED_NATIVE,
    METRIC_DIRECTIONS,
    SGLANG_OTLP_TOOL,
    TRTLLM_OTLP_TOOL,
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


COMPLETED = "completed"
FAILED = "failed"
SKIPPED = "skipped"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class EngineLayout:
    """How one engine writes its per-request spans."""

    tool: str
    engine: str
    pin: str
    scope_name: str
    request_span: str
    """The request span, as named in messages."""
    completed_key: str
    """What the completed count counts."""
    is_request: Callable[[Any, Mapping[str, Any]], bool]
    """Whether a span with this name and these attributes is a request span."""
    read_keys: tuple[str, ...]
    """Other attributes the layout reads, such as those that match the span."""
    timings: Callable[[Mapping[str, Any]], dict[str, Timing]]
    source_keys: Mapping[str, str]
    """Metric -> the span attribute it is read from."""
    common_notes: tuple[str, ...]
    notes: Mapping[str, tuple[str, ...]]
    input_tokens: str
    output_tokens: str
    outcome: Callable[[Mapping[str, Any]], tuple[str, str | None]]
    """(COMPLETED, FAILED, SKIPPED or UNKNOWN, and why for the last two)."""
    model_unresolved: str
    """Why the spans may not name the model."""
    failed_key: str | None = None
    """The attribute the failed count is read from; ``None`` if there is none."""
    failed_unresolved: str | None = None
    """Why the layout cannot tell which requests failed, if it cannot."""
    model_key: str | None = None
    """The attribute that names the served model, when the layout has one."""
    other_spans: Callable[[Any, Mapping[str, Any]], str | None] = (
        lambda name, attributes: None
    )
    """A label for a span that is close to a request span but not mapped."""
    sequences: Callable[[Sequence[Mapping[str, Any]]], tuple[int, str, str]] | None = (
        None
    )
    """(How many spans are one of several sequences of a request, the run
    key that counts them, and why their prompt tokens are not summed)."""
    unique_id_key: str | None = None
    """An attribute one request span alone should carry; every span whose
    value another span shares is skipped, with ``shared_id_why``."""
    shared_id_why: str = ""
    first_token_metrics: tuple[str, ...] = ()
    """Metrics that hold only if the first token was timed as the layout
    describes, which the span does not show; mapped only on confirmation."""
    first_token_unconfirmed: str = ""
    """Why those metrics are unresolved without confirmation."""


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


def _counted(reasons: Counter[str]) -> str:
    return "; ".join(f"{reason} ({count})" for reason, count in sorted(reasons.items()))


def _loose_attributes(raw: Any) -> dict[str, Any]:
    try:
        return _attributes(raw, "span")
    except BenchmarkImportError:
        return {}


def _model(layout: EngineLayout, spans: list[dict[str, Any]], model: str | None) -> str:
    named: list[str] = sorted(
        {
            attributes[layout.model_key]
            for attributes in spans
            if layout.model_key is not None
            and isinstance(attributes.get(layout.model_key), str)
            and attributes[layout.model_key].strip()
        }
    )
    if len(named) > 1:
        raise BenchmarkImportError(
            f"the {layout.engine} request spans name more than one model in "
            f"{layout.model_key} ({', '.join(named)}); import one model's "
            "trace at a time"
        )
    if model is not None and model.strip():
        if named and named[0] != model:
            raise BenchmarkImportError(
                f"the {layout.engine} request spans name model {named[0]!r} in "
                f"{layout.model_key}, but --model is {model!r}"
            )
        return model
    if named:
        return named[0]
    raise BenchmarkImportError(f"{layout.model_unresolved}; pass --model")


def import_engine_otlp(
    text: str,
    *,
    layout: EngineLayout,
    sha256: str,
    filename: str,
    model: str | None,
    importer_version: str | None,
    first_token_timed: bool = False,
) -> ImportedBenchmark:
    """Map the engine request spans in OTLP/JSON ``text`` with ``layout``.

    ``first_token_timed`` confirms that the run timed the first token as the
    layout's ``first_token_metrics`` need.
    """
    if first_token_timed and not layout.first_token_metrics:
        raise BenchmarkImportError(
            f"{layout.engine} spans time the first token one way only; "
            "there is nothing to confirm"
        )
    spans: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    ignored = 0
    near: Counter[str] = Counter()
    for where, scope, span in _spans(_documents(text)):
        name = span.get("name")
        loose = _loose_attributes(span.get("attributes"))
        if scope != layout.scope_name or not layout.is_request(name, loose):
            ignored += 1
            if layout.is_request(name, loose):
                near[f"{layout.request_span} with scope {scope!r}"] += 1
            elif scope == layout.scope_name:
                label = layout.other_spans(name, loose)
                if label is not None:
                    near[label] += 1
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
        spans.append(_attributes(span.get("attributes"), where))
    if not spans:
        found = f"; found {_counted(near)}" if near else ""
        raise BenchmarkImportError(
            f"holds no {layout.engine} request spans ({layout.request_span} with "
            f"instrumentation scope {layout.scope_name!r}){found}"
        )

    outcomes: dict[str, list[dict[str, Any]]] = {
        COMPLETED: [],
        FAILED: [],
        SKIPPED: [],
        UNKNOWN: [],
    }
    why: dict[str, Counter[str]] = {SKIPPED: Counter(), UNKNOWN: Counter()}

    def request_id(attributes: Mapping[str, Any]) -> int | str | None:
        value = attributes.get(layout.unique_id_key or "")
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            return None
        return value

    ids = Counter(request_id(attributes) for attributes in spans)
    for attributes in spans:
        reason: str | None
        key = request_id(attributes)
        if key is not None and ids[key] > 1:
            kind, reason = SKIPPED, layout.shared_id_why
        else:
            kind, reason = layout.outcome(attributes)
        outcomes[kind].append(attributes)
        if kind in why:
            why[kind][reason or "no reason given"] += 1
    model = _model(layout, spans, model)
    requests = outcomes[COMPLETED]
    if not requests:
        raise BenchmarkImportError(
            f"none of the {len(spans)} {layout.engine} request spans finished "
            "normally: "
            + "; ".join(
                f"{len(outcomes[kind])} {kind}" for kind in outcomes if outcomes[kind]
            )
        )

    total = len(requests)
    values: dict[str, list[float]] = {name: [] for name in layout.source_keys}
    reasons: dict[str, Counter[str]] = {name: Counter() for name in layout.source_keys}
    for attributes in requests:
        for name, timing in layout.timings(attributes).items():
            if (
                not isinstance(timing, str)
                and name in layout.first_token_metrics
                and not first_token_timed
            ):
                timing = layout.first_token_unconfirmed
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

    sequences, sequences_key, sequences_why = (
        layout.sequences(requests + outcomes[FAILED])
        if layout.sequences is not None
        else (0, "", "")
    )
    unit = "sequences" if sequences else "requests"
    totals = {
        "completed_requests": ImportedTotal(total, unit, layout.completed_key, DERIVED)
    }
    failed_why = [
        f"{len(outcomes[kind])} of {len(spans)} request spans {what}: "
        f"{_counted(why[kind])}"
        for kind, what in (
            (UNKNOWN, "do not say how the request ended"),
            (SKIPPED, "are not mapped, so the run is not fully covered"),
        )
        if outcomes[kind]
    ]
    if layout.failed_key is None:
        failed_why.insert(
            0,
            layout.failed_unresolved
            or f"the {layout.engine} request span does not say how it ended",
        )
    if failed_why or layout.failed_key is None:
        unresolved["failed_requests"] = "; ".join(failed_why)
    else:
        totals["failed_requests"] = ImportedTotal(
            len(outcomes[FAILED]), unit, layout.failed_key, DERIVED
        )
    for name, key in (
        ("total_input_tokens", layout.input_tokens),
        ("total_output_tokens", layout.output_tokens),
    ):
        counts = [_token_count(attributes, key) for attributes in requests]
        bad = Counter(count for count in counts if isinstance(count, str))
        if sequences and name == "total_input_tokens":
            unresolved[name] = (
                f"{sequences} of {len(requests) + len(outcomes[FAILED])} request "
                f"spans {sequences_why}, so summing would count their prompt "
                "more than once; no total is written"
            )
        elif bad:
            unresolved[name] = _left_out(bad, total) + "; no total is written"
        else:
            totals[name] = ImportedTotal(
                sum(c for c in counts if isinstance(c, int)), "tokens", key, DERIVED
            )

    mapped = {
        *layout.source_keys.values(),
        *layout.read_keys,
        layout.input_tokens,
        layout.output_tokens,
    }
    mapped.update(
        key for key in (layout.failed_key, layout.model_key) if key is not None
    )
    unmapped = sorted({key for attributes in spans for key in attributes} - mapped)
    run = {
        "engine": layout.engine,
        "span_layout": layout.pin,
        "ignored_spans": str(ignored),
    }
    if near:
        run["ignored_near_request_spans"] = _counted(near)
    if sequences:
        run[sequences_key] = str(sequences)
    if outcomes[SKIPPED]:
        run["skipped_request_spans"] = (
            f"{len(outcomes[SKIPPED])}: {_counted(why[SKIPPED])}"
        )
    if outcomes[UNKNOWN]:
        run["request_spans_without_outcome"] = str(len(outcomes[UNKNOWN]))
    if outcomes[FAILED]:
        run["failed_request_spans"] = str(len(outcomes[FAILED]))
    if first_token_timed:
        run["first_token_timed"] = "confirmed with --first-token-timed"
    return ImportedBenchmark(
        source=ImportedSource(tool=layout.tool, sha256=sha256, filename=filename),
        model_id=model,
        endpoint={},
        load={},
        totals=totals,
        metrics=metrics,
        run=run,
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
_VLLM_REQUEST_ID = "gen_ai.request.id"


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


def _vllm_sequences(spans: Sequence[Mapping[str, Any]]) -> tuple[int, str, str]:
    ids = Counter(
        attributes[_VLLM_REQUEST_ID]
        for attributes in spans
        if isinstance(attributes.get(_VLLM_REQUEST_ID), str)
    )
    shared = sum(count for count in ids.values() if count > 1)
    return (
        shared,
        "spans_sharing_a_request_id",
        f"share a {_VLLM_REQUEST_ID} with another span (n > 1 sampling, or a "
        "reused request id)",
    )


VLLM_LAYOUT = EngineLayout(
    tool=VLLM_OTLP_TOOL,
    engine="vLLM",
    pin="vllm-project/vllm@1ae1b64807ff6be2a0d3f942dbad0a59a663a02a (v0.34.0)",
    scope_name="vllm.tracing.otel",
    request_span="'llm_request' spans",
    completed_key="llm_request spans",
    is_request=lambda name, attributes: name == "llm_request",
    read_keys=(_VLLM_REQUEST_ID,),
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
    outcome=lambda attributes: (COMPLETED, None),
    sequences=_vllm_sequences,
    failed_unresolved=(
        "vLLM's llm_request span does not record the finish reason, so "
        "requests the engine core aborted or failed are not told apart"
    ),
    model_unresolved="vLLM's llm_request span does not name the model",
)

_SGLANG_TTFT = "gen_ai.latency.time_to_first_token"
_SGLANG_E2E = "gen_ai.latency.e2e"
_SGLANG_PREFILL = "gen_ai.latency.time_in_model_prefill"
_SGLANG_DECODE = "gen_ai.latency.time_in_model_decode"
_SGLANG_INFERENCE = "gen_ai.latency.time_in_model_inference"
_SGLANG_COMPLETION = "gen_ai.usage.completion_tokens"
_SGLANG_FINISH = "gen_ai.response.finish_reasons"
_SGLANG_N = "gen_ai.request.n"
_SGLANG_MODULE = "sglang::request"
_SGLANG_ROLES = ("prefill", "decode", "unknown")


def _sglang_module(attributes: Mapping[str, Any]) -> bool:
    return attributes.get("module") == _SGLANG_MODULE and isinstance(
        attributes.get("rid"), str
    )


def _sglang_is_request(name: Any, attributes: Mapping[str, Any]) -> bool:
    # trace.py names the root span f"{role} Req {rid[:8]}" with role "" when
    # the server is not disaggregated, so the unified name starts " Req ".
    return (
        isinstance(name, str)
        and name.startswith(" Req ")
        and _sglang_module(attributes)
    )


def _sglang_other_spans(name: Any, attributes: Mapping[str, Any]) -> str | None:
    if not isinstance(name, str) or not _sglang_module(attributes):
        return None
    role = name.partition(" Req ")[0]
    if role in _SGLANG_ROLES:
        return (
            f"'{role} Req' root spans of a disaggregated server, which are not "
            "mapped"
        )
    return None


def _sglang_parallel(attributes: Mapping[str, Any]) -> bool:
    n = attributes.get(_SGLANG_N)
    return isinstance(n, int) and not isinstance(n, bool) and n > 1


def _sglang_outcome(attributes: Mapping[str, Any]) -> tuple[str, str | None]:
    # tokenizer_manager.py writes the finish reason, model and token counts
    # only when a request finishes through a scheduler output. A request it
    # closes any other way (an abort echo before that output, or a crash
    # dump) gets the latency attributes only.
    if _SGLANG_FINISH not in attributes:
        return UNKNOWN, f"{_SGLANG_FINISH} is missing"
    raw = attributes[_SGLANG_FINISH]
    try:
        reasons = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        reasons = None
    if (
        not isinstance(reasons, list)
        or not reasons
        or not all(isinstance(reason, str) for reason in reasons)
    ):
        return UNKNOWN, f"{_SGLANG_FINISH} is not a JSON list of strings"
    if _sglang_parallel(attributes):
        # For n > 1, SGLang first sends each prompt once with max_new_tokens 0
        # to cache its prefix, and traces that warmup like a request with the
        # same gen_ai.request.n. Nothing on the span tells it apart from a
        # sample, so no span of an n > 1 request is mapped.
        return SKIPPED, (
            f"{_SGLANG_N} > 1, whose prefix-cache warmup span is not told "
            "apart from its samples"
        )
    if "abort" in reasons:
        return FAILED, None
    return COMPLETED, None


def _sglang_timings(attributes: Mapping[str, Any]) -> dict[str, Timing]:
    # req_time_stats.py sets first_token_time on the request's first output,
    # whether or not it carries a token, so with no output token the TTFT,
    # prefill and decode times do not end or start at a token.
    tokens = _token_count(attributes, _SGLANG_COMPLETION)
    if tokens == 0:
        tokens = f"{_SGLANG_COMPLETION} is 0"
    no_token = (
        f"has no output token to time ({tokens}; SGLang then times the "
        "request's first output)"
        if isinstance(tokens, str)
        else None
    )

    def timed(key: str) -> Timing:
        return f"{key} {no_token}" if no_token else seconds_as_ms(attributes, key)

    return {
        "ttft_ms": timed(_SGLANG_TTFT),
        "e2e_ms": seconds_as_ms(attributes, _SGLANG_E2E),
        "prefill_time_ms": timed(_SGLANG_PREFILL),
        "decode_time_ms": timed(_SGLANG_DECODE),
        "inference_time_ms": seconds_as_ms(attributes, _SGLANG_INFERENCE),
    }


SGLANG_LAYOUT = EngineLayout(
    tool=SGLANG_OTLP_TOOL,
    engine="SGLang",
    pin="sgl-project/sglang@b6d4389a77970e31817536c3e182256fae6a6f73 (v0.5.23)",
    scope_name="sglang server",
    request_span="' Req <rid>' root spans with module 'sglang::request'",
    completed_key=(
        "' Req <rid>' root spans whose gen_ai.response.finish_reasons is not " "abort"
    ),
    is_request=_sglang_is_request,
    read_keys=("rid", "module", _SGLANG_N, _SGLANG_FINISH),
    timings=_sglang_timings,
    source_keys={
        "ttft_ms": _SGLANG_TTFT,
        "e2e_ms": _SGLANG_E2E,
        "prefill_time_ms": _SGLANG_PREFILL,
        "decode_time_ms": _SGLANG_DECODE,
        "inference_time_ms": _SGLANG_INFERENCE,
    },
    common_notes=(
        "Per-request durations SGLang wrote to the root span of each request, "
        "in seconds, converted to ms. SGLang timed them, so the per-request "
        "values are measured_native.",
        "Only requests that finished without an abort are summarised; "
        "run.failed_request_spans counts the aborted ones.",
        "LLMTraceFX computed these statistics; percentiles are nearest rank.",
    ),
    notes={
        "ttft_ms": (
            "From the request's arrival at the SGLang tokenizer manager to its "
            "first output: the tokenizer manager's receipt of the first output "
            "for a streaming request, and the scheduler's prefill finish time "
            "for a non-streaming one when SGLang ran with --enable-metrics.",
            "Mapped because the importer's user confirmed that timing with "
            "--first-token-timed.",
        ),
        "e2e_ms": (
            "From the request's arrival at the SGLang tokenizer manager to its "
            "last output there.",
        ),
        "prefill_time_ms": (
            "From the tokenizer manager's dispatch of the request to its first "
            "output. This includes the wait in the scheduler queue; SGLang "
            "writes no separate queue time. Mapped on --first-token-timed.",
        ),
        "decode_time_ms": (
            "From the first output to the last; 0 for a streaming request "
            "that finished in its first output. Mapped on --first-token-timed.",
        ),
        "inference_time_ms": (
            "From the tokenizer manager's dispatch of the request to its last "
            "output, including the scheduler queue wait.",
        ),
    },
    input_tokens="gen_ai.usage.prompt_tokens",
    output_tokens=_SGLANG_COMPLETION,
    outcome=_sglang_outcome,
    failed_unresolved=(
        "a request the SGLang tokenizer manager rejects before dispatch (an "
        "over-long prompt, a bad LoRA or a tokenizer error) ends no root span, "
        "so failures are not all in the trace"
    ),
    first_token_metrics=("ttft_ms", "prefill_time_ms", "decode_time_ms"),
    first_token_unconfirmed=(
        "not confirmed with --first-token-timed; without --enable-metrics "
        "SGLang times a non-streaming request's first token at its first "
        "output batch, which can be up to SGLANG_FORCE_STREAM_INTERVAL (50) "
        "tokens late or the whole request"
    ),
    model_key="gen_ai.response.model",
    model_unresolved=(
        "none of the SGLang request spans names the model in " "gen_ai.response.model"
    ),
    other_spans=_sglang_other_spans,
)

_TRTLLM_TTFT = "gen_ai.latency.time_to_first_token"
_TRTLLM_E2E = "gen_ai.latency.e2e"
_TRTLLM_QUEUE = "gen_ai.latency.time_in_queue"
_TRTLLM_KV_TRANSFER = "gen_ai.latency.kv_cache_transfer_time"
_TRTLLM_FINISH = "gen_ai.response.finish_reasons"
_TRTLLM_N = "gen_ai.request.n"
_TRTLLM_MAX_TOKENS = "gen_ai.request.max_tokens"
_TRTLLM_COMPLETED = frozenset({"stop", "length"})
_TRTLLM_FAILED = frozenset({"cancelled", "timeout"})


def _trtllm_outcome(attributes: Mapping[str, Any]) -> tuple[str, str | None]:
    n = attributes.get(_TRTLLM_N)
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        return SKIPPED, f"{_TRTLLM_N} is missing or not a count"
    if n > 1:
        # The span carries one candidate's token count and finish reason, and
        # latencies from whichever candidate finished last.
        return SKIPPED, f"{_TRTLLM_N} > 1, whose span mixes the candidates' values"
    # result.py writes the finish reason only when the output has one: stop,
    # length, timeout, cancelled or not_finished.
    if _TRTLLM_FINISH not in attributes:
        return UNKNOWN, f"{_TRTLLM_FINISH} is missing"
    raw = attributes[_TRTLLM_FINISH]
    try:
        reasons = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        reasons = None
    if (
        not isinstance(reasons, list)
        or len(reasons) != 1
        or not isinstance(reasons[0], str)
    ):
        return UNKNOWN, f"{_TRTLLM_FINISH} is not a JSON list of one string"
    reason = reasons[0]
    if reason == "not_finished":
        return SKIPPED, "not_finished, the context phase of a disaggregated request"
    if reason == "length" and attributes.get(_TRTLLM_MAX_TOKENS) == 1:
        # llm.py sets max_tokens to 1 for a context_only request, so the
        # context server of a disaggregated deployment ends it with length.
        return SKIPPED, (
            f"length with {_TRTLLM_MAX_TOKENS} 1, as the context phase of a "
            "disaggregated request ends"
        )
    transfer = attributes.get(_TRTLLM_KV_TRANSFER)
    if isinstance(transfer, bool) or not isinstance(transfer, (int, float)):
        return SKIPPED, (
            f"{_TRTLLM_KV_TRANSFER} is missing or not a number, so a "
            "disaggregated request cannot be ruled out"
        )
    if transfer != 0:
        return SKIPPED, f"{_TRTLLM_KV_TRANSFER} is not 0: a disaggregated request"
    if reason in _TRTLLM_FAILED:
        return FAILED, None
    if reason in _TRTLLM_COMPLETED:
        return COMPLETED, None
    return UNKNOWN, f"{_TRTLLM_FINISH} {reason!r} is not one TensorRT-LLM writes"


def _trtllm_seconds(attributes: Mapping[str, Any], key: str, *, zero: bool) -> Timing:
    # result.py writes -1 when perf_utils.py has no value, and perf_utils.py
    # drops a latency that is not above 0, except a queue time of 0.
    if attributes.get(key) == -1:
        return f"{key} is -1 (TensorRT-LLM had no value)"
    value = seconds_as_ms(attributes, key)
    if value == 0.0 and not zero:
        return f"{key} is 0"
    return value


def _trtllm_timings(attributes: Mapping[str, Any]) -> dict[str, Timing]:
    return {
        "ttft_ms": _trtllm_seconds(attributes, _TRTLLM_TTFT, zero=False),
        "e2e_ms": _trtllm_seconds(attributes, _TRTLLM_E2E, zero=False),
        "queue_time_ms": _trtllm_seconds(attributes, _TRTLLM_QUEUE, zero=True),
    }


def _trtllm_other_spans(name: Any, attributes: Mapping[str, Any]) -> str | None:
    if name == "disaggregated_request":
        return (
            "'disaggregated_request' spans of the disaggregated server, which "
            "are not mapped"
        )
    return None


TRTLLM_LAYOUT = EngineLayout(
    tool=TRTLLM_OTLP_TOOL,
    engine="TensorRT-LLM",
    pin="NVIDIA/TensorRT-LLM@e6ecd280fd1f77cad6496f81a7194afe29f8d5e8 (1.4.0rc5)",
    scope_name="trt.llm",
    request_span="'llm_request' spans",
    completed_key="llm_request spans whose finish reason is stop or length",
    is_request=lambda name, attributes: name == "llm_request",
    read_keys=(
        "gen_ai.request.id",
        _TRTLLM_N,
        _TRTLLM_MAX_TOKENS,
        _TRTLLM_KV_TRANSFER,
        _TRTLLM_FINISH,
    ),
    timings=_trtllm_timings,
    source_keys={
        "ttft_ms": _TRTLLM_TTFT,
        "e2e_ms": _TRTLLM_E2E,
        "queue_time_ms": _TRTLLM_QUEUE,
    },
    common_notes=(
        "Per-request durations TensorRT-LLM wrote to its llm_request span, in "
        "seconds, converted to ms. The executor timed them, so the "
        "per-request values are measured_native.",
        "Only requests that finished with stop or length are summarised; "
        "run.failed_request_spans counts the cancelled and timed out ones.",
        "The span does not record best_of or beam search. Under beam search "
        "TensorRT-LLM writes one span per beam, all with the same "
        "gen_ai.request.id, so spans that share a request id are skipped. "
        "With sampling and best_of above n, a span holds the values of the "
        "candidate that finished the request.",
        "The span does not name the server role. Spans that show a "
        "disaggregated deployment are skipped; import the trace of an "
        "aggregated server.",
        "LLMTraceFX computed these statistics; percentiles are nearest rank.",
    ),
    notes={
        "ttft_ms": ("From the arrival time TensorRT-LLM recorded to the first token.",),
        "e2e_ms": ("From the arrival time TensorRT-LLM recorded to the last token.",),
        "queue_time_ms": (
            "From the arrival time TensorRT-LLM recorded to the first "
            "scheduling; 0 when it was scheduled at once.",
        ),
    },
    input_tokens="gen_ai.usage.prompt_tokens",
    output_tokens="gen_ai.usage.completion_tokens",
    outcome=_trtllm_outcome,
    unique_id_key="gen_ai.request.id",
    shared_id_why=(
        "share a gen_ai.request.id with another span (one span per beam under "
        "beam search, or a request id a restarted server reused)"
    ),
    failed_unresolved=(
        "TensorRT-LLM writes a span only for a request that finished with "
        "perf metrics, so a request that failed or ran without them is not in "
        "the trace"
    ),
    model_unresolved="TensorRT-LLM's llm_request span does not name the model",
    other_spans=_trtllm_other_spans,
)

ENGINE_LAYOUTS: dict[str, EngineLayout] = {
    VLLM_OTLP_TOOL: VLLM_LAYOUT,
    SGLANG_OTLP_TOOL: SGLANG_LAYOUT,
    TRTLLM_OTLP_TOOL: TRTLLM_LAYOUT,
}
