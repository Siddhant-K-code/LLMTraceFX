"""Map one run from a SGLang ``bench_serving --output-file`` JSONL file.

Keys and units follow ``python/sglang/benchmark/serving.py`` (``benchmark``
and ``calculate_metrics``) at SGLang commit ``b6d4389`` (v0.5.23); older
releases ran the same code as ``python -m sglang.bench_serving``. The tool
appends one JSON object per run, so a file can hold several runs; each
artifact holds exactly one, chosen with ``run``.

Latency statistics are ``{mean,median,std,p<N>}_<metric>_ms`` in
milliseconds, throughputs are per second and ``duration`` is in seconds.
``request_rate`` is a number, the string ``"trace"``, or ``Infinity`` (the
default), which Python's ``json.dumps`` writes as a bare, non-standard
constant. That constant is accepted at ``request_rate`` only and recorded as
``"inf"``.

SGLang does not write the model, the number of requests sent, the failed
request count or whether responses were streamed. The model comes from
``server_info``, which SGLang saves from the server's ``/server_info`` and
which is null for servers that are not SGLang. The failed count and the
requests sent come from the per-request lists ``--output-details`` adds.
Streaming is inferred from inter-token latency samples, which exist only
when responses arrived in more than one chunk.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .artifact import (
    DERIVED,
    METRIC_DIRECTIONS,
    SGLANG_BENCH_TOOL,
    BenchmarkImportError,
    EndpointValue,
    ImportedBenchmark,
    ImportedMetric,
    ImportedSource,
    ImportedTotal,
    ImportedValue,
    LoadValue,
    finite_number,
)

REQUIRED_KEYS = ("backend", "completed", "duration", "request_throughput")

_LATENCY_KEY = re.compile(
    r"^(?P<stat>mean|median|std|p\d+(?:\.\d+)?)_"
    r"(?P<metric>e2e_latency|ttft|tpot|itl)_ms$"
)
_SIGNATURE = ("mean_e2e_latency_ms", "median_e2e_latency_ms")
_RATES = {
    "request_throughput": "requests/s",
    "input_throughput": "tokens/s",
    "output_throughput": "tokens/s",
    "total_throughput": "tokens/s",
    "request_goodput": "requests/s",
}
_INPUT_RATES = ("input_throughput", "total_throughput")
_TOTALS = {
    "completed": ("completed_requests", "requests"),
    "total_input_tokens": ("total_input_tokens", "tokens"),
    "total_output_tokens": ("total_output_tokens", "tokens"),
    "duration": ("duration", "s"),
}
_LOAD_KEYS = (
    "request_rate",
    "max_concurrency",
    "dataset_name",
    "sharegpt_output_len",
    "random_input_len",
    "random_output_len",
    "random_range_ratio",
)
_GOODPUT_SLOS = {"ttft": "ttft", "tpot": "tpot", "e2el": "e2e_latency"}
_DETAIL_KEY = "errors"

_COMMON_NOTES = (
    "Computed by SGLang bench_serving over successful requests only.",
    "std is the population standard deviation (numpy std).",
)
_METRIC_NOTES = {
    "ttft": (
        "Time from sending the request to the first chunk that carries "
        "generated text.",
    ),
    "tpot": (
        "Per request (latency - TTFT) / (output tokens - 1) over requests "
        "with more than one output token, then summarised over requests.",
    ),
    "itl": (
        "Gaps between streamed chunks, pooled over all requests. The sglang "
        "backend splits each gap evenly over the tokens in the chunk.",
    ),
}
_RATE_NOTES = (
    "Computed by SGLang bench_serving over the benchmark duration.",
    "Output tokens are the server's completion_tokens where the response "
    "carries it, otherwise the requested output length.",
)
_GOODPUT_NOTE = (
    "Requests that met every goodput SLO in load, per second of the "
    "benchmark duration. A single-token request counts as TPOT 0."
)


class _NonFinite:
    """A bare ``Infinity``, ``-Infinity`` or ``NaN`` constant in a line."""

    def __init__(self, text: str) -> None:
        self.text = text


_DECODER = json.JSONDecoder(parse_constant=_NonFinite)


def _lines(text: str) -> list[tuple[int, str]]:
    return [
        (number, line)
        for number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    ]


def _parse_line(line: str) -> Any:
    stripped = line.strip()
    value, end = _DECODER.raw_decode(stripped)
    if stripped[end:].strip():
        raise ValueError("extra data after the JSON object")
    return value


def _looks_like_run(data: Any) -> bool:
    return (
        isinstance(data, dict)
        and all(key in data for key in REQUIRED_KEYS)
        and any(key in data for key in _SIGNATURE)
        and "model_id" not in data
    )


def looks_like_sglang_bench(text: str) -> bool:
    """Whether the first non-empty line is a SGLang bench_serving result."""
    lines = _lines(text)
    if not lines:
        return False
    try:
        return _looks_like_run(_parse_line(lines[0][1]))
    except (ValueError, RecursionError):
        return False


def _runs(text: str) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for number, line in _lines(text):
        try:
            data = _parse_line(line)
        except ValueError as exc:
            raise BenchmarkImportError(
                f"line {number} is not valid JSON: {exc}"
            ) from exc
        except RecursionError as exc:
            raise BenchmarkImportError(f"line {number} is nested too deeply") from exc
        if not _looks_like_run(data):
            raise BenchmarkImportError(
                f"line {number} is not a SGLang bench_serving result (expected "
                f"{', '.join(REQUIRED_KEYS)} and mean_e2e_latency_ms)"
            )
        runs.append(data)
    if not runs:
        raise BenchmarkImportError("the file holds no SGLang bench_serving result")
    return runs


def _describe(index: int, data: dict[str, Any]) -> str:
    parts = []
    for key in ("request_rate", "max_concurrency", "tag"):
        value = data.get(key)
        if isinstance(value, _NonFinite):
            value = value.text
        if value is not None:
            parts.append(f"{key}={value}")
    return f"{index}: {' '.join(parts) or 'no load recorded'}"


def _select(runs: list[dict[str, Any]], index: int | None) -> int:
    if index is None:
        if len(runs) == 1:
            return 0
        listed = "; ".join(_describe(i, item) for i, item in enumerate(runs))
        raise BenchmarkImportError(
            f"the file holds {len(runs)} runs (bench_serving appends one line "
            f"per run); choose one with --benchmark INDEX ({listed})"
        )
    if not 0 <= index < len(runs):
        raise BenchmarkImportError(
            f"--benchmark {index} is out of range; the file holds {len(runs)} "
            "run(s), indexed from 0"
        )
    return index


def _count(data: dict[str, Any], key: str) -> int:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BenchmarkImportError(f"{key} must be a non-negative integer")
    return value


def _non_negative(value: Any, key: str) -> float:
    number = finite_number(value)
    if number is None or number < 0:
        raise BenchmarkImportError(f"{key} must be a finite number >= 0")
    return number


def _str(value: Any, key: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise BenchmarkImportError(f"{key} must be a string")
    return value


def _server(data: dict[str, Any]) -> dict[str, Any]:
    info = data.get("server_info")
    if isinstance(info, dict) and isinstance(info.get("decode"), list):
        # A prefill/decode disaggregated router lists its workers.
        info = info["decode"][0] if info["decode"] else None
    if not isinstance(info, dict):
        raise BenchmarkImportError(
            "server_info is null, so the model is unknown; SGLang saves it "
            "from the server's /server_info, which only SGLang servers answer"
        )
    return info


def _model_id(info: dict[str, Any]) -> str:
    for key in ("served_model_name", "model_path"):
        value = info.get(key)
        if isinstance(value, str) and value:
            return value
    raise BenchmarkImportError(
        "server_info names no model (no served_model_name or model_path)"
    )


def _load(data: dict[str, Any]) -> tuple[dict[str, LoadValue], list[str]]:
    load: dict[str, LoadValue] = {}
    unresolved: list[str] = []
    for key in _LOAD_KEYS:
        if key not in data:
            unresolved.append(key)
            continue
        value = data[key]
        if key == "request_rate":
            if isinstance(value, _NonFinite) and value.text == "Infinity":
                load[key] = "inf"
            elif value == "trace":
                load[key] = "trace"  # Requests were sent at trace timestamps.
            else:
                number = finite_number(value)
                if number is None or number <= 0:
                    raise BenchmarkImportError(
                        "request_rate must be a positive number, Infinity or " '"trace"'
                    )
                load[key] = number
        elif key == "max_concurrency":
            # SGLang writes null when concurrency is unlimited.
            if value is not None and (_count(data, key) < 1):
                raise BenchmarkImportError("max_concurrency must be at least 1")
            load[key] = value
        elif key == "dataset_name":
            name = _str(value, key)
            if not name:
                raise BenchmarkImportError("dataset_name must be a non-empty string")
            load[key] = name
        elif value is None:
            load[key] = None
        else:
            number = _non_negative(value, key)
            load[key] = value if isinstance(value, int) else number
    slos = data.get("goodput_slos_ms")
    if slos is not None:
        if not isinstance(slos, dict) or not slos:
            raise BenchmarkImportError("goodput_slos_ms must be a non-empty object")
        for name, value in sorted(slos.items()):
            if name not in _GOODPUT_SLOS:
                raise BenchmarkImportError(f"unknown goodput SLO {name!r}")
            number = finite_number(value)
            if number is None or number <= 0:
                raise BenchmarkImportError(f"goodput SLO {name} must be positive")
            load[f"goodput_slo_{_GOODPUT_SLOS[name]}_ms"] = number
    return load, unresolved


def _requests_sent(data: dict[str, Any], completed: int) -> int | None:
    if _DETAIL_KEY not in data:
        return None
    errors = data[_DETAIL_KEY]
    if not isinstance(errors, list) or not all(
        item is None or isinstance(item, str) for item in errors
    ):
        raise BenchmarkImportError("errors must be a list of strings")
    if len(errors) < completed:
        raise BenchmarkImportError(
            f"errors has {len(errors)} entries but {completed} requests "
            "completed; bench_serving writes one entry per request sent"
        )
    for key in ("output_lens", "ttfts", "itls"):
        if key in data and (
            not isinstance(data[key], list) or len(data[key]) != len(errors)
        ):
            raise BenchmarkImportError(
                f"{key} must be a list with one entry per request sent "
                f"({len(errors)})"
            )
    return len(errors)


def _totals(
    data: dict[str, Any], completed: int, sent: int | None, input_measured: bool
) -> dict[str, ImportedTotal]:
    totals: dict[str, ImportedTotal] = {}
    for key, (name, unit) in _TOTALS.items():
        if key not in data or (key == "total_input_tokens" and not input_measured):
            continue
        value: float = (
            _non_negative(data[key], key) if key == "duration" else _count(data, key)
        )
        totals[name] = ImportedTotal(value=value, unit=unit, source_key=key)
    if sent is not None:
        totals["failed_requests"] = ImportedTotal(
            value=sent - completed,
            unit="requests",
            source_key=_DETAIL_KEY,
            provenance=DERIVED,
        )
    return totals


def _latency(
    data: dict[str, Any], consumed: set[str]
) -> tuple[dict[str, ImportedMetric], bool | None]:
    directions = METRIC_DIRECTIONS[SGLANG_BENCH_TOOL]
    keys: dict[str, dict[str, str]] = {}
    for key in sorted(data):
        match = _LATENCY_KEY.fullmatch(key)
        if match is not None:
            keys.setdefault(match["metric"], {})[match["stat"]] = key
    itl = keys.get("itl", {}).values()
    streamed = any(_non_negative(data[key], key) > 0 for key in itl)
    if not streamed:
        # Without inter-token samples a response arrived as one chunk: the
        # run did not stream, or every output was one chunk long. SGLang
        # writes zeros for ITL, and TTFT is the whole response time or, for
        # most backends, slightly more, which makes TPOT slightly negative.
        for name in ("ttft", "tpot", "itl"):
            keys.pop(name, None)
    stats = {
        metric: {
            stat: ImportedValue(_non_negative(data[key], key), key)
            for stat, key in by_stat.items()
        }
        for metric, by_stat in keys.items()
    }
    tpot = stats.get("tpot")
    if tpot is not None and all(item.value == 0 for item in tpot.values()):
        del stats["tpot"]  # Zeros: no request had more than one output token.
    metrics: dict[str, ImportedMetric] = {}
    for short in sorted(stats):
        consumed.update(item.source_key for item in stats[short].values())
        name = f"{short}_ms"
        metrics[name] = ImportedMetric(
            unit="ms",
            direction=directions[name],
            stats=stats[short],
            notes=_COMMON_NOTES + _METRIC_NOTES.get(short, ()),
        )
    return metrics, (True if streamed else None)


def _rates(
    data: dict[str, Any], consumed: set[str], input_measured: bool
) -> dict[str, ImportedMetric]:
    directions = METRIC_DIRECTIONS[SGLANG_BENCH_TOOL]
    metrics: dict[str, ImportedMetric] = {}
    for key, unit in _RATES.items():
        if key not in data or (key in _INPUT_RATES and not input_measured):
            continue
        consumed.add(key)
        notes = (_GOODPUT_NOTE,) if key == "request_goodput" else _RATE_NOTES
        metrics[key] = ImportedMetric(
            unit=unit,
            direction=directions[key],
            stats={"value": ImportedValue(_non_negative(data[key], key), key)},
            notes=notes,
        )
    if "slo_attainment" in data:
        consumed.add("slo_attainment")
        value = _non_negative(data["slo_attainment"], "slo_attainment")
        if value > 1:
            raise BenchmarkImportError("slo_attainment must be a fraction <= 1")
        metrics["slo_attainment"] = ImportedMetric(
            unit="fraction",
            direction=directions["slo_attainment"],
            stats={"value": ImportedValue(value, "slo_attainment")},
            notes=(
                "Requests that met every goodput SLO in load / requests sent. "
                "Failed requests count as misses.",
            ),
        )
    return metrics


def import_sglang_bench(
    text: str,
    *,
    sha256: str,
    filename: str,
    importer_version: str | None,
    run: int | None = None,
) -> ImportedBenchmark:
    runs = _runs(text)
    index = _select(runs, run)
    data = runs[index]
    backend = _str(data["backend"], "backend")
    if not backend:
        raise BenchmarkImportError("backend must be a non-empty string")
    if "embedding" in backend:
        raise BenchmarkImportError(
            f"backend {backend} is an embedding benchmark; only generation "
            "benchmarks are supported"
        )
    completed = _count(data, "completed")
    if completed == 0:
        raise BenchmarkImportError(
            "no request completed; SGLang writes NaN or placeholder zeros for "
            "every statistic in that case, so nothing is imported"
        )
    duration = _non_negative(data["duration"], "duration")
    if duration <= 0:
        raise BenchmarkImportError("duration must be positive")
    info = _server(data)
    model_id = _model_id(info)
    version = info.get("version")

    load, unresolved = _load(data)
    sent = _requests_sent(data, completed)
    if sent is None:
        unresolved.append("requests_sent")
    else:
        load["requests_sent"] = sent
    # Multi-turn runs leave the input token count at 0: SGLang does not
    # count prompt tokens for them.
    input_measured = data.get("total_input_tokens") != 0
    if not input_measured:
        unresolved.append("total_input_tokens")
    consumed = {
        *REQUIRED_KEYS,
        *_TOTALS,
        *_LOAD_KEYS,
        _DETAIL_KEY,
        "tag",
        "server_info",
        "goodput_slos_ms",
    }
    metrics, streamed = _latency(data, consumed)
    metrics.update(_rates(data, consumed, input_measured))
    if not input_measured:
        consumed.difference_update({"total_input_tokens", *_INPUT_RATES})
    endpoint: dict[str, EndpointValue] = {"backend": backend, "stream": streamed}
    run_meta = {
        "label": _str(data.get("tag"), "tag"),
        "server_version": version if isinstance(version, str) else None,
        "run_index": str(index),
        "run_count": str(len(runs)),
    }
    unmapped = sorted(key for key in data if key not in consumed)
    return ImportedBenchmark(
        source=ImportedSource(
            tool=SGLANG_BENCH_TOOL,
            sha256=sha256,
            filename=filename,
            tool_version=None,
            schema_version=None,
        ),
        model_id=model_id,
        endpoint=endpoint,
        load=load,
        totals=_totals(data, completed, sent, input_measured),
        metrics=metrics,
        run=run_meta,
        load_unresolved=tuple(unresolved),
        unmapped_keys=tuple(unmapped),
        importer_version=importer_version,
    )
