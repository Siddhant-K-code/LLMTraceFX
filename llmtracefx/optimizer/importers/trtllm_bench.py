"""Map a ``trtllm-bench throughput`` or ``latency`` ``--report_json`` file.

Keys and units follow ``ReportUtility.get_statistics_dict`` in
``tensorrt_llm/bench/dataclasses/reporting.py`` and the statistics in
``tensorrt_llm/bench/dataclasses/statistics.py`` at TensorRT-LLM commit
``e6ecd28``. trtllm-bench converts nanoseconds to milliseconds and rates to
per second before writing, so values are imported as written: latencies in
ms, throughputs in tokens/s or requests/s.

The report holds one run. It does not record ``--concurrency``,
``--duration``, ``--beam_width``, ``--eos_id`` or sampler options. The
concurrency limit is taken from ``import trtllm-bench --concurrency`` and
recorded as ``declared_concurrency``; without it, concurrency is unresolved.
trtllm-bench raises and writes no report when any request fails, so a
written report has no failed requests. TTFT, TPOT and per-user generation
speed exist only in ``streaming_metrics``, which is written for streamed
runs only, so the block's presence is the streaming flag.
"""

from __future__ import annotations

from typing import Any

from .artifact import (
    DERIVED,
    METRIC_DIRECTIONS,
    TRTLLM_BENCH_TOOL,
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

REQUIRED_BLOCKS = ("engine", "world_info", "request_info", "performance", "dataset")
PERCENTILE_STATS = ("p50", "p90", "p95", "p99", "minimum", "maximum", "average")
FAILED_SOURCE = "none: trtllm-bench writes no report when a request fails"

_PERCENTILE_NOTES = (
    "Computed by trtllm-bench over all requests in the run.",
    "pN is the value at index int(n * N / 100) of the sorted values, so for "
    "100 or fewer requests p99 is the maximum.",
)
_RATE_NOTE = (
    "Computed by trtllm-bench over the run: last request end minus first "
    "request start."
)
_STREAM_NOTES = {
    "ttft_ms": ("Time from submitting the request to the first streamed token.",),
    "tpot_ms": (
        "Per request (end - first token) / (output tokens - 1); a request "
        "with one output token counts as 0.",
    ),
    "generation_throughput_per_user": (
        "Per request (output tokens - 1) / (end - first token), excluding "
        "the first token.",
    ),
}
# (metric, block, key, unit)
_PERCENTILE_METRICS = (
    ("request_latency_ms", "performance", "request_latency_percentiles_ms", "ms"),
)
_STREAM_PERCENTILE_METRICS = (
    ("ttft_ms", "streaming_metrics", "ttft_percentiles", "ms"),
    ("tpot_ms", "streaming_metrics", "tpot_percentiles", "ms"),
    (
        "generation_throughput_per_user",
        "streaming_metrics",
        "gen_tps_percentiles",
        "tokens/s",
    ),
)
_RATES = (
    ("request_throughput", "request_throughput_req_s", "requests/s"),
    ("output_throughput", "system_output_throughput_tok_s", "tokens/s"),
    ("total_token_throughput", "system_total_throughput_tok_s", "tokens/s"),
    ("output_throughput_per_gpu", "output_throughput_per_gpu_tok_s", "tokens/s"),
    ("batch_full_output_throughput", "batch_full_output_throughput_tok_s", "tokens/s"),
)
_RATE_NOTES = {
    "output_throughput_per_gpu": "output_throughput / world_size.",
    "batch_full_output_throughput": (
        "Estimated by trtllm-bench for the time max_batch_size requests were "
        "in flight; each request's tokens are spread evenly over its lifetime."
    ),
}
# Values that repeat an imported statistic.
_DUPLICATES = {
    "performance": ("avg_request_latency_ms", "total_latency_ms"),
    "streaming_metrics": ("avg_ttft_ms", "avg_tpot_ms", "token_output_speed_tok_s"),
}
_ENGINE_RUN = ("revision", "dtype", "kv_cache_dtype", "quantization")
_WORLD_RUN = (
    "tp_size",
    "pp_size",
    "ep_size",
    "world_size",
    "max_batch_size",
    "max_num_tokens",
    "scheduling_policy",
    "kv_cache_percentage",
)


def looks_like_trtllm_bench(data: Any) -> bool:
    return (
        isinstance(data, dict)
        and all(isinstance(data.get(key), dict) for key in REQUIRED_BLOCKS)
        and "request_latency_percentiles_ms" in data["performance"]
        and "kind" not in data
    )


def _block(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise BenchmarkImportError(f"{key} must be an object")
    return value


def _number(block: dict[str, Any], key: str, path: str) -> float:
    if key not in block:
        raise BenchmarkImportError(f"{path} is missing")
    number = finite_number(block[key])
    if number is None or number < 0:
        raise BenchmarkImportError(f"{path} must be a finite number >= 0")
    return number


def _count(block: dict[str, Any], key: str, path: str) -> int:
    value = block.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise BenchmarkImportError(f"{path} must be an integer >= 1")
    return value


def _text(value: Any, path: str) -> str | None:
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchmarkImportError(f"{path} must be a string, number or null")
    return str(value)


def _percentiles(
    block: dict[str, Any], key: str, path: str, unmapped: list[str]
) -> dict[str, ImportedValue]:
    stats = _block(block, key) if key in block else None
    if stats is None:
        raise BenchmarkImportError(f"{path} is missing")
    missing = [stat for stat in PERCENTILE_STATS if stat not in stats]
    if missing:
        raise BenchmarkImportError(f"{path} is missing {', '.join(missing)}")
    unmapped.extend(
        f"{path}.{stat}" for stat in sorted(stats) if stat not in PERCENTILE_STATS
    )
    values = {
        stat: ImportedValue(_number(stats, stat, f"{path}.{stat}"), f"{path}.{stat}")
        for stat in PERCENTILE_STATS
    }
    if not values["minimum"].value <= values["p50"].value <= values["maximum"].value:
        raise BenchmarkImportError(f"{path} must satisfy minimum <= p50 <= maximum")
    return values


def _load(
    data: dict[str, Any], completed: int, concurrency: int | None
) -> tuple[dict[str, LoadValue], list[str]]:
    dataset = _block(data, "dataset")
    load: dict[str, LoadValue] = {}
    unresolved: list[str] = []
    if concurrency is None:
        unresolved.append("concurrency")
    else:
        load["declared_concurrency"] = concurrency if concurrency > 0 else "unlimited"
    planned = _count(dataset, "num_requests", "dataset.num_requests")
    load["dataset.num_requests"] = planned
    for side in ("isl", "osl"):
        stats = _block(dataset, f"{side}_stats")
        for stat in ("minimum", "maximum", "average"):
            load[f"dataset.{side}.{stat}"] = _number(
                stats, stat, f"dataset.{side}_stats.{stat}"
            )
    if completed > planned:
        raise BenchmarkImportError(
            f"request_info.num_requests ({completed}) is more than "
            f"dataset.num_requests ({planned})"
        )
    if completed < planned:
        # Only the --duration deadline drops dataset requests from a report.
        unresolved.append("duration")
    return load, unresolved


def _check_concurrency(data: dict[str, Any], concurrency: int | None) -> None:
    if concurrency is None or concurrency <= 0:
        return
    request_info = data["request_info"]
    measured = _number(
        request_info,
        "avg_num_concurrent_requests",
        "request_info.avg_num_concurrent_requests",
    )
    # Requests are timed inside the concurrency semaphore, so the average
    # cannot exceed the limit.
    if measured > concurrency * (1 + 1e-9):
        raise BenchmarkImportError(
            f"--concurrency {concurrency} is below the measured average of "
            f"{measured:.3f} concurrent requests "
            "(request_info.avg_num_concurrent_requests)"
        )


def _token_total(request_info: dict[str, Any], key: str, completed: int) -> float:
    average = _number(request_info, key, f"request_info.{key}")
    total = average * completed
    rounded = round(total)
    if abs(total - rounded) > 1e-6 * max(1.0, total):
        raise BenchmarkImportError(
            f"request_info.{key} * num_requests is not a whole number of tokens"
        )
    return float(rounded)


def _totals(data: dict[str, Any], completed: int) -> dict[str, ImportedTotal]:
    request_info = data["request_info"]
    return {
        "completed_requests": ImportedTotal(
            value=completed, unit="requests", source_key="request_info.num_requests"
        ),
        "failed_requests": ImportedTotal(
            value=0, unit="requests", source_key=FAILED_SOURCE, provenance=DERIVED
        ),
        "total_input_tokens": ImportedTotal(
            value=_token_total(request_info, "avg_input_length", completed),
            unit="tokens",
            source_key="request_info.avg_input_length * request_info.num_requests",
            provenance=DERIVED,
        ),
        "total_output_tokens": ImportedTotal(
            value=_token_total(request_info, "avg_output_length", completed),
            unit="tokens",
            source_key="request_info.avg_output_length * request_info.num_requests",
            provenance=DERIVED,
        ),
        "duration": ImportedTotal(
            value=_number(
                data["performance"], "total_latency_ms", "performance.total_latency_ms"
            ),
            unit="ms",
            source_key="performance.total_latency_ms",
        ),
    }


def _metrics(
    data: dict[str, Any], streamed: bool, unmapped: list[str]
) -> dict[str, ImportedMetric]:
    directions = METRIC_DIRECTIONS[TRTLLM_BENCH_TOOL]
    metrics: dict[str, ImportedMetric] = {}
    specs = _PERCENTILE_METRICS + (_STREAM_PERCENTILE_METRICS if streamed else ())
    for name, block_name, key, unit in specs:
        metrics[name] = ImportedMetric(
            unit=unit,
            direction=directions[name],
            stats=_percentiles(data[block_name], key, f"{block_name}.{key}", unmapped),
            notes=_PERCENTILE_NOTES + _STREAM_NOTES.get(name, ()),
        )
    performance = data["performance"]
    for name, key, unit in _RATES:
        if performance.get(key) is None and name == "batch_full_output_throughput":
            continue  # null when max_batch_size requests were never in flight
        path = f"performance.{key}"
        metrics[name] = ImportedMetric(
            unit=unit,
            direction=directions[name],
            stats={"value": ImportedValue(_number(performance, key, path), path)},
            notes=(_RATE_NOTE,) + ((_RATE_NOTES[name],) if name in _RATE_NOTES else ()),
        )
    path = "performance.output_throughput_per_user_tok_s"
    metrics["output_throughput_per_user"] = ImportedMetric(
        unit="tokens/s",
        direction=directions["output_throughput_per_user"],
        stats={
            "average": ImportedValue(
                _number(performance, "output_throughput_per_user_tok_s", path), path
            )
        },
        notes=(
            "Mean over requests of output tokens / request latency, including "
            "the first token.",
        ),
    )
    return metrics


def _unmapped(data: dict[str, Any], streamed: bool, found: list[str]) -> list[str]:
    consumed: dict[str, set[str]] = {
        "engine": {"model", "version", "backend", *_ENGINE_RUN},
        "world_info": {*_WORLD_RUN},
        "request_info": {
            "num_requests",
            "avg_num_concurrent_requests",
            "avg_input_length",
            "avg_output_length",
        },
        "performance": {
            "request_latency_percentiles_ms",
            "output_throughput_per_user_tok_s",
            *(key for _, key, _ in _RATES),
            *_DUPLICATES["performance"],
        },
        "dataset": {
            "num_requests",
            "isl_stats",
            "osl_stats",
            "seq_len_stats",
            "max_isl",
            "max_osl",
            "max_sequence_length",
            "avg_isl",
            "avg_osl",
            "avg_sequence_length",
        },
        "machine": {"name"},
    }
    if streamed:
        consumed["streaming_metrics"] = {
            key for _, _, key, _ in _STREAM_PERCENTILE_METRICS
        } | set(_DUPLICATES["streaming_metrics"])
    keys = list(found)
    for key, value in data.items():
        if key not in consumed:
            keys.append(key)
        elif isinstance(value, dict):
            keys.extend(f"{key}.{sub}" for sub in value if sub not in consumed[key])
    return sorted(keys)


def import_trtllm_bench(
    data: Any,
    *,
    sha256: str,
    filename: str,
    importer_version: str | None,
    concurrency: int | None = None,
) -> ImportedBenchmark:
    if not looks_like_trtllm_bench(data):
        raise BenchmarkImportError(
            "not a trtllm-bench --report_json file (expected objects "
            f"{', '.join(REQUIRED_BLOCKS)} and "
            "performance.request_latency_percentiles_ms)"
        )
    engine = data["engine"]
    model_id = engine.get("model")
    if not isinstance(model_id, str) or not model_id:
        raise BenchmarkImportError("engine.model must be a non-empty string")
    version = _text(engine.get("version"), "engine.version")
    backend = _text(engine.get("backend"), "engine.backend")
    completed = _count(
        data["request_info"], "num_requests", "request_info.num_requests"
    )
    if "streaming_metrics" in data:
        _block(data, "streaming_metrics")
    streamed = "streaming_metrics" in data
    _check_concurrency(data, concurrency)
    load, unresolved = _load(data, completed, concurrency)
    totals = _totals(data, completed)
    if totals["duration"].value <= 0:
        raise BenchmarkImportError("performance.total_latency_ms must be positive")
    found: list[str] = []
    metrics = _metrics(data, streamed, found)
    endpoint: dict[str, EndpointValue] = {"backend": backend, "streaming": streamed}
    machine = data.get("machine")
    world = data["world_info"]
    run_meta: dict[str, str | None] = {
        "concurrency_source": (
            None if concurrency is None else "declared with --concurrency at import"
        ),
        "gpu": (
            _text(machine.get("name"), "machine.name")
            if isinstance(machine, dict)
            else None
        ),
        **{key: _text(engine.get(key), f"engine.{key}") for key in _ENGINE_RUN},
        **{key: _text(world.get(key), f"world_info.{key}") for key in _WORLD_RUN},
    }
    return ImportedBenchmark(
        source=ImportedSource(
            tool=TRTLLM_BENCH_TOOL,
            sha256=sha256,
            filename=filename,
            tool_version=version,
            schema_version=None,
        ),
        model_id=model_id,
        endpoint=endpoint,
        load=load,
        totals=totals,
        metrics=metrics,
        run=run_meta,
        load_unresolved=tuple(unresolved),
        unmapped_keys=tuple(_unmapped(data, streamed, found)),
        importer_version=importer_version,
    )
