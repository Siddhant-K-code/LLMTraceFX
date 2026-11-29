"""Write a load sweep as llm-d Benchmark Report v0.2 documents.

The target is the v0.2 schema in llm-d-benchmark v1.0.0, commit
``0fb187fbd34d571ee97c2383375a2e3b2491aa40``
(``benchmark-report/llmd_benchmark_report/artifacts/benchmark_report/v0_2/schema.py``
and the committed JSON Schema ``br_v0_2_json_schema.json`` beside it).

A report describes one load configuration, so each sweep point becomes one
report. Only values the sweep measured are written; a field LLMTraceFX does
not measure (inter-token latency, normalized TPOT, standard deviations,
percentiles other than p50, p90, p95 and p99, the serving stack) is left
out, as the upstream writers do with ``exclude_none``.

Single-request ``record.json`` files are not accepted: they were measured
one at a time with no shared offered load, and a report needs one.
"""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..load.api_worker import ROW_FIELD_PROVENANCE
from ..load.artifact import (
    SWEEP_FILE_NAME,
    SWEEP_KIND,
    SWEEP_PLAN_KIND,
    SWEEP_SCHEMA_VERSION,
)
from ..load.dispatcher import ClosedLoop, OpenLoopRate
from ..load.sweep import distribution
from .trace_model import ExportError, llmtracefx_version, read_json_artifact

REPORT_KIND = "benchmark-report"
REPORT_VERSION = "0.2.1"
LOAD_METADATA_SCHEMA_VERSION = "0.0.1"
UPSTREAM_COMMIT = "0fb187fbd34d571ee97c2383375a2e3b2491aa40"
PRODUCER_NAME = "llmtracefx"
REPORT_FILE_PATTERN = "benchmark_report_v0_2_p{index:02d}.json"

UNITS_MS = "ms"
UNITS_MS_PER_TOKEN = "ms/token"
UNITS_COUNT = "count"
UNITS_TOKENS_PER_S = "tokens/s"
UNITS_QUERIES_PER_S = "queries/s"

_STATISTIC_KEYS = ("min", "p50", "p90", "p95", "p99", "max")
# Sweep latency name to (v0.2 field, units).
_LATENCY_FIELDS = (
    ("ttft_ms", "time_to_first_token", UNITS_MS),
    ("tpot_ms", "time_per_output_token", UNITS_MS_PER_TOKEN),
    ("e2e_ms", "request_latency", UNITS_MS),
)
_UID_NAMESPACE = uuid.uuid5(
    uuid.NAMESPACE_URL, "https://github.com/Siddhant-K-code/LLMTraceFX#benchmark-report"
)


def _number(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _statistics(summary: Any, units: str) -> dict[str, Any] | None:
    """A v0.2 ``Statistics`` from a sweep distribution, or ``None`` when empty."""
    if not isinstance(summary, Mapping) or not summary.get("count"):
        return None
    mean = _number(summary.get("mean"))
    if mean is None:
        return None
    result: dict[str, Any] = {"units": units, "mean": float(mean)}
    for key in _STATISTIC_KEYS:
        value = _number(summary.get(key))
        if value is not None:
            result[key] = value
    return result


def _rate(value: float | None, units: str) -> dict[str, Any] | None:
    return None if value is None else {"units": units, "mean": float(value)}


def _withheld_value(block: Any) -> float | None:
    if not isinstance(block, Mapping):
        return None
    value = _number(block.get("value"))
    return None if value is None else float(value)


def _succeeded(row: Mapping[str, Any]) -> bool:
    return (
        row.get("sent") is True
        and row.get("client_error") is None
        and row.get("success") is True
    )


def _token_values(rows: Sequence[Mapping[str, Any]], name: str) -> list[int] | None:
    """Every row's ``name``, or ``None`` when any row lacks it."""
    values: list[int] = []
    for row in rows:
        value = row.get(name)
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        values.append(value)
    return values


def _sequence_length(values: Sequence[int]) -> dict[str, Any]:
    low, high = min(values), max(values)
    if low == high:
        return {"distribution": "fixed", "value": low}
    return {
        "distribution": "other",
        "value": math.fsum(values) / len(values),
        "min": low,
        "max": high,
    }


def _point_rows(point: Mapping[str, Any], label: str) -> list[Mapping[str, Any]]:
    rows = point.get("requests")
    if not isinstance(rows, list) or not all(isinstance(r, Mapping) for r in rows):
        raise ExportError(f"point {label} has no per-request rows")
    return [row for row in rows if row.get("warmup") is not True]


def _load(
    sweep: Mapping[str, Any],
    point: Mapping[str, Any],
    succeeded: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """``scenario.load``, or ``None`` when no input length was reported.

    ``input_seq_len`` is required by the schema and LLMTraceFX only knows it
    from the provider's prompt token counts.
    """
    prompt_tokens = _token_values(succeeded, "prompt_tokens")
    if not prompt_tokens:
        return None
    dispatcher = sweep.get("dispatcher")
    if (
        not isinstance(dispatcher, Mapping)
        or not dispatcher.get("name")
        or dispatcher.get("version") is None
    ):
        raise ExportError("the sweep does not name its dispatcher and version")
    policy = point.get("policy")
    policy = policy if isinstance(policy, Mapping) else {}
    standardized: dict[str, Any] = {
        "tool": str(dispatcher["name"]),
        "tool_version": str(dispatcher["version"]),
        "source": "sampled",
        "stage": point["index"],
        "input_seq_len": _sequence_length(prompt_tokens),
    }
    if policy.get("kind") == ClosedLoop.kind:
        standardized["concurrency"] = policy["concurrency"]
    elif policy.get("kind") == OpenLoopRate.kind:
        standardized["rate_qps"] = float(policy["rate_per_second"])
    request_plan = sweep.get("request_plan")
    model_id = (
        request_plan.get("model_id") if isinstance(request_plan, Mapping) else None
    )
    config: dict[str, Any] = {
        "sweep_kind": SWEEP_KIND,
        "mode": sweep.get("mode"),
        "load": sweep.get("load"),
        "policy": dict(policy),
        "workload": sweep.get("workload"),
    }
    if isinstance(model_id, str):
        config["model_id"] = model_id
    return {
        "metadata": {
            "schema_version": LOAD_METADATA_SCHEMA_VERSION,
            "description": str(point.get("label")),
        },
        "standardized": standardized,
        "native": {"config": config},
    }


def _throughput(
    point: Mapping[str, Any], succeeded: Sequence[Mapping[str, Any]]
) -> dict[str, Any] | None:
    block = point.get("throughput")
    block = block if isinstance(block, Mapping) else {}
    window = _withheld_value(block.get("window_seconds"))
    output_rate = _withheld_value(block.get("succeeded_output_tokens_per_second"))
    input_rate: float | None = None
    prompt_tokens = _token_values(succeeded, "prompt_tokens")
    if window is not None and window > 0 and prompt_tokens:
        input_rate = sum(prompt_tokens) / window
    total_rate = (
        None if input_rate is None or output_rate is None else input_rate + output_rate
    )
    result = {
        name: stats
        for name, stats in (
            ("input_token_rate", _rate(input_rate, UNITS_TOKENS_PER_S)),
            ("output_token_rate", _rate(output_rate, UNITS_TOKENS_PER_S)),
            ("total_token_rate", _rate(total_rate, UNITS_TOKENS_PER_S)),
            (
                "request_rate",
                _rate(
                    _withheld_value(block.get("succeeded_requests_per_second")),
                    UNITS_QUERIES_PER_S,
                ),
            ),
        )
        if stats is not None
    }
    return result or None


def _requests(
    rows: Sequence[Mapping[str, Any]], succeeded: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    sent = [row for row in rows if row.get("sent") is True]
    result: dict[str, Any] = {
        "total": len(rows),
        "failures": len(sent) - len(succeeded),
        "incomplete": len(rows) - len(sent),
    }
    for name, field in (
        ("prompt_tokens", "input_length"),
        ("output_tokens", "output_length"),
    ):
        values = [
            value
            for row in succeeded
            if not isinstance(value := row.get(name), bool) and isinstance(value, int)
        ]
        stats = _statistics(
            distribution(values, ROW_FIELD_PROVENANCE.get(name, "")), UNITS_COUNT
        )
        if stats is not None:
            result[field] = stats
    return result


def _latency(point: Mapping[str, Any]) -> dict[str, Any] | None:
    block = point.get("latency")
    block = block if isinstance(block, Mapping) else {}
    result = {
        field: stats
        for name, field, units in _LATENCY_FIELDS
        if (stats := _statistics(block.get(name), units)) is not None
    }
    return result or None


def _sweep_seed(sweep: Mapping[str, Any]) -> str:
    request_plan = sweep.get("request_plan")
    return json.dumps(
        [
            sweep.get("started_at_utc"),
            sweep.get("mode"),
            sweep.get("load"),
            sweep.get("workload"),
            (
                request_plan.get("config_hash")
                if isinstance(request_plan, Mapping)
                else None
            ),
        ],
        sort_keys=True,
        default=str,
    )


@dataclass(frozen=True)
class PointReport:
    file_name: str
    report: dict[str, Any]


@dataclass(frozen=True)
class BenchmarkReports:
    points: tuple[PointReport, ...]
    notes: tuple[str, ...]


def point_report(
    sweep: Mapping[str, Any],
    point: Mapping[str, Any],
    *,
    producer_version: str | None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    """One v0.2 report for one sweep point."""
    index = point.get("index")
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ExportError("a sweep point has no index")
    label = str(point.get("label", index))
    rows = _point_rows(point, label)
    succeeded = [row for row in rows if _succeeded(row)]
    seed = _sweep_seed(sweep)
    keywords = ["llmtracefx", "load_sweep", f"point_status:{point.get('status')}"]
    scheduling = point.get("scheduling")
    if isinstance(scheduling, Mapping) and scheduling.get("status") is not None:
        keywords.append(f"scheduling_status:{scheduling['status']}")
    run: dict[str, Any] = {
        "uid": str(uuid.uuid5(_UID_NAMESPACE, f"{seed}/{index}")),
        "eid": str(uuid.uuid5(_UID_NAMESPACE, seed)),
        "description": f"LLMTraceFX load sweep point {label}",
        "keywords": keywords,
    }
    context = point.get("load_context")
    started = context.get("started_at_utc") if isinstance(context, Mapping) else None
    if isinstance(started, str) and started:
        run["time"] = {"start": started}
    aggregate: dict[str, Any] = {"requests": _requests(rows, succeeded)}
    if (latency := _latency(point)) is not None:
        aggregate["latency"] = latency
    if (throughput := _throughput(point, succeeded)) is not None:
        aggregate["throughput"] = throughput
    report: dict[str, Any] = {
        "kind": REPORT_KIND,
        "version": REPORT_VERSION,
        "run": run,
    }
    if producer_version is not None:
        report["producer"] = {"name": PRODUCER_NAME, "version": producer_version}
    load = _load(sweep, point, succeeded)
    if load is not None:
        report["scenario"] = {"load": load}
    elif notes is not None:
        notes.append(
            f"point {label}: scenario.load is left out because it requires "
            "input_seq_len and not every succeeded request reported prompt tokens"
        )
    report["results"] = {"request_performance": {"aggregate": aggregate}}
    return report


def check_sweep(sweep: Any, source: Path | str) -> Mapping[str, Any]:
    if not isinstance(sweep, Mapping):
        raise ExportError(f"{source} must contain a JSON object")
    kind = sweep.get("kind")
    if kind == SWEEP_PLAN_KIND:
        raise ExportError(
            f"{source} is a sweep plan from --dry-run; it sent no requests"
        )
    if kind != SWEEP_KIND:
        raise ExportError(
            f"{source} is not a load sweep ({SWEEP_KIND}). Single-request "
            "records have no shared offered load, which a Benchmark Report "
            "describes; export a sweep.json instead"
        )
    if sweep.get("schema_version") != SWEEP_SCHEMA_VERSION:
        raise ExportError(
            f"{source} has sweep schema_version {sweep.get('schema_version')!r}; "
            f"this exporter reads {SWEEP_SCHEMA_VERSION}"
        )
    points = sweep.get("points")
    if not isinstance(points, list) or not points:
        raise ExportError(f"{source} has no completed points")
    if not all(isinstance(point, Mapping) for point in points):
        raise ExportError(f"{source} has a point that is not a JSON object")
    return sweep


def _sweep_notes(sweep: Mapping[str, Any]) -> list[str]:
    summary = sweep.get("summary")
    summary = summary if isinstance(summary, Mapping) else {}
    notes: list[str] = []
    if summary.get("interrupted") or summary.get("finished") is False:
        notes.append(
            f"the sweep did not finish; {len(sweep['points'])} of "
            f"{summary.get('planned_points')} planned points are exported"
        )
    for key, text in (
        ("incomplete_points", "points with unsent requests"),
        ("points_with_failures", "points with failed requests"),
        ("degraded_points", "points where client scheduling was degraded"),
    ):
        labels = summary.get(key)
        if isinstance(labels, list) and labels:
            notes.append(f"{text}: {', '.join(map(str, labels))}")
    return notes


def build_benchmark_reports(
    sweep: Any, *, source: Path | str = "sweep"
) -> BenchmarkReports:
    """One v0.2 report per completed point, in point order, with plain notes."""
    checked = check_sweep(sweep, source)
    version = llmtracefx_version()
    notes = _sweep_notes(checked)
    points: list[PointReport] = []
    names: set[str] = set()
    for point in checked["points"]:
        report = point_report(checked, point, producer_version=version, notes=notes)
        name = REPORT_FILE_PATTERN.format(index=point["index"])
        if name in names:
            raise ExportError(f"{source} has two points with index {point['index']}")
        names.add(name)
        points.append(PointReport(name, report))
    return BenchmarkReports(tuple(points), tuple(notes))


def read_sweep(path: Path) -> Any:
    """Parse ``path``, or ``sweep.json`` inside it when it is a directory."""
    return read_json_artifact(path / SWEEP_FILE_NAME if path.is_dir() else path)


def render_report(report: Mapping[str, Any]) -> str:
    return json.dumps(report, indent=2, allow_nan=False) + "\n"
