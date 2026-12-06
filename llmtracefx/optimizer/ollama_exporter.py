"""``ollama-exporter``: a metrics proxy in front of one Ollama server.

Ollama serves no metrics endpoint
(`ollama/ollama#3144 <https://github.com/ollama/ollama/issues/3144>`_).
Its native API reports the server's own timers on the final chunk of every
``/api/chat`` and ``/api/generate`` response, which ``collect-ollama``
already reads. This proxy forwards every request to Ollama, passes the
response back byte for byte, reads those final chunks as they go by with the
same decoder as ``collect-ollama``, and serves what it saw as Prometheus
text. It can also push the same numbers as OTLP/HTTP JSON.

What it counts, and what it does not:

* Only requests sent through the proxy. A client that talks to Ollama
  directly is invisible to it, and nothing is estimated for that traffic.
* Ollama's own durations and token counts from the done chunk, labelled
  ``provider_reported`` with source ``ollama_metrics`` as in
  ``collect-ollama``. A field Ollama left out (most are ``omitempty``) is
  not observed; it is never recorded as zero.
* The proxy's own time to the first output chunk of a streamed response,
  labelled ``measured_wall_clock``: from starting to send the request to
  Ollama to the first chunk with content, thinking or a tool call.
* The HTTP status of every response Ollama returned, and every request
  that did not end in a complete response.

The OpenAI-compatible ``/v1`` routes are forwarded as well, but Ollama sends
no timers there, so they are counted by status only.
"""

from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import math
import re
import signal
import socket
import ssl
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from typing import Any, TextIO
from urllib.parse import SplitResult, unquote

from .collectors.ollama import (
    API_PATHS,
    FIELD_DEFINITIONS,
    VERSION_PATH,
    NDJSONDecodeError,
    NDJSONDecoder,
    OllamaStream,
    _label,
    parse_server_metrics,
)
from .collectors.openai_api import (
    FAILURE_PROVIDER_ERROR,
    FAILURE_STREAM_DECODE,
    OpenAIStreamCollectorError,
    parse_endpoint,
)
from .collectors.server_reported import PROVENANCE, SOURCE_OLLAMA
from .schema import MetricProvenance

DEFAULT_UPSTREAM = "http://127.0.0.1:11434"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11435
DEFAULT_METRICS_PATH = "/metrics"
DEFAULT_TIMEOUT_SECONDS = 600.0
DEFAULT_OTLP_INTERVAL_SECONDS = 60.0
SERVICE_NAME = "llmtracefx-ollama-exporter"
SCOPE_NAME = "llmtracefx.optimizer.ollama_exporter"
PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

ROUTE_OTHER = "other"
ROUTES: Mapping[str, str] = {path: api for api, path in API_PATHS.items()}
"""Request paths whose done chunks are read, to the route label."""
DONE_REASONS = frozenset({"stop", "length", "load", "unload"})
"""``done_reason`` values kept as labels; any other is counted as ``other``."""
UNKNOWN_MODEL = "unknown"
OTHER_MODEL = "other"
MAX_MODEL_LABELS = 100
"""Distinct ``model`` values kept; later ones are counted as ``other``."""
_DEFAULT_HOST = "registry.ollama.ai/"
_DEFAULT_NAMESPACE = "library/"

WALL_CLOCK = MetricProvenance.MEASURED_WALL_CLOCK.value
PROXY_SOURCE = "ollama_exporter_clock"

FAILURE_UPSTREAM_UNREACHABLE = "upstream_unreachable"
FAILURE_UPSTREAM_ERROR = "upstream_error"
FAILURE_CLIENT_CLOSED = "client_closed"
FAILURE_STREAM_ERROR = "stream_error"
FAILURE_STREAM_UNREADABLE = "stream_decode"
FAILURE_STREAM_TRUNCATED = "stream_truncated"

_SECONDS_BOUNDS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
)
_READ_SIZE = 64 * 1024
_MAX_CHUNK_LINE = 4096
_MAX_OTLP_RESPONSE_BYTES = 64 * 1024
_VERSION_PROBE_TIMEOUT_SECONDS = 5.0
_OTLP_TIMEOUT_SECONDS = 10.0
_NS_PER_SECOND = 1_000_000_000
_CONTENT_LENGTH = re.compile(r"[0-9]{1,18}")
_CHUNK_SIZE = re.compile(rb"[0-9A-Fa-f]{1,16}")
_METRICS_PATH = re.compile(r"/[A-Za-z0-9._~-]+(?:/[A-Za-z0-9._~-]+)*")
_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
"""RFC 9110 section 7.6.1 connection-specific fields, never forwarded."""
_REQUEST_DROPPED = _HOP_BY_HOP | {"host", "content-length", "expect"}
_RESPONSE_DROPPED = _HOP_BY_HOP | {"content-length"}


class ExporterError(ValueError):
    """The exporter cannot be configured as asked."""


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _checked_url(value: str, flag: str) -> SplitResult:
    """Validate an http(s) URL without echoing anything it might carry.

    Plain http is allowed for any host: Ollama serves only plain HTTP, and
    the proxy sends no credentials of its own.
    """
    if not value:
        raise ExporterError(f"{flag} must not be empty")
    try:
        parts = parse_endpoint(value)
    except OpenAIStreamCollectorError as exc:
        raise ExporterError(str(exc).replace("endpoint", flag)) from None
    if parts.scheme not in ("http", "https"):
        raise ExporterError(f"{flag} must use http or https")
    if not parts.hostname:
        raise ExporterError(f"{flag} must include a host")
    if parts.username is not None or parts.password is not None:
        raise ExporterError(f"{flag} must not embed credentials")
    if parts.query or parts.fragment:
        raise ExporterError(f"{flag} must not contain a query or fragment")
    return parts


@dataclass(frozen=True)
class ExporterSettings:
    """Where the proxy listens, where it forwards and what it exports.

    ``upstream`` is the Ollama server root; a path prefix, for an Ollama
    behind another proxy, is kept and every request path is appended to it.
    ``port`` 0 picks a free port.
    """

    upstream: str = DEFAULT_UPSTREAM
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    allow_remote: bool = False
    metrics_path: str = DEFAULT_METRICS_PATH
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    otlp_endpoint: str | None = None
    otlp_interval_seconds: float = DEFAULT_OTLP_INTERVAL_SECONDS

    def __post_init__(self) -> None:
        parts = _checked_url(self.upstream, "--upstream")
        path = parts.path.rstrip("/")
        if path.endswith(("/api", "/v1")) or any(
            path.endswith(suffix) for suffix in API_PATHS.values()
        ):
            raise ExporterError(
                "--upstream must be the Ollama server root, like "
                f"{DEFAULT_UPSTREAM}, not an API path"
            )
        if not self.host:
            raise ExporterError("--host must not be empty")
        if not self.allow_remote and not _is_loopback(self.host):
            raise ExporterError(
                f"--host {self.host} is not a loopback address. Ollama has no "
                "authentication, so anyone who can reach the proxy can use the "
                "model server and read its metrics; pass --allow-remote to "
                "listen there anyway"
            )
        if isinstance(self.port, bool) or not 0 <= self.port <= 65535:
            raise ExporterError("--port must be an integer from 0 to 65535")
        if not _METRICS_PATH.fullmatch(self.metrics_path):
            raise ExporterError(
                "--metrics-path must be a plain absolute path such as /metrics"
            )
        first = self.metrics_path.split("/")[1]
        if first in ("api", "v1"):
            raise ExporterError(
                "--metrics-path must not be under /api or /v1, where it would "
                "hide an Ollama route"
            )
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ExporterError("--timeout must be a positive number of seconds")
        if self.otlp_endpoint is not None:
            otlp = _checked_url(self.otlp_endpoint, "--otlp-endpoint")
            if otlp.path in ("", "/"):
                raise ExporterError(
                    "--otlp-endpoint must be the full metrics URL, like "
                    "http://127.0.0.1:4318/v1/metrics"
                )
        if (
            not math.isfinite(self.otlp_interval_seconds)
            or self.otlp_interval_seconds < 1
        ):
            raise ExporterError("--otlp-interval must be at least 1 second")

    @property
    def upstream_parts(self) -> SplitResult:
        return parse_endpoint(self.upstream)

    @property
    def upstream_prefix(self) -> str:
        return self.upstream_parts.path.rstrip("/")

    @property
    def upstream_root(self) -> str:
        return self.upstream.rstrip("/")


# --- Metrics -----------------------------------------------------------------


@dataclass(frozen=True)
class MetricSpec:
    """One metric family, named for both Prometheus and OTLP."""

    prometheus_name: str
    otlp_name: str | None
    kind: str
    unit: str
    help: str
    labels: tuple[str, ...]


_NATIVE_LABELS = ("route", "model", "done_reason", "provenance", "source")


def _native_help(field_name: str) -> str:
    return (
        f"Ollama's {field_name}: {FIELD_DEFINITIONS[field_name]}. Reported by "
        "Ollama on the done chunk of requests sent through this proxy; a done "
        "chunk without the field adds nothing."
    )


EXPORTER_INFO = MetricSpec(
    "llmtracefx_ollama_exporter_info",
    None,
    "gauge",
    "1",
    "Always 1. Every metric here covers only requests sent through this "
    "proxy; traffic sent to Ollama directly is not counted or estimated.",
    ("version", "upstream"),
)
REQUESTS = MetricSpec(
    "llmtracefx_ollama_proxy_requests_total",
    "llmtracefx.ollama.proxy.requests",
    "counter",
    "{request}",
    "Responses Ollama returned through this proxy, by route (chat, generate "
    "or other) and HTTP status.",
    ("route", "code"),
)
FAILURES = MetricSpec(
    "llmtracefx_ollama_proxy_failures_total",
    "llmtracefx.ollama.proxy.failures",
    "counter",
    "{request}",
    "Requests through this proxy that did not end in a complete response: "
    "upstream_unreachable (the proxy answered 502), upstream_error (the "
    "connection to Ollama failed or timed out), client_closed, stream_error "
    "(an error line in a 200 stream), stream_decode (a line that is not a "
    "chunk) and stream_truncated (the body ended before the done chunk).",
    ("route", "reason"),
)
IN_FLIGHT = MetricSpec(
    "llmtracefx_ollama_proxy_in_flight_requests",
    "llmtracefx.ollama.proxy.in_flight",
    "gauge",
    "{request}",
    "Requests this proxy is forwarding now.",
    ("route",),
)
GENERATIONS = MetricSpec(
    "llmtracefx_ollama_generations_total",
    "llmtracefx.ollama.generations",
    "counter",
    "{request}",
    "Done chunks Ollama sent on /api/chat and /api/generate through this "
    "proxy, by the model and done_reason they name (stop, length, load, "
    "unload, or other).",
    _NATIVE_LABELS,
)
TOTAL_DURATION = MetricSpec(
    "llmtracefx_ollama_total_duration_seconds",
    "llmtracefx.ollama.total_duration",
    "histogram",
    "s",
    _native_help("total_duration"),
    _NATIVE_LABELS,
)
LOAD_DURATION = MetricSpec(
    "llmtracefx_ollama_load_duration_seconds",
    "llmtracefx.ollama.load_duration",
    "histogram",
    "s",
    _native_help("load_duration"),
    _NATIVE_LABELS,
)
PROMPT_EVAL_DURATION = MetricSpec(
    "llmtracefx_ollama_prompt_eval_duration_seconds",
    "llmtracefx.ollama.prompt_eval_duration",
    "histogram",
    "s",
    _native_help("prompt_eval_duration"),
    _NATIVE_LABELS,
)
EVAL_DURATION = MetricSpec(
    "llmtracefx_ollama_eval_duration_seconds",
    "llmtracefx.ollama.eval_duration",
    "histogram",
    "s",
    _native_help("eval_duration"),
    _NATIVE_LABELS,
)
PROMPT_TOKENS = MetricSpec(
    "llmtracefx_ollama_prompt_tokens_total",
    "llmtracefx.ollama.prompt_tokens",
    "counter",
    "{token}",
    _native_help("prompt_eval_count"),
    _NATIVE_LABELS,
)
PROMPT_CACHED_TOKENS = MetricSpec(
    "llmtracefx_ollama_prompt_cached_tokens_total",
    "llmtracefx.ollama.prompt_cached_tokens",
    "counter",
    "{token}",
    _native_help("prompt_eval_cached_count"),
    _NATIVE_LABELS,
)
GENERATED_TOKENS = MetricSpec(
    "llmtracefx_ollama_generated_tokens_total",
    "llmtracefx.ollama.generated_tokens",
    "counter",
    "{token}",
    _native_help("eval_count"),
    _NATIVE_LABELS,
)
MALFORMED_FIELDS = MetricSpec(
    "llmtracefx_ollama_malformed_fields_total",
    "llmtracefx.ollama.malformed_fields",
    "counter",
    "{field}",
    "Done-chunk timer or count fields that were not a non-negative integer, "
    "left out of every other metric.",
    ("route", "field"),
)
TIME_TO_FIRST_CHUNK = MetricSpec(
    "llmtracefx_ollama_proxy_time_to_first_chunk_seconds",
    "llmtracefx.ollama.proxy.time_to_first_chunk",
    "histogram",
    "s",
    "Measured by this proxy on its own clock: from starting to send a "
    "streamed /api/chat or /api/generate request to Ollama to the first chunk "
    "with content, thinking or a tool call, for streams that reached their "
    "done chunk. Includes any model load.",
    ("route", "model", "provenance", "source"),
)
OTLP_PUSH_FAILURES = MetricSpec(
    "llmtracefx_ollama_otlp_push_failures_total",
    None,
    "counter",
    "{push}",
    "OTLP pushes that failed: unreachable, or an http_status other than 2xx.",
    ("reason",),
)
SPECS: tuple[MetricSpec, ...] = (
    EXPORTER_INFO,
    REQUESTS,
    FAILURES,
    IN_FLIGHT,
    GENERATIONS,
    TOTAL_DURATION,
    LOAD_DURATION,
    PROMPT_EVAL_DURATION,
    EVAL_DURATION,
    PROMPT_TOKENS,
    PROMPT_CACHED_TOKENS,
    GENERATED_TOKENS,
    MALFORMED_FIELDS,
    TIME_TO_FIRST_CHUNK,
    OTLP_PUSH_FAILURES,
)
_DURATION_SPECS: Mapping[str, MetricSpec] = {
    "total_duration": TOTAL_DURATION,
    "load_duration": LOAD_DURATION,
    "prompt_eval_duration": PROMPT_EVAL_DURATION,
    "eval_duration": EVAL_DURATION,
}
_COUNT_SPECS: Mapping[str, MetricSpec] = {
    "prompt_eval_count": PROMPT_TOKENS,
    "prompt_eval_cached_count": PROMPT_CACHED_TOKENS,
    "eval_count": GENERATED_TOKENS,
}
_OTLP_ATTRIBUTES: Mapping[str, str] = {
    "route": "llmtracefx.ollama.route",
    "code": "http.response.status_code",
    "reason": "error.type",
    "model": "gen_ai.response.model",
    "done_reason": "llmtracefx.ollama.done_reason",
    "provenance": "llmtracefx.provenance",
    "source": "llmtracefx.source",
    "field": "llmtracefx.ollama.field",
}


@dataclass
class _Histogram:
    counts: list[int] = field(default_factory=lambda: [0] * (len(_SECONDS_BOUNDS) + 1))
    total: float = 0.0
    count: int = 0
    minimum: float = math.inf
    maximum: float = -math.inf

    def observe(self, value: float) -> None:
        index = 0
        while index < len(_SECONDS_BOUNDS) and value > _SECONDS_BOUNDS[index]:
            index += 1
        self.counts[index] += 1
        self.total += value
        self.count += 1
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)

    def copy(self) -> _Histogram:
        return _Histogram(
            list(self.counts), self.total, self.count, self.minimum, self.maximum
        )


_Series = dict[tuple[str, ...], int | _Histogram]


def llmtracefx_version() -> str:
    try:
        return metadata.version("llmtracefx")
    except metadata.PackageNotFoundError:
        return "unknown"


def canonical_model(value: Any) -> str | None:
    """One spelling per model, as Ollama resolves names.

    Ollama echoes the request's model name, matches it case-insensitively,
    ignores any ``scheme://`` and fills in the default host, the ``library``
    namespace and the ``latest`` tag, so ``Llama3.2``, ``llama3.2:latest``
    and ``https://registry.ollama.ai/library/llama3.2`` all run
    ``llama3.2:latest``.
    """
    if not isinstance(value, str) or not value:
        return None
    name = value[:512].lower()
    name = name.partition("://")[2] or name
    name = name.removeprefix(_DEFAULT_HOST)
    if name.startswith(_DEFAULT_NAMESPACE) and name.count("/") == 1:
        name = name.removeprefix(_DEFAULT_NAMESPACE)
    if ":" not in name.rsplit("/", 1)[-1]:
        name += ":latest"
    return _label(name)


def _escapes_prefix(target: str) -> bool:
    """Whether a gateway could resolve ``target`` above its first segment.

    Refuses a fragment (nginx ends the path at ``..#`` as at ``../``), dot
    segments (and Tomcat's ``..;``), backslashes, and slashes or backslashes
    that are percent-encoded. Decodes once, in linear time, and refuses any
    ``%`` left over, so a second decoding cannot change the path. Ollama's
    API uses none of these.
    """
    if "#" in target:
        return True
    path = target.split("?", 1)[0]
    lowered = path.lower()
    if "%2f" in lowered or "%5c" in lowered:
        return True
    decoded = unquote(path)
    if "%" in decoded or "\\" in decoded or ";" in decoded:
        return True
    return any(segment in (".", "..") for segment in decoded.split("/"))


class MetricsRegistry:
    """Every series the proxy has seen, guarded by one lock."""

    def __init__(self, *, upstream: str, clock_ns: Callable[[], int] = time.time_ns):
        self._lock = threading.Lock()
        self._series: dict[str, _Series] = {spec.prometheus_name: {} for spec in SPECS}
        self.start_time_ns = clock_ns()
        self._clock_ns = clock_ns
        self._models: set[str] = set()
        self.upstream = upstream
        self._series[EXPORTER_INFO.prometheus_name][
            (llmtracefx_version(), upstream)
        ] = 1

    @staticmethod
    def _key(spec: MetricSpec, labels: Mapping[str, str]) -> tuple[str, ...]:
        if set(labels) != set(spec.labels):
            raise ValueError(f"{spec.prometheus_name} takes labels {spec.labels}")
        return tuple(labels[name] for name in spec.labels)

    def add(self, spec: MetricSpec, labels: Mapping[str, str], amount: int = 1) -> None:
        if spec.kind == "histogram":
            raise ValueError(f"{spec.prometheus_name} is a histogram")
        key = self._key(spec, labels)
        with self._lock:
            series = self._series[spec.prometheus_name]
            current = series.get(key, 0)
            assert isinstance(current, int)
            series[key] = current + amount

    def observe(
        self, spec: MetricSpec, labels: Mapping[str, str], value: float
    ) -> None:
        if spec.kind != "histogram":
            raise ValueError(f"{spec.prometheus_name} is not a histogram")
        key = self._key(spec, labels)
        with self._lock:
            series = self._series[spec.prometheus_name]
            histogram = series.get(key)
            if histogram is None:
                histogram = series[key] = _Histogram()
            assert isinstance(histogram, _Histogram)
            histogram.observe(value)

    def snapshot(self) -> dict[str, _Series]:
        with self._lock:
            return {
                name: {
                    key: value.copy() if isinstance(value, _Histogram) else value
                    for key, value in series.items()
                }
                for name, series in self._series.items()
            }

    def model_label(self, value: Any) -> str:
        """``value`` as a canonical model name, within the label budget."""
        model = canonical_model(value)
        if model is None:
            return UNKNOWN_MODEL
        with self._lock:
            if model in self._models:
                return model
            if len(self._models) >= MAX_MODEL_LABELS:
                return OTHER_MODEL
            self._models.add(model)
            return model

    def record_done(
        self, route: str, final: Mapping[str, Any], first_chunk_seconds: float | None
    ) -> None:
        """Record one done chunk, and the proxy's first-chunk time if any."""
        model = self.model_label(final.get("model"))
        reason = final.get("done_reason")
        done_reason = (
            reason if isinstance(reason, str) and reason in DONE_REASONS else "other"
        )
        labels = {
            "route": route,
            "model": model,
            "done_reason": done_reason,
            "provenance": PROVENANCE,
            "source": SOURCE_OLLAMA,
        }
        metrics = parse_server_metrics(final)
        self.add(GENERATIONS, labels)
        for name, spec in _DURATION_SPECS.items():
            value = metrics.raw.get(name)
            if value is not None:
                self.observe(spec, labels, value / _NS_PER_SECOND)
        for name, spec in _COUNT_SPECS.items():
            value = metrics.raw.get(name)
            if value is not None:
                self.add(spec, labels, value)
        for name in metrics.malformed_fields:
            self.add(MALFORMED_FIELDS, {"route": route, "field": name})
        if first_chunk_seconds is not None:
            self.observe(
                TIME_TO_FIRST_CHUNK,
                {
                    "route": route,
                    "model": model,
                    "provenance": WALL_CLOCK,
                    "source": PROXY_SOURCE,
                },
                first_chunk_seconds,
            )

    def render_prometheus(self) -> str:
        snapshot = self.snapshot()
        lines: list[str] = []
        for spec in SPECS:
            series = snapshot[spec.prometheus_name]
            if not series:
                continue
            lines.append(f"# HELP {spec.prometheus_name} {_escape_help(spec.help)}")
            lines.append(f"# TYPE {spec.prometheus_name} {spec.kind}")
            for key in sorted(series):
                value = series[key]
                pairs = list(zip(spec.labels, key, strict=True))
                if isinstance(value, _Histogram):
                    base = spec.prometheus_name
                    cumulative = 0
                    for bound, count in zip(
                        (*_SECONDS_BOUNDS, math.inf), value.counts, strict=True
                    ):
                        cumulative += count
                        le = "+Inf" if math.isinf(bound) else repr(bound)
                        lines.append(
                            f"{base}_bucket{_labels([*pairs, ('le', le)])} {cumulative}"
                        )
                    lines.append(f"{base}_sum{_labels(pairs)} {_number(value.total)}")
                    lines.append(f"{base}_count{_labels(pairs)} {value.count}")
                else:
                    lines.append(f"{spec.prometheus_name}{_labels(pairs)} {value}")
        return "\n".join(lines) + "\n"

    def render_otlp(self) -> dict[str, Any]:
        """Every series as one cumulative OTLP/JSON ``MetricsData`` object."""
        snapshot = self.snapshot()
        now = str(self._clock_ns())
        start = str(self.start_time_ns)
        metrics: list[dict[str, Any]] = []
        for spec in SPECS:
            series = snapshot[spec.prometheus_name]
            if spec.otlp_name is None or not series:
                continue
            points: list[dict[str, Any]] = []
            for key in sorted(series):
                value = series[key]
                point: dict[str, Any] = {
                    "attributes": _otlp_attributes(spec, key),
                    "timeUnixNano": now,
                }
                if spec.kind != "gauge":
                    point["startTimeUnixNano"] = start
                if isinstance(value, _Histogram):
                    point.update(
                        count=str(value.count),
                        sum=value.total,
                        bucketCounts=[str(count) for count in value.counts],
                        explicitBounds=list(_SECONDS_BOUNDS),
                        min=value.minimum,
                        max=value.maximum,
                    )
                else:
                    point["asInt"] = str(value)
                points.append(point)
            metric: dict[str, Any] = {
                "name": spec.otlp_name,
                "description": spec.help,
                "unit": spec.unit,
            }
            if spec.kind == "histogram":
                metric["histogram"] = {
                    "dataPoints": points,
                    "aggregationTemporality": 2,
                }
            elif spec.kind == "counter":
                metric["sum"] = {
                    "dataPoints": points,
                    "aggregationTemporality": 2,
                    "isMonotonic": True,
                }
            else:
                metric["gauge"] = {"dataPoints": points}
            metrics.append(metric)
        parts = parse_endpoint(self.upstream)
        resource = [
            _otlp_attribute("service.name", SERVICE_NAME),
            _otlp_attribute("service.version", llmtracefx_version()),
            _otlp_attribute("server.address", parts.hostname or ""),
        ]
        if parts.port is not None:
            resource.append(_otlp_attribute("server.port", parts.port))
        return {
            "resourceMetrics": [
                {
                    "resource": {"attributes": resource},
                    "scopeMetrics": [
                        {
                            "scope": {
                                "name": SCOPE_NAME,
                                "version": llmtracefx_version(),
                            },
                            "metrics": metrics,
                        }
                    ],
                }
            ]
        }


def _escape_help(text: str) -> str:
    return text.replace("\\", "\\\\").replace("\n", "\\n")


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _labels(pairs: list[tuple[str, str]]) -> str:
    if not pairs:
        return ""
    return (
        "{"
        + ",".join(f'{name}="{_escape_label(value)}"' for name, value in pairs)
        + "}"
    )


def _number(value: float) -> str:
    return repr(float(value))


def _otlp_attribute(key: str, value: str | int) -> dict[str, Any]:
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    return {"key": key, "value": {"stringValue": value}}


def _otlp_attributes(spec: MetricSpec, key: tuple[str, ...]) -> list[dict[str, Any]]:
    attributes: list[dict[str, Any]] = []
    for name, value in sorted(
        zip(spec.labels, key, strict=True), key=lambda pair: _OTLP_ATTRIBUTES[pair[0]]
    ):
        otlp_key = _OTLP_ATTRIBUTES[name]
        if name == "code" and value.isdigit():
            attributes.append(_otlp_attribute(otlp_key, int(value)))
        else:
            attributes.append(_otlp_attribute(otlp_key, value))
    return attributes


# --- Proxy -------------------------------------------------------------------


class _ClientGone(Exception):
    """The client's connection failed while the proxy was reading from it."""


class _BadRequest(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class _Framing:
    length: int | None
    chunked: bool = False


class _StreamObserver:
    """Reads a chat or generate response as it passes, never altering it."""

    def __init__(
        self, route: str, start: float, streamed: bool, clock: Callable[[], float]
    ) -> None:
        self.route = route
        self.streamed = streamed
        self.clock = clock
        self.stream = OllamaStream(api=route, start=start)
        self.decoder = NDJSONDecoder()
        self.active = True

    def _handle(self, lines: list[bytes], now: float) -> None:
        for line in lines:
            self.stream.handle(line, now)
            if self.stream.finished:
                self.active = False
                return

    def feed(self, data: bytes) -> None:
        if not self.active:
            return
        try:
            self._handle(self.decoder.feed(data), self.clock())
        except (NDJSONDecodeError, RecursionError):
            self.stream.fail(FAILURE_STREAM_DECODE, "a stream line could not be read")
            self.active = False

    def finish(self, registry: MetricsRegistry) -> None:
        if self.active:
            try:
                self._handle(self.decoder.close(), self.clock())
            except (NDJSONDecodeError, RecursionError):
                self.stream.fail(
                    FAILURE_STREAM_DECODE, "a stream line could not be read"
                )
            self.active = False
        stream = self.stream
        if stream.failure == FAILURE_PROVIDER_ERROR:
            registry.add(
                FAILURES, {"route": self.route, "reason": FAILURE_STREAM_ERROR}
            )
        elif stream.failure is not None:
            registry.add(
                FAILURES, {"route": self.route, "reason": FAILURE_STREAM_UNREADABLE}
            )
        elif stream.final is None:
            registry.add(
                FAILURES, {"route": self.route, "reason": FAILURE_STREAM_TRUNCATED}
            )
        else:
            first = None
            if self.streamed and stream.first_output_at is not None:
                first = max(0.0, stream.first_output_at - stream.start)
            registry.record_done(self.route, stream.final, first)


class OllamaExporterServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        settings: ExporterSettings,
        registry: MetricsRegistry,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.clock = clock
        self.address_family = (
            socket.AF_INET6 if ":" in settings.host else socket.AF_INET
        )
        super().__init__((settings.host, settings.port), _ProxyHandler)

    @property
    def url(self) -> str:
        address = self.server_address
        host = str(address[0])
        port = int(address[1])
        if ":" in host:
            host = f"[{host}]"
        return f"http://{host}:{port}"

    def upstream_connection(self) -> http.client.HTTPConnection:
        parts = self.settings.upstream_parts
        hostname = parts.hostname or ""
        timeout = self.settings.timeout_seconds
        if parts.scheme == "https":
            return http.client.HTTPSConnection(
                hostname,
                parts.port,
                timeout=timeout,
                context=ssl.create_default_context(),
            )
        return http.client.HTTPConnection(hostname, parts.port, timeout=timeout)


def _safe_header(value: str) -> bool:
    return "\r" not in value and "\n" not in value


class _ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: OllamaExporterServer
    server_version = SERVICE_NAME

    def setup(self) -> None:
        self.connection = self.request
        self.connection.settimeout(self.server.settings.timeout_seconds)
        super().setup()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch()

    do_HEAD = do_GET  # noqa: N815
    do_POST = do_GET  # noqa: N815
    do_PUT = do_GET  # noqa: N815
    do_PATCH = do_GET  # noqa: N815
    do_DELETE = do_GET  # noqa: N815
    do_OPTIONS = do_GET  # noqa: N815

    def _dispatch(self) -> None:
        target = self.path
        if not target.startswith("/") or target.startswith("//"):
            self._reply_local(
                400, "the request target must be a path such as /api/chat"
            )
            return
        path = target.split("?", 1)[0]
        if _escapes_prefix(target):
            self._reply_local(
                400, "the path must not hold dot segments or encoded slashes"
            )
            return
        try:
            framing = self._framing()
        except _BadRequest as exc:
            self._reply_local(exc.status, exc.message)
            return
        if path == self.server.settings.metrics_path:
            self._serve_metrics(framing)
            return
        route = ROUTES.get(unquote(path), ROUTE_OTHER)
        registry = self.server.registry
        registry.add(IN_FLIGHT, {"route": route})
        try:
            self._forward(route, target, framing)
        finally:
            registry.add(IN_FLIGHT, {"route": route}, -1)

    def _reply_local(self, status: int, message: str) -> None:
        """Answer without Ollama, and close: any request body is unread."""
        body = json.dumps({"error": f"ollama-exporter: {message}"}).encode()
        self.close_connection = True
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except OSError:
            # The client hung up; the connection is closed either way.
            pass

    def _serve_metrics(self, framing: _Framing) -> None:
        if self.command not in ("GET", "HEAD"):
            self._reply_local(405, "the metrics path accepts GET and HEAD only")
            return
        if framing.chunked or framing.length:
            self.close_connection = True
        body = self.server.registry.render_prometheus().encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", PROMETHEUS_CONTENT_TYPE)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(body)
        except OSError:
            self.close_connection = True

    def _framing(self) -> _Framing:
        encodings = self.headers.get_all("Transfer-Encoding") or []
        lengths = self.headers.get_all("Content-Length") or []
        if encodings:
            if lengths:
                raise _BadRequest(
                    400,
                    "a request must not carry both Content-Length and "
                    "Transfer-Encoding",
                )
            codings = [
                coding.strip().lower()
                for value in encodings
                for coding in value.split(",")
                if coding.strip()
            ]
            if codings != ["chunked"]:
                raise _BadRequest(501, "only the chunked transfer coding is supported")
            return _Framing(None, chunked=True)
        if lengths:
            values = {value.strip() for value in lengths}
            value = values.pop() if len(values) == 1 else ""
            if not _CONTENT_LENGTH.fullmatch(value):
                raise _BadRequest(400, "Content-Length is not one non-negative integer")
            return _Framing(int(value))
        return _Framing(None)

    def _request_headers(self, route: str) -> list[tuple[str, str]]:
        listed = {
            token.strip().lower()
            for value in self.headers.get_all("Connection") or []
            for token in value.split(",")
        }
        headers = [("Host", self.server.settings.upstream_parts.netloc)]
        for name, value in self.headers.items():
            lowered = name.lower()
            if lowered in _REQUEST_DROPPED or lowered in listed:
                continue
            # A compressed stream could not be read; Ollama never compresses,
            # but a proxy in front of it might.
            if route != ROUTE_OTHER and lowered == "accept-encoding":
                continue
            headers.append((name, value))
        return headers

    def _client_read(self, size: int) -> bytes:
        try:
            data = self.rfile.read(size)
        except OSError:
            raise _ClientGone from None
        if not data:
            raise _ClientGone
        return data

    def _client_line(self) -> bytes:
        try:
            line = self.rfile.readline(_MAX_CHUNK_LINE + 1)
        except OSError:
            raise _ClientGone from None
        if not line:
            raise _ClientGone
        if len(line) > _MAX_CHUNK_LINE or not line.endswith(b"\n"):
            raise _BadRequest(400, "the chunked request body is malformed")
        return line

    def _chunked_body(self) -> Iterator[bytes]:
        while True:
            size_text = self._client_line().split(b";", 1)[0].strip()
            if not _CHUNK_SIZE.fullmatch(size_text):
                raise _BadRequest(400, "the chunked request body is malformed")
            remaining = int(size_text, 16)
            if remaining == 0:
                while self._client_line() not in (b"\r\n", b"\n"):
                    pass
                return
            while remaining:
                data = self._client_read(min(remaining, _READ_SIZE))
                remaining -= len(data)
                yield data
            if self._client_line() not in (b"\r\n", b"\n"):
                raise _BadRequest(400, "the chunked request body is malformed")

    def _send_body(
        self, connection: http.client.HTTPConnection, framing: _Framing
    ) -> None:
        if framing.chunked:
            for data in self._chunked_body():
                connection.send(b"%x\r\n%b\r\n" % (len(data), data))
            connection.send(b"0\r\n\r\n")
            return
        remaining = framing.length or 0
        while remaining:
            data = self._client_read(min(remaining, _READ_SIZE))
            remaining -= len(data)
            connection.send(data)

    def _forward(self, route: str, target: str, framing: _Framing) -> None:
        server = self.server
        registry = server.registry
        connection = server.upstream_connection()
        try:
            try:
                connection.connect()
            except OSError:
                registry.add(
                    FAILURES, {"route": route, "reason": FAILURE_UPSTREAM_UNREACHABLE}
                )
                self._reply_local(
                    502,
                    f"Ollama could not be reached at {server.settings.upstream_root}",
                )
                return
            start = server.clock()
            try:
                connection.putrequest(
                    self.command,
                    server.settings.upstream_prefix + target,
                    skip_host=True,
                    skip_accept_encoding=True,
                )
                for name, value in self._request_headers(route):
                    connection.putheader(name, value)
                if framing.chunked:
                    connection.putheader("Transfer-Encoding", "chunked")
                elif framing.length is not None:
                    connection.putheader("Content-Length", str(framing.length))
                connection.endheaders()
                self._send_body(connection, framing)
                response = connection.getresponse()
            except _ClientGone:
                registry.add(
                    FAILURES, {"route": route, "reason": FAILURE_CLIENT_CLOSED}
                )
                self.close_connection = True
                return
            except _BadRequest as exc:
                self._reply_local(exc.status, exc.message)
                return
            except (ValueError, http.client.InvalidURL):
                self._reply_local(400, "a request header could not be forwarded")
                return
            except (OSError, http.client.HTTPException) as exc:
                registry.add(
                    FAILURES, {"route": route, "reason": FAILURE_UPSTREAM_ERROR}
                )
                timed_out = isinstance(exc, TimeoutError)
                self._reply_local(
                    504 if timed_out else 502,
                    (
                        "Ollama did not answer in time"
                        if timed_out
                        else "the connection to Ollama failed before a response"
                    ),
                )
                return
            self._relay(route, response, start)
        finally:
            connection.close()

    def _relay(
        self, route: str, response: http.client.HTTPResponse, start: float
    ) -> None:
        registry = self.server.registry
        status = response.status
        registry.add(REQUESTS, {"route": route, "code": str(status)})
        no_body = self.command == "HEAD" or status in (204, 304) or status < 200
        listed = {
            token.strip().lower()
            for value in response.headers.get_all("Connection") or []
            for token in value.split(",")
        }
        observer: _StreamObserver | None = None
        if route != ROUTE_OTHER and status == 200 and not no_body:
            content_type = response.getheader("Content-Type") or ""
            streamed = (
                content_type.split(";")[0].strip().lower() == "application/x-ndjson"
            )
            observer = _StreamObserver(route, start, streamed, self.server.clock)
        chunked_out = False
        declared: int | None = None
        relayed = 0
        try:
            self.send_response_only(status, response.reason)
            for name, value in response.getheaders():
                lowered = name.lower()
                if lowered in _RESPONSE_DROPPED or lowered in listed:
                    continue
                if _safe_header(name) and _safe_header(value):
                    self.send_header(name, value)
            if no_body:
                length = response.getheader("Content-Length")
                if (
                    self.command == "HEAD"
                    and length is not None
                    and _safe_header(length)
                ):
                    self.send_header("Content-Length", length)
                self.end_headers()
                return
            declared = None if response.chunked else response.length
            if declared is not None:
                self.send_header("Content-Length", str(declared))
            elif self.request_version == "HTTP/1.1":
                self.send_header("Transfer-Encoding", "chunked")
                chunked_out = True
            else:
                self.send_header("Connection", "close")
            self.end_headers()
        except OSError:
            registry.add(FAILURES, {"route": route, "reason": FAILURE_CLIENT_CLOSED})
            self.close_connection = True
            return
        while True:
            try:
                data = response.read1(_READ_SIZE)
            except (OSError, http.client.HTTPException):
                registry.add(
                    FAILURES, {"route": route, "reason": FAILURE_UPSTREAM_ERROR}
                )
                self.close_connection = True
                return
            if not data:
                break
            relayed += len(data)
            if observer is not None:
                observer.feed(data)
            try:
                if chunked_out:
                    self.wfile.write(b"%x\r\n%b\r\n" % (len(data), data))
                else:
                    self.wfile.write(data)
            except OSError:
                registry.add(
                    FAILURES, {"route": route, "reason": FAILURE_CLIENT_CLOSED}
                )
                self.close_connection = True
                return
        if declared is not None and relayed != declared:
            # http.client ends a short Content-Length body without an error.
            registry.add(FAILURES, {"route": route, "reason": FAILURE_UPSTREAM_ERROR})
            self.close_connection = True
            return
        if chunked_out:
            try:
                self.wfile.write(b"0\r\n\r\n")
            except OSError:
                registry.add(
                    FAILURES, {"route": route, "reason": FAILURE_CLIENT_CLOSED}
                )
                self.close_connection = True
                return
        if observer is not None:
            observer.finish(registry)


# --- OTLP push ---------------------------------------------------------------


class OtlpPusher:
    """POSTs the registry as OTLP/HTTP JSON; a failure never stops the proxy."""

    def __init__(
        self, endpoint: str, registry: MetricsRegistry, err: TextIO | None = None
    ) -> None:
        self.parts = parse_endpoint(endpoint)
        self.endpoint = endpoint
        self.registry = registry
        self.err = err
        self.failing = False

    def push(self) -> bool:
        body = json.dumps(self.registry.render_otlp(), separators=(",", ":")).encode()
        parts = self.parts
        connection: http.client.HTTPConnection
        if parts.scheme == "https":
            connection = http.client.HTTPSConnection(
                parts.hostname or "",
                parts.port,
                timeout=_OTLP_TIMEOUT_SECONDS,
                context=ssl.create_default_context(),
            )
        else:
            connection = http.client.HTTPConnection(
                parts.hostname or "", parts.port, timeout=_OTLP_TIMEOUT_SECONDS
            )
        reason: str | None = None
        detail = ""
        try:
            connection.request(
                "POST",
                parts.path,
                body=body,
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            response.read(_MAX_OTLP_RESPONSE_BYTES)
            if not 200 <= response.status < 300:
                reason, detail = "http_status", f"HTTP {response.status}"
        except (OSError, http.client.HTTPException) as exc:
            reason, detail = "unreachable", type(exc).__name__
        finally:
            connection.close()
        if reason is not None:
            self.registry.add(OTLP_PUSH_FAILURES, {"reason": reason})
            if not self.failing and self.err is not None:
                print(
                    f"ollama-exporter: OTLP push to {self.endpoint} failed "
                    f"({detail}); retrying each interval",
                    file=self.err,
                    flush=True,
                )
            self.failing = True
            return False
        if self.failing and self.err is not None:
            print(
                f"ollama-exporter: OTLP push to {self.endpoint} recovered",
                file=self.err,
                flush=True,
            )
        self.failing = False
        return True


# --- Running -----------------------------------------------------------------


def probe_upstream_version(settings: ExporterSettings) -> str | None:
    """Ollama's version from ``/api/version``, or None if it did not answer."""
    parts = settings.upstream_parts
    connection: http.client.HTTPConnection
    if parts.scheme == "https":
        connection = http.client.HTTPSConnection(
            parts.hostname or "",
            parts.port,
            timeout=_VERSION_PROBE_TIMEOUT_SECONDS,
            context=ssl.create_default_context(),
        )
    else:
        connection = http.client.HTTPConnection(
            parts.hostname or "", parts.port, timeout=_VERSION_PROBE_TIMEOUT_SECONDS
        )
    try:
        connection.request("GET", settings.upstream_prefix + VERSION_PATH)
        response = connection.getresponse()
        body = response.read(_MAX_OTLP_RESPONSE_BYTES)
        if response.status != 200:
            return None
        payload = json.loads(body)
    except (OSError, http.client.HTTPException, ValueError, RecursionError):
        return None
    finally:
        connection.close()
    if not isinstance(payload, dict):
        return None
    version = _label(payload.get("version"), 64)
    return None if version is None else "".join(c for c in version if c.isprintable())


@dataclass
class RunningExporter:
    server: OllamaExporterServer
    registry: MetricsRegistry
    pusher: OtlpPusher | None
    _stop: threading.Event = field(default_factory=threading.Event)
    _threads: list[threading.Thread] = field(default_factory=list)

    @property
    def url(self) -> str:
        return self.server.url

    def close(self) -> None:
        """Stop accepting requests, then push the final OTLP state once."""
        self.server.shutdown()
        self.server.server_close()
        self._stop.set()
        for thread in self._threads:
            thread.join()
        if self.pusher is not None:
            self.pusher.push()


def start_exporter(
    settings: ExporterSettings,
    *,
    err: TextIO | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> RunningExporter:
    """Bind and serve in background threads. Raises OSError if it cannot bind."""
    registry = MetricsRegistry(upstream=settings.upstream_root)
    server = OllamaExporterServer(settings, registry, clock=clock)
    pusher = (
        OtlpPusher(settings.otlp_endpoint, registry, err)
        if settings.otlp_endpoint is not None
        else None
    )
    running = RunningExporter(server, registry, pusher)
    serving = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.1},
        name="ollama-exporter",
        daemon=True,
    )
    serving.start()
    running._threads.append(serving)
    if pusher is not None:
        interval = settings.otlp_interval_seconds

        def push_loop() -> None:
            while not running._stop.wait(interval):
                pusher.push()

        pushing = threading.Thread(
            target=push_loop, name="ollama-exporter-otlp", daemon=True
        )
        pushing.start()
        running._threads.append(pushing)
    return running


def run_exporter(
    settings: ExporterSettings,
    *,
    out: TextIO = sys.stdout,
    err: TextIO = sys.stderr,
    stop: threading.Event | None = None,
) -> int:
    """Serve until SIGINT or SIGTERM (or ``stop``). Returns the exit code."""
    version = probe_upstream_version(settings)
    try:
        running = start_exporter(settings, err=err)
    except OSError as exc:
        print(
            f"ollama-exporter: could not listen on {settings.host}:{settings.port}: "
            f"{exc.strerror or type(exc).__name__}",
            file=err,
        )
        return 1
    stop = stop or threading.Event()
    previous: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for number in (int(signal.SIGINT), int(signal.SIGTERM)):
            previous[number] = signal.signal(number, lambda *_: stop.set())
    url = running.url
    upstream = settings.upstream_root
    if version is None:
        print(
            f"ollama-exporter: Ollama did not answer at {upstream}; requests get "
            "HTTP 502 until it does",
            file=err,
        )
        print(f"ollama-exporter: forwarding {url} to {upstream}", file=out)
    else:
        print(
            f"ollama-exporter: forwarding {url} to Ollama {version} at {upstream}",
            file=out,
        )
    if not _is_loopback(settings.host):
        print(
            f"ollama-exporter: listening on {settings.host}; anyone who can reach "
            "this port can use the Ollama server",
            file=err,
        )
    print(
        f"ollama-exporter: Prometheus metrics at {url}{settings.metrics_path}", file=out
    )
    if settings.otlp_endpoint is not None:
        print(
            f"ollama-exporter: pushing OTLP metrics to {settings.otlp_endpoint} "
            f"every {settings.otlp_interval_seconds:g} s",
            file=out,
        )
    print(
        f"ollama-exporter: point clients at OLLAMA_HOST={url}; only requests "
        "sent through this proxy are counted",
        file=out,
        flush=True,
    )
    try:
        stop.wait()
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
        running.close()
    return 0


# --- CLI ---------------------------------------------------------------------


def add_ollama_exporter_parser(subparsers: Any) -> None:
    """Register ``ollama-exporter`` on the main CLI."""
    parser: argparse.ArgumentParser = subparsers.add_parser(
        "ollama-exporter",
        help=(
            "Proxy an Ollama server and serve its native timings as Prometheus "
            "metrics, optionally pushed as OTLP"
        ),
        description=(
            "Forward every request to one Ollama server unchanged and read the "
            "done chunk of each /api/chat and /api/generate response as it "
            "passes. Ollama's own timers and token counts are served at the "
            "metrics path, labelled provider_reported, next to the proxy's "
            "time to first chunk, labelled measured_wall_clock. Only requests "
            "sent through the proxy are counted."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--upstream",
        default=DEFAULT_UPSTREAM,
        metavar="URL",
        help=f"Ollama server root (default: {DEFAULT_UPSTREAM})",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=(
            f"Address to listen on (default: {DEFAULT_HOST}); a non-loopback "
            "address needs --allow-remote"
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Port to listen on (default: {DEFAULT_PORT}; 0 picks a free port)",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help=(
            "Listen on a non-loopback address. Ollama has no authentication, "
            "so anyone who can reach the port can use it"
        ),
    )
    parser.add_argument(
        "--metrics-path",
        default=DEFAULT_METRICS_PATH,
        help=(
            f"Path that serves Prometheus text instead of forwarding "
            f"(default: {DEFAULT_METRICS_PATH}; not under /api or /v1)"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help=(
            "Seconds a connection to Ollama or from a client may stay silent "
            f"before it is dropped (default: {DEFAULT_TIMEOUT_SECONDS:g})"
        ),
    )
    parser.add_argument(
        "--otlp-endpoint",
        default=None,
        metavar="URL",
        help=(
            "Also POST the metrics as OTLP/HTTP JSON to this full URL, like "
            "http://127.0.0.1:4318/v1/metrics; no authentication headers are "
            "sent"
        ),
    )
    parser.add_argument(
        "--otlp-interval",
        type=float,
        default=DEFAULT_OTLP_INTERVAL_SECONDS,
        metavar="SECONDS",
        help=(
            "Seconds between OTLP pushes, plus one at shutdown "
            f"(default: {DEFAULT_OTLP_INTERVAL_SECONDS:g})"
        ),
    )
    parser.set_defaults(func=_cmd_ollama_exporter)


def _cmd_ollama_exporter(args: argparse.Namespace) -> int:
    try:
        settings = ExporterSettings(
            upstream=args.upstream,
            host=args.host,
            port=args.port,
            allow_remote=args.allow_remote,
            metrics_path=args.metrics_path,
            timeout_seconds=args.timeout,
            otlp_endpoint=args.otlp_endpoint,
            otlp_interval_seconds=args.otlp_interval,
        )
    except ExporterError as exc:
        print(f"ollama-exporter: {exc}", file=sys.stderr)
        return 2
    return run_exporter(settings)


__all__ = [
    "DEFAULT_PORT",
    "DEFAULT_UPSTREAM",
    "SPECS",
    "ExporterError",
    "ExporterSettings",
    "MetricsRegistry",
    "OllamaExporterServer",
    "OtlpPusher",
    "RunningExporter",
    "add_ollama_exporter_parser",
    "probe_upstream_version",
    "run_exporter",
    "start_exporter",
]
