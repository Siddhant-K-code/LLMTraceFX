"""Server-side engine settings for ``workloads run-api`` records.

A client sees its own request. It does not see how the server answering it
was launched: the KV block size, whether prefix caching is on, how much GPU
memory the cache may take, the tensor-parallel degree. Two A/B runs whose
servers differ there are as confounded as two runs with different
temperatures, so ``compare-ab`` needs those settings in the record too.

Two sources, used together or alone:

* ``--engine-probe vllm|sglang`` reads the engine's own endpoints on the
  host the run talks to: vLLM's ``vllm:cache_config_info`` metric plus
  ``/version``, or SGLang's ``/server_info``. Only a fixed allowlist of
  settings is kept, so a field an engine adds later never reaches a record,
  and nothing outside the allowlist (paths, launch commands, keys) is read.
* ``--engine-config FILE`` declares settings the probe cannot see: an
  engine without a probe, or a setting outside the allowlist.

A declared value that disagrees with the probed one fails the capture. One
of them is wrong, and the record cannot say which.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .._artifact_io import (
    ArtifactReadError,
    read_bounded_regular_text,
    reject_non_finite_json_constant,
)
from ..collectors.openai_api import (
    HTTPRequest,
    OpenAIStreamCollectorError,
    StreamingTransport,
    TransportError,
    _contains_credential,
    _Redactor,
    parse_endpoint,
    redact_text_for_dry_run,
)
from ..schema import ENGINE_PROBES, EngineConfigInfo, is_engine_value
from ..server_metrics.prometheus import ExpositionParseError, parse_exposition

__all__ = [
    "ENGINE_PROBES",
    "EngineConfigError",
    "SGLANG_OBSERVED",
    "SGLANG_SETTINGS",
    "VLLM_METRIC",
    "VLLM_OBSERVED",
    "VLLM_SETTINGS",
    "capture_engine_config",
    "describe_engine_capture",
    "load_engine_config",
    "probe_base_url",
]

ENGINE_CONFIG_MAX_BYTES = 256 * 1024
MAX_DECLARED_SETTINGS = 512
MAX_SETTING_KEY_CHARS = 200
MAX_SETTING_STRING_CHARS = 1024
MAX_PROBE_RESPONSE_BYTES = 8 * 1024 * 1024
_MAX_NAMED_KEYS = 5

_INT = "int"
_FLOAT = "float"
_BOOL = "bool"
_STR = "str"

VLLM_METRIC = "vllm:cache_config_info"
"""The gauge vLLM publishes with every ``CacheConfig`` field as a label."""

VLLM_SETTINGS: Mapping[str, str] = {
    "block_size": _INT,
    "cache_dtype": _STR,
    "calculate_kv_scales": _BOOL,
    "cpu_offload_gb": _FLOAT,
    "enable_extensible_kv_cache": _BOOL,
    "enable_prefix_caching": _BOOL,
    "gpu_memory_utilization": _FLOAT,
    "kv_cache_memory_bytes": _INT,
    "kv_offloading_backend": _STR,
    "kv_offloading_size": _FLOAT,
    "kv_sharing_fast_prefill": _BOOL,
    "mamba_block_size": _INT,
    "mamba_cache_dtype": _STR,
    "mamba_ssm_cache_dtype": _STR,
    "num_gpu_blocks_override": _INT,
    "prefix_caching_hash_algo": _STR,
    "prefix_match_unit": _INT,
    "sliding_window": _INT,
    "swap_space": _FLOAT,
}
"""Settings the operator chose. Labels vLLM derives from these (the
effective attention block size, hash block size, cache layout) are left
out: they move whenever a chosen setting does and would only repeat it."""

VLLM_OBSERVED: Mapping[str, str] = {
    "kv_cache_max_concurrency": _FLOAT,
    "kv_cache_size_tokens": _INT,
    "num_cpu_blocks": _INT,
    "num_gpu_blocks": _INT,
}
"""What the engine worked out at startup from the hardware it found."""

SGLANG_SETTINGS = frozenset(
    {
        # Scheduling and memory.
        "chunked_prefill_size",
        "cpu_offload_gb",
        "disable_chunked_prefix_cache",
        "disable_overlap_schedule",
        "disable_radix_cache",
        "enable_hierarchical_cache",
        "enable_mixed_chunk",
        "hicache_ratio",
        "kv_cache_dtype",
        "max_prefill_tokens",
        "max_running_requests",
        "max_total_tokens",
        "mem_fraction_static",
        "num_continuous_decode_steps",
        "page_size",
        "radix_eviction_policy",
        "schedule_conservativeness",
        "schedule_policy",
        "stream_interval",
        # Parallelism.
        "dp_size",
        "enable_dp_attention",
        "enable_two_batch_overlap",
        "ep_size",
        "pp_size",
        "tp_size",
        # Model loading.
        "context_length",
        "dtype",
        "load_format",
        "quantization",
        "revision",
        # Kernels and backends.
        "attention_backend",
        "decode_attention_backend",
        "disable_cuda_graph",
        "enable_deterministic_inference",
        "enable_torch_compile",
        "grammar_backend",
        "moe_runner_backend",
        "prefill_attention_backend",
        "sampling_backend",
        "torch_compile_max_bs",
        # Speculative decoding.
        "speculative_algorithm",
        "speculative_draft_model_path",
        "speculative_draft_model_revision",
        "speculative_eagle_topk",
        "speculative_num_draft_tokens",
        "speculative_num_steps",
        # Adapters.
        "enable_lora",
        "max_loras_per_batch",
        "version",
    }
)
"""``/server_info`` fields compared. The model path, served name and
launch-time random seed are deliberately absent: the first two are already
recorded as the run's model identity, and the seed differs on every launch
without saying anything about the configuration."""

SGLANG_OBSERVED = frozenset(
    {"max_req_input_len", "max_req_len", "max_total_num_tokens"}
)

_PROBE_PATHS = {
    "vllm": ("/metrics", "/version"),
    # ``/get_server_info`` is tried only when this answers 404.
    "sglang": ("/server_info",),
}
_CHAT_SUFFIXES = ("/v1/chat/completions", "/chat/completions")
_SECRET_WORDS = frozenset(
    {
        "apikey",
        "auth",
        "authorization",
        "bearer",
        "cookie",
        "credential",
        "credentials",
        "jwt",
        "key",
        "keys",
        "passphrase",
        "passwd",
        "password",
        "pwd",
        "secret",
        "secrets",
        "token",
    }
)
"""Words that make a declared key read as a credential. ``tokens`` is not
one: ``max_total_tokens`` is a count. Narrower than the collector's query
check for that reason."""
_KEY_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z][a-z]*|[a-z]+|[0-9]+")
_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")
_SKIP = object()


class EngineConfigError(ValueError):
    """An engine probe or declaration the caller has to fix before running."""


class _ProbeFailure(Exception):
    """A probe that did not yield settings. The message is ours, never the
    server's, so it can be recorded."""


# --- Values ----------------------------------------------------------------------


def _normalize(value: Any) -> Any:
    """One spelling per number, so ``1`` and ``1.0`` compare equal."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    return value


def _canonical(value: Any) -> str:
    return json.dumps(_normalize(value), sort_keys=True, separators=(",", ":"))


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    return []


def _reveals_secret(text: str, credential: str | None) -> bool:
    if _Redactor._BEARER.search(text):
        return True
    return credential is not None and _contains_credential(text, credential)


def _names_secret(key: str) -> bool:
    return any(word.lower() in _SECRET_WORDS for word in _KEY_WORD.findall(key))


def _shorten_path(value: str) -> str:
    """Keep the last component of a filesystem path.

    A draft model loaded from disk is identified well enough by its
    directory name, and the full path carries the operator's home
    directory into every record.
    """
    if not (value.startswith(("/", "~", "\\")) or _WINDOWS_ABSOLUTE.match(value)):
        return value
    pure = PureWindowsPath(value) if "\\" in value else PurePosixPath(value)
    return f".../{pure.name}" if pure.name else "..."


def _keep_probed(value: Any, credential: str | None) -> Any:
    """``value`` as it may be recorded, or ``_SKIP`` when it may not be."""
    if not is_engine_value(value):
        return _SKIP
    if isinstance(value, str):
        value = _shorten_path(value)
    elif isinstance(value, list):
        value = [
            _shorten_path(item) if isinstance(item, str) else item for item in value
        ]
    for text in _strings(value):
        if len(text) > MAX_SETTING_STRING_CHARS or _reveals_secret(text, credential):
            return _SKIP
    return _normalize(value)


def _typed(text: str, kind: str) -> Any:
    """A vLLM label value, which is ``str()`` of the Python field."""
    if text == "None":
        return None
    if kind == _BOOL:
        return {"True": True, "False": False}.get(text, _SKIP)
    try:
        if kind == _INT:
            return int(text)
        if kind == _FLOAT:
            number = float(text)
            return _normalize(number) if math.isfinite(number) else _SKIP
    except ValueError:
        return _SKIP
    return text


# --- Declared settings -------------------------------------------------------------


def _key_for_message(key: str) -> str:
    shown = key if len(key) <= 80 else key[:77] + "..."
    return repr(shown)


def _flatten_declared(
    payload: Mapping[str, Any],
    prefix: str,
    out: dict[str, Any],
    *,
    credential: str | None,
) -> None:
    for name, value in payload.items():
        key = f"{prefix}{name}"
        if not name:
            raise EngineConfigError("--engine-config has an empty key")
        if _reveals_secret(key, credential):
            raise EngineConfigError(
                "an --engine-config key contains the value named by --api-key-env "
                "or a bearer token; refusing to copy it into every record"
            )
        if len(key) > MAX_SETTING_KEY_CHARS:
            raise EngineConfigError(
                f"--engine-config key {_key_for_message(key)} is longer than "
                f"{MAX_SETTING_KEY_CHARS} characters"
            )
        if _names_secret(key):
            raise EngineConfigError(
                f"--engine-config key {_key_for_message(key)} names a credential; "
                "declare engine settings only, since the file is copied into "
                "every record"
            )
        if isinstance(value, dict):
            if not value:
                raise EngineConfigError(
                    f"--engine-config key {_key_for_message(key)} holds an empty "
                    "object; give it a value or remove it"
                )
            _flatten_declared(value, key + ".", out, credential=credential)
            continue
        if not is_engine_value(value):
            raise EngineConfigError(
                f"--engine-config value of {_key_for_message(key)} must be a "
                "string, number, boolean, null or a list of those"
            )
        for text in _strings(value):
            if _reveals_secret(text, credential):
                raise EngineConfigError(
                    f"the --engine-config value of {_key_for_message(key)} "
                    "contains the value named by --api-key-env or a bearer "
                    "token; refusing to copy it into every record"
                )
            if len(text) > MAX_SETTING_STRING_CHARS:
                raise EngineConfigError(
                    f"the --engine-config value of {_key_for_message(key)} is "
                    f"longer than {MAX_SETTING_STRING_CHARS} characters"
                )
        if key in out:
            raise EngineConfigError(
                f"--engine-config declares {_key_for_message(key)} twice (once "
                "nested, once with dots)"
            )
        out[key] = _normalize(value)


def load_engine_config(path: Path, *, credential: str | None) -> dict[str, Any]:
    """Read ``--engine-config``: a JSON object of setting names to values.

    Nested objects become dotted keys. Values are JSON scalars or lists of
    them. A key that names a credential, or a value carrying the run's
    credential or a bearer token, is refused rather than recorded, and no
    message quotes a value.
    """
    try:
        text = read_bounded_regular_text(path, ENGINE_CONFIG_MAX_BYTES)
    except (ArtifactReadError, OSError) as exc:
        raise EngineConfigError(f"--engine-config could not be read: {exc}") from None
    try:
        payload = json.loads(text, parse_constant=reject_non_finite_json_constant)
    except (ValueError, RecursionError):
        raise EngineConfigError(
            "--engine-config is not valid JSON with finite numbers"
        ) from None
    if not isinstance(payload, dict):
        raise EngineConfigError("--engine-config must hold a JSON object")
    declared: dict[str, Any] = {}
    _flatten_declared(payload, "", declared, credential=credential)
    if not declared:
        raise EngineConfigError("--engine-config declares no settings")
    if len(declared) > MAX_DECLARED_SETTINGS:
        raise EngineConfigError(
            f"--engine-config declares {len(declared)} settings; the limit is "
            f"{MAX_DECLARED_SETTINGS}"
        )
    return declared


# --- Probing -----------------------------------------------------------------------


def probe_base_url(endpoint: str) -> str:
    """Where the engine's own endpoints live, given the chat endpoint.

    Only a path ending in ``/chat/completions`` is understood, so the probe
    never guesses at a gateway's layout. The query is dropped: it belongs to
    the chat route.
    """
    try:
        parts = parse_endpoint(endpoint)
    except OpenAIStreamCollectorError as exc:
        raise EngineConfigError(str(exc)) from None
    for suffix in _CHAT_SUFFIXES:
        if parts.path.endswith(suffix):
            prefix = parts.path[: -len(suffix)]
            return urlunsplit((parts.scheme, parts.netloc, prefix, "", ""))
    raise EngineConfigError(
        "--engine-probe needs an --endpoint whose path ends in /chat/completions, "
        "so the engine's own endpoints can be found beside it"
    )


def _get(
    transport: StreamingTransport,
    base_url: str,
    path: str,
    *,
    credential: str | None,
    timeout_seconds: float,
) -> tuple[int, bytes]:
    headers = {"Accept": "*/*"}
    if credential is not None:
        headers["Authorization"] = f"Bearer {credential}"
    request = HTTPRequest(
        url=base_url + path,
        method="GET",
        headers=headers,
        body=b"",
        timeout_seconds=timeout_seconds,
    )
    try:
        response = transport.open_stream(request)
    except (TransportError, OSError) as exc:
        raise _ProbeFailure(f"GET {path} failed ({type(exc).__name__})") from None
    try:
        status = response.status_code
        chunks: list[bytes] = []
        if status == 200:
            size = 0
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > MAX_PROBE_RESPONSE_BYTES:
                    raise _ProbeFailure(
                        f"GET {path} returned more than "
                        f"{MAX_PROBE_RESPONSE_BYTES // (1024 * 1024)} MiB"
                    )
                chunks.append(chunk)
    except (TransportError, OSError) as exc:
        raise _ProbeFailure(
            f"GET {path} failed while reading ({type(exc).__name__})"
        ) from None
    finally:
        response.close()
    return status, b"".join(chunks)


def _vllm_cache_config(body: bytes) -> list[dict[str, str]]:
    """Every ``vllm:cache_config_info`` sample's labels, one per engine."""
    try:
        families = parse_exposition(body.decode("utf-8"))
    except (UnicodeDecodeError, ExpositionParseError):
        raise _ProbeFailure("GET /metrics is not Prometheus text") from None
    family = families.get(VLLM_METRIC)
    samples = []
    for sample in () if family is None else family.samples:
        labels = dict(sample.labels)
        labels.pop("engine", None)
        samples.append(labels)
    return samples


def _typed_labels(
    labels: Mapping[str, str], registry: Mapping[str, str], credential: str | None
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for key, kind in registry.items():
        if key not in labels:
            continue
        value = _typed(labels[key], kind)
        if value is not _SKIP:
            value = _keep_probed(value, credential)
        if value is not _SKIP:
            values[key] = value
    return values


def _probe_vllm(
    transport: StreamingTransport,
    base_url: str,
    *,
    credential: str | None,
    timeout_seconds: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    status, body = _get(
        transport,
        base_url,
        "/metrics",
        credential=credential,
        timeout_seconds=timeout_seconds,
    )
    if status != 200:
        raise _ProbeFailure(f"GET /metrics answered HTTP {status}")
    samples = _vllm_cache_config(body)
    if not samples:
        raise _ProbeFailure(
            f"GET /metrics has no {VLLM_METRIC}; vLLM leaves it out when "
            "started with --disable-log-stats, and other servers never publish it"
        )
    settings = _typed_labels(samples[0], VLLM_SETTINGS, credential)
    for other in samples[1:]:
        if _typed_labels(other, VLLM_SETTINGS, credential) != settings:
            raise _ProbeFailure(
                "the engines behind this server report different cache settings"
            )
    observed = _typed_labels(samples[0], VLLM_OBSERVED, credential)
    for other in samples[1:]:
        other_observed = _typed_labels(other, VLLM_OBSERVED, credential)
        for key in list(observed):
            if other_observed.get(key, _SKIP) != observed[key]:
                del observed[key]
    try:
        status, body = _get(
            transport,
            base_url,
            "/version",
            credential=credential,
            timeout_seconds=timeout_seconds,
        )
    except _ProbeFailure:
        return settings, observed
    if status == 200:
        try:
            payload = json.loads(body, parse_constant=reject_non_finite_json_constant)
        except (ValueError, RecursionError):
            payload = None
        version = payload.get("version") if isinstance(payload, dict) else None
        if isinstance(version, str):
            kept = _keep_probed(version, credential)
            if kept is not _SKIP:
                settings["version"] = kept
    return settings, observed


def _probe_sglang(
    transport: StreamingTransport,
    base_url: str,
    *,
    credential: str | None,
    timeout_seconds: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    path = "/server_info"
    status, body = _get(
        transport,
        base_url,
        path,
        credential=credential,
        timeout_seconds=timeout_seconds,
    )
    if status == 404:
        # Releases before /server_info only had the older name.
        path = "/get_server_info"
        status, body = _get(
            transport,
            base_url,
            path,
            credential=credential,
            timeout_seconds=timeout_seconds,
        )
    if status != 200:
        raise _ProbeFailure(f"GET {path} answered HTTP {status}")
    try:
        payload = json.loads(body, parse_constant=reject_non_finite_json_constant)
    except (ValueError, RecursionError):
        raise _ProbeFailure(f"GET {path} did not return JSON") from None
    if not isinstance(payload, dict):
        raise _ProbeFailure(f"GET {path} did not return a JSON object")
    settings: dict[str, Any] = {}
    observed: dict[str, Any] = {}
    for keys, target in ((SGLANG_SETTINGS, settings), (SGLANG_OBSERVED, observed)):
        for key in sorted(keys):
            if key in payload:
                value = _keep_probed(payload[key], credential)
                if value is not _SKIP:
                    target[key] = value
    if not settings:
        raise _ProbeFailure(
            f"GET {path} returned none of the expected server settings; is this "
            "an SGLang server?"
        )
    return settings, observed


def _named(keys: list[str]) -> str:
    shown = ", ".join(keys[:_MAX_NAMED_KEYS])
    if len(keys) > _MAX_NAMED_KEYS:
        shown += f" and {len(keys) - _MAX_NAMED_KEYS} more"
    return shown


def capture_engine_config(
    *,
    probe: str | None,
    endpoint: str,
    declared: Mapping[str, Any],
    credential: str | None,
    timeout_seconds: float,
    transport_factory: Callable[[], StreamingTransport],
) -> EngineConfigInfo:
    """Capture the engine's settings now. Never raises for a failed probe:
    the failure is the returned record's ``error``, so the row it belongs to
    still runs and says plainly that its settings are unknown."""
    declared_keys = tuple(sorted(declared))
    if probe is None:
        return EngineConfigInfo(settings=dict(declared), declared_keys=declared_keys)
    if probe not in ENGINE_PROBES:
        raise EngineConfigError(f"unknown engine probe {probe!r}")
    base_url = probe_base_url(endpoint)
    runner = _probe_vllm if probe == "vllm" else _probe_sglang
    try:
        settings, observed = runner(
            transport_factory(),
            base_url,
            credential=credential,
            timeout_seconds=timeout_seconds,
        )
    except _ProbeFailure as exc:
        return EngineConfigInfo(
            probe=probe, error=redact_text_for_dry_run(str(exc), credential)
        )
    except Exception as exc:
        # Whatever a server sends, the capture's caller sees a failed
        # capture, never an exception. Only the type is kept: the message
        # could quote the response.
        return EngineConfigInfo(
            probe=probe,
            error=f"the {probe} probe failed unexpectedly ({type(exc).__name__})",
        )
    conflicts = sorted(
        key
        for key, value in declared.items()
        if key in settings and _canonical(settings[key]) != _canonical(value)
    )
    if conflicts:
        return EngineConfigInfo(
            probe=probe,
            error=(
                f"--engine-config declares {_named(conflicts)} differently from "
                f"what the {probe} engine reports"
            ),
        )
    return EngineConfigInfo(
        probe=probe,
        settings={**settings, **declared},
        declared_keys=declared_keys,
        observed=observed,
    )


def describe_engine_capture(
    *, probe: str | None, endpoint: str, declared: Mapping[str, Any]
) -> dict[str, Any]:
    """What a run would capture, for the dry-run plan. Makes no request."""
    paths: list[str] = []
    if probe is not None:
        prefix = urlsplit(probe_base_url(endpoint)).path
        paths = [prefix + path for path in _PROBE_PATHS[probe]]
    return {
        "probe": probe,
        "probe_paths": paths,
        "declared_keys": sorted(declared),
    }
