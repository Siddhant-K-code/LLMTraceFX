"""Tests for capturing server-side engine settings (``--engine-probe``).

No test touches the network: every probe runs against a transport that
answers from a table of canned responses keyed by URL.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from llmtracefx.optimizer.collectors.openai_api import (
    HTTPRequest,
    TransportConnectionError,
)
from llmtracefx.optimizer.schema import (
    EngineConfigInfo,
    ExperimentRecord,
    SchemaValidationError,
)
from llmtracefx.optimizer.workloads.engine_probe import (
    EngineConfigError,
    capture_engine_config,
    describe_engine_capture,
    load_engine_config,
    probe_base_url,
)

CREDENTIAL = "engine-probe-test-key-not-a-real-credential"
ENDPOINT = "http://127.0.0.1:8000/v1/chat/completions"
BASE = "http://127.0.0.1:8000"

VLLM_METRICS = (
    "# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig\n"
    "# TYPE vllm:cache_config_info gauge\n"
    'vllm:cache_config_info{block_size="16",cache_dtype="auto",'
    'cpu_offload_gb="0.0",enable_prefix_caching="True",engine="0",'
    'gpu_memory_utilization="0.9",num_gpu_blocks="27000",'
    'num_gpu_blocks_override="None",sliding_window="garbage",'
    'some_future_field="x"} 1.0\n'
    "# HELP vllm:num_requests_running Number of requests running\n"
    "# TYPE vllm:num_requests_running gauge\n"
    'vllm:num_requests_running{engine="0",model_name="m"} 0.0\n'
)


class Response:
    def __init__(self, status: int, body: bytes) -> None:
        self.status_code = status
        self.headers: Mapping[str, str] = {}
        self._body = body
        self.closed = False

    def iter_bytes(self) -> Iterator[bytes]:
        yield self._body

    def close(self) -> None:
        self.closed = True


class Routes:
    """Answers each URL from ``table``; anything else is a 404."""

    def __init__(self, table: Mapping[str, Any]) -> None:
        self.table = dict(table)
        self.requests: list[HTTPRequest] = []

    def open_stream(self, request: HTTPRequest) -> Response:
        self.requests.append(request)
        answer = self.table.get(request.url, (404, b""))
        if isinstance(answer, Exception):
            raise answer
        status, body = answer
        if not isinstance(body, bytes):
            body = (body if isinstance(body, str) else json.dumps(body)).encode()
        return Response(status, body)


def capture(
    routes: Routes,
    *,
    probe: str | None = "vllm",
    declared: Mapping[str, Any] | None = None,
    credential: str | None = CREDENTIAL,
) -> EngineConfigInfo:
    info = capture_engine_config(
        probe=probe,
        endpoint=ENDPOINT,
        declared=declared or {},
        credential=credential,
        timeout_seconds=5.0,
        transport_factory=lambda: routes,
    )
    info.validate()
    return info


def write_config(tmp_path: Path, payload: Any) -> Path:
    path = tmp_path / "engine.json"
    path.write_text(
        payload if isinstance(payload, str) else json.dumps(payload),
        encoding="utf-8",
    )
    return path


# --- vLLM ----------------------------------------------------------------------


def test_vllm_probe_reads_allowlisted_typed_cache_settings() -> None:
    routes = Routes(
        {
            f"{BASE}/metrics": (200, VLLM_METRICS),
            f"{BASE}/version": (200, {"version": "0.11.0"}),
        }
    )
    info = capture(routes)
    assert info.error is None
    assert info.probe == "vllm"
    # Typed from their label strings; "None" is a value, an unparseable
    # integer and a label outside the allowlist are left out, and so is the
    # per-engine index.
    assert info.settings == {
        "block_size": 16,
        "cache_dtype": "auto",
        "cpu_offload_gb": 0,
        "enable_prefix_caching": True,
        "gpu_memory_utilization": 0.9,
        "num_gpu_blocks_override": None,
        "version": "0.11.0",
    }
    assert info.observed == {"num_gpu_blocks": 27000}
    assert [request.url for request in routes.requests] == [
        f"{BASE}/metrics",
        f"{BASE}/version",
    ]
    assert all(request.method == "GET" for request in routes.requests)
    assert routes.requests[0].headers["Authorization"] == f"Bearer {CREDENTIAL}"


def test_vllm_probe_without_version_endpoint_still_captures() -> None:
    routes = Routes(
        {
            f"{BASE}/metrics": (200, VLLM_METRICS),
            f"{BASE}/version": TransportConnectionError("refused"),
        }
    )
    info = capture(routes)
    assert info.error is None
    assert "version" not in info.settings
    assert info.settings["block_size"] == 16


def test_vllm_probe_without_the_metric_explains_disable_log_stats() -> None:
    body = "# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running 0\n"
    info = capture(Routes({f"{BASE}/metrics": (200, body)}))
    assert info.settings == {}
    assert info.error is not None
    assert "--disable-log-stats" in info.error


def test_vllm_engines_that_disagree_fail_the_capture() -> None:
    body = (
        "# TYPE vllm:cache_config_info gauge\n"
        'vllm:cache_config_info{block_size="16",engine="0"} 1\n'
        'vllm:cache_config_info{block_size="32",engine="1"} 1\n'
    )
    info = capture(Routes({f"{BASE}/metrics": (200, body)}))
    assert info.error is not None
    assert "different cache settings" in info.error


def test_vllm_engines_that_agree_keep_only_shared_observed_values() -> None:
    body = (
        "# TYPE vllm:cache_config_info gauge\n"
        'vllm:cache_config_info{block_size="16",engine="0",num_gpu_blocks="10",'
        'num_cpu_blocks="4"} 1\n'
        'vllm:cache_config_info{block_size="16",engine="1",num_gpu_blocks="12",'
        'num_cpu_blocks="4"} 1\n'
    )
    info = capture(Routes({f"{BASE}/metrics": (200, body)}))
    assert info.settings == {"block_size": 16}
    assert info.observed == {"num_cpu_blocks": 4}


def test_a_metrics_body_that_is_not_prometheus_text_fails_the_capture() -> None:
    info = capture(Routes({f"{BASE}/metrics": (200, "<html>login</html>")}))
    assert info.error == "GET /metrics is not Prometheus text"


def test_a_transport_failure_records_only_the_exception_type() -> None:
    routes = Routes(
        {f"{BASE}/metrics": TransportConnectionError(f"refused {CREDENTIAL}")}
    )
    info = capture(routes)
    assert info.error == "GET /metrics failed (TransportConnectionError)"


def test_an_http_error_fails_the_capture() -> None:
    info = capture(Routes({f"{BASE}/metrics": (401, b"no")}))
    assert info.error == "GET /metrics answered HTTP 401"


def test_a_version_body_nested_too_deeply_is_ignored() -> None:
    routes = Routes(
        {
            f"{BASE}/metrics": (200, VLLM_METRICS),
            f"{BASE}/version": (200, b"[" * 20000),
        }
    )
    info = capture(routes)
    assert info.error is None
    assert "version" not in info.settings


def test_an_unexpected_probe_exception_fails_the_capture_without_its_message() -> None:
    routes = Routes({f"{BASE}/metrics": RuntimeError(f"echo {CREDENTIAL}")})
    info = capture(routes)
    assert info.error == "the vllm probe failed unexpectedly (RuntimeError)"


# --- SGLang ----------------------------------------------------------------------


SGLANG_INFO = {
    "tp_size": 2,
    "page_size": 1,
    "mem_fraction_static": 0.88,
    "chunked_prefill_size": 8192,
    "disable_radix_cache": False,
    "quantization": None,
    "speculative_draft_model_path": "/home/someone/models/eagle3-llama",
    "api_key": "not-allowlisted",
    "model_path": "/home/someone/models/llama",
    "launch_command": "python -m sglang.launch_server --api-key hunter2",
    "json_model_override_args": "{}",
    "version": "0.5.4",
    "max_total_num_tokens": 400000,
    "max_req_input_len": 32000,
    "internal_states": [{"avg_spec_accept_length": 2.1}],
}


def test_sglang_probe_reads_only_allowlisted_fields() -> None:
    routes = Routes({f"{BASE}/server_info": (200, SGLANG_INFO)})
    info = capture(routes, probe="sglang")
    assert info.error is None
    assert info.settings == {
        "chunked_prefill_size": 8192,
        "disable_radix_cache": False,
        "mem_fraction_static": 0.88,
        "page_size": 1,
        "quantization": None,
        # The home directory never reaches a record.
        "speculative_draft_model_path": ".../eagle3-llama",
        "tp_size": 2,
        "version": "0.5.4",
    }
    assert info.observed == {"max_req_input_len": 32000, "max_total_num_tokens": 400000}


def test_sglang_probe_falls_back_to_the_older_endpoint() -> None:
    routes = Routes({f"{BASE}/get_server_info": (200, {"tp_size": 1})})
    info = capture(routes, probe="sglang")
    assert info.settings == {"tp_size": 1}
    assert [request.url for request in routes.requests] == [
        f"{BASE}/server_info",
        f"{BASE}/get_server_info",
    ]


def test_sglang_server_info_nested_too_deeply_fails_the_capture() -> None:
    routes = Routes({f"{BASE}/server_info": (200, b"[" * 20000)})
    info = capture(routes, probe="sglang")
    assert info.error == "GET /server_info did not return JSON"


def test_sglang_probe_of_another_server_fails_the_capture() -> None:
    routes = Routes({f"{BASE}/server_info": (200, {"status": "ok"})})
    info = capture(routes, probe="sglang")
    assert info.error is not None
    assert "SGLang" in info.error


def test_probed_values_carrying_a_secret_are_dropped() -> None:
    payload = {
        "tp_size": 1,
        "revision": f"main-{CREDENTIAL}",
        "grammar_backend": "Bearer abcdefghijklmnopqrstuvwxyz0123456789",
    }
    routes = Routes({f"{BASE}/server_info": (200, payload)})
    info = capture(routes, probe="sglang")
    assert info.settings == {"tp_size": 1}
    assert CREDENTIAL not in json.dumps(info.to_dict())


# --- Declared settings -------------------------------------------------------------


def test_declared_settings_flatten_and_need_no_request(tmp_path: Path) -> None:
    declared = load_engine_config(
        write_config(
            tmp_path,
            {
                "max_total_tokens": 65536,
                "scheduler": {"policy": "fcfs", "chunk": 2048.0},
                "devices": [0, 1],
            },
        ),
        credential=CREDENTIAL,
    )
    assert declared == {
        "devices": [0, 1],
        "max_total_tokens": 65536,
        "scheduler.chunk": 2048,
        "scheduler.policy": "fcfs",
    }

    class NoNetwork:
        def open_stream(self, request: HTTPRequest) -> Response:
            raise AssertionError("a declaration alone must not touch the network")

    info = capture_engine_config(
        probe=None,
        endpoint="https://api.example.com/anything",
        declared=declared,
        credential=CREDENTIAL,
        timeout_seconds=5.0,
        transport_factory=NoNetwork,
    )
    info.validate()
    assert info.probe is None
    assert info.settings == declared
    assert info.declared_keys == tuple(sorted(declared))


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"hf_token": "x"}, "names a credential"),
        ({"auth": {"mode": "x"}}, "names a credential"),
        ({"apiKey": "x"}, "names a credential"),
        ({"revision": f"r-{CREDENTIAL}"}, "--api-key-env"),
        ({f"k{CREDENTIAL}": 1}, "--api-key-env"),
        ({"header": "Bearer abcdefghijklmnopqrstuvwxyz0123456789"}, "bearer"),
        ({"a": {"b": 1}, "a.b": 2}, "twice"),
        ({"a": {}}, "empty object"),
        ({"a": [{"b": 1}]}, "must be a string, number"),
        ({}, "declares no settings"),
        ([1], "must hold a JSON object"),
        ("{not json", "not valid JSON"),
        ('{"a": NaN}', "not valid JSON"),
        ("[" * 20000, "not valid JSON"),
        ({"x" * 201: 1}, "longer than 200"),
        ({"a": "x" * 1025}, "longer than 1024"),
    ],
)
def test_bad_declarations_are_refused_without_quoting_values(
    tmp_path: Path, payload: Any, message: str
) -> None:
    with pytest.raises(EngineConfigError) as raised:
        load_engine_config(write_config(tmp_path, payload), credential=CREDENTIAL)
    assert message in str(raised.value)
    assert CREDENTIAL not in str(raised.value)


def test_a_declaration_merges_with_the_probe_when_they_agree() -> None:
    routes = Routes({f"{BASE}/metrics": (200, VLLM_METRICS)})
    info = capture(routes, declared={"block_size": 16.0, "tensor_parallel_size": 2})
    assert info.error is None
    assert info.settings["block_size"] == 16
    assert info.settings["tensor_parallel_size"] == 2
    assert info.declared_keys == ("block_size", "tensor_parallel_size")


def test_a_declaration_that_contradicts_the_probe_fails_the_capture() -> None:
    routes = Routes({f"{BASE}/metrics": (200, VLLM_METRICS)})
    info = capture(routes, declared={"block_size": 32, "enable_prefix_caching": True})
    assert info.settings == {}
    assert info.error == (
        "--engine-config declares block_size differently from what the vllm "
        "engine reports"
    )


# --- Endpoint placement ------------------------------------------------------------


def test_probe_base_url_strips_the_chat_route_and_query() -> None:
    assert probe_base_url(ENDPOINT) == BASE
    assert (
        probe_base_url("https://gw.example.com/team/v1/chat/completions?x=1")
        == "https://gw.example.com/team"
    )
    assert probe_base_url("http://localhost:30000/chat/completions") == (
        "http://localhost:30000"
    )
    with pytest.raises(EngineConfigError, match="/chat/completions"):
        probe_base_url("https://api.example.com/v1/responses")


def test_describe_engine_capture_names_paths_without_a_request() -> None:
    assert describe_engine_capture(
        probe="vllm",
        endpoint="https://gw.example.com/team/v1/chat/completions",
        declared={"b": 1, "a": 2},
    ) == {
        "probe": "vllm",
        "probe_paths": ["/team/metrics", "/team/version"],
        "declared_keys": ["a", "b"],
    }


# --- Schema ----------------------------------------------------------------------


def test_engine_info_round_trips_through_a_record(tmp_path: Path) -> None:
    from _compare_fixtures import write_run

    info = EngineConfigInfo(
        probe="vllm",
        settings={"block_size": 16, "tensor_parallel_size": 2},
        declared_keys=("tensor_parallel_size",),
        observed={"num_gpu_blocks": 100},
    )
    run_dir = write_run(tmp_path, "with-engine", engine=info)
    record = ExperimentRecord.read_json(run_dir / "final_record.json")
    assert record.engine == info

    plain = write_run(tmp_path, "without-engine")
    payload = json.loads((plain / "final_record.json").read_text(encoding="utf-8"))
    # Records that never captured anything keep their exact bytes.
    assert "engine" not in payload


@pytest.mark.parametrize(
    ("info", "message"),
    [
        (EngineConfigInfo(probe="tgi"), "probe must be one of"),
        (EngineConfigInfo(probe="vllm", settings={"a": {"b": 1}}), "JSON scalar"),
        (
            EngineConfigInfo(probe="vllm", settings={"a": 1}, declared_keys=("b",)),
            "not in settings",
        ),
        (
            EngineConfigInfo(probe="vllm", settings={"a": 1}, error="boom"),
            "must be empty",
        ),
        (EngineConfigInfo(error="boom"), "probe is required"),
        (EngineConfigInfo(settings={"a": 1}), "every setting must be declared"),
        (
            EngineConfigInfo(
                settings={"a": 1}, declared_keys=("a",), observed={"b": 2}
            ),
            "observed needs a probe",
        ),
    ],
)
def test_engine_info_validation(info: EngineConfigInfo, message: str) -> None:
    with pytest.raises(SchemaValidationError, match=message):
        info.validate()
