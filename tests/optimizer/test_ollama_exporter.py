"""ollama-exporter against a scripted fake Ollama. Nothing leaves the machine."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from llmtracefx.optimizer import cli
from llmtracefx.optimizer.ollama_exporter import (
    MAX_MODEL_LABELS,
    ExporterError,
    ExporterSettings,
    MetricsRegistry,
    RunningExporter,
    start_exporter,
)
from llmtracefx.optimizer.server_metrics.prometheus import parse_exposition

MODEL = "llama3.2:1b"
DONE = {
    "model": MODEL,
    "done": True,
    "done_reason": "stop",
    "total_duration": 2_000_000_000,
    "load_duration": 250_000_000,
    "prompt_eval_count": 12,
    "prompt_eval_cached_count": 0,
    "prompt_eval_duration": 100_000_000,
    "eval_count": 30,
    "eval_duration": 1_500_000_000,
}


@dataclass
class Seen:
    method: str
    path: str
    headers: list[tuple[str, str]]
    body: bytes


Script = Callable[["_Upstream", Seen], None]


class FakeOllama(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Upstream)
        self.seen: list[Seen] = []
        self.script: Script = lambda handler, seen: handler.json(200, {"ok": 1})

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass  # the proxy hanging up mid-response is part of several tests

    @property
    def root(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class _Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: FakeOllama

    def log_message(self, *args: Any) -> None:
        pass

    def _body(self) -> bytes:
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            body = b""
            while True:
                size = int(self.rfile.readline().split(b";")[0], 16)
                if size == 0:
                    self.rfile.readline()
                    return body
                body += self.rfile.read(size)
                self.rfile.readline()
        return self.rfile.read(int(self.headers.get("Content-Length", "0")))

    def _handle(self) -> None:
        seen = Seen(self.command, self.path, list(self.headers.items()), b"")
        if self.command != "HEAD":
            try:
                seen.body = self._body()
            except ValueError:
                return
        self.server.seen.append(seen)
        self.server.script(self, seen)

    do_GET = do_POST = do_HEAD = _handle  # noqa: N815

    def json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def ndjson(
        self, lines: list[bytes], *, delay: float = 0.0, finish: bool = True
    ) -> None:
        """Stream ``lines`` the way Ollama does: chunked, one flush per line."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for line in lines:
            time.sleep(delay)
            self.wfile.write(b"%x\r\n%b\r\n" % (len(line), line))
            self.wfile.flush()
        if finish:
            self.wfile.write(b"0\r\n\r\n")
        else:
            self.close_connection = True


def chat_lines(*pieces: str, done: dict[str, Any] | None = DONE) -> list[bytes]:
    lines = [
        json.dumps(
            {"model": MODEL, "message": {"role": "assistant", "content": p}}
        ).encode()
        + b"\n"
        for p in pieces
    ]
    if done is not None:
        lines.append(json.dumps(done).encode() + b"\n")
    return lines


@pytest.fixture
def upstream() -> Iterator[FakeOllama]:
    server = FakeOllama()
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


@contextlib.contextmanager
def exporter(root: str, **overrides: Any) -> Iterator[RunningExporter]:
    settings = ExporterSettings(upstream=root, port=0, timeout_seconds=5, **overrides)
    running = start_exporter(settings, err=io.StringIO())
    try:
        yield running
    finally:
        running.close()


@pytest.fixture
def proxy(upstream: FakeOllama) -> Iterator[RunningExporter]:
    with exporter(upstream.root) as running:
        yield running


def connect(running: RunningExporter) -> http.client.HTTPConnection:
    return http.client.HTTPConnection(
        "127.0.0.1", running.server.server_address[1], timeout=5
    )


def call(
    running: RunningExporter,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    connection = connect(running)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def raw(running: RunningExporter, request: bytes) -> bytes:
    with socket.create_connection(
        ("127.0.0.1", running.server.server_address[1]), timeout=5
    ) as sock:
        sock.sendall(request)
        received = b""
        while chunk := sock.recv(65536):
            received += chunk
        return received


def settle(running: RunningExporter) -> None:
    """Wait for every forwarded request to be recorded.

    A handler records the done chunk after the client has the whole response,
    and leaves the in-flight gauge only after that.
    """
    wait_for(
        lambda: not any(
            running.registry.snapshot()[
                "llmtracefx_ollama_proxy_in_flight_requests"
            ].values()
        )
    )


def samples(running: RunningExporter) -> dict[tuple[str, frozenset[Any]], float]:
    settle(running)
    status, headers, body = call(running, "GET", "/metrics")
    assert status == 200
    assert headers["Content-Type"].startswith("text/plain; version=0.0.4")
    families = parse_exposition(body.decode())
    return {
        (sample.name, frozenset(sample.labels)): sample.value
        for family in families.values()
        for sample in family.samples
    }


def value(
    found: dict[tuple[str, frozenset[Any]], float], name: str, **labels: str
) -> float | None:
    return found.get((name, frozenset(labels.items())))


def native(route: str, reason: str = "stop", model: str = MODEL) -> dict[str, str]:
    return {
        "route": route,
        "model": model,
        "done_reason": reason,
        "provenance": "provider_reported",
        "source": "ollama_metrics",
    }


def wait_for(predicate: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_streamed_chat_is_relayed_unchanged_and_its_done_chunk_recorded(
    upstream: FakeOllama, proxy: RunningExporter
) -> None:
    lines = chat_lines("Hel", "lo")
    upstream.script = lambda handler, seen: handler.ndjson(lines, delay=0.03)
    request = json.dumps({"model": MODEL, "messages": []}).encode()

    status, headers, body = call(proxy, "POST", "/api/chat", request)

    assert status == 200
    assert headers["Content-Type"] == "application/x-ndjson"
    assert body == b"".join(lines)
    assert upstream.seen[0].body == request
    found = samples(proxy)
    labels = native("chat")
    prefix = "llmtracefx_ollama_"
    assert value(found, prefix + "generations_total", **labels) == 1
    assert value(found, prefix + "total_duration_seconds_sum", **labels) == 2.0
    assert value(found, prefix + "load_duration_seconds_sum", **labels) == 0.25
    assert value(found, prefix + "prompt_eval_duration_seconds_sum", **labels) == 0.1
    assert value(found, prefix + "eval_duration_seconds_sum", **labels) == 1.5
    assert value(found, prefix + "eval_duration_seconds_count", **labels) == 1
    assert (
        value(found, prefix + "eval_duration_seconds_bucket", le="1.0", **labels) == 0
    )
    assert (
        value(found, prefix + "eval_duration_seconds_bucket", le="2.5", **labels) == 1
    )
    assert value(found, prefix + "prompt_tokens_total", **labels) == 12
    # Ollama reported zero cached tokens; that is a measurement, not a gap.
    assert value(found, prefix + "prompt_cached_tokens_total", **labels) == 0
    assert value(found, prefix + "generated_tokens_total", **labels) == 30
    first = {
        "route": "chat",
        "model": MODEL,
        "provenance": "measured_wall_clock",
        "source": "ollama_exporter_clock",
    }
    assert (
        value(found, prefix + "proxy_time_to_first_chunk_seconds_count", **first) == 1
    )
    first_seconds = value(
        found, prefix + "proxy_time_to_first_chunk_seconds_sum", **first
    )
    assert first_seconds is not None and 0.03 <= first_seconds < 2
    assert value(found, prefix + "proxy_requests_total", route="chat", code="200") == 1
    assert value(found, prefix + "proxy_in_flight_requests", route="chat") == 0
    assert not [key for key in found if key[0].endswith("failures_total")]


def test_unstreamed_generate_records_ollama_timers_but_no_first_chunk_time(
    upstream: FakeOllama, proxy: RunningExporter
) -> None:
    done = {**DONE, "response": "Hello"}
    upstream.script = lambda handler, seen: handler.json(200, done)

    status, _, body = call(proxy, "POST", "/api/generate", b'{"stream":false}')

    assert status == 200 and json.loads(body) == done
    found = samples(proxy)
    assert (
        value(found, "llmtracefx_ollama_generations_total", **native("generate")) == 1
    )
    assert not [key for key in found if "first_chunk" in key[0]]


def test_absent_fields_add_nothing_and_malformed_ones_are_counted(
    upstream: FakeOllama, proxy: RunningExporter
) -> None:
    model = 'odd "name"\\with\nnewline'
    done = {
        "model": model,
        "done": True,
        "done_reason": "something-new",
        "eval_count": "30",
        "prompt_eval_count": True,
        "eval_duration": 1_000_000_000,
    }
    upstream.script = lambda handler, seen: handler.ndjson(chat_lines("x", done=done))

    call(proxy, "POST", "/api/chat", b"{}")

    found = samples(proxy)
    labels = native("chat", reason="other", model=model + ":latest")
    assert value(found, "llmtracefx_ollama_generations_total", **labels) == 1
    assert value(found, "llmtracefx_ollama_eval_duration_seconds_sum", **labels) == 1
    for name in ("load_duration", "total_duration", "prompt_eval_duration"):
        assert not [key for key in found if name in key[0]]
    assert not [key for key in found if "tokens_total" in key[0]]
    for name in ("eval_count", "prompt_eval_count"):
        assert (
            value(
                found,
                "llmtracefx_ollama_malformed_fields_total",
                route="chat",
                field=name,
            )
            == 1
        )


def test_spellings_ollama_resolves_to_one_model_share_one_series(
    upstream: FakeOllama, proxy: RunningExporter
) -> None:
    def echo(handler: _Upstream, seen: Seen) -> None:
        handler.json(200, {**DONE, "model": json.loads(seen.body)["model"]})

    upstream.script = echo
    spellings = (
        "llama3.2",
        "Llama3.2:Latest",
        "registry.ollama.ai/library/llama3.2",
        "library/LLAMA3.2",
        "https://registry.ollama.ai/library/llama3.2",
        "x/y://registry.ollama.ai/library/llama3.2",
    )
    for spelling in spellings:
        call(proxy, "POST", "/api/generate", json.dumps({"model": spelling}).encode())
    call(proxy, "POST", "/api/generate", b'{"model":"someone/llama3.2"}')

    found = samples(proxy)
    generations = {
        dict(labels)["model"]: count
        for (name, labels), count in found.items()
        if name == "llmtracefx_ollama_generations_total"
    }
    assert generations == {"llama3.2:latest": 6, "someone/llama3.2:latest": 1}


def test_model_labels_past_the_budget_are_counted_as_other() -> None:
    registry = MetricsRegistry(upstream="http://ollama:11434")
    for index in range(MAX_MODEL_LABELS + 3):
        registry.record_done("chat", {"model": f"m{index}", "done": True}, None)
    registry.record_done("chat", {"model": "M0:LATEST", "done": True}, None)
    registry.record_done("chat", {"done": True}, None)

    series = registry.snapshot()["llmtracefx_ollama_generations_total"]
    models = {key[1]: count for key, count in series.items()}
    assert len(models) == MAX_MODEL_LABELS + 2
    assert models["m0:latest"] == 2
    assert models["other"] == 3
    assert models["unknown"] == 1


@pytest.mark.parametrize(
    ("lines", "reason"),
    [
        (chat_lines("a", done=None) + [b'{"error":"model crashed"}\n'], "stream_error"),
        (chat_lines("a", done=None), "stream_truncated"),
        (chat_lines("a", done=None) + [b"{not json\n"], "stream_decode"),
    ],
)
def test_a_stream_without_a_good_done_chunk_is_a_failure_not_a_generation(
    upstream: FakeOllama, proxy: RunningExporter, lines: list[bytes], reason: str
) -> None:
    upstream.script = lambda handler, seen: handler.ndjson(lines)

    status, _, body = call(proxy, "POST", "/api/chat", b"{}")

    assert status == 200 and body == b"".join(lines)
    found = samples(proxy)
    assert (
        value(
            found, "llmtracefx_ollama_proxy_failures_total", route="chat", reason=reason
        )
        == 1
    )
    assert not [key for key in found if "generations" in key[0]]


def test_ollama_dying_mid_stream_is_passed_on_as_a_broken_response(
    upstream: FakeOllama, proxy: RunningExporter
) -> None:
    upstream.script = lambda handler, seen: handler.ndjson(
        chat_lines("a", done=None), finish=False
    )
    connection = connect(proxy)
    connection.request("POST", "/api/chat", body=b"{}")
    response = connection.getresponse()
    with pytest.raises(http.client.IncompleteRead):
        response.read()
    connection.close()

    found = samples(proxy)
    assert (
        value(
            found,
            "llmtracefx_ollama_proxy_failures_total",
            route="chat",
            reason="upstream_error",
        )
        == 1
    )


def test_a_short_content_length_body_is_an_upstream_error(
    upstream: FakeOllama, proxy: RunningExporter
) -> None:
    def short(handler: _Upstream, seen: Seen) -> None:
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", "100")
        handler.end_headers()
        handler.wfile.write(b'{"done":')
        handler.close_connection = True

    upstream.script = short
    connection = connect(proxy)
    connection.request("POST", "/api/generate", body=b"{}")
    with pytest.raises(http.client.IncompleteRead):
        connection.getresponse().read()
    connection.close()

    found = samples(proxy)
    assert (
        value(
            found,
            "llmtracefx_ollama_proxy_failures_total",
            route="generate",
            reason="upstream_error",
        )
        == 1
    )
    assert len([key for key in found if "failures" in key[0]]) == 1


def test_an_unreachable_ollama_is_a_502(upstream: FakeOllama) -> None:
    root = upstream.root
    upstream.shutdown()
    upstream.server_close()
    with exporter(root) as running:
        status, _, body = call(running, "POST", "/api/chat", b"{}")
        assert status == 502
        assert b"could not be reached" in body
        found = samples(running)
        assert (
            value(
                found,
                "llmtracefx_ollama_proxy_failures_total",
                route="chat",
                reason="upstream_unreachable",
            )
            == 1
        )
        assert not [key for key in found if "requests_total" in key[0]]


def test_a_client_that_hangs_up_mid_stream_is_counted(
    upstream: FakeOllama, proxy: RunningExporter
) -> None:
    lines = chat_lines(*(["token " * 200] * 400))
    upstream.script = lambda handler, seen: handler.ndjson(lines, delay=0.002)
    with socket.create_connection(
        ("127.0.0.1", proxy.server.server_address[1]), timeout=5
    ) as sock:
        sock.sendall(
            b"POST /api/chat HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}"
        )
        assert sock.recv(64).startswith(b"HTTP/1.1 200")

    def counted() -> bool:
        series = proxy.registry.snapshot()["llmtracefx_ollama_proxy_failures_total"]
        return series.get(("chat", "client_closed")) == 1

    wait_for(counted)
    wait_for(
        lambda: proxy.registry.snapshot()["llmtracefx_ollama_proxy_in_flight_requests"][
            ("chat",)
        ]
        == 0
    )


def test_request_headers_and_bodies_are_forwarded_without_hop_by_hop_fields(
    upstream: FakeOllama,
) -> None:
    with exporter(upstream.root + "/ollama/") as running:
        call(
            running,
            "POST",
            "/api/chat?x=1",
            b'{"model":"m"}',
            {
                "Authorization": "Bearer t",
                "Connection": "keep-alive, X-Secret-Hop",
                "X-Secret-Hop": "1",
                "Keep-Alive": "timeout=5",
                "Proxy-Authorization": "Basic abc",
                "Accept-Encoding": "gzip",
            },
        )
        call(
            running,
            "POST",
            "/api/tags",
            iter([b'{"a":', b"1}"]),  # type: ignore[arg-type]
            {"Accept-Encoding": "gzip"},
        )

    chat, tags = upstream.seen
    assert chat.path == "/ollama/api/chat?x=1" and chat.body == b'{"model":"m"}'
    names = {name.lower(): value for name, value in chat.headers}
    assert names["host"] == upstream.root.removeprefix("http://")
    assert names["authorization"] == "Bearer t"
    assert names["content-length"] == "13"
    for dropped in (
        "connection",
        "x-secret-hop",
        "keep-alive",
        "proxy-authorization",
        "accept-encoding",
    ):
        assert dropped not in names
    assert tags.path == "/ollama/api/tags" and tags.body == b'{"a":1}'
    tag_names = {name.lower(): value for name, value in tags.headers}
    assert tag_names["transfer-encoding"] == "chunked"
    assert tag_names["accept-encoding"] == "gzip"


@pytest.mark.parametrize(
    ("request_bytes", "status"),
    [
        (b"GET http://169.254.169.254/ HTTP/1.1\r\nHost: x\r\n\r\n", b"400"),
        (b"GET /../admin HTTP/1.1\r\nHost: x\r\n\r\n", b"400"),
        (b"GET /api/./../../admin HTTP/1.1\r\nHost: x\r\n\r\n", b"400"),
        (b"GET /%2E%2e/admin HTTP/1.1\r\nHost: x\r\n\r\n", b"400"),
        (b"GET /%252e%252e/admin HTTP/1.1\r\nHost: x\r\n\r\n", b"400"),
        (b"GET /api%2F..%2fadmin HTTP/1.1\r\nHost: x\r\n\r\n", b"400"),
        (b"GET /api\\..\\admin HTTP/1.1\r\nHost: x\r\n\r\n", b"400"),
        (b"GET /..;/admin HTTP/1.1\r\nHost: x\r\n\r\n", b"400"),
        (b"GET /..# HTTP/1.1\r\nHost: x\r\n\r\n", b"400"),
        (b"GET /api/%zz HTTP/1.1\r\nHost: x\r\n\r\n", b"400"),
        (b"GET /api/%%32e%%32e/x HTTP/1.1\r\nHost: x\r\n\r\n", b"400"),
        (b"GET /api/" + b"%25" * 21000 + b"41 HTTP/1.1\r\nHost: x\r\n\r\n", b"400"),
        (
            b"POST /api/chat HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            b"400",
        ),
        (
            b"POST /api/chat HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: gzip\r\n\r\n",
            b"501",
        ),
        (b"POST /api/chat HTTP/1.1\r\nHost: x\r\nContent-Length: -1\r\n\r\n", b"400"),
        (
            b"POST /api/chat HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"
            b"zz\r\n",
            b"400",
        ),
        (b"POST /metrics HTTP/1.1\r\nHost: x\r\nContent-Length: 0\r\n\r\n", b"405"),
    ],
)
def test_requests_the_proxy_cannot_forward_safely_are_refused_locally(
    upstream: FakeOllama, proxy: RunningExporter, request_bytes: bytes, status: bytes
) -> None:
    reply = raw(proxy, request_bytes)

    assert reply.startswith(b"HTTP/1.1 " + status)
    assert b"ollama-exporter:" in reply
    assert upstream.seen == []


def test_head_and_keep_alive_pass_through(
    upstream: FakeOllama, proxy: RunningExporter
) -> None:
    upstream.script = lambda handler, seen: handler.json(200, {"path": seen.path})
    connection = connect(proxy)
    connection.request("HEAD", "/")
    head = connection.getresponse()
    assert head.status == 200 and head.read() == b""
    assert head.getheader("Content-Length") == str(len(b'{"path": "/"}'))
    connection.request("GET", "/api/version")
    first = connection.getresponse()
    assert json.loads(first.read()) == {"path": "/api/version"}
    sock = connection.sock
    connection.request("GET", "/api/tags")
    assert json.loads(connection.getresponse().read()) == {"path": "/api/tags"}
    assert connection.sock is sock
    connection.close()
    assert [seen.method for seen in upstream.seen] == ["HEAD", "GET", "GET"]


def test_an_http_1_0_client_gets_a_close_delimited_stream(
    upstream: FakeOllama, proxy: RunningExporter
) -> None:
    lines = chat_lines("a")
    upstream.script = lambda handler, seen: handler.ndjson(lines)

    reply = raw(proxy, b"POST /api/chat HTTP/1.0\r\nContent-Length: 2\r\n\r\n{}")

    head, _, body = reply.partition(b"\r\n\r\n")
    assert b"Transfer-Encoding" not in head and b"Connection: close" in head
    assert body == b"".join(lines)


def test_metrics_path_is_served_locally_and_api_routes_are_not_shadowed(
    upstream: FakeOllama,
) -> None:
    with exporter(upstream.root, metrics_path="/stats/ollama") as running:
        status, _, body = call(running, "GET", "/stats/ollama")
        assert status == 200 and b"llmtracefx_ollama_exporter_info" in body
        call(running, "GET", "/metrics")
    assert [seen.path for seen in upstream.seen] == ["/metrics"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"upstream": "http://user:secret@127.0.0.1:11434"}, "credentials"),
        ({"upstream": "http://127.0.0.1:11434/?token=secret"}, "query"),
        ({"upstream": "http://127.0.0.1:11434/api/chat"}, "server root"),
        ({"upstream": "ftp://127.0.0.1"}, "http or https"),
        ({"host": "0.0.0.0"}, "--allow-remote"),
        ({"port": 70000}, "--port"),
        ({"metrics_path": "metrics"}, "--metrics-path"),
        ({"metrics_path": "/api/metrics"}, "/api or /v1"),
        ({"timeout_seconds": 0}, "--timeout"),
        ({"otlp_endpoint": "http://127.0.0.1:4318"}, "full metrics URL"),
        ({"otlp_interval_seconds": 0.5}, "--otlp-interval"),
    ],
)
def test_settings_refuse_unsafe_or_meaningless_values(
    overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(ExporterError) as caught:
        ExporterSettings(**overrides)
    assert message in str(caught.value)
    assert "secret" not in str(caught.value)


def test_settings_accept_plain_http_to_a_compose_service_and_remote_when_asked() -> (
    None
):
    settings = ExporterSettings(
        upstream="http://ollama:11434",
        host="0.0.0.0",
        allow_remote=True,
        otlp_endpoint="http://otel-collector:4318/v1/metrics",
    )
    assert settings.upstream_parts.hostname == "ollama"


def test_cli_refuses_a_public_listener(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        cli.main(["ollama-exporter", "--host", "0.0.0.0"])
    assert exited.value.code == 2
    assert "--allow-remote" in capsys.readouterr().err


class FakeCollector(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Collector)
        self.payloads: list[dict[str, Any]] = []
        self.status = 200


class _Collector(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: FakeCollector

    def log_message(self, *args: Any) -> None:
        pass

    def do_POST(self) -> None:  # noqa: N802
        assert self.path == "/v1/metrics"
        assert self.headers["Content-Type"] == "application/json"
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.payloads.append(json.loads(body))
        self.send_response(self.server.status)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")


def test_otlp_push_carries_the_same_numbers_and_their_provenance(
    upstream: FakeOllama,
) -> None:
    collector = FakeCollector()
    threading.Thread(
        target=collector.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    ).start()
    endpoint = f"http://127.0.0.1:{collector.server_address[1]}/v1/metrics"
    upstream.script = lambda handler, seen: handler.ndjson(chat_lines("a"))
    err = io.StringIO()
    settings = ExporterSettings(
        upstream=upstream.root,
        port=0,
        otlp_endpoint=endpoint,
        otlp_interval_seconds=3600,
    )
    running = start_exporter(settings, err=err)
    try:
        call(running, "POST", "/api/chat", b"{}")
        settle(running)
        assert running.pusher is not None
        assert running.pusher.push()
        collector.status = 503
        assert not running.pusher.push()
        assert not running.pusher.push()
        collector.status = 200
    finally:
        running.close()
        collector.shutdown()
        collector.server_close()

    assert len(collector.payloads) == 4
    assert err.getvalue().count("failed (HTTP 503)") == 1
    assert err.getvalue().count("recovered") == 1
    resource = collector.payloads[0]["resourceMetrics"][0]
    attributes = {
        item["key"]: item["value"] for item in resource["resource"]["attributes"]
    }
    assert attributes["service.name"] == {"stringValue": "llmtracefx-ollama-exporter"}
    assert attributes["server.port"] == {"intValue": str(upstream.server_address[1])}
    metrics = {
        metric["name"]: metric for metric in resource["scopeMetrics"][0]["metrics"]
    }
    histogram = metrics["llmtracefx.ollama.eval_duration"]["histogram"]
    assert histogram["aggregationTemporality"] == 2
    (point,) = histogram["dataPoints"]
    assert point["count"] == "1" and point["sum"] == 1.5
    assert point["min"] == point["max"] == 1.5
    assert {item["key"]: item["value"] for item in point["attributes"]} == {
        "llmtracefx.ollama.route": {"stringValue": "chat"},
        "gen_ai.response.model": {"stringValue": MODEL},
        "llmtracefx.ollama.done_reason": {"stringValue": "stop"},
        "llmtracefx.provenance": {"stringValue": "provider_reported"},
        "llmtracefx.source": {"stringValue": "ollama_metrics"},
    }
    requests = metrics["llmtracefx.ollama.proxy.requests"]["sum"]
    assert requests["isMonotonic"] is True
    (request_point,) = requests["dataPoints"]
    assert request_point["asInt"] == "1"
    assert {"key": "http.response.status_code", "value": {"intValue": "200"}} in (
        request_point["attributes"]
    )
    failures = running.registry.snapshot()["llmtracefx_ollama_otlp_push_failures_total"]
    assert failures == {("http_status",): 2}
