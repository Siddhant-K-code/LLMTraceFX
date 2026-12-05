"""``audit-engine`` against simulated engines. Nothing is sent."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from llmtracefx.optimizer.cli import main
from llmtracefx.optimizer.collectors.openai_api import (
    HTTPRequest,
    TransportConnectionError,
)
from llmtracefx.optimizer.engine_audit import cli as audit_cli
from llmtracefx.optimizer.engine_audit.lmstudio import (
    LmStudioAuditConfig,
    run_lmstudio_audit,
)
from llmtracefx.optimizer.engine_audit.mlx_lm import (
    MlxLmAuditConfig,
    parse_fingerprint,
    run_mlx_lm_audit,
)
from llmtracefx.optimizer.engine_audit.ollama import (
    OllamaAuditConfig,
    run_ollama_audit,
)
from llmtracefx.optimizer.engine_audit.probes import (
    CONFIG_ECHO,
    CONTEXT_FIT,
    INCONCLUSIVE,
    NOT_OBSERVED,
    OBSERVED,
    OVERFLOW,
    PREFIX_CACHE,
    PROBES,
    UNSUPPORTED,
    EngineAuditError,
    Sample,
    classify_config_echo,
    classify_context_fit,
    classify_overflow,
    classify_prefix_cache,
    fit_calibration,
    random_nonce,
)

ROOT = "http://127.0.0.1:11434"
MODEL = "qwen2.5:0.5b"
CODE = re.compile(r"The access code is (\S+)\.")


@dataclass
class FakeResponse:
    status_code: int
    chunks: Sequence[bytes]

    def iter_bytes(self) -> Iterator[bytes]:
        yield from self.chunks

    def close(self) -> None:
        pass


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def advance(self, ms: float) -> None:
        self.now += ms / 1000.0

    def __call__(self) -> float:
        self.now += 0.0001
        return self.now


@dataclass
class FakeOllama:
    """Enough of Ollama for the probes.

    A prompt costs ``intercept + per_record * records`` tokens. Over the
    context, ``overflow`` decides: ``truncate`` keeps the last half like
    Ollama does, ``refuse`` answers HTTP 400, and ``unauthorized`` and
    ``rate_limited`` answer 401 and 429 as a proxy might. ``cache`` decides what a
    repeated prompt costs: ``reuse`` skips its prefill, ``recompute`` does
    not, and ``claim`` recomputes while reporting it cached.
    """

    clock: Clock
    context: int | None = 2048
    report_context: bool = True
    trained: int = 32768
    overflow: str = "truncate"
    cache: str = "reuse"
    report_counts: bool = True
    chat_status: int = 200
    up: bool = True
    intercept: int = 78
    per_record: int = 18
    ms_per_token: float = 0.05
    seen: set[str] = field(default_factory=set)
    requests: list[HTTPRequest] = field(default_factory=list)
    chat_bodies: list[dict[str, Any]] = field(default_factory=list)

    def open_stream(self, request: HTTPRequest) -> FakeResponse:
        self.requests.append(request)
        if not self.up:
            raise TransportConnectionError("refused")
        path = request.url.removeprefix(ROOT)
        if path == "/api/version":
            return self._json({"version": "0.35.1"})
        if path == "/api/ps":
            entry: dict[str, Any] = {"name": MODEL, "model": MODEL, "digest": "ab" * 32}
            if self.report_context and self.context is not None:
                entry["context_length"] = self.context
            return self._json({"models": [entry]})
        if path == "/api/show":
            return self._json(
                {
                    "model_info": {
                        "general.architecture": "qwen2",
                        "qwen2.context_length": self.trained,
                    }
                }
            )
        assert path == "/api/chat", path
        body = json.loads(request.body)
        self.chat_bodies.append(body)
        if self.chat_status != 200:
            return self._json({"error": "model not found"}, self.chat_status)
        return self._chat(body["messages"][-1]["content"])

    def _json(self, payload: Any, status: int = 200) -> FakeResponse:
        return FakeResponse(status, [json.dumps(payload).encode()])

    def _chat(self, prompt: str) -> FakeResponse:
        tokens = self.intercept + self.per_record * prompt.count("Record ")
        cut = self.context is not None and tokens > self.context
        if cut and self.overflow == "refuse":
            return self._json(
                {"error": "the input length exceeds the context length"}, 400
            )
        if cut and self.overflow == "unauthorized":
            return self._json({"error": "invalid token"}, 401)
        if cut and self.overflow == "rate_limited":
            return self._json({"error": "too many tokens per minute"}, 429)
        evaluated = self.context // 2 + 2 if cut and self.context else tokens
        warm = prompt in self.seen
        self.seen.add(prompt)
        cached = evaluated - 1 if warm and self.cache != "recompute" else 20
        prefill = 1 if warm and self.cache == "reuse" else evaluated
        self.clock.advance(prefill * self.ms_per_token)
        match = CODE.search(prompt)
        answer = "unknown" if cut or match is None else match.group(1)
        final: dict[str, Any] = {
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "load_duration": 1_000_000,
        }
        if self.report_counts:
            final.update(
                prompt_eval_count=evaluated,
                prompt_eval_cached_count=cached,
                prompt_eval_duration=int(prefill * self.ms_per_token * 1e6),
            )
        lines = [
            {"message": {"role": "assistant", "content": answer}, "done": False},
            final,
        ]
        return FakeResponse(200, [(json.dumps(line) + "\n").encode() for line in lines])


def audit(engine: FakeOllama, **overrides: Any) -> Any:
    values: dict[str, Any] = {"model": MODEL, "base_url": ROOT, "num_ctx": 2048}
    values.update(overrides)
    return run_ollama_audit(
        OllamaAuditConfig(**values), transport=engine, clock=engine.clock
    )


def sent_tokens(engine: FakeOllama) -> list[int]:
    return [
        engine.intercept
        + engine.per_record * body["messages"][-1]["content"].count("Record ")
        for body in engine.chat_bodies
    ]


def outcomes(report: Any) -> dict[str, tuple[str, str]]:
    return {probe.probe: (probe.outcome, probe.reason) for probe in report.probes}


def sample(
    *,
    ttft: float | None = 100.0,
    prompt: int | None = 1000,
    cached: int | None = 0,
    predicted: float | None = 1000.0,
    status: int | None = 200,
    failure: str | None = None,
    error: str | None = None,
) -> Sample:
    return Sample(
        prompt_sha256="0" * 64,
        units=50,
        predicted_tokens=predicted,
        http_status=status,
        failure=failure,
        error=error,
        ttft_ms=ttft,
        prompt_tokens=prompt,
        cached_tokens=cached,
        prompt_eval_ms=None,
        done_reason="stop",
        needle_found=None,
    )


def test_random_nonce_is_fixed_length_digits() -> None:
    nonces = {random_nonce() for _ in range(50)}
    assert len(nonces) == 50
    assert all(len(nonce) == 12 and nonce.isdigit() for nonce in nonces)


def test_calibration_recovers_a_line_and_flags_a_curve() -> None:
    line = fit_calibration([(2, 114), (5, 168), (8, 222)])
    assert line is not None and line.linear
    assert line.intercept == pytest.approx(78)
    assert line.tokens_per_unit == pytest.approx(18)
    assert line.units_at_most(1734) == 92
    assert line.units_at_least(3072) == 167
    curve = fit_calibration([(2, 114), (5, 200), (8, 222)])
    assert curve is not None and not curve.linear
    assert fit_calibration([(2, 100), (8, 100)]) is None


@pytest.mark.parametrize(
    ("cold", "warm", "cold_cached", "warm_cached", "expected"),
    [
        (100, 10, 0, 990, (OBSERVED, "reused")),
        (100, 10, 0, 0, (INCONCLUSIVE, "speedup_without_reported_reuse")),
        (100, 95, 0, 0, (NOT_OBSERVED, "recomputed")),
        (100, 95, 0, 990, (NOT_OBSERVED, "reported_reuse_without_speedup")),
        (20, 19, 0, 0, (INCONCLUSIVE, "prefill_too_short")),
        (100, 10, 600, 990, (INCONCLUSIVE, "cold_already_cached")),
        (100, 65, 0, 990, (INCONCLUSIVE, "between_thresholds")),
    ],
)
def test_prefix_cache_rules(
    cold: float,
    warm: float,
    cold_cached: int,
    warm_cached: int,
    expected: tuple[str, str],
) -> None:
    pairs = [
        (sample(ttft=cold, cached=cold_cached), sample(ttft=warm, cached=warm_cached))
    ] * 3
    result = classify_prefix_cache(pairs)
    assert (result.outcome, result.reason) == expected


@pytest.mark.parametrize(
    ("evaluated", "status", "error", "fit", "overflow"),
    [
        (1000, 200, None, (OBSERVED, "evaluated_whole"), (INCONCLUSIVE, "not_over_context")),
        (500, 200, None, (NOT_OBSERVED, "cut_within_context"), (NOT_OBSERVED, "silently_truncated")),
        (930, 200, None, (INCONCLUSIVE, "near_threshold"), (INCONCLUSIVE, "near_threshold")),
        (None, 200, None, (UNSUPPORTED, "no_prompt_count"), (UNSUPPORTED, "no_prompt_count")),
        (None, 400, "HTTP 400: request (5630 tokens) exceeds the available context size (2048 tokens)", (NOT_OBSERVED, "refused_within_context"), (OBSERVED, "refused")),
        (None, 400, "HTTP 400: prompt too long", (NOT_OBSERVED, "refused_within_context"), (OBSERVED, "refused")),
        (None, 422, "HTTP 422: input length is over the maximum", (NOT_OBSERVED, "refused_within_context"), (OBSERVED, "refused")),
        (None, 400, "HTTP 400: n_keep: 8485 >= n_ctx: 8192", (NOT_OBSERVED, "refused_within_context"), (OBSERVED, "refused")),
        (None, 400, "HTTP 400: invalid content-length", (INCONCLUSIVE, "request_failed"), (INCONCLUSIVE, "request_failed")),
        (None, 400, "HTTP 400: context canceled", (INCONCLUSIVE, "request_failed"), (INCONCLUSIVE, "request_failed")),
        (None, 401, "HTTP 401: invalid token", (INCONCLUSIVE, "request_failed"), (INCONCLUSIVE, "request_failed")),
        (None, 403, "HTTP 403: context access denied", (INCONCLUSIVE, "request_failed"), (INCONCLUSIVE, "request_failed")),
        (None, 404, "HTTP 404: model not found", (INCONCLUSIVE, "request_failed"), (INCONCLUSIVE, "request_failed")),
        (None, 429, "HTTP 429: too many tokens per minute", (INCONCLUSIVE, "request_failed"), (INCONCLUSIVE, "request_failed")),
        (None, 500, "HTTP 500: boom", (INCONCLUSIVE, "request_failed"), (INCONCLUSIVE, "request_failed")),
        (None, 500, "HTTP 500: input exceeds the context", (INCONCLUSIVE, "request_failed"), (INCONCLUSIVE, "request_failed")),
        (None, None, "context deadline exceeded", (INCONCLUSIVE, "request_failed"), (INCONCLUSIVE, "request_failed")),
        (None, None, "timed out", (INCONCLUSIVE, "request_failed"), (INCONCLUSIVE, "request_failed")),
    ],
)  # fmt: skip
def test_context_rules(
    evaluated: int | None,
    status: int | None,
    error: str | None,
    fit: tuple[str, str],
    overflow: tuple[str, str],
) -> None:
    measured = sample(
        prompt=evaluated,
        status=status,
        error=error,
        failure=None if error is None else "failed",
    )
    fit_result = classify_context_fit(measured, context=2048)
    overflow_result = classify_overflow(measured, context=2048)
    assert (fit_result.outcome, fit_result.reason) == fit
    assert (overflow_result.outcome, overflow_result.reason) == overflow


@pytest.mark.parametrize(
    ("requested", "effective", "expected"),
    [
        (2048, 2048, (OBSERVED, "matches_request")),
        (65536, 32768, (NOT_OBSERVED, "changed")),
        (None, 4096, (INCONCLUSIVE, "not_requested")),
        (2048, None, (UNSUPPORTED, "no_effective_context")),
    ],
)
def test_config_echo_rules(
    requested: int | None, effective: int | None, expected: tuple[str, str]
) -> None:
    result = classify_config_echo(
        requested=requested, effective=effective, trained=32768
    )
    assert (result.outcome, result.reason) == expected


def test_silent_truncation_is_not_observed_and_exits_2() -> None:
    engine = FakeOllama(Clock())
    report = audit(engine)
    assert outcomes(report) == {
        CONFIG_ECHO: (OBSERVED, "matches_request"),
        PREFIX_CACHE: (OBSERVED, "reused"),
        CONTEXT_FIT: (OBSERVED, "evaluated_whole"),
        OVERFLOW: (NOT_OBSERVED, "silently_truncated"),
    }
    assert report.exit_code == 2
    overflow = report.probes[-1]
    assert overflow.remedy is not None and "truncate: false" in overflow.remedy
    assert overflow.evidence["request"]["needle_found"] is False
    assert report.probes[2].evidence["request"]["needle_found"] is True
    assert report.calibration is not None
    assert report.calibration.intercept == pytest.approx(78)
    assert report.model.digest == "ab" * 32
    assert report.model.trained_context == 32768

    # One set of options throughout, since a num_ctx change reloads the model.
    options = {
        json.dumps(body["options"], sort_keys=True) for body in engine.chat_bodies
    }
    assert options == {
        json.dumps(
            {"num_ctx": 2048, "num_predict": 16, "seed": 0, "temperature": 0.0},
            sort_keys=True,
        )
    }
    assert all("think" not in body for body in engine.chat_bodies)

    # Each cold run is a new prompt; its warm run repeats it.
    pairs = report.probes[1].evidence["pairs"]
    colds = [pair["cold"]["prompt_sha256"] for pair in pairs]
    assert len(set(colds)) == len(colds)
    assert all(
        pair["warm"]["prompt_sha256"] == pair["cold"]["prompt_sha256"] for pair in pairs
    )

    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["kind"] == "llmtracefx.engine_audit"
    assert payload["counts"] == {
        OBSERVED: 3,
        NOT_OBSERVED: 1,
        INCONCLUSIVE: 0,
        UNSUPPORTED: 0,
    }
    assert "access code" not in json.dumps(payload)


def test_refused_overflow_and_recomputed_cache() -> None:
    report = audit(FakeOllama(Clock(), overflow="refuse", cache="recompute"))
    assert outcomes(report)[OVERFLOW] == (OBSERVED, "refused")
    assert outcomes(report)[PREFIX_CACHE] == (NOT_OBSERVED, "recomputed")
    report = audit(FakeOllama(Clock(), overflow="refuse", cache="claim"))
    assert outcomes(report)[PREFIX_CACHE] == (
        NOT_OBSERVED,
        "reported_reuse_without_speedup",
    )
    assert audit(FakeOllama(Clock(), overflow="refuse")).exit_code == 0


@pytest.mark.parametrize("overflow", ["unauthorized", "rate_limited"])
def test_overflow_failing_for_another_reason_is_not_a_refusal(overflow: str) -> None:
    report = audit(FakeOllama(Clock(), overflow=overflow))
    assert outcomes(report)[OVERFLOW] == (INCONCLUSIVE, "request_failed")
    assert outcomes(report)[CONTEXT_FIT] == (OBSERVED, "evaluated_whole")


def test_clamped_context_names_the_cap() -> None:
    engine = FakeOllama(Clock(), context=32768)
    report = audit(engine, num_ctx=65536, probes=(CONFIG_ECHO,))
    (echo,) = report.probes
    assert (echo.outcome, echo.reason) == (NOT_OBSERVED, "changed")
    assert echo.remedy is not None and "32768 or less" in echo.remedy
    assert not engine.chat_bodies[1:], "only the warm-up is sent"


def test_prompt_cap_and_small_context_send_nothing_oversized() -> None:
    report = audit(
        FakeOllama(Clock(), context=4096), num_ctx=4096, max_prompt_tokens=4096
    )
    assert outcomes(report)[CONTEXT_FIT] == (OBSERVED, "evaluated_whole")
    assert outcomes(report)[OVERFLOW] == (INCONCLUSIVE, "over_prompt_cap")

    # Calibration stays under the cap too, however large the context.
    engine = FakeOllama(Clock(), context=32768)
    report = audit(engine, num_ctx=32768, max_prompt_tokens=4096)
    assert max(sent_tokens(engine)) <= 4096
    assert outcomes(report)[CONTEXT_FIT] == (INCONCLUSIVE, "over_prompt_cap")

    # A template near the cap stops calibration before a prompt crosses it:
    # from the warm-up alone (950), or once the first point gives the slope.
    for intercept, sent in ((950, 1), (900, 2)):
        engine = FakeOllama(Clock(), intercept=intercept)
        report = audit(engine, max_prompt_tokens=1000)
        assert {probe: outcomes(report)[probe] for probe in PROBES[1:]} == (
            dict.fromkeys(PROBES[1:], (INCONCLUSIVE, "over_prompt_cap"))
        )
        assert len(engine.chat_bodies) == sent
        assert max(sent_tokens(engine)) <= 1000

    # A template that fills most of the context leaves no fitting prompt.
    report = audit(FakeOllama(Clock(), intercept=1750), probes=(CONTEXT_FIT,))
    assert outcomes(report)[CONTEXT_FIT] == (INCONCLUSIVE, "context_too_small")

    engine = FakeOllama(Clock(), context=256)
    report = audit(engine, num_ctx=256)
    assert {probe: outcomes(report)[probe] for probe in PROBES[1:]} == dict.fromkeys(
        PROBES[1:], (INCONCLUSIVE, "context_too_small")
    )
    assert len(engine.chat_bodies) == 1


def test_missing_server_facts_are_unsupported() -> None:
    engine = FakeOllama(Clock(), report_context=False)
    report = audit(engine, num_ctx=None)
    assert set(outcomes(report).values()) == {
        (UNSUPPORTED, "no_effective_context"),
        (UNSUPPORTED, "no_context_length"),
    }
    assert any("context_length" in note for note in report.model.notes)

    # A requested context still sizes the probes when /api/ps is silent.
    report = audit(FakeOllama(Clock(), report_context=False))
    assert outcomes(report)[OVERFLOW] == (NOT_OBSERVED, "silently_truncated")

    # ... capped at the trained maximum, as Ollama caps num_ctx.
    engine = FakeOllama(Clock(), context=4096, trained=4096, report_context=False)
    report = audit(engine, num_ctx=8192, probes=(CONTEXT_FIT,))
    assert outcomes(report)[CONTEXT_FIT] == (OBSERVED, "evaluated_whole")
    assert any("4096-token context" in note for note in report.model.notes)

    report = audit(FakeOllama(Clock(), report_counts=False))
    assert {probe: outcomes(report)[probe] for probe in PROBES[1:]} == dict.fromkeys(
        PROBES[1:], (UNSUPPORTED, "no_prompt_count")
    )


def test_warmup_failure_explains_itself() -> None:
    with pytest.raises(EngineAuditError, match="ollama pull qwen2.5:0.5b"):
        audit(FakeOllama(Clock(), chat_status=404))
    with pytest.raises(EngineAuditError, match="is Ollama running"):
        audit(FakeOllama(Clock(), up=False))


@pytest.mark.parametrize(
    "overrides",
    [{"pairs": 0}, {"max_warm_ratio": 0.8}, {"probes": ()}, {"num_ctx": 0}],
)
def test_config_rejects_bad_settings(overrides: dict[str, Any]) -> None:
    with pytest.raises(EngineAuditError):
        OllamaAuditConfig(model=MODEL, **overrides)


def test_cli_writes_the_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        audit_cli, "UrllibStreamingTransport", lambda: FakeOllama(Clock())
    )
    argv = ["audit-engine", "--engine", "ollama", "--model", MODEL]
    with pytest.raises(SystemExit) as exited:
        main([*argv, "--num-ctx", "2048", "--output-dir", str(tmp_path)])
    assert exited.value.code == 2
    payload = json.loads((tmp_path / "engine_audit.json").read_text())
    assert payload["engine"] == {
        "name": "ollama",
        "endpoint": ROOT,
        "version": "0.35.1",
        "version_source": f"GET {ROOT}/api/version",
        "version_error": None,
    }
    assert payload["exit_code"] == 2
    out = capsys.readouterr().out
    assert "overflow      NOT OBSERVED" in out
    assert "Remedy: send truncate: false" in out

    with pytest.raises(SystemExit) as exited:
        main([*argv, "--pairs", "0", "--output-dir", str(tmp_path / "bad")])
    assert exited.value.code == 1
    assert "--pairs must be from 1 to 10" in capsys.readouterr().err
    assert not (tmp_path / "bad").exists()


MLX_ROOT = "http://127.0.0.1:8080"
MLX_MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
MLX_FINGERPRINT = "0.32.2-0.32.5-macOS-15.5-arm64-arm-64bit-applegpu_g15s"
LMS_ROOT = "http://localhost:1234"
LMS_MODEL = "qwen2.5-0.5b-instruct"
LMS_RUNTIME = "llama.cpp-mac-arm64-apple-metal-advsimd"
LMS_REFUSAL = (
    "Trying to keep the first {tokens} tokens when context the overflows. "
    "However, the model is loaded with context length of only {context} "
    "tokens, which is not enough. Try to load the model with a larger "
    "context length, or provide a shorter input"
)


@dataclass
class FakeCompat:
    """Enough of mlx_lm.server, or of LM Studio when ``lmstudio`` is set.

    mlx_lm.server evaluates every prompt whole and reports cached tokens.
    LM Studio has a loaded ``context`` and no cached tokens; over it,
    ``overflow`` decides: ``refuse`` answers HTTP 400 as LM Studio does and
    ``truncate`` keeps the last half. ``models_api`` picks which of LM
    Studio's model lists answer: ``v1`` (both), ``v0`` or ``none``.
    """

    clock: Clock
    lmstudio: bool = False
    context: int = 4096
    trained: int = 32768
    overflow: str = "refuse"
    cache: str = "reuse"
    report_usage: bool = True
    send_done: bool = True
    listed: tuple[str, ...] = (MLX_MODEL,)
    models_api: str = "v1"
    instances: int = 1
    up: bool = True
    chat_status: int = 200
    intercept: int = 30
    per_record: int = 18
    ms_per_token: float = 0.05
    seen: set[str] = field(default_factory=set)
    requests: list[HTTPRequest] = field(default_factory=list)
    chat_bodies: list[dict[str, Any]] = field(default_factory=list)

    def open_stream(self, request: HTTPRequest) -> FakeResponse:
        self.requests.append(request)
        if not self.up:
            raise TransportConnectionError("refused")
        path = request.url.removeprefix(LMS_ROOT if self.lmstudio else MLX_ROOT)
        if path == "/v1/chat/completions":
            body = json.loads(request.body)
            self.chat_bodies.append(body)
            if self.chat_status != 200:
                return self._json({"error": {"message": "no model"}}, self.chat_status)
            return self._chat(body)
        if not self.lmstudio:
            assert path == "/v1/models", path
            data = [{"id": name, "object": "model"} for name in self.listed]
            return self._json({"object": "list", "data": data})
        if path == "/api/v0/chat/completions":
            return self._json(
                {
                    "choices": [
                        {"message": {"content": "OK"}, "finish_reason": "stop"}
                    ],
                    "model_info": {"format": "gguf", "context_length": self.context},
                    "runtime": {"name": LMS_RUNTIME, "version": "1.52.1"},
                }
            )
        if path == "/api/v1/models" and self.models_api == "v1":
            loaded = [
                {
                    "id": LMS_MODEL if n == 0 else f"{LMS_MODEL}:{n + 1}",
                    "config": {"context_length": self.context * (n + 1)},
                }
                for n in range(self.instances)
            ]
            entry = {
                "type": "llm",
                "key": LMS_MODEL,
                "format": "gguf",
                "max_context_length": self.trained,
                "loaded_instances": loaded,
            }
            return self._json({"models": [entry]})
        if path == "/api/v0/models" and self.models_api != "none":
            entry = {
                "id": LMS_MODEL,
                "state": "loaded",
                "max_context_length": self.trained,
                "loaded_context_length": self.context,
            }
            return self._json({"object": "list", "data": [entry]})
        return self._json({"error": "Unexpected endpoint or method."}, 404)

    def _json(self, payload: Any, status: int = 200) -> FakeResponse:
        return FakeResponse(status, [json.dumps(payload).encode()])

    def _chat(self, body: dict[str, Any]) -> FakeResponse:
        prompt = body["messages"][-1]["content"]
        tokens = self.intercept + self.per_record * prompt.count("Record ")
        cut = self.lmstudio and tokens > self.context
        if cut and self.overflow == "refuse":
            refusal = LMS_REFUSAL.format(tokens=tokens, context=self.context)
            return self._json({"error": refusal}, 400)
        evaluated = self.context // 2 if cut else tokens
        warm = prompt in self.seen
        self.seen.add(prompt)
        prefill = 1 if warm and self.cache == "reuse" else evaluated
        self.clock.advance(prefill * self.ms_per_token)
        match = CODE.search(prompt)
        answer = "unknown" if cut or match is None else match.group(1)
        usage: dict[str, Any] = {"prompt_tokens": evaluated, "completion_tokens": 3}
        if not self.lmstudio:
            cached = evaluated - 1 if warm and self.cache == "reuse" else 0
            usage["prompt_tokens_details"] = {"cached_tokens": cached}
        head = {
            "id": "chatcmpl-1",
            "model": body["model"],
            "system_fingerprint": LMS_MODEL if self.lmstudio else MLX_FINGERPRINT,
        }
        if not body["stream"]:
            message = {"role": "assistant", "content": answer}
            payload = {
                **head,
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            }
            if self.report_usage:
                payload["usage"] = usage
            return self._json(payload)
        delta = {"role": "assistant", "content": answer}
        events: list[dict[str, Any]] = [
            {**head, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        if self.report_usage and body["stream_options"]["include_usage"]:
            events.append({**head, "choices": [], "usage": usage})
        lines = [f"data: {json.dumps(event)}\n\n" for event in events]
        if self.send_done:
            lines.append("data: [DONE]\n\n")
        return FakeResponse(200, [line.encode() for line in lines])


def audit_mlx(engine: FakeCompat, **overrides: Any) -> Any:
    values: dict[str, Any] = {"model": MLX_MODEL, "base_url": MLX_ROOT}
    values.update(overrides)
    return run_mlx_lm_audit(
        MlxLmAuditConfig(**values), transport=engine, clock=engine.clock
    )


def lmstudio(**fields: Any) -> FakeCompat:
    return FakeCompat(Clock(), lmstudio=True, **fields)


def audit_lms(engine: FakeCompat, **overrides: Any) -> Any:
    values: dict[str, Any] = {"model": LMS_MODEL, "base_url": LMS_ROOT, "num_ctx": 4096}
    values.update(overrides)
    return run_lmstudio_audit(
        LmStudioAuditConfig(**values), transport=engine, clock=engine.clock
    )


def test_mlx_lm_audits_the_prompt_cache_only() -> None:
    engine = FakeCompat(Clock())
    report = audit_mlx(engine)
    result = outcomes(report)
    assert result[CONFIG_ECHO] == (UNSUPPORTED, "no_context_setting")
    assert result[CONTEXT_FIT] == result[OVERFLOW] == (UNSUPPORTED, "no_context_limit")
    assert result[PREFIX_CACHE] == (OBSERVED, "reused")
    prefix = report.probes[1]
    assert prefix.evidence["warm_cached_share"] > 0.9
    assert report.exit_code == 0
    assert report.engine.version == "0.32.2 (mlx 0.32.5)"
    assert report.model.effective_context is None
    assert report.settings["api"] == f"POST {MLX_ROOT}/v1/chat/completions"
    # The model list is checked first; only timed requests stream.
    assert engine.requests[0].url == f"{MLX_ROOT}/v1/models"
    streamed = [body for body in engine.chat_bodies if body["stream"]]
    assert len(streamed) == 6
    assert all(body["stream_options"] == {"include_usage": True} for body in streamed)
    assert all(body["max_tokens"] == 16 for body in engine.chat_bodies)

    report = audit_mlx(FakeCompat(Clock(), cache="recompute"))
    assert outcomes(report)[PREFIX_CACHE] == (NOT_OBSERVED, "recomputed")
    assert report.exit_code == 2


def test_mlx_lm_stream_without_done_is_a_failed_request() -> None:
    report = audit_mlx(FakeCompat(Clock(), send_done=False))
    outcome, reason = outcomes(report)[PREFIX_CACHE]
    assert (outcome, reason) == (INCONCLUSIVE, "request_failed")
    assert "before [DONE]" in report.probes[1].detail


def test_mlx_lm_refuses_a_model_the_server_would_download() -> None:
    engine = FakeCompat(Clock(), listed=("mlx-community/other",))
    with pytest.raises(EngineAuditError, match="does not list"):
        audit_mlx(engine)
    assert not engine.chat_bodies

    engine = FakeCompat(Clock(), listed=())
    report = audit_mlx(engine, model="default_model")
    assert outcomes(report)[PREFIX_CACHE] == (OBSERVED, "reused")
    assert all(not r.url.endswith("/v1/models") for r in engine.requests)

    with pytest.raises(EngineAuditError, match="is mlx_lm.server running"):
        audit_mlx(FakeCompat(Clock(), up=False))
    with pytest.raises(EngineAuditError, match="answers 404"):
        audit_mlx(FakeCompat(Clock(), chat_status=404))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"num_ctx": 2048}, "does not apply to mlx-lm"),
        ({"base_url": f"{MLX_ROOT}/v1"}, "not an API path"),
        ({"base_url": "http://example.com:8080"}, "https"),
        ({"model": " padded"}, "surrounding spaces"),
    ],
)
def test_mlx_lm_config_rejects_bad_settings(
    overrides: dict[str, Any], message: str
) -> None:
    values: dict[str, Any] = {"model": MLX_MODEL, **overrides}
    with pytest.raises(EngineAuditError, match=message):
        MlxLmAuditConfig(**values)


def test_mlx_lm_version_comes_from_the_fingerprint() -> None:
    assert parse_fingerprint(MLX_FINGERPRINT).version == "0.32.2 (mlx 0.32.5)"
    missing = parse_fingerprint(None)
    assert missing.version is None and "no system_fingerprint" in str(missing.error)
    odd = parse_fingerprint("qwen2.5")
    assert odd.version is None and "is not <mlx-lm>" in str(odd.error)


def test_lmstudio_audits_all_four_claims() -> None:
    engine = lmstudio()
    report = audit_lms(engine)
    assert outcomes(report) == {
        CONFIG_ECHO: (OBSERVED, "matches_request"),
        PREFIX_CACHE: (OBSERVED, "reused"),
        CONTEXT_FIT: (OBSERVED, "evaluated_whole"),
        OVERFLOW: (OBSERVED, "refused"),
    }
    assert report.exit_code == 0
    assert report.engine.version == f"{LMS_RUNTIME} 1.52.1"
    assert report.engine.version_source == "runtime of POST /api/v0/chat/completions"
    assert report.model.effective_context_source == "GET /api/v1/models"
    assert report.model.trained_context == 32768
    # LM Studio reports no cached tokens, so timing alone decides.
    assert report.probes[1].evidence["warm_cached_share"] is None
    # The overflow prompt is sent whole, where LM Studio answers 400.
    assert not engine.chat_bodies[-1]["stream"]


def test_lmstudio_silent_truncation_names_finish_reason() -> None:
    report = audit_lms(lmstudio(overflow="truncate"))
    probe = report.probes[-1]
    assert (probe.outcome, probe.reason) == (NOT_OBSERVED, "silently_truncated")
    assert "finish_reason 'stop'" in probe.detail
    assert probe.remedy is not None and "lms load" in probe.remedy
    assert report.exit_code == 2


def test_lmstudio_config_echo_compares_the_loaded_context() -> None:
    report = audit_lms(lmstudio(), num_ctx=8192, probes=(CONFIG_ECHO,))
    probe = report.probes[0]
    assert (probe.outcome, probe.reason) == (NOT_OBSERVED, "changed")
    assert probe.remedy is not None
    assert f"lms load {LMS_MODEL} --context-length 8192" in probe.remedy
    assert "#2318" in probe.remedy

    report = audit_lms(lmstudio(trained=4096), num_ctx=8192, probes=(CONFIG_ECHO,))
    assert report.probes[0].remedy == (
        "load it with a context of 4096 or less, its trained maximum"
    )


def test_lmstudio_context_falls_back_through_its_apis() -> None:
    report = audit_lms(lmstudio(models_api="v0"), probes=(CONFIG_ECHO,))
    assert report.model.effective_context == 4096
    assert report.model.effective_context_source == "GET /api/v0/models"
    assert report.model.notes == ()

    report = audit_lms(lmstudio(models_api="none"), probes=(CONFIG_ECHO,))
    assert report.model.effective_context == 4096
    assert report.model.effective_context_source == (
        "model_info of POST /api/v0/chat/completions"
    )
    assert report.model.trained_context is None


def test_lmstudio_needs_one_loaded_instance() -> None:
    report = audit_lms(lmstudio(instances=2), num_ctx=None)
    assert report.model.effective_context is None
    assert any("2 loaded instances" in note for note in report.model.notes)
    assert outcomes(report)[CONFIG_ECHO] == (UNSUPPORTED, "no_effective_context")
    assert outcomes(report)[OVERFLOW] == (UNSUPPORTED, "no_context_length")

    report = audit_lms(
        lmstudio(instances=2),
        model=f"{LMS_MODEL}:2",
        num_ctx=8192,
        probes=(CONFIG_ECHO,),
    )
    assert report.model.effective_context == 8192
    assert outcomes(report)[CONFIG_ECHO] == (OBSERVED, "matches_request")


def test_lmstudio_without_usage_cannot_size_prompts() -> None:
    report = audit_lms(lmstudio(report_usage=False))
    assert {probe: outcomes(report)[probe] for probe in PROBES[1:]} == dict.fromkeys(
        PROBES[1:], (UNSUPPORTED, "no_prompt_count")
    )
    assert "usage.prompt_tokens" in report.probes[1].detail
    with pytest.raises(EngineAuditError, match="lms server start"):
        audit_lms(lmstudio(up=False))


@pytest.mark.parametrize(
    ("engine", "fake", "argv", "line"),
    [
        (
            "mlx-lm",
            lambda: FakeCompat(Clock()),
            ["--model", MLX_MODEL],
            "overflow      unsupported",
        ),
        (
            "lmstudio",
            lambda: FakeCompat(Clock(), lmstudio=True, overflow="truncate"),
            ["--model", LMS_MODEL, "--num-ctx", "4096"],
            "overflow      NOT OBSERVED",
        ),
    ],
)
def test_cli_runs_the_openai_compatible_engines(
    engine: str,
    fake: Any,
    argv: list[str],
    line: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(audit_cli, "UrllibStreamingTransport", fake)
    with pytest.raises(SystemExit) as exited:
        main(["audit-engine", "--engine", engine, *argv, "--output-dir", str(tmp_path)])
    payload = json.loads((tmp_path / "engine_audit.json").read_text())
    assert payload["engine"]["name"] == engine
    assert payload["engine"]["endpoint"] == audit_cli.DEFAULT_ENDPOINTS[engine]
    assert exited.value.code == payload["exit_code"]
    assert line in capsys.readouterr().out


def test_cli_rejects_num_ctx_for_mlx_lm(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["audit-engine", "--engine", "mlx-lm", "--model", MLX_MODEL]
    with pytest.raises(SystemExit) as exited:
        main([*argv, "--num-ctx", "2048", "--output-dir", str(tmp_path / "out")])
    assert exited.value.code == 1
    assert "does not apply to mlx-lm" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
