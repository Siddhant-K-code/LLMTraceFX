"""Ollama probes for ``audit-engine``.

Requests go to the native ``/api/chat`` API through the ``collect-ollama``
client, so each final chunk carries ``prompt_eval_count``,
``prompt_eval_cached_count`` (Ollama 0.33.3 and later) and
``prompt_eval_duration``. The context the model runs with comes from
``GET /api/ps``; the trained maximum from ``POST /api/show``.

Every request sends the same options, because a different ``num_ctx`` makes
Ollama reload the model and that load would land in a measurement. A
warm-up request loads the model before anything is timed.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from ..collectors.ollama import (
    DEFAULT_BASE_URL,
    OllamaError,
    OllamaSettings,
    _headers,
    _read_body,
    encode_body,
    parse_server_metrics,
    probe_version,
    stream_request,
)
from ..collectors.openai_api import (
    HTTPRequest,
    StreamingTransport,
    TransportConnectionError,
    TransportTimeout,
)
from ..schema import utc_now_iso
from .probes import (
    CACHE_MAX_TOKENS,
    CACHE_SHARE_OF_CONTEXT,
    CALIBRATION_SHARE_OF_CONTEXT,
    CALIBRATION_UNITS,
    COLD_CACHED_LIMIT,
    CONFIG_ECHO,
    CONTEXT_FIT,
    CUT_SHARE,
    DEFAULT_MAX_WARM_RATIO,
    FIT_SHARE_OF_CONTEXT,
    HIT_SHARE,
    INCONCLUSIVE,
    MAX_CALIBRATION_RESIDUAL,
    MIN_COLD_TTFT_MS,
    MIN_CONTEXT,
    MISS_RATIO,
    MISS_SHARE,
    NOT_OBSERVED,
    OVERFLOW,
    OVERFLOW_SHARE_OF_CONTEXT,
    PREFIX_CACHE,
    PROBES,
    UNIT_MAX_TOKENS,
    UNSUPPORTED,
    WHOLE_SHARE,
    Calibration,
    EngineAuditError,
    ProbeResult,
    Prompt,
    Sample,
    build_prompt,
    classify_config_echo,
    classify_context_fit,
    classify_overflow,
    classify_prefix_cache,
    fit_calibration,
    needle_found,
    random_nonce,
    skipped,
)
from .report import EngineAuditReport, EngineInfo, ModelInfo

ENGINE = "ollama"
PS_PATH = "/api/ps"
SHOW_PATH = "/api/show"
_MAX_JSON_BYTES = 8 * 1024 * 1024
_SIZED = (PREFIX_CACHE, CONTEXT_FIT, OVERFLOW)

TRUNCATION_REMEDY = (
    "send truncate: false in the request body so Ollama refuses an over-long "
    "prompt with HTTP 400, or raise num_ctx (OLLAMA_CONTEXT_LENGTH sets the "
    "server default)"
)


def capped_remedy(trained: int) -> str:
    return (
        f"request num_ctx {trained} or less: Ollama caps it at the model's "
        "trained context length"
    )


@dataclass(frozen=True)
class OllamaAuditConfig:
    model: str
    base_url: str = DEFAULT_BASE_URL
    num_ctx: int | None = None
    probes: tuple[str, ...] = PROBES
    pairs: int = 3
    max_warm_ratio: float = DEFAULT_MAX_WARM_RATIO
    max_output_tokens: int = 16
    max_prompt_tokens: int = 65_536
    request_timeout_seconds: float = 300.0

    def __post_init__(self) -> None:
        if not self.probes or any(probe not in PROBES for probe in self.probes):
            raise EngineAuditError(f"--probe must be among {list(PROBES)}")
        if len(set(self.probes)) != len(self.probes):
            raise EngineAuditError("each --probe may be given once")
        if isinstance(self.pairs, bool) or not isinstance(self.pairs, int):
            raise EngineAuditError("--pairs must be an integer")
        if not 1 <= self.pairs <= 10:
            raise EngineAuditError("--pairs must be from 1 to 10")
        ratio = self.max_warm_ratio
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, (int, float))
            or not 0 < ratio < MISS_RATIO
        ):
            raise EngineAuditError(
                f"--max-warm-ratio must be above 0 and below {MISS_RATIO:g}"
            )
        cap = self.max_prompt_tokens
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < MIN_CONTEXT:
            raise EngineAuditError(
                f"--max-prompt-tokens must be an integer of at least {MIN_CONTEXT}"
            )
        self.settings()

    def settings(self) -> OllamaSettings:
        try:
            return OllamaSettings(
                base_url=self.base_url,
                model=self.model,
                num_predict=self.max_output_tokens,
                temperature=0.0,
                seed=0,
                num_ctx=self.num_ctx,
                request_timeout_seconds=self.request_timeout_seconds,
            )
        except OllamaError as exc:
            raise EngineAuditError(str(exc)) from None

    def to_dict(self) -> dict[str, Any]:
        settings = self.settings()
        return {
            "api": f"POST {settings.api_url}",
            "options": settings.options(),
            "probes": list(self.probes),
            "pairs": self.pairs,
            "max_warm_ratio": self.max_warm_ratio,
            "max_prompt_tokens": self.max_prompt_tokens,
            "request_timeout_seconds": self.request_timeout_seconds,
        }


def thresholds() -> dict[str, float]:
    return {
        "calibration_share_of_context": CALIBRATION_SHARE_OF_CONTEXT,
        "max_calibration_residual": MAX_CALIBRATION_RESIDUAL,
        "fit_share_of_context": FIT_SHARE_OF_CONTEXT,
        "overflow_share_of_context": OVERFLOW_SHARE_OF_CONTEXT,
        "cache_share_of_context": CACHE_SHARE_OF_CONTEXT,
        "cache_max_tokens": CACHE_MAX_TOKENS,
        "whole_share": WHOLE_SHARE,
        "cut_share": CUT_SHARE,
        "miss_ratio": MISS_RATIO,
        "min_cold_ttft_ms": MIN_COLD_TTFT_MS,
        "hit_share": HIT_SHARE,
        "miss_share": MISS_SHARE,
        "cold_cached_limit": COLD_CACHED_LIMIT,
        "min_context": MIN_CONTEXT,
    }


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _fetch_json(
    settings: OllamaSettings,
    method: str,
    path: str,
    body: Mapping[str, Any] | None,
    transport: StreamingTransport,
) -> tuple[Any, str | None]:
    """One small JSON exchange. Never raises; a failure is described."""
    request = HTTPRequest(
        url=settings.url(path),
        method=method,
        headers=_headers(None, accept="application/json"),
        body=b"" if body is None else encode_body(body),
        timeout_seconds=min(settings.request_timeout_seconds, 30.0),
    )
    try:
        response = transport.open_stream(request)
    except (TransportTimeout, TransportConnectionError) as exc:
        return None, f"{method} {path}: {type(exc).__name__}"
    try:
        status = response.status_code
        data = _read_body(response, _MAX_JSON_BYTES)
    except (TransportTimeout, TransportConnectionError) as exc:
        return None, f"{method} {path}: {type(exc).__name__} while reading"
    finally:
        response.close()
    if status != 200:
        return None, f"{method} {path}: HTTP {status}"
    try:
        return json.loads(data.decode("utf-8")), None
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, f"{method} {path}: the response was not JSON"


def _names(model: str) -> set[str]:
    names = {model}
    if ":" not in model.rsplit("/", 1)[-1]:
        names.add(f"{model}:latest")
    return names


@dataclass(frozen=True)
class _Loaded:
    context_length: int | None
    digest: str | None
    note: str | None


def loaded_model(settings: OllamaSettings, transport: StreamingTransport) -> _Loaded:
    """The model's entry in ``GET /api/ps``: its context and digest."""
    payload, error = _fetch_json(settings, "GET", PS_PATH, None, transport)
    if error is not None:
        return _Loaded(None, None, error)
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        return _Loaded(None, None, f"GET {PS_PATH}: no models list")
    names = _names(settings.model)
    for entry in models:
        if not isinstance(entry, dict):
            continue
        if entry.get("name") in names or entry.get("model") in names:
            digest = entry.get("digest")
            context = _positive_int(entry.get("context_length"))
            note = (
                None
                if context is not None
                else f"GET {PS_PATH} has no context_length for the model; "
                "Ollama added it in a later release"
            )
            return _Loaded(
                context,
                digest[:128] if isinstance(digest, str) and digest else None,
                note,
            )
    return _Loaded(
        None, None, f"GET {PS_PATH} did not list {settings.model} after the warm-up"
    )


def trained_context(
    settings: OllamaSettings, transport: StreamingTransport
) -> tuple[int | None, str | None]:
    """``<architecture>.context_length`` from ``POST /api/show``."""
    payload, error = _fetch_json(
        settings, "POST", SHOW_PATH, {"model": settings.model}, transport
    )
    if error is not None:
        return None, error
    info = payload.get("model_info") if isinstance(payload, dict) else None
    if not isinstance(info, dict):
        return None, f"POST {SHOW_PATH}: no model_info"
    architecture = info.get("general.architecture")
    if not isinstance(architecture, str) or not architecture:
        return None, f"POST {SHOW_PATH}: no general.architecture"
    value = _positive_int(info.get(f"{architecture}.context_length"))
    if value is None:
        return None, f"POST {SHOW_PATH}: no {architecture}.context_length"
    return value, None


class _Runner:
    def __init__(
        self,
        config: OllamaAuditConfig,
        *,
        transport: StreamingTransport,
        clock: Callable[[], float],
        nonce: Callable[[], str],
    ) -> None:
        self.config = config
        self.settings = config.settings()
        self.transport = transport
        self.clock = clock
        self.nonce = nonce

    def prompt(self, units: int) -> Prompt:
        return build_prompt(self.nonce(), units)

    def send(self, prompt: Prompt, predicted: float | None) -> Sample:
        stream, _ = stream_request(
            self.settings,
            prompt=prompt.text,
            system_prompt=None,
            transport=self.transport,
            credential=None,
            clock=self.clock,
            keep_text=True,
        )
        metrics = None if stream.final is None else parse_server_metrics(stream.final)
        return Sample(
            prompt_sha256=prompt.sha256,
            units=prompt.units,
            predicted_tokens=predicted,
            http_status=stream.status,
            failure=stream.failure,
            error=stream.failure_message,
            ttft_ms=stream.ms(stream.first_output_at),
            prompt_tokens=(
                None if metrics is None else metrics.count("prompt_eval_count")
            ),
            cached_tokens=(
                None if metrics is None else metrics.count("prompt_eval_cached_count")
            ),
            prompt_eval_ms=(
                None if metrics is None else metrics.ms("prompt_eval_duration")
            ),
            load_ms=None if metrics is None else metrics.ms("load_duration"),
            done_reason=stream.done_reason(),
            needle_found=(
                None
                if stream.final is None
                else needle_found(prompt.code, stream.response_text())
            ),
        )

    def calibrate(
        self, context: int, warm_tokens: int | None
    ) -> tuple[Calibration | None, list[Sample], ProbeResult | None]:
        """Fit prompt tokens to filler records, or say why it could not.

        ``warm_tokens`` is the warm-up's prompt size, one record, which keeps
        the calibration prompts under ``--max-prompt-tokens`` too.
        """
        samples: list[Sample] = []
        cap = self.config.max_prompt_tokens
        low, high = CALIBRATION_UNITS[0], CALIBRATION_UNITS[-1]

        def failed(outcome: str, reason: str, detail: str) -> ProbeResult:
            return ProbeResult(PREFIX_CACHE, outcome, reason, detail)

        def over_cap(tokens: float) -> ProbeResult | None:
            if tokens <= cap:
                return None
            return failed(
                INCONCLUSIVE,
                "over_prompt_cap",
                f"a calibration prompt could take about {tokens:.0f} tokens, over "
                f"--max-prompt-tokens {cap} (the one-record warm-up took "
                f"{warm_tokens}); raise the cap",
            )

        def measure(units: int, predicted: float | None) -> ProbeResult | None:
            sample = self.send(self.prompt(units), predicted)
            samples.append(sample)
            if not sample.ok:
                return failed(
                    INCONCLUSIVE,
                    "calibration_failed",
                    f"a calibration request failed: {sample.error}",
                )
            if sample.prompt_tokens is None:
                return failed(
                    UNSUPPORTED,
                    "no_prompt_count",
                    "the server did not report prompt_eval_count, so prompts "
                    "cannot be sized in tokens",
                )
            return None

        # The warm-up held one record; each further one adds at most
        # UNIT_MAX_TOKENS. The high point is then estimated from the low one.
        if warm_tokens is not None and (
            problem := over_cap(warm_tokens + (low - 1) * UNIT_MAX_TOKENS)
        ):
            return None, samples, problem
        if (problem := measure(low, None)) is not None:
            return None, samples, problem
        if warm_tokens is not None:
            low_tokens = samples[-1].prompt_tokens or 0
            per_unit = max(0.0, (low_tokens - warm_tokens) / (low - 1))
            if problem := over_cap(low_tokens + per_unit * (high - low)):
                return None, samples, problem
        if (problem := measure(high, None)) is not None:
            return None, samples, problem

        def points() -> list[tuple[int, int]]:
            return [(s.units, s.prompt_tokens or 0) for s in samples]

        first = fit_calibration(points())
        if first is None:
            return (
                None,
                samples,
                failed(
                    INCONCLUSIVE,
                    "calibration_failed",
                    "prompt tokens did not grow with prompt length",
                ),
            )
        # A third point tests linearity: near the largest calibrated size,
        # or between the first two when the context is small.
        units = first.units_at_most(min(CALIBRATION_SHARE_OF_CONTEXT * context, cap))
        if units <= high:
            units = (low + high) // 2
        if (problem := measure(units, first.predict(units))) is not None:
            return None, samples, problem
        calibration = fit_calibration(points())
        if calibration is None or not calibration.linear:
            residual = (
                first.max_relative_residual
                if calibration is None
                else (calibration.max_relative_residual)
            )
            return (
                calibration,
                samples,
                failed(
                    INCONCLUSIVE,
                    "calibration_nonlinear",
                    "prompt tokens did not grow linearly with prompt length "
                    f"(worst residual {residual:.1%}), so prompts cannot be sized",
                ),
            )
        return calibration, samples, None

    def prefix_cache(self, calibration: Calibration, context: int) -> ProbeResult:
        target = min(
            CACHE_SHARE_OF_CONTEXT * context,
            CACHE_MAX_TOKENS,
            self.config.max_prompt_tokens,
        )
        units = calibration.units_at_most(target)
        predicted = calibration.predict(units)
        if (capped := self.over_cap(PREFIX_CACHE, predicted)) is not None:
            return capped
        pairs = []
        for _ in range(self.config.pairs):
            prompt = self.prompt(units)
            cold = self.send(prompt, predicted)
            warm = self.send(prompt, predicted)
            pairs.append((cold, warm))
        return classify_prefix_cache(pairs, max_warm_ratio=self.config.max_warm_ratio)

    def over_cap(self, probe: str, tokens: float) -> ProbeResult | None:
        if tokens <= self.config.max_prompt_tokens:
            return None
        return skipped(
            probe,
            INCONCLUSIVE,
            "over_prompt_cap",
            f"the probe would send about {tokens:.0f} prompt tokens, over "
            f"--max-prompt-tokens {self.config.max_prompt_tokens}; rerun with a "
            "smaller --num-ctx or raise the cap",
        )

    def context_fit(self, calibration: Calibration, context: int) -> ProbeResult:
        units = calibration.units_at_most(FIT_SHARE_OF_CONTEXT * context)
        predicted = calibration.predict(units)
        if predicted > FIT_SHARE_OF_CONTEXT * context:
            return skipped(
                CONTEXT_FIT,
                INCONCLUSIVE,
                "context_too_small",
                f"the prompt template alone takes about {calibration.intercept:.0f} "
                f"tokens, leaving no room for a prompt of "
                f"{FIT_SHARE_OF_CONTEXT:.0%} of the {context}-token context",
            )
        if (capped := self.over_cap(CONTEXT_FIT, predicted)) is not None:
            return capped
        sample = self.send(self.prompt(units), predicted)
        return classify_context_fit(sample, context=context)

    def overflow(self, calibration: Calibration, context: int) -> ProbeResult:
        units = calibration.units_at_least(OVERFLOW_SHARE_OF_CONTEXT * context)
        predicted = calibration.predict(units)
        if (capped := self.over_cap(OVERFLOW, predicted)) is not None:
            return capped
        sample = self.send(self.prompt(units), predicted)
        result = classify_overflow(sample, context=context)
        if result.outcome == NOT_OBSERVED:
            result = replace(result, remedy=TRUNCATION_REMEDY)
        return result


def run_ollama_audit(
    config: OllamaAuditConfig,
    *,
    transport: StreamingTransport,
    clock: Callable[[], float] = time.perf_counter,
    nonce: Callable[[], str] = random_nonce,
) -> EngineAuditReport:
    """Run the selected probes against one Ollama model.

    Raises :class:`EngineAuditError` only when the warm-up request fails,
    since nothing after it can be measured.
    """
    runner = _Runner(config, transport=transport, clock=clock, nonce=nonce)
    settings = runner.settings
    version = probe_version(settings, transport=transport, credential=None)
    warm_prompt = runner.prompt(1)
    warmup = runner.send(warm_prompt, None)
    if not warmup.ok:
        hint = ""
        if warmup.http_status is None:
            hint = f"; is Ollama running at {settings.base_url}?"
        elif warmup.http_status == 404:
            hint = f"; is {settings.model} pulled (ollama pull {settings.model})?"
        raise EngineAuditError(f"the warm-up request failed: {warmup.error}{hint}")

    loaded = loaded_model(settings, transport)
    trained, trained_note = trained_context(settings, transport)
    notes = tuple(note for note in (loaded.note, trained_note) if note is not None)
    effective = loaded.context_length
    context = effective
    if context is None and config.num_ctx is not None:
        # Ollama caps num_ctx at the trained length, so a larger request
        # would size a "fitting" prompt the server has to cut.
        context = config.num_ctx if trained is None else min(config.num_ctx, trained)
        capped = " capped at the trained maximum" if context < config.num_ctx else ""
        notes += (
            f"the sized probes assume a {context}-token context, the requested "
            f"num_ctx{capped}, since the server did not report the loaded one",
        )

    results: dict[str, ProbeResult] = {}
    if CONFIG_ECHO in config.probes:
        echo = classify_config_echo(
            requested=config.num_ctx, effective=effective, trained=trained
        )
        if (
            echo.outcome == NOT_OBSERVED
            and trained is not None
            and trained == effective
        ):
            echo = replace(echo, remedy=capped_remedy(trained))
        results[CONFIG_ECHO] = echo

    sized = [probe for probe in _SIZED if probe in config.probes]
    calibration: Calibration | None = None
    calibration_samples: list[Sample] = []
    if sized:
        problem: ProbeResult | None = None
        if context is None:
            problem = skipped(
                PREFIX_CACHE,
                UNSUPPORTED,
                "no_context_length",
                "the server did not report the model's context length and none "
                "was requested; pass --num-ctx",
            )
        elif context < MIN_CONTEXT:
            problem = skipped(
                PREFIX_CACHE,
                INCONCLUSIVE,
                "context_too_small",
                f"the context is {context} tokens; the sized probes need at "
                f"least {MIN_CONTEXT}",
            )
        else:
            calibration, calibration_samples, problem = runner.calibrate(
                context, warmup.prompt_tokens
            )
        if problem is not None:
            for probe in sized:
                results[probe] = replace(problem, probe=probe)
        elif calibration is not None and context is not None:
            if PREFIX_CACHE in sized:
                results[PREFIX_CACHE] = runner.prefix_cache(calibration, context)
            if CONTEXT_FIT in sized:
                results[CONTEXT_FIT] = runner.context_fit(calibration, context)
            if OVERFLOW in sized:
                results[OVERFLOW] = runner.overflow(calibration, context)

    return EngineAuditReport(
        engine=EngineInfo(
            name=ENGINE,
            endpoint=settings.base_url,
            version=version.version,
            version_source=f"GET {settings.version_url}",
            version_error=version.error,
        ),
        model=ModelInfo(
            name=settings.model,
            digest=loaded.digest,
            requested_context=config.num_ctx,
            effective_context=effective,
            effective_context_source=None if effective is None else f"GET {PS_PATH}",
            trained_context=trained,
            trained_context_source=None if trained is None else f"POST {SHOW_PATH}",
            load_ms=warmup.load_ms,
            notes=notes,
        ),
        settings=config.to_dict(),
        probes=tuple(results[probe] for probe in PROBES if probe in results),
        created_at=utc_now_iso(),
        calibration=calibration,
        calibration_requests=tuple(calibration_samples),
        warmup=warmup,
        thresholds=thresholds(),
    )
