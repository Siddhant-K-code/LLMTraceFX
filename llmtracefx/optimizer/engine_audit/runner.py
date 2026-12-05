"""The engine-independent run of ``audit-engine``.

An :class:`EngineAdapter` sends one prompt and says what the engine
reports about itself; :func:`run_audit` does the rest: warm-up,
calibration, the probes and the report. Each engine module supplies an
adapter and a config.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from ..collectors.ollama import _headers, _read_body, encode_body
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
    random_nonce,
    skipped,
)
from .report import EngineAuditReport, EngineInfo, ModelInfo

_MAX_JSON_BYTES = 8 * 1024 * 1024
_SIZED = (PREFIX_CACHE, CONTEXT_FIT, OVERFLOW)
_CONTEXT_PROBES = (CONTEXT_FIT, OVERFLOW)


@dataclass(frozen=True)
class AuditConfig:
    """What every engine's audit takes. Engines add their own checks."""

    model: str
    base_url: str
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
        self.check_engine_settings()

    def check_engine_settings(self) -> None:
        """Raise :class:`EngineAuditError` for a setting the engine rejects."""

    def audit_settings(self) -> dict[str, Any]:
        return {
            "probes": list(self.probes),
            "pairs": self.pairs,
            "max_warm_ratio": self.max_warm_ratio,
            "max_prompt_tokens": self.max_prompt_tokens,
            "request_timeout_seconds": self.request_timeout_seconds,
        }


@dataclass(frozen=True)
class VersionInfo:
    version: str | None
    source: str
    error: str | None = None


@dataclass(frozen=True)
class EngineFacts:
    """What the engine reports about itself and the model, with sources."""

    version: VersionInfo
    digest: str | None = None
    effective_context: int | None = None
    effective_context_source: str | None = None
    trained_context: int | None = None
    trained_context_source: str | None = None
    notes: tuple[str, ...] = field(default=())


class EngineAdapter:
    """One engine's requests and self-reports.

    ``has_context_limit`` is false for an engine with no context setting
    and no limit, such as ``mlx_lm.server``: ``config_echo``,
    ``context_fit`` and ``overflow`` are then unsupported and
    ``no_context_detail`` says why.
    """

    name: str = ""
    endpoint: str = ""
    count_field: str = "the prompt token count"
    finish_field: str = "done_reason"
    has_context_limit: bool = True
    no_context_detail: str = ""
    truncation_remedy: str | None = None

    def preflight(self) -> None:
        """Checks before the warm-up; raise :class:`EngineAuditError` to stop."""

    def send(self, prompt: Prompt, predicted: float | None, *, timed: bool) -> Sample:
        """Send one prompt. ``timed`` requests need a client-measured TTFT."""
        raise NotImplementedError

    def warmup_hint(self, sample: Sample) -> str:
        """Appended to the warm-up failure, e.g. "; is the server running?"."""
        return ""

    def facts(self, warmup: Sample) -> EngineFacts:
        raise NotImplementedError

    def echo_remedy(
        self, requested: int, effective: int, trained: int | None
    ) -> str | None:
        return None

    def settings(self) -> dict[str, Any]:
        raise NotImplementedError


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


def positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def fetch_json(
    base_url: str,
    method: str,
    path: str,
    body: Mapping[str, Any] | None,
    *,
    transport: StreamingTransport,
    timeout_seconds: float,
) -> tuple[Any, str | None]:
    """One small JSON exchange. Never raises; a failure is described."""
    request = HTTPRequest(
        url=base_url.rstrip("/") + path,
        method=method,
        headers=_headers(None, accept="application/json"),
        body=b"" if body is None else encode_body(body),
        timeout_seconds=min(timeout_seconds, 30.0),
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


class _Runner:
    def __init__(
        self,
        config: AuditConfig,
        engine: EngineAdapter,
        nonce: Callable[[], str],
    ) -> None:
        self.config = config
        self.engine = engine
        self.nonce = nonce

    def prompt(self, units: int) -> Prompt:
        return build_prompt(self.nonce(), units)

    def calibrate(
        self, span: float, warm_tokens: int | None
    ) -> tuple[Calibration | None, list[Sample], ProbeResult | None]:
        """Fit prompt tokens to filler records, or say why it could not.

        ``span`` is the prompt size the third point aims for. ``warm_tokens``
        is the warm-up's prompt size, one record, which keeps the
        calibration prompts under ``--max-prompt-tokens`` too.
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
            sample = self.engine.send(self.prompt(units), predicted, timed=False)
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
                    f"the server did not report {self.engine.count_field}, so "
                    "prompts cannot be sized in tokens",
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
        # or between the first two when the span is small.
        units = first.units_at_most(min(span, cap))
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

    def over_cap(self, probe: str, tokens: float) -> ProbeResult | None:
        if tokens <= self.config.max_prompt_tokens:
            return None
        smaller = (
            "rerun with a smaller --num-ctx or "
            if self.engine.has_context_limit
            else ""
        )
        return skipped(
            probe,
            INCONCLUSIVE,
            "over_prompt_cap",
            f"the probe would send about {tokens:.0f} prompt tokens, over "
            f"--max-prompt-tokens {self.config.max_prompt_tokens}; {smaller}"
            "raise the cap",
        )

    def prefix_cache(self, calibration: Calibration, target: float) -> ProbeResult:
        units = calibration.units_at_most(target)
        predicted = calibration.predict(units)
        if (capped := self.over_cap(PREFIX_CACHE, predicted)) is not None:
            return capped
        pairs = []
        for _ in range(self.config.pairs):
            prompt = self.prompt(units)
            cold = self.engine.send(prompt, predicted, timed=True)
            warm = self.engine.send(prompt, predicted, timed=True)
            pairs.append((cold, warm))
        return classify_prefix_cache(pairs, max_warm_ratio=self.config.max_warm_ratio)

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
        sample = self.engine.send(self.prompt(units), predicted, timed=False)
        return classify_context_fit(sample, context=context)

    def overflow(self, calibration: Calibration, context: int) -> ProbeResult:
        units = calibration.units_at_least(OVERFLOW_SHARE_OF_CONTEXT * context)
        predicted = calibration.predict(units)
        if (capped := self.over_cap(OVERFLOW, predicted)) is not None:
            return capped
        sample = self.engine.send(self.prompt(units), predicted, timed=False)
        result = classify_overflow(
            sample, context=context, finish_field=self.engine.finish_field
        )
        if result.outcome == NOT_OBSERVED and self.engine.truncation_remedy:
            result = replace(result, remedy=self.engine.truncation_remedy)
        return result


def _config_echo(
    config: AuditConfig, engine: EngineAdapter, facts: EngineFacts
) -> ProbeResult:
    if not engine.has_context_limit:
        return skipped(
            CONFIG_ECHO, UNSUPPORTED, "no_context_setting", engine.no_context_detail
        )
    echo = classify_config_echo(
        requested=config.num_ctx,
        effective=facts.effective_context,
        trained=facts.trained_context,
    )
    if (
        echo.outcome == NOT_OBSERVED
        and config.num_ctx is not None
        and facts.effective_context is not None
    ):
        remedy = engine.echo_remedy(
            config.num_ctx, facts.effective_context, facts.trained_context
        )
        if remedy is not None:
            echo = replace(echo, remedy=remedy)
    return echo


def run_audit(
    config: AuditConfig,
    engine: EngineAdapter,
    *,
    nonce: Callable[[], str] = random_nonce,
) -> EngineAuditReport:
    """Run the selected probes against one model on one engine.

    Raises :class:`EngineAuditError` only when the preflight or the
    warm-up request fails, since nothing after it can be measured.
    """
    engine.preflight()
    runner = _Runner(config, engine, nonce)
    warmup = engine.send(runner.prompt(1), None, timed=False)
    if not warmup.ok:
        raise EngineAuditError(
            f"the warm-up request failed: {warmup.error}{engine.warmup_hint(warmup)}"
        )
    facts = engine.facts(warmup)
    notes = facts.notes
    effective = facts.effective_context
    trained = facts.trained_context
    context = effective
    if engine.has_context_limit and context is None and config.num_ctx is not None:
        # Engines cap the context at the trained length, so a larger value
        # would size a "fitting" prompt the server has to cut.
        context = config.num_ctx if trained is None else min(config.num_ctx, trained)
        capped = " capped at the trained maximum" if context < config.num_ctx else ""
        notes += (
            f"the sized probes assume a {context}-token context, the --num-ctx "
            f"value{capped}, since the server did not report the loaded one",
        )

    results: dict[str, ProbeResult] = {}
    if CONFIG_ECHO in config.probes:
        results[CONFIG_ECHO] = _config_echo(config, engine, facts)

    sized = [probe for probe in _SIZED if probe in config.probes]
    if not engine.has_context_limit:
        for probe in _CONTEXT_PROBES:
            if probe in sized:
                results[probe] = skipped(
                    probe, UNSUPPORTED, "no_context_limit", engine.no_context_detail
                )
        sized = [probe for probe in sized if probe not in _CONTEXT_PROBES]
    calibration: Calibration | None = None
    calibration_samples: list[Sample] = []
    if sized:
        problem: ProbeResult | None = None
        cap = config.max_prompt_tokens
        if not engine.has_context_limit:
            calibration, calibration_samples, problem = runner.calibrate(
                min(CACHE_MAX_TOKENS, cap), warmup.prompt_tokens
            )
        elif context is None:
            problem = skipped(
                PREFIX_CACHE,
                UNSUPPORTED,
                "no_context_length",
                "the server did not report the model's context length and none "
                "was given; pass --num-ctx",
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
                CALIBRATION_SHARE_OF_CONTEXT * context, warmup.prompt_tokens
            )
        if problem is not None:
            for probe in sized:
                results[probe] = replace(problem, probe=probe)
        elif calibration is not None:
            if PREFIX_CACHE in sized:
                target: float = min(CACHE_MAX_TOKENS, cap)
                if context is not None:
                    target = min(target, CACHE_SHARE_OF_CONTEXT * context)
                results[PREFIX_CACHE] = runner.prefix_cache(calibration, target)
            if context is not None:
                if CONTEXT_FIT in sized:
                    results[CONTEXT_FIT] = runner.context_fit(calibration, context)
                if OVERFLOW in sized:
                    results[OVERFLOW] = runner.overflow(calibration, context)

    return EngineAuditReport(
        engine=EngineInfo(
            name=engine.name,
            endpoint=engine.endpoint,
            version=facts.version.version,
            version_source=facts.version.source,
            version_error=facts.version.error,
        ),
        model=ModelInfo(
            name=config.model,
            digest=facts.digest,
            requested_context=config.num_ctx,
            effective_context=effective,
            effective_context_source=(
                None if effective is None else facts.effective_context_source
            ),
            trained_context=trained,
            trained_context_source=(
                None if trained is None else facts.trained_context_source
            ),
            load_ms=warmup.load_ms,
            notes=notes,
        ),
        settings=engine.settings(),
        probes=tuple(results[probe] for probe in PROBES if probe in results),
        created_at=utc_now_iso(),
        calibration=calibration,
        calibration_requests=tuple(calibration_samples),
        warmup=warmup,
        thresholds=thresholds(),
    )
