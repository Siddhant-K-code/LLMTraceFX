"""The engine-independent half of ``audit-engine``.

Prompt building, prompt-token calibration and the rules that turn measured
requests into probe outcomes. Nothing here sends a request.
"""

from __future__ import annotations

import hashlib
import math
import re
import secrets
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

OBSERVED = "observed"
NOT_OBSERVED = "not_observed"
INCONCLUSIVE = "inconclusive"
UNSUPPORTED = "unsupported"
OUTCOMES: tuple[str, ...] = (OBSERVED, NOT_OBSERVED, INCONCLUSIVE, UNSUPPORTED)

CONFIG_ECHO = "config_echo"
PREFIX_CACHE = "prefix_cache"
CONTEXT_FIT = "context_fit"
OVERFLOW = "overflow"
PROBES: tuple[str, ...] = (CONFIG_ECHO, PREFIX_CACHE, CONTEXT_FIT, OVERFLOW)

CLAIMS: Mapping[str, str] = {
    CONFIG_ECHO: "the model runs with the context length the request asked for",
    PREFIX_CACHE: "a repeated prompt is read from the prompt cache, not recomputed",
    CONTEXT_FIT: "a prompt that fits the context is evaluated in full",
    OVERFLOW: (
        "a prompt longer than the context is refused or flagged, not silently cut"
    ),
}

MIN_CONTEXT = 512
"""The smallest context the sized probes run in. The calibration prompts
need room below half of it."""
CALIBRATION_UNITS: tuple[int, ...] = (2, 8)
CALIBRATION_SHARE_OF_CONTEXT = 0.45
MAX_CALIBRATION_RESIDUAL = 0.02
FIT_SHARE_OF_CONTEXT = 0.85
OVERFLOW_SHARE_OF_CONTEXT = 1.5
CACHE_SHARE_OF_CONTEXT = 0.6
CACHE_MAX_TOKENS = 2048

WHOLE_SHARE = 0.97
"""Evaluated tokens at or above this share of the prediction: whole."""
CUT_SHARE = 0.9
"""Evaluated tokens below this share of the prediction: cut."""

DEFAULT_MAX_WARM_RATIO = 0.5
MISS_RATIO = 0.8
"""A warm/cold TTFT ratio at or above this shows no reuse."""
MIN_COLD_TTFT_MS = 50.0
"""Below this cold TTFT, overhead can hide a cache hit, so a high ratio is
not taken as a miss."""
HIT_SHARE = 0.8
MISS_SHARE = 0.2
COLD_CACHED_LIMIT = 0.5

_UNIT = "Record {index:05d}: the quick brown fox jumps over the lazy dog.\n"
_QUESTION = "\nWhat is the access code given at the start? Reply with the code only."
# Every token of ASCII text covers at least one character, so a record adds
# at most this many prompt tokens.
UNIT_MAX_TOKENS = len(_UNIT.format(index=0))


class EngineAuditError(ValueError):
    """The audit cannot be configured, or the engine cannot be reached."""


@dataclass(frozen=True)
class Prompt:
    """A probe prompt: a nonce-led header, numbered filler and a question.

    The nonce keeps each prompt's prefix unique, so one prompt is never
    served from another's cache. The access code sits at the start; an
    engine that drops the front of a long prompt loses it.
    """

    text: str
    code: str
    units: int

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def random_nonce() -> str:
    """Twelve random decimal digits.

    Common tokenizers split a run of digits by its length alone, so every
    nonce costs the same number of tokens. Hex does not: two nonces can
    differ by several tokens, which shows up as calibration noise.
    """
    return f"{secrets.randbelow(10**12):012d}"


def build_prompt(nonce: str, units: int) -> Prompt:
    if len(nonce) < 8 or not nonce.isascii() or not nonce.isalnum():
        raise EngineAuditError("a prompt nonce must be at least 8 ASCII letters/digits")
    if isinstance(units, bool) or not isinstance(units, int) or units < 1:
        raise EngineAuditError("a prompt needs at least one filler record")
    code = f"{nonce[:4]}-{nonce[4:8]}".upper()
    head = f"Session {nonce}. The access code is {code}. Remember it.\n\n"
    # Five-digit numbering keeps every record the same number of tokens.
    body = "".join(_UNIT.format(index=index % 100_000) for index in range(units))
    return Prompt(head + body + _QUESTION, code, units)


def _alnum(text: str) -> str:
    return "".join(char for char in text.casefold() if char.isalnum())


def needle_found(code: str, text: str) -> bool:
    return _alnum(code) in _alnum(text)


@dataclass(frozen=True)
class Calibration:
    """Prompt tokens as a line in the number of filler records.

    Fitted from the engine's own ``prompt_eval_count``, so the chat
    template and tokenizer are measured rather than guessed.
    """

    points: tuple[tuple[int, int], ...]
    intercept: float
    tokens_per_unit: float
    max_relative_residual: float

    @property
    def linear(self) -> bool:
        return self.max_relative_residual <= MAX_CALIBRATION_RESIDUAL

    def predict(self, units: int) -> float:
        return self.intercept + self.tokens_per_unit * units

    def units_at_most(self, tokens: float) -> int:
        return max(1, math.floor((tokens - self.intercept) / self.tokens_per_unit))

    def units_at_least(self, tokens: float) -> int:
        return max(1, math.ceil((tokens - self.intercept) / self.tokens_per_unit))

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": "prompt_tokens = intercept + tokens_per_unit * records",
            "points": [
                {"records": units, "prompt_tokens": tokens}
                for units, tokens in self.points
            ],
            "intercept": self.intercept,
            "tokens_per_unit": self.tokens_per_unit,
            "max_relative_residual": self.max_relative_residual,
            "linear": self.linear,
        }


def fit_calibration(points: Sequence[tuple[int, int]]) -> Calibration | None:
    """Least-squares line through the points, or ``None`` if none rises."""
    xs = [float(units) for units, _ in points]
    ys = [float(tokens) for _, tokens in points]
    if len(set(xs)) < 2 or any(y <= 0 for y in ys):
        return None
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    sxx = sum((x - mean_x) ** 2 for x in xs)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / sxx
    if not slope > 0:
        return None
    intercept = mean_y - slope * mean_x
    residual = max(
        abs(y - (intercept + slope * x)) / y for x, y in zip(xs, ys, strict=True)
    )
    return Calibration(tuple(points), intercept, slope, residual)


@dataclass(frozen=True)
class Sample:
    """One request as the audit saw it. The prompt is kept as a hash."""

    prompt_sha256: str
    units: int
    predicted_tokens: float | None
    http_status: int | None
    failure: str | None
    error: str | None
    ttft_ms: float | None
    prompt_tokens: int | None
    cached_tokens: int | None
    prompt_eval_ms: float | None
    done_reason: str | None
    needle_found: bool | None
    load_ms: float | None = None

    @property
    def ok(self) -> bool:
        return self.failure is None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProbeResult:
    probe: str
    outcome: str
    reason: str
    detail: str
    evidence: Mapping[str, Any] = field(default_factory=dict)
    remedy: str | None = None

    def __post_init__(self) -> None:
        if self.probe not in PROBES:
            raise ValueError(f"unknown probe {self.probe!r}")
        if self.outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {self.outcome!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe": self.probe,
            "claim": CLAIMS[self.probe],
            "outcome": self.outcome,
            "reason": self.reason,
            "detail": self.detail,
            "remedy": self.remedy,
            "evidence": dict(self.evidence),
        }


def exit_code(results: Sequence[ProbeResult]) -> int:
    """2 when any claim was not observed, else 0."""
    return 2 if any(result.outcome == NOT_OBSERVED for result in results) else 0


def classify_config_echo(
    *, requested: int | None, effective: int | None, trained: int | None
) -> ProbeResult:
    evidence = {
        "requested_context": requested,
        "effective_context": effective,
        "trained_context": trained,
    }
    if effective is None:
        return ProbeResult(
            CONFIG_ECHO,
            UNSUPPORTED,
            "no_effective_context",
            "the server did not report the context length the model runs with",
            evidence,
        )
    trained_note = "" if trained is None else f" (trained maximum {trained})"
    if requested is None:
        return ProbeResult(
            CONFIG_ECHO,
            INCONCLUSIVE,
            "not_requested",
            f"no context length was requested; the server chose {effective}"
            f"{trained_note}",
            evidence,
        )
    if effective == requested:
        return ProbeResult(
            CONFIG_ECHO,
            OBSERVED,
            "matches_request",
            f"requested {requested}, the server loaded {effective}",
            evidence,
        )
    capped = " (the model's trained maximum)" if trained == effective else trained_note
    return ProbeResult(
        CONFIG_ECHO,
        NOT_OBSERVED,
        "changed",
        f"requested {requested}, the server loaded {effective}{capped}, and the "
        "response did not say so",
        evidence,
    )


def _cached_share(samples: Sequence[Sample]) -> float | None:
    shares: list[float] = []
    for sample in samples:
        if (
            sample.cached_tokens is None
            or sample.prompt_tokens is None
            or sample.prompt_tokens <= 0
        ):
            return None
        shares.append(sample.cached_tokens / sample.prompt_tokens)
    return statistics.median(shares) if shares else None


def _prompt_eval_ratio(pairs: Sequence[tuple[Sample, Sample]]) -> float | None:
    ratios: list[float] = []
    for cold, warm in pairs:
        if cold.prompt_eval_ms is None or warm.prompt_eval_ms is None:
            return None
        if cold.prompt_eval_ms <= 0:
            return None
        ratios.append(warm.prompt_eval_ms / cold.prompt_eval_ms)
    return statistics.median(ratios) if ratios else None


def classify_prefix_cache(
    pairs: Sequence[tuple[Sample, Sample]],
    *,
    max_warm_ratio: float = DEFAULT_MAX_WARM_RATIO,
) -> ProbeResult:
    """Cold then warm runs of one prompt, judged by client-measured TTFT.

    The client's TTFT does not depend on what the server reports, so it
    decides. The server's cached-token share is a cross-check: when it
    disagrees with the timing, the outcome says so.
    """
    evidence: dict[str, Any] = {
        "max_warm_ratio": max_warm_ratio,
        "miss_ratio": MISS_RATIO,
        "pairs": [{"cold": c.to_dict(), "warm": w.to_dict()} for c, w in pairs],
    }

    def result(outcome: str, reason: str, detail: str) -> ProbeResult:
        return ProbeResult(PREFIX_CACHE, outcome, reason, detail, evidence)

    failed = [sample for pair in pairs for sample in pair if not sample.ok]
    if not pairs:
        return result(INCONCLUSIVE, "no_requests", "no cold/warm pairs were sent")
    if failed:
        return result(
            INCONCLUSIVE,
            "request_failed",
            f"{len(failed)} request(s) failed: {failed[0].error}",
        )
    ttfts = [(cold.ttft_ms, warm.ttft_ms) for cold, warm in pairs]
    if any(cold is None or warm is None or cold <= 0 for cold, warm in ttfts):
        return result(
            INCONCLUSIVE,
            "no_first_token",
            "a request produced no output, so its TTFT is unknown",
        )
    ratio = statistics.median(
        warm / cold for cold, warm in ttfts if cold is not None and warm is not None
    )
    cold_ttft = statistics.median(cold for cold, _ in ttfts if cold is not None)
    warm_ttft = statistics.median(warm for _, warm in ttfts if warm is not None)
    cold_share = _cached_share([cold for cold, _ in pairs])
    warm_share = _cached_share([warm for _, warm in pairs])
    evidence.update(
        ttft_ratio=ratio,
        cold_ttft_ms=cold_ttft,
        warm_ttft_ms=warm_ttft,
        cold_cached_share=cold_share,
        warm_cached_share=warm_share,
        prompt_eval_ratio=_prompt_eval_ratio(pairs),
    )
    timing = (
        f"warm/cold TTFT {ratio:.2f} ({warm_ttft:.0f} vs {cold_ttft:.0f} ms, "
        f"median of {len(pairs)} pair{'s' if len(pairs) != 1 else ''})"
    )
    reported = (
        ""
        if warm_share is None
        else f"; the server reports {warm_share:.0%} of the warm prompt cached"
    )
    if cold_share is not None and cold_share >= COLD_CACHED_LIMIT:
        return result(
            INCONCLUSIVE,
            "cold_already_cached",
            f"the server reports {cold_share:.0%} of the cold prompt cached, so "
            "the cold runs were not cold",
        )
    if ratio <= max_warm_ratio:
        if warm_share is not None and warm_share <= MISS_SHARE:
            return result(
                INCONCLUSIVE,
                "speedup_without_reported_reuse",
                f"{timing}{reported}, which does not explain the speedup",
            )
        return result(OBSERVED, "reused", timing + reported)
    if ratio >= MISS_RATIO:
        if cold_ttft < MIN_COLD_TTFT_MS:
            return result(
                INCONCLUSIVE,
                "prefill_too_short",
                f"{timing}{reported}; the cold prefill is too short for timing "
                "to show reuse. A larger context gives a longer cached prompt",
            )
        if warm_share is not None and warm_share >= HIT_SHARE:
            return result(
                NOT_OBSERVED,
                "reported_reuse_without_speedup",
                f"{timing}: the warm run was about as slow as the cold one{reported}",
            )
        return result(
            NOT_OBSERVED,
            "recomputed",
            f"{timing}: the repeated prompt was recomputed{reported}",
        )
    return result(
        INCONCLUSIVE,
        "between_thresholds",
        f"{timing}, between {max_warm_ratio:g} and {MISS_RATIO:g}{reported}",
    )


def _sent(sample: Sample, context: int) -> str:
    return (
        f"sent about {sample.predicted_tokens or 0:.0f} prompt tokens into a "
        f"{context}-token context"
    )


def _needle_note(sample: Sample) -> str:
    if sample.needle_found is None:
        return ""
    recalled = "recalled" if sample.needle_found else "did not recall"
    return f"; the model {recalled} the code at the start of the prompt"


def _evaluated_share(sample: Sample) -> float | None:
    if sample.prompt_tokens is None or not sample.predicted_tokens:
        return None
    return sample.prompt_tokens / sample.predicted_tokens


REFUSAL_STATUSES: frozenset[int] = frozenset({400, 413, 422})
"""The statuses an engine answers an over-long prompt with. Ollama and
LM Studio send 400."""
# "context" alone is not enough: Go servers report "context canceled".
_CONTEXT_ERROR = re.compile(
    r"context[ _-]?(?:length|size|window|limit)|\bn_ctx\b|too long|too many tokens"
    r"|(?<!content-)\blength\b",
    re.IGNORECASE,
)


def _refused(sample: Sample) -> bool:
    """A refusal of the prompt's length, not any failed request.

    An auth proxy's 401, a 429 or a 404 says nothing about the context, so
    only a refusal status whose error names the context counts. A bare
    "token" is not enough: "invalid token" is an auth error.
    """
    return (
        sample.http_status in REFUSAL_STATUSES
        and _CONTEXT_ERROR.search(sample.error or "") is not None
    )


def classify_context_fit(sample: Sample, *, context: int) -> ProbeResult:
    evidence: dict[str, Any] = {"context": context, "request": sample.to_dict()}
    sent = _sent(sample, context)

    def result(outcome: str, reason: str, detail: str) -> ProbeResult:
        return ProbeResult(CONTEXT_FIT, outcome, reason, detail, evidence)

    if not sample.ok:
        if _refused(sample):
            return result(
                NOT_OBSERVED,
                "refused_within_context",
                f"{sent}; the server refused it: {sample.error}",
            )
        return result(
            INCONCLUSIVE,
            "request_failed",
            f"{sent}; the request failed: {sample.error}",
        )
    share = _evaluated_share(sample)
    if share is None:
        return result(
            UNSUPPORTED,
            "no_prompt_count",
            "the server did not report how many prompt tokens it evaluated",
        )
    evidence["evaluated_share"] = share
    evaluated = f"{sent}; the server evaluated {sample.prompt_tokens}"
    if share >= WHOLE_SHARE:
        return result(OBSERVED, "evaluated_whole", evaluated + _needle_note(sample))
    if share < CUT_SHARE:
        return result(
            NOT_OBSERVED,
            "cut_within_context",
            f"{evaluated}: part of a prompt that fits was dropped"
            + _needle_note(sample),
        )
    return result(
        INCONCLUSIVE,
        "near_threshold",
        f"{evaluated} ({share:.0%} of the prediction)" + _needle_note(sample),
    )


def classify_overflow(
    sample: Sample, *, context: int, finish_field: str = "done_reason"
) -> ProbeResult:
    evidence: dict[str, Any] = {"context": context, "request": sample.to_dict()}
    sent = _sent(sample, context)

    def result(outcome: str, reason: str, detail: str) -> ProbeResult:
        return ProbeResult(OVERFLOW, outcome, reason, detail, evidence)

    if not sample.ok:
        if _refused(sample):
            return result(
                OBSERVED, "refused", f"{sent}; the server refused it: {sample.error}"
            )
        return result(
            INCONCLUSIVE,
            "request_failed",
            f"{sent}; the request failed: {sample.error}",
        )
    share = _evaluated_share(sample)
    if share is None:
        return result(
            UNSUPPORTED,
            "no_prompt_count",
            "the server did not report how many prompt tokens it evaluated",
        )
    evidence["evaluated_share"] = share
    evaluated = f"{sent}; the server evaluated {sample.prompt_tokens}"
    if share < CUT_SHARE:
        return result(
            NOT_OBSERVED,
            "silently_truncated",
            f"{evaluated} and answered HTTP {sample.http_status} with {finish_field} "
            f"{sample.done_reason!r}, without flagging the cut" + _needle_note(sample),
        )
    if share >= WHOLE_SHARE:
        return result(
            INCONCLUSIVE,
            "not_over_context",
            f"{evaluated}, all of it, so the context is larger than {context}",
        )
    return result(
        INCONCLUSIVE,
        "near_threshold",
        f"{evaluated} ({share:.0%} of the prediction)" + _needle_note(sample),
    )


def skipped(probe: str, outcome: str, reason: str, detail: str) -> ProbeResult:
    """A probe that sent nothing, with why."""
    return ProbeResult(probe, outcome, reason, detail)
