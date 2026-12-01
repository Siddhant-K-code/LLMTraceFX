"""First-sight and repeat runs for ``compare-ab --kv-cache``.

A prefix cache makes the second request for a prompt cheaper than the
first, so a unit that ran several times per side mixes two populations:
the run that first showed the server the prompt, and the repeats that may
have hit its cache. Pooling them hides a change that only moves one, such
as a larger cache that leaves first sight alone and speeds every repeat.

So each unit's runs on a side are ordered by start time and split into its
first sight (ordinal 0) and its repeats (ordinals 1 and on). Three tests
then join the Bonferroni family whenever ``--kv-cache`` is given, whatever
the runs carry, so the split never depends on what was returned:

- ``first_ttft``: time to first token on the first sight, as a B/A median
  ratio with the same paired sign test as the other ``compare-ab`` metrics;
- ``repeat_ttft``: the same on the repeats, matched by ordinal so both
  sides contribute the same positions before any run is filtered;
- ``repeat_reuse``: the share of prompt tokens the server reported as
  cached on the repeats, as a B minus A difference.

First sight is not the same as a cold cache. Only the run protocol can make
it one: reset the cache before each side and run each side as one block.
Nothing recorded proves that happened, so the strata are named for the
order they ran in, never for the cache state they found.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from ..verify_provider.stats import sign_test_p_value, significant
from .ab_result import Metric, MetricResult, MetricSamples, ttft_basis
from .evidence import CACHE_TIERS, SystemRun
from .report import TtftBasis

FAMILY_SLOTS = 3
"""Tests ``--kv-cache`` adds to the Bonferroni family."""

_MAX_NAMED = 5
_SIDES = ("a", "b")

_Pairs = Mapping[Any, tuple[Sequence[SystemRun], Sequence[SystemRun]]]
_Ttft = Callable[[SystemRun], "tuple[TtftBasis, float] | None"]
_Timed = Callable[[SystemRun], bool]
_Interval = Callable[..., "tuple[float, float] | None"]


class OrderState(StrEnum):
    ORDERED = "ordered"
    UNKNOWN = "unknown"
    """A start or end time is missing its time zone or cannot be read."""
    AMBIGUOUS = "ambiguous"
    """Two runs started together, or one started before another ended."""


class ReuseVerdict(StrEnum):
    A_HIGHER = "a_higher"
    B_HIGHER = "b_higher"
    NO_DIFFERENCE_DETECTED = "no_difference_detected"
    UNSUPPORTED = "unsupported"
    INCONCLUSIVE = "inconclusive"


class CountReason(StrEnum):
    """Why a run's cached and prompt token counts cannot give a share."""

    LOCAL_RUN = "local_run"
    FAILED_RUN = "failed_run"
    NO_PROMPT_COUNT = "no_prompt_count"
    NO_CACHED_COUNT = "no_cached_count"
    CACHED_EXCEEDS_PROMPT = "cached_exceeds_prompt"


# --- Order ---------------------------------------------------------------------


def _instant(stamp: str | None) -> datetime | None:
    if stamp is None:
        return None
    try:
        parsed = datetime.fromisoformat(stamp)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        # A valid local time can fall outside datetime's range in UTC.
        return parsed.astimezone(UTC)
    except (ValueError, OverflowError):
        return None


def sight_order(runs: Sequence[SystemRun]) -> tuple[OrderState, list[SystemRun]]:
    """One unit's runs on one side, first sight first, or why they can't be.

    Only the recorded start time orders runs; the results directory and the
    run id never break a tie, because neither says which run reached the
    server first. Failed runs keep their place: a failed request may still
    have shown the server the prompt.
    """
    stamped: list[tuple[datetime, datetime | None, SystemRun]] = []
    for run in runs:
        start = _instant(run.record.started_at)
        if start is None:
            return OrderState.UNKNOWN, []
        end: datetime | None = None
        if run.record.ended_at is not None:
            end = _instant(run.record.ended_at)
            if end is None or end < start:
                return OrderState.UNKNOWN, []
        stamped.append((start, end, run))
    stamped.sort(key=lambda item: item[0])
    latest_end: datetime | None = None
    for index, (start, end, _) in enumerate(stamped):
        if index and (
            start == stamped[index - 1][0]
            or (latest_end is not None and start < latest_end)
        ):
            return OrderState.AMBIGUOUS, []
        if end is not None and (latest_end is None or end > latest_end):
            latest_end = end
    return OrderState.ORDERED, [run for _, _, run in stamped]


# --- One run -------------------------------------------------------------------


def _cache_counts(run: SystemRun, *, timed: _Timed) -> tuple[int, int] | CountReason:
    """``(cached, prompt)`` prompt tokens, or why they can't give a share."""
    evidence = run.api_evidence
    if evidence is None:
        return CountReason.LOCAL_RUN
    if not timed(run):
        return CountReason.FAILED_RUN
    usage = evidence.usage
    prompt = usage.prompt_tokens if evidence.usage_reported else None
    if not prompt:
        return CountReason.NO_PROMPT_COUNT
    cached = usage.cached_prompt_tokens
    if cached is None:
        return CountReason.NO_CACHED_COUNT
    if cached > prompt:
        return CountReason.CACHED_EXCEEDS_PROMPT
    return cached, prompt


def _pooled_share(counts: Sequence[tuple[int, int]]) -> float | None:
    prompt = sum(item[1] for item in counts)
    if not prompt:
        return None
    return sum(item[0] for item in counts) / prompt


def _reported_cached(run: SystemRun) -> bool:
    evidence = run.api_evidence
    if evidence is None or not evidence.usage_reported:
        return False
    cached = evidence.usage.cached_prompt_tokens
    return cached is not None and cached > 0


def repeat_cache_seen(pairs: _Pairs) -> int:
    """Units that ran more than once on a side and reported cached tokens."""
    return sum(
        1
        for a_runs, b_runs in pairs.values()
        if (len(a_runs) > 1 or len(b_runs) > 1)
        and any(_reported_cached(run) for run in (*a_runs, *b_runs))
    )


# --- The plan ------------------------------------------------------------------


@dataclass(frozen=True)
class _Unit:
    label: str
    a: list[SystemRun]
    b: list[SystemRun]

    def side(self, side: str) -> list[SystemRun]:
        return self.a if side == "a" else self.b

    @property
    def matched_repeats(self) -> int:
        """Repeat ordinals both sides have: ``min(nA, nB) - 1``."""
        return min(len(self.a), len(self.b)) - 1


@dataclass(frozen=True)
class KvPlan:
    """Every paired unit in sight order, or why its order is unusable."""

    units: tuple[_Unit, ...]
    unknown: tuple[str, ...]
    ambiguous: tuple[str, ...]


def plan_kv(pairs: _Pairs) -> KvPlan:
    units: list[_Unit] = []
    unknown: list[str] = []
    ambiguous: list[str] = []
    for key, (a_runs, b_runs) in pairs.items():
        label = key.label()
        a_state, a_ordered = sight_order(a_runs)
        b_state, b_ordered = sight_order(b_runs)
        states = {a_state, b_state}
        if OrderState.UNKNOWN in states:
            unknown.append(label)
        elif OrderState.AMBIGUOUS in states:
            ambiguous.append(label)
        else:
            units.append(_Unit(label=label, a=a_ordered, b=b_ordered))
    return KvPlan(
        units=tuple(units), unknown=tuple(unknown), ambiguous=tuple(ambiguous)
    )


def _ttft_samples(plan: KvPlan, metric: Metric, *, ttft: _Ttft) -> MetricSamples:
    """Balanced TTFT samples for the first sight or the matched repeats."""
    first = metric is Metric.FIRST_TTFT
    pairs: list[tuple[list[float], list[float]]] = []
    used = dict.fromkeys(_SIDES, 0)
    dropped = dict.fromkeys(_SIDES, 0)
    not_usable = dict.fromkeys(_SIDES, 0)
    bases: set[TtftBasis] = set()
    any_repeat = False
    for unit in plan.units:
        matched = 1 if first else unit.matched_repeats
        any_repeat = any_repeat or unit.matched_repeats > 0
        values: dict[str, list[float]] = {}
        past: dict[str, int] = {}
        for side in _SIDES:
            runs = unit.side(side)
            chosen = runs[:1] if first else runs[1 : matched + 1]
            beyond = [] if first else runs[max(matched, 0) + 1 :]
            values[side] = []
            for run in chosen:
                observed = ttft(run)
                if observed is None:
                    not_usable[side] += 1
                else:
                    bases.add(observed[0])
                    values[side].append(observed[1])
            past[side] = 0
            for run in beyond:
                observed = ttft(run)
                if observed is None:
                    not_usable[side] += 1
                else:
                    bases.add(observed[0])
                    past[side] += 1
        both = all(values[side] for side in _SIDES)
        for side in _SIDES:
            if both:
                used[side] += len(values[side])
                dropped[side] += past[side]
            else:
                dropped[side] += len(values[side]) + past[side]
        if both:
            pairs.append((values["a"], values["b"]))

    basis, reason = ttft_basis(bases)
    if reason is None and not pairs:
        if not plan.units:
            reason = "no unit has a run order that can be read on both sides"
        elif first:
            reason = "no unit has a usable first-sight run on both sides"
        elif not any_repeat:
            reason = "no unit ran more than once on both sides"
        else:
            reason = "no unit has a usable repeat run on both sides"
    return MetricSamples(
        metric=metric,
        pairs=tuple(pairs),
        runs_used=used,
        runs_dropped_to_balance=dropped,
        runs_not_usable=not_usable,
        basis=basis,
        unsupported_reason=reason,
    )


def first_ttft_samples(plan: KvPlan, *, ttft: _Ttft) -> MetricSamples:
    return _ttft_samples(plan, Metric.FIRST_TTFT, ttft=ttft)


def repeat_ttft_samples(plan: KvPlan, *, ttft: _Ttft) -> MetricSamples:
    return _ttft_samples(plan, Metric.REPEAT_TTFT, ttft=ttft)


# --- Reuse ---------------------------------------------------------------------


@dataclass(frozen=True)
class ReuseResult:
    verdict: ReuseVerdict
    pairs_used: int
    a_higher_pairs: int
    b_higher_pairs: int
    tied_pairs: int
    p_value: float | None
    estimate: float | None
    """Median over units of B's pooled cached share minus A's."""
    interval: tuple[float, float] | None
    runs_used: dict[str, int]
    runs_not_usable: dict[str, dict[str, int]]
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "pairs_used": self.pairs_used,
            "a_higher_pairs": self.a_higher_pairs,
            "b_higher_pairs": self.b_higher_pairs,
            "tied_pairs": self.tied_pairs,
            "p_value": _rounded(self.p_value),
            "test": "sign_test_ties_retained",
            "estimate": _rounded(self.estimate),
            "estimate_kind": "median_cached_share_difference_b_minus_a",
            "interval": (
                None
                if self.interval is None
                else [significant(self.interval[0]), significant(self.interval[1])]
            ),
            "interval_kind": None if self.interval is None else "sign_test_inversion",
            "runs_used": dict(self.runs_used),
            "runs_not_usable": {
                side: dict(sorted(reasons.items()))
                for side, reasons in self.runs_not_usable.items()
            },
            "notes": list(self.notes),
        }


def _rounded(value: float | None) -> float | None:
    return None if value is None else significant(value)


def ties_retained_p_value(positive: int, negative: int, ties: int) -> float:
    """Two-sided sign test that keeps tied units in ``n``.

    Under the null that the median difference is zero, a tie sits on the
    median, so each sign occurs with probability at most one half and
    ``Binomial(n, 1/2)`` bounds both counts. Dropping ties instead would test
    a different null and could disagree with the reported median: eight
    units up and twenty-four unchanged have a median of zero.
    """
    n = positive + negative + ties
    if not n:
        return 1.0
    return min(
        1.0,
        2 * min(sign_test_p_value(positive, n), sign_test_p_value(negative, n)),
    )


def _test_reuse(
    plan: KvPlan,
    *,
    timed: _Timed,
    alpha: float,
    attributable: bool,
    interval: _Interval,
) -> ReuseResult:
    differences: list[float] = []
    used = dict.fromkeys(_SIDES, 0)
    not_usable: dict[str, Counter[str]] = {side: Counter() for side in _SIDES}
    any_repeat = False
    for unit in plan.units:
        matched = unit.matched_repeats
        if matched < 1:
            continue
        any_repeat = True
        counts: dict[str, list[tuple[int, int]]] = {}
        for side in _SIDES:
            counts[side] = []
            for run in unit.side(side)[1 : matched + 1]:
                observed = _cache_counts(run, timed=timed)
                if isinstance(observed, CountReason):
                    not_usable[side][observed.value] += 1
                else:
                    counts[side].append(observed)
        a_share = _pooled_share(counts["a"])
        b_share = _pooled_share(counts["b"])
        if a_share is None or b_share is None:
            continue
        for side in _SIDES:
            used[side] += len(counts[side])
        differences.append(b_share - a_share)

    reasons = {side: dict(not_usable[side]) for side in _SIDES}
    if not differences:
        if not plan.units:
            why = "no unit has a run order that can be read on both sides"
        elif not any_repeat:
            why = "no unit ran more than once on both sides"
        else:
            why = (
                "no unit has a repeat run with cached and prompt token counts "
                "on both sides"
            )
        return ReuseResult(
            verdict=ReuseVerdict.UNSUPPORTED,
            pairs_used=0,
            a_higher_pairs=0,
            b_higher_pairs=0,
            tied_pairs=0,
            p_value=None,
            estimate=None,
            interval=None,
            runs_used=used,
            runs_not_usable=reasons,
            notes=(why,),
        )
    positive = sum(1 for value in differences if value > 0)
    negative = sum(1 for value in differences if value < 0)
    ties = len(differences) - positive - negative
    p_value = ties_retained_p_value(positive, negative, ties)
    bounds = interval(differences, alpha=alpha)
    notes: list[str] = []
    if bounds is None:
        notes.append(
            "too few pairs for a distribution-free interval on the cached share "
            "difference at this alpha"
        )
    if not attributable:
        verdict = ReuseVerdict.INCONCLUSIVE
    elif p_value <= alpha:
        verdict = (
            ReuseVerdict.B_HIGHER if positive > negative else ReuseVerdict.A_HIGHER
        )
    else:
        verdict = ReuseVerdict.NO_DIFFERENCE_DETECTED
    return ReuseResult(
        verdict=verdict,
        pairs_used=len(differences),
        a_higher_pairs=negative,
        b_higher_pairs=positive,
        tied_pairs=ties,
        p_value=p_value,
        estimate=statistics.median(differences),
        interval=bounds,
        runs_used=used,
        runs_not_usable=reasons,
        notes=tuple(notes),
    )


# --- Sides ---------------------------------------------------------------------


@dataclass(frozen=True)
class Stratum:
    """First-sight or repeat runs of one side, described, not tested."""

    runs: int
    failed: int
    ttft_usable: int
    median_ttft_ms: float | None
    cached_share: float | None
    """Pooled cached over prompt tokens, over the runs with both counts."""
    runs_with_counts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "runs": self.runs,
            "failed": self.failed,
            "ttft_usable": self.ttft_usable,
            "median_ttft_ms": _rounded(self.median_ttft_ms),
            "cached_share": _rounded(self.cached_share),
            "runs_with_counts": self.runs_with_counts,
        }


@dataclass(frozen=True)
class SideKv:
    first_sight: Stratum
    repeat: Stratum
    ttft_bases: tuple[str, ...]
    cache_tiers: dict[str, int]
    """SGLang cached prompt tokens per tier, summed over the repeats."""
    tier_runs: int
    storage_backends: tuple[str, ...]
    contrast: float | None
    """Median over units of median repeat TTFT over first-sight TTFT."""
    contrast_units: int
    repeat_faster_units: int
    repeat_slower_units: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "first_sight": self.first_sight.to_dict(),
            "repeat": self.repeat.to_dict(),
            "ttft_bases": list(self.ttft_bases),
            "cache_tiers": dict(self.cache_tiers),
            "tier_runs": self.tier_runs,
            "storage_backends": list(self.storage_backends),
            "repeat_over_first_ttft": {
                "median_ratio": _rounded(self.contrast),
                "units": self.contrast_units,
                "repeat_faster_units": self.repeat_faster_units,
                "repeat_slower_units": self.repeat_slower_units,
            },
        }


def _stratum(
    runs: Sequence[SystemRun], *, ttft: _Ttft, timed: _Timed, mixed: bool
) -> Stratum:
    values = [observed[1] for run in runs if (observed := ttft(run)) is not None]
    counts = [
        item
        for run in runs
        if not isinstance(item := _cache_counts(run, timed=timed), CountReason)
    ]
    return Stratum(
        runs=len(runs),
        failed=sum(1 for run in runs if not timed(run)),
        ttft_usable=len(values),
        median_ttft_ms=None if mixed or not values else statistics.median(values),
        cached_share=_pooled_share(counts),
        runs_with_counts=len(counts),
    )


def _describe_side(plan: KvPlan, side: str, *, ttft: _Ttft, timed: _Timed) -> SideKv:
    first: list[SystemRun] = []
    repeats: list[SystemRun] = []
    bases: set[TtftBasis] = set()
    for unit in plan.units:
        runs = unit.side(side)
        first.extend(runs[:1])
        repeats.extend(runs[1:])
        for run in runs:
            observed = ttft(run)
            if observed is not None:
                bases.add(observed[0])
    mixed = len(bases) > 1

    ratios: list[float] = []
    if not mixed:
        for unit in plan.units:
            runs = unit.side(side)
            first_value = ttft(runs[0]) if runs else None
            repeat_values = [
                observed[1] for run in runs[1:] if (observed := ttft(run)) is not None
            ]
            if first_value is None or not repeat_values or first_value[1] <= 0:
                continue
            ratios.append(statistics.median(repeat_values) / first_value[1])

    tiers: Counter[str] = Counter()
    tier_runs = 0
    backends: set[str] = set()
    for run in repeats:
        evidence = run.api_evidence
        if evidence is None:
            continue
        if evidence.cached_tokens_by_tier:
            tier_runs += 1
            for tier, count in evidence.cached_tokens_by_tier:
                tiers[tier] += count
        if evidence.cache_storage_backend is not None:
            backends.add(evidence.cache_storage_backend)

    return SideKv(
        first_sight=_stratum(first, ttft=ttft, timed=timed, mixed=mixed),
        repeat=_stratum(repeats, ttft=ttft, timed=timed, mixed=mixed),
        ttft_bases=tuple(sorted(basis.value for basis in bases)),
        cache_tiers={tier: tiers[tier] for tier in CACHE_TIERS if tier in tiers},
        tier_runs=tier_runs,
        storage_backends=tuple(sorted(backends)),
        contrast=statistics.median(ratios) if ratios else None,
        contrast_units=len(ratios),
        repeat_faster_units=sum(1 for ratio in ratios if ratio < 1),
        repeat_slower_units=sum(1 for ratio in ratios if ratio > 1),
    )


# --- Notes ---------------------------------------------------------------------


def _named(labels: Sequence[str]) -> str:
    shown = ", ".join(labels[:_MAX_NAMED])
    if len(labels) > _MAX_NAMED:
        shown += f" and {len(labels) - _MAX_NAMED} more"
    return shown


def _span(runs: Sequence[SystemRun]) -> tuple[datetime, datetime] | None:
    instants: list[datetime] = []
    for run in runs:
        start = _instant(run.record.started_at)
        if start is None:
            continue
        instants.append(start)
        end = _instant(run.record.ended_at)
        if end is not None:
            instants.append(end)
    if not instants:
        return None
    return min(instants), max(instants)


def _interleaved_endpoints(pairs: _Pairs) -> int:
    """Endpoints where A's runs and B's runs overlap in time."""
    by_endpoint: dict[str, tuple[list[SystemRun], list[SystemRun]]] = {}
    for a_runs, b_runs in pairs.values():
        for index, runs in enumerate((a_runs, b_runs)):
            for run in runs:
                endpoint = (
                    None if run.api_evidence is None else run.api_evidence.endpoint
                )
                if endpoint is not None:
                    by_endpoint.setdefault(endpoint, ([], []))[index].append(run)
    overlapping = 0
    for a_runs, b_runs in by_endpoint.values():
        a_span = _span(a_runs)
        b_span = _span(b_runs)
        if a_span is None or b_span is None:
            continue
        if a_span[0] <= b_span[1] and b_span[0] <= a_span[1]:
            overlapping += 1
    return overlapping


def _notes(plan: KvPlan, pairs: _Pairs, *, timed: _Timed) -> list[str]:
    notes: list[str] = []
    if plan.unknown:
        notes.append(
            f"{len(plan.unknown)} unit(s) left out of the KV cache tests because "
            "a start or end time on a side has no time zone or cannot be read, "
            f"so the first sight is unknown: {_named(plan.unknown)}"
        )
    if plan.ambiguous:
        notes.append(
            f"{len(plan.ambiguous)} unit(s) left out of the KV cache tests because "
            "two runs on a side started at the same instant or overlapped in "
            f"time, so the first sight is ambiguous: {_named(plan.ambiguous)}"
        )
    failed = {
        side: sum(
            1
            for unit in plan.units
            if unit.side(side) and not timed(unit.side(side)[0])
        )
        for side in _SIDES
    }
    if any(failed.values()):
        notes.append(
            f"{failed['a'] + failed['b']} first-sight run(s) failed (A "
            f"{failed['a']}, B {failed['b']}); the cache state a failed request "
            "leaves is unknown, and the next run on that unit still counts as a "
            "repeat"
        )
    interleaved = _interleaved_endpoints(pairs)
    if interleaved:
        notes.append(
            f"A and B ran at overlapping times on {interleaved} endpoint(s), so "
            "one side may have warmed the cache for the other; reset the cache "
            "and run each side as one block"
        )
    return notes


# --- Result --------------------------------------------------------------------


@dataclass(frozen=True)
class KvCacheResult:
    units_ordered: int
    units_order_unknown: int
    units_order_ambiguous: int
    first_ttft: MetricResult
    repeat_ttft: MetricResult
    reuse: ReuseResult
    sides: dict[str, SideKv]
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "units_ordered": self.units_ordered,
            "units_order_unknown": self.units_order_unknown,
            "units_order_ambiguous": self.units_order_ambiguous,
            "first_ttft": self.first_ttft.to_dict(),
            "repeat_ttft": self.repeat_ttft.to_dict(),
            "repeat_reuse": self.reuse.to_dict(),
            "sides": {side: item.to_dict() for side, item in self.sides.items()},
            "notes": list(self.notes),
        }


def compare_kv_cache(
    plan: KvPlan,
    pairs: _Pairs,
    *,
    first_ttft: MetricResult,
    repeat_ttft: MetricResult,
    ttft: _Ttft,
    timed: _Timed,
    alpha: float,
    attributable: bool,
    interval: _Interval,
) -> KvCacheResult:
    return KvCacheResult(
        units_ordered=len(plan.units),
        units_order_unknown=len(plan.unknown),
        units_order_ambiguous=len(plan.ambiguous),
        first_ttft=first_ttft,
        repeat_ttft=repeat_ttft,
        reuse=_test_reuse(
            plan,
            timed=timed,
            alpha=alpha,
            attributable=attributable,
            interval=interval,
        ),
        sides={
            side: _describe_side(plan, side, ttft=ttft, timed=timed) for side in _SIDES
        },
        notes=tuple(_notes(plan, pairs, timed=timed)),
    )


# --- Text ----------------------------------------------------------------------


_REUSE_TEXT = {
    ReuseVerdict.A_HIGHER: "A reuses more of the prompt from cache",
    ReuseVerdict.B_HIGHER: "B reuses more of the prompt from cache",
    ReuseVerdict.NO_DIFFERENCE_DETECTED: "no difference detected",
    ReuseVerdict.UNSUPPORTED: "not measurable",
    ReuseVerdict.INCONCLUSIVE: "inconclusive (pre-check is not clean)",
}


def _number(value: float | None, spec: str = ".4g") -> str:
    return "n/a" if value is None else format(value, spec)


def _stratum_text(name: str, item: Stratum) -> str:
    return (
        f"{name} {item.runs} run(s), {item.failed} failed, median TTFT "
        f"{_number(item.median_ttft_ms)} ms over {item.ttft_usable}, cached share "
        f"{_number(item.cached_share)} over {item.runs_with_counts} run(s) with counts"
    )


def format_kv_cache_lines(
    result: KvCacheResult,
    *,
    first_lines: Sequence[str],
    repeat_lines: Sequence[str],
    confidence: float,
) -> list[str]:
    lines = [
        f"KV cache (first sight against repeats, {result.units_ordered} unit(s) "
        "ordered by start time)"
    ]
    for side, item in result.sides.items():
        line = (
            f"  {side.upper()}: {_stratum_text('first sight', item.first_sight)}; "
            f"{_stratum_text('repeats', item.repeat)}"
        )
        if item.contrast is not None:
            line += (
                f"; repeat over first-sight TTFT, median over {item.contrast_units} "
                f"unit(s) {item.contrast:.4g} (repeat faster on "
                f"{item.repeat_faster_units}, slower on {item.repeat_slower_units})"
            )
        if len(item.ttft_bases) > 1:
            line += "; TTFT medians not shown, the runs mix TTFT bases"
        if item.cache_tiers:
            tiers = ", ".join(
                f"{tier} {count}" for tier, count in item.cache_tiers.items()
            )
            line += f"; cached tokens on repeats by tier: {tiers}"
            if item.storage_backends:
                line += f" (storage: {', '.join(item.storage_backends)})"
        lines.append(line)
    lines.extend(first_lines)
    lines.extend(repeat_lines)
    reuse = result.reuse
    lines.append(f"  repeat_reuse: {_REUSE_TEXT[reuse.verdict]}")
    if reuse.estimate is not None:
        estimate = f"B minus A median cached share {reuse.estimate:+.4g}"
        if reuse.interval is not None:
            estimate += (
                f", {confidence:.4g}% interval "
                f"[{reuse.interval[0]:+.4g}, {reuse.interval[1]:+.4g}]"
            )
        lines.append(f"    {estimate}")
    if reuse.p_value is not None:
        lines.append(
            f"    sign test (ties kept) p = {significant(reuse.p_value)} over "
            f"{reuse.pairs_used} pairs (B higher {reuse.b_higher_pairs}, A higher "
            f"{reuse.a_higher_pairs}, tied {reuse.tied_pairs})"
        )
    for note in reuse.notes:
        lines.append(f"    note: {note}")
    for note in result.notes:
        lines.append(f"  note: {note}")
    return lines
