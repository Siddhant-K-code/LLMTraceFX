"""Draft acceptance against decode speed for ``compare-ab --speculative``.

A higher draft acceptance rate is only worth having if it buys a faster
decode, and the two can part ways: a deeper draft accepts more tokens per
step but costs more to verify, and a larger draft model accepts more but
drafts slower. So both are tested on the same runs:

- time per output token (``tpot``), as a median ratio B/A with the same
  paired sign test as the other ``compare-ab`` metrics;
- the draft acceptance rate (accepted over drafted, pooled per unit and
  side), as a paired sign test on the B minus A difference.

A flag then says which way the two went together. Both tests always join
the Bonferroni family when ``--speculative`` is given, whether or not the
runs carry the evidence, so the split never depends on what was returned.

Time per output token here is the decode window over ``N - 1`` tokens. For
a hosted API that window is the client-observed span from the first
generated event to the last, used only when the collector validated that
it spans every counted token. A stream that sends several tokens in its
first event makes it coarse; it is the same on both sides of a pair, so the
ratio stays meaningful even when the absolute value is not.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from ..collectors._shared import config_hash
from ..verify_provider.stats import significant, two_sided_sign_test
from .evidence import SystemRun

if TYPE_CHECKING:
    from .ab import MetricResult

DEFAULT_MIN_SPEEDUP = 0.05
FAMILY_SLOTS = 2
"""Tests ``--speculative`` adds to the Bonferroni family: tpot and acceptance."""

_MLX_COMMAND = "collect-mlx"
_RATE_TOLERANCE = 1e-6

_Pairs = Mapping[Any, tuple[Sequence[SystemRun], Sequence[SystemRun]]]
_Interval = Callable[..., "tuple[float, float] | None"]


class TpotBasis(StrEnum):
    API_GENERATION_WINDOW = "api_generation_window"
    """Client-observed first to last generated event of a hosted stream."""
    LOCAL_DECODE = "local_decode"
    """``timing.decode`` from ``collect-mlx``: first token to the end."""


class SpeculationState(StrEnum):
    ON = "on"
    OFF = "off"
    UNKNOWN = "unknown"


class CohortMode(StrEnum):
    JOINT = "joint"
    """Both tests on the runs that carry both a decode time and counters."""
    TPOT_ONLY = "tpot_only"
    ACCEPTANCE_ONLY = "acceptance_only"
    NONE = "none"


class AcceptanceVerdict(StrEnum):
    A_HIGHER = "a_higher"
    B_HIGHER = "b_higher"
    NO_DIFFERENCE_DETECTED = "no_difference_detected"
    UNSUPPORTED = "unsupported"
    INCONCLUSIVE = "inconclusive"


class SpeculativeFlag(StrEnum):
    INCONCLUSIVE = "inconclusive"
    ACCEPTANCE_UNKNOWN = "acceptance_unknown"
    NO_ACCEPTANCE_DIFFERENCE = "no_acceptance_difference"
    SPEEDUP = "speedup"
    ACCEPTANCE_WITH_SLOWDOWN = "acceptance_with_slowdown"
    ACCEPTANCE_WITHOUT_SPEEDUP = "acceptance_without_speedup"
    SPEEDUP_NOT_ESTABLISHED = "speedup_not_established"


# --- One run -----------------------------------------------------------------


@dataclass(frozen=True)
class RunSpeculation:
    """What one run says about speculation, its decode speed and its drafts."""

    run: SystemRun
    state: SpeculationState
    tpot: float | None
    basis: TpotBasis | None
    tpot_reason: str | None
    """Why there is no ``tpot``; ``None`` when there is one."""
    counts: tuple[int, int] | None
    """``(accepted, drafted)`` when usable."""
    acceptance_reason: str | None
    """Why ``counts`` is not usable; ``None`` when it is."""
    output_tokens: int | None


def _is_mlx(run: SystemRun) -> bool:
    argv = run.record.command.argv
    return run.api_evidence is None and len(argv) > 1 and argv[1] == _MLX_COMMAND


def _mlx_draft_enabled(run: SystemRun) -> bool | None:
    command = run.record.command
    config = command.config
    if config is None or command.config_hash != config_hash(config):
        return None
    value = config.get("draft_enabled")
    return value if isinstance(value, bool) else None


def _output_tokens(run: SystemRun) -> int | None:
    evidence = run.api_evidence
    if evidence is not None:
        return evidence.usage.completion_tokens if evidence.usage_reported else None
    tokens = run.record.tokens.generated_tokens
    return tokens if tokens is not None and tokens >= 0 else None


def _tpot(run: SystemRun) -> tuple[TpotBasis, float] | str:
    evidence = run.api_evidence
    tokens = _output_tokens(run)
    if evidence is not None:
        if evidence.timing_rules_tripped:
            return "timing_rule_tripped"
        if tokens is None:
            return "no_token_count"
        if tokens < 2:
            return "too_few_tokens"
        window = evidence.generation_window_ms
        if window is None or window <= 0:
            return "no_decode_window"
        rate = evidence.provider_completion_tokens_per_second
        # The collector writes the rate only when the window provably spans
        # every counted token (reasoning included), so a missing rate means
        # the window cannot be divided by the count.
        if rate is None or rate <= 0:
            return "window_not_validated"
        if not math.isclose(rate * window, tokens * 1000, rel_tol=_RATE_TOLERANCE):
            return "inconsistent_rate"
        return TpotBasis.API_GENERATION_WINDOW, window / (tokens - 1)
    if not _is_mlx(run):
        return "unsupported_collector"
    decode = run.record.timing.decode
    if decode is None or not math.isfinite(decode.value) or decode.value <= 0:
        return "no_decode_window"
    if tokens is None:
        return "no_token_count"
    if tokens < 2:
        return "too_few_tokens"
    return TpotBasis.LOCAL_DECODE, decode.value / (tokens - 1)


def _raw_counts(run: SystemRun) -> tuple[int | None, int | None] | None:
    """``(accepted, drafted)`` as recorded, or ``None`` when malformed."""
    if run.api_evidence is not None:
        return run.api_evidence.accepted_draft_tokens, run.api_evidence.draft_tokens
    spec = run.record.speculative
    accepted, drafted = spec.accepted_tokens, spec.proposed_tokens
    if (accepted is not None and accepted < 0) or (drafted is not None and drafted < 0):
        return None
    return accepted, drafted


def _counts(raw: tuple[int | None, int | None] | None) -> tuple[int, int] | str:
    if raw is None:
        return "invalid_counts"
    accepted, drafted = raw
    if accepted is None and drafted is None:
        return "no_counters"
    if drafted is None:
        return "no_drafted_count"
    if accepted is None:
        return "no_accepted_count"
    if drafted == 0:
        return "no_drafts"
    if accepted > drafted:
        return "accepted_exceeds_drafted"
    return accepted, drafted


def _state(
    run: SystemRun, raw: tuple[int | None, int | None] | None
) -> SpeculationState:
    if raw is not None and any(value is not None and value > 0 for value in raw):
        return SpeculationState.ON
    if run.record.speculative.enabled:
        return SpeculationState.ON
    if _is_mlx(run):
        enabled = _mlx_draft_enabled(run)
        if enabled is not None:
            return SpeculationState.ON if enabled else SpeculationState.OFF
    return SpeculationState.UNKNOWN


def describe_run(
    run: SystemRun, *, timed: Callable[[SystemRun], bool]
) -> RunSpeculation:
    raw = _raw_counts(run)
    state = _state(run, raw)
    if not timed(run):
        tpot: tuple[TpotBasis, float] | str = "not_timed"
        counts: tuple[int, int] | str = "not_timed"
    else:
        tpot = _tpot(run)
        counts = _counts(raw)
    return RunSpeculation(
        run=run,
        state=state,
        tpot=None if isinstance(tpot, str) else tpot[1],
        basis=None if isinstance(tpot, str) else tpot[0],
        tpot_reason=tpot if isinstance(tpot, str) else None,
        counts=None if isinstance(counts, str) else counts,
        acceptance_reason=counts if isinstance(counts, str) else None,
        output_tokens=_output_tokens(run),
    )


def speculation_seen(pairs: _Pairs) -> int:
    """Paired runs that show speculation: draft counters or a draft model."""
    return sum(
        1
        for a_runs, b_runs in pairs.values()
        for run in (*a_runs, *b_runs)
        if _state(run, _raw_counts(run)) is SpeculationState.ON
    )


# --- The cohort --------------------------------------------------------------


def _joint(item: RunSpeculation) -> bool:
    return item.tpot is not None and item.counts is not None


def _has_tpot(item: RunSpeculation) -> bool:
    return item.tpot is not None


def _has_counts(item: RunSpeculation) -> bool:
    return item.counts is not None


_Described = tuple[tuple[RunSpeculation, ...], tuple[RunSpeculation, ...]]


@dataclass(frozen=True)
class Cohort:
    """The runs both tests use, balanced per unit in a fixed order."""

    mode: CohortMode
    described: tuple[_Described, ...]
    """Every paired run, per unit and side, in ``order``."""
    pairs: tuple[_Described, ...]
    """Per unit, the first ``k`` eligible runs of each side."""
    eligible: dict[str, int]

    def _side_runs(self, side: str) -> list[RunSpeculation]:
        index = 0 if side == "a" else 1
        return [item for unit in self.described for item in unit[index]]

    def selected(self, side: str) -> int:
        index = 0 if side == "a" else 1
        return sum(len(unit[index]) for unit in self.pairs)

    @property
    def has_tpot(self) -> bool:
        return self.mode in (CohortMode.JOINT, CohortMode.TPOT_ONLY)

    @property
    def has_acceptance(self) -> bool:
        return self.mode in (CohortMode.JOINT, CohortMode.ACCEPTANCE_ONLY)

    def tpot_pairs(self) -> tuple[tuple[list[float], list[float]], ...]:
        if not self.has_tpot:
            return ()
        return tuple(
            (
                [item.tpot for item in a if item.tpot is not None],
                [item.tpot for item in b if item.tpot is not None],
            )
            for a, b in self.pairs
        )

    def tpot_counts(self) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
        """Runs used, dropped to balance and not usable, per side."""
        used: dict[str, int] = {}
        dropped: dict[str, int] = {}
        not_usable: dict[str, int] = {}
        for side in ("a", "b"):
            runs = self._side_runs(side)
            if self.has_tpot:
                used[side] = self.selected(side)
                dropped[side] = self.eligible[side] - used[side]
                not_usable[side] = len(runs) - self.eligible[side]
            else:
                used[side] = dropped[side] = 0
                not_usable[side] = sum(1 for item in runs if item.tpot is None)
        return used, dropped, not_usable

    def tpot_basis(self) -> tuple[str | None, str | None]:
        """The basis the tpot test uses and, if it cannot run, why not."""
        if not self.has_tpot:
            return None, (
                "no pair has a run with a usable decode time on both sides "
                "(see the speculative notes)"
            )
        bases = {
            item.basis
            for a, b in self.pairs
            for item in (*a, *b)
            if item.basis is not None
        }
        if len(bases) > 1:
            return None, (
                "the runs time the decode in different ways (a local decode "
                "on one, a hosted stream's generation window on another), and "
                "those are different quantities"
            )
        return (next(iter(bases)).value if bases else None), None


def select_cohort(
    pairs: _Pairs,
    *,
    timed: Callable[[SystemRun], bool],
    order: Callable[[SystemRun], Any],
) -> Cohort:
    """Pick one set of runs for both tests.

    When some unit has runs with both a decode time and usable counters on
    both sides, both tests use only such runs, so the flag never sets an
    acceptance change on one set of runs against a speed change on another.
    Otherwise whichever single measure some unit has on both sides is used.
    """
    described = tuple(
        (
            tuple(describe_run(run, timed=timed) for run in sorted(a_runs, key=order)),
            tuple(describe_run(run, timed=timed) for run in sorted(b_runs, key=order)),
        )
        for a_runs, b_runs in pairs.values()
    )

    def some_unit(eligible: Callable[[RunSpeculation], bool]) -> bool:
        return any(
            any(eligible(item) for item in a) and any(eligible(item) for item in b)
            for a, b in described
        )

    mode = CohortMode.NONE
    rule: Callable[[RunSpeculation], bool] | None = None
    for candidate_mode, candidate_rule in (
        (CohortMode.JOINT, _joint),
        (CohortMode.TPOT_ONLY, _has_tpot),
        (CohortMode.ACCEPTANCE_ONLY, _has_counts),
    ):
        if some_unit(candidate_rule):
            mode, rule = candidate_mode, candidate_rule
            break

    selected: list[_Described] = []
    eligible = {"a": 0, "b": 0}
    if rule is not None:
        for a, b in described:
            a_ok = tuple(item for item in a if rule(item))
            b_ok = tuple(item for item in b if rule(item))
            eligible["a"] += len(a_ok)
            eligible["b"] += len(b_ok)
            k = min(len(a_ok), len(b_ok))
            if k:
                selected.append((a_ok[:k], b_ok[:k]))
    return Cohort(
        mode=mode, described=described, pairs=tuple(selected), eligible=eligible
    )


# --- Acceptance --------------------------------------------------------------


@dataclass(frozen=True)
class AcceptanceResult:
    verdict: AcceptanceVerdict
    pairs_used: int
    a_higher_pairs: int
    b_higher_pairs: int
    tied_pairs: int
    p_value: float | None
    estimate: float | None
    """Median over units of B's pooled rate minus A's."""
    interval: tuple[float, float] | None
    runs_used: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "pairs_used": self.pairs_used,
            "a_higher_pairs": self.a_higher_pairs,
            "b_higher_pairs": self.b_higher_pairs,
            "tied_pairs": self.tied_pairs,
            "p_value": _rounded(self.p_value),
            "estimate": _rounded(self.estimate),
            "estimate_kind": "median_acceptance_rate_difference_b_minus_a",
            "interval": (
                None
                if self.interval is None
                else [significant(self.interval[0]), significant(self.interval[1])]
            ),
            "interval_kind": None if self.interval is None else "sign_test_inversion",
            "runs_used": dict(self.runs_used),
        }


def _rounded(value: float | None) -> float | None:
    return None if value is None else significant(value)


def _pooled_rate(items: Sequence[RunSpeculation]) -> float | None:
    counts = [item.counts for item in items if item.counts is not None]
    drafted = sum(count[1] for count in counts)
    if not drafted:
        return None
    return sum(count[0] for count in counts) / drafted


def _test_acceptance(
    cohort: Cohort, *, alpha: float, attributable: bool, interval: _Interval
) -> tuple[AcceptanceResult, list[str]]:
    notes: list[str] = []
    differences: list[float] = []
    a_higher = b_higher = tied = 0
    if cohort.has_acceptance:
        for a, b in cohort.pairs:
            a_rate = _pooled_rate(a)
            b_rate = _pooled_rate(b)
            if a_rate is None or b_rate is None:
                continue
            difference = b_rate - a_rate
            differences.append(difference)
            if difference > 0:
                b_higher += 1
            elif difference < 0:
                a_higher += 1
            else:
                tied += 1
    used = {
        side: cohort.selected(side) if cohort.has_acceptance else 0
        for side in ("a", "b")
    }
    if not differences:
        return (
            AcceptanceResult(
                verdict=AcceptanceVerdict.UNSUPPORTED,
                pairs_used=0,
                a_higher_pairs=0,
                b_higher_pairs=0,
                tied_pairs=0,
                p_value=None,
                estimate=None,
                interval=None,
                runs_used=used,
            ),
            notes,
        )
    p_value = two_sided_sign_test(b_higher, a_higher)
    bounds = interval(differences, alpha=alpha)
    if bounds is None:
        notes.append(
            "too few pairs for a distribution-free interval on the acceptance "
            "rate difference at this alpha"
        )
    if not attributable:
        verdict = AcceptanceVerdict.INCONCLUSIVE
    elif p_value <= alpha:
        verdict = (
            AcceptanceVerdict.B_HIGHER
            if b_higher > a_higher
            else AcceptanceVerdict.A_HIGHER
        )
    else:
        verdict = AcceptanceVerdict.NO_DIFFERENCE_DETECTED
    return (
        AcceptanceResult(
            verdict=verdict,
            pairs_used=len(differences),
            a_higher_pairs=a_higher,
            b_higher_pairs=b_higher,
            tied_pairs=tied,
            p_value=p_value,
            estimate=statistics.median(differences),
            interval=bounds,
            runs_used=used,
        ),
        notes,
    )


# --- Sides -------------------------------------------------------------------


@dataclass(frozen=True)
class SideSpeculation:
    """What one side's paired runs show, whether or not a test used them."""

    runs: int
    speculation: dict[str, int]
    tpot_usable: int
    tpot_not_usable: dict[str, int]
    counters_usable: int
    counters_not_usable: dict[str, int]
    pooled_acceptance_rate: float | None
    accepted_share: float | None
    median_tpot_ms: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "runs": self.runs,
            "speculation": dict(self.speculation),
            "tpot_usable_runs": self.tpot_usable,
            "tpot_not_usable": dict(self.tpot_not_usable),
            "counters_usable_runs": self.counters_usable,
            "counters_not_usable": dict(self.counters_not_usable),
            "pooled_acceptance_rate": _rounded(self.pooled_acceptance_rate),
            "accepted_share_of_output": _rounded(self.accepted_share),
            "median_tpot_ms": _rounded(self.median_tpot_ms),
        }


def _describe_side(
    items: Sequence[RunSpeculation], label: str, notes: list[str]
) -> SideSpeculation:
    states = Counter(item.state.value for item in items)
    with_counts = [item for item in items if item.counts is not None]
    accepted_share: float | None = None
    shared = [item for item in with_counts if item.output_tokens is not None]
    output = sum(item.output_tokens or 0 for item in shared)
    accepted = sum(item.counts[0] for item in shared if item.counts is not None)
    if output:
        if accepted > output:
            notes.append(
                f"{label} reports more accepted draft tokens ({accepted}) than "
                f"output tokens ({output}), so its accepted share is not given"
            )
        else:
            accepted_share = accepted / output
    timed = [item for item in items if item.tpot is not None]
    median_tpot: float | None = None
    if len({item.basis for item in timed}) > 1:
        notes.append(
            f"{label} times the decode in more than one way, so no median time "
            "per output token is given for it"
        )
    elif timed:
        median_tpot = statistics.median(
            item.tpot for item in timed if item.tpot is not None
        )
    return SideSpeculation(
        runs=len(items),
        speculation={
            state.value: states.get(state.value, 0) for state in SpeculationState
        },
        tpot_usable=len(timed),
        tpot_not_usable=dict(
            sorted(
                Counter(
                    item.tpot_reason for item in items if item.tpot_reason is not None
                ).items()
            )
        ),
        counters_usable=len(with_counts),
        counters_not_usable=dict(
            sorted(
                Counter(
                    item.acceptance_reason
                    for item in items
                    if item.acceptance_reason is not None
                ).items()
            )
        ),
        pooled_acceptance_rate=_pooled_rate(with_counts),
        accepted_share=accepted_share,
        median_tpot_ms=median_tpot,
    )


# --- Result ------------------------------------------------------------------


@dataclass(frozen=True)
class SpeculativeResult:
    mode: CohortMode
    min_speedup: float
    sides: dict[str, SideSpeculation]
    tpot: MetricResult
    acceptance: AcceptanceResult
    flag: SpeculativeFlag
    flag_side: str | None
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": True,
            "mode": self.mode.value,
            "min_speedup": significant(self.min_speedup),
            "in_bonferroni_family": True,
            "sides": {side: item.to_dict() for side, item in self.sides.items()},
            "tpot": self.tpot.to_dict(),
            "acceptance": self.acceptance.to_dict(),
            "flag": self.flag.value,
            "flag_side": self.flag_side,
            "notes": list(self.notes),
        }


def _flag(
    *,
    attributable: bool,
    acceptance: AcceptanceResult,
    tpot: MetricResult,
    min_speedup: float,
) -> tuple[SpeculativeFlag, str | None]:
    if not attributable:
        return SpeculativeFlag.INCONCLUSIVE, None
    if acceptance.verdict is AcceptanceVerdict.UNSUPPORTED:
        return SpeculativeFlag.ACCEPTANCE_UNKNOWN, None
    if acceptance.verdict is not AcceptanceVerdict.B_HIGHER and (
        acceptance.verdict is not AcceptanceVerdict.A_HIGHER
    ):
        return SpeculativeFlag.NO_ACCEPTANCE_DIFFERENCE, None
    side = "b" if acceptance.verdict is AcceptanceVerdict.B_HIGHER else "a"
    # The tpot ratio is B over A and lower is faster, so "b_better" means B
    # decodes faster per token.
    faster, slower = (
        ("b_better", "a_better") if side == "b" else ("a_better", "b_better")
    )
    if tpot.verdict == faster:
        return SpeculativeFlag.SPEEDUP, side
    if tpot.verdict == slower:
        return SpeculativeFlag.ACCEPTANCE_WITH_SLOWDOWN, side
    if tpot.verdict == "no_difference_detected" and tpot.interval is not None:
        low, high = tpot.interval
        # A speedup of at least m for B is a ratio at or below 1 - m; for A
        # it is a ratio at or above 1 / (1 - m).
        ruled_out = (
            low > 1 - min_speedup if side == "b" else high < 1 / (1 - min_speedup)
        )
        if ruled_out:
            return SpeculativeFlag.ACCEPTANCE_WITHOUT_SPEEDUP, side
    return SpeculativeFlag.SPEEDUP_NOT_ESTABLISHED, side


def compare_speculative(
    cohort: Cohort,
    *,
    tpot: MetricResult,
    alpha: float,
    attributable: bool,
    min_speedup: float,
    interval: _Interval,
) -> SpeculativeResult:
    """Test acceptance on the cohort and combine it with the tpot verdict."""
    acceptance, notes = _test_acceptance(
        cohort, alpha=alpha, attributable=attributable, interval=interval
    )
    sides: dict[str, SideSpeculation] = {}
    for index, side in enumerate(("a", "b")):
        items = [item for unit in cohort.described for item in unit[index]]
        sides[side] = _describe_side(items, side.upper(), notes)

    if cohort.mode is CohortMode.NONE:
        notes.append(
            "no unit has a run with a usable decode time or usable draft "
            "counters on both sides, so neither test could run"
        )
    if cohort.mode is CohortMode.JOINT:
        left_out = sum(
            1
            for unit in cohort.described
            for runs in unit
            for item in runs
            if item.tpot is not None and item.counts is None
        )
        if left_out:
            notes.append(
                f"{left_out} run(s) with a usable decode time were left out "
                "because they carry no usable draft counters; both tests use "
                "the same runs"
            )
    if not cohort.has_acceptance:
        with_counts = [side for side in ("a", "b") if sides[side].counters_usable]
        if len(with_counts) == 1:
            only = with_counts[0].upper()
            notes.append(
                f"only {only} recorded usable draft counters, so acceptance "
                "cannot be compared; the tpot verdict says whether "
                f"{only} decodes faster per token"
            )
        elif with_counts:
            notes.append(
                "no unit has runs with both a usable decode time and usable "
                "draft counters on both sides, so only the decode time is tested"
                if cohort.mode is CohortMode.TPOT_ONLY
                else "no unit has runs with usable draft counters on both sides"
            )
    if any(
        item.acceptance_reason == "no_drafted_count" and _is_mlx(item.run)
        for unit in cohort.described
        for runs in unit
        for item in runs
    ):
        notes.append(
            "mlx-lm records accepted draft tokens but not how many it drafted, "
            "so its acceptance rate cannot be computed"
        )

    flag, flag_side = _flag(
        attributable=attributable,
        acceptance=acceptance,
        tpot=tpot,
        min_speedup=min_speedup,
    )
    return SpeculativeResult(
        mode=cohort.mode,
        min_speedup=min_speedup,
        sides=sides,
        tpot=tpot,
        acceptance=acceptance,
        flag=flag,
        flag_side=flag_side,
        notes=tuple(notes),
    )


# --- Text --------------------------------------------------------------------

_ACCEPTANCE_TEXT = {
    AcceptanceVerdict.A_HIGHER: "A accepts more",
    AcceptanceVerdict.B_HIGHER: "B accepts more",
    AcceptanceVerdict.NO_DIFFERENCE_DETECTED: "no difference detected",
    AcceptanceVerdict.UNSUPPORTED: "not measurable",
    AcceptanceVerdict.INCONCLUSIVE: "inconclusive (pre-check is not clean)",
}


def _flag_text(result: SpeculativeResult) -> str:
    side = (result.flag_side or "").upper()
    other = "A" if side == "B" else "B"
    share = f"{result.min_speedup:.0%}"
    return {
        SpeculativeFlag.INCONCLUSIVE: "inconclusive (pre-check is not clean)",
        SpeculativeFlag.ACCEPTANCE_UNKNOWN: "acceptance rates cannot be compared",
        SpeculativeFlag.NO_ACCEPTANCE_DIFFERENCE: "no acceptance difference detected",
        SpeculativeFlag.SPEEDUP: (
            f"{side} accepts more drafts and decodes faster per token"
        ),
        SpeculativeFlag.ACCEPTANCE_WITH_SLOWDOWN: (
            f"{side} accepts more drafts but decodes slower per token than {other}"
        ),
        SpeculativeFlag.ACCEPTANCE_WITHOUT_SPEEDUP: (
            f"{side} accepts more drafts, and the interval rules out a per-token "
            f"speedup of {share} or more"
        ),
        SpeculativeFlag.SPEEDUP_NOT_ESTABLISHED: (
            f"{side} accepts more drafts, but a per-token speedup of {share} is "
            "neither shown nor ruled out"
        ),
    }[result.flag]


def _number(value: float | None, spec: str = ".4g") -> str:
    return "n/a" if value is None else format(value, spec)


def format_speculative_lines(
    result: SpeculativeResult, *, tpot_lines: Sequence[str], confidence: float
) -> list[str]:
    lines = [
        f"Speculative decoding ({result.mode.value} cohort): {result.flag.value}",
        f"  {_flag_text(result)}",
    ]
    for side, item in result.sides.items():
        lines.append(
            f"  {side.upper()}: speculation on {item.speculation['on']}, off "
            f"{item.speculation['off']}, unknown {item.speculation['unknown']} of "
            f"{item.runs} run(s); acceptance rate {_number(item.pooled_acceptance_rate)} "
            f"over {item.counters_usable} run(s) with counters, accepted share of "
            f"output {_number(item.accepted_share)}; median time per output token "
            f"{_number(item.median_tpot_ms)} ms over {item.tpot_usable} run(s)"
        )
    lines.extend(tpot_lines)
    acceptance = result.acceptance
    lines.append(f"  acceptance_rate: {_ACCEPTANCE_TEXT[acceptance.verdict]}")
    if acceptance.estimate is not None:
        estimate = f"B minus A median {acceptance.estimate:+.4g}"
        if acceptance.interval is not None:
            estimate += (
                f", {confidence:.4g}% interval "
                f"[{acceptance.interval[0]:+.4g}, {acceptance.interval[1]:+.4g}]"
            )
        lines.append(f"    {estimate}")
    if acceptance.p_value is not None:
        lines.append(
            f"    sign test p = {significant(acceptance.p_value)} over "
            f"{acceptance.pairs_used} pairs (B higher {acceptance.b_higher_pairs}, "
            f"A higher {acceptance.a_higher_pairs}, tied {acceptance.tied_pairs})"
        )
    for note in result.notes:
        lines.append(f"  note: {note}")
    return lines
