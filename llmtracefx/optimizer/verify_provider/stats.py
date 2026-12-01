"""Paired comparison of one candidate endpoint against the reference.

Every provider answers the same matrix rows, so each row yields a pair of
binary outcomes. The four cells of the paired table are::

                       reference ok   reference not ok
    candidate ok            e               f
    candidate not ok        g               h

and the difference of interest is ``(f - g) / n``, candidate minus
reference. Its interval is Newcombe's method 10 (Statistics in Medicine
17:2635-2650, 1998): Wilson score intervals for the two marginal
proportions, combined with a continuity-corrected correlation term. Method
10 is used rather than the plain Wilson combination (method 8) because
method 8 collapses to a zero-width interval when every pair agrees and
both concordant cells are filled, and a zero-width interval would read
as "equivalent" after a handful of rows. ``tests`` check every method 10
interval in Newcombe's Table III.

The verdict is a two one-sided tests (TOST) decision read off the
``1 - 2 * alpha`` interval against an absolute margin chosen before the
run. The interval is approximate, and with a handful of rows it alone
would call a difference more often than alpha, so ``degraded`` and
``exceeds_reference`` also need the exact sign test on the discordant
pairs to reject "no difference" at the same level. Nothing here proves a
provider serves a given model; it measures whether the candidate's
outcomes differ from the reference's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from statistics import NormalDist
from typing import Any

#: Largest projected sample size reported. Past this the answer is
#: "not with any affordable run", and a precise figure would mislead.
MAX_PROJECTED_PAIRS = 1_000_000

#: Discordant pairs up to which the sign test sums exact binomial
#: coefficients. Past it the tail is summed in floating point from its
#: largest term, which stays fast at ``MAX_PROJECTED_PAIRS``.
EXACT_SIGN_TEST_TRIALS = 1024


class Verdict(StrEnum):
    """What the paired interval says about one metric for one candidate."""

    EQUIVALENT_WITHIN_MARGIN = "equivalent_within_margin"
    DEGRADED = "degraded"
    EXCEEDS_REFERENCE = "exceeds_reference"
    INCONCLUSIVE = "inconclusive"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class PairedCounts:
    """The paired 2x2 table for one metric and one candidate."""

    both: int
    """``e``: both providers succeeded."""
    candidate_only: int
    """``f``: the candidate succeeded and the reference did not."""
    reference_only: int
    """``g``: the reference succeeded and the candidate did not."""
    neither: int
    """``h``: neither succeeded."""

    def __post_init__(self) -> None:
        for name in ("both", "candidate_only", "reference_only", "neither"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

    @classmethod
    def from_pairs(cls, pairs: list[tuple[bool, bool]]) -> PairedCounts:
        """Count ``(candidate, reference)`` outcome pairs."""
        both = candidate_only = reference_only = neither = 0
        for candidate, reference in pairs:
            if candidate and reference:
                both += 1
            elif candidate:
                candidate_only += 1
            elif reference:
                reference_only += 1
            else:
                neither += 1
        return cls(both, candidate_only, reference_only, neither)

    @property
    def n(self) -> int:
        return self.both + self.candidate_only + self.reference_only + self.neither

    @property
    def difference(self) -> float | None:
        """Candidate rate minus reference rate, or None with no pairs."""
        if self.n == 0:
            return None
        return (self.candidate_only - self.reference_only) / self.n

    def to_dict(self) -> dict[str, int]:
        return {
            "both": self.both,
            "candidate_only": self.candidate_only,
            "reference_only": self.reference_only,
            "neither": self.neither,
        }


def wilson_interval(successes: float, n: float, z: float) -> tuple[float, float]:
    """Wilson score interval for one proportion, without continuity correction.

    Counts may be fractional so that ``projected_pairs`` can scale a table.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    p = successes / n
    z2 = z * z
    centre = p + z2 / (2 * n)
    spread = z * math.sqrt(max(p * (1 - p) / n + z2 / (4 * n * n), 0.0))
    denominator = 1 + z2 / n
    return (
        max(0.0, (centre - spread) / denominator),
        min(1.0, (centre + spread) / denominator),
    )


def _paired_interval(
    e: float, f: float, g: float, h: float, z: float
) -> tuple[float, float]:
    n = e + f + g + h
    p_candidate = (e + f) / n
    p_reference = (e + g) / n
    l_candidate, u_candidate = wilson_interval(e + f, n, z)
    l_reference, u_reference = wilson_interval(e + g, n, z)

    denominator = (e + f) * (g + h) * (e + g) * (f + h)
    if denominator <= 0:
        phi = 0.0
    else:
        numerator = e * h - f * g
        if numerator > 0:
            numerator = max(numerator - n / 2, 0.0)
        phi = numerator / math.sqrt(denominator)

    dl_c = p_candidate - l_candidate
    du_c = u_candidate - p_candidate
    dl_r = p_reference - l_reference
    du_r = u_reference - p_reference
    below = math.sqrt(max(dl_c * dl_c - 2 * phi * dl_c * du_r + du_r * du_r, 0.0))
    above = math.sqrt(max(du_c * du_c - 2 * phi * du_c * dl_r + dl_r * dl_r, 0.0))
    difference = (f - g) / n
    return max(-1.0, difference - below), min(1.0, difference + above)


def paired_difference_interval(
    counts: PairedCounts, *, z: float
) -> tuple[float, float] | None:
    """Newcombe's method 10 interval for candidate minus reference."""
    if counts.n == 0:
        return None
    return _paired_interval(
        counts.both,
        counts.candidate_only,
        counts.reference_only,
        counts.neither,
        z,
    )


def projected_pairs(
    counts: PairedCounts, *, z: float, level: float, margin: float
) -> int | None:
    """Paired rows at which the verdict would no longer be inconclusive.

    The observed cell proportions are held fixed and the table is scaled
    up until the interval lies inside ``(-margin, +margin)`` or, when the
    observed difference is already beyond the margin, entirely past it
    with the sign test on the rounded discordant cells significant at
    ``level``. This is a projection, not a power calculation: a fresh
    sample will not reproduce the observed proportions exactly, so plan
    for more. None when the observed difference sits exactly on the
    margin, which no sample size decides, or when the answer would exceed
    ``MAX_PROJECTED_PAIRS``.
    """
    difference = counts.difference
    if difference is None or abs(difference) == margin:
        return None
    n = counts.n

    def decided(target: int) -> bool:
        scale = target / n
        interval = _paired_interval(
            counts.both * scale,
            counts.candidate_only * scale,
            counts.reference_only * scale,
            counts.neither * scale,
            z,
        )
        verdict = decide(interval, margin=margin)
        if verdict in _DIRECTIONAL:
            p_value = _sign_test(
                round(counts.candidate_only * scale),
                round(counts.reference_only * scale),
            )
            verdict = _confirmed(verdict, p_value, level)
        return verdict is not Verdict.INCONCLUSIVE

    if decided(n):
        return n
    if not decided(MAX_PROJECTED_PAIRS):
        return None
    low, high = n, MAX_PROJECTED_PAIRS
    while high - low > 1:
        middle = (low + high) // 2
        if decided(middle):
            high = middle
        else:
            low = middle
    return high


def sign_test_p_value(successes: int, trials: int) -> float:
    """Exact one-sided ``P(X >= successes)`` for ``X ~ Binomial(trials, 1/2)``.

    Applied to the discordant pairs of a paired table, this is the exact
    McNemar test: when nothing changed, each discordant pair is equally
    likely to fall either way, whatever the number of rows. Up to
    ``EXACT_SIGN_TEST_TRIALS`` the tail is an exact ratio of integers, so
    it ties with a dyadic alpha exactly; past it, it is accurate to about
    nine significant figures.
    """
    if trials < 0 or not 0 <= successes <= trials:
        raise ValueError("need 0 <= successes <= trials")
    if successes == 0:
        return 1.0
    if trials <= EXACT_SIGN_TEST_TRIALS:
        coefficient = math.comb(trials, successes)
        tail = 0
        for count in range(successes, trials + 1):
            tail += coefficient
            coefficient = coefficient * (trials - count) // (count + 1)
        return tail / (1 << trials)
    if 2 * successes <= trials:
        # By symmetry, the complement is an upper tail past the mode.
        return 1.0 - _upper_tail(trials - successes + 1, trials)
    return _upper_tail(successes, trials)


def _upper_tail(successes: int, trials: int) -> float:
    """``P(X >= successes)`` for ``successes`` past the mode of ``X``."""
    term = math.exp(
        math.lgamma(trials + 1)
        - math.lgamma(successes + 1)
        - math.lgamma(trials - successes + 1)
        - trials * math.log(2)
    )
    total = 0.0
    count = successes
    # Past the mode each term is smaller than the last, so stop once one
    # no longer changes the sum.
    while term > total * 1e-17:
        total += term
        term *= (trials - count) / (count + 1)
        count += 1
    return min(total, 1.0)


def two_sided_sign_test(b_wins: int, a_wins: int) -> float:
    """Exact two-sided sign test on the units that moved."""
    trials = a_wins + b_wins
    if trials == 0:
        return 1.0
    return min(1.0, 2 * sign_test_p_value(max(a_wins, b_wins), trials))


def _sign_test(candidate_only: int, reference_only: int) -> float:
    """One-sided sign test toward whichever discordant cell is larger."""
    return sign_test_p_value(
        max(candidate_only, reference_only), candidate_only + reference_only
    )


_DIRECTIONAL = frozenset({Verdict.DEGRADED, Verdict.EXCEEDS_REFERENCE})


def _confirmed(verdict: Verdict, p_value: float, level: float) -> Verdict:
    """Keep a directional verdict only when the sign test agrees at ``level``.

    A directional interval contains the observed difference, so it points
    the same way as the larger discordant cell the sign test is run on.
    """
    if verdict in _DIRECTIONAL and p_value > level:
        return Verdict.INCONCLUSIVE
    return verdict


def decide(interval: tuple[float, float] | None, *, margin: float) -> Verdict:
    """Read a TOST verdict off a ``1 - 2 * alpha`` interval."""
    if interval is None:
        return Verdict.UNSUPPORTED
    lower, upper = interval
    if -margin < lower and upper < margin:
        return Verdict.EQUIVALENT_WITHIN_MARGIN
    if upper < -margin:
        return Verdict.DEGRADED
    if lower > margin:
        return Verdict.EXCEEDS_REFERENCE
    return Verdict.INCONCLUSIVE


@dataclass(frozen=True)
class Comparison:
    """One metric for one candidate, against the reference."""

    counts: PairedCounts
    interval: tuple[float, float] | None
    confidence: float
    margin: float
    sign_test_p_value: float
    """One-sided, toward the larger discordant cell; 1.0 with none."""
    verdict: Verdict
    projected_pairs: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pairs": self.counts.n,
            "counts": self.counts.to_dict(),
            "difference": _rounded(self.counts.difference),
            "interval": (
                None
                if self.interval is None
                else [_rounded(self.interval[0]), _rounded(self.interval[1])]
            ),
            "confidence": self.confidence,
            "margin": self.margin,
            "sign_test_p_value": significant(self.sign_test_p_value),
            "verdict": self.verdict.value,
            "projected_pairs": self.projected_pairs,
        }


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def significant(value: float) -> float:
    """Six significant figures, so a small p-value never prints as 0."""
    return float(f"{value:.6g}")


def compare(
    counts: PairedCounts, *, alpha: float, margin: float, comparisons: int = 1
) -> Comparison:
    """Compare one candidate with the reference on one metric.

    ``alpha`` is the family-wise error rate across ``comparisons``
    candidates (Bonferroni), and the interval is the matching two-sided
    ``1 - 2 * alpha / comparisons`` interval that TOST reads. A
    directional verdict also needs the exact sign test to reject "no
    difference" at ``alpha / comparisons``, so for a candidate that
    behaves like the reference each direction is called with probability
    at most ``alpha / comparisons``, at any number of rows.
    """
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must be between 0 and 0.5")
    if not 0 < margin < 1:
        raise ValueError("margin must be between 0 and 1")
    if comparisons < 1:
        raise ValueError("comparisons must be at least 1")
    per_comparison = alpha / comparisons
    z = NormalDist().inv_cdf(1 - per_comparison)
    interval = paired_difference_interval(counts, z=z)
    p_value = _sign_test(counts.candidate_only, counts.reference_only)
    verdict = _confirmed(decide(interval, margin=margin), p_value, per_comparison)
    return Comparison(
        counts=counts,
        interval=interval,
        confidence=round(1 - 2 * per_comparison, 6),
        margin=margin,
        sign_test_p_value=p_value,
        verdict=verdict,
        projected_pairs=(
            projected_pairs(counts, z=z, level=per_comparison, margin=margin)
            if verdict is Verdict.INCONCLUSIVE
            else None
        ),
    )
