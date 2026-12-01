"""Result types shared by ``compare-ab`` and its opt-in blocks.

They live apart from ``ab`` so the blocks (``speculative``, ``kv_cache``)
can name them without importing ``ab``, which imports the blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from ..verify_provider.stats import significant
from .report import TtftBasis


class Metric(StrEnum):
    PASS_RATE = "pass_rate"
    TOTAL_LATENCY = "total_latency"
    TTFT = "ttft"
    TPOT = "tpot"
    """Time per output token; only with ``--speculative``."""
    FIRST_TTFT = "first_ttft"
    """Time to first token on a unit's first run per side; ``--kv-cache``."""
    REPEAT_TTFT = "repeat_ttft"
    """Time to first token on a unit's later runs per side; ``--kv-cache``."""


class AbVerdict(StrEnum):
    A_BETTER = "a_better"
    B_BETTER = "b_better"
    NO_DIFFERENCE_DETECTED = "no_difference_detected"
    UNSUPPORTED = "unsupported"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class MetricResult:
    metric: Metric
    verdict: AbVerdict
    pairs_used: int
    a_better_pairs: int
    b_better_pairs: int
    tied_pairs: int
    p_value: float | None
    estimate: float | None
    estimate_kind: str
    interval: tuple[float, float] | None
    interval_kind: str | None
    runs_used: dict[str, int]
    runs_dropped_to_balance: dict[str, int]
    runs_not_usable: dict[str, int]
    basis: str | None
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric.value,
            "verdict": self.verdict.value,
            "pairs_used": self.pairs_used,
            "a_better_pairs": self.a_better_pairs,
            "b_better_pairs": self.b_better_pairs,
            "tied_pairs": self.tied_pairs,
            "p_value": None if self.p_value is None else significant(self.p_value),
            "estimate": None if self.estimate is None else significant(self.estimate),
            "estimate_kind": self.estimate_kind,
            "interval": (
                None
                if self.interval is None
                else [significant(self.interval[0]), significant(self.interval[1])]
            ),
            "interval_kind": self.interval_kind,
            "runs_used": dict(self.runs_used),
            "runs_dropped_to_balance": dict(self.runs_dropped_to_balance),
            "runs_not_usable": dict(self.runs_not_usable),
            "basis": self.basis,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class MetricSamples:
    """Balanced per-pair samples for one metric, before any statistic."""

    metric: Metric
    pairs: tuple[tuple[list[float], list[float]], ...]
    runs_used: dict[str, int]
    runs_dropped_to_balance: dict[str, int]
    runs_not_usable: dict[str, int]
    basis: str | None
    unsupported_reason: str | None


def ttft_basis(bases: set[TtftBasis]) -> tuple[str | None, str | None]:
    """The one basis a TTFT test may use, or why there is none."""
    if len(bases) > 1:
        return None, (
            "the runs measure time to first token in different ways (a local "
            "prefill on one, a client-observed stream offset on another), and "
            "those are different quantities"
        )
    if bases:
        return next(iter(bases)).value, None
    return None, None
