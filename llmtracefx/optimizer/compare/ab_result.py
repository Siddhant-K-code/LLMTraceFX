"""Result types shared by ``compare-ab`` and its opt-in blocks.

They live apart from ``ab`` so the blocks (``speculative``, ``kv_cache``)
can name them without importing ``ab``, which imports the blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from ..verify_provider.stats import significant


class Metric(StrEnum):
    PASS_RATE = "pass_rate"
    TOTAL_LATENCY = "total_latency"
    TTFT = "ttft"
    TPOT = "tpot"
    """Time per output token; only with ``--speculative``."""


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
