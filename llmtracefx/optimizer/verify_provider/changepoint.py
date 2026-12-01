"""Look for a lasting change in each provider across a history of runs, offline.

``drift`` compares this run with one baseline. ``changepoint`` reads every
earlier run of the same providers file and matrix, puts the runs in time
order with this run last, and asks whether a provider's pass count changed
at some point in that sequence.

The statistic is the standardised CUSUM change-point statistic on each
run's pass count. It is calibrated by permuting the order of the runs: if a
provider did not change, its runs are exchangeable, so every order of them
was as likely as the one observed. Nothing is assumed about the rows inside
a run, so a bad day that fails many rows at once is noise here, not a
change. The p-value counts every distinct order when that is cheap, and is
otherwise estimated from random orders drawn with a fresh seed that the
report records. Alpha is split across providers, and only ``pass`` decides.

A run whose rows are missing, untrusted or ungraded for a provider is left
out of that provider's sequence and listed. If this run is such a run, the
provider is ``incomplete``, as it is when two runs' requests overlap in time
or an earlier run is not older than this one: a copied or resumed run would
count the same answers twice.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from fractions import Fraction
from pathlib import Path
from typing import Any

from ..collectors._shared import atomic_write_text
from ..workloads.matrix import MatrixManifest
from ..workloads.verify import RowSelection
from .config import VerifyProviderConfig
from .drift import _SERVING, Alarm, _gaps, _rate
from .report import (
    DEFAULT_ALPHA,
    METRIC_DESCRIPTIONS,
    PRIMARY_METRIC,
    ProviderEvidence,
    RowState,
    _most_common,
    _printable,
    collect_evidence,
)
from .stats import significant

CHANGEPOINT_SCHEMA_VERSION = "1"
CHANGEPOINT_KIND = "llmtracefx.verify_provider_changepoint"
CHANGEPOINT_NAME = "changepoint_report.json"

#: Up to this many partial orders, the p-value counts every distinct order.
EXACT_STATE_LIMIT = 1 << 17
#: The fewest random orders drawn when there are more.
MONTE_CARLO_DRAWS = 9_999

CHANGEPOINT_CAVEAT = (
    "changepoint asks whether each provider's pass count changed at some "
    "point across these runs, on these rows only. It assumes every order of "
    "the runs was as likely as the observed one when nothing changed; a slow "
    "trend breaks that too, and no_change_detected does not rule out a change "
    "too small or too recent to show."
)


class ChangeVerdict(StrEnum):
    CHANGED_DOWN = "changed_down"
    CHANGED_UP = "changed_up"
    NO_CHANGE_DETECTED = "no_change_detected"
    TOO_FEW_RUNS = "too_few_runs"
    """No order of this many runs could reach the level."""
    INCOMPLETE = "incomplete"
    """This run has gaps, or runs overlap in time or are out of order."""
    UNSUPPORTED = "unsupported"


class ChangepointError(Exception):
    """The history of runs cannot be read."""


def raised_by(alarm: Alarm, verdict: ChangeVerdict) -> bool:
    if verdict is ChangeVerdict.CHANGED_DOWN:
        return True
    return alarm is Alarm.ANY and verdict is ChangeVerdict.CHANGED_UP


# --- The test ------------------------------------------------------------------


@dataclass(frozen=True)
class Split:
    """Where the CUSUM statistic splits a sequence of counts.

    ``at`` counts come before the split. ``difference`` is ``T * S - at *
    total`` for the sum ``S`` of those counts, positive when they are the
    larger. The statistic is ``difference ** 2 / (at * (T - at))``, kept as
    two integers so that equal statistics compare equal.
    """

    at: int
    difference: int
    numerator: int
    denominator: int

    def reached_by(self, difference: int, at: int, size: int) -> bool:
        return difference * difference * self.denominator >= self.numerator * at * (
            size - at
        )


def best_split(counts: Sequence[int]) -> Split:
    """The first split with the largest statistic; ``at`` is 0 when none differs."""
    size, total, running = len(counts), sum(counts), 0
    best = Split(at=0, difference=0, numerator=0, denominator=1)
    for at in range(1, size):
        running += counts[at - 1]
        difference = size * running - at * total
        denominator = at * (size - at)
        if difference * difference * best.denominator > best.numerator * denominator:
            best = Split(at, difference, difference * difference, denominator)
    return best


def _reaches(order: Sequence[int], best: Split, total: int) -> bool:
    size, running = len(order), 0
    for at in range(1, size):
        running += order[at - 1]
        if best.reached_by(size * running - at * total, at, size):
            return True
    return False


def exact_states(counts: Sequence[int]) -> int:
    """How many partial orders ``exact_p_value`` walks through, at most."""
    return math.prod(times + 1 for times in Counter(counts).values())


def exact_p_value(counts: Sequence[int]) -> Fraction:
    """The share of distinct orders of ``counts`` whose statistic reaches theirs.

    Every distinct order is equally likely when the runs are exchangeable.
    The count walks through the multisets of values a prefix can hold,
    tracking how many orders of each prefix have not yet reached the
    observed statistic.
    """
    best = best_split(counts)
    if best.numerator == 0:
        return Fraction(1)
    size, total = len(counts), sum(counts)
    tally = Counter(counts)
    values = sorted(tally)
    limits = tuple(tally[value] for value in values)
    orders = math.factorial(size)
    for times in limits:
        orders //= math.factorial(times)
    layer: dict[tuple[int, ...], tuple[int, int]] = {(0,) * len(values): (1, 0)}
    for at in range(1, size):
        following: dict[tuple[int, ...], tuple[int, int]] = {}
        for used, (ways, running) in layer.items():
            for index, value in enumerate(values):
                if used[index] == limits[index]:
                    continue
                partial = running + value
                if best.reached_by(size * partial - at * total, at, size):
                    continue
                key = used[:index] + (used[index] + 1,) + used[index + 1 :]
                earlier = following.get(key)
                following[key] = (ways + (earlier[0] if earlier else 0), partial)
        layer = following
    # Each prefix one short of the end has a single way to finish.
    below = sum(ways for ways, _ in layer.values())
    return Fraction(orders - below, orders)


def monte_carlo_p_value(
    counts: Sequence[int], *, draws: int, rng: random.Random
) -> Fraction:
    """``(1 + hits) / (draws + 1)`` over uniformly random orders.

    Valid at any number of draws when the draws are independent of the
    data, which a fresh seed per check makes them (Phipson and Smyth, 2010).
    """
    best = best_split(counts)
    if best.numerator == 0:
        return Fraction(1)
    total, order, hits = sum(counts), list(counts), 0
    for _ in range(draws):
        rng.shuffle(order)
        hits += _reaches(order, best, total)
    return Fraction(1 + hits, draws + 1)


def smallest_p_value(runs: int) -> Fraction:
    """No order of ``runs`` counts has a smaller exact p-value than this.

    Say the observed statistic is reached at a split after ``at`` runs.
    Every order that puts those same runs first reaches it, and so does
    every order that puts the other runs first. Each happens in one of
    ``C(runs, at)`` random orders, the two never together, and ``C(runs,
    at)`` is at most ``C(runs, runs // 2)``.
    """
    return Fraction(2, math.comb(runs, runs // 2)) if runs >= 2 else Fraction(1)


def runs_needed(level: float) -> int:
    """The fewest runs at which some order could reach ``level``."""
    runs = 2
    while smallest_p_value(runs) > Fraction(level):
        runs += 1
    return runs


@dataclass(frozen=True)
class ChangeTest:
    verdict: ChangeVerdict
    p_value: Fraction | None
    method: str | None
    draws: int | None
    split: Split | None


def detect_change(
    counts: Sequence[int], *, level: float, rng: random.Random
) -> ChangeTest:
    """Decide whether the counts changed, at ``level``, in either direction."""
    if smallest_p_value(len(counts)) > Fraction(level):
        return ChangeTest(ChangeVerdict.TOO_FEW_RUNS, None, None, None, None)
    if exact_states(counts) <= EXACT_STATE_LIMIT:
        p_value, method, draws = exact_p_value(counts), "exact", None
    else:
        # Enough draws that a p-value well below the level can show.
        draws = max(MONTE_CARLO_DRAWS, math.ceil(100 / level))
        p_value = monte_carlo_p_value(counts, draws=draws, rng=rng)
        method = "monte_carlo"
    split = best_split(counts)
    if p_value > Fraction(level):
        verdict = ChangeVerdict.NO_CHANGE_DETECTED
    elif split.difference > 0:
        verdict = ChangeVerdict.CHANGED_DOWN
    else:
        verdict = ChangeVerdict.CHANGED_UP
    return ChangeTest(verdict, p_value, method, draws, split)


# --- Runs ----------------------------------------------------------------------


def find_history(
    history_dir: Path, *, output_dir: Path
) -> tuple[tuple[str, Path], ...]:
    """Each subdirectory of ``history_dir``, by name: one earlier run each."""
    if not history_dir.is_dir():
        raise ChangepointError("--history-dir is not a directory")
    current = output_dir.resolve() if output_dir.exists() else None
    runs: list[tuple[str, Path]] = []
    for path in sorted(history_dir.iterdir(), key=lambda item: item.name):
        if path.name.startswith(".") or not path.is_dir():
            continue
        name = _printable(path.name)
        if current is not None and path.resolve() == current:
            raise ChangepointError(
                f"--output-dir is also the run {name} in --history-dir"
            )
        if not (path / "providers").is_dir():
            raise ChangepointError(
                f"{name} in --history-dir has no providers/ directory; each "
                "subdirectory must be the --output-dir of one earlier run"
            )
        runs.append((path.name, path))
    return tuple(runs)


@dataclass(frozen=True)
class _Run:
    name: str | None
    """The run's directory name in the history, or None for this run."""
    evidence: ProviderEvidence

    @property
    def title(self) -> str:
        return _title(self.name)


def _span(evidence: ProviderEvidence) -> tuple[datetime, datetime] | None:
    """From the first request's start to the last request's end."""
    starts, ends = [], []
    for row in evidence.rows.values():
        if row.collected_at is None or row.finished_at is None:
            return None
        starts.append(row.collected_at)
        ends.append(row.finished_at)
    return (min(starts), max(ends)) if starts else None


def _gap_text(gaps: Mapping[str, int]) -> str:
    return ", ".join(f"{count} {state}" for state, count in gaps.items())


def _series_entry(run: _Run, span: tuple[datetime, datetime]) -> dict[str, Any]:
    summary = run.evidence.summary(role="current" if run.name is None else "earlier")
    rows = len(run.evidence.rows)
    passed = sum(1 for row in run.evidence.rows.values() if row.metrics[PRIMARY_METRIC])
    return {
        "run": run.name,
        "current": run.name is None,
        "first_request_at": span[0].isoformat(),
        "last_finished_at": span[1].isoformat(),
        "rows": rows,
        "passed": passed,
        "rate": _rate(passed, rows),
        "metrics": {
            metric: values["rate"] for metric, values in summary["metrics"].items()
        },
        "serving": {key: summary[key] for key, _ in _SERVING},
    }


def assess_provider(
    runs: Sequence[_Run], *, level: float, rng: random.Random
) -> dict[str, Any]:
    """Test one provider's runs; the last of ``runs`` is this run."""
    current = runs[-1]
    problems: list[str] = []
    skipped: list[dict[str, Any]] = []
    entered: list[tuple[_Run, tuple[datetime, datetime]]] = []
    for run in runs:
        gaps = _gaps(run.evidence)
        span = _span(run.evidence)
        if gaps:
            reason = _gap_text(gaps)
        elif not run.evidence.rows:
            reason = "no supported rows"
        elif span is None:
            reason = "a row has no readable request time"
        else:
            entered.append((run, span))
            continue
        if run is current:
            problems.append(f"this run: {reason}")
        else:
            skipped.append({"run": run.name, "reason": reason})

    entered.sort(key=lambda item: item[1][0])
    for (earlier, before), (later, after) in zip(entered, entered[1:], strict=False):
        if after[0] <= before[1]:
            problems.append(
                f"{earlier.title} and {later.title} overlap in time; each run "
                "must finish before the next starts, so a copied or resumed run "
                "is not counted twice"
            )
    if not problems and entered and entered[-1][0] is not current:
        problems.append(
            f"{entered[-1][0].title} is not older than this run; this run "
            "must be the newest"
        )

    series = [_series_entry(run, span) for run, span in entered]
    supported = sum(
        1
        for state in current.evidence.states.values()
        if state is not RowState.UNSUPPORTED
    )
    result: dict[str, Any] = {
        "label": current.evidence.spec.label,
        "problems": problems,
        "skipped": skipped,
        "runs": len(series),
        "p_value": None,
        "method": None,
        "draws": None,
        "change": None,
        "series": series,
    }
    if not supported:
        return {"verdict": ChangeVerdict.UNSUPPORTED.value, **result}
    if problems:
        return {"verdict": ChangeVerdict.INCOMPLETE.value, **result}
    test = detect_change([entry["passed"] for entry in series], level=level, rng=rng)
    result.update(
        p_value=None if test.p_value is None else significant(float(test.p_value)),
        method=test.method,
        draws=test.draws,
    )
    if test.split is not None and test.verdict in (
        ChangeVerdict.CHANGED_DOWN,
        ChangeVerdict.CHANGED_UP,
    ):
        first, last = series[: test.split.at], series[test.split.at :]
        result["change"] = {
            "last_run_before": first[-1]["run"],
            "first_run_after": last[0]["run"],
            "runs_before": len(first),
            "runs_after": len(last),
            "rate_before": _pooled_rate(first),
            "rate_after": _pooled_rate(last),
        }
    return {"verdict": test.verdict.value, **result}


def _pooled_rate(series: Sequence[Mapping[str, Any]]) -> float | None:
    return _rate(
        sum(entry["passed"] for entry in series), sum(entry["rows"] for entry in series)
    )


def new_seed() -> int:
    """A seed drawn from the operating system, recorded so a report can be rerun."""
    return random.SystemRandom().randrange(1 << 53)


def build_changepoint_report(
    config: VerifyProviderConfig,
    manifest: MatrixManifest,
    *,
    manifest_dir: Path,
    matrix_path: Path,
    output_dir: Path,
    history: Sequence[tuple[str, Path]],
    selection: RowSelection,
    alpha: float = DEFAULT_ALPHA,
    alarm: Alarm = Alarm.ANY,
    seed: int | None = None,
) -> dict[str, Any]:
    """Test every provider across ``history`` and this run in ``output_dir``."""
    common: dict[str, Any] = {
        "manifest_dir": manifest_dir,
        "matrix_path": matrix_path,
        "selection": selection,
    }
    collected = [
        (name, collect_evidence(config, manifest, output_dir=path, **common))
        for name, path in history
    ]
    current = collect_evidence(config, manifest, output_dir=output_dir, **common)
    seed = new_seed() if seed is None else seed
    level = alpha / len(config.providers)
    providers = [
        assess_provider(
            [
                *(_Run(name, evidence[index]) for name, evidence in collected),
                _Run(None, now),
            ],
            level=level,
            rng=random.Random(f"{seed}:{now.spec.label}"),
        )
        for index, now in enumerate(current)
    ]
    return {
        "schema_version": CHANGEPOINT_SCHEMA_VERSION,
        "kind": CHANGEPOINT_KIND,
        "caveat": CHANGEPOINT_CAVEAT,
        "model_id": manifest.model_id,
        "rows_selected": len(current[0].states),
        "sampling": config.sampling.to_dict(),
        "earlier_runs": [name for name, _ in history],
        "alpha": alpha,
        "level": level,
        "alarm": alarm.value,
        "correction": "alpha split across providers (Bonferroni), two-sided",
        "method": (
            "standardised CUSUM statistic on each run's pass count, p-value "
            "over orders of the runs"
        ),
        "seed": seed,
        "runs_needed": runs_needed(level),
        "primary_metric": PRIMARY_METRIC,
        "metric_definitions": dict(METRIC_DESCRIPTIONS),
        "providers": providers,
        "changed": [
            item["label"]
            for item in providers
            if raised_by(alarm, ChangeVerdict(item["verdict"]))
        ],
        "incomplete": [
            item["label"]
            for item in providers
            if item["verdict"] == ChangeVerdict.INCOMPLETE.value
        ],
    }


def write_changepoint_report(report: Mapping[str, Any], output_dir: Path) -> Path:
    path = output_dir / CHANGEPOINT_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path


# --- Text ----------------------------------------------------------------------


def _title(name: str | None) -> str:
    return "this run" if name is None else f"run {_printable(name)}"


def _rate_text(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _when(text: str) -> str:
    return datetime.fromisoformat(text).astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def _verdict_line(provider: Mapping[str, Any], report: Mapping[str, Any]) -> str:
    verdict = provider["verdict"]
    head = f"  {provider['label']}: {verdict}, {provider['runs']} run(s)"
    if verdict == ChangeVerdict.TOO_FEW_RUNS.value:
        return f"{head}; a change needs at least {report['runs_needed']}"
    if provider["p_value"] is None:
        return head
    method = (
        "every order counted"
        if provider["method"] == "exact"
        else f"{provider['draws']} random orders"
    )
    return f"{head}, p={provider['p_value']:.4g} ({method})"


def _serving_changes(series: Sequence[Mapping[str, Any]]) -> list[str]:
    lines: list[str] = []
    for key, title in _SERVING:
        steps = [
            f"{_title(entry['run'])}: {_most_common(entry['serving'][key]) or 'no rows'}"
            for previous, entry in zip(series, series[1:], strict=False)
            if entry["serving"][key] != previous["serving"][key]
        ]
        if steps:
            first = series[0]
            lines.append(
                f"    {title}: {_title(first['run'])}: "
                f"{_most_common(first['serving'][key]) or 'no rows'}; then "
                + "; ".join(steps)
            )
    return lines


def render_changepoint_text(report: Mapping[str, Any]) -> str:
    alarm = (
        "changed_down or changed_up"
        if report["alarm"] == Alarm.ANY.value
        else "changed_down"
    )
    lines = [
        f"verify-provider changepoint: {report['rows_selected']} row(s), this run "
        f"and {len(report['earlier_runs'])} earlier run(s), alpha "
        f"{report['alpha']} ({report['correction']}: {report['level']:.4g} per "
        "provider)",
    ]
    for provider in report["providers"]:
        lines.extend(["", _verdict_line(provider, report)])
        lines.extend(f"    {problem}" for problem in provider["problems"])
        change = provider["change"]
        if change is not None:
            lines.append(
                f"    the change falls between {_title(change['last_run_before'])} "
                f"and {_title(change['first_run_after'])}: "
                f"{_rate_text(change['rate_before'])} over "
                f"{change['runs_before']} run(s), then "
                f"{_rate_text(change['rate_after'])} over "
                f"{change['runs_after']} run(s)"
            )
        for entry in provider["series"]:
            lines.append(
                f"    {_title(entry['run']):<20} {_when(entry['first_request_at'])}  "
                f"{entry['passed']}/{entry['rows']} passed "
                f"({_rate_text(entry['rate'])})"
            )
        lines.extend(_serving_changes(provider["series"]))
        lines.extend(
            f"    left out {_title(item['run'])}: {item['reason']}"
            for item in provider["skipped"]
        )
    lines.extend(
        [
            "",
            f"  Only {PRIMARY_METRIC} decides, and {alarm} exits 2. Random "
            f"orders, if any, used seed {report['seed']}. {report['caveat']}",
        ]
    )
    return "\n".join(lines)
