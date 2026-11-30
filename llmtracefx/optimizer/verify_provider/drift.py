"""Compare a fresh verification run with a pinned baseline run, offline.

Each provider is compared with itself: the same rows, sent by the same
providers file, answered in the baseline run and again in this one. Rows
pair by run id, so the paired machinery of ``report`` applies unchanged,
with this run as the candidate and the baseline as the reference.

A change is called only when two tests agree. The Newcombe interval must
lie beyond the margin, so the change is large enough to matter, and the
exact sign test on the discordant rows must reject "nothing changed" at
the same level. The sign test is exact at any number of rows, which the
interval is not: with a handful of rows the interval alone raises false
alarms more often than alpha. Alpha is split across both directions and
every provider, so a check of providers that did not change raises an
alarm with probability at most alpha. Only ``pass`` decides; the other
metrics are reported for diagnosis and never raise an alarm.

A provider whose rows are missing or untrusted in either run, or whose
rows in this run are not newer than the baseline's, is ``incomplete``:
evidence that could not be checked is never read as no change.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from ..collectors._shared import atomic_write_text
from ..workloads.matrix import MatrixManifest
from ..workloads.verify import RowSelection
from .config import VerifyProviderConfig
from .report import (
    _SERVING_TALLIES,
    DEFAULT_ALPHA,
    DEFAULT_MARGIN,
    METRIC_DESCRIPTIONS,
    METRICS,
    PRIMARY_METRIC,
    ProviderEvidence,
    RowState,
    _most_common,
    _percent,
    collect_evidence,
    paired_counts,
)
from .stats import Comparison, PairedCounts, Verdict, compare, sign_test_p_value

DRIFT_SCHEMA_VERSION = "1"
DRIFT_KIND = "llmtracefx.verify_provider_drift"
DRIFT_NAME = "drift_report.json"

DRIFT_CAVEAT = (
    "Drift compares each provider's answers in this run with its own answers "
    "in the baseline run, on these rows only. It detects a change in pass "
    "rate beyond the margin; it does not say what changed, and within_margin "
    "does not rule out changes that cancel out."
)

#: Summary tallies compared between the runs, and how the text names them.
_SERVING: tuple[tuple[str, str], ...] = (
    ("response_models", "response model"),
    *_SERVING_TALLIES,
)


class DriftVerdict(StrEnum):
    DRIFTED_DOWN = "drifted_down"
    DRIFTED_UP = "drifted_up"
    WITHIN_MARGIN = "within_margin"
    INCONCLUSIVE = "inconclusive"
    INCOMPLETE = "incomplete"
    """Rows were missing, untrusted or stale in either run."""
    UNSUPPORTED = "unsupported"


class Alarm(StrEnum):
    """Which changes make ``drift`` exit 2."""

    ANY = "any"
    DOWN = "down"

    def raised_by(self, verdict: DriftVerdict) -> bool:
        if verdict is DriftVerdict.DRIFTED_DOWN:
            return True
        return self is Alarm.ANY and verdict is DriftVerdict.DRIFTED_UP


@dataclass(frozen=True)
class MetricDrift:
    """One metric for one provider, this run against its baseline."""

    comparison: Comparison
    sign_test_p_value: float
    verdict: DriftVerdict

    def to_dict(self) -> dict[str, Any]:
        result = self.comparison
        counts = result.counts
        return {
            "pairs": counts.n,
            "baseline_rate": _rate(counts.both + counts.reference_only, counts.n),
            "current_rate": _rate(counts.both + counts.candidate_only, counts.n),
            "newly_failing": counts.reference_only,
            "newly_passing": counts.candidate_only,
            "difference": _rounded(counts.difference),
            "interval": (
                None
                if result.interval is None
                else [_rounded(result.interval[0]), _rounded(result.interval[1])]
            ),
            "confidence": result.confidence,
            "margin": result.margin,
            "sign_test_p_value": _rounded(self.sign_test_p_value),
            "verdict": self.verdict.value,
            "projected_pairs": result.projected_pairs,
        }


def _rate(successes: int, n: int) -> float | None:
    return None if n == 0 else round(successes / n, 6)


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def drift_comparison(
    counts: PairedCounts, *, alpha: float, margin: float, providers: int
) -> MetricDrift:
    """Call a change in one metric, this run as candidate, baseline as reference.

    ``alpha`` bounds the chance of any false alarm across ``providers``
    providers and both directions, so each direction of each provider
    gets ``alpha / (2 * providers)``.
    """
    per_direction = alpha / (2 * providers)
    comparison = compare(counts, alpha=alpha / 2, margin=margin, comparisons=providers)
    discordant = counts.candidate_only + counts.reference_only
    if counts.reference_only > counts.candidate_only:
        p_value = sign_test_p_value(counts.reference_only, discordant)
    else:
        p_value = sign_test_p_value(counts.candidate_only, discordant)
    confirmed = p_value <= per_direction
    verdict = {
        Verdict.EQUIVALENT_WITHIN_MARGIN: DriftVerdict.WITHIN_MARGIN,
        Verdict.DEGRADED: (
            DriftVerdict.DRIFTED_DOWN if confirmed else DriftVerdict.INCONCLUSIVE
        ),
        Verdict.EXCEEDS_REFERENCE: (
            DriftVerdict.DRIFTED_UP if confirmed else DriftVerdict.INCONCLUSIVE
        ),
        Verdict.INCONCLUSIVE: DriftVerdict.INCONCLUSIVE,
        Verdict.UNSUPPORTED: DriftVerdict.UNSUPPORTED,
    }[comparison.verdict]
    return MetricDrift(comparison, p_value, verdict)


def _gaps(evidence: ProviderEvidence) -> dict[str, int]:
    counts = Counter(state for state in evidence.states.values())
    gaps = {
        state.value: counts[state]
        for state in (RowState.MISSING, RowState.UNTRUSTED)
        if counts[state]
    }
    # A trusted row the grader could not grade has no pass value to pair.
    ungraded = sum(
        1 for row in evidence.rows.values() if row.metrics[PRIMARY_METRIC] is None
    )
    if ungraded:
        gaps["ungraded"] = ungraded
    return gaps


def _not_after_baseline(current: ProviderEvidence, baseline: ProviderEvidence) -> int:
    """Rows of this run collected no later than the baseline's last row.

    A fresh run starts after the baseline ends. Rows that do not were
    resumed from the baseline's artifacts or come from an older run, and
    pairing them with the baseline would compare a run with itself.
    """
    times = [row.collected_at for row in baseline.rows.values() if row.collected_at]
    if not times:
        return 0
    last = max(times)
    return sum(
        1
        for row in current.rows.values()
        if row.collected_at is not None and row.collected_at <= last
    )


def _problems(current: ProviderEvidence, baseline: ProviderEvidence) -> list[str]:
    problems = [
        f"{side}: " + ", ".join(f"{count} {state}" for state, count in gaps.items())
        for side, gaps in (("baseline", _gaps(baseline)), ("this run", _gaps(current)))
        if gaps
    ]
    stale = _not_after_baseline(current, baseline)
    if stale:
        problems.append(
            f"this run: {stale} row(s) collected no later than the baseline's "
            "last row; drift needs a fresh run made after the baseline"
        )
    return problems


def _serving(
    current: Mapping[str, Any], baseline: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    return {
        key: {
            "baseline": baseline[key],
            "current": current[key],
            "changed": baseline[key] != current[key],
        }
        for key, _ in _SERVING
    }


def build_drift_report(
    config: VerifyProviderConfig,
    manifest: MatrixManifest,
    *,
    manifest_dir: Path,
    matrix_path: Path,
    baseline_dir: Path,
    output_dir: Path,
    selection: RowSelection,
    alpha: float = DEFAULT_ALPHA,
    margin: float = DEFAULT_MARGIN,
    alarm: Alarm = Alarm.ANY,
) -> dict[str, Any]:
    """Compare every provider in ``output_dir`` with itself in ``baseline_dir``."""
    common: dict[str, Any] = {
        "manifest_dir": manifest_dir,
        "matrix_path": matrix_path,
        "selection": selection,
    }
    baseline = collect_evidence(config, manifest, output_dir=baseline_dir, **common)
    current = collect_evidence(config, manifest, output_dir=output_dir, **common)
    family = len(config.providers)
    providers: list[dict[str, Any]] = []
    for now, before in zip(current, baseline, strict=True):
        metrics = {
            metric: drift_comparison(
                paired_counts(now, before, metric),
                alpha=alpha,
                margin=margin,
                providers=family,
            )
            for metric in METRICS
        }
        problems = _problems(now, before)
        verdict = (
            DriftVerdict.INCOMPLETE if problems else metrics[PRIMARY_METRIC].verdict
        )
        now_summary = now.summary(role="current")
        before_summary = before.summary(role="baseline")
        providers.append(
            {
                "label": now.spec.label,
                "verdict": verdict.value,
                "problems": problems,
                "rows": {
                    "baseline": before_summary["rows"],
                    "current": now_summary["rows"],
                },
                "metrics": {
                    metric: result.to_dict()
                    for metric, result in metrics.items()
                    if result.comparison.counts.n
                },
                "serving": _serving(now_summary, before_summary),
            }
        )
    return {
        "schema_version": DRIFT_SCHEMA_VERSION,
        "kind": DRIFT_KIND,
        "caveat": DRIFT_CAVEAT,
        "model_id": manifest.model_id,
        "rows_selected": len(next(iter(current)).states),
        "sampling": config.sampling.to_dict(),
        "alpha": alpha,
        "margin": margin,
        "alarm": alarm.value,
        "correction": (
            "alpha split across both directions and every provider "
            "(Bonferroni); a change needs the exact sign test to agree"
        ),
        "primary_metric": PRIMARY_METRIC,
        "metric_definitions": dict(METRIC_DESCRIPTIONS),
        "providers": providers,
        "drifted": [
            item["label"]
            for item in providers
            if alarm.raised_by(DriftVerdict(item["verdict"]))
        ],
        "incomplete": [
            item["label"]
            for item in providers
            if item["verdict"] == DriftVerdict.INCOMPLETE.value
        ],
    }


def write_drift_report(report: Mapping[str, Any], output_dir: Path) -> Path:
    path = output_dir / DRIFT_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path


def _rate_text(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _metric_line(metric: str, result: Mapping[str, Any]) -> str:
    interval = result["interval"]
    interval_text = (
        "no interval"
        if interval is None
        else f"[{_percent(interval[0])}, {_percent(interval[1])}]"
    )
    note = (
        f"; about {result['projected_pairs']} pairs would decide it"
        if result["projected_pairs"]
        else ""
    )
    marker = "*" if metric == PRIMARY_METRIC else " "
    return (
        f"   {marker}{metric:<24} {_rate_text(result['baseline_rate'])} -> "
        f"{_rate_text(result['current_rate'])}, {_percent(result['difference'])} "
        f"over {result['pairs']} pairs, {result['confidence'] * 100:.1f}% "
        f"{interval_text}, {result['newly_failing']} newly failing, "
        f"{result['newly_passing']} newly passing, sign test "
        f"p={result['sign_test_p_value']:.4g}: {result['verdict']}{note}"
    )


def _serving_lines(providers: Any) -> list[str]:
    lines: list[str] = []
    for provider in providers:
        for key, title in _SERVING:
            tallies = provider["serving"][key]
            if tallies["changed"]:
                lines.append(
                    f"    {provider['label']}: {title}: baseline "
                    f"{_most_common(tallies['baseline']) or 'no rows'}; this run "
                    f"{_most_common(tallies['current']) or 'no rows'}"
                )
    return (
        ["", "  changed since the baseline, as reported by the responses:", *lines]
        if lines
        else []
    )


def render_drift_text(report: Mapping[str, Any]) -> str:
    alarm = (
        "drifted_down or drifted_up"
        if report["alarm"] == Alarm.ANY.value
        else "drifted_down"
    )
    lines = [
        f"verify-provider drift: {report['rows_selected']} row(s), this run "
        f"against the baseline, margin {report['margin'] * 100:.1f} pp, "
        f"alpha {report['alpha']} ({report['correction']})",
    ]
    for provider in report["providers"]:
        lines.extend(["", f"  {provider['label']}: {provider['verdict']}"])
        lines.extend(f"    {problem}" for problem in provider["problems"])
        if PRIMARY_METRIC not in provider["metrics"]:
            lines.append(
                f"   *{PRIMARY_METRIC:<24} no row has a trusted answer in both runs"
            )
        lines.extend(
            _metric_line(metric, result)
            for metric, result in provider["metrics"].items()
        )
    lines.extend(_serving_lines(report["providers"]))
    lines.extend(
        [
            "",
            f"  * primary metric; only it decides, and {alarm} exits 2. "
            f"{report['caveat']}",
        ]
    )
    return "\n".join(lines)
