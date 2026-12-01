"""Paired A/B verdicts with a configuration-confound pre-check.

``compare`` ranks systems inside a comparable unit. ``compare-ab`` answers a
narrower question about two sets of runs, A and B, that were meant to differ
only in the settings the caller names with ``--vary``.

1. Did they? The pre-check reads every recorded identity field, every
   leaf of the hashed collector settings (``command.config``) and every
   server-side engine setting ``workloads run-api`` recorded with
   ``--engine-probe`` or ``--engine-config``, and reports any difference the
   caller did not declare. An undeclared difference makes
   the result ``confounded``: whatever moved, it cannot be attributed to the
   declared variable.
2. If they did, did B change the pass rate, the total latency or the time to
   first token? Each metric gets a paired verdict from an exact sign test
   over units, so the error rate holds at any number of units and does not
   assume that repeated runs of one unit are independent of each other.

Runs pair on the task alone: workload id, version, prompt hash and context
tier. Everything else is something A and B may legitimately differ in, so it
is checked rather than keyed on.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum
from pathlib import Path
from statistics import NormalDist
from typing import Any

from ..collectors._shared import config_hash
from ..verify_provider.stats import (
    PairedCounts,
    paired_difference_interval,
    sign_test_p_value,
    significant,
    two_sided_sign_test,
)
from ..workloads.verify import RowStatus
from .evidence import CompareEvidenceError, SystemRun, load_comparison_evidence
from .logprobs import (
    LogprobResult,
    compare_logprobs,
    format_logprob_lines,
    logprobs_recorded,
    logprobs_requested,
)
from .report import TtftBasis
from .speculative import (
    DEFAULT_MIN_SPEEDUP,
    FAMILY_SLOTS,
    SpeculativeResult,
    compare_speculative,
    format_speculative_lines,
    select_cohort,
    speculation_seen,
)

SCHEMA = "llmtracefx.compare_ab"
SCHEMA_VERSION = "1"
DEFAULT_ALPHA = 0.05

ABSENT = "(absent)"
"""How a config key missing from one run's payload is shown. Every other
value is shown as its canonical JSON text, which never reads like this."""

VOLATILE_CONFIG_PATHS = frozenset({"provider_extensions.request_id"})
"""Config leaves that change on every run by design and identify nothing."""

EXECUTION_CONFIG_HASH = "execution_config_hash"
ENGINE_CAPTURE = "engine_capture"
"""Accepts runs whose engine settings were not captured beside ones that were."""
ENGINE = "engine"
_ENGINE_PREFIX = ENGINE + "."
_ACCEPT_ONLY = (EXECUTION_CONFIG_HASH, ENGINE_CAPTURE)
_MAX_NAMED = 5


class AbInputError(ValueError):
    """The inputs cannot be compared at all."""


class PrecheckStatus(StrEnum):
    CLEAN = "clean"
    UNVARIED = "unvaried"
    UNVERIFIABLE = "unverifiable"
    CONFOUNDED = "confounded"


class FieldState(StrEnum):
    SAME = "same"
    DIFFERS = "differs"
    MIXED = "mixed"
    PARTLY_RECORDED = "partly_recorded"
    UNRECORDED = "unrecorded"


class FieldRole(StrEnum):
    VARIED = "varied"
    ACCEPTED = "accepted"
    UNDECLARED = "undeclared"


class Metric(StrEnum):
    PASS_RATE = "pass_rate"
    TOTAL_LATENCY = "total_latency"
    TTFT = "ttft"
    TPOT = "tpot"
    """Time per output token; only with ``--speculative``."""


_CORE_METRICS = (Metric.PASS_RATE, Metric.TOTAL_LATENCY, Metric.TTFT)


class AbVerdict(StrEnum):
    A_BETTER = "a_better"
    B_BETTER = "b_better"
    NO_DIFFERENCE_DETECTED = "no_difference_detected"
    UNSUPPORTED = "unsupported"
    INCONCLUSIVE = "inconclusive"


class _NoneMeans(Enum):
    VALUE = "value"
    """``None`` is a setting, such as no reasoning effort sent."""
    UNRECORDED = "unrecorded"
    """``None`` means nothing was recorded."""
    NOT_APPLICABLE = "not_applicable"
    """``None`` marks a run the field does not describe; it is skipped."""


@dataclass(frozen=True)
class _NamedField:
    read: Callable[[SystemRun], Any]
    none_means: _NoneMeans


_NAMED_FIELDS: dict[str, _NamedField] = {
    "model_id": _NamedField(lambda r: r.record.model.model_id, _NoneMeans.UNRECORDED),
    "model_revision": _NamedField(
        lambda r: r.record.model.model_revision, _NoneMeans.UNRECORDED
    ),
    "tokenizer_revision": _NamedField(
        lambda r: r.record.model.tokenizer_revision, _NoneMeans.UNRECORDED
    ),
    "quantization": _NamedField(
        lambda r: r.record.model.quantization, _NoneMeans.UNRECORDED
    ),
    "model_family": _NamedField(
        lambda r: r.record.model.model_family, _NoneMeans.UNRECORDED
    ),
    "provider": _NamedField(lambda r: r.record.runtime.provider, _NoneMeans.VALUE),
    "endpoint": _NamedField(lambda r: r.system_key.endpoint, _NoneMeans.VALUE),
    "reasoning_effort": _NamedField(
        lambda r: r.system_key.reasoning_effort, _NoneMeans.VALUE
    ),
    "thinking_type": _NamedField(
        lambda r: r.system_key.thinking_type, _NoneMeans.VALUE
    ),
    "runtime_name": _NamedField(lambda r: r.record.runtime.name, _NoneMeans.UNRECORDED),
    "runtime_backend": _NamedField(
        lambda r: r.record.runtime.backend, _NoneMeans.VALUE
    ),
    "runtime_version": _NamedField(
        lambda r: r.record.runtime.version, _NoneMeans.UNRECORDED
    ),
    "runtime_git_revision": _NamedField(
        lambda r: r.record.runtime.git_revision, _NoneMeans.UNRECORDED
    ),
    "accelerator": _NamedField(
        lambda r: r.record.platform.accelerator, _NoneMeans.UNRECORDED
    ),
    "os_name": _NamedField(lambda r: r.record.platform.os_name, _NoneMeans.UNRECORDED),
    "os_version": _NamedField(
        lambda r: r.record.platform.os_version, _NoneMeans.UNRECORDED
    ),
    "architecture": _NamedField(
        lambda r: r.record.platform.architecture, _NoneMeans.UNRECORDED
    ),
    "cpu_model": _NamedField(
        lambda r: r.record.platform.cpu_model, _NoneMeans.UNRECORDED
    ),
    "total_memory_gb": _NamedField(
        lambda r: r.record.platform.total_memory_gb, _NoneMeans.UNRECORDED
    ),
    "decode_mode": _NamedField(
        lambda r: r.verification.decode_mode, _NoneMeans.UNRECORDED
    ),
    "speculative_method": _NamedField(
        lambda r: r.record.speculative.method, _NoneMeans.VALUE
    ),
    "speculative_depth": _NamedField(
        lambda r: r.record.speculative.configured_depth, _NoneMeans.VALUE
    ),
    "seed": _NamedField(lambda r: r.record.repetition.seed, _NoneMeans.UNRECORDED),
    "max_output_tokens": _NamedField(
        lambda r: r.unit_key.max_output_tokens, _NoneMeans.UNRECORDED
    ),
    "temperature": _NamedField(lambda r: r.unit_key.temperature, _NoneMeans.UNRECORDED),
    "top_p": _NamedField(lambda r: r.unit_key.top_p, _NoneMeans.UNRECORDED),
    "request_shape": _NamedField(lambda r: r.unit_key.request_shape, _NoneMeans.VALUE),
    # A run that failed before grading records no evaluator, which says
    # nothing about the evaluator its unit uses.
    "quality_metric": _NamedField(
        lambda r: r.record.outcome.quality_metric, _NoneMeans.NOT_APPLICABLE
    ),
}

_GROUP_CONFIG_PATHS: dict[str, tuple[str, ...]] = {
    "model_id": ("model_id", "request_parameters.model", "body_without_prompt.model"),
    "model_revision": ("model_revision",),
    "tokenizer_revision": ("tokenizer_revision",),
    "quantization": ("quantization",),
    "model_family": ("model_family",),
    "max_output_tokens": (
        "max_tokens",
        "request_parameters.max_tokens",
        "body_without_prompt.options.num_predict",
    ),
    "temperature": (
        "temperature",
        "request_parameters.temperature",
        "body_without_prompt.options.temperature",
    ),
    "top_p": (
        "top_p",
        "request_parameters.top_p",
        "body_without_prompt.options.top_p",
    ),
    "seed": ("seed", "request_parameters.seed", "body_without_prompt.options.seed"),
    "provider": ("provider",),
    "endpoint": (
        "endpoint",
        "endpoint_origin",
        "endpoint_path",
        "endpoint_query_pair_count",
        "endpoint_query_identity",
    ),
    "reasoning_effort": ("provider_extensions.reasoning_effort",),
    "thinking_type": (
        "provider_extensions.thinking.type",
        "enable_thinking",
        "body_without_prompt.think",
    ),
    "decode_mode": ("draft_enabled",),
    "speculative_depth": ("num_draft_tokens", "configured_depth"),
    "request_shape": ("system_prompt_sha256",),
}
"""Config leaves that record the same setting as a named field.

A variable is reported once however many places record it, and declaring
any member of a group declares the whole group."""

_PASS_STATUSES = frozenset({RowStatus.COMPLETED, RowStatus.SKIPPED})
_TIMED_STATUSES = frozenset(
    {RowStatus.COMPLETED, RowStatus.SKIPPED, RowStatus.INCONCLUSIVE}
)


@dataclass(frozen=True)
class PairKey:
    """The task both sides performed. Nothing about the system is in it."""

    workload_id: str
    workload_version: str
    workload_prompt_hash: str
    context_tier: str

    def label(self) -> str:
        return f"{self.workload_id}@v{self.workload_version} [{self.context_tier}]"

    def to_dict(self) -> dict[str, str]:
        return {
            "workload_id": self.workload_id,
            "workload_version": self.workload_version,
            "workload_prompt_hash": self.workload_prompt_hash,
            "context_tier": self.context_tier,
        }


def _pair_key(run: SystemRun) -> PairKey:
    unit = run.unit_key
    return PairKey(
        workload_id=unit.workload_id,
        workload_version=unit.workload_version,
        workload_prompt_hash=unit.workload_prompt_hash,
        context_tier=unit.context_tier,
    )


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _flatten(payload: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    leaves: dict[str, str] = {}
    for key, value in payload.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            leaves.update(_flatten(value, path + "."))
        elif path not in VOLATILE_CONFIG_PATHS:
            leaves[path] = _canonical(value)
    return leaves


@dataclass(frozen=True)
class _RunView:
    """One run with its config leaves, when its payload can be trusted."""

    run: SystemRun
    config_leaves: dict[str, str] | None
    config_mismatch: bool
    engine_settings: dict[str, str] | None
    """Canonical engine settings; None when none were captured or the
    capture failed."""

    @property
    def engine_status(self) -> str:
        engine = self.run.record.engine
        if engine is None:
            return "not_captured"
        return "failed" if engine.error is not None else "captured"


def _view(run: SystemRun) -> _RunView:
    engine = run.record.engine
    engine_settings = (
        None
        if engine is None or engine.error is not None
        else {key: _canonical(value) for key, value in engine.settings.items()}
    )
    command = run.record.command
    if command.config is None:
        return _RunView(run, None, False, engine_settings)
    if command.config_hash != config_hash(command.config):
        return _RunView(run, None, True, engine_settings)
    return _RunView(run, _flatten(command.config), False, engine_settings)


# --- Variables ---------------------------------------------------------------


@dataclass(frozen=True)
class _Member:
    """One place a setting is recorded: a named field, a config leaf or an
    engine setting."""

    name: str
    named: str | None = None
    config_path: str | None = None
    engine_key: str | None = None


@dataclass(frozen=True)
class _Variable:
    name: str
    members: tuple[_Member, ...]


def _group_of(path: str) -> str | None:
    for group, paths in _GROUP_CONFIG_PATHS.items():
        for prefix in paths:
            if path == prefix or path.startswith(prefix + "."):
                return group
    return None


def _variables(
    config_paths: Iterable[str], engine_keys: Iterable[str] = ()
) -> dict[str, _Variable]:
    members: dict[str, list[_Member]] = defaultdict(list)
    for name in _NAMED_FIELDS:
        members[name].append(_Member(name=name, named=name))
    for path in sorted(set(config_paths)):
        member = _Member(name=f"config.{path}", config_path=path)
        members[_group_of(path) or member.name].append(member)
    # Each its own variable: an engine setting never stands in for a named
    # field, because the two can disagree and that disagreement is news.
    for key in sorted(set(engine_keys)):
        name = _ENGINE_PREFIX + key
        members[name].append(_Member(name=name, engine_key=key))
    return {
        name: _Variable(name=name, members=tuple(found))
        for name, found in members.items()
    }


def known_names() -> tuple[str, ...]:
    """Every name ``--vary`` accepts without a ``config.`` prefix."""
    return tuple(sorted(_NAMED_FIELDS))


def _resolve(name: str, variables: Mapping[str, _Variable]) -> set[str]:
    if name == ENGINE or name.startswith(_ENGINE_PREFIX):
        key = name[len(_ENGINE_PREFIX) :]
        matched = {
            variable.name
            for variable in variables.values()
            for member in variable.members
            if member.engine_key is not None
            and (
                not key
                or member.engine_key == key
                or member.engine_key.startswith(key + ".")
            )
        }
        if not matched:
            raise AbInputError(
                f"{name} matches no engine setting recorded on either side; "
                "workloads run-api records them with --engine-probe or "
                "--engine-config"
            )
        return matched
    if name in variables and not name.startswith("config."):
        return {name}
    if name.startswith("config."):
        path = name[len("config.") :]
        matched = {
            variable.name
            for variable in variables.values()
            for member in variable.members
            if member.config_path is not None
            and (
                member.config_path == path or member.config_path.startswith(path + ".")
            )
        }
        if not matched:
            raise AbInputError(
                f"{name} matches no leaf of the recorded command.config on either "
                "side; a config name is config.<path> into that payload"
            )
        return matched
    raise AbInputError(
        f"unknown field {name!r}; use one of {', '.join(known_names())}, "
        "config.<path> into the recorded command.config, engine.<setting> "
        f"for a recorded engine setting, or {EXECUTION_CONFIG_HASH} or "
        f"{ENGINE_CAPTURE} with --accept-difference"
    )


# --- Per-pair field states -----------------------------------------------------


@dataclass
class _Observed:
    values: set[str]
    recorded: int
    unrecorded: int


def _observe(
    member: _Member, views: Sequence[_RunView], *, missing_payload_counts: bool
) -> _Observed:
    observed = _Observed(values=set(), recorded=0, unrecorded=0)
    for view in views:
        if member.named is not None:
            spec = _NAMED_FIELDS[member.named]
            value = spec.read(view.run)
            if value is None and spec.none_means is _NoneMeans.NOT_APPLICABLE:
                continue
            if value is None and spec.none_means is _NoneMeans.UNRECORDED:
                observed.unrecorded += 1
                continue
            observed.values.add(_canonical(value))
            observed.recorded += 1
            continue
        if member.engine_key is not None:
            if view.engine_settings is None:
                if missing_payload_counts:
                    observed.unrecorded += 1
                continue
            # No "(absent)" stand-in: a captured run without the setting
            # says nothing about its value, so it is unrecorded.
            engine_value = view.engine_settings.get(member.engine_key)
            if engine_value is None:
                observed.unrecorded += 1
            else:
                observed.values.add(engine_value)
                observed.recorded += 1
            continue
        if view.config_leaves is None:
            if missing_payload_counts:
                observed.unrecorded += 1
            continue
        assert member.config_path is not None
        observed.values.add(view.config_leaves.get(member.config_path, ABSENT))
        observed.recorded += 1
    return observed


def _state(a: _Observed, b: _Observed, *, one_sided_is_unrecorded: bool) -> FieldState:
    if a.values and b.values:
        if a.values.isdisjoint(b.values):
            return FieldState.DIFFERS
        if a.values != b.values or len(a.values) > 1:
            return FieldState.MIXED
        if a.unrecorded or b.unrecorded:
            return FieldState.PARTLY_RECORDED
        return FieldState.SAME
    if (a.values or b.values) and not one_sided_is_unrecorded:
        return FieldState.PARTLY_RECORDED
    return FieldState.UNRECORDED


def _one_sided_is_unrecorded(
    member: _Member, *, declared: bool, both_captured: bool
) -> bool:
    """Whether a value seen on one side only says nothing about a difference.

    True for a field that does not apply to some runs, such as the evaluator
    of a run that failed before grading. True as well for an undeclared
    config leaf, because a run without a verified payload is skipped there
    and the configuration hash check answers for it instead. An undeclared
    engine setting is the same unless both sides captured settings, since
    the capture coverage check answers for an uncaptured run; when both did
    and only one has the setting, a difference cannot be ruled out.
    """
    if member.named is not None:
        return _NAMED_FIELDS[member.named].none_means is _NoneMeans.NOT_APPLICABLE
    if member.engine_key is not None:
        return not declared and not both_captured
    return not declared


_AGGREGATE_ORDER = (
    FieldState.DIFFERS,
    FieldState.MIXED,
    FieldState.SAME,
    FieldState.PARTLY_RECORDED,
    FieldState.UNRECORDED,
)


def _aggregate(states: Iterable[FieldState]) -> FieldState:
    """A variable's state from its members'.

    A difference anywhere is a difference. Otherwise one member that proves
    the setting equal is enough, even if a mirror of it is not recorded by
    every collector.
    """
    present = set(states)
    for state in _AGGREGATE_ORDER:
        if state in present:
            return state
    return FieldState.UNRECORDED


@dataclass
class _MemberTally:
    a_values: set[str]
    b_values: set[str]
    states: dict[FieldState, int]


@dataclass
class _VariableTally:
    name: str
    role: FieldRole
    states: dict[FieldState, int]
    members: dict[str, _MemberTally]

    def count(self, state: FieldState) -> int:
        return self.states.get(state, 0)


# --- Metrics -------------------------------------------------------------------


def _pass_value(run: SystemRun) -> float | None:
    status = run.verification.status
    if status in _PASS_STATUSES:
        return 1.0 if run.record.outcome.success else 0.0
    # A collector failure is a request the system did not answer, so it is a
    # fail. Only a failure the record itself describes counts; a row that
    # never reached the system writes no record and is never loaded.
    if (
        status is RowStatus.FAILED
        and run.record.error is not None
        and not run.record.outcome.success
    ):
        return 0.0
    return None


def _timed(run: SystemRun) -> bool:
    return run.verification.status in _TIMED_STATUSES and run.record.error is None


def _latency_value(run: SystemRun) -> float | None:
    if not _timed(run):
        return None
    return run.total_ms


def _ttft_value(run: SystemRun) -> tuple[TtftBasis, float] | None:
    if not _timed(run):
        return None
    if run.api_evidence is not None:
        if run.api_evidence.timing_rules_tripped:
            return None
        value = run.api_evidence.client_ttft_ms
        if value is None or not math.isfinite(value):
            return None
        return TtftBasis.CLIENT_OBSERVED_STREAM, value
    prefill = run.local_prefill_ms
    if prefill is None:
        return None
    return TtftBasis.LOCAL_PREFILL, prefill


def _order(run: SystemRun) -> tuple[int, str, str, str]:
    return (
        run.record.repetition.repetition_index,
        run.record.started_at,
        run.source_results_dir,
        run.run_id,
    )


def _balanced(
    a: Sequence[tuple[SystemRun, float]], b: Sequence[tuple[SystemRun, float]]
) -> tuple[list[float], list[float]]:
    """The first ``min(len(a), len(b))`` runs of each side, in a fixed order.

    Taking the same number from each side keeps a unit's two summaries
    exchangeable when nothing changed, which is what the sign test assumes.
    """
    k = min(len(a), len(b))
    a_sorted = sorted(a, key=lambda item: _order(item[0]))[:k]
    b_sorted = sorted(b, key=lambda item: _order(item[0]))[:k]
    return [value for _, value in a_sorted], [value for _, value in b_sorted]


def median_interval(
    values: Sequence[float], *, alpha: float
) -> tuple[float, float] | None:
    """Distribution-free interval for a median by inverting the sign test.

    ``[x(j), x(m-j+1)]`` covers the median with probability at least
    ``1 - 2 P(X <= j - 1)`` for ``X ~ Binomial(m, 1/2)``; ``j`` is the
    largest order statistic that keeps that at or above ``1 - alpha``.
    """
    ordered = sorted(values)
    m = len(ordered)

    def covers(j: int) -> bool:
        return 2 * sign_test_p_value(m - j + 1, m) <= alpha

    low, high = 1, (m + 1) // 2
    if m == 0 or not covers(1):
        return None
    while low < high:
        mid = (low + high + 1) // 2
        if covers(mid):
            low = mid
        else:
            high = mid - 1
    return ordered[low - 1], ordered[m - low]


def min_pairs_for_significance(alpha: float) -> int:
    """The fewest moving pairs that can reach ``alpha`` two-sided."""
    trials = 1
    while 2 * sign_test_p_value(trials, trials) > alpha:
        trials += 1
    return trials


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
class _MetricSamples:
    """Balanced per-pair samples for one metric, before any statistic."""

    metric: Metric
    pairs: tuple[tuple[list[float], list[float]], ...]
    runs_used: dict[str, int]
    runs_dropped_to_balance: dict[str, int]
    runs_not_usable: dict[str, int]
    basis: str | None
    unsupported_reason: str | None


def _samples(
    metric: Metric,
    pairs: Mapping[PairKey, tuple[Sequence[SystemRun], Sequence[SystemRun]]],
) -> _MetricSamples:
    balanced: list[tuple[list[float], list[float]]] = []
    used = {"a": 0, "b": 0}
    dropped = {"a": 0, "b": 0}
    not_usable = {"a": 0, "b": 0}
    bases: dict[str, set[TtftBasis]] = {"a": set(), "b": set()}

    for a_runs, b_runs in pairs.values():
        usable: dict[str, list[tuple[SystemRun, float]]] = {"a": [], "b": []}
        for side, runs in (("a", a_runs), ("b", b_runs)):
            for run in runs:
                value: float | None
                if metric is Metric.PASS_RATE:
                    value = _pass_value(run)
                elif metric is Metric.TOTAL_LATENCY:
                    value = _latency_value(run)
                else:
                    observed = _ttft_value(run)
                    if observed is None:
                        value = None
                    else:
                        bases[side].add(observed[0])
                        value = observed[1]
                if value is None:
                    not_usable[side] += 1
                else:
                    usable[side].append((run, value))
        a_values, b_values = _balanced(usable["a"], usable["b"])
        for side, values in (("a", a_values), ("b", b_values)):
            used[side] += len(values)
            dropped[side] += len(usable[side]) - len(values)
        if a_values:
            balanced.append((a_values, b_values))

    basis: str | None = None
    reason: str | None = None
    if metric is Metric.TTFT:
        all_bases = bases["a"] | bases["b"]
        if len(all_bases) > 1:
            reason = (
                "the runs measure time to first token in different ways (a local "
                "prefill on one, a client-observed stream offset on another), and "
                "those are different quantities"
            )
        elif all_bases:
            basis = next(iter(all_bases)).value
    if reason is None and not balanced:
        reason = "no pair has a usable run on both sides"
    return _MetricSamples(
        metric=metric,
        pairs=tuple(balanced),
        runs_used=used,
        runs_dropped_to_balance=dropped,
        runs_not_usable=not_usable,
        basis=basis,
        unsupported_reason=reason,
    )


def _evaluate(
    samples: _MetricSamples, *, alpha_per_metric: float, attributable: bool
) -> MetricResult:
    notes: list[str] = []
    if samples.unsupported_reason is not None:
        return MetricResult(
            metric=samples.metric,
            verdict=AbVerdict.UNSUPPORTED,
            pairs_used=0,
            a_better_pairs=0,
            b_better_pairs=0,
            tied_pairs=0,
            p_value=None,
            estimate=None,
            estimate_kind=_ESTIMATE_KIND[samples.metric],
            interval=None,
            interval_kind=None,
            runs_used=samples.runs_used,
            runs_dropped_to_balance=samples.runs_dropped_to_balance,
            runs_not_usable=samples.runs_not_usable,
            basis=samples.basis,
            notes=(samples.unsupported_reason,),
        )

    estimate: float | None
    interval: tuple[float, float] | None = None
    interval_kind: str | None = None
    a_wins = b_wins = ties = 0
    if samples.metric is Metric.PASS_RATE:
        differences = [
            statistics.fmean(b) - statistics.fmean(a) for a, b in samples.pairs
        ]
        for difference in differences:
            if difference > 0:
                b_wins += 1
            elif difference < 0:
                a_wins += 1
            else:
                ties += 1
        estimate = statistics.fmean(differences)
        if all(len(a) == 1 for a, _ in samples.pairs):
            counts = PairedCounts(
                both=sum(1 for a, b in samples.pairs if a[0] and b[0]),
                candidate_only=sum(1 for a, b in samples.pairs if b[0] and not a[0]),
                reference_only=sum(1 for a, b in samples.pairs if a[0] and not b[0]),
                neither=sum(1 for a, b in samples.pairs if not a[0] and not b[0]),
            )
            z = NormalDist().inv_cdf(1 - alpha_per_metric / 2)
            interval = paired_difference_interval(counts, z=z)
            interval_kind = "newcombe"
        else:
            notes.append(
                "some units ran more than once per side, so no interval is "
                "given for the pass-rate difference; the sign test still applies"
            )
    else:
        ratios: list[float] = []
        skipped = 0
        for a, b in samples.pairs:
            a_median = statistics.median(a)
            b_median = statistics.median(b)
            if a_median <= 0 or b_median <= 0:
                skipped += 1
                continue
            ratio = b_median / a_median
            ratios.append(ratio)
            if ratio < 1:
                b_wins += 1
            elif ratio > 1:
                a_wins += 1
            else:
                ties += 1
        if skipped:
            notes.append(
                f"{skipped} pair(s) left out because a median was zero or "
                "negative, so no ratio exists"
            )
        if not ratios:
            return MetricResult(
                metric=samples.metric,
                verdict=AbVerdict.UNSUPPORTED,
                pairs_used=0,
                a_better_pairs=0,
                b_better_pairs=0,
                tied_pairs=0,
                p_value=None,
                estimate=None,
                estimate_kind=_ESTIMATE_KIND[samples.metric],
                interval=None,
                interval_kind=None,
                runs_used=samples.runs_used,
                runs_dropped_to_balance=samples.runs_dropped_to_balance,
                runs_not_usable=samples.runs_not_usable,
                basis=samples.basis,
                notes=tuple(notes) + ("no pair has a positive median on both sides",),
            )
        estimate = statistics.median(ratios)
        interval = median_interval(ratios, alpha=alpha_per_metric)
        interval_kind = "sign_test_inversion" if interval is not None else None
        if interval is None:
            notes.append("too few pairs for a distribution-free interval at this alpha")

    p_value = two_sided_sign_test(b_wins, a_wins)
    if not attributable:
        verdict = AbVerdict.INCONCLUSIVE
    elif p_value <= alpha_per_metric:
        verdict = AbVerdict.B_BETTER if b_wins > a_wins else AbVerdict.A_BETTER
    else:
        verdict = AbVerdict.NO_DIFFERENCE_DETECTED
    return MetricResult(
        metric=samples.metric,
        verdict=verdict,
        pairs_used=a_wins + b_wins + ties,
        a_better_pairs=a_wins,
        b_better_pairs=b_wins,
        tied_pairs=ties,
        p_value=p_value,
        estimate=estimate,
        estimate_kind=_ESTIMATE_KIND[samples.metric],
        interval=interval,
        interval_kind=interval_kind,
        runs_used=samples.runs_used,
        runs_dropped_to_balance=samples.runs_dropped_to_balance,
        runs_not_usable=samples.runs_not_usable,
        basis=samples.basis,
        notes=tuple(notes),
    )


_ESTIMATE_KIND = {
    Metric.PASS_RATE: "mean_pass_rate_difference_b_minus_a",
    Metric.TOTAL_LATENCY: "median_ratio_b_over_a",
    Metric.TTFT: "median_ratio_b_over_a",
    Metric.TPOT: "median_ratio_b_over_a",
}


# --- Report ----------------------------------------------------------------------


@dataclass(frozen=True)
class FieldReport:
    name: str
    role: FieldRole
    states: dict[str, int]
    members: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role.value,
            "states": dict(self.states),
            "members": [dict(member) for member in self.members],
        }


@dataclass(frozen=True)
class SideSummary:
    results_dirs: tuple[str, ...]
    runs: int
    excluded: tuple[dict[str, str], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "results_dirs": list(self.results_dirs),
            "runs": self.runs,
            "excluded": [dict(item) for item in self.excluded],
        }


@dataclass(frozen=True)
class EngineSide:
    """How many of one side's paired runs carry engine settings."""

    captured: int
    failed: int
    not_captured: int
    probes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "captured": self.captured,
            "failed": self.failed,
            "not_captured": self.not_captured,
            "probes": list(self.probes),
        }


@dataclass(frozen=True)
class EngineCoverage:
    a: EngineSide
    b: EngineSide
    note: str | None

    def to_dict(self) -> dict[str, Any]:
        return {"a": self.a.to_dict(), "b": self.b.to_dict(), "note": self.note}


@dataclass(frozen=True)
class AbReport:
    alpha: float
    alpha_per_metric: float
    min_pairs_for_significance: int
    a: SideSummary
    b: SideSummary
    vary: tuple[str, ...]
    accept_difference: tuple[str, ...]
    shared_pairs: tuple[PairKey, ...]
    a_only_pairs: int
    b_only_pairs: int
    status: PrecheckStatus
    reasons: tuple[str, ...]
    fields: tuple[FieldReport, ...]
    metrics: tuple[MetricResult, ...]
    engine: EngineCoverage
    logprobs: LogprobResult | None = None
    speculative: SpeculativeResult | None = None
    notes: tuple[str, ...] = ()

    @property
    def clean(self) -> bool:
        return self.status is PrecheckStatus.CLEAN

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "alpha": self.alpha,
            "alpha_per_metric": significant(self.alpha_per_metric),
            "min_pairs_for_significance": self.min_pairs_for_significance,
            "sides": {"a": self.a.to_dict(), "b": self.b.to_dict()},
            "declared": {
                "vary": list(self.vary),
                "accept_difference": list(self.accept_difference),
            },
            "pairs": {
                "shared": len(self.shared_pairs),
                "a_only": self.a_only_pairs,
                "b_only": self.b_only_pairs,
                "units": [key.to_dict() for key in self.shared_pairs],
            },
            "precheck": {
                "status": self.status.value,
                "reasons": list(self.reasons),
                "fields": [item.to_dict() for item in self.fields],
                "engine": self.engine.to_dict(),
            },
            "metrics": [metric.to_dict() for metric in self.metrics],
            "logprobs": None if self.logprobs is None else self.logprobs.to_dict(),
            "speculative": (
                None if self.speculative is None else self.speculative.to_dict()
            ),
            "notes": list(self.notes),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=False)


def _load_side(dirs: Sequence[Path], label: str) -> tuple[list[SystemRun], SideSummary]:
    try:
        loaded = load_comparison_evidence(tuple(dirs))
    except CompareEvidenceError as exc:
        raise AbInputError(f"side {label}: {exc}") from exc
    summary = SideSummary(
        results_dirs=tuple(str(path) for path in dirs),
        runs=len(loaded.runs),
        excluded=tuple(item.to_dict() for item in loaded.excluded),
    )
    return list(loaded.runs), summary


def _check_disjoint(a_dirs: Sequence[Path], b_dirs: Sequence[Path]) -> None:
    a_resolved = {path.expanduser().resolve(strict=False) for path in a_dirs}
    for path in b_dirs:
        resolved = path.expanduser().resolve(strict=False)
        for other in a_resolved:
            if (
                resolved == other
                or resolved.is_relative_to(other)
                or other.is_relative_to(resolved)
            ):
                raise AbInputError(
                    f"{path} is given to both --a and --b (or one contains the "
                    "other); each side needs its own results directories"
                )


def _format_values(values: Iterable[str], limit: int = 4) -> str:
    ordered = sorted(values)
    shown = ", ".join(ordered[:limit])
    if len(ordered) > limit:
        shown += f", ... ({len(ordered)} values)"
    return shown or "unrecorded"


def compare_ab(
    *,
    a_dirs: Sequence[Path],
    b_dirs: Sequence[Path],
    vary: Sequence[str] = (),
    accept_difference: Sequence[str] = (),
    alpha: float = DEFAULT_ALPHA,
    speculative: bool = False,
    min_speedup: float = DEFAULT_MIN_SPEEDUP,
) -> AbReport:
    """Pair A with B by task, check what differs, then test each metric."""
    if not 0 < alpha < 0.5:
        raise AbInputError("--alpha must be between 0 and 0.5")
    if not 0 < min_speedup < 1:
        raise AbInputError("--min-speedup must be between 0 and 1")
    if not a_dirs or not b_dirs:
        raise AbInputError("both --a and --b need at least one results directory")
    overlap = set(vary) & set(accept_difference)
    if overlap:
        raise AbInputError(
            f"{', '.join(sorted(overlap))} is given to both --vary and "
            "--accept-difference; a varied setting must differ, an accepted one "
            "may"
        )
    if EXECUTION_CONFIG_HASH in vary:
        raise AbInputError(
            f"{EXECUTION_CONFIG_HASH} can only be accepted, not varied: it is a "
            "hash of every collector setting, so name the setting that varies"
        )
    if ENGINE_CAPTURE in vary:
        raise AbInputError(
            f"{ENGINE_CAPTURE} can only be accepted, not varied: it covers runs "
            "whose engine settings were not captured, so name the engine "
            "setting that varies as engine.<setting>"
        )
    _check_disjoint(a_dirs, b_dirs)

    a_runs, a_summary = _load_side(a_dirs, "A")
    b_runs, b_summary = _load_side(b_dirs, "B")

    grouped: dict[PairKey, tuple[list[_RunView], list[_RunView]]] = defaultdict(
        lambda: ([], [])
    )
    for run in a_runs:
        grouped[_pair_key(run)][0].append(_view(run))
    for run in b_runs:
        grouped[_pair_key(run)][1].append(_view(run))
    shared = {key: sides for key, sides in grouped.items() if sides[0] and sides[1]}
    a_only = sum(1 for sides in grouped.values() if sides[0] and not sides[1])
    b_only = sum(1 for sides in grouped.values() if sides[1] and not sides[0])
    if not shared:
        raise AbInputError(
            "no unit (workload id, version, prompt hash and context tier) has "
            "runs on both sides, so there is nothing to pair"
        )

    config_paths = {
        path
        for a_views, b_views in shared.values()
        for view in (*a_views, *b_views)
        if view.config_leaves is not None
        for path in view.config_leaves
    }
    engine_keys = {
        key
        for a_views, b_views in shared.values()
        for view in (*a_views, *b_views)
        if view.engine_settings is not None
        for key in view.engine_settings
    }
    variables = _variables(config_paths, engine_keys)

    varied: dict[str, set[str]] = {name: _resolve(name, variables) for name in vary}
    accept_hash = EXECUTION_CONFIG_HASH in accept_difference
    accept_engine_capture = ENGINE_CAPTURE in accept_difference
    accepted: set[str] = set()
    for name in accept_difference:
        if name not in _ACCEPT_ONLY:
            accepted |= _resolve(name, variables)
    varied_variables: set[str] = set().union(*varied.values())
    clash = varied_variables & accepted
    if clash:
        raise AbInputError(
            f"{', '.join(sorted(clash))} is covered by both --vary and "
            "--accept-difference"
        )

    tallies: dict[str, _VariableTally] = {}
    for variable in variables.values():
        role = (
            FieldRole.VARIED
            if variable.name in varied_variables
            else (
                FieldRole.ACCEPTED
                if variable.name in accepted
                else FieldRole.UNDECLARED
            )
        )
        tallies[variable.name] = _VariableTally(
            name=variable.name, role=role, states={}, members={}
        )

    declared_states: dict[str, dict[FieldState, int]] = {
        name: defaultdict(int) for name in vary
    }
    reasons: list[str] = []
    hash_unexplained = 0
    payload_missing_runs = 0
    payload_mismatch_runs = 0
    engine_counts: dict[str, dict[str, int]] = {
        side: {"captured": 0, "failed": 0, "not_captured": 0} for side in "ab"
    }
    engine_probes: dict[str, set[str]] = {"a": set(), "b": set()}
    engine_gap_pairs = 0

    for a_views, b_views in shared.values():
        for view in (*a_views, *b_views):
            if view.config_leaves is None:
                payload_missing_runs += 1
            if view.config_mismatch:
                payload_mismatch_runs += 1
        for side, side_views in (("a", a_views), ("b", b_views)):
            for view in side_views:
                engine_counts[side][view.engine_status] += 1
                engine = view.run.record.engine
                if engine is not None:
                    engine_probes[side].add(engine.probe or "declared")
        if any(view.engine_status != "captured" for view in (*a_views, *b_views)):
            engine_gap_pairs += 1
        both_captured = any(
            view.engine_settings is not None for view in a_views
        ) and any(view.engine_settings is not None for view in b_views)
        variable_states: dict[str, FieldState] = {}
        for variable in variables.values():
            tally = tallies[variable.name]
            counts_missing = tally.role is not FieldRole.UNDECLARED
            member_states: list[FieldState] = []
            for member in variable.members:
                a_obs = _observe(member, a_views, missing_payload_counts=counts_missing)
                b_obs = _observe(member, b_views, missing_payload_counts=counts_missing)
                state = _state(
                    a_obs,
                    b_obs,
                    one_sided_is_unrecorded=_one_sided_is_unrecorded(
                        member, declared=counts_missing, both_captured=both_captured
                    ),
                )
                member_states.append(state)
                member_tally = tally.members.setdefault(
                    member.name, _MemberTally(set(), set(), {})
                )
                member_tally.a_values |= a_obs.values
                member_tally.b_values |= b_obs.values
                member_tally.states[state] = member_tally.states.get(state, 0) + 1
            aggregated = _aggregate(member_states)
            variable_states[variable.name] = aggregated
            tally.states[aggregated] = tally.states.get(aggregated, 0) + 1
        for name, covered in varied.items():
            state = _aggregate(variable_states[item] for item in covered)
            declared_states[name][state] += 1

        hash_a = {view.run.record.command.config_hash for view in a_views}
        hash_b = {view.run.record.command.config_hash for view in b_views}
        hash_same = len(hash_a) == 1 and hash_a == hash_b and None not in hash_a
        if not hash_same and any(
            view.config_leaves is None for view in (*a_views, *b_views)
        ):
            hash_unexplained += 1

    total = len(shared)
    confounded = False
    unverifiable = False
    unvaried = False
    engine_partly: list[str] = []

    for tally in tallies.values():
        if tally.role is not FieldRole.UNDECLARED:
            continue
        differs = tally.count(FieldState.DIFFERS)
        mixed = tally.count(FieldState.MIXED)
        partly = tally.count(FieldState.PARTLY_RECORDED)
        if differs or mixed:
            confounded = True
            how = []
            if differs:
                how.append(f"differs between the sides in {differs}")
            if mixed:
                how.append(f"varies within or across the sides in {mixed}")
            reasons.append(
                f"{tally.name} is not declared but {' and '.join(how)} of "
                f"{total} pairs ({_member_summary(tally)}); declare it with "
                "--vary or --accept-difference"
            )
        elif partly:
            unverifiable = True
            if tally.name.startswith(_ENGINE_PREFIX):
                # One reason for all of them: two sides that probed
                # different engines would otherwise get one line per key.
                engine_partly.append(tally.name)
                continue
            reasons.append(
                f"{tally.name} is recorded for only some runs in {partly} of "
                f"{total} pairs, so a difference cannot be ruled out; accept it "
                "with --accept-difference if it does not matter"
            )

    if engine_partly:
        reasons.append(
            f"engine setting(s) {_named_list(sorted(engine_partly))} are recorded "
            "for some runs and missing from others whose settings were "
            "captured, so a difference cannot be ruled out (the sides probed "
            "different engines, or declared different settings); accept each "
            "with --accept-difference engine.<setting> if it does not matter"
        )

    any_engine = any(
        counts["captured"] or counts["failed"] for counts in engine_counts.values()
    )
    engine_failed = sum(counts["failed"] for counts in engine_counts.values())
    engine_missing = sum(counts["not_captured"] for counts in engine_counts.values())
    if any_engine and engine_gap_pairs and not accept_engine_capture:
        unverifiable = True
        reasons.append(
            f"engine settings were captured for some runs but not for "
            f"{engine_failed} whose capture failed and {engine_missing} that "
            f"were not probed, in {engine_gap_pairs} of {total} pairs, so a "
            "server-side difference cannot be ruled out; accept it with "
            f"--accept-difference {ENGINE_CAPTURE} to rely on the runs that "
            "were captured"
        )

    if hash_unexplained and not accept_hash:
        unverifiable = True
        reasons.append(
            f"the collection configuration hash is not the same on both sides in "
            f"{hash_unexplained} of {total} pairs, and {payload_missing_runs} "
            "run(s) carry no verified command.config to show which setting "
            "differs (collected before command.config was recorded, or by a "
            f"collector that does not write it); accept it with --accept-difference "
            f"{EXECUTION_CONFIG_HASH} to rely on the named fields alone"
        )
    if payload_mismatch_runs:
        reasons.append(
            f"{payload_mismatch_runs} run(s) carry a command.config that does not "
            "hash to their command.config_hash; it was ignored"
        )

    for name, states in declared_states.items():
        not_differs = total - states.get(FieldState.DIFFERS, 0)
        if not not_differs:
            continue
        same = states.get(FieldState.SAME, 0)
        unclear = not_differs - same
        if unclear:
            unverifiable = True
            reasons.append(
                f"{name} (declared with --vary) cannot be shown to differ in "
                f"{unclear} of {total} pairs: it is unrecorded on a side, or its "
                "values overlap across the sides"
            )
        if same:
            unvaried = True
            reasons.append(
                f"{name} (declared with --vary) is the same on both sides in "
                f"{same} of {total} pairs"
            )

    if confounded:
        status = PrecheckStatus.CONFOUNDED
    elif unverifiable:
        status = PrecheckStatus.UNVERIFIABLE
    elif unvaried:
        status = PrecheckStatus.UNVARIED
    else:
        status = PrecheckStatus.CLEAN

    pairs = {
        key: ([view.run for view in sides[0]], [view.run for view in sides[1]])
        for key, sides in sorted(shared.items(), key=lambda item: item[0].label())
    }
    samples = [_samples(metric, pairs) for metric in _CORE_METRICS]
    # Whether the logprob test joins the family depends on how the runs were
    # collected, never on what they returned, so the split is fixed before
    # anything is compared. The speculative tests join whenever they are
    # asked for, for the same reason.
    logprobs_in_family = logprobs_requested(pairs)
    supported = sum(1 for item in samples if item.unsupported_reason is None)
    supported += logprobs_in_family
    if speculative:
        supported += FAMILY_SLOTS
    alpha_per_metric = alpha / max(supported, 1)
    attributable = status is PrecheckStatus.CLEAN
    metrics = tuple(
        _evaluate(item, alpha_per_metric=alpha_per_metric, attributable=attributable)
        for item in samples
    )
    speculative_result: SpeculativeResult | None = None
    notes: list[str] = []
    if speculative:
        cohort = select_cohort(pairs, timed=_timed, order=_order)
        used, dropped, not_usable = cohort.tpot_counts()
        basis, reason = cohort.tpot_basis()
        tpot = _evaluate(
            _MetricSamples(
                metric=Metric.TPOT,
                pairs=cohort.tpot_pairs(),
                runs_used=used,
                runs_dropped_to_balance=dropped,
                runs_not_usable=not_usable,
                basis=basis,
                unsupported_reason=reason,
            ),
            alpha_per_metric=alpha_per_metric,
            attributable=attributable,
        )
        speculative_result = compare_speculative(
            cohort,
            tpot=tpot,
            alpha=alpha_per_metric,
            attributable=attributable,
            min_speedup=min_speedup,
            interval=median_interval,
        )
    else:
        seen = speculation_seen(pairs)
        if seen:
            notes.append(
                f"{seen} paired run(s) show speculative decoding (draft counters "
                "or a draft model); give --speculative to test draft acceptance "
                "against time per output token"
            )
    logprobs = (
        compare_logprobs(
            pairs,
            order=_order,
            alpha=alpha_per_metric,
            attributable=attributable,
            in_family=logprobs_in_family,
        )
        if logprobs_recorded(pairs)
        else None
    )

    fields = tuple(
        FieldReport(
            name=tally.name,
            role=tally.role,
            states={
                state.value: count for state, count in sorted(tally.states.items())
            },
            members=tuple(
                {
                    "name": member_name,
                    "a": sorted(member.a_values),
                    "b": sorted(member.b_values),
                    "states": {
                        state.value: count
                        for state, count in sorted(member.states.items())
                    },
                }
                for member_name, member in tally.members.items()
                if member.a_values or member.b_values
            ),
        )
        for tally in sorted(tallies.values(), key=lambda item: item.name)
        if tally.role is not FieldRole.UNDECLARED
        or any(
            state is not FieldState.SAME and state is not FieldState.UNRECORDED
            for state in tally.states
        )
    )

    engine_summary = EngineCoverage(
        a=EngineSide(probes=tuple(sorted(engine_probes["a"])), **engine_counts["a"]),
        b=EngineSide(probes=tuple(sorted(engine_probes["b"])), **engine_counts["b"]),
        note=(
            None
            if any_engine
            else "server-side engine settings were not checked: no run recorded "
            "any (workloads run-api records them with --engine-probe or "
            "--engine-config)"
        ),
    )

    return AbReport(
        alpha=alpha,
        alpha_per_metric=alpha_per_metric,
        min_pairs_for_significance=min_pairs_for_significance(alpha_per_metric),
        a=a_summary,
        b=b_summary,
        vary=tuple(vary),
        accept_difference=tuple(accept_difference),
        shared_pairs=tuple(pairs),
        a_only_pairs=a_only,
        b_only_pairs=b_only,
        status=status,
        reasons=tuple(reasons),
        fields=fields,
        metrics=metrics,
        engine=engine_summary,
        logprobs=logprobs,
        speculative=speculative_result,
        notes=tuple(notes),
    )


def _named_list(names: Sequence[str]) -> str:
    shown = ", ".join(names[:_MAX_NAMED])
    if len(names) > _MAX_NAMED:
        shown += f" and {len(names) - _MAX_NAMED} more"
    return shown


def _member_summary(tally: _VariableTally) -> str:
    parts = []
    for name, member in tally.members.items():
        if not (
            member.states.get(FieldState.DIFFERS) or member.states.get(FieldState.MIXED)
        ):
            continue
        parts.append(
            f"{name}: A {_format_values(member.a_values)}; "
            f"B {_format_values(member.b_values)}"
        )
    return "; ".join(parts)


_VERDICT_TEXT = {
    AbVerdict.A_BETTER: "A is better",
    AbVerdict.B_BETTER: "B is better",
    AbVerdict.NO_DIFFERENCE_DETECTED: "no difference detected",
    AbVerdict.UNSUPPORTED: "not measurable",
    AbVerdict.INCONCLUSIVE: "inconclusive (pre-check is not clean)",
}


def _format_metric(result: MetricResult, *, confidence: float) -> list[str]:
    lines = [f"  {result.metric.value}: {_VERDICT_TEXT[result.verdict]}"]
    if result.estimate is not None:
        if result.metric is Metric.PASS_RATE:
            estimate = f"B minus A {result.estimate:+.4g}"
        else:
            estimate = f"B/A median ratio {result.estimate:.4g}"
        if result.interval is not None:
            estimate += (
                f", {confidence:.4g}% interval "
                f"[{result.interval[0]:.4g}, {result.interval[1]:.4g}]"
            )
        lines.append(f"    {estimate}")
    if result.p_value is not None:
        lines.append(
            f"    sign test p = {significant(result.p_value)} over "
            f"{result.pairs_used} pairs (B better {result.b_better_pairs}, A better "
            f"{result.a_better_pairs}, tied {result.tied_pairs})"
        )
    if result.basis is not None:
        lines.append(f"    basis: {result.basis}")
    for note in result.notes:
        lines.append(f"    note: {note}")
    return lines


def _metric_lines(
    result: MetricResult, *, confidence: float, explain: bool
) -> list[str]:
    lines = _format_metric(result, confidence=confidence)
    if explain:
        lines.append(
            f"    runs used A {result.runs_used['a']} B {result.runs_used['b']}; "
            f"dropped to balance A {result.runs_dropped_to_balance['a']} B "
            f"{result.runs_dropped_to_balance['b']}; not usable A "
            f"{result.runs_not_usable['a']} B {result.runs_not_usable['b']}"
        )
    return lines


def _dirs(side: SideSummary) -> str:
    count = len(side.results_dirs)
    return f"{count} results director{'y' if count == 1 else 'ies'}"


def format_ab_text(report: AbReport, *, explain: bool = False) -> str:
    lines = [
        f"compare-ab: A has {report.a.runs} run(s) from {_dirs(report.a)}, "
        f"B has {report.b.runs} run(s) from {_dirs(report.b)}",
        f"Pairs: {len(report.shared_pairs)} shared, {report.a_only_pairs} only in A, "
        f"{report.b_only_pairs} only in B",
        "",
        f"Pre-check: {report.status.value}",
    ]
    for reason in report.reasons:
        lines.append(f"  - {reason}")
    if report.engine.note is not None:
        lines.append(f"  note: {report.engine.note}")
    else:
        sides = []
        for label, engine_side in (("A", report.engine.a), ("B", report.engine.b)):
            probes = f" ({', '.join(engine_side.probes)})" if engine_side.probes else ""
            sides.append(
                f"{label} {engine_side.captured} captured, {engine_side.failed} "
                f"failed, {engine_side.not_captured} not captured{probes}"
            )
        lines.append(f"  engine settings: {'; '.join(sides)}")
    for item in report.fields:
        if item.role is FieldRole.UNDECLARED and not explain:
            continue
        states = ", ".join(f"{state} {count}" for state, count in item.states.items())
        lines.append(f"  {item.name} ({item.role.value}): {states}")
        if explain or item.role is FieldRole.VARIED:
            for member in item.members:
                lines.append(
                    f"    {member['name']}: A {_format_values(member['a'])}; "
                    f"B {_format_values(member['b'])}"
                )
    confidence = 100 * (1 - report.alpha_per_metric)
    lines.extend(
        [
            "",
            f"Metrics (alpha {report.alpha} across metrics, "
            f"{significant(report.alpha_per_metric)} each; a verdict needs at "
            f"least {report.min_pairs_for_significance} pairs that move the same "
            "way)",
        ]
    )
    for result in report.metrics:
        lines.extend(_metric_lines(result, confidence=confidence, explain=explain))
    for note in report.notes:
        lines.append(f"  note: {note}")
    if report.logprobs is not None:
        lines.append("")
        lines.extend(format_logprob_lines(report.logprobs))
    if report.speculative is not None:
        lines.append("")
        lines.extend(
            format_speculative_lines(
                report.speculative,
                tpot_lines=_metric_lines(
                    report.speculative.tpot, confidence=confidence, explain=explain
                ),
                confidence=confidence,
            )
        )
    if explain:
        for label, side in (("A", report.a), ("B", report.b)):
            for excluded in side.excluded:
                lines.append(
                    f"  excluded from {label}: {excluded['run_id']}: "
                    f"{excluded['reason']}"
                )
    return "\n".join(lines)
