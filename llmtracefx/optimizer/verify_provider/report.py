"""Turn a verification's artifacts into paired verdicts, offline.

Nothing here sends a request or reads a credential. Every row is trusted
only when its artifacts pass the same integrity checks resume applies and
its recorded binding hash equals the one this configuration and matrix
produce today, so evidence from an edited providers file, a changed
prompt or a different endpoint is never mixed into the comparison. The
latest attempt of each row is what counts: a row that failed and was
rerun is reported as the rerun answered.
"""

from __future__ import annotations

import json
import random
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any

from .._artifact_io import (
    MAX_EVIDENCE_ARTIFACT_BYTES,
    ArtifactReadError,
    read_bounded_regular_text,
    reject_non_finite_json_constant,
)
from ..collectors._shared import atomic_write_text
from ..collectors.openai_api import artifact_set_is_complete
from ..collectors.stream_conformance import stream_conformance_from_dict
from ..workloads import json_schema_subset
from ..workloads.api_verify import APIRowPlan, plan_api_row, run_artifacts_are_complete
from ..workloads.evaluators import _loads_or_decode_error
from ..workloads.matrix import MatrixManifest
from ..workloads.packs import resolve_workload
from ..workloads.schema import ToolCallSpec, WorkloadCategory
from ..workloads.verify import (
    BACKEND_OPENAI_API,
    RowSelection,
    RowStatus,
    RowVerification,
    VerifyError,
    select_entries,
)
from .config import ProviderSpec, VerifyProviderConfig
from .run import provider_output_dir
from .share import (
    CandidateRows,
    PrivateShare,
    ShareError,
    ShareVerdict,
    check_shares,
)
from .stats import (
    Comparison,
    PairedCounts,
    Verdict,
    compare,
    sign_test_p_value,
    significant,
)
from .tokens import ChatTokenizer, reconcile, render_lines

REPORT_SCHEMA_VERSION = "1"
REPORT_KIND = "llmtracefx.verify_provider_report"
REPORT_NAME = "verify_report.json"

DEFAULT_ALPHA = 0.05
DEFAULT_MARGIN = 0.05

CAVEAT = (
    "A verdict compares the answers these rows received in this run with "
    "the reference's. It detects a change in behaviour; it never proves "
    "which model or weights an endpoint serves."
)

PRIMARY_METRIC = "pass"
METRICS = (
    PRIMARY_METRIC,
    "request_succeeded",
    "not_truncated",
    "tool_call_triggered",
    "tool_call_schema_valid",
)
METRIC_DESCRIPTIONS = {
    "pass": "the row's own grader passed the answer; a provider error fails it",
    "request_succeeded": "the provider returned a complete answer, not an error",
    "not_truncated": "the answer did not stop at max_tokens (answered rows only)",
    "tool_call_triggered": "a tool_call row was answered with a tool call",
    "tool_call_schema_valid": (
        "the first tool call names a declared tool and its arguments satisfy "
        "that tool's schema; expected values are not checked"
    ),
}

#: Statuses whose artifact set carries the provider's answer. UNSUPPORTED
#: rows were never sent, and a pre-request FAILED row has no marker.
_EVIDENCE_STATUSES = frozenset(
    {RowStatus.COMPLETED, RowStatus.SKIPPED, RowStatus.FAILED, RowStatus.INCONCLUSIVE}
)


class VerifyProviderReportError(Exception):
    """The report cannot be built."""


class RowState(str, Enum):  # noqa: UP042 (str() must stay unchanged)
    TRUSTED = "trusted"
    MISSING = "missing"
    """No attempt was recorded for this row."""
    UNTRUSTED = "untrusted"
    """An attempt exists but fails integrity, identity or binding checks."""
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class RowEvidence:
    """What one trusted row says about one provider."""

    run_id: str
    status: RowStatus
    metrics: Mapping[str, bool | None]
    finish_reason_code: str | None
    failure_category: str | None
    response_model: str | None
    system_fingerprint: str | None
    response_provider: str | None
    """The upstream host a router said served the row."""
    route_headers: str | None
    """Region headers as ``name: value``, joined, or None when absent."""
    prompt_tokens: int | None
    cost_usd: float | None
    stream_rules_tripped: tuple[str, ...]
    collected_at: datetime | None
    """When the collector sent the request, or None when unreadable."""
    finished_at: datetime | None = None
    """When the collector saw the request finish, or None when unreadable."""
    failure_status: int | None = None
    """The HTTP status a failed request returned, or None when it recorded none."""


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        text = read_bounded_regular_text(path, MAX_EVIDENCE_ARTIFACT_BYTES)
        data = json.loads(text, parse_constant=reject_non_finite_json_constant)
    except (OSError, ArtifactReadError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _text(data: Mapping[str, Any], key: str) -> str | None:
    value = data.get(key)
    return value if isinstance(value, str) else None


def _route_headers(data: Mapping[str, Any]) -> str | None:
    headers = data.get("route_headers")
    if not isinstance(headers, dict):
        return None
    pairs = sorted(
        f"{name}: {value}"
        for name, value in headers.items()
        if isinstance(name, str) and isinstance(value, str)
    )
    return ", ".join(pairs) or None


def _timestamp(data: Mapping[str, Any], key: str) -> datetime | None:
    text = _text(data, key)
    if text is None:
        return None
    try:
        value = datetime.fromisoformat(text)
    except ValueError:
        return None
    return value if value.tzinfo is not None else None


def _finished_at(
    started: datetime | None, evidence: Mapping[str, Any]
) -> datetime | None:
    """The request's start plus the client's measured time to completion."""
    timeline = evidence.get("timeline")
    offset = timeline.get("completed_offset_ms") if isinstance(timeline, dict) else None
    if (
        started is None
        or isinstance(offset, bool)
        or not isinstance(offset, (int, float))
        or not 0 <= offset < 1e12
    ):
        return None
    try:
        return started + timedelta(milliseconds=offset)
    except OverflowError:
        return None


def _count(data: Mapping[str, Any], key: str) -> int | None:
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _first_call_fits_a_declared_schema(spec: ToolCallSpec, call: Any) -> bool:
    if not isinstance(call, dict):
        return False
    name, arguments = call.get("name"), call.get("arguments")
    if not isinstance(name, str) or not isinstance(arguments, str):
        return False
    tool = spec.tool(name)
    if tool is None:
        return False
    try:
        value = _loads_or_decode_error(
            arguments if arguments.strip() else "{}", strict=True
        )
        return isinstance(value, dict) and not json_schema_subset.validate(
            value, tool["parameters"]
        )
    except (json.JSONDecodeError, RecursionError):
        return False


def _row_evidence(
    plan: APIRowPlan,
    verification: RowVerification,
    evidence: Mapping[str, Any],
    *,
    tool_spec: ToolCallSpec | None,
) -> RowEvidence:
    status = verification.status
    succeeded = evidence.get("success") is True
    finish_code = _text(evidence, "finish_reason_code")

    graded: bool | None
    if status in (RowStatus.COMPLETED, RowStatus.SKIPPED):
        graded = (
            verification.outcome_success
            if isinstance(verification.outcome_success, bool)
            else None
        )
    elif status is RowStatus.FAILED:
        graded = False
    else:
        graded = None

    triggered: bool | None = None
    schema_valid: bool | None = None
    if tool_spec is not None and succeeded:
        calls = evidence.get("tool_calls")
        calls = calls if isinstance(calls, list) else []
        triggered = bool(calls)
        schema_valid = triggered and _first_call_fits_a_declared_schema(
            tool_spec, calls[0]
        )

    usage = evidence.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    cost = usage.get("cost_usd")
    failure = evidence.get("failure")
    try:
        conformance = stream_conformance_from_dict(evidence.get("stream_conformance"))
    except ValueError:
        conformance = None
    collected_at = _timestamp(evidence, "collected_at")

    return RowEvidence(
        run_id=plan.entry.run_id,
        status=status,
        metrics={
            "pass": graded,
            "request_succeeded": succeeded,
            "not_truncated": (finish_code != "length") if succeeded else None,
            "tool_call_triggered": triggered,
            "tool_call_schema_valid": schema_valid,
        },
        finish_reason_code=finish_code if succeeded else None,
        failure_category=(
            _text(failure, "category") if isinstance(failure, dict) else None
        ),
        response_model=_text(evidence, "response_model"),
        system_fingerprint=_text(evidence, "system_fingerprint"),
        response_provider=_text(evidence, "response_provider"),
        route_headers=_route_headers(evidence),
        prompt_tokens=_count(usage, "prompt_tokens"),
        cost_usd=(
            float(cost)
            if isinstance(cost, (int, float)) and not isinstance(cost, bool)
            else None
        ),
        stream_rules_tripped=() if conformance is None else conformance.tripped,
        collected_at=collected_at,
        finished_at=_finished_at(collected_at, evidence),
        failure_status=(
            _count(failure, "status_code") if isinstance(failure, dict) else None
        ),
    )


def load_row(
    plan: APIRowPlan, *, manifest: MatrixManifest
) -> tuple[RowState, RowEvidence | None]:
    """Classify one planned row and read its evidence when trusted."""
    if plan.unsupported:
        return RowState.UNSUPPORTED, None
    if plan.path_rejected or not plan.verification_path.exists():
        return RowState.MISSING, None
    entry = plan.entry
    try:
        verification = RowVerification.read_json(plan.verification_path)
    except (OSError, UnicodeError, json.JSONDecodeError, VerifyError):
        return RowState.UNTRUSTED, None
    run_dir = plan.verification_path.parent
    if not (
        plan.binding_hash is not None
        and verification.status in _EVIDENCE_STATUSES
        and verification.backend == BACKEND_OPENAI_API
        and verification.run_id == entry.run_id
        and verification.verified_prompt_hash == entry.prompt.prompt_hash
        and verification.workload_version == entry.workload_version
        and verification.run_binding_hash == plan.binding_hash
        and artifact_set_is_complete(plan.collection_dir)
        and run_artifacts_are_complete(run_dir, expected_run_id=entry.run_id)
    ):
        return RowState.UNTRUSTED, None
    evidence = _read_json_object(plan.collection_dir / "api_evidence.json")
    if evidence is None or evidence.get("run_id") != entry.run_id:
        return RowState.UNTRUSTED, None
    tool_spec: ToolCallSpec | None = None
    if entry.category == WorkloadCategory.TOOL_CALL.value:
        try:
            spec = resolve_workload(entry.workload_id, manifest.workload_pack).spec
        except KeyError:
            return RowState.UNTRUSTED, None
        tool_spec = spec if isinstance(spec, ToolCallSpec) else None
    return RowState.TRUSTED, _row_evidence(
        plan, verification, evidence, tool_spec=tool_spec
    )


@dataclass(frozen=True)
class ProviderEvidence:
    spec: ProviderSpec
    states: Mapping[str, RowState]
    rows: Mapping[str, RowEvidence]
    """Trusted rows by run id."""

    def summary(self, *, role: str) -> dict[str, Any]:
        state_counts = Counter(state.value for state in self.states.values())
        rows = list(self.rows.values())
        metrics: dict[str, Any] = {}
        for metric in METRICS:
            values = [row.metrics[metric] for row in rows]
            observed = [value for value in values if value is not None]
            if observed:
                metrics[metric] = {
                    "n": len(observed),
                    "successes": sum(observed),
                    "rate": round(sum(observed) / len(observed), 6),
                }
        costs = [row.cost_usd for row in rows if row.cost_usd is not None]
        return {
            "label": self.spec.label,
            "role": role,
            "provider": self.spec.to_dict(),
            "rows": {
                state.value: state_counts.get(state.value, 0) for state in RowState
            },
            "statuses": dict(sorted(Counter(row.status.value for row in rows).items())),
            "metrics": metrics,
            "finish_reasons": _tally(
                row.finish_reason_code or "unrecognized"
                for row in rows
                if row.metrics["request_succeeded"]
            ),
            "failure_categories": _tally(
                row.failure_category or "unknown"
                for row in rows
                if not row.metrics["request_succeeded"]
            ),
            "http_statuses": _tally(
                NO_STATUS if row.failure_status is None else str(row.failure_status)
                for row in rows
                if not row.metrics["request_succeeded"]
            ),
            "response_models": _tally(
                row.response_model or NOT_REPORTED for row in rows
            ),
            "served_by": _tally(row.response_provider or NOT_REPORTED for row in rows),
            "system_fingerprints": _tally(
                row.system_fingerprint or NOT_REPORTED for row in rows
            ),
            "route_headers": _tally(row.route_headers or NOT_REPORTED for row in rows),
            "stream_rules_tripped": _tally(
                rule for row in rows for rule in row.stream_rules_tripped
            ),
            "reported_cost_usd": round(sum(costs), 6) if costs else None,
            "rows_reporting_cost": len(costs),
        }


NOT_REPORTED = "not reported"
#: A failed request with no HTTP status: no response, or one that broke
#: after a 200.
NO_STATUS = "none"

#: Summary tallies of where each row was served, as the responses claim,
#: and how ``render_text`` titles them.
_SERVING_TALLIES: tuple[tuple[str, str], ...] = (
    ("served_by", "served by"),
    ("system_fingerprints", "system_fingerprint"),
    ("route_headers", "route"),
)


def _tally(values: Any) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _prompt_token_agreement(
    candidate: ProviderEvidence, reference: ProviderEvidence
) -> dict[str, Any]:
    """How the candidate's prompt token counts differ from the reference's.

    The same prompt sent to the same model through the same chat template
    tokenizes to the same count, so a persistent difference points at a
    different tokenizer, template or injected system text.
    """
    differences = [
        cand.prompt_tokens - ref.prompt_tokens
        for run_id, cand in candidate.rows.items()
        if (ref := reference.rows.get(run_id)) is not None
        and cand.prompt_tokens is not None
        and ref.prompt_tokens is not None
    ]
    if not differences:
        return {"pairs": 0}
    return {
        "pairs": len(differences),
        "equal": sum(1 for value in differences if value == 0),
        "differ": sum(1 for value in differences if value != 0),
        "median_difference": statistics.median(differences),
        "min_difference": min(differences),
        "max_difference": max(differences),
    }


def paired_counts(
    candidate: ProviderEvidence, reference: ProviderEvidence, metric: str
) -> PairedCounts:
    """The paired table of ``metric`` over rows both sides answered."""
    pairs: list[tuple[bool, bool]] = []
    for run_id, cand in candidate.rows.items():
        ref = reference.rows.get(run_id)
        if ref is None:
            continue
        cand_value, ref_value = cand.metrics[metric], ref.metrics[metric]
        if cand_value is not None and ref_value is not None:
            pairs.append((cand_value, ref_value))
    return PairedCounts.from_pairs(pairs)


def by_category(
    candidate: ProviderEvidence,
    reference: ProviderEvidence,
    *,
    category_of: Mapping[str, str],
) -> list[dict[str, Any]]:
    """The primary metric's paired table per workload category.

    For diagnosis only: no verdict, and the sign test is not corrected for
    the number of categories.
    """
    pairs: dict[str, list[tuple[bool, bool]]] = {}
    for run_id, cand in candidate.rows.items():
        ref = reference.rows.get(run_id)
        if ref is None:
            continue
        cand_value, ref_value = (
            cand.metrics[PRIMARY_METRIC],
            ref.metrics[PRIMARY_METRIC],
        )
        if cand_value is not None and ref_value is not None:
            pairs.setdefault(category_of[run_id], []).append((cand_value, ref_value))
    breakdown: list[dict[str, Any]] = []
    for category, observed in sorted(pairs.items()):
        counts = PairedCounts.from_pairs(observed)
        discordant = counts.candidate_only + counts.reference_only
        breakdown.append(
            {
                "category": category,
                "pairs": counts.n,
                "counts": counts.to_dict(),
                "difference": (
                    None if counts.difference is None else round(counts.difference, 6)
                ),
                "sign_test_p_value": significant(
                    sign_test_p_value(
                        max(counts.candidate_only, counts.reference_only), discordant
                    )
                ),
            }
        )
    return breakdown


def collect_evidence(
    config: VerifyProviderConfig,
    manifest: MatrixManifest,
    *,
    manifest_dir: Path,
    matrix_path: Path,
    output_dir: Path,
    selection: RowSelection,
) -> tuple[ProviderEvidence, ...]:
    entries = select_entries(manifest, selection)
    collected: list[ProviderEvidence] = []
    for spec in config.providers:
        directory = provider_output_dir(output_dir, spec.label)
        states: dict[str, RowState] = {}
        rows: dict[str, RowEvidence] = {}
        for entry in entries:
            # No environment: the expected hash never depends on a key,
            # and a report must not need one.
            plan = plan_api_row(
                entry,
                manifest_dir=manifest_dir,
                matrix_path=matrix_path,
                output_dir=directory,
                binding=spec.binding,
                environ={},
                workload_pack=manifest.workload_pack,
            )
            state, row = load_row(plan, manifest=manifest)
            states[entry.run_id] = state
            if row is not None:
                rows[entry.run_id] = row
        collected.append(ProviderEvidence(spec=spec, states=states, rows=rows))
    return tuple(collected)


def build_report(
    config: VerifyProviderConfig,
    manifest: MatrixManifest,
    *,
    manifest_dir: Path,
    matrix_path: Path,
    output_dir: Path,
    selection: RowSelection,
    alpha: float = DEFAULT_ALPHA,
    margin: float = DEFAULT_MARGIN,
    tokenizer: ChatTokenizer | None = None,
    share: PrivateShare | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Compare every candidate with the reference, row by row.

    With a ``tokenizer``, each provider's reported prompt tokens are also
    set beside the count of that tokenizer and its chat template. With an
    opened private ``share``, each candidate's public and private
    workloads are compared too; ``seed`` drives any random splits drawn.
    """
    evidence = collect_evidence(
        config,
        manifest,
        manifest_dir=manifest_dir,
        matrix_path=matrix_path,
        output_dir=output_dir,
        selection=selection,
    )
    reference, candidates = evidence[0], evidence[1:]
    family = len(candidates)
    category_of = {entry.run_id: entry.category for entry in manifest.entries}
    comparisons: list[dict[str, Any]] = []
    for candidate in candidates:
        results: dict[str, Comparison] = {
            metric: compare(
                paired_counts(candidate, reference, metric),
                alpha=alpha,
                margin=margin,
                comparisons=family,
            )
            for metric in METRICS
        }
        comparisons.append(
            {
                "candidate": candidate.spec.label,
                "verdict": results[PRIMARY_METRIC].verdict.value,
                "metrics": {
                    metric: result.to_dict()
                    for metric, result in results.items()
                    if result.counts.n
                },
                "prompt_tokens": _prompt_token_agreement(candidate, reference),
                "by_category": by_category(
                    candidate, reference, category_of=category_of
                ),
            }
        )
    verdicts = {item["verdict"] for item in comparisons}
    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "caveat": CAVEAT,
        "model_id": manifest.model_id,
        "rows_selected": len(next(iter(evidence)).states),
        "reference": config.reference,
        "sampling": config.sampling.to_dict(),
        "alpha": alpha,
        "margin": margin,
        "correction": "bonferroni across candidates",
        "primary_metric": PRIMARY_METRIC,
        "metric_definitions": dict(METRIC_DESCRIPTIONS),
        "providers": [
            reference.summary(role="reference"),
            *(candidate.summary(role="candidate") for candidate in candidates),
        ],
        "comparisons": comparisons,
        "degraded": Verdict.DEGRADED.value in verdicts,
    }
    if tokenizer is not None:
        report["tokenizer_reconciliation"] = reconcile(
            evidence,
            tokenizer,
            manifest=manifest,
            manifest_dir=manifest_dir,
            withheld=(
                frozenset()
                if share is None
                else frozenset(
                    entry.run_id
                    for entry in manifest.entries
                    if entry.workload_id in share.private
                )
            ),
        )
    if share is not None:
        report["private_share"] = _private_share(
            share,
            reference,
            candidates,
            manifest=manifest,
            alpha=alpha,
            seed=new_seed() if seed is None else seed,
        )
    return report


def new_seed() -> int:
    """A seed drawn from the operating system, recorded so a report can be rerun."""
    return random.SystemRandom().randrange(1 << 53)


def _private_share(
    share: PrivateShare,
    reference: ProviderEvidence,
    candidates: Sequence[ProviderEvidence],
    *,
    manifest: MatrixManifest,
    alpha: float,
    seed: int,
) -> dict[str, Any]:
    committed = share.commitment
    sent = [
        row.collected_at
        for provider in (reference, *candidates)
        for row in provider.rows.values()
        if row.collected_at is not None
    ]
    # Names no row, since the first one sent may be private.
    if sent and min(sent) < committed.created_at:
        raise ShareError(
            f"the commitment was made at {committed.created_at.isoformat()}, "
            f"after the first row was sent at {min(sent).isoformat()}; a split "
            "chosen after answers were seen proves nothing, so commit before "
            "the run"
        )
    workload_of = {entry.run_id: entry.workload_id for entry in manifest.entries}
    rows: list[CandidateRows] = []
    for candidate in candidates:
        pairs: dict[str, list[tuple[bool, bool]]] = {}
        graded: dict[str, list[bool]] = {}
        for run_id, ref in reference.rows.items():
            ref_value = ref.metrics[PRIMARY_METRIC]
            if ref_value is None:
                continue
            cand = candidate.rows.get(run_id)
            cand_value = None if cand is None else cand.metrics[PRIMARY_METRIC]
            workload = workload_of[run_id]
            graded.setdefault(workload, []).append(cand_value is not None)
            if cand_value is not None:
                pairs.setdefault(workload, []).append((cand_value, ref_value))
        rows.append(
            CandidateRows(label=candidate.spec.label, pairs=pairs, graded=graded)
        )
    checked = check_shares(rows, share.private, alpha=alpha, seed=seed)
    comparisons: list[dict[str, Any]] = checked["comparisons"]
    return {
        "commitment": committed.commitment,
        "matrix_sha256": committed.matrix_sha256,
        "committed_at": committed.created_at.isoformat(),
        "workloads": committed.workloads,
        "private_workloads": committed.private_workloads,
        "metric": PRIMARY_METRIC,
        "method": (
            "sum over private workloads of the candidate's passes minus the "
            "reference's, one-sided p-value over the choices of which "
            "workloads are private"
        ),
        "coverage_method": (
            "the same test on the rows the reference graded and the candidate "
            "did not, one-sided for more of them on the private share"
        ),
        "level": checked["level"],
        "tests": checked["tests"],
        "correction": (
            "bonferroni across the pass test of every candidate and the "
            "coverage test of every candidate that left a row ungraded"
        ),
        "seed": seed,
        "comparisons": comparisons,
        "public_better": [
            item["candidate"]
            for item in comparisons
            if item["verdict"] == ShareVerdict.PUBLIC_BETTER.value
        ],
        "public_better_coverage": [
            item["candidate"]
            for item in comparisons
            if item["coverage"]["verdict"] == ShareVerdict.PUBLIC_BETTER.value
        ],
    }


def write_report(report: Mapping[str, Any], output_dir: Path) -> Path:
    path = output_dir / REPORT_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:+.1f} pp"


def _row_columns(rows: Mapping[str, Any] | None) -> str:
    """One right-aligned column per row state, the header when ``rows`` is None.

    Looping over the states keeps the table in step with ``RowState``. It
    also avoids naming the ``trusted`` key, which CodeQL's secret heuristic
    reads as a credential.
    """
    return " ".join(
        f"{state.value if rows is None else rows[state.value]:>{max(7, len(state.value))}}"
        for state in RowState
    )


def _printable(text: str) -> str:
    """``text`` with control characters escaped, safe to print to a terminal."""
    return "".join(
        char if char.isprintable() else char.encode("unicode_escape").decode("ascii")
        for char in text
    )


def _most_common(tally: Mapping[str, int], *, shown: int = 3) -> str:
    ranked = sorted(tally.items(), key=lambda item: (-item[1], item[0]))
    text = ", ".join(
        f"{_printable(value)} ({count})" for value, count in ranked[:shown]
    )
    hidden = len(ranked) - shown
    return text + (f", {hidden} more" if hidden > 0 else "")


def _serving_lines(providers: Any) -> list[str]:
    lines: list[str] = []
    for provider in providers:
        parts = [
            f"{title} {_most_common(provider[key])}"
            for key, title in _SERVING_TALLIES
            if set(provider[key]) - {NOT_REPORTED}
        ]
        if parts:
            lines.append(f"    {provider['label']}: " + "; ".join(parts))
    return ["", "  as reported by the responses:", *lines] if lines else []


def _status_text(status: str) -> str:
    return "no HTTP status" if status == NO_STATUS else f"HTTP {status}"


def _failure_lines(providers: Any) -> list[str]:
    lines = [
        f"    {provider['label']}: {sum(provider['failure_categories'].values())}; "
        f"{_most_common(provider['failure_categories'])}; "
        + _most_common(
            {
                _status_text(status): count
                for status, count in provider["http_statuses"].items()
            }
        )
        for provider in providers
        if provider["failure_categories"]
    ]
    return ["", "  failed requests:", *lines] if lines else []


def _category_lines(breakdown: Sequence[Mapping[str, Any]]) -> list[str]:
    if len(breakdown) < 2:
        return []
    width = max(len(item["category"]) for item in breakdown)
    return [
        f"    {PRIMARY_METRIC} by category, without a verdict or correction:",
        *(
            f"      {_printable(item['category']):<{width}} "
            f"{_percent(item['difference']):>10} over {item['pairs']} pairs, "
            f"sign test p={item['sign_test_p_value']:.4g}"
            for item in breakdown
        ),
    ]


def render_text(report: Mapping[str, Any]) -> str:
    lines = [
        f"verify-provider: {report['rows_selected']} row(s), reference "
        f"'{report['reference']}', margin {report['margin'] * 100:.1f} pp, "
        f"alpha {report['alpha']} ({report['correction']})",
        "",
        f"  {'provider':<28} {_row_columns(None)} {'pass':>12}",
    ]
    for provider in report["providers"]:
        passed = provider["metrics"].get(PRIMARY_METRIC)
        pass_text = "n/a" if passed is None else f"{passed['successes']}/{passed['n']}"
        label = provider["label"] + (
            " (ref)" if provider["role"] == "reference" else ""
        )
        lines.append(f"  {label:<28} {_row_columns(provider['rows'])} {pass_text:>12}")
    lines.extend(_serving_lines(report["providers"]))
    lines.extend(_failure_lines(report["providers"]))
    if "tokenizer_reconciliation" in report:
        lines.extend(render_lines(report["tokenizer_reconciliation"], _printable))
    for item in report["comparisons"]:
        lines.append("")
        lines.append(f"  {item['candidate']} vs {report['reference']}:")
        if PRIMARY_METRIC not in item["metrics"]:
            lines.append(
                f"   *{PRIMARY_METRIC:<24} no row has a trusted answer from both: "
                f"{item['verdict']}"
            )
        for metric, result in item["metrics"].items():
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
            lines.append(
                f"   {marker}{metric:<24} {_percent(result['difference']):>10} "
                f"over {result['pairs']} pairs, "
                f"{result['confidence'] * 100:.1f}% {interval_text}, sign test "
                f"p={result['sign_test_p_value']:.4g}: {result['verdict']}{note}"
            )
        tokens = item["prompt_tokens"]
        if tokens["pairs"]:
            lines.append(
                f"    prompt tokens: {tokens['equal']}/{tokens['pairs']} equal to "
                f"the reference, median difference {tokens['median_difference']}"
            )
        lines.extend(_category_lines(item["by_category"]))
    if "private_share" in report:
        lines.extend(_share_lines(report["private_share"]))
    if report.get("imported_provider_checks"):
        lines.extend(_imported_check_lines(report["imported_provider_checks"]))
    lines.extend(["", f"  * primary metric. {report['caveat']}"])
    return "\n".join(lines)


def _rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _imported_check_lines(entries: Sequence[Mapping[str, Any]]) -> list[str]:
    header = (
        "  imported vendor verifier results (not measured by LLMTraceFX; not "
        "paired with these rows or tested):"
    )
    lines = ["", header]
    for entry in entries:
        check = entry["check"]
        counts = {name: item["value"] for name, item in check["counts"].items()}
        lines.append(
            f"    {_printable(check['provider'])}, {_printable(check['model'])} "
            f"({check['source']['tool']}, "
            f"{_printable(entry['artifact']['filename'])} "
            f"{entry['artifact']['sha256'][:12]}): {counts['requests']} requests, "
            f"{counts['failure_count']} failed; {counts['finish_tool_calls']} "
            "tool-call answers, schema accuracy "
            f"{_rate(check['metrics']['schema_accuracy']['value'])}; completeness "
            f"{check['completeness']['status']}"
        )
        reference = check["reference"]
        if reference is not None:
            metrics = {
                name: item["value"] for name, item in reference["metrics"].items()
            }
            excluded = sum(reference["no_finish_reason"].values())
            lines.append(
                f"      against {_printable(reference['model'])}: "
                f"{reference['paired_rows']} rows paired, "
                f"{reference['compared_pairs']} compared ({excluded} without a "
                "finish reason); tool-call precision "
                f"{_rate(metrics['tool_call_precision'])}, recall "
                f"{_rate(metrics['tool_call_recall'])}, F1 "
                f"{_rate(metrics['tool_call_f1'])}"
            )
        lines.extend(f"      note: {_printable(note)}" for note in check["notes"])
    return lines


def _share_side(side: Mapping[str, Any]) -> str:
    return (
        f"{_percent(side['difference'])} over {side['pairs']} pairs in "
        f"{side['workloads']} workload(s)"
    )


def _share_test_text(item: Mapping[str, Any], share: Mapping[str, Any]) -> str:
    if item["verdict"] == ShareVerdict.TOO_FEW_WORKLOADS.value:
        return (
            f"; no split of these workloads reaches p <= {share['level']:.4g} "
            f"(smallest p={item['smallest_p_value']:.4g})"
        )
    if item["p_value"] is None:
        return ""
    method = (
        "every split counted"
        if item["method"] == "exact"
        else f"{item['draws']} random splits, seed {share['seed']}"
    )
    return f"; p={item['p_value']:.4g} ({method})"


def _coverage_side(side: Mapping[str, Any]) -> str:
    return (
        f"{side['ungraded']} of {side['rows']} rows in {side['workloads']} "
        "workload(s)"
    )


def _share_lines(share: Mapping[str, Any]) -> list[str]:
    lines = [
        "",
        f"  private share: {share['private_workloads']} of {share['workloads']} "
        f"workloads, commitment {share['commitment'][:12]}, level "
        f"{share['level']:.4g} for each of {share['tests']} test(s) on "
        f"{share['metric']}:",
    ]
    for item in share["comparisons"]:
        lines.append(
            f"    {item['candidate']}: {item['verdict']}; public "
            f"{_share_side(item['public'])}, private {_share_side(item['private'])}"
            + _share_test_text(item, share)
        )
        coverage = item["coverage"]
        if coverage["verdict"] == ShareVerdict.ALL_GRADED.value:
            lines.append(
                "      coverage: all_graded; every row the reference graded "
                "was graded"
            )
        else:
            lines.append(
                f"      coverage: {coverage['verdict']}; ungraded public "
                f"{_coverage_side(coverage['public'])}, private "
                f"{_coverage_side(coverage['private'])}"
                + _share_test_text(coverage, share)
            )
    return lines
