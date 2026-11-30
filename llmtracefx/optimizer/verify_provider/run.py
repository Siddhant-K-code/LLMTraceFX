"""Plan and execute one verification: every provider answers every row.

Each provider's rows are written under ``<output>/providers/<label>/`` in
exactly the layout ``workloads run-api`` uses, through the same
``execute_api_row``, so resume, integrity sealing, credential refusal and
grading behave identically. Rows are interleaved (row 1 for every
provider, then row 2, ...) rather than run provider by provider, so drift
over the run's wall-clock time lands on every provider alike instead of
on whichever ran last.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from .._artifact_io import (
    MAX_EVIDENCE_ARTIFACT_BYTES,
    ArtifactReadError,
    read_bounded_regular_text,
)
from ..collectors.openai_api import (
    StreamingTransport,
    UrllibStreamingTransport,
    _contains_credential,
)
from ..workloads.api_budget import conservative_input_token_upper_bound
from ..workloads.api_verify import (
    APIRowPlan,
    APIRowResult,
    execute_api_row,
    plan_api_row,
    trusted_prior_record,
)
from ..workloads.matrix import MatrixEntry, MatrixManifest
from ..workloads.packs import resolve_workload
from ..workloads.schema import ToolCallSpec
from ..workloads.verify import RowSelection, select_entries
from .config import ProviderSpec, VerifyProviderConfig

PROVIDERS_DIR = "providers"

_MILLION = Decimal(1_000_000)

TransportFactoryFor = Callable[[ProviderSpec], Callable[[], StreamingTransport]]


def _default_transport_for(spec: ProviderSpec) -> Callable[[], StreamingTransport]:
    return UrllibStreamingTransport


def provider_output_dir(output_dir: Path, label: str) -> Path:
    return output_dir / PROVIDERS_DIR / label


@dataclass(frozen=True)
class ProviderPlan:
    """What running one provider would send, and what it could cost."""

    spec: ProviderSpec
    output_dir: Path
    rows: tuple[APIRowPlan, ...]
    pending: int
    """Supported rows that would send a request: not reusable by resume."""
    reusable: int
    """Supported rows resume would reuse without a request."""
    cost_upper_bound_usd: Decimal | None
    """Bound over ``pending`` rows; None when pricing is not configured
    and at least one row would send a request."""

    @property
    def unsupported(self) -> int:
        return sum(1 for row in self.rows if row.unsupported)

    @property
    def blockers(self) -> tuple[str, ...]:
        """Credential-free reasons rows cannot be sent, one per problem.

        A planner blocker is already worded to never echo a secret; the
        row id is withheld when the row was refused for its path.
        """
        seen: dict[str, None] = {}
        for row in self.rows:
            if row.unsupported or row.ready:
                continue
            for blocker in row.blockers:
                seen.setdefault(blocker, None)
        return tuple(seen)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.spec.label,
            "rows": len(self.rows),
            "unsupported": self.unsupported,
            "pending": self.pending,
            "reusable": self.reusable,
            "blockers": list(self.blockers),
            "cost_upper_bound_usd": (
                None
                if self.cost_upper_bound_usd is None
                else str(self.cost_upper_bound_usd)
            ),
        }


def _row_cost_upper_bound(
    plan: APIRowPlan,
    *,
    spec: ProviderSpec,
    manifest: MatrixManifest,
) -> Decimal | None:
    """Worst-case USD for one row, or None when it cannot be bounded."""
    if spec.pricing is None:
        return None
    try:
        prompt = read_bounded_regular_text(
            plan.prompt_path, MAX_EVIDENCE_ARTIFACT_BYTES
        )
        workload = resolve_workload(plan.entry.workload_id, manifest.workload_pack)
    except (OSError, ArtifactReadError, KeyError):
        return None
    tools = (
        workload.spec.openai_tools()
        if isinstance(workload.spec, ToolCallSpec)
        else None
    )
    input_tokens = conservative_input_token_upper_bound(
        prompt, spec.binding.system_prompt, tools=tools
    )
    return (
        Decimal(input_tokens) * spec.pricing.input_per_million
        + Decimal(plan.entry.max_tokens) * spec.pricing.output_per_million
    ) / _MILLION


def plan_provider(
    spec: ProviderSpec,
    entries: tuple[MatrixEntry, ...],
    *,
    manifest: MatrixManifest,
    manifest_dir: Path,
    matrix_path: Path,
    output_dir: Path,
    resume: bool,
    environ: Mapping[str, str],
) -> ProviderPlan:
    directory = provider_output_dir(output_dir, spec.label)
    rows = tuple(
        plan_api_row(
            entry,
            manifest_dir=manifest_dir,
            matrix_path=matrix_path,
            output_dir=directory,
            binding=spec.binding,
            environ=environ,
            workload_pack=manifest.workload_pack,
        )
        for entry in entries
    )
    pending = reusable = 0
    cost: Decimal | None = Decimal(0)
    for row in rows:
        if row.unsupported:
            continue
        if (
            resume
            and row.binding_hash is not None
            and trusted_prior_record(
                row.entry,
                output_dir=directory,
                verified_prompt_hash=row.entry.prompt.prompt_hash,
                binding_hash=row.binding_hash,
                workload_version=row.entry.workload_version,
                model_id=spec.binding.model_id,
            )
            is not None
        ):
            reusable += 1
            continue
        pending += 1
        row_cost = _row_cost_upper_bound(row, spec=spec, manifest=manifest)
        cost = None if cost is None or row_cost is None else cost + row_cost
    return ProviderPlan(
        spec=spec,
        output_dir=directory,
        rows=rows,
        pending=pending,
        reusable=reusable,
        cost_upper_bound_usd=cost,
    )


def plan_verification(
    config: VerifyProviderConfig,
    manifest: MatrixManifest,
    *,
    manifest_dir: Path,
    matrix_path: Path,
    output_dir: Path,
    selection: RowSelection,
    labels: tuple[str, ...] | None = None,
    resume: bool = True,
    environ: Mapping[str, str],
) -> tuple[ProviderPlan, ...]:
    """Plan every selected provider over the selected rows, offline."""
    entries = select_entries(manifest, selection)
    return tuple(
        plan_provider(
            spec,
            entries,
            manifest=manifest,
            manifest_dir=manifest_dir,
            matrix_path=matrix_path,
            output_dir=output_dir,
            resume=resume,
            environ=environ,
        )
        for spec in config.providers
        if labels is None or spec.label in labels
    )


def total_cost_upper_bound(plans: tuple[ProviderPlan, ...]) -> Decimal | None:
    total = Decimal(0)
    for plan in plans:
        if plan.pending == 0:
            continue
        if plan.cost_upper_bound_usd is None:
            return None
        total += plan.cost_upper_bound_usd
    return total


def _text_fields(value: Any, path: str) -> list[tuple[str, str]]:
    if isinstance(value, str):
        return [(path, value)]
    if isinstance(value, Mapping):
        return [
            item
            for key, inner in value.items()
            for item in _text_fields(inner, f"{path}.{key}" if path else str(key))
        ]
    if isinstance(value, (list, tuple)):
        return [
            item
            for index, inner in enumerate(value)
            for item in _text_fields(inner, f"{path}[{index}]")
        ]
    return []


def credential_exposure(
    config: VerifyProviderConfig,
    values: Mapping[str, str],
    *,
    environ: Mapping[str, str],
) -> str | None:
    """Name the first value that holds a configured credential, if any.

    ``values`` maps a description (such as ``--output-dir``) to the text.
    Provider labels are checked too, because each one becomes a directory
    name, and so is every text field of the providers file, because the
    plan and the report write them out. Fields are described by position,
    never by label, and the offending value is never returned.
    """
    checked = dict(values)
    for index, spec in enumerate(config.providers):
        checked[f"the label of provider #{index + 1}"] = spec.label
    for index, spec in enumerate(config.providers):
        fields = _text_fields(spec.to_dict(), "")
        fields.append(("endpoint", spec.binding.endpoint))
        if spec.binding.system_prompt is not None:
            fields.append(("system_prompt", spec.binding.system_prompt))
        for field, text in fields:
            if field != "label":
                checked[f"{field} of provider #{index + 1}"] = text
    for field, text in _text_fields(config.sampling.to_dict(), "sampling"):
        checked[field] = text
    for spec in config.providers:
        credential = environ.get(spec.binding.credential_env_var, "").strip()
        if not credential:
            continue
        for description, value in checked.items():
            if _contains_credential(value, credential):
                return description
    return None


def execute_verification(
    plans: tuple[ProviderPlan, ...],
    manifest: MatrixManifest,
    *,
    manifest_dir: Path,
    matrix_path: Path,
    resume: bool,
    environ: Mapping[str, str],
    transport_for: TransportFactoryFor = _default_transport_for,
    on_result: Callable[[ProviderSpec, APIRowResult], None] | None = None,
) -> dict[str, tuple[APIRowResult, ...]]:
    """Run every planned row, interleaved across providers."""
    results: dict[str, list[APIRowResult]] = {plan.spec.label: [] for plan in plans}
    if not plans:
        return {}
    for index in range(len(plans[0].rows)):
        for plan in plans:
            entry = plan.rows[index].entry
            result = execute_api_row(
                entry,
                manifest_dir=manifest_dir,
                matrix_path=matrix_path,
                output_dir=plan.output_dir,
                binding=plan.spec.binding,
                resume=resume,
                transport_factory=transport_for(plan.spec),
                environ=environ,
                workload_pack=manifest.workload_pack,
            )
            results[plan.spec.label].append(result)
            if on_result is not None:
                on_result(plan.spec, result)
    return {label: tuple(rows) for label, rows in results.items()}
