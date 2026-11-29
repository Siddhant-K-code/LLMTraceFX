"""Client and server token reconciliation, and cost per token, for one sweep point.

Two counts of the same tokens can sit on a request row: the one the server
or provider reported (``prompt_tokens``, ``output_tokens``) and one this
client counted itself (``client_prompt_tokens``, ``client_output_tokens``).
:func:`token_reconciliation` reports both side by side with their
provenance labels and the difference between them. Neither count replaces
the other: a request where only one side has a count is counted as such,
never filled in from the other side.

inference-perf keeps both counts too, but its ``prompt_tokens`` and
``output_tokens`` take the server value and fall back to the client count
when the server sent none, and a switch picks which one its per-token
metrics divide by (``docs/metrics.md``, "Token Accounting and Provenance",
at commit c34e9562620e24581b77641d4a76ee3ada4eb1ec). Here there is no
fallback and no switch.

:func:`cost_summary` prices a point from provider-reported usage and a
pricing manifest entry, through :func:`..compare.cost.estimate_run_cost`.
Client counts never feed a cost. A point whose usage or pricing cannot
support an honest total is ``unresolved`` with its reasons, never zero.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..compare.cost import (
    MONETARY_BASIS,
    TOKENS_PER_RATE_UNIT,
    TokenUsage,
    estimate_run_cost,
)
from ..compare.pricing import PricingEntry, PricingError
from ..schema import MetricProvenance
from .api_worker import RequestRow

RECONCILIATION_BASIS = (
    "client counts beside server or provider reported counts for the same "
    "succeeded measured requests; neither side replaces the other"
)
_PROMPT_NOTE = (
    "the client counts the message text only, without the chat template or "
    "special tokens the server adds, so a positive difference is expected "
    "and measures that overhead"
)
_OUTPUT_NOTE = (
    "requests that streamed reasoning or reported reasoning tokens are not "
    "comparable: the server count includes reasoning tokens and the client "
    "counted the answer text only"
)

COST_RESOLVED = "resolved"
COST_UNRESOLVED = "unresolved"


def _succeeded(row: RequestRow) -> bool:
    return row.sent and row.client_error is None and row.success is True


def _difference_stats(values: Sequence[int]) -> dict[str, Any] | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = (
        float(ordered[middle])
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2
    )
    return {
        "min": ordered[0],
        "median": median,
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def _side(
    pairs: Sequence[tuple[int | None, int | None]],
    *,
    not_comparable: int,
    client_provenance: str | None,
    server_provenance: str | None,
    note: str,
) -> dict[str, Any]:
    both = [(c, s) for c, s in pairs if c is not None and s is not None]
    differences = [s - c for c, s in both]
    client_total = sum(c for c, _ in both)
    server_total = sum(s for _, s in both)
    return {
        "client_provenance": client_provenance,
        "server_provenance": server_provenance,
        "requests": len(pairs) + not_comparable,
        "both_counted": len(both),
        "client_only": sum(1 for c, s in pairs if c is not None and s is None),
        "server_only": sum(1 for c, s in pairs if c is None and s is not None),
        "neither": sum(1 for c, s in pairs if c is None and s is None),
        "not_comparable": not_comparable,
        "client_total": client_total if both else None,
        "server_total": server_total if both else None,
        "server_minus_client_total": server_total - client_total if both else None,
        "requests_differing": sum(1 for value in differences if value != 0),
        "server_minus_client_per_request": _difference_stats(differences),
        "note": note,
    }


def has_client_counts(rows: Sequence[RequestRow]) -> bool:
    return any(
        row.client_prompt_tokens is not None or row.client_output_tokens is not None
        for row in rows
    )


def token_reconciliation(
    rows: Sequence[RequestRow], field_provenance: Mapping[str, str]
) -> dict[str, Any]:
    """Both token counts for the succeeded rows in ``rows``, and how they differ.

    Totals and differences cover only requests where both sides counted.
    Requests with one side or none are counted, not filled in.
    """
    succeeded = [row for row in rows if _succeeded(row)]
    prompt = [(row.client_prompt_tokens, row.prompt_tokens) for row in succeeded]
    comparable = [
        row
        for row in succeeded
        if not row.reasoning_delta_count and not row.reasoning_tokens
    ]
    output = [(row.client_output_tokens, row.output_tokens) for row in comparable]
    return {
        "basis": RECONCILIATION_BASIS,
        "prompt": _side(
            prompt,
            not_comparable=0,
            client_provenance=field_provenance.get("client_prompt_tokens"),
            server_provenance=field_provenance.get("prompt_tokens"),
            note=_PROMPT_NOTE,
        ),
        "output": _side(
            output,
            not_comparable=len(succeeded) - len(comparable),
            client_provenance=field_provenance.get("client_output_tokens"),
            server_provenance=field_provenance.get("output_tokens"),
            note=_OUTPUT_NOTE,
        ),
    }


@dataclass(frozen=True)
class SweepPricing:
    """The pricing a sweep was asked to apply.

    ``entry`` is ``None`` when the manifest held no entry for the endpoint's
    provider and model; ``unresolved_reason`` then says so, and every point
    reports its cost as unresolved rather than leaving the block out.
    """

    manifest_sha256: str
    entry: PricingEntry | None
    unresolved_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        entry = self.entry
        return {
            "manifest_sha256": self.manifest_sha256,
            "entry": (
                None
                if entry is None
                else {
                    "entry_id": entry.entry_id,
                    "provider": entry.provider,
                    "model_id": entry.model_id,
                    "model_revision": entry.model_revision,
                    "currency": entry.currency,
                    "effective_at": entry.effective_at,
                    "source": entry.source,
                    "rates_are_illustrative": entry.rates_are_illustrative,
                    "entry_sha256": entry.content_sha256,
                }
            ),
            "unresolved_reason": self.unresolved_reason,
        }


def resolve_pricing(
    manifest: Any,
    manifest_sha256: str,
    *,
    provider: str | None,
    model_id: str,
    model_revision: str | None,
) -> SweepPricing:
    """Find the manifest entry for one endpoint. A missing entry is not an error."""
    entry = manifest.resolve(
        provider=provider, model_id=model_id, model_revision=model_revision
    )
    if entry is None:
        revision = "" if model_revision is None else f" revision {model_revision!r}"
        return SweepPricing(
            manifest_sha256=manifest_sha256,
            entry=None,
            unresolved_reason=(
                f"the pricing manifest has no entry for provider {provider!r} "
                f"model {model_id!r}{revision}"
            ),
        )
    return SweepPricing(manifest_sha256=manifest_sha256, entry=entry)


def _per(amount: float, tokens: int, scale: int = 1) -> float | None:
    if tokens <= 0:
        return None
    value = amount / tokens * scale
    return value if math.isfinite(value) else None


def _unresolved(reasons: Sequence[str], **extra: Any) -> dict[str, Any]:
    return {"status": COST_UNRESOLVED, "reasons": list(reasons), **extra}


def cost_summary(rows: Sequence[RequestRow], pricing: SweepPricing) -> dict[str, Any]:
    """Estimated cost of the succeeded rows in ``rows``, and cost per token.

    Uses provider-reported usage only. Any succeeded request whose cost
    cannot be estimated makes the point's total unresolved, with each
    reason and how many requests it applies to.
    """
    succeeded = [row for row in rows if _succeeded(row)]
    entry = pricing.entry
    common: dict[str, Any] = {
        "estimated": True,
        "monetary_basis": MONETARY_BASIS,
        "token_basis": MetricProvenance.PROVIDER_REPORTED.value,
        "requests_costed": len(succeeded),
        "scope": (
            "succeeded measured requests only; a provider may still bill "
            "failed requests, which are not costed here"
        ),
    }
    if entry is None:
        return _unresolved(
            [pricing.unresolved_reason or "no pricing entry"], currency=None, **common
        )
    common["currency"] = entry.currency
    common["pricing_entry_id"] = entry.entry_id
    common["rates_are_illustrative"] = entry.rates_are_illustrative
    if not succeeded:
        return _unresolved(["no succeeded measured request to cost"], **common)
    unavailable: Counter[str] = Counter()
    caveats: Counter[str] = Counter()
    total = 0.0
    for row in succeeded:
        try:
            usage = TokenUsage(
                prompt_tokens=row.prompt_tokens,
                completion_tokens=row.output_tokens,
                cached_prompt_tokens=row.cached_prompt_tokens,
                reasoning_tokens=row.reasoning_tokens,
            )
        except PricingError as exc:
            unavailable[str(exc)] += 1
            continue
        breakdown = estimate_run_cost(usage, entry)
        if breakdown.amount is None:
            unavailable.update(breakdown.reasons)
            continue
        caveats.update(breakdown.reasons)
        total += breakdown.amount
    if unavailable:
        return _unresolved(
            [f"{count} request(s): {reason}" for reason, count in unavailable.items()],
            **common,
        )
    prompt_tokens = sum(row.prompt_tokens or 0 for row in succeeded)
    output_tokens = sum(row.output_tokens or 0 for row in succeeded)
    return {
        "status": COST_RESOLVED,
        "reasons": [],
        "caveats": [f"{count} request(s): {text}" for text, count in caveats.items()],
        **common,
        "total": total,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "per_request": total / len(succeeded),
        "per_output_token": _per(total, output_tokens),
        "per_million_output_tokens": _per(total, output_tokens, TOKENS_PER_RATE_UNIT),
        "per_million_total_tokens": _per(
            total, prompt_tokens + output_tokens, TOKENS_PER_RATE_UNIT
        ),
        "per_token_note": (
            "per token values divide the whole cost, input included, by the "
            "provider-reported token count named, as inference-perf's price "
            "per million output tokens does"
        ),
    }
