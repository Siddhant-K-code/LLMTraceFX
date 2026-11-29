"""Client and server token reconciliation, and cost per token, for sweep points.

Every rate here is synthetic.
"""

from __future__ import annotations

from typing import Any

import pytest
from _tokenizer_fakes import ByteLevel

from llmtracefx.optimizer.compare.pricing import (
    PRICING_MANIFEST_SCHEMA_VERSION,
    PricingEntry,
    PricingManifest,
)
from llmtracefx.optimizer.load.api_worker import (
    CLIENT_TOKENIZER_FIELD_PROVENANCE,
    ROW_FIELD_PROVENANCE,
    ApiRequestSpec,
    RequestRow,
    client_token_counts,
)
from llmtracefx.optimizer.load.token_accounting import (
    cost_summary,
    resolve_pricing,
    token_reconciliation,
)

PROVENANCE = {**ROW_FIELD_PROVENANCE, **CLIENT_TOKENIZER_FIELD_PROVENANCE}


def _row(index: int, success: bool = True, **fields: Any) -> RequestRow:
    return RequestRow(
        index=index,
        sent=True,
        dispatched_offset_s=0.0,
        completed_offset_s=0.1,
        success=success,
        **fields,
    )


def _entry(**overrides: Any) -> PricingEntry:
    payload: dict[str, Any] = {
        "entry_id": "example",
        "provider": "openai-compatible",
        "model_id": "fake-model",
        "currency": "USD",
        "effective_at": "2026-01-01",
        "source": "illustrative example",
        "rates_are_illustrative": True,
        "input_per_million": 1.0,
        "output_per_million": 4.0,
    }
    payload.update(overrides)
    return PricingEntry.from_dict(payload)


def _pricing(entry: PricingEntry | None = None) -> Any:
    manifest = PricingManifest(
        schema_version=PRICING_MANIFEST_SCHEMA_VERSION,
        currency="USD",
        entries=(entry or _entry(),),
    )
    return resolve_pricing(
        manifest,
        "a" * 64,
        provider="openai-compatible",
        model_id="fake-model",
        model_revision=None,
    )


def test_reconciliation_keeps_both_counts_and_never_fills_one_from_the_other() -> None:
    rows = [
        _row(
            0,
            prompt_tokens=12,
            output_tokens=5,
            client_prompt_tokens=2,
            client_output_tokens=5,
        ),
        _row(
            1,
            prompt_tokens=14,
            output_tokens=6,
            client_prompt_tokens=4,
            client_output_tokens=4,
        ),
        _row(2, prompt_tokens=10, client_prompt_tokens=1, client_output_tokens=3),
        _row(3, client_output_tokens=2),
        # Streamed reasoning: the server count includes it, the client's does not.
        _row(
            4,
            prompt_tokens=9,
            output_tokens=40,
            client_prompt_tokens=1,
            client_output_tokens=3,
            reasoning_delta_count=5,
        ),
        # Hidden reasoning: reported in usage but never streamed.
        _row(
            5,
            prompt_tokens=9,
            output_tokens=60,
            client_prompt_tokens=1,
            client_output_tokens=10,
            reasoning_tokens=50,
        ),
        _row(6, success=False, output_tokens=1, client_output_tokens=9),
    ]
    result = token_reconciliation(rows, PROVENANCE)

    output = result["output"]
    assert output["client_provenance"] == "tokenizer_exact"
    assert output["server_provenance"] == "provider_reported"
    assert output["requests"] == 6
    assert output["both_counted"] == 2
    assert output["client_only"] == 2
    assert output["server_only"] == 0
    assert output["not_comparable"] == 2
    assert output["client_total"] == 9
    assert output["server_total"] == 11
    assert output["server_minus_client_total"] == 2
    assert output["requests_differing"] == 1
    assert output["server_minus_client_per_request"] == {
        "min": 0,
        "median": 1.0,
        "max": 2,
        "mean": 1.0,
    }

    prompt = result["prompt"]
    assert prompt["both_counted"] == 5
    assert prompt["neither"] == 1
    assert prompt["server_minus_client_total"] == 45
    assert "chat template" in prompt["note"]


def test_reconciliation_without_any_pair_reports_no_totals() -> None:
    result = token_reconciliation([_row(0, client_output_tokens=3)], PROVENANCE)
    assert result["output"]["client_only"] == 1
    assert result["output"]["client_total"] is None
    assert result["output"]["server_minus_client_per_request"] is None


def test_cost_per_token_from_provider_usage() -> None:
    rows = [
        _row(0, prompt_tokens=1000, output_tokens=250, client_output_tokens=1),
        _row(1, prompt_tokens=1000, output_tokens=250),
        _row(2, success=False, prompt_tokens=10**6, output_tokens=10**6),
    ]
    cost = cost_summary(rows, _pricing())
    assert cost["status"] == "resolved"
    assert cost["token_basis"] == "provider_reported"
    assert cost["requests_costed"] == 2
    # 2000 input at 1/M plus 500 output at 4/M.
    assert cost["total"] == pytest.approx(0.004)
    assert cost["per_request"] == pytest.approx(0.002)
    assert cost["per_output_token"] == pytest.approx(0.004 / 500)
    assert cost["per_million_output_tokens"] == pytest.approx(8.0)
    assert cost["per_million_total_tokens"] == pytest.approx(1.6)
    assert cost["currency"] == "USD"
    assert cost["rates_are_illustrative"] is True


def test_cost_is_unresolved_when_any_request_lacks_usage() -> None:
    rows = [
        _row(0, prompt_tokens=1000, output_tokens=250),
        _row(1, output_tokens=250, client_prompt_tokens=7),
        _row(2, output_tokens=250),
    ]
    cost = cost_summary(rows, _pricing())
    assert cost["status"] == "unresolved"
    assert "total" not in cost
    assert len(cost["reasons"]) == 1
    assert cost["reasons"][0].startswith("2 request(s): ")


def test_cost_is_unresolved_without_a_pricing_entry() -> None:
    pricing = _pricing(_entry(model_id="another-model"))
    assert pricing.entry is None
    cost = cost_summary([_row(0, prompt_tokens=1, output_tokens=1)], pricing)
    assert cost["status"] == "unresolved"
    assert cost["currency"] is None
    assert "'fake-model'" in cost["reasons"][0]
    assert pricing.to_dict()["entry"] is None


def test_cost_without_succeeded_requests_is_unresolved() -> None:
    cost = cost_summary([_row(0, success=False)], _pricing())
    assert cost["status"] == "unresolved"
    assert cost["reasons"] == ["no succeeded measured request to cost"]


def test_client_counts_cover_every_message_and_the_answer() -> None:
    spec = ApiRequestSpec(
        prompt="third turn",
        system_prompt="be brief",
        history=(("user", "first"), ("assistant", "second kind")),
    )
    counts = client_token_counts(ByteLevel(), spec, "an answer")
    # "be"," brief" + "first" + "second"," ","kind" + "third"," turn".
    assert counts == (8, 2)
