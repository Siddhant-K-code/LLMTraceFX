"""``verify-provider``: paired statistics, providers file, run and report.

Nothing here leaves the machine. Library tests inject fake transports, and
the CLI tests point every provider at a fake server on 127.0.0.1.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import shlex
import shutil
import string
import sys
from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist
from typing import Any

import pytest
from _k2vv_fixtures import record as k2vv_record
from _k2vv_fixtures import write_results as write_k2vv_results
from _load_fakes import API_KEY as SERVER_KEY
from _load_fakes import API_KEY_ENV as SERVER_KEY_ENV
from _load_fakes import fake_openai_server
from test_workloads_api_verify import (
    API_KEY,
    BAD_JSON_ANSWER,
    ENV_VAR,
    ENVIRON,
    GOOD_JSON_ANSWER,
    REFUND_TOOL_PACK,
    STRUCTURED_JSON_PROFILE_EXTRACTION,
    FakeResponse,
    answer_stream,
    build_manifest,
    tool_call_stream,
)

from llmtracefx.optimizer import cli
from llmtracefx.optimizer.collectors.openai_api import HTTPRequest
from llmtracefx.optimizer.verify_provider import changepoint
from llmtracefx.optimizer.verify_provider.changepoint import (
    ChangeVerdict,
    build_changepoint_report,
    detect_change,
    exact_p_value,
    render_changepoint_text,
    runs_needed,
    smallest_p_value,
)
from llmtracefx.optimizer.verify_provider.config import (
    VerifyProviderConfig,
    VerifyProviderConfigError,
)
from llmtracefx.optimizer.verify_provider.drift import (
    DriftVerdict,
    build_drift_report,
    drift_comparison,
    render_drift_text,
)
from llmtracefx.optimizer.verify_provider.report import build_report, render_text
from llmtracefx.optimizer.verify_provider.run import (
    credential_exposure,
    execute_verification,
    plan_verification,
    provider_output_dir,
    total_cost_upper_bound,
)
from llmtracefx.optimizer.verify_provider.stats import (
    EXACT_SIGN_TEST_TRIALS,
    PairedCounts,
    Verdict,
    compare,
    decide,
    paired_difference_interval,
    projected_pairs,
    sign_test_p_value,
)
from llmtracefx.optimizer.workloads import api_verify
from llmtracefx.optimizer.workloads.matrix import (
    DECODE_MODE_AUTOREGRESSIVE,
    MatrixManifest,
    generate_matrix,
    write_matrix,
)
from llmtracefx.optimizer.workloads.packs import WorkloadPack
from llmtracefx.optimizer.workloads.schema import ContextTier
from llmtracefx.optimizer.workloads.verify import RowSelection, RowStatus

# --- Statistics ---------------------------------------------------------------

Z95 = 1.959964

#: Newcombe (1998), Table III, method 10: (e, f, g, h) -> 95% interval for
#: (f - g) / n. The table prints four decimals.
NEWCOMBE_TABLE_III = [
    ((36, 12, 2, 0), (0.0569, 0.3404)),
    ((20, 12, 2, 16), (0.0562, 0.3292)),
    ((18, 12, 2, 18), (0.0562, 0.3290)),
    ((36, 14, 0, 0), (0.1528, 0.4167)),
    ((35, 14, 0, 1), (0.1461, 0.4175)),
    ((18, 14, 0, 18), (0.1441, 0.3963)),
    ((2, 97, 1, 0), (0.8721, 0.9854)),
    ((1, 97, 1, 1), (0.8736, 0.9850)),
    ((0, 29, 1, 0), (0.6666, 0.9882)),
    ((2, 98, 0, 0), (0.9178, 0.9945)),
    ((1, 98, 0, 1), (0.9171, 0.9916)),
    ((0, 30, 0, 0), (0.8395, 1.0)),
    ((54, 0, 0, 0), (-0.0664, 0.0664)),
    ((53, 0, 0, 1), (-0.0729, 0.0729)),
    ((30, 0, 0, 24), (-0.0358, 0.0358)),
    ((29, 0, 0, 25), (-0.0354, 0.0354)),
    ((28, 0, 0, 26), (-0.0352, 0.0352)),
    ((27, 0, 0, 27), (-0.0351, 0.0351)),
]


@pytest.mark.parametrize(("cells", "expected"), NEWCOMBE_TABLE_III)
def test_paired_interval_matches_newcombe_table_iii_method_10(cells, expected):
    interval = paired_difference_interval(PairedCounts(*cells), z=Z95)

    assert interval is not None
    # Four printed decimals, and (1, 97, 1, 1) differs by one in the last.
    assert interval[0] == pytest.approx(expected[0], abs=1.1e-4)
    assert interval[1] == pytest.approx(expected[1], abs=1.1e-4)


@pytest.mark.parametrize(
    ("interval", "verdict"),
    [
        ((-0.04, 0.04), Verdict.EQUIVALENT_WITHIN_MARGIN),
        ((-0.30, -0.06), Verdict.DEGRADED),
        ((0.06, 0.30), Verdict.EXCEEDS_REFERENCE),
        ((-0.06, 0.01), Verdict.INCONCLUSIVE),
        ((-0.05, 0.0), Verdict.INCONCLUSIVE),
        (None, Verdict.UNSUPPORTED),
    ],
)
def test_the_verdict_is_read_off_the_interval_against_the_margin(interval, verdict):
    assert decide(interval, margin=0.05) is verdict


def test_a_few_agreeing_rows_are_not_called_equivalent():
    result = compare(PairedCounts(3, 0, 0, 0), alpha=0.05, margin=0.05)

    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.projected_pairs is not None and result.projected_pairs > 3


def test_projected_pairs_is_the_smallest_table_that_decides_it():
    z = NormalDist().inv_cdf(0.95)

    def verdict(counts: PairedCounts, factor: int) -> Verdict:
        scaled = PairedCounts(
            counts.both * factor,
            counts.candidate_only * factor,
            counts.reference_only * factor,
            counts.neither * factor,
        )
        return decide(paired_difference_interval(scaled, z=z), margin=0.05)

    projected = projected_pairs(PairedCounts(20, 0, 0, 0), z=z, level=0.05, margin=0.05)
    assert projected == pytest.approx(52, abs=2)
    assert (
        verdict(PairedCounts(1, 0, 0, 0), projected) is Verdict.EQUIVALENT_WITHIN_MARGIN
    )
    assert verdict(PairedCounts(1, 0, 0, 0), projected - 1) is Verdict.INCONCLUSIVE

    # 8 pp worse than the reference over 50 pairs: more would show it degraded.
    worse = PairedCounts(40, 1, 5, 4)
    projected = projected_pairs(worse, z=z, level=0.05, margin=0.05)
    assert projected is not None and projected > worse.n
    assert verdict(worse, -(-projected // worse.n)) is Verdict.DEGRADED
    assert verdict(worse, (projected - 1) // worse.n) is Verdict.INCONCLUSIVE
    assert (
        projected_pairs(PairedCounts(40, 5, 1, 4), z=z, level=0.05, margin=0.05)
        == projected
    )

    # A difference exactly on the margin is never decided.
    assert (
        projected_pairs(PairedCounts(18, 0, 1, 1), z=z, level=0.05, margin=0.05) is None
    )


def test_bonferroni_widens_each_candidates_interval():
    counts = PairedCounts(40, 1, 2, 7)
    one = compare(counts, alpha=0.05, margin=0.05, comparisons=1)
    three = compare(counts, alpha=0.05, margin=0.05, comparisons=3)

    assert (one.confidence, three.confidence) == (0.9, pytest.approx(0.966667))
    assert one.interval is not None and three.interval is not None
    assert three.interval[0] < one.interval[0] and three.interval[1] > one.interval[1]


def test_a_difference_in_a_few_rows_needs_the_sign_test_too():
    # Three of three rows failing on the candidate put the interval past the
    # margin, but three coin flips land the same way one time in eight.
    result = compare(PairedCounts(0, 0, 3, 0), alpha=0.05, margin=0.05)

    assert decide(result.interval, margin=0.05) is Verdict.DEGRADED
    assert result.sign_test_p_value == 0.125
    assert result.verdict is Verdict.INCONCLUSIVE
    # Five of five is the first that both tests call: 1/32 <= 0.05.
    assert result.projected_pairs == 5
    assert compare(PairedCounts(0, 0, 5, 0), alpha=0.05, margin=0.05).verdict is (
        Verdict.DEGRADED
    )
    assert compare(PairedCounts(0, 5, 0, 0), alpha=0.05, margin=0.05).verdict is (
        Verdict.EXCEEDS_REFERENCE
    )


@pytest.mark.parametrize("candidates", [1, 2, 3])
@pytest.mark.parametrize("rows", [3, 8, 20])
def test_a_candidate_like_the_reference_is_called_different_at_most_alpha(
    candidates, rows
):
    """Exact, whatever the rows: alike, each discordant row is a fair coin."""
    alpha = 0.05
    for both in range(rows + 1):
        for neither in range(rows - both + 1):
            discordant = rows - both - neither
            chance = {Verdict.DEGRADED: 0.0, Verdict.EXCEEDS_REFERENCE: 0.0}
            for worse in range(discordant + 1):
                verdict = compare(
                    PairedCounts(both, discordant - worse, worse, neither),
                    alpha=alpha,
                    margin=0.05,
                    comparisons=candidates,
                ).verdict
                if verdict in chance:
                    chance[verdict] += math.comb(discordant, worse) / 2**discordant
            assert max(chance.values()) <= alpha / candidates


# --- Providers file -----------------------------------------------------------

LOCAL_ENDPOINT = "http://127.0.0.1:9/v1/chat/completions"
PRICE = {"input": 1, "output": 2}


def config_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema_version": 1,
        "model_id": "local/test-model",
        "sampling": {"temperature": 0, "seed": 7},
        "providers": [
            {
                "label": label,
                "provider": f"local-{label}",
                "endpoint": LOCAL_ENDPOINT,
                "api_key_env": ENV_VAR,
                "price_per_million": dict(PRICE),
            }
            for label in ("ref", "cand")
        ],
    }
    data.update(overrides)
    return data


def make_config(data: dict[str, Any] | None = None) -> VerifyProviderConfig:
    return VerifyProviderConfig.from_dict(data or config_dict(), environ=ENVIRON)


def test_the_reference_comes_first_and_every_provider_samples_alike():
    config = make_config(config_dict(reference="cand"))

    assert [spec.label for spec in config.providers] == ["cand", "ref"]
    assert [spec.label for spec in config.candidates] == ["ref"]
    assert {
        (spec.binding.temperature, spec.binding.seed) for spec in config.providers
    } == {(0.0, 7)}


def test_a_profile_supplies_the_endpoint_and_key_variable():
    data = config_dict()
    data["providers"][1] = {
        "label": "openrouter-deepinfra",
        "profile": "openrouter",
        "model_id": "z-ai/glm-5.3",
        "routing": {"order": ["deepinfra"], "allow_fallbacks": False},
    }
    spec = make_config(data).provider("openrouter-deepinfra")

    assert spec.binding.endpoint == "https://openrouter.ai/api/v1/chat/completions"
    assert spec.binding.credential_env_var == "OPENROUTER_API_KEY"
    assert spec.binding.extensions.routing is not None
    assert spec.binding.extensions.routing.order == ("deepinfra",)
    assert spec.pricing is None


def _drop(key: str) -> Callable[[dict[str, Any]], None]:
    return lambda data: data.pop(key)


def _set_provider(index: int, key: str, value: Any) -> Callable[[dict], None]:
    return lambda data: data["providers"][index].__setitem__(key, value)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda data: data["providers"].pop(), "at least two endpoints"),
        (_set_provider(1, "temperature", 0.7), "sampling is pinned once"),
        (_set_provider(1, "label", "ref"), "repeated: ref"),
        (_drop("sampling"), "sampling is required"),
        (lambda data: data.__setitem__("sampling", {"seed": 1}), "temperature is"),
        (lambda data: data.__setitem__("reference", "other"), "reference must be"),
        (lambda data: data.__setitem__("schema_version", 2), "schema_version"),
        (_set_provider(0, "label", "Ref/1"), "label must be"),
        (_set_provider(0, "price_per_million", {"input": 1}), "both input and"),
        (_set_provider(0, "price_per_million", {"input": -1, "output": 1}), ">= 0"),
        (_set_provider(0, "region", "eu"), "unknown key"),
        (lambda data: data["providers"][0].pop("endpoint"), "needs endpoint"),
    ],
)
def test_an_unusable_providers_file_is_refused(change, message):
    data = config_dict()
    change(data)

    with pytest.raises(VerifyProviderConfigError, match=message):
        make_config(data)


def test_a_key_pasted_into_an_endpoint_is_refused_without_echoing_it():
    data = config_dict()
    data["providers"][1]["endpoint"] = f"{LOCAL_ENDPOINT}?api_key={API_KEY}"

    with pytest.raises(VerifyProviderConfigError) as info:
        make_config(data)

    text = str(info.value)
    assert API_KEY not in text
    assert "api_key_env" in text and "--api-key-env" not in text


@pytest.mark.parametrize(
    ("change", "described"),
    [
        (_set_provider(1, "model_id", f"org/{API_KEY}"), "model_id of provider #2"),
        (_set_provider(1, "provider", API_KEY.lower()), "provider of provider #2"),
        (_set_provider(0, "model_revision", API_KEY), "model_revision of provider #1"),
        (
            _set_provider(1, "routing", {"order": [API_KEY]}),
            "routing.order[0] of provider #2",
        ),
        (
            lambda data: data.update(system_prompt=f"use {API_KEY}"),
            "system_prompt of provider #1",
        ),
    ],
)
def test_a_key_in_any_field_the_plan_or_report_writes_is_found(change, described):
    data = config_dict()
    change(data)
    config = make_config(data)

    assert credential_exposure(config, {}, environ=ENVIRON) == described
    assert credential_exposure(make_config(), {}, environ=ENVIRON) is None


def test_a_yaml_providers_file_without_pyyaml_names_the_extra(tmp_path, monkeypatch):
    path = tmp_path / "providers.yaml"
    path.write_text(json.dumps(config_dict()), encoding="utf-8")
    monkeypatch.setitem(sys.modules, "yaml", None)

    with pytest.raises(VerifyProviderConfigError, match=r"llmtracefx\[yaml\]"):
        VerifyProviderConfig.from_file(path, environ=ENVIRON)


# --- Run and report through fake transports ---------------------------------

TIERS = (ContextTier.TIER_2K, ContextTier.TIER_8K, ContextTier.TIER_16K)
SELECTION = RowSelection(
    run_ids=None,
    categories=None,
    context_tiers=None,
    decode_modes=frozenset({DECODE_MODE_AUTOREGRESSIVE}),
)
Bundle = tuple[MatrixManifest, Path, Path]


class Answers:
    """Answers each provider with its own stream and records who was asked."""

    def __init__(self, **responses: Callable[[], FakeResponse]) -> None:
        self.responses = responses
        self.sent: list[str] = []

    def __call__(self, spec: Any) -> Callable[[], Any]:
        answers = self

        class Transport:
            def open_stream(self, request: HTTPRequest) -> FakeResponse:
                answers.sent.append(spec.label)
                if spec.label not in answers.responses:
                    raise AssertionError(f"{spec.label} should not have been asked")
                return answers.responses[spec.label]()

        return Transport


def stream(answer: str) -> Callable[[], FakeResponse]:
    return lambda: FakeResponse(answer_stream(answer))


def unavailable() -> FakeResponse:
    return FakeResponse([b'{"error": "overloaded"}'], status_code=503)


def run(
    config: VerifyProviderConfig,
    bundle: Bundle,
    output_dir: Path,
    answers: Answers,
    *,
    labels: tuple[str, ...] | None = None,
) -> tuple[Any, dict[str, Any]]:
    manifest, manifest_dir, matrix_path = bundle
    plans = plan_verification(
        config,
        manifest,
        manifest_dir=manifest_dir,
        matrix_path=matrix_path,
        output_dir=output_dir,
        selection=SELECTION,
        labels=labels,
        environ=ENVIRON,
    )
    results = execute_verification(
        plans,
        manifest,
        manifest_dir=manifest_dir,
        matrix_path=matrix_path,
        resume=True,
        environ=ENVIRON,
        transport_for=answers,
    )
    return plans, results


def report(
    config: VerifyProviderConfig, bundle: Bundle, output_dir: Path, **options: Any
) -> dict[str, Any]:
    manifest, manifest_dir, matrix_path = bundle
    return build_report(
        config,
        manifest,
        manifest_dir=manifest_dir,
        matrix_path=matrix_path,
        output_dir=output_dir,
        selection=SELECTION,
        **options,
    )


@pytest.fixture
def bundle(tmp_path: Path) -> Bundle:
    return build_manifest(tmp_path, context_tiers=TIERS)


def by_label(document: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {provider["label"]: provider for provider in document["providers"]}


def test_a_candidate_failing_where_the_reference_passes_is_degraded(
    tmp_path, nine_rows
):
    answers = Answers(ref=stream(GOOD_JSON_ANSWER), cand=stream(BAD_JSON_ANSWER))
    plans, _ = run(make_config(), nine_rows, tmp_path / "out", answers)

    # Interleaved row by row, so drift over the run hits both alike.
    assert answers.sent == ["ref", "cand"] * 9
    assert [plan.pending for plan in plans] == [9, 9]

    document = report(make_config(), nine_rows, tmp_path / "out")
    providers = by_label(document)
    comparison = document["comparisons"][0]
    assert providers["ref"]["metrics"]["pass"]["successes"] == 9
    assert providers["cand"]["metrics"]["pass"]["successes"] == 0
    assert providers["cand"]["rows"]["trusted"] == 9
    assert comparison["verdict"] == Verdict.DEGRADED.value
    assert comparison["metrics"]["pass"]["counts"]["reference_only"] == 9
    assert comparison["metrics"]["pass"]["sign_test_p_value"] == pytest.approx(
        1 / 512, rel=1e-5
    )
    assert comparison["prompt_tokens"] == {
        "pairs": 9,
        "equal": 9,
        "differ": 0,
        "median_difference": 0,
        "min_difference": 0,
        "max_difference": 0,
    }
    assert document["degraded"] is True
    assert "*pass" in render_text(document)


def test_provider_errors_fail_the_row_and_are_retried_on_rerun(tmp_path, bundle):
    output_dir = tmp_path / "out"
    run(
        make_config(),
        bundle,
        output_dir,
        Answers(ref=stream(GOOD_JSON_ANSWER), cand=unavailable),
    )
    first = report(make_config(), bundle, output_dir)
    cand = by_label(first)["cand"]
    assert cand["statuses"] == {RowStatus.FAILED.value: 3}
    assert cand["metrics"]["request_succeeded"]["successes"] == 0
    failed = first["comparisons"][0]
    assert failed["metrics"]["request_succeeded"]["counts"]["reference_only"] == 3
    # Three rows failing the same way is one chance in eight: not degraded.
    assert failed["metrics"]["pass"]["sign_test_p_value"] == 0.125
    assert failed["verdict"] == Verdict.INCONCLUSIVE.value
    assert first["degraded"] is False
    assert cand["http_statuses"] == {"503": 3}
    assert by_label(first)["ref"]["http_statuses"] == {}
    text = render_text(first)
    assert "sign test p=0.125: inconclusive" in text
    assert "    cand: 3; http_status (3); HTTP 503 (3)" in text.splitlines()

    rerun = Answers(cand=stream(GOOD_JSON_ANSWER))
    plans, _ = run(make_config(), bundle, output_dir, rerun)

    assert [(plan.pending, plan.reusable) for plan in plans] == [(0, 3), (3, 0)]
    assert rerun.sent == ["cand"] * 3
    second = report(make_config(), bundle, output_dir)
    comparison = second["comparisons"][0]
    assert comparison["verdict"] == Verdict.INCONCLUSIVE.value
    assert comparison["metrics"]["pass"]["projected_pairs"] > 3
    assert second["degraded"] is False


def test_pass_is_broken_down_by_workload_category(tmp_path):
    pack = {
        **REFUND_TOOL_PACK,
        "workloads": [
            *REFUND_TOOL_PACK["workloads"],
            {
                **STRUCTURED_JSON_PROFILE_EXTRACTION.to_dict(),
                "workload_id": "profile",
            },
        ],
    }
    matrix_dir = tmp_path / "matrix"
    write_matrix(
        generate_matrix(
            model_id="local/test-model",
            model_family="qwen3_next",
            output_dir=str(matrix_dir),
            workload_pack=WorkloadPack.from_dict(pack),
            context_tiers=TIERS,
            mtp_depths=(2,),
        )
    )
    matrix_path = matrix_dir / "manifest.json"
    mixed = (MatrixManifest.read_json(matrix_path), matrix_dir, matrix_path)
    data = config_dict()
    data["providers"].append({**data["providers"][1], "label": "cut"})
    config = make_config(data)

    # The reference answers every row with JSON, so only its JSON rows pass.
    run(
        config,
        mixed,
        tmp_path / "out",
        Answers(
            ref=stream(GOOD_JSON_ANSWER),
            cand=unavailable,
            cut=lambda: FakeResponse([b"data: {not json\n\n"]),
        ),
    )
    document = report(config, mixed, tmp_path / "out")

    breakdown = document["comparisons"][0]["by_category"]
    assert [
        (item["category"], item["pairs"], item["difference"]) for item in breakdown
    ] == [("structured_json", 3, -1.0), ("tool_call", 3, 0.0)]
    assert [item["sign_test_p_value"] for item in breakdown] == [0.125, 1.0]
    assert breakdown[0]["counts"]["reference_only"] == 3
    assert by_label(document)["cand"]["http_statuses"] == {"503": 6}
    assert by_label(document)["cut"]["http_statuses"] == {"none": 6}
    lines = render_text(document).splitlines()
    start = lines.index("    pass by category, without a verdict or correction:")
    assert lines[start + 1 : start + 3] == [
        "      structured_json  -100.0 pp over 3 pairs, sign test p=0.125",
        "      tool_call          +0.0 pp over 3 pairs, sign test p=1",
    ]
    assert any(
        line.startswith("    cut: 6; ") and line.endswith("; no HTTP status (6)")
        for line in lines
    )


def test_evidence_from_an_edited_providers_file_is_not_compared(tmp_path, bundle):
    output_dir = tmp_path / "out"
    answers = Answers(ref=stream(GOOD_JSON_ANSWER), cand=stream(BAD_JSON_ANSWER))
    run(make_config(), bundle, output_dir, answers)

    edited = config_dict()
    edited["providers"][1]["model_id"] = "local/other-model"
    document = report(make_config(edited), bundle, output_dir)

    providers = by_label(document)
    assert providers["ref"]["rows"]["trusted"] == 3
    assert providers["cand"]["rows"]["untrusted"] == 3
    assert document["comparisons"][0]["verdict"] == Verdict.UNSUPPORTED.value
    assert document["comparisons"][0]["metrics"] == {}
    assert document["degraded"] is False
    text = render_text(document)
    assert "no row has a trusted answer from both: unsupported" in text
    assert [line.split()[-5:] for line in text.splitlines()[2:5]] == [
        ["trusted", "missing", "untrusted", "unsupported", "pass"],
        ["3", "0", "0", "0", "3/3"],
        ["0", "0", "3", "0", "n/a"],
    ]


def served_by(answer: str, *hosts: str) -> Callable[[], FakeResponse]:
    """Answers that name the host serving each row, as OpenRouter does."""
    remaining = iter(hosts)

    def respond() -> FakeResponse:
        chunks = answer_stream(answer)
        first = json.loads(chunks[0].decode().removeprefix("data: "))
        first.update(provider=next(remaining), system_fingerprint="fp_1")
        chunks[0] = f"data: {json.dumps(first)}\n\n".encode()
        return FakeResponse(chunks, headers={"x-ms-region": "East US"})

    return respond


def test_the_report_tallies_where_each_providers_rows_say_they_ran(tmp_path, bundle):
    output_dir = tmp_path / "out"
    answers = Answers(
        ref=stream(GOOD_JSON_ANSWER),
        cand=served_by(GOOD_JSON_ANSWER, "DeepInfra", "Novita\x1b[31m", "DeepInfra"),
    )
    run(make_config(), bundle, output_dir, answers)

    document = report(make_config(), bundle, output_dir)

    providers = by_label(document)
    assert providers["cand"]["served_by"] == {"DeepInfra": 2, "Novita\x1b[31m": 1}
    assert providers["cand"]["system_fingerprints"] == {"fp_1": 3}
    assert providers["cand"]["route_headers"] == {"x-ms-region: East US": 3}
    assert providers["ref"]["served_by"] == {"not reported": 3}
    lines = render_text(document).splitlines()
    assert "  as reported by the responses:" in lines
    assert (
        "    cand: served by DeepInfra (2), Novita\\x1b[31m (1); "
        "system_fingerprint fp_1 (3); route x-ms-region: East US (3)"
    ) in lines
    assert not any(line.startswith("    ref:") for line in lines)


def test_tampered_evidence_is_not_compared(tmp_path, bundle):
    output_dir = tmp_path / "out"
    answers = Answers(ref=stream(GOOD_JSON_ANSWER), cand=stream(BAD_JSON_ANSWER))
    run(make_config(), bundle, output_dir, answers)
    evidence = next(provider_output_dir(output_dir, "cand").rglob("api_evidence.json"))
    data = json.loads(evidence.read_text())
    data["success"] = False
    evidence.write_text(json.dumps(data))

    providers = by_label(report(make_config(), bundle, output_dir))

    assert providers["cand"]["rows"] == {
        "trusted": 2,
        "missing": 0,
        "untrusted": 1,
        "unsupported": 0,
    }


def test_a_finished_run_is_resumed_without_a_request(tmp_path, bundle):
    output_dir = tmp_path / "out"
    config = make_config()
    run(
        config,
        bundle,
        output_dir,
        Answers(ref=stream(GOOD_JSON_ANSWER), cand=stream(GOOD_JSON_ANSWER)),
    )

    nothing = Answers()
    plans, results = run(config, bundle, output_dir, nothing)

    assert nothing.sent == []
    assert [plan.reusable for plan in plans] == [3, 3]
    assert {
        result.verification.status for rows in results.values() for result in rows
    } == {RowStatus.SKIPPED}


def test_the_cost_bound_needs_a_price_only_for_providers_with_work(tmp_path, bundle):
    unpriced = config_dict()
    del unpriced["providers"][1]["price_per_million"]
    manifest, manifest_dir, matrix_path = bundle

    def plans(config: VerifyProviderConfig) -> Any:
        return plan_verification(
            config,
            manifest,
            manifest_dir=manifest_dir,
            matrix_path=matrix_path,
            output_dir=tmp_path / "out",
            selection=SELECTION,
            environ=ENVIRON,
        )

    priced_plans = plans(make_config())
    reference_bound = priced_plans[0].cost_upper_bound_usd
    assert reference_bound is not None and reference_bound > 0
    assert total_cost_upper_bound(priced_plans) == 2 * reference_bound
    assert total_cost_upper_bound(plans(make_config(unpriced))) is None

    run(
        make_config(unpriced),
        bundle,
        tmp_path / "out",
        Answers(ref=stream(GOOD_JSON_ANSWER), cand=stream(GOOD_JSON_ANSWER)),
        labels=("cand",),
    )
    # Nothing left to send to the unpriced provider, so it bounds nothing.
    assert total_cost_upper_bound(plans(make_config(unpriced))) == reference_bound


def test_tool_call_rows_report_whether_a_call_was_made_and_fits_its_schema(
    tmp_path,
):
    matrix_dir = tmp_path / "matrix"
    write_matrix(
        generate_matrix(
            model_id="local/test-model",
            model_family="qwen3_next",
            output_dir=str(matrix_dir),
            workload_pack=WorkloadPack.from_dict(REFUND_TOOL_PACK),
            context_tiers=(ContextTier.TIER_2K,),
            mtp_depths=(2,),
        )
    )
    matrix_path = matrix_dir / "manifest.json"
    tool_bundle = (MatrixManifest.read_json(matrix_path), matrix_dir, matrix_path)
    data = config_dict()
    data["providers"].append({**data["providers"][1], "label": "prose"})
    config = make_config(data)

    def calls(arguments: str) -> Callable[[], FakeResponse]:
        return lambda: FakeResponse(tool_call_stream("refund_order", arguments))

    run(
        config,
        tool_bundle,
        tmp_path / "out",
        Answers(
            ref=calls('{"order_id": "A-17"}'),
            cand=calls('{"order_id": 17}'),
            prose=stream("I have refunded order A-17."),
        ),
    )
    document = report(config, tool_bundle, tmp_path / "out")

    def rates(label: str) -> tuple[Any, ...]:
        metrics = by_label(document)[label]["metrics"]
        return tuple(
            metrics[name]["successes"]
            for name in ("pass", "tool_call_triggered", "tool_call_schema_valid")
        )

    assert rates("ref") == (1, 1, 1)
    assert rates("cand") == (0, 1, 0)
    assert rates("prose") == (0, 0, 0)
    assert {
        item["metrics"]["pass"]["confidence"] for item in document["comparisons"]
    } == {0.95}


# --- CLI against local fake servers --------------------------------------------


@pytest.fixture
def servers(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv(SERVER_KEY_ENV, SERVER_KEY)
    with fake_openai_server() as ref, fake_openai_server() as cand:
        ref.behaviour.content_parts = (GOOD_JSON_ANSWER,)
        cand.behaviour.content_parts = (BAD_JSON_ANSWER,)
        yield ref, cand


def write_config(tmp_path: Path, servers: Any, *, priced: bool = True) -> Path:
    data = config_dict()
    for provider, server in zip(data["providers"], servers, strict=True):
        provider["endpoint"] = server.endpoint
        provider["api_key_env"] = SERVER_KEY_ENV
        if not priced:
            del provider["price_per_million"]
    path = tmp_path / "providers.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def invoke(
    command: str, config: Path, bundle: Bundle, output_dir: Path, *extra: str
) -> Any:
    _, _, matrix_path = bundle
    with pytest.raises(SystemExit) as info:
        cli.main(
            [
                "verify-provider",
                command,
                "--config",
                str(config),
                "--matrix",
                str(matrix_path),
                "--output-dir",
                str(output_dir),
                *extra,
            ]
        )
    return info.value.code


def test_cli_run_then_report_flags_the_degraded_candidate(
    tmp_path, nine_rows, servers, capsys
):
    config = write_config(tmp_path, servers)
    output_dir = tmp_path / "out"

    assert invoke("run", config, nine_rows, output_dir) == 0
    for server in servers:
        assert len(server.bodies) == 9
        assert {(body["temperature"], body["seed"]) for body in server.bodies} == {
            (0, 7)
        }
    capsys.readouterr()

    assert invoke("report", config, nine_rows, output_dir) == 2
    out = capsys.readouterr().out
    assert "degraded" in out and (output_dir / "verify_report.json").is_file()

    assert invoke("report", config, nine_rows, output_dir, "--json") == 2
    document = json.loads(capsys.readouterr().out)
    assert document["comparisons"][0]["verdict"] == Verdict.DEGRADED.value
    assert SERVER_KEY not in (output_dir / "verify_report.json").read_text()


def test_cli_report_prints_imported_checks_without_using_them(
    tmp_path, nine_rows, servers, capsys
):
    config = write_config(tmp_path, servers)
    output_dir = tmp_path / "out"
    assert invoke("run", config, nine_rows, output_dir) == 0
    results = write_k2vv_results(
        tmp_path / "results.jsonl",
        [k2vv_record(1, "tool_calls", valid=True), k2vv_record(2, "stop")],
    )
    check = tmp_path / "acme.json"
    with pytest.raises(SystemExit):
        cli.main(
            [
                "import",
                "k2-vendor-verifier",
                str(results),
                "--provider",
                "acme",
                "--output",
                str(check),
            ]
        )
    capsys.readouterr()

    imported = ("--imported", str(check))
    assert invoke("report", config, nine_rows, output_dir, *imported) == 2
    out = capsys.readouterr().out
    assert "imported vendor verifier results (not measured" in out
    assert "acme, kimi-k2-0905 (k2-vendor-verifier, acme.json" in out
    assert "2 requests, 0 failed; 1 tool-call answers" in out

    assert invoke("report", config, nine_rows, output_dir, "--json", *imported) == 2
    document = json.loads(capsys.readouterr().out)
    assert document["comparisons"][0]["verdict"] == Verdict.DEGRADED.value
    [entry] = document["imported_provider_checks"]
    assert entry["artifact"]["filename"] == "acme.json"
    assert entry["check"]["provider"] == "acme"

    edited = json.loads(check.read_text())
    edited["counts"]["requests"]["value"] = 3
    check.write_text(json.dumps(edited))
    assert invoke("report", config, nine_rows, output_dir, *imported) == 1
    assert "--imported" in capsys.readouterr().err


def test_cli_dry_run_writes_the_plan_and_names_a_missing_key(
    tmp_path, bundle, servers, capsys, monkeypatch
):
    config = write_config(tmp_path, servers)
    output_dir = tmp_path / "out"
    monkeypatch.delenv(SERVER_KEY_ENV)

    assert invoke("run", config, bundle, output_dir, "--dry-run") == 2
    assert "api_key_env of provider 'ref'" in capsys.readouterr().err
    plan = json.loads((output_dir / "verify_plan.json").read_text())
    assert [provider["label"] for provider in plan["config"]["providers"]] == [
        "ref",
        "cand",
    ]

    monkeypatch.setenv(SERVER_KEY_ENV, SERVER_KEY)
    assert invoke("run", config, bundle, output_dir, "--dry-run") == 0
    assert [server.bodies for server in servers] == [[], []]


@pytest.mark.parametrize(
    ("priced", "message"),
    [(True, "exceeds --max-cost-usd"), (False, "needs price_per_million")],
)
def test_cli_refuses_a_run_it_cannot_keep_under_the_cost_cap(
    tmp_path, bundle, servers, capsys, priced, message
):
    config = write_config(tmp_path, servers, priced=priced)

    code = invoke("run", config, bundle, tmp_path / "out", "--max-cost-usd", "0.0001")

    assert code == 1
    assert message in capsys.readouterr().err
    assert [server.bodies for server in servers] == [[], []]

    dry = invoke(
        "run", config, bundle, tmp_path / "out", "--max-cost-usd", "0.0001", "--dry-run"
    )

    assert dry == 2
    err = capsys.readouterr().err
    assert "blocked: " in err and message in err
    assert [server.bodies for server in servers] == [[], []]


def test_cli_refuses_a_key_in_the_output_dir_and_an_unknown_provider(
    tmp_path, bundle, servers, capsys
):
    config = write_config(tmp_path, servers)

    assert invoke("run", config, bundle, tmp_path / SERVER_KEY) == 1
    assert SERVER_KEY not in capsys.readouterr().err
    assert invoke("run", config, bundle, tmp_path / "out", "--provider", "x") == 1
    assert "--provider must name" in capsys.readouterr().err
    assert [server.bodies for server in servers] == [[], []]

    data = json.loads(config.read_text())
    data["providers"][1]["model_id"] = SERVER_KEY
    config.write_text(json.dumps(data))
    for command, extra in (("run", ("--dry-run",)), ("report", ())):
        assert invoke(command, config, bundle, tmp_path / "leak", *extra) == 1
        err = capsys.readouterr().err
        assert "model_id of provider #2" in err and SERVER_KEY not in err
    assert not (tmp_path / "leak").exists()


# --- Drift against a baseline run ---------------------------------------------


def test_the_sign_test_is_the_exact_binomial_tail():
    assert sign_test_p_value(0, 0) == 1.0
    assert sign_test_p_value(3, 4) == 5 / 16
    assert sign_test_p_value(9, 9) == 1 / 512
    with pytest.raises(ValueError):
        sign_test_p_value(5, 4)


@pytest.mark.parametrize("trials", [EXACT_SIGN_TEST_TRIALS + 1, 3001])
def test_the_sign_test_past_the_integer_sum_matches_it(trials):
    for successes in (0, trials // 3, trials // 2, trials // 2 + 1, trials // 2 + 60):
        exact = sum(
            math.comb(trials, count) for count in range(successes, trials + 1)
        ) / (1 << trials)
        assert sign_test_p_value(successes, trials) == pytest.approx(exact, rel=1e-9)
    assert sign_test_p_value(trials - 1, trials) == pytest.approx(0.0, abs=1e-300)
    # Normal approximation, continuity corrected: z = 499.5 / 500.
    assert sign_test_p_value(500_500, 1_000_000) == pytest.approx(0.15892, rel=1e-3)


@pytest.mark.parametrize(
    ("counts", "verdict"),
    [
        (PairedCounts(0, 0, 9, 0), DriftVerdict.DRIFTED_DOWN),
        (PairedCounts(0, 9, 0, 0), DriftVerdict.DRIFTED_UP),
        (PairedCounts(400, 0, 0, 0), DriftVerdict.WITHIN_MARGIN),
        (PairedCounts(5, 0, 1, 3), DriftVerdict.INCONCLUSIVE),
        (PairedCounts(0, 0, 0, 0), DriftVerdict.UNSUPPORTED),
    ],
)
def test_drift_reads_the_change_from_this_run_against_the_baseline(counts, verdict):
    result = drift_comparison(counts, alpha=0.05, margin=0.05, providers=2)

    assert result.verdict is verdict


def test_a_change_the_interval_sees_in_a_few_rows_needs_the_sign_test_too():
    # Three of three rows newly failing put the interval past the margin, but
    # three coin flips land the same way one time in eight.
    result = drift_comparison(
        PairedCounts(0, 0, 3, 0), alpha=0.05, margin=0.05, providers=2
    )

    assert decide(result.comparison.interval, margin=0.05) is Verdict.DEGRADED
    assert result.sign_test_p_value == 0.125
    assert result.verdict is DriftVerdict.INCONCLUSIVE
    # Each direction of each of two providers gets 0.0125: 1/128 at 7 rows.
    assert result.comparison.projected_pairs == 7


@pytest.mark.parametrize("providers", [1, 2, 3])
@pytest.mark.parametrize("rows", [3, 8, 20])
def test_unchanged_providers_raise_an_alarm_at_most_alpha_of_the_time(providers, rows):
    """Exact, whatever the rows: unchanged, each discordant row is a fair coin."""
    alpha = 0.05
    alarms = {DriftVerdict.DRIFTED_DOWN, DriftVerdict.DRIFTED_UP}
    for both in range(rows + 1):
        for neither in range(rows - both + 1):
            discordant = rows - both - neither
            chance = sum(
                math.comb(discordant, worse) / 2**discordant
                for worse in range(discordant + 1)
                if drift_comparison(
                    PairedCounts(both, discordant - worse, worse, neither),
                    alpha=alpha,
                    margin=0.05,
                    providers=providers,
                ).verdict
                in alarms
            )
            assert chance <= alpha / providers


@pytest.fixture
def nine_rows(tmp_path: Path) -> Bundle:
    """Nine rows: enough for nine newly failing rows to be called a change."""
    workload = STRUCTURED_JSON_PROFILE_EXTRACTION.to_dict()
    pack = {
        "schema_version": "1",
        "pack_id": "profiles",
        "pack_version": "1",
        "workloads": [
            {**workload, "workload_id": f"profile-{index}"} for index in range(3)
        ],
    }
    matrix_dir = tmp_path / "matrix"
    write_matrix(
        generate_matrix(
            model_id="local/test-model",
            model_family="qwen3_next",
            output_dir=str(matrix_dir),
            workload_pack=WorkloadPack.from_dict(pack),
            context_tiers=TIERS,
            mtp_depths=(2,),
        )
    )
    matrix_path = matrix_dir / "manifest.json"
    return MatrixManifest.read_json(matrix_path), matrix_dir, matrix_path


def drift_report(
    config: VerifyProviderConfig,
    bundle: Bundle,
    baseline_dir: Path,
    output_dir: Path,
    **options: Any,
) -> dict[str, Any]:
    manifest, manifest_dir, matrix_path = bundle
    return build_drift_report(
        config,
        manifest,
        manifest_dir=manifest_dir,
        matrix_path=matrix_path,
        baseline_dir=baseline_dir,
        output_dir=output_dir,
        selection=SELECTION,
        **options,
    )


def test_a_provider_that_changed_since_the_baseline_has_drifted(tmp_path, nine_rows):
    config = make_config()
    good, bad = stream(GOOD_JSON_ANSWER), stream(BAD_JSON_ANSWER)
    run(config, nine_rows, tmp_path / "before", Answers(ref=good, cand=good))
    run(config, nine_rows, tmp_path / "worse", Answers(ref=good, cand=bad))

    down = drift_report(config, nine_rows, tmp_path / "before", tmp_path / "worse")

    providers = by_label(down)
    assert providers["cand"]["verdict"] == DriftVerdict.DRIFTED_DOWN.value
    assert {
        key: providers["cand"]["metrics"]["pass"][key]
        for key in ("baseline_rate", "current_rate", "newly_failing", "newly_passing")
    } == {
        "baseline_rate": 1.0,
        "current_rate": 0.0,
        "newly_failing": 9,
        "newly_passing": 0,
    }
    # Nine agreeing rows are too few to show the reference stayed within 5 pp.
    assert providers["ref"]["verdict"] == DriftVerdict.INCONCLUSIVE.value
    assert providers["ref"]["problems"] == []
    assert (down["drifted"], down["incomplete"]) == (["cand"], [])
    text = render_drift_text(down)
    assert "cand: drifted_down" in text and "9 newly failing" in text


def test_drift_does_not_read_missing_or_reused_rows_as_no_change(
    tmp_path, bundle, monkeypatch
):
    config = make_config()
    good = stream(GOOD_JSON_ANSWER)
    run(config, bundle, tmp_path / "before", Answers(ref=good, cand=good))
    run(config, bundle, tmp_path / "partial", Answers(ref=good), labels=("ref",))

    partial = drift_report(config, bundle, tmp_path / "before", tmp_path / "partial")

    assert partial["incomplete"] == ["cand"]
    assert by_label(partial)["cand"]["problems"] == ["this run: 3 missing"]

    # A copy of the baseline, or a run resumed from one, compares it with itself.
    shutil.copytree(tmp_path / "before", tmp_path / "copy")
    copied = drift_report(config, bundle, tmp_path / "before", tmp_path / "copy")

    assert copied["incomplete"] == ["ref", "cand"]
    assert "collected no later than" in by_label(copied)["ref"]["problems"][0]

    # A row the grader could not grade has no pass value to compare.
    def grader_error(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("grader unavailable")

    monkeypatch.setattr(api_verify, "evaluate_workload", grader_error)
    run(config, bundle, tmp_path / "ungraded", Answers(ref=good, cand=good))
    ungraded = drift_report(config, bundle, tmp_path / "before", tmp_path / "ungraded")

    assert ungraded["incomplete"] == ["ref", "cand"]
    assert by_label(ungraded)["cand"]["problems"] == ["this run: 3 ungraded"]


def test_drift_lists_where_rows_were_served_when_it_changed(tmp_path, bundle):
    config = make_config()
    good = stream(GOOD_JSON_ANSWER)
    hosts = ("host-a",) * 3
    run(
        config,
        bundle,
        tmp_path / "before",
        Answers(ref=good, cand=served_by(GOOD_JSON_ANSWER, *hosts)),
    )
    run(
        config,
        bundle,
        tmp_path / "after",
        Answers(ref=good, cand=served_by(GOOD_JSON_ANSWER, "host-b", *hosts[1:])),
    )

    document = drift_report(config, bundle, tmp_path / "before", tmp_path / "after")

    serving = by_label(document)["cand"]["serving"]
    assert serving["served_by"] == {
        "baseline": {"host-a": 3},
        "current": {"host-a": 2, "host-b": 1},
        "changed": True,
    }
    assert not serving["system_fingerprints"]["changed"]
    assert not by_label(document)["ref"]["serving"]["served_by"]["changed"]
    assert (
        "cand: served by: baseline host-a (3); this run host-a (2), host-b (1)"
        in render_drift_text(document)
    )


def test_cli_drift_exits_2_on_a_change_and_1_when_it_cannot_check(
    tmp_path, nine_rows, servers, capsys
):
    config = write_config(tmp_path, servers)
    before = str(tmp_path / "before")
    assert invoke("run", config, nine_rows, tmp_path / "before") == 0
    servers[1].behaviour.content_parts = (GOOD_JSON_ANSWER,)
    assert invoke("run", config, nine_rows, tmp_path / "after") == 0
    capsys.readouterr()

    assert (
        invoke("drift", config, nine_rows, tmp_path / "after", "--baseline-dir", before)
        == 2
    )
    assert "cand: drifted_up" in capsys.readouterr().out
    assert (tmp_path / "after" / "drift_report.json").is_file()

    code = invoke(
        "drift",
        config,
        nine_rows,
        tmp_path / "after",
        "--baseline-dir",
        before,
        "--alarm",
        "down",
        "--json",
    )
    assert code == 0
    assert json.loads(capsys.readouterr().out)["drifted"] == []

    assert (
        invoke("run", config, nine_rows, tmp_path / "ref-only", "--provider", "ref")
        == 0
    )
    capsys.readouterr()
    assert (
        invoke(
            "drift", config, nine_rows, tmp_path / "ref-only", "--baseline-dir", before
        )
        == 1
    )
    assert "cannot check cand" in capsys.readouterr().err

    for baseline, message in (
        (before, "must be different runs"),
        (str(tmp_path / "nowhere"), "--baseline-dir is not a directory"),
        (str(tmp_path / SERVER_KEY), "--baseline-dir"),
    ):
        assert (
            invoke(
                "drift",
                config,
                nine_rows,
                tmp_path / "before",
                "--baseline-dir",
                baseline,
            )
            == 1
        )
        err = capsys.readouterr().err
        assert message in err and SERVER_KEY not in err


# --- Change-point detection across runs ----------------------------------------


def brute_force_p_value(counts: Sequence[int]) -> Fraction:
    """The share of distinct orders whose largest standardised CUSUM reaches theirs."""
    size, total = len(counts), sum(counts)

    def statistic(order: Sequence[int]) -> Fraction:
        return max(
            Fraction((size * sum(order[:at]) - at * total) ** 2, at * (size - at))
            for at in range(1, size)
        )

    observed = statistic(counts)
    orders = set(itertools.permutations(counts))
    return Fraction(sum(statistic(order) >= observed for order in orders), len(orders))


@pytest.mark.parametrize(
    "counts",
    [
        (3, 3, 3, 0, 0, 0),
        (0, 1, 0, 1, 1, 0, 1),
        (2, 2, 1, 2, 0, 1, 0, 0),
        (4, 4, 4, 4, 4, 4, 4, 0),
        (1, 3, 0, 2, 5, 2, 1),
        (5, 5, 5),
    ],
)
def test_the_exact_p_value_counts_every_distinct_order(counts):
    assert exact_p_value(counts) == brute_force_p_value(counts)


@pytest.mark.parametrize(
    "counts", [(0,) * 5 + (1,) * 5, (0, 0, 0, 1, 1, 1, 2, 2, 2), (0, 0, 1, 3, 3, 3, 3)]
)
def test_unchanged_runs_raise_an_alarm_at_most_level_of_the_time(counts):
    """Exact: unchanged, every distinct order of the runs is equally likely."""
    orders = sorted(set(itertools.permutations(counts)))
    p_values = [exact_p_value(order) for order in orders]
    for level in {*p_values, Fraction(1, 20), Fraction(1, 40)}:
        alarms = sum(p_value <= level for p_value in p_values)
        assert Fraction(alarms, len(orders)) <= level
    assert min(p_values) >= smallest_p_value(len(counts))


def test_a_change_needs_enough_runs_and_points_the_way_it_went():
    assert {level: runs_needed(level) for level in (0.05, 0.025, 0.005, 0.0025)} == {
        0.05: 8,
        0.025: 9,
        0.005: 11,
        0.0025: 12,
    }
    rng = random.Random(0)
    worse = (3,) * 5 + (0,) * 4

    assert detect_change(worse[1:], level=0.025, rng=rng).verdict is (
        ChangeVerdict.TOO_FEW_RUNS
    )
    down = detect_change(worse, level=0.025, rng=rng)
    assert (down.verdict, down.p_value, down.method) == (
        ChangeVerdict.CHANGED_DOWN,
        Fraction(2, 126),
        "exact",
    )
    assert down.split is not None and down.split.at == 5
    assert detect_change(worse[::-1], level=0.025, rng=rng).verdict is (
        ChangeVerdict.CHANGED_UP
    )
    assert detect_change((3, 0) * 4 + (3,), level=0.025, rng=rng).verdict is (
        ChangeVerdict.NO_CHANGE_DETECTED
    )


def test_too_many_orders_to_count_are_sampled_with_the_recorded_seed(monkeypatch):
    counts = (3, 4, 2, 5, 3, 1, 0, 2, 1, 0, 1, 0)
    exact = exact_p_value(counts)
    monkeypatch.setattr(changepoint, "EXACT_STATE_LIMIT", 0)

    first = detect_change(counts, level=0.05, rng=random.Random("7:cand"))
    again = detect_change(counts, level=0.05, rng=random.Random("7:cand"))

    assert (first.method, first.draws) == ("monte_carlo", 9_999)
    assert first.p_value == again.p_value
    assert first.p_value is not None and abs(first.p_value - exact) < 0.02


def changepoint_report(
    config: VerifyProviderConfig,
    bundle: Bundle,
    history_dir: Path,
    output_dir: Path,
    **options: Any,
) -> dict[str, Any]:
    manifest, manifest_dir, matrix_path = bundle
    return build_changepoint_report(
        config,
        manifest,
        manifest_dir=manifest_dir,
        matrix_path=matrix_path,
        output_dir=output_dir,
        history=changepoint.find_history(history_dir, output_dir=output_dir),
        selection=SELECTION,
        **options,
    )


def test_a_provider_whose_pass_count_dropped_between_runs_has_changed(tmp_path, bundle):
    config = make_config()
    good, bad = stream(GOOD_JSON_ANSWER), stream(BAD_JSON_ANSWER)
    history = tmp_path / "history"
    for index in range(8):
        cand = good if index < 5 else bad
        run(config, bundle, history / f"0{index + 1}", Answers(ref=good, cand=cand))
    run(config, bundle, tmp_path / "now", Answers(ref=good, cand=bad))

    document = changepoint_report(config, bundle, history, tmp_path / "now", seed=7)

    providers = by_label(document)
    cand = providers["cand"]
    assert (cand["verdict"], cand["runs"], cand["method"]) == (
        ChangeVerdict.CHANGED_DOWN.value,
        9,
        "exact",
    )
    assert cand["p_value"] == pytest.approx(2 / 126)
    assert cand["change"] == {
        "last_run_before": "05",
        "first_run_after": "06",
        "runs_before": 5,
        "runs_after": 4,
        "rate_before": 1.0,
        "rate_after": 0.0,
    }
    assert [entry["passed"] for entry in cand["series"]] == [3] * 5 + [0] * 4
    assert cand["series"][-1]["current"] and cand["series"][-1]["run"] is None
    assert providers["ref"]["verdict"] == ChangeVerdict.NO_CHANGE_DETECTED.value
    assert (document["changed"], document["incomplete"]) == (["cand"], [])
    assert (document["level"], document["runs_needed"], document["seed"]) == (
        0.025,
        9,
        7,
    )
    text = render_changepoint_text(document)
    assert "cand: changed_down, 9 run(s), p=0.01587 (every order counted)" in text
    assert "the change falls between run 05 and run 06: 100.0% over 5" in text
    assert "this run" in text and "0/3 passed (0.0%)" in text

    fewer = changepoint_report(config, bundle, history, tmp_path / "now", alpha=0.01)
    assert by_label(fewer)["cand"]["verdict"] == ChangeVerdict.TOO_FEW_RUNS.value
    assert fewer["changed"] == [] and isinstance(fewer["seed"], int)
    assert "a change needs at least 11" in render_changepoint_text(fewer)


def test_changepoint_leaves_out_runs_with_gaps_and_refuses_overlapping_runs(
    tmp_path, bundle
):
    config = make_config()
    good = stream(GOOD_JSON_ANSWER)
    history = tmp_path / "history"
    run(config, bundle, history / "a", Answers(ref=good, cand=good))
    run(config, bundle, history / "b", Answers(ref=good), labels=("ref",))
    run(config, bundle, tmp_path / "now", Answers(ref=good, cand=good))

    gaps = by_label(changepoint_report(config, bundle, history, tmp_path / "now"))

    assert gaps["cand"]["skipped"] == [{"run": "b", "reason": "3 missing"}]
    assert (gaps["cand"]["runs"], gaps["ref"]["runs"]) == (2, 3)
    assert gaps["cand"]["verdict"] == ChangeVerdict.TOO_FEW_RUNS.value

    run(config, bundle, tmp_path / "partial", Answers(ref=good), labels=("ref",))
    partial = changepoint_report(config, bundle, history, tmp_path / "partial")
    assert partial["incomplete"] == ["cand"]
    assert by_label(partial)["cand"]["problems"] == ["this run: 3 missing"]

    # A copied or resumed run would count the same answers twice.
    shutil.copytree(history / "a", history / "a-copy")
    copied = changepoint_report(config, bundle, history, tmp_path / "now")
    assert copied["incomplete"] == ["ref", "cand"]
    assert "overlap in time" in by_label(copied)["ref"]["problems"][0]

    shutil.rmtree(history / "a-copy")
    run(config, bundle, history / "later", Answers(ref=good, cand=good))
    later = changepoint_report(config, bundle, history, tmp_path / "now")
    assert later["incomplete"] == ["ref", "cand"]
    assert by_label(later)["ref"]["problems"] == [
        "run later is not older than this run; this run must be the newest"
    ]


def test_cli_changepoint_exits_2_on_a_change_and_1_when_it_cannot_check(
    tmp_path, bundle, servers, capsys
):
    config = write_config(tmp_path, servers)
    history = tmp_path / "history"
    for index in range(4):
        if index == 2:
            servers[1].behaviour.content_parts = (GOOD_JSON_ANSWER,)
        assert invoke("run", config, bundle, history / str(index)) == 0
    assert invoke("run", config, bundle, tmp_path / "now") == 0
    capsys.readouterr()
    # Five runs can show a change at 0.45 across two providers.
    options = ("--history-dir", str(history), "--alpha", "0.45")

    assert invoke("changepoint", config, bundle, tmp_path / "now", *options) == 2
    assert "cand: changed_up, 5 run(s), p=0.2" in capsys.readouterr().out
    assert (tmp_path / "now" / "changepoint_report.json").is_file()

    code = invoke(
        "changepoint",
        config,
        bundle,
        tmp_path / "now",
        *options,
        "--alarm",
        "down",
        "--seed",
        "3",
        "--json",
    )
    assert code == 0
    document = json.loads(capsys.readouterr().out)
    assert (document["changed"], document["seed"]) == ([], 3)

    assert (
        invoke("run", config, bundle, tmp_path / "ref-only", "--provider", "ref") == 0
    )
    capsys.readouterr()
    assert invoke("changepoint", config, bundle, tmp_path / "ref-only", *options) == 1
    assert "cannot check cand" in capsys.readouterr().err

    (tmp_path / "stray" / "notes").mkdir(parents=True)
    for history_dir, output_dir, message in (
        (tmp_path / "nowhere", tmp_path / "now", "--history-dir is not a directory"),
        (history, history / "3", "--output-dir is also the run 3"),
        (tmp_path / "stray", tmp_path / "now", "notes in --history-dir has no"),
        (tmp_path / SERVER_KEY, tmp_path / "now", "--history-dir"),
    ):
        code = invoke(
            "changepoint",
            config,
            bundle,
            output_dir,
            "--history-dir",
            str(history_dir),
        )
        assert code == 1
        err = capsys.readouterr().err
        assert message in err and SERVER_KEY not in err
    assert invoke("changepoint", config, bundle, tmp_path / "now", "--seed", "-1") == 2


def test_the_drift_workflow_template_runs_commands_the_cli_accepts():
    yaml = pytest.importorskip("yaml")
    path = Path(__file__).parents[2] / "examples/workflows/verify-provider-drift.yml"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    # Expressions are filled in by Actions; any valid value stands in for them.
    env = {
        name: "1" if "${{" in str(value) else str(value)
        for name, value in workflow["env"].items()
    }
    steps = workflow["jobs"]["drift"]["steps"]
    parsed = {}
    for step in steps:
        script = step.get("run", "").replace("\\\n", " ")
        for line in string.Template(script).safe_substitute(env).splitlines():
            words = shlex.split(line)
            if words[:2] == ["llmtracefx-optimizer", "verify-provider"]:
                words = words[: words.index(">")] if ">" in words else words
                args = cli.build_parser().parse_args(words[1:])
                parsed[args.verify_provider_command] = args

    assert set(parsed) == {"run", "drift", "changepoint"}
    assert {
        parsed[command].output_dir for command in ("run", "drift", "changepoint")
    } == {"current"}
    # One false-alarm budget for the two checks together.
    assert parsed["drift"].alpha + parsed["changepoint"].alpha <= 0.01
    upload = next(step for step in steps if "upload-artifact" in step.get("uses", ""))
    assert upload["with"]["path"].rstrip("/") == "current"
    download = next(step for step in steps if "gh run download" in step.get("run", ""))
    script = " ".join(download["run"].split())
    assert script.count(f"--name {upload['with']['name']}") == 2
    assert f"--dir {parsed['drift'].baseline_dir}" in script
    assert f'--dir "{parsed["changepoint"].history_dir}/$id"' in script
