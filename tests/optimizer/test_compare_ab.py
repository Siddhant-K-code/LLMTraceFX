"""Tests for ``compare-ab``: pairing, the config pre-check and the verdicts.

Every run here is synthetic (see ``_compare_fixtures``); the numbers exercise
code paths and are not measurements of any real system.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import pytest
from _compare_fixtures import write_api_run, write_run

from llmtracefx.optimizer.cli import main
from llmtracefx.optimizer.compare.ab import (
    AbInputError,
    AbReport,
    AbVerdict,
    FieldRole,
    Metric,
    MetricResult,
    PrecheckStatus,
    compare_ab,
    format_ab_text,
    median_interval,
    min_pairs_for_significance,
    two_sided_sign_test,
)
from llmtracefx.optimizer.schema import EngineConfigInfo, ErrorInfo
from llmtracefx.optimizer.workloads.verify import RowStatus

UNITS = tuple(f"unit-{index:02d}" for index in range(8))


def _mlx_config(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "model_id": "local/qwen3-8b",
        "model_revision": None,
        "tokenizer_revision": None,
        "quantization": "Q4",
        "model_family": "qwen3_next",
        "max_tokens": 512,
        "seed": 0,
        "temperature": 0.0,
        "top_p": 1.0,
        "enable_thinking": False,
        "prefill_step_size": 2048,
        "draft_enabled": False,
        "num_draft_tokens": None,
        "timeout_seconds": 600.0,
    }
    config.update(overrides)
    return config


def _side(
    root: Path,
    name: str,
    *,
    units: tuple[str, ...] = UNITS,
    config: dict[str, Any] | None = None,
    repetitions: int = 1,
    **kwargs: Any,
) -> Path:
    results = root / name
    for unit, repetition in itertools.product(units, range(repetitions)):
        write_run(
            results,
            f"{unit}-r{repetition}",
            workload_id=unit,
            repetition_index=repetition,
            command_config=config,
            **kwargs,
        )
    return results


def _run(argv: list[str]) -> int:
    try:
        main(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def _metric(report: AbReport, metric: Metric) -> MetricResult:
    return next(item for item in report.metrics if item.metric is metric)


def _field(report: AbReport, name: str) -> Any:
    return next(item for item in report.fields if item.name == name)


# --- Statistics -------------------------------------------------------------


def test_sign_test_matches_the_binomial() -> None:
    assert two_sided_sign_test(0, 0) == 1.0
    assert two_sided_sign_test(6, 0) == pytest.approx(2 / 64)
    assert two_sided_sign_test(0, 6) == pytest.approx(2 / 64)
    # P(X >= 7 | n = 9) = (36 + 9 + 1) / 512
    assert two_sided_sign_test(7, 2) == pytest.approx(2 * 46 / 512)
    assert two_sided_sign_test(3, 3) == 1.0


def test_min_pairs_for_significance() -> None:
    assert min_pairs_for_significance(0.05) == 6
    assert min_pairs_for_significance(0.05 / 3) == 7
    assert min_pairs_for_significance(0.01) == 8


@pytest.mark.parametrize("alpha", [0.05, 0.05 / 3, 0.01])
@pytest.mark.parametrize("n", range(1, 13))
def test_sign_test_type_i_error_stays_within_alpha(n: int, alpha: float) -> None:
    """Enumerate every outcome of n fair coin flips: false alarms <= alpha."""
    false_alarm = sum(
        1
        for outcome in itertools.product((0, 1), repeat=n)
        if two_sided_sign_test(sum(outcome), n - sum(outcome)) <= alpha
    )
    assert false_alarm / 2**n <= alpha


@pytest.mark.parametrize("alpha", [0.05, 0.05 / 3])
@pytest.mark.parametrize("m", range(1, 16))
def test_median_interval_order_statistics(m: int, alpha: float) -> None:
    values = [float(index) for index in range(1, m + 1)]
    interval = median_interval(list(reversed(values)), alpha=alpha)
    if 2 * 0.5**m > alpha:
        assert interval is None
        return
    assert interval is not None
    low, high = interval
    j = int(low)
    assert high == m - j + 1
    coverage = 1 - 2 * sum(_binomial_pmf(m, k) for k in range(j))
    assert coverage >= 1 - alpha
    # One step narrower would fall below the requested coverage.
    if j + 1 <= (m + 1) // 2:
        assert 1 - 2 * sum(_binomial_pmf(m, k) for k in range(j + 1)) < 1 - alpha


def _binomial_pmf(n: int, k: int) -> float:
    from math import comb

    return float(comb(n, k)) / 2**n


# --- Verdicts ---------------------------------------------------------------


def test_clean_a_b_gives_paired_verdicts(tmp_path: Path) -> None:
    a = _side(tmp_path, "a", config=_mlx_config(), total_ms=4000.0, prefill_ms=300.0)
    b = _side(
        tmp_path,
        "b",
        config=_mlx_config(temperature=0.7),
        temperature_argv=0.7,
        total_ms=3000.0,
        prefill_ms=200.0,
    )

    report = compare_ab(a_dirs=(a,), b_dirs=(b,), vary=("temperature",))

    assert report.status is PrecheckStatus.CLEAN
    assert report.reasons == ()
    assert len(report.shared_pairs) == len(UNITS)
    assert report.alpha_per_metric == pytest.approx(0.05 / 3)
    assert report.min_pairs_for_significance == 7
    latency = _metric(report, Metric.TOTAL_LATENCY)
    assert latency.verdict is AbVerdict.B_BETTER
    assert latency.b_better_pairs == len(UNITS)
    assert latency.estimate == pytest.approx(0.75)
    assert latency.interval == (pytest.approx(0.75), pytest.approx(0.75))
    ttft = _metric(report, Metric.TTFT)
    assert ttft.verdict is AbVerdict.B_BETTER
    assert ttft.basis == "local_prefill"
    passes = _metric(report, Metric.PASS_RATE)
    assert passes.verdict is AbVerdict.NO_DIFFERENCE_DETECTED
    assert passes.tied_pairs == len(UNITS)
    assert passes.interval_kind == "newcombe"
    temperature = _field(report, "temperature")
    assert temperature.role is FieldRole.VARIED
    assert temperature.states == {"differs": len(UNITS)}
    text = format_ab_text(report)
    assert "Pre-check: clean" in text
    assert "total_latency: B is better" in text


def test_too_few_pairs_detects_nothing(tmp_path: Path) -> None:
    units = UNITS[:6]
    a = _side(tmp_path, "a", units=units, config=_mlx_config(), total_ms=4000.0)
    b = _side(
        tmp_path,
        "b",
        units=units,
        config=_mlx_config(temperature=0.7),
        temperature_argv=0.7,
        total_ms=3000.0,
    )

    report = compare_ab(a_dirs=(a,), b_dirs=(b,), vary=("temperature",))

    latency = _metric(report, Metric.TOTAL_LATENCY)
    # Six pairs all in one direction give p = 1/32 > 0.05/3.
    assert latency.verdict is AbVerdict.NO_DIFFERENCE_DETECTED
    assert latency.interval is None


def test_collector_failure_counts_as_a_pass_rate_fail(tmp_path: Path) -> None:
    a = _side(tmp_path, "a", config=_mlx_config())
    b = _side(
        tmp_path,
        "b",
        config=_mlx_config(temperature=0.7),
        temperature_argv=0.7,
        status=RowStatus.FAILED,
        success=False,
        quality_score=None,
        quality_metric=None,
        error=ErrorInfo(category="timeout", message="no response"),
    )

    report = compare_ab(a_dirs=(a,), b_dirs=(b,), vary=("temperature",))

    # The failed runs record no evaluator; that must not read as a confound.
    assert report.status is PrecheckStatus.CLEAN
    passes = _metric(report, Metric.PASS_RATE)
    assert passes.verdict is AbVerdict.A_BETTER
    assert passes.estimate == pytest.approx(-1.0)
    assert passes.interval is not None and passes.interval[1] < 0
    # A failed request has no latency to compare.
    latency = _metric(report, Metric.TOTAL_LATENCY)
    assert latency.verdict is AbVerdict.UNSUPPORTED
    assert latency.runs_not_usable == {"a": 0, "b": len(UNITS)}
    # The Bonferroni split counts only metrics that have data.
    assert report.alpha_per_metric == pytest.approx(0.05)


def test_unbalanced_repetitions_are_trimmed_to_the_smaller_side(
    tmp_path: Path,
) -> None:
    a = _side(tmp_path, "a", config=_mlx_config(), repetitions=3)
    b = _side(
        tmp_path,
        "b",
        config=_mlx_config(temperature=0.7),
        temperature_argv=0.7,
        repetitions=2,
    )

    report = compare_ab(a_dirs=(a,), b_dirs=(b,), vary=("temperature",))

    latency = _metric(report, Metric.TOTAL_LATENCY)
    assert latency.runs_used == {"a": 2 * len(UNITS), "b": 2 * len(UNITS)}
    assert latency.runs_dropped_to_balance == {"a": len(UNITS), "b": 0}
    passes = _metric(report, Metric.PASS_RATE)
    assert passes.interval is None
    assert any("more than once" in note for note in passes.notes)


def test_mixed_ttft_bases_are_not_compared(tmp_path: Path) -> None:
    a = _side(tmp_path, "a", prefill_ms=300.0)
    b = tmp_path / "b"
    for unit in UNITS:
        write_api_run(b, unit, workload_id=unit, config_hash="cfg-hash")

    report = compare_ab(
        a_dirs=(a,),
        b_dirs=(b,),
        accept_difference=(
            "model_id",
            "provider",
            "endpoint",
            "reasoning_effort",
            "runtime_name",
            "runtime_version",
            "runtime_backend",
            "accelerator",
            "quantization",
            "model_family",
            "max_output_tokens",
            "temperature",
            "top_p",
            "request_shape",
        ),
    )

    ttft = _metric(report, Metric.TTFT)
    assert ttft.verdict is AbVerdict.UNSUPPORTED
    assert "different ways" in ttft.notes[0]


# --- Pre-check --------------------------------------------------------------


def test_undeclared_named_difference_confounds(tmp_path: Path) -> None:
    a = _side(tmp_path, "a", config=_mlx_config(), total_ms=4000.0)
    b = _side(
        tmp_path,
        "b",
        config=_mlx_config(temperature=0.7, quantization="Q8"),
        temperature_argv=0.7,
        quantization="Q8",
        total_ms=3000.0,
    )

    report = compare_ab(a_dirs=(a,), b_dirs=(b,), vary=("temperature",))

    assert report.status is PrecheckStatus.CONFOUNDED
    assert any(
        reason.startswith("quantization is not declared") for reason in report.reasons
    )
    assert all(item.verdict is AbVerdict.INCONCLUSIVE for item in report.metrics)
    quantization = _field(report, "quantization")
    assert quantization.role is FieldRole.UNDECLARED
    names = {member["name"] for member in quantization.members}
    assert names == {"quantization", "config.quantization"}


def test_undeclared_config_leaf_confounds_until_accepted(tmp_path: Path) -> None:
    a = _side(tmp_path, "a", config=_mlx_config())
    b = _side(
        tmp_path,
        "b",
        config=_mlx_config(temperature=0.7, prefill_step_size=512),
        temperature_argv=0.7,
    )

    report = compare_ab(a_dirs=(a,), b_dirs=(b,), vary=("temperature",))
    assert report.status is PrecheckStatus.CONFOUNDED
    assert any("config.prefill_step_size" in reason for reason in report.reasons)

    accepted = compare_ab(
        a_dirs=(a,),
        b_dirs=(b,),
        vary=("temperature",),
        accept_difference=("config.prefill_step_size",),
    )
    assert accepted.status is PrecheckStatus.CLEAN
    assert _field(accepted, "config.prefill_step_size").role is FieldRole.ACCEPTED


def test_a_missing_config_key_is_a_difference(tmp_path: Path) -> None:
    config = _mlx_config()
    del config["prefill_step_size"]
    a = _side(tmp_path, "a", config=config)
    b = _side(tmp_path, "b", config=_mlx_config())

    report = compare_ab(a_dirs=(a,), b_dirs=(b,))

    assert report.status is PrecheckStatus.CONFOUNDED
    member = _field(report, "config.prefill_step_size").members[0]
    assert member["a"] == ["(absent)"]
    assert member["b"] == ["2048"]


def test_declaring_a_config_mirror_declares_its_group(tmp_path: Path) -> None:
    a = _side(tmp_path, "a", config=_mlx_config())
    b = _side(tmp_path, "b", config=_mlx_config(temperature=0.7), temperature_argv=0.7)

    report = compare_ab(a_dirs=(a,), b_dirs=(b,), vary=("config.temperature",))

    assert report.status is PrecheckStatus.CLEAN
    temperature = _field(report, "temperature")
    assert temperature.role is FieldRole.VARIED
    assert {member["name"] for member in temperature.members} == {
        "temperature",
        "config.temperature",
    }


def test_volatile_request_id_is_ignored(tmp_path: Path) -> None:
    a = tmp_path / "a"
    b = tmp_path / "b"
    for side, results in (("a", a), ("b", b)):
        for unit in UNITS:
            write_run(
                results,
                unit,
                workload_id=unit,
                command_config={
                    "model_id": "local/qwen3-8b",
                    "provider_extensions": {"request_id": f"{side}-{unit}"},
                },
            )

    report = compare_ab(a_dirs=(a,), b_dirs=(b,))

    assert report.status is PrecheckStatus.CLEAN
    assert report.reasons == ()


def test_a_a_drift_check_without_vary(tmp_path: Path) -> None:
    a = _side(tmp_path, "a", config=_mlx_config())
    b = _side(tmp_path, "b", config=_mlx_config())

    report = compare_ab(a_dirs=(a,), b_dirs=(b,))

    assert report.status is PrecheckStatus.CLEAN
    assert report.fields == ()
    for item in report.metrics:
        assert item.verdict is AbVerdict.NO_DIFFERENCE_DETECTED


def test_varied_field_that_does_not_differ_is_unvaried(tmp_path: Path) -> None:
    a = _side(tmp_path, "a", config=_mlx_config())
    b = _side(tmp_path, "b", config=_mlx_config())

    report = compare_ab(a_dirs=(a,), b_dirs=(b,), vary=("temperature",))

    assert report.status is PrecheckStatus.UNVARIED
    assert any("is the same on both sides" in reason for reason in report.reasons)
    assert all(item.verdict is AbVerdict.INCONCLUSIVE for item in report.metrics)


def test_values_that_vary_within_a_side_are_mixed(tmp_path: Path) -> None:
    a = _side(tmp_path, "a", seed=0)
    b = tmp_path / "b"
    for unit in UNITS:
        write_run(b, f"{unit}-r0", workload_id=unit, seed=0)
        write_run(b, f"{unit}-r1", workload_id=unit, seed=1, repetition_index=1)

    report = compare_ab(a_dirs=(a,), b_dirs=(b,))

    assert report.status is PrecheckStatus.CONFOUNDED
    assert _field(report, "seed").states == {"mixed": len(UNITS)}


def test_partly_recorded_field_is_unverifiable(tmp_path: Path) -> None:
    a = _side(tmp_path, "a", model_revision="rev-1")
    b = _side(tmp_path, "b", model_revision=None)

    report = compare_ab(a_dirs=(a,), b_dirs=(b,))
    assert report.status is PrecheckStatus.UNVERIFIABLE
    assert any(
        reason.startswith("model_revision is recorded for only some")
        for reason in report.reasons
    )

    declared = compare_ab(a_dirs=(a,), b_dirs=(b,), vary=("model_revision",))
    assert declared.status is PrecheckStatus.UNVERIFIABLE
    assert any("cannot be shown to differ" in reason for reason in declared.reasons)

    accepted = compare_ab(
        a_dirs=(a,), b_dirs=(b,), accept_difference=("model_revision",)
    )
    assert accepted.status is PrecheckStatus.CLEAN


def test_hash_difference_without_a_payload_is_unverifiable(tmp_path: Path) -> None:
    a = _side(tmp_path, "a", config_hash="hash-a")
    b = _side(tmp_path, "b", config_hash="hash-b")

    report = compare_ab(a_dirs=(a,), b_dirs=(b,))
    assert report.status is PrecheckStatus.UNVERIFIABLE
    assert any("configuration hash" in reason for reason in report.reasons)

    accepted = compare_ab(
        a_dirs=(a,), b_dirs=(b,), accept_difference=("execution_config_hash",)
    )
    assert accepted.status is PrecheckStatus.CLEAN


def test_payload_that_does_not_match_its_hash_is_ignored(tmp_path: Path) -> None:
    a = _side(
        tmp_path,
        "a",
        config=_mlx_config(),
        hash_command_config=False,
        config_hash="stale",
    )
    b = _side(
        tmp_path,
        "b",
        config=_mlx_config(prefill_step_size=512),
        hash_command_config=False,
        config_hash="stale",
    )

    report = compare_ab(a_dirs=(a,), b_dirs=(b,))

    # The tampered payloads are not trusted, so their difference is not seen.
    assert report.status is PrecheckStatus.CLEAN
    assert any("does not hash" in reason for reason in report.reasons)


# --- Input errors -----------------------------------------------------------


def test_input_errors(tmp_path: Path) -> None:
    a = _side(tmp_path, "a", config=_mlx_config())
    b = _side(tmp_path, "b", config=_mlx_config())
    other = _side(tmp_path, "other", units=("elsewhere",))

    cases: list[tuple[dict[str, Any], str]] = [
        ({"vary": ("nope",)}, "unknown field"),
        ({"vary": ("config.nope",)}, "matches no leaf"),
        (
            {"vary": ("temperature",), "accept_difference": ("temperature",)},
            "both --vary and --accept-difference",
        ),
        (
            {"vary": ("temperature",), "accept_difference": ("config.temperature",)},
            "covered by both",
        ),
        ({"vary": ("execution_config_hash",)}, "can only be accepted"),
        ({"alpha": 0.5}, "--alpha"),
        ({"alpha": 0.0}, "--alpha"),
    ]
    for kwargs, message in cases:
        with pytest.raises(AbInputError, match=message):
            compare_ab(a_dirs=(a,), b_dirs=(b,), **kwargs)

    with pytest.raises(AbInputError, match="both --a and --b"):
        compare_ab(a_dirs=(a,), b_dirs=(a,))
    with pytest.raises(AbInputError, match="both --a and --b"):
        compare_ab(a_dirs=(tmp_path,), b_dirs=(b,))
    with pytest.raises(AbInputError, match="nothing to pair"):
        compare_ab(a_dirs=(a,), b_dirs=(other,))


# --- Engine settings --------------------------------------------------------


def _vllm(**settings: Any) -> EngineConfigInfo:
    return EngineConfigInfo(probe="vllm", settings=settings)


def test_an_undeclared_engine_difference_confounds_until_varied(
    tmp_path: Path,
) -> None:
    a = _side(tmp_path, "a", engine=_vllm(block_size=16, cache_dtype="auto"))
    b = _side(tmp_path, "b", engine=_vllm(block_size=32, cache_dtype="auto"))

    report = compare_ab(a_dirs=(a,), b_dirs=(b,))
    assert report.status is PrecheckStatus.CONFOUNDED
    assert any(
        reason.startswith("engine.block_size is not declared")
        for reason in report.reasons
    )
    assert _field(report, "engine.block_size").role is FieldRole.UNDECLARED

    for vary in ("engine.block_size", "engine"):
        varied = compare_ab(a_dirs=(a,), b_dirs=(b,), vary=(vary,))
        assert varied.status is PrecheckStatus.CLEAN, vary
    payload = varied.to_dict()["precheck"]["engine"]
    assert payload["a"] == {
        "captured": len(UNITS),
        "failed": 0,
        "not_captured": 0,
        "probes": ["vllm"],
    }
    assert payload["note"] is None
    assert (
        f"engine settings: A {len(UNITS)} captured, 0 failed, 0 not captured (vllm)"
        in format_ab_text(varied)
    )


def test_an_engine_prefix_names_its_dotted_settings(tmp_path: Path) -> None:
    def declared(policy: str) -> EngineConfigInfo:
        settings = {"scheduler.policy": policy, "scheduler.chunk": 2048}
        return EngineConfigInfo(settings=settings, declared_keys=tuple(settings))

    a = _side(tmp_path, "a", engine=declared("fcfs"))
    b = _side(tmp_path, "b", engine=declared("priority"))

    report = compare_ab(a_dirs=(a,), b_dirs=(b,), vary=("engine.scheduler",))
    assert report.status is PrecheckStatus.CLEAN
    assert report.engine.b.probes == ("declared",)


def test_a_captured_run_without_a_setting_is_unverifiable(tmp_path: Path) -> None:
    a = _side(tmp_path, "a", engine=_vllm(block_size=16, cache_dtype="auto"))
    b = _side(
        tmp_path,
        "b",
        engine=EngineConfigInfo(probe="sglang", settings={"page_size": 16}),
    )

    report = compare_ab(a_dirs=(a,), b_dirs=(b,))
    assert report.status is PrecheckStatus.UNVERIFIABLE
    engine_reasons = [r for r in report.reasons if r.startswith("engine setting(s)")]
    # One reason for every key the two engines do not share.
    assert len(engine_reasons) == 1
    assert "engine.block_size, engine.cache_dtype, engine.page_size" in (
        engine_reasons[0]
    )

    accepted = compare_ab(
        a_dirs=(a,),
        b_dirs=(b,),
        accept_difference=(
            "engine.block_size",
            "engine.cache_dtype",
            "engine.page_size",
        ),
    )
    assert accepted.status is PrecheckStatus.CLEAN


def test_runs_without_a_capture_beside_captured_ones_are_unverifiable(
    tmp_path: Path,
) -> None:
    a = _side(tmp_path, "a", engine=_vllm(block_size=16))
    b = tmp_path / "b"
    for index, unit in enumerate(UNITS):
        failed = EngineConfigInfo(probe="vllm", error="GET /metrics answered 503")
        write_run(b, unit, workload_id=unit, engine=failed if index % 2 else None)

    report = compare_ab(a_dirs=(a,), b_dirs=(b,))
    assert report.status is PrecheckStatus.UNVERIFIABLE
    half = len(UNITS) // 2
    assert any(
        f"not for {half} whose capture failed and {half} that were not probed, "
        f"in {len(UNITS)} of {len(UNITS)} pairs" in reason
        for reason in report.reasons
    )
    assert report.engine.b == type(report.engine.b)(
        captured=0, failed=half, not_captured=half, probes=("vllm",)
    )

    accepted = compare_ab(
        a_dirs=(a,), b_dirs=(b,), accept_difference=("engine_capture",)
    )
    assert accepted.status is PrecheckStatus.CLEAN

    # Varying a setting B never recorded cannot be shown to differ.
    varied = compare_ab(
        a_dirs=(a,),
        b_dirs=(b,),
        vary=("engine.block_size",),
        accept_difference=("engine_capture",),
    )
    assert varied.status is PrecheckStatus.UNVERIFIABLE
    assert any("cannot be shown to differ" in reason for reason in varied.reasons)


def test_no_capture_anywhere_is_noted_without_changing_the_status(
    tmp_path: Path,
) -> None:
    a = _side(tmp_path, "a", config=_mlx_config())
    b = _side(tmp_path, "b", config=_mlx_config())

    report = compare_ab(a_dirs=(a,), b_dirs=(b,))
    assert report.status is PrecheckStatus.CLEAN
    assert report.engine.note is not None
    assert "were not checked" in report.engine.note
    assert f"note: {report.engine.note}" in format_ab_text(report)


def test_engine_input_errors(tmp_path: Path) -> None:
    a = _side(tmp_path, "a", engine=_vllm(block_size=16))
    b = _side(tmp_path, "b", engine=_vllm(block_size=16))
    plain_a = _side(tmp_path, "plain-a")
    plain_b = _side(tmp_path, "plain-b")

    with pytest.raises(AbInputError, match="matches no engine setting"):
        compare_ab(a_dirs=(a,), b_dirs=(b,), vary=("engine.nope",))
    with pytest.raises(AbInputError, match="matches no engine setting"):
        compare_ab(a_dirs=(plain_a,), b_dirs=(plain_b,), vary=("engine",))
    with pytest.raises(AbInputError, match="can only be accepted"):
        compare_ab(a_dirs=(a,), b_dirs=(b,), vary=("engine_capture",))


# --- CLI --------------------------------------------------------------------


def test_cli_exit_codes_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = _side(tmp_path, "a", config=_mlx_config(), total_ms=4000.0)
    b = _side(
        tmp_path,
        "b",
        config=_mlx_config(temperature=0.7),
        temperature_argv=0.7,
        total_ms=3000.0,
    )
    output = tmp_path / "ab.json"

    code = _run(
        [
            "compare-ab",
            "--a",
            str(a),
            "--b",
            str(b),
            "--vary",
            "temperature",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema"] == "llmtracefx.compare_ab"
    assert payload["precheck"]["status"] == "clean"
    verdicts = {item["metric"]: item["verdict"] for item in payload["metrics"]}
    assert verdicts["total_latency"] == "b_better"

    assert _run(["compare-ab", "--a", str(a), "--b", str(b)]) == 2
    out = capsys.readouterr().out
    assert "Pre-check: confounded" in out

    assert _run(["compare-ab", "--a", str(a), "--b", str(b), "--vary", "nope"]) == 1
    assert "Invalid compare-ab input" in capsys.readouterr().err
