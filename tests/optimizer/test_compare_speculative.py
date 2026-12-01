"""Tests for ``compare-ab --speculative``: draft acceptance against decode speed.

Every run here is synthetic (see ``_compare_fixtures``); the numbers exercise
code paths and are not measurements of any real system.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from _compare_fixtures import api_evidence_payload, write_api_run, write_run

from llmtracefx.optimizer.cli import main
from llmtracefx.optimizer.compare.ab import (
    AbReport,
    AbVerdict,
    Metric,
    PrecheckStatus,
    compare_ab,
    format_ab_text,
)
from llmtracefx.optimizer.compare.evidence import ApiEvidence, ApiEvidenceError
from llmtracefx.optimizer.compare.speculative import (
    AcceptanceVerdict,
    CohortMode,
    SpeculativeFlag,
    SpeculativeResult,
)
from llmtracefx.optimizer.schema import SpeculativeDecodingInfo

UNITS = tuple(f"unit-{index:02d}" for index in range(8))
TOKENS = 401
"""Output tokens per run, so the time per output token is the window / 400."""
TRIPPED = {
    "status": "inconclusive",
    "rules_checked": ["reasoning-in-content"],
    "findings": [{"rule": "reasoning-in-content", "message": "m"}],
}


def _api(
    results: Path,
    unit: str,
    repetition: int = 0,
    *,
    window: float | None = 4000.0,
    tokens: int = TOKENS,
    rate_scale: float | None = 1.0,
    drafted: int | None = None,
    accepted: int | None = None,
    **kwargs: Any,
) -> None:
    """One hosted run; ``rate_scale`` None leaves the window unvalidated."""
    statistics: dict[str, Any] = {}
    if window is not None:
        statistics["generation_window_ms"] = window
        if rate_scale is not None:
            statistics["provider_completion_tokens_per_second"] = (
                tokens * 1000 / window * rate_scale
            )
    normalized = {
        name: value
        for name, value in (
            ("draft_tokens", drafted),
            ("accepted_draft_tokens", accepted),
        )
        if value is not None
    }
    write_api_run(
        results,
        f"{unit}-r{repetition}",
        workload_id=unit,
        repetition_index=repetition,
        completion_tokens=tokens,
        statistics=statistics,
        server_reported={"normalized": normalized} if normalized else None,
        **kwargs,
    )


def _sides(
    root: Path,
    *,
    a: Sequence[dict[str, Any]],
    b: Sequence[dict[str, Any]],
    units: tuple[str, ...] = UNITS,
) -> tuple[Path, Path]:
    """Write unit ``i`` of each side from that side's ``i``-th entry, cycling."""
    for name, entries in (("a", a), ("b", b)):
        for index, unit in enumerate(units):
            _api(root / name, unit, **entries[index % len(entries)])
    return root / "a", root / "b"


def _speculative(report: AbReport) -> SpeculativeResult:
    assert report.speculative is not None
    return report.speculative


def _run(argv: list[str]) -> int:
    try:
        main(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


SLOW_LOW: dict[str, Any] = {"window": 4000.0, "drafted": 300, "accepted": 150}
FAST_HIGH: dict[str, Any] = {"window": 2000.0, "drafted": 300, "accepted": 240}
FAST_LOW: dict[str, Any] = {"window": 2000.0, "drafted": 300, "accepted": 150}
SLOW_HIGH: dict[str, Any] = {"window": 4000.0, "drafted": 300, "accepted": 240}


# --- The flag ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "flag", "side"),
    [
        (SLOW_LOW, FAST_HIGH, SpeculativeFlag.SPEEDUP, "b"),
        (FAST_LOW, SLOW_HIGH, SpeculativeFlag.ACCEPTANCE_WITH_SLOWDOWN, "b"),
        (FAST_HIGH, SLOW_LOW, SpeculativeFlag.SPEEDUP, "a"),
        (SLOW_HIGH, FAST_LOW, SpeculativeFlag.ACCEPTANCE_WITH_SLOWDOWN, "a"),
        (SLOW_LOW, FAST_LOW, SpeculativeFlag.NO_ACCEPTANCE_DIFFERENCE, None),
    ],
)
def test_flag_sets_acceptance_against_decode_speed(
    tmp_path: Path,
    a: dict[str, Any],
    b: dict[str, Any],
    flag: SpeculativeFlag,
    side: str | None,
) -> None:
    a_dir, b_dir = _sides(tmp_path, a=[a], b=[b])

    report = compare_ab(a_dirs=(a_dir,), b_dirs=(b_dir,), speculative=True)

    result = _speculative(report)
    assert report.status is PrecheckStatus.CLEAN
    assert result.mode is CohortMode.JOINT
    assert (result.flag, result.flag_side) == (flag, side)
    assert result.tpot.basis == "api_generation_window"
    assert result.tpot.estimate == pytest.approx(b["window"] / a["window"])
    rate = {"a": a["accepted"] / 300, "b": b["accepted"] / 300}
    assert result.sides["a"].pooled_acceptance_rate == pytest.approx(rate["a"])
    assert result.sides["b"].accepted_share == pytest.approx(b["accepted"] / TOKENS)
    assert result.sides["a"].median_tpot_ms == pytest.approx(a["window"] / 400)
    if side is not None:
        assert result.acceptance.estimate == pytest.approx(rate["b"] - rate["a"])


def test_a_flat_decode_time_is_told_apart_from_an_unshown_speedup(
    tmp_path: Path,
) -> None:
    # Ratios of 0.99 and 1.01: no difference, and the interval excludes 0.95.
    a, b = _sides(
        tmp_path / "flat",
        a=[SLOW_LOW],
        b=[{**SLOW_HIGH, "window": 3960.0}, {**SLOW_HIGH, "window": 4040.0}],
    )
    flat = _speculative(compare_ab(a_dirs=(a,), b_dirs=(b,), speculative=True))
    assert flat.tpot.verdict is AbVerdict.NO_DIFFERENCE_DETECTED
    assert flat.tpot.interval == pytest.approx((0.99, 1.01))
    assert flat.acceptance.verdict is AcceptanceVerdict.B_HIGHER
    assert flat.flag is SpeculativeFlag.ACCEPTANCE_WITHOUT_SPEEDUP

    # Ratios of 0.8 and 1.01: a 5% speedup is neither shown nor ruled out,
    # but a 25% one is ruled out.
    a, b = _sides(
        tmp_path / "wide",
        a=[SLOW_LOW],
        b=[{**SLOW_HIGH, "window": 3200.0}, {**SLOW_HIGH, "window": 4040.0}],
    )
    wide = _speculative(compare_ab(a_dirs=(a,), b_dirs=(b,), speculative=True))
    assert wide.tpot.verdict is AbVerdict.NO_DIFFERENCE_DETECTED
    assert wide.flag is SpeculativeFlag.SPEEDUP_NOT_ESTABLISHED
    strict = _speculative(
        compare_ab(a_dirs=(a,), b_dirs=(b,), speculative=True, min_speedup=0.25)
    )
    assert strict.flag is SpeculativeFlag.ACCEPTANCE_WITHOUT_SPEEDUP


def test_an_unclean_precheck_makes_everything_inconclusive(tmp_path: Path) -> None:
    a, b = _sides(tmp_path, a=[SLOW_LOW], b=[FAST_HIGH])

    report = compare_ab(
        a_dirs=(a,), b_dirs=(b,), vary=("temperature",), speculative=True
    )

    result = _speculative(report)
    assert report.status is not PrecheckStatus.CLEAN
    assert result.flag is SpeculativeFlag.INCONCLUSIVE
    assert result.flag_side is None
    assert result.tpot.verdict is AbVerdict.INCONCLUSIVE
    assert result.acceptance.verdict is AcceptanceVerdict.INCONCLUSIVE


# --- The cohort -------------------------------------------------------------


def test_both_tests_use_the_same_runs(tmp_path: Path) -> None:
    # Repetition 0 carries draft counters; repetition 1 has only a window.
    for name, entry in (("a", SLOW_LOW), ("b", FAST_HIGH)):
        for unit in UNITS:
            _api(tmp_path / name, unit, 0, **entry)
            _api(tmp_path / name, unit, 1, window=entry["window"])

    result = _speculative(
        compare_ab(a_dirs=(tmp_path / "a",), b_dirs=(tmp_path / "b",), speculative=True)
    )

    assert result.mode is CohortMode.JOINT
    assert result.tpot.runs_used == {"a": 8, "b": 8}
    assert result.tpot.runs_not_usable == {"a": 8, "b": 8}
    assert result.acceptance.runs_used == {"a": 8, "b": 8}
    assert result.sides["a"].tpot_usable == 16
    assert result.sides["a"].counters_not_usable == {"no_counters": 8}
    assert any("16 run(s) with a usable decode time" in note for note in result.notes)


def test_counters_on_one_side_fall_back_to_the_decode_time(tmp_path: Path) -> None:
    a, b = _sides(tmp_path, a=[{"window": 4000.0}], b=[FAST_HIGH])

    result = _speculative(compare_ab(a_dirs=(a,), b_dirs=(b,), speculative=True))

    assert result.mode is CohortMode.TPOT_ONLY
    assert result.tpot.verdict is AbVerdict.B_BETTER
    assert result.acceptance.verdict is AcceptanceVerdict.UNSUPPORTED
    assert result.flag is SpeculativeFlag.ACCEPTANCE_UNKNOWN
    assert result.sides["b"].speculation == {"on": 8, "off": 0, "unknown": 0}
    assert result.sides["a"].speculation == {"on": 0, "off": 0, "unknown": 8}
    assert any("only B recorded usable draft counters" in note for note in result.notes)


def test_counters_on_different_units_are_not_paired(tmp_path: Path) -> None:
    # A has counters on the first half of the units, B on the second half.
    a, b = _sides(
        tmp_path,
        a=[SLOW_LOW] * 4 + [{"window": 4000.0}] * 4,
        b=[{"window": 2000.0}] * 4 + [FAST_HIGH] * 4,
    )

    result = _speculative(compare_ab(a_dirs=(a,), b_dirs=(b,), speculative=True))

    assert result.mode is CohortMode.TPOT_ONLY
    assert result.acceptance.verdict is AcceptanceVerdict.UNSUPPORTED
    assert result.flag is SpeculativeFlag.ACCEPTANCE_UNKNOWN
    assert result.sides["a"].counters_usable == result.sides["b"].counters_usable == 4
    assert (
        "no unit has runs with both a usable decode time and usable draft "
        "counters on both sides, so only the decode time is tested"
    ) in result.notes


def test_a_decode_time_needs_a_validated_window(tmp_path: Path) -> None:
    cases: list[dict[str, Any]] = [
        {"rate_scale": None},
        {"rate_scale": 1.5},
        {"window": None},
        {"tokens": 1},
        {"stream_conformance": TRIPPED},
        {"usage_reported": False, "tokens": 0},
    ]
    units = UNITS[: len(cases)]
    a, b = _sides(tmp_path, a=cases, b=[{}], units=units)

    result = _speculative(compare_ab(a_dirs=(a,), b_dirs=(b,), speculative=True))

    assert result.sides["a"].tpot_usable == 0
    assert result.sides["a"].tpot_not_usable == {
        "inconsistent_rate": 1,
        "no_decode_window": 1,
        "no_token_count": 1,
        "timing_rule_tripped": 1,
        "too_few_tokens": 1,
        "window_not_validated": 1,
    }
    assert result.sides["b"].tpot_usable == len(units)
    assert result.mode is CohortMode.NONE
    assert result.tpot.verdict is AbVerdict.UNSUPPORTED
    assert any("neither test could run" in note for note in result.notes)


def test_draft_counters_are_checked_before_use(tmp_path: Path) -> None:
    cases: list[dict[str, Any]] = [
        {"drafted": 0, "accepted": 0},
        {"drafted": 10, "accepted": 20},
        {"drafted": 10},
        {"accepted": 10},
        {},
        {"drafted": 1000, "accepted": 900},
    ]
    units = UNITS[: len(cases)]
    a, b = _sides(tmp_path, a=cases, b=[{}], units=units)

    result = _speculative(compare_ab(a_dirs=(a,), b_dirs=(b,), speculative=True))

    assert result.sides["a"].counters_usable == 1
    assert result.sides["a"].counters_not_usable == {
        "accepted_exceeds_drafted": 1,
        "no_accepted_count": 1,
        "no_counters": 1,
        "no_drafted_count": 1,
        "no_drafts": 1,
    }
    # 900 accepted against 401 output tokens cannot be a share of the output.
    assert result.sides["a"].accepted_share is None
    assert any("more accepted draft tokens (900)" in note for note in result.notes)


def test_local_runs_use_the_decode_time(tmp_path: Path) -> None:
    for name, enabled, decode in (("a", False, 4000.0), ("b", True, 2000.0)):
        config = {"model_id": "local/qwen3-8b", "draft_enabled": enabled}
        for unit in UNITS:
            write_run(
                tmp_path / name,
                f"{unit}-r0",
                workload_id=unit,
                command_config=config,
                decode_ms=decode,
                generated_tokens=TOKENS,
                speculative=(
                    SpeculativeDecodingInfo(accepted_tokens=200) if enabled else None
                ),
            )

    report = compare_ab(
        a_dirs=(tmp_path / "a",),
        b_dirs=(tmp_path / "b",),
        vary=("config.draft_enabled",),
        speculative=True,
    )

    result = _speculative(report)
    assert report.status is PrecheckStatus.CLEAN
    assert result.mode is CohortMode.TPOT_ONLY
    assert result.tpot.basis == "local_decode"
    assert result.tpot.verdict is AbVerdict.B_BETTER
    assert result.tpot.estimate == pytest.approx(0.5)
    assert result.sides["a"].speculation == {"on": 0, "off": 8, "unknown": 0}
    assert result.sides["b"].speculation == {"on": 8, "off": 0, "unknown": 0}
    assert result.sides["b"].counters_not_usable == {"no_drafted_count": 8}
    assert result.sides["a"].median_tpot_ms == pytest.approx(10.0)
    assert result.flag is SpeculativeFlag.ACCEPTANCE_UNKNOWN
    assert any("mlx-lm records accepted draft tokens" in note for note in result.notes)


def test_a_local_decode_is_not_compared_with_a_hosted_window(tmp_path: Path) -> None:
    for unit in UNITS:
        write_run(tmp_path / "a", f"{unit}-r0", workload_id=unit, decode_ms=4000.0)
        _api(tmp_path / "b", unit)

    result = _speculative(
        compare_ab(a_dirs=(tmp_path / "a",), b_dirs=(tmp_path / "b",), speculative=True)
    )

    assert result.mode is CohortMode.TPOT_ONLY
    assert result.tpot.verdict is AbVerdict.UNSUPPORTED
    assert any("different quantities" in note for note in result.tpot.notes)


# --- The report -------------------------------------------------------------


def test_the_flag_adds_two_tests_and_leaves_the_metrics_alone(
    tmp_path: Path,
) -> None:
    a, b = _sides(tmp_path, a=[SLOW_LOW], b=[SLOW_LOW])

    plain = compare_ab(a_dirs=(a,), b_dirs=(b,))
    assert plain.speculative is None
    assert plain.alpha_per_metric == pytest.approx(0.05 / 3)
    payload = json.loads(plain.to_json())
    assert payload["speculative"] is None
    assert len(payload["notes"]) == 1
    assert "16 paired run(s) show speculative decoding" in payload["notes"][0]
    assert "give --speculative" in format_ab_text(plain)

    flagged = compare_ab(a_dirs=(a,), b_dirs=(b,), speculative=True)
    assert flagged.alpha_per_metric == pytest.approx(0.05 / 5)
    assert flagged.notes == ()
    assert [item.metric for item in flagged.metrics] == [
        Metric.PASS_RATE,
        Metric.TOTAL_LATENCY,
        Metric.TTFT,
    ]
    payload = json.loads(flagged.to_json())
    assert payload["speculative"]["in_bonferroni_family"] is True
    assert payload["speculative"]["tpot"]["metric"] == "tpot"
    assert payload["speculative"]["flag"] == "no_acceptance_difference"
    text = format_ab_text(flagged, explain=True)
    assert "Speculative decoding (joint cohort): no_acceptance_difference" in text
    assert "  tpot: no difference detected" in text


def test_the_family_grows_even_when_nothing_can_be_tested(tmp_path: Path) -> None:
    a, b = _sides(tmp_path, a=[{"window": None}], b=[{"window": None}])

    plain = compare_ab(a_dirs=(a,), b_dirs=(b,))
    assert plain.notes == ()

    report = compare_ab(a_dirs=(a,), b_dirs=(b,), speculative=True)
    result = _speculative(report)
    assert report.alpha_per_metric == pytest.approx(0.05 / 5)
    assert result.mode is CohortMode.NONE
    assert result.flag is SpeculativeFlag.ACCEPTANCE_UNKNOWN


def test_speculative_evidence_is_read_strictly() -> None:
    good = api_evidence_payload(
        run_id="r1",
        statistics={
            "generation_window_ms": 4000.0,
            "provider_completion_tokens_per_second": 100.25,
        },
        server_reported={
            "normalized": {"draft_tokens": 300, "accepted_draft_tokens": 150}
        },
    )
    evidence = ApiEvidence.from_dict(good)
    assert (
        evidence.generation_window_ms,
        evidence.provider_completion_tokens_per_second,
        evidence.draft_tokens,
        evidence.accepted_draft_tokens,
    ) == (4000.0, 100.25, 300, 150)
    absent = ApiEvidence.from_dict(api_evidence_payload(run_id="r2"))
    assert absent.draft_tokens is None
    assert absent.generation_window_ms is None

    bad: tuple[tuple[str, Any], ...] = (
        ("statistics", []),
        ("statistics", {"generation_window_ms": -1.0}),
        ("statistics", {"generation_window_ms": 10**400}),
        ("statistics", {"provider_completion_tokens_per_second": "fast"}),
        ("server_reported", []),
        ("server_reported", {"normalized": []}),
        ("server_reported", {"normalized": {"draft_tokens": 2**53 + 1}}),
        ("server_reported", {"normalized": {"accepted_draft_tokens": True}}),
        ("server_reported", {"normalized": {"draft_tokens": -1}}),
    )
    for key, value in bad:
        with pytest.raises(ApiEvidenceError):
            ApiEvidence.from_dict({**good, key: value})


def test_cli_speculative_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = _sides(tmp_path, a=[SLOW_LOW], b=[FAST_HIGH])
    output = tmp_path / "ab.json"
    base = ["compare-ab", "--a", str(a), "--b", str(b)]

    code = _run(
        base + ["--speculative", "--min-speedup", "0.1", "--output", str(output)]
    )
    assert code == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["speculative"]["flag"] == "speedup"
    assert payload["speculative"]["flag_side"] == "b"
    assert payload["speculative"]["min_speedup"] == 0.1
    assert "Speculative decoding (joint cohort): speedup" in capsys.readouterr().out

    for extra, message in (
        (["--min-speedup", "0.1"], "only applies with --speculative"),
        (["--speculative", "--min-speedup", "1.5"], "between 0 and 1"),
        (["--speculative", "--min-speedup", "0"], "between 0 and 1"),
        (["--speculative", "--min-speedup", "nan"], "between 0 and 1"),
    ):
        assert _run(base + extra) == 1
        assert message in capsys.readouterr().err
