"""Tests for ``compare-ab --kv-cache``: first-sight runs against repeats.

Every run here is synthetic (see ``_compare_fixtures``); the numbers exercise
code paths and are not measurements of any real system.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from _compare_fixtures import api_evidence_payload, write_api_run, write_run

from llmtracefx.optimizer.cli import main
from llmtracefx.optimizer.compare.ab import (
    AbReport,
    AbVerdict,
    PrecheckStatus,
    compare_ab,
    format_ab_text,
)
from llmtracefx.optimizer.compare.evidence import ApiEvidence, ApiEvidenceError
from llmtracefx.optimizer.compare.kv_cache import (
    KvCacheResult,
    ReuseVerdict,
    ties_retained_p_value,
)
from llmtracefx.optimizer.schema import ErrorInfo
from llmtracefx.optimizer.workloads.verify import RowStatus

UNITS = tuple(f"unit-{index:02d}" for index in range(10))
EPOCH = datetime(2026, 1, 1, tzinfo=UTC)
SPACING = 10.0
"""Seconds between run starts on a side."""
RUN_SECONDS = 3.0
B_OFFSET = 100_000.0
"""B starts long after A ends, as one block, unless a test interleaves them."""

FIRST: dict[str, Any] = {"ttft": 1000.0, "cached": 0}
WARM: dict[str, Any] = {"ttft": 200.0, "cached": 900}
WARMER: dict[str, Any] = {"ttft": 100.0, "cached": 950}
FAILED: dict[str, Any] = {
    "status": RowStatus.FAILED,
    "success": False,
    "quality_score": None,
    "quality_metric": None,
    "error": ErrorInfo(category="timeout", message="no response"),
}
TIERS = {"device": 300, "host": 200, "storage": 100, "storage_backend": "mooncake"}


def _stamp(seconds: float) -> str:
    return (EPOCH + timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")


def _api(
    results: Path,
    unit: str,
    repetition: int,
    *,
    start: float,
    ttft: float = 220.0,
    prompt: int | None = 1000,
    cached: int | None = None,
    tiers: dict[str, Any] | None = None,
    **kwargs: Any,
) -> None:
    """One hosted run starting ``start`` seconds after the epoch."""
    kwargs.setdefault("started_at", _stamp(start))
    kwargs.setdefault("ended_at", _stamp(start + RUN_SECONDS))
    write_api_run(
        results,
        f"{unit}-r{repetition}",
        workload_id=unit,
        repetition_index=repetition,
        first_content_token_offset_ms=ttft,
        prompt_tokens=prompt,
        cached_prompt_tokens=cached,
        server_reported=(
            None
            if tiers is None
            else {"raw": {"sglang_sglext": {"cached_tokens_details": tiers}}}
        ),
        **kwargs,
    )


def _side(
    results: Path,
    runs: Sequence[dict[str, Any]],
    *,
    offset: float = 0.0,
    units: tuple[str, ...] = UNITS,
    overrides: Mapping[tuple[str, int], dict[str, Any]] | None = None,
) -> Path:
    """Write ``runs[k]`` as repetition ``k`` of every unit, one pass at a time."""
    for repetition, entry in enumerate(runs):
        for index, unit in enumerate(units):
            start = offset + (repetition * len(units) + index) * SPACING
            extra = (overrides or {}).get((unit, repetition), {})
            _api(results, unit, repetition, start=start, **{**entry, **extra})
    return results


def _sides(
    root: Path,
    *,
    a: Sequence[dict[str, Any]],
    b: Sequence[dict[str, Any]],
    interleave: bool = False,
    units: tuple[str, ...] = UNITS,
    b_overrides: Mapping[tuple[str, int], dict[str, Any]] | None = None,
) -> tuple[Path, Path]:
    return (
        _side(root / "a", a, units=units),
        _side(
            root / "b",
            b,
            offset=0.0 if interleave else B_OFFSET,
            units=units,
            overrides=b_overrides,
        ),
    )


def _kv(report: AbReport) -> KvCacheResult:
    assert report.kv_cache is not None
    return report.kv_cache


def _run(argv: list[str]) -> int:
    try:
        main(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


# --- The tests --------------------------------------------------------------


def test_repeats_are_tested_apart_from_the_first_sight(tmp_path: Path) -> None:
    a, b = _sides(tmp_path, a=[FIRST, WARM, WARM], b=[FIRST, WARMER, WARMER])

    report = compare_ab(a_dirs=(a,), b_dirs=(b,), kv_cache=True)

    kv = _kv(report)
    assert report.status is PrecheckStatus.CLEAN
    assert report.alpha_per_metric == pytest.approx(0.05 / 6)
    assert kv.units_ordered == len(UNITS)
    assert kv.first_ttft.verdict is AbVerdict.NO_DIFFERENCE_DETECTED
    assert kv.first_ttft.tied_pairs == len(UNITS)
    assert kv.repeat_ttft.verdict is AbVerdict.B_BETTER
    assert kv.repeat_ttft.estimate == pytest.approx(0.5)
    assert kv.repeat_ttft.runs_used == {"a": 20, "b": 20}
    reuse = kv.reuse
    assert reuse.verdict is ReuseVerdict.B_HIGHER
    assert reuse.b_higher_pairs == len(UNITS)
    assert reuse.estimate == pytest.approx(0.05)
    assert reuse.p_value == pytest.approx(2 / 1024)
    assert reuse.runs_used == {"a": 20, "b": 20}
    side = kv.sides["a"]
    assert side.first_sight.median_ttft_ms == 1000.0
    assert side.repeat.median_ttft_ms == 200.0
    assert side.first_sight.cached_share == 0.0
    assert side.repeat.cached_share == pytest.approx(0.9)
    assert side.contrast == pytest.approx(0.2)
    assert side.repeat_faster_units == len(UNITS)
    assert kv.notes == ()
    assert not any("--kv-cache" in note for note in report.notes)

    text = format_ab_text(report)
    assert "KV cache (first sight against repeats, 10 unit(s)" in text
    assert "repeat_reuse: B reuses more of the prompt from cache" in text
    assert "sign test (ties kept)" in text


def test_the_flag_adds_three_tests_whatever_the_runs_carry(tmp_path: Path) -> None:
    a, b = _sides(tmp_path, a=[FIRST], b=[FIRST])

    plain = compare_ab(a_dirs=(a,), b_dirs=(b,))
    flagged = compare_ab(a_dirs=(a,), b_dirs=(b,), kv_cache=True)
    both = compare_ab(a_dirs=(a,), b_dirs=(b,), kv_cache=True, speculative=True)

    assert plain.kv_cache is None
    assert plain.alpha_per_metric == pytest.approx(0.05 / 3)
    assert flagged.alpha_per_metric == pytest.approx(0.05 / 6)
    assert both.alpha_per_metric == pytest.approx(0.05 / 8)
    kv = _kv(flagged)
    assert kv.first_ttft.verdict is AbVerdict.NO_DIFFERENCE_DETECTED
    assert kv.repeat_ttft.verdict is AbVerdict.UNSUPPORTED
    assert any("no unit ran more than once" in n for n in kv.repeat_ttft.notes)
    assert kv.reuse.verdict is ReuseVerdict.UNSUPPORTED
    assert kv.reuse.notes == ("no unit ran more than once on both sides",)


def test_the_first_sight_is_the_earliest_start_not_the_run_id(
    tmp_path: Path,
) -> None:
    for name, offset in (("a", 0.0), ("b", B_OFFSET)):
        for index, unit in enumerate(UNITS):
            # Repetition 0 started last, so it is the repeat.
            base = offset + index * 100
            _api(tmp_path / name, unit, 0, start=base + 50, **WARM)
            _api(tmp_path / name, unit, 1, start=base, **FIRST)

    report = compare_ab(
        a_dirs=(tmp_path / "a",), b_dirs=(tmp_path / "b",), kv_cache=True
    )

    side = _kv(report).sides["a"]
    assert side.first_sight.median_ttft_ms == 1000.0
    assert side.first_sight.cached_share == 0.0
    assert side.repeat.cached_share == pytest.approx(0.9)


def test_units_without_a_readable_order_are_left_out(tmp_path: Path) -> None:
    a, b = _sides(tmp_path, a=[FIRST, WARM], b=[FIRST, WARM])
    odd: dict[str, tuple[tuple[str, str | None], ...]] = {}
    for index, unit in enumerate(("odd-0", "odd-1", "odd-2", "odd-3", "odd-4")):
        base = B_OFFSET + 50_000 + index * 100
        start, end = _stamp(base), _stamp(base + RUN_SECONDS)
        odd[unit] = (
            ((start, end), ("2026-01-03T00:00:00", None)),
            ((start, end), (_stamp(base + 10), _stamp(base + 9))),
            ((start, end), (start, end)),
            ((start, end), (_stamp(base + 1), _stamp(base + 4))),
            ((start, end), ("0001-01-01T00:00:00+05:00", None)),
        )[index]
        for repetition, entry in enumerate((FIRST, WARM)):
            start_a = 50_000 + index * 100 + repetition * 10
            _api(a, unit, repetition, start=start_a, **entry)
            started, ended = odd[unit][repetition]
            _api(
                b,
                unit,
                repetition,
                start=0,
                started_at=started,
                ended_at=ended,
                **entry,
            )

    kv = _kv(compare_ab(a_dirs=(a,), b_dirs=(b,), kv_cache=True))

    assert kv.units_ordered == len(UNITS)
    assert kv.units_order_unknown == 3
    assert kv.units_order_ambiguous == 2
    unknown = next(note for note in kv.notes if "no time zone" in note)
    assert all(f"odd-{index}" in unknown for index in (0, 1, 4))
    ambiguous = next(note for note in kv.notes if "ambiguous" in note)
    assert "odd-2" in ambiguous and "odd-3" in ambiguous
    assert kv.first_ttft.pairs_used == len(UNITS)


def test_repeats_are_matched_by_ordinal_before_any_run_is_filtered(
    tmp_path: Path,
) -> None:
    a, b = _sides(tmp_path / "short", a=[FIRST, WARM, WARM], b=[FIRST, WARMER])

    kv = _kv(compare_ab(a_dirs=(a,), b_dirs=(b,), kv_cache=True))

    # B ran twice, so only A's second run is a matched repeat.
    assert kv.repeat_ttft.runs_used == {"a": 10, "b": 10}
    assert kv.repeat_ttft.runs_dropped_to_balance == {"a": 10, "b": 0}
    assert kv.reuse.runs_used == {"a": 10, "b": 10}

    a, b = _sides(
        tmp_path / "failed", a=[FIRST, WARM, WARM], b=[FIRST, {**WARMER, **FAILED}]
    )

    kv = _kv(compare_ab(a_dirs=(a,), b_dirs=(b,), kv_cache=True))

    # A's third run must not stand in for the repeat B lost.
    repeat = kv.repeat_ttft
    assert repeat.verdict is AbVerdict.UNSUPPORTED
    assert repeat.notes == ("no unit has a usable repeat run on both sides",)
    assert repeat.runs_not_usable == {"a": 0, "b": 10}
    assert repeat.runs_dropped_to_balance == {"a": 20, "b": 0}
    assert kv.reuse.verdict is ReuseVerdict.UNSUPPORTED
    assert kv.reuse.runs_not_usable == {"a": {}, "b": {"failed_run": 10}}


def test_tied_units_stay_in_the_reuse_test(tmp_path: Path) -> None:
    units = tuple(f"unit-{index:02d}" for index in range(32))
    a, b = _sides(
        tmp_path,
        a=[FIRST, {"cached": 500}],
        b=[FIRST, {"cached": 500}],
        units=units,
        b_overrides={(unit, 1): {"cached": 600} for unit in units[:8]},
    )

    report = compare_ab(a_dirs=(a,), b_dirs=(b,), kv_cache=True)

    reuse = _kv(report).reuse
    # Dropping the 24 ties would leave 8 of 8 up, p = 2/256, under alpha.
    assert 2 / 256 < report.alpha_per_metric
    assert (reuse.b_higher_pairs, reuse.a_higher_pairs, reuse.tied_pairs) == (8, 0, 24)
    assert reuse.estimate == 0.0
    assert reuse.p_value == pytest.approx(ties_retained_p_value(8, 0, 24))
    assert reuse.p_value is not None and reuse.p_value > 0.5
    assert reuse.verdict is ReuseVerdict.NO_DIFFERENCE_DETECTED


def test_ties_retained_p_value() -> None:
    assert ties_retained_p_value(10, 0, 0) == pytest.approx(2 / 1024)
    assert ties_retained_p_value(0, 0, 0) == 1.0
    assert ties_retained_p_value(3, 7, 2) == ties_retained_p_value(7, 3, 2)
    assert ties_retained_p_value(0, 0, 12) == 1.0


def test_reuse_says_why_a_repeat_has_no_share(tmp_path: Path) -> None:
    a, b = _sides(
        tmp_path,
        a=[FIRST, WARM],
        b=[FIRST, WARMER],
        b_overrides={
            ("unit-00", 1): {"prompt": 0},
            ("unit-01", 1): {"cached": None},
            ("unit-02", 1): {"cached": 1500},
        },
    )

    reuse = _kv(compare_ab(a_dirs=(a,), b_dirs=(b,), kv_cache=True)).reuse

    assert reuse.pairs_used == 7
    assert reuse.runs_not_usable == {
        "a": {},
        "b": {
            "cached_exceeds_prompt": 1,
            "no_cached_count": 1,
            "no_prompt_count": 1,
        },
    }


def test_local_runs_order_by_start_and_have_no_cached_counts(
    tmp_path: Path,
) -> None:
    for name, offset in (("a", 0.0), ("b", B_OFFSET)):
        for repetition, prefill in enumerate((900.0, 300.0)):
            for index, unit in enumerate(UNITS):
                start = offset + (repetition * len(UNITS) + index) * SPACING
                write_run(
                    tmp_path / name,
                    f"{unit}-r{repetition}",
                    workload_id=unit,
                    repetition_index=repetition,
                    prefill_ms=prefill,
                    started_at=_stamp(start),
                    ended_at=_stamp(start + RUN_SECONDS),
                )

    report = compare_ab(
        a_dirs=(tmp_path / "a",), b_dirs=(tmp_path / "b",), kv_cache=True
    )

    kv = _kv(report)
    assert kv.first_ttft.basis == "local_prefill"
    assert kv.sides["a"].first_sight.median_ttft_ms == 900.0
    assert kv.sides["a"].repeat.median_ttft_ms == 300.0
    assert kv.reuse.verdict is ReuseVerdict.UNSUPPORTED
    assert kv.reuse.runs_not_usable == {
        "a": {"local_run": 10},
        "b": {"local_run": 10},
    }
    assert kv.notes == ()


def test_a_failed_first_sight_keeps_its_place(tmp_path: Path) -> None:
    a, b = _sides(
        tmp_path,
        a=[FIRST, WARM],
        b=[FIRST, WARM],
        b_overrides={(unit, 0): FAILED for unit in UNITS[:2]},
    )

    kv = _kv(compare_ab(a_dirs=(a,), b_dirs=(b,), kv_cache=True))

    assert kv.first_ttft.runs_not_usable == {"a": 0, "b": 2}
    assert kv.first_ttft.pairs_used == 8
    # The run after a failed first sight is still a repeat, not a first sight.
    assert kv.repeat_ttft.runs_used == {"a": 10, "b": 10}
    assert kv.sides["b"].first_sight.failed == 2
    assert any("2 first-sight run(s) failed (A 0, B 2)" in n for n in kv.notes)


def test_sides_that_overlap_in_time_are_noted(tmp_path: Path) -> None:
    a, b = _sides(tmp_path, a=[FIRST, WARM], b=[FIRST, WARM], interleave=True)

    kv = _kv(compare_ab(a_dirs=(a,), b_dirs=(b,), kv_cache=True))

    assert any("overlapping times on 1 endpoint(s)" in note for note in kv.notes)


def test_cached_repeats_suggest_the_flag(tmp_path: Path) -> None:
    a, b = _sides(tmp_path / "repeat", a=[FIRST, WARM], b=[FIRST, WARM])
    once_a, once_b = _sides(tmp_path / "once", a=[WARM], b=[WARM])

    hinted = compare_ab(a_dirs=(a,), b_dirs=(b,))
    quiet = compare_ab(a_dirs=(once_a,), b_dirs=(once_b,))

    assert hinted.kv_cache is None
    assert any("10 unit(s) ran more than once" in n for n in hinted.notes)
    assert not any("--kv-cache" in note for note in quiet.notes)


def test_sglang_cache_tiers_are_summed_over_repeats(tmp_path: Path) -> None:
    a, b = _sides(
        tmp_path,
        a=[FIRST, WARM],
        b=[{**FIRST, "tiers": {"device": 7}}, {**WARM, "tiers": TIERS}],
    )

    report = compare_ab(a_dirs=(a,), b_dirs=(b,), kv_cache=True)

    side = _kv(report).sides["b"]
    assert side.cache_tiers == {"device": 3000, "host": 2000, "storage": 1000}
    assert side.tier_runs == 10
    assert side.storage_backends == ("mooncake",)
    assert _kv(report).sides["a"].cache_tiers == {}
    assert (
        "cached tokens on repeats by tier: device 3000, host 2000, storage 1000 "
        "(storage: mooncake)"
    ) in format_ab_text(report)


def test_cache_tiers_are_read_strictly() -> None:
    def payload(details: Any) -> dict[str, Any]:
        return api_evidence_payload(
            run_id="r1",
            server_reported={
                "raw": {"sglang_sglext": {"cached_tokens_details": details}}
            },
        )

    evidence = ApiEvidence.from_dict(payload(TIERS))
    assert evidence.cached_tokens_by_tier == (
        ("device", 300),
        ("host", 200),
        ("storage", 100),
    )
    assert evidence.cache_storage_backend == "mooncake"
    partial = ApiEvidence.from_dict(payload({"host": 5}))
    assert partial.cached_tokens_by_tier == (("host", 5),)
    assert partial.cache_storage_backend is None
    absent = ApiEvidence.from_dict(api_evidence_payload(run_id="r2"))
    assert absent.cached_tokens_by_tier == ()
    assert absent.cache_storage_backend is None

    for details in (
        [],
        {"device": -1},
        {"host": True},
        {"storage": "many"},
        {"device": 2**53 + 1},
        {"storage_backend": 7},
    ):
        with pytest.raises(ApiEvidenceError):
            ApiEvidence.from_dict(payload(details))
    for raw in ([], {"sglang_sglext": []}):
        with pytest.raises(ApiEvidenceError):
            ApiEvidence.from_dict(
                api_evidence_payload(run_id="r3", server_reported={"raw": raw})
            )


def test_an_unclean_precheck_makes_the_kv_tests_inconclusive(
    tmp_path: Path,
) -> None:
    a, b = _sides(tmp_path, a=[FIRST, WARM], b=[FIRST, WARMER])

    report = compare_ab(a_dirs=(a,), b_dirs=(b,), vary=("temperature",), kv_cache=True)

    kv = _kv(report)
    assert report.status is not PrecheckStatus.CLEAN
    assert kv.first_ttft.verdict is AbVerdict.INCONCLUSIVE
    assert kv.repeat_ttft.verdict is AbVerdict.INCONCLUSIVE
    assert kv.reuse.verdict is ReuseVerdict.INCONCLUSIVE


def test_cli_kv_cache_option(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = _sides(tmp_path, a=[FIRST, WARM], b=[FIRST, WARMER])
    output = tmp_path / "ab.json"
    base = ["compare-ab", "--a", str(a), "--b", str(b), "--output", str(output)]

    assert _run(base + ["--kv-cache"]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))["kv_cache"]
    assert payload["repeat_ttft"]["verdict"] == "b_better"
    assert payload["repeat_reuse"]["verdict"] == "b_higher"
    assert payload["repeat_reuse"]["test"] == "sign_test_ties_retained"
    assert payload["sides"]["a"]["first_sight"]["runs"] == 10
    assert payload["sides"]["b"]["repeat_over_first_ttft"]["median_ratio"] == 0.1
    assert "repeat_reuse: B reuses more" in capsys.readouterr().out

    assert _run(base) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["kv_cache"] is None
