"""Tests for the per-token logprob comparison in ``compare-ab``.

Every distribution here is synthetic; the numbers exercise code paths and are
not measurements of any real system.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import pytest
from _compare_fixtures import collection_dir_for, edit_sidecar, write_api_run

from llmtracefx.optimizer.compare.ab import compare_ab, format_ab_text
from llmtracefx.optimizer.compare.evidence import (
    ApiEvidenceError,
    LogprobSummary,
    load_comparison_evidence,
)
from llmtracefx.optimizer.compare.logprobs import (
    LogprobTraceError,
    LogprobVerdict,
    PairComparison,
    Position,
    RunStatus,
    Trace,
    align,
    compare_traces,
    kl_lower_bound,
    known_distribution,
    load_trace,
    paired_mean_kl,
    parse_positions,
)

UNITS = tuple(f"unit-{index:02d}" for index in range(8))
TOKENS = ("The", " answer", " is", " 42", ".")
SHARP = {"chosen": 0.9, "alt": 0.06, "other": 0.02}
FLAT = {"chosen": 0.6, "alt": 0.3, "other": 0.05}


def _position(token: str, shape: dict[str, float]) -> list[Any]:
    probabilities = {
        token: shape["chosen"],
        f"{token}~alt": shape["alt"],
        f"{token}~other": shape["other"],
    }
    alternatives = [
        [text, math.log(p)]
        for text, p in sorted(probabilities.items(), key=lambda item: -item[1])
    ]
    return [token, math.log(shape["chosen"]), alternatives]


def _positions(shape: dict[str, float], tokens: tuple[str, ...] = TOKENS) -> list[Any]:
    return [_position(token, shape) for token in tokens]


def _write(
    results: Path,
    unit: str,
    repetition: int,
    positions: list[Any] | None,
    *,
    text: str | None = None,
    finish_reason: str = "stop",
    top_logprobs: int = 5,
    error: str | None = None,
    seen: int | None = None,
    skipped: int = 0,
    reasoning_tokens: int | None = None,
) -> str:
    run_id = f"{unit}-r{repetition}"
    write_api_run(
        results,
        run_id,
        workload_id=unit,
        repetition_index=repetition,
        reasoning_tokens=reasoning_tokens,
    )
    collection = collection_dir_for(results, run_id)
    recorded = positions or []
    if text is None:
        text = "".join(entry[0] for entry in recorded)
    (collection / "response.txt").write_text(text, encoding="utf-8")

    def mutate(payload: dict[str, Any]) -> None:
        payload["finish_reason"] = finish_reason
        if positions is None and error is None:
            return
        payload["logprobs"] = {
            "top_logprobs": top_logprobs,
            "positions_seen": len(recorded) if seen is None else seen,
            "positions_recorded": len(recorded),
            "reasoning_positions_skipped": skipped,
            "error": error,
            "positions": recorded,
        }

    edit_sidecar(results, run_id, mutate)
    return run_id


def _sides(
    root: Path,
    *,
    a: list[list[Any] | None],
    b: list[list[Any] | None],
    units: tuple[str, ...] = UNITS,
) -> tuple[Path, Path]:
    """Write ``a[i]`` and ``b[i]`` as repetition ``i`` of every unit."""
    for name, shapes in (("a", a), ("b", b)):
        for unit in units:
            for repetition, positions in enumerate(shapes):
                _write(root / name, unit, repetition, positions)
    return root / "a", root / "b"


# --- Reading positions ------------------------------------------------------


def test_parse_positions_is_strict() -> None:
    parsed = parse_positions([["a", -0.1, [["a", -0.1], ["b", -2.5]]]])
    assert parsed == (Position("a", -0.1, (("a", -0.1), ("b", -2.5))),)
    for bad in (
        "nope",
        [["a", -0.1]],
        [["a", True, []]],
        [["a", 0.5, []]],
        [["a", -10000.0, []]],
        [[1, -0.1, []]],
        [["a", -0.1, [["b"]]]],
        [["a", -0.1, [["b", "x"]]]],
        [["a", -0.1, [["b", -0.1]] * 65]],
        # Valid JSON, but too large for a float.
        [["a", -(10**400), []]],
        [["a", -0.1, [["b", -(10**400)]]]],
    ):
        with pytest.raises(LogprobTraceError):
            parse_positions(bad)


def _trace(*tokens: str) -> list[Position]:
    return [Position(token, -0.1, ((token, -0.1),)) for token in tokens]


def test_align_walks_from_the_start_and_stops_where_it_cannot_verify() -> None:
    assert align(_trace("ab", "c"), "abc", natural_end=True) == (2, True, 0)
    # A length cap or a recording cap is not a natural end.
    assert align(_trace("ab", "c"), "abc", natural_end=False) == (2, False, 0)
    # Text left over means the rest of the answer was not recorded.
    assert align(_trace("ab"), "abc", natural_end=True) == (1, False, 0)
    # An end token after the text is trailing, not part of the answer.
    assert align(_trace("ab", "c", ""), "abc", natural_end=True) == (2, True, 1)
    # A partial UTF-8 sequence cannot be placed, so the walk stops there.
    assert align(_trace("ab", "\ufffd", "c"), "ab\u00e9c", natural_end=True) == (
        1,
        False,
        0,
    )
    # A token that disagrees with the answer discredits every position.
    assert align(_trace("ab", "x"), "abc", natural_end=True) is None
    # No preamble search: an offset start is a disagreement too.
    assert align(_trace("bc"), "abc", natural_end=True) is None


# --- Distributions ----------------------------------------------------------


def test_known_distribution_keeps_only_unambiguous_reported_tokens() -> None:
    position = Position(
        "a",
        math.log(0.5),
        (
            ("a", math.log(0.5)),
            ("b", math.log(0.2)),
            ("b", math.log(0.1)),
            ("\ufffd", math.log(0.05)),
            ("c", math.log(0.04)),
        ),
    )
    assert known_distribution(position, 5) == pytest.approx(
        {"a": math.log(0.5), "c": math.log(0.04)}
    )
    # K truncates by rank before anything else.
    assert set(known_distribution(position, 1) or {}) == {"a"}
    # The chosen token is added when the top K left it out.
    unlisted = Position("z", math.log(0.01), (("a", math.log(0.9)),))
    assert set(known_distribution(unlisted, 5) or {}) == {"a", "z"}
    # Two different claims about the chosen token: neither is used.
    conflicting = Position("a", math.log(0.3), (("a", math.log(0.5)),))
    assert known_distribution(conflicting, 5) == {}
    # Reported mass past one is not a distribution.
    inflated = Position("a", math.log(0.7), (("a", math.log(0.7)), ("b", -0.2)))
    assert known_distribution(inflated, 5) is None


def _true_kl(p: list[float], q: list[float]) -> float:
    return sum(x * math.log(x / y) for x, y in zip(p, q, strict=True) if x > 0)


def test_kl_lower_bound_never_exceeds_the_full_divergence() -> None:
    rng = random.Random(224)
    for _ in range(500):
        size = rng.randint(2, 30)
        raw_p = [rng.random() ** 3 + 1e-9 for _ in range(size)]
        raw_q = [rng.random() ** 3 + 1e-9 for _ in range(size)]
        p = [value / sum(raw_p) for value in raw_p]
        q = [value / sum(raw_q) for value in raw_q]
        k = rng.randint(1, size)
        top_p = sorted(range(size), key=lambda index: -p[index])[:k]
        top_q = sorted(range(size), key=lambda index: -q[index])[:k]
        bound, mass = kl_lower_bound(
            {str(index): math.log(p[index]) for index in top_p},
            {str(index): math.log(q[index]) for index in top_q},
        )
        assert 0.0 <= bound <= _true_kl(p, q) + 1e-9
        assert 0.0 <= mass <= 1.0


def test_kl_lower_bound_edges() -> None:
    same = {"a": math.log(0.7), "b": math.log(0.2)}
    assert kl_lower_bound(same, same) == pytest.approx((0.0, 0.9))
    # Nothing shared: only the rest bucket, which is all of p.
    assert kl_lower_bound({"a": math.log(0.5)}, {"b": math.log(0.5)}) == pytest.approx(
        (0.0, 0.0)
    )
    # q puts all its reported mass on shared tokens; its rest is floored, not 0.
    bound, _ = kl_lower_bound({"a": math.log(0.5)}, {"a": 0.0, "b": -9999.0})
    assert math.isfinite(bound) and bound > 10


# --- Pairs ------------------------------------------------------------------


def _shaped(tokens: tuple[str, ...], shape: dict[str, float]) -> tuple[Position, ...]:
    return parse_positions(_positions(shape, tokens))


def test_compare_traces_stops_after_the_first_differing_token() -> None:
    anchor = Trace(_shaped(TOKENS, SHARP), ended=True, top_logprobs=5)
    other = Trace(
        _shaped(("The", " answer", " was", " 42", "."), FLAT),
        ended=True,
        top_logprobs=5,
    )
    result = compare_traces(anchor, other, k=5)
    assert result.divergence == 2
    # The differing position shares its context, so it is compared too.
    assert result.comparable == 3
    assert len(result.kl) == 3 and all(value is not None for value in result.kl)
    assert result.top1_scored == 3 and result.top1_agree == 2
    # The first two tokens matched, so the answers agree for two tokens.
    assert result.survival(2) == "survived"
    assert result.survival(3) == "diverged"
    assert not result.identical


def test_survival_tells_a_natural_end_from_a_cap() -> None:
    short = Trace(_shaped(TOKENS[:3], SHARP), ended=True, top_logprobs=5)
    capped = Trace(_shaped(TOKENS[:3], SHARP), ended=False, top_logprobs=5)
    full = Trace(_shaped(TOKENS, SHARP), ended=True, top_logprobs=5)
    # One answer ended where the other went on: they diverged at its end.
    ended_early = compare_traces(short, full, k=5)
    assert ended_early.divergence == 3 and ended_early.comparable == 3
    assert ended_early.survival(4) == "diverged"
    # A cap says nothing about what came next.
    unknown = compare_traces(capped, full, k=5)
    assert unknown.divergence is None
    assert unknown.survival(3) == "survived"
    assert unknown.survival(4) == "censored"
    same = compare_traces(full, full, k=5)
    assert same.identical and same.survival(256) == "survived"
    assert paired_mean_kl(same, same) == (0.0, 0.0)


def _pair(*kl: float | None) -> PairComparison:
    return PairComparison(
        comparable=len(kl),
        divergence=None,
        identical=False,
        kl=kl,
        mass=(),
        top1_agree=0,
        top1_scored=0,
    )


def test_noise_floor_means_cover_the_same_positions() -> None:
    # The repeat scores every position; B's run cannot score its confident
    # ones. Averaging each side over what it scored would put B further.
    repeat = _pair(0.0, 0.0, 0.003, 0.003)
    other = _pair(None, None, 0.003, 0.003)
    assert paired_mean_kl(repeat, other) == (0.003, 0.003)
    # Only positions inside both shared contexts count.
    assert paired_mean_kl(_pair(0.5, 0.1), _pair(0.1)) == (0.5, 0.1)
    assert paired_mean_kl(_pair(0.1, None), _pair(None, 0.1)) is None


# --- compare-ab -------------------------------------------------------------


def test_b_that_departs_from_a_is_detected(tmp_path: Path) -> None:
    a, b = _sides(
        tmp_path,
        a=[_positions(SHARP), _positions(SHARP)],
        b=[_positions(FLAT), _positions(FLAT)],
    )

    report = compare_ab(a_dirs=(a,), b_dirs=(b,))

    assert report.logprobs is not None
    result = report.logprobs
    assert result.in_family
    # Three supported metrics plus logprobs share alpha.
    assert report.alpha_per_metric == pytest.approx(0.05 / 4)
    assert result.verdict is LogprobVerdict.DEPARTS
    assert (result.b_further_units, result.a_further_units) == (len(UNITS), 0)
    assert result.p_value == pytest.approx(2 / 2 ** len(UNITS))
    assert result.common_positions == (len(TOKENS),) * 3
    assert result.runs == {"a": {"usable": 16}, "b": {"usable": 16}}
    assert result.pairs_compared == 2 * len(UNITS)
    assert result.top1_agreement == 1.0
    assert result.kl_mean is not None and result.kl_mean > 0
    assert result.identical_pairs == 2 * len(UNITS)
    assert result.decoding == {"a": "greedy", "b": "greedy"}
    payload = json.loads(report.to_json())["logprobs"]
    assert payload["verdict"] == "departs"
    assert payload["noise_floor"]["b_further_units"] == len(UNITS)
    assert payload["first_divergence"]["16"] == {
        "diverged": 0,
        "survived": 2 * len(UNITS),
        "censored": 0,
    }
    text = format_ab_text(report)
    assert "Logprobs: B departs from A's token distributions" in text
    assert f"B further in {len(UNITS)} of {len(UNITS)} units" in text


def test_identical_distributions_tie_and_detect_nothing(tmp_path: Path) -> None:
    a, b = _sides(
        tmp_path,
        a=[_positions(SHARP), _positions(SHARP)],
        b=[_positions(SHARP), _positions(SHARP)],
    )

    result = compare_ab(a_dirs=(a,), b_dirs=(b,)).logprobs

    assert result is not None
    assert result.verdict is LogprobVerdict.NO_DEPARTURE_DETECTED
    assert result.tied_units == len(UNITS)
    assert result.p_value == 1.0
    assert result.kl_mean == 0.0


def test_b_closer_than_a_repeat_is_flagged(tmp_path: Path) -> None:
    a, b = _sides(
        tmp_path,
        a=[_positions(SHARP), _positions(FLAT)],
        b=[_positions(SHARP), _positions(SHARP)],
    )

    result = compare_ab(a_dirs=(a,), b_dirs=(b,)).logprobs

    assert result is not None
    assert result.verdict is LogprobVerdict.B_CLOSER


def test_one_run_per_side_is_descriptive_only(tmp_path: Path) -> None:
    a, b = _sides(tmp_path, a=[_positions(SHARP)], b=[_positions(FLAT)])

    result = compare_ab(a_dirs=(a,), b_dirs=(b,)).logprobs

    assert result is not None
    assert result.verdict is LogprobVerdict.NO_NOISE_FLOOR
    assert result.p_value is None
    assert result.pairs_compared == len(UNITS)
    assert result.kl_mean is not None and result.kl_mean > 0


def test_unclean_precheck_is_inconclusive(tmp_path: Path) -> None:
    a, b = _sides(
        tmp_path,
        a=[_positions(SHARP), _positions(SHARP)],
        b=[_positions(FLAT), _positions(FLAT)],
    )

    report = compare_ab(a_dirs=(a,), b_dirs=(b,), vary=("temperature",))

    assert report.logprobs is not None
    assert report.logprobs.verdict is LogprobVerdict.INCONCLUSIVE


def test_family_membership_depends_on_what_was_requested(tmp_path: Path) -> None:
    a, b = _sides(tmp_path, a=[_positions(SHARP)], b=[None])
    report = compare_ab(a_dirs=(a,), b_dirs=(b,))
    assert report.logprobs is not None
    assert not report.logprobs.in_family
    assert report.logprobs.verdict is LogprobVerdict.UNSUPPORTED
    assert report.alpha_per_metric == pytest.approx(0.05 / 3)

    # Requested on both sides but every run failed: still in the family,
    # because membership is fixed before anything is read.
    failed = tmp_path / "failed"
    for name in ("a", "b"):
        for unit in UNITS:
            _write(failed / name, unit, 0, None, error="provider refused logprobs")
    report = compare_ab(a_dirs=(failed / "a",), b_dirs=(failed / "b",))
    assert report.logprobs is not None
    assert report.logprobs.in_family
    assert report.logprobs.verdict is LogprobVerdict.UNSUPPORTED
    assert report.logprobs.runs["a"] == {"error": len(UNITS)}
    assert any(
        "recorded no logprobs, for example: provider refused" in note
        for note in report.logprobs.notes
    )
    assert report.alpha_per_metric == pytest.approx(0.05 / 4)


def test_without_logprobs_the_report_is_unchanged(tmp_path: Path) -> None:
    a, b = _sides(tmp_path, a=[None], b=[None])

    report = compare_ab(a_dirs=(a,), b_dirs=(b,))

    assert report.logprobs is None
    assert report.alpha_per_metric == pytest.approx(0.05 / 3)
    assert json.loads(report.to_json())["logprobs"] is None
    assert "Logprobs" not in format_ab_text(report)


def test_runs_that_cannot_be_compared_are_counted_not_used(tmp_path: Path) -> None:
    results = tmp_path / "runs"
    unit = UNITS[0]
    _write(results, unit, 0, _positions(SHARP), reasoning_tokens=12)
    _write(results, unit, 1, _positions(SHARP), skipped=3)
    _write(results, unit, 2, _positions(SHARP), text="The answer was 42.")
    _write(results, unit, 3, _positions(SHARP))

    loaded = {
        run.record.repetition.repetition_index: run
        for run in load_comparison_evidence((results,)).runs
    }
    statuses = {index: load_trace(run)[0] for index, run in loaded.items()}
    assert statuses == {
        0: RunStatus.REASONING,
        1: RunStatus.REASONING,
        2: RunStatus.UNALIGNED,
        3: RunStatus.USABLE,
    }

    # The section changed after the summary was taken: refuse to read it.
    def bump(payload: dict[str, Any]) -> None:
        payload["logprobs"]["positions"][0][1] = -0.5

    edit_sidecar(results, f"{unit}-r3", bump)
    status, trace, reason = load_trace(loaded[3])
    assert status is RunStatus.UNREADABLE and trace is None
    assert reason is not None and "changed after it was loaded" in reason


def test_a_length_stop_is_not_a_natural_end(tmp_path: Path) -> None:
    results = tmp_path / "runs"
    _write(results, UNITS[0], 0, _positions(SHARP), finish_reason="length")
    _write(results, UNITS[0], 1, _positions(SHARP), seen=len(TOKENS) + 4)
    _write(results, UNITS[0], 2, _positions(SHARP))

    ended = {
        run.record.repetition.repetition_index: load_trace(run)[1]
        for run in load_comparison_evidence((results,)).runs
    }
    assert {index: trace.ended for index, trace in ended.items() if trace} == {
        0: False,
        1: False,
        2: True,
    }


def test_logprob_summary_is_strict() -> None:
    good = {
        "top_logprobs": 5,
        "positions_seen": 1,
        "positions_recorded": 1,
        "reasoning_positions_skipped": 0,
        "error": None,
        "positions": [["a", -0.1, []]],
    }
    assert LogprobSummary.from_dict(good).positions_recorded == 1
    changes: tuple[dict[str, Any], ...] = (
        {"top_logprobs": 21},
        {"top_logprobs": 0},
        {"positions_seen": 8193, "positions_recorded": 8193},
        {"positions_seen": 0},
        {"positions": []},
        {"error": "late failure"},
        {"positions": None},
    )
    for change in changes:
        with pytest.raises(ApiEvidenceError):
            LogprobSummary.from_dict({**good, **change})
    missing = dict(good)
    del missing["positions_seen"]
    with pytest.raises(ApiEvidenceError):
        LogprobSummary.from_dict(missing)
