"""Compare per-token log probabilities between the two sides of an A/B.

``workloads run-api --top-logprobs K`` records, for each answer token, its
log probability and the K most likely alternatives the server reported. Two
systems serving the same model the same way should put the same probability
on the same tokens, up to their own run-to-run noise. This module measures
how far apart A and B are, and tests whether B departs from A's first run by
more than A's own repeat does.

What is compared, and why only that:

* Positions whose context is the same on both sides. Two answers condition
  on the same text up to and including their first differing token, so
  those positions are compared and nothing after them is. A run that
  produced hidden reasoning is not compared at all: its answer conditions
  on text that was never persisted, so equal answer prefixes are not equal
  contexts. Tokens are matched by their text. The pre-check is what
  establishes that both sides serve the same model, and so the same
  tokenizer.
* Positions whose token text is verified against ``response.txt``. The walk
  stops at the first token whose text cannot be checked (empty, or a
  partial UTF-8 sequence rendered as U+FFFD), because nothing after it can
  be placed in the answer. A run whose tokens disagree with its own answer
  is not compared.
* A lower bound on the KL divergence between the *reported* distributions.
  Each side reports only its top K, so the vocabulary is coarsened into the
  tokens both sides reported plus one bucket for everything else. By the
  data-processing inequality, KL over that partition never exceeds KL over
  the whole vocabulary. Tokens that render to the same text cannot be told
  apart, and a server that rounds its logprobs bounds the rounded numbers.

The positions themselves are not kept with the loaded evidence. At 20
alternatives and 8192 positions they take tens of megabytes per run, so they
are read here one unit at a time, from the same verified artifact set, and
refused if the section no longer matches the digest taken when it loaded.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from ..collectors.openai_api import (
    _MAX_LOGPROB_ALTERNATIVES,
    _MAX_LOGPROB_TOKEN_CHARS,
    _MAX_VERIFIED_ARTIFACT_BYTES,
    LOGPROB_FLOOR,
    _read_bounded_regular_file,
    artifact_set_is_complete,
)
from ..verify_provider.stats import significant, two_sided_sign_test
from .evidence import (
    API_EVIDENCE_FILENAME,
    SystemRun,
    _artifact_marker_identity_error,
    _resolve_collection_dir,
    logprob_section_digest,
)

RESPONSE_FILENAME = "response.txt"

#: First-divergence horizons, in answer tokens.
SURVIVAL_HORIZONS = (16, 64, 256)

_AMBIGUOUS = "\ufffd"
#: Reported probabilities on one side may sum past one by rounding alone.
#: Past this, the numbers are not a distribution and the position is not
#: scored.
_MASS_TOLERANCE = 1e-4
#: A chosen token listed among the alternatives with a different logprob is
#: two claims about one probability; neither is used.
_CHOSEN_TOLERANCE = 1e-3
#: Flooring only the denominator of the rest bucket can only lower the bound.
_REST_FLOOR = 1e-12
#: Two per-unit means this close are a tie, so summation order cannot decide
#: a unit's sign.
_TIE_REL = 1e-9
_TIE_ABS = 1e-12
_MAX_NOTES = 6
_MAX_REASON_CHARS = 200


class LogprobTraceError(ValueError):
    """Raised when a recorded logprobs section cannot be read as positions."""


class RunStatus(StrEnum):
    USABLE = "usable"
    NO_LOGPROBS = "no_logprobs"
    ERROR = "error"
    REASONING = "reasoning"
    UNREADABLE = "unreadable"
    UNALIGNED = "unaligned"


class LogprobVerdict(StrEnum):
    DEPARTS = "departs"
    B_CLOSER = "b_closer"
    NO_DEPARTURE_DETECTED = "no_departure_detected"
    NO_NOISE_FLOOR = "no_noise_floor"
    UNSUPPORTED = "unsupported"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class Position:
    token: str
    logprob: float
    alternatives: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class Trace:
    """The verified prefix of one run's answer tokens."""

    positions: tuple[Position, ...]
    ended: bool
    """The answer ends naturally right after ``positions``: the text was used
    up, the server said ``stop``, and no position went unrecorded. Anything
    else (a length cap, a recording cap, an unverifiable token) leaves the
    rest of the answer unobserved."""
    top_logprobs: int
    trailing: int = 0
    """Positions after the text was used up, such as an end token. They are
    not part of the answer and are not compared."""


def _logprob(value: Any, *, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LogprobTraceError(f"{where} is not a number")
    try:
        number = float(value)
    except OverflowError as error:
        raise LogprobTraceError(f"{where} is too large to be a logprob") from error
    if not math.isfinite(number) or number > 0.0 or number < LOGPROB_FLOOR:
        raise LogprobTraceError(
            f"{where} is {number!r}, outside [{LOGPROB_FLOOR}, 0] where the "
            "collector writes it"
        )
    return number


def _token(value: Any, *, where: str) -> str:
    if not isinstance(value, str) or len(value) > _MAX_LOGPROB_TOKEN_CHARS:
        raise LogprobTraceError(f"{where} is not a token string")
    return value


def parse_positions(raw: Any) -> tuple[Position, ...]:
    """Read ``logprobs.positions`` exactly as the collector writes it."""
    if not isinstance(raw, list):
        raise LogprobTraceError("logprobs.positions is not a list")
    positions = []
    for index, entry in enumerate(raw):
        where = f"logprobs.positions[{index}]"
        if not isinstance(entry, list) or len(entry) != 3:
            raise LogprobTraceError(f"{where} is not [token, logprob, alternatives]")
        token = _token(entry[0], where=f"{where} token")
        logprob = _logprob(entry[1], where=f"{where} logprob")
        listed = entry[2]
        if not isinstance(listed, list) or len(listed) > _MAX_LOGPROB_ALTERNATIVES:
            raise LogprobTraceError(f"{where} alternatives are not a bounded list")
        alternatives = []
        for slot, item in enumerate(listed):
            spot = f"{where} alternative {slot}"
            if not isinstance(item, list) or len(item) != 2:
                raise LogprobTraceError(f"{spot} is not [token, logprob]")
            alternatives.append(
                (_token(item[0], where=spot), _logprob(item[1], where=spot))
            )
        positions.append(Position(token, logprob, tuple(alternatives)))
    return tuple(positions)


def _verifiable(token: str) -> bool:
    return bool(token) and _AMBIGUOUS not in token


def align(
    positions: Sequence[Position], text: str, *, natural_end: bool
) -> tuple[int, bool, int] | None:
    """``(verified, ended, trailing)`` for ``positions`` against ``text``.

    ``None`` when a token disagrees with the answer: the positions do not
    describe this text, so none of them can be trusted.
    """
    offset = 0
    for index, position in enumerate(positions):
        if offset == len(text):
            return index, natural_end, len(positions) - index
        if not _verifiable(position.token):
            return index, False, 0
        if not text.startswith(position.token, offset):
            return None
        offset += len(position.token)
    if offset == len(text):
        return len(positions), natural_end, 0
    return len(positions), False, 0


def _ranked(position: Position, k: int) -> list[tuple[str, float]]:
    return sorted(position.alternatives, key=lambda item: -item[1])[:k]


def known_distribution(position: Position, k: int) -> dict[str, float] | None:
    """Reported logprobs keyed by token text, or ``None`` if inconsistent.

    Only the top ``k`` alternatives are used, so two sides that asked for
    different K are measured the same way. Text that is empty, partial, or
    listed twice names no single token and is dropped into the rest bucket.
    """
    ranked = _ranked(position, k)
    counts = Counter(token for token, _ in ranked)
    known: dict[str, float] = {}
    for token, logprob in ranked:
        if counts[token] == 1 and _verifiable(token):
            known[token] = logprob
    chosen = position.token
    if _verifiable(chosen) and counts[chosen] <= 1:
        listed = known.get(chosen)
        if listed is None:
            known[chosen] = position.logprob
        elif abs(listed - position.logprob) > _CHOSEN_TOLERANCE:
            del known[chosen]
    if sum(math.exp(value) for value in known.values()) > 1.0 + _MASS_TOLERANCE:
        return None
    return known


def kl_lower_bound(
    p: Mapping[str, float], q: Mapping[str, float]
) -> tuple[float, float]:
    """``(bound, mass)``: KL(p || q) over the shared tokens plus a rest bucket.

    ``mass`` is how much of ``p`` the shared tokens cover. Iterates ``p`` in
    its own order so the floating-point sum does not depend on hashing.
    """
    total = 0.0
    p_mass = 0.0
    q_mass = 0.0
    for token, lp in p.items():
        lq = q.get(token)
        if lq is None:
            continue
        mass = math.exp(lp)
        p_mass += mass
        q_mass += math.exp(lq)
        total += mass * (lp - lq)
    p_rest = 1.0 - p_mass
    if p_rest > 0.0:
        q_rest = max(1.0 - q_mass, _REST_FLOOR)
        total += p_rest * (math.log(p_rest) - math.log(q_rest))
    return max(0.0, total), min(1.0, p_mass)


def _argmax(position: Position, k: int) -> frozenset[str] | None:
    ranked = _ranked(position, k)
    if not ranked:
        return None
    best = ranked[0][1]
    tops = frozenset(token for token, logprob in ranked if logprob == best)
    if not all(_verifiable(token) for token in tops):
        return None
    return tops


@dataclass(frozen=True)
class PairComparison:
    """One run (the anchor) against another, over their shared context."""

    comparable: int
    divergence: int | None
    """The first position whose token differs, or where exactly one answer
    ended naturally while the other went on; ``None`` if neither happened
    within what both recorded."""
    identical: bool
    kl: tuple[float | None, ...]
    """KL lower bound per comparable position; ``None`` where unscorable."""
    mass: tuple[float, ...]
    top1_agree: int
    top1_scored: int

    def survival(self, horizon: int) -> str:
        if self.divergence is not None:
            return "diverged" if self.divergence < horizon else "survived"
        if self.identical or self.comparable >= horizon:
            return "survived"
        return "censored"


def paired_mean_kl(
    first: PairComparison, second: PairComparison
) -> tuple[float, float] | None:
    """Mean KL of two comparisons from one anchor over the same positions.

    Only positions inside both shared contexts that both comparisons could
    score count, so an unscorable position on one side cannot move its mean
    alone. ``None`` when no position qualifies."""
    limit = min(first.comparable, second.comparable)
    pairs = [
        (a, b)
        for a, b in zip(first.kl[:limit], second.kl[:limit], strict=True)
        if a is not None and b is not None
    ]
    if not pairs:
        return None
    return (
        statistics.fmean(a for a, _ in pairs),
        statistics.fmean(b for _, b in pairs),
    )


def compare_traces(anchor: Trace, other: Trace, *, k: int) -> PairComparison:
    x, y = anchor.positions, other.positions
    n = min(len(x), len(y))
    divergence = next((i for i in range(n) if x[i].token != y[i].token), None)
    if divergence is None and len(x) != len(y):
        shorter = anchor if len(x) == n else other
        if shorter.ended:
            divergence = n
    identical = divergence is None and anchor.ended and other.ended and len(x) == len(y)
    comparable = divergence + 1 if divergence is not None and divergence < n else n
    kl: list[float | None] = []
    mass: list[float] = []
    agree = scored = 0
    for index in range(comparable):
        p = known_distribution(x[index], k)
        q = known_distribution(y[index], k)
        if p is None or q is None:
            kl.append(None)
        else:
            bound, covered = kl_lower_bound(p, q)
            kl.append(bound)
            mass.append(covered)
        tops_x, tops_y = _argmax(x[index], k), _argmax(y[index], k)
        if tops_x is not None and tops_y is not None:
            scored += 1
            agree += bool(tops_x & tops_y)
    return PairComparison(
        comparable=comparable,
        divergence=divergence,
        identical=identical,
        kl=tuple(kl),
        mass=tuple(mass),
        top1_agree=agree,
        top1_scored=scored,
    )


def _unreadable(reason: str) -> tuple[RunStatus, Trace | None, str | None]:
    return RunStatus.UNREADABLE, None, reason


def load_trace(run: SystemRun) -> tuple[RunStatus, Trace | None, str | None]:
    """Read one run's verified answer tokens, or say why they are unusable."""
    evidence = run.api_evidence
    summary = None if evidence is None else evidence.logprobs
    if evidence is None or summary is None:
        return RunStatus.NO_LOGPROBS, None, None
    if summary.error is not None:
        return RunStatus.ERROR, None, summary.error
    if summary.reasoning_positions_skipped or (evidence.usage.reasoning_tokens or 0):
        return RunStatus.REASONING, None, None
    collection = run.verification.collection_dir
    directory = (
        None
        if collection is None
        else _resolve_collection_dir(
            collection, results_dir=run.source_results_dir, run_id=run.record.run_id
        )
    )
    if directory is None:
        return _unreadable("its collection directory no longer resolves")
    marker_error = _artifact_marker_identity_error(directory, run_id=run.record.run_id)
    if marker_error is not None:
        return _unreadable(marker_error)
    try:
        complete = artifact_set_is_complete(directory)
    except OSError:  # pragma: no cover - defensive
        complete = False
    if not complete:
        return _unreadable("its artifact set no longer matches its marker")
    raw = _read_bounded_regular_file(
        directory / API_EVIDENCE_FILENAME, _MAX_VERIFIED_ARTIFACT_BYTES
    )
    if raw is None:
        return _unreadable(f"{API_EVIDENCE_FILENAME} is no longer readable")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError):
        return _unreadable(f"{API_EVIDENCE_FILENAME} no longer parses")
    section = payload.get("logprobs") if isinstance(payload, dict) else None
    if section is None or logprob_section_digest(section) != summary.digest:
        return _unreadable(
            f"the logprobs in {API_EVIDENCE_FILENAME} changed after it was loaded"
        )
    if payload.get("reasoning_content_returned") is True:
        return RunStatus.REASONING, None, None
    try:
        positions = parse_positions(section.get("positions"))
    except LogprobTraceError as exc:
        return _unreadable(str(exc))
    text_raw = _read_bounded_regular_file(
        directory / RESPONSE_FILENAME, _MAX_VERIFIED_ARTIFACT_BYTES
    )
    if text_raw is None:
        return _unreadable(f"{RESPONSE_FILENAME} is not readable")
    try:
        text = text_raw.decode("utf-8")
    except UnicodeError:
        return _unreadable(f"{RESPONSE_FILENAME} is not UTF-8")
    natural_end = (
        payload.get("finish_reason") == "stop"
        and summary.positions_recorded == summary.positions_seen
    )
    aligned = align(positions, text, natural_end=natural_end)
    if aligned is None:
        return (
            RunStatus.UNALIGNED,
            None,
            f"a recorded token disagrees with {RESPONSE_FILENAME}",
        )
    verified, ended, trailing = aligned
    return (
        RunStatus.USABLE,
        Trace(
            positions=positions[:verified],
            ended=ended,
            top_logprobs=summary.top_logprobs,
            trailing=trailing,
        ),
        None,
    )


_Pairs = Mapping[Any, tuple[Sequence[SystemRun], Sequence[SystemRun]]]


def _asked(run: SystemRun) -> bool:
    return run.api_evidence is not None and run.api_evidence.logprobs is not None


def logprobs_requested(pairs: _Pairs) -> bool:
    """Whether both sides asked for logprobs on at least one paired run.

    This depends only on how the runs were collected, not on what they
    returned, so it can decide whether the test joins the Bonferroni family
    before anything is compared.
    """
    return any(_asked(run) for a_runs, _ in pairs.values() for run in a_runs) and any(
        _asked(run) for _, b_runs in pairs.values() for run in b_runs
    )


def logprobs_recorded(pairs: _Pairs) -> bool:
    """Whether either side asked for logprobs on any paired run."""
    return any(
        _asked(run) for a_runs, b_runs in pairs.values() for run in (*a_runs, *b_runs)
    )


def _decoding(runs: Sequence[SystemRun]) -> str | None:
    kinds = set()
    for run in runs:
        temperature = run.decode_settings.temperature
        if temperature is None:
            kinds.add("unknown")
        elif temperature == 0:
            kinds.add("greedy")
        else:
            kinds.add("sampled")
    if not kinds:
        return None
    return kinds.pop() if len(kinds) == 1 else "mixed"


@dataclass(frozen=True)
class LogprobResult:
    verdict: LogprobVerdict
    in_family: bool
    runs: dict[str, dict[str, int]]
    top_logprobs: dict[str, list[int]]
    decoding: dict[str, str | None]
    pairs_compared: int
    positions_compared: int
    positions_unscored: int
    trailing_positions: int
    top1_agreement: float | None
    kl_mean: float | None
    kl_pair_median: float | None
    kl_pair_max: float | None
    shared_mass: float | None
    identical_pairs: int
    survival: dict[int, dict[str, int]]
    units_with_floor: int
    units_scored: int
    units_skipped: dict[str, int]
    b_further_units: int
    a_further_units: int
    tied_units: int
    common_positions: tuple[int, int, int] | None
    p_value: float | None
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        def rounded(value: float | None) -> float | None:
            return None if value is None else significant(value)

        return {
            "verdict": self.verdict.value,
            "in_bonferroni_family": self.in_family,
            "runs": {side: dict(counts) for side, counts in self.runs.items()},
            "top_logprobs": {side: list(ks) for side, ks in self.top_logprobs.items()},
            "decoding": dict(self.decoding),
            "pairs_compared": self.pairs_compared,
            "positions_compared": self.positions_compared,
            "positions_unscored": self.positions_unscored,
            "trailing_positions_not_compared": self.trailing_positions,
            "top1_agreement": rounded(self.top1_agreement),
            "kl_lower_bound_per_token": {
                "pooled_mean": rounded(self.kl_mean),
                "median_of_pair_means": rounded(self.kl_pair_median),
                "max_of_pair_means": rounded(self.kl_pair_max),
            },
            "shared_mass": rounded(self.shared_mass),
            "identical_pairs": self.identical_pairs,
            "first_divergence": {
                str(horizon): dict(counts) for horizon, counts in self.survival.items()
            },
            "noise_floor": {
                "units_with_floor": self.units_with_floor,
                "units_scored": self.units_scored,
                "units_skipped": dict(self.units_skipped),
                "b_further_units": self.b_further_units,
                "a_further_units": self.a_further_units,
                "tied_units": self.tied_units,
                "common_positions": (
                    None
                    if self.common_positions is None
                    else dict(
                        zip(
                            ("min", "median", "max"), self.common_positions, strict=True
                        )
                    )
                ),
                "p_value": rounded(self.p_value),
            },
            "notes": list(self.notes),
        }


def compare_logprobs(
    pairs: _Pairs,
    *,
    order: Callable[[SystemRun], Any],
    alpha: float,
    attributable: bool,
    in_family: bool,
) -> LogprobResult:
    """Describe A against B and run the noise-floor test, one unit at a time.

    Descriptive pairs are A's i-th usable run against B's i-th. The test
    takes A's first usable run as the anchor and asks whether B's second
    usable run sits further from it than A's second does. Matching the
    comparators by ordinal puts them in the same place in each side's
    sequence (repetition, seed, cache warmth), which is what makes them
    exchangeable when B serves exactly like A. The two-sided sign test runs
    over units; ``departs`` needs B further in more units.
    """
    statuses: dict[str, Counter[str]] = {"a": Counter(), "b": Counter()}
    ks: dict[str, set[int]] = {"a": set(), "b": set()}
    usable_runs: dict[str, list[SystemRun]] = {"a": [], "b": []}
    notes: list[str] = []
    first_error: dict[str, str] = {}
    pair_means: list[float] = []
    kl_values: list[float] = []
    masses: list[float] = []
    pairs_compared = positions = unscored = trailing = identical = 0
    agree = top1_scored = 0
    survival = {
        horizon: Counter({"diverged": 0, "survived": 0, "censored": 0})
        for horizon in SURVIVAL_HORIZONS
    }
    units_with_floor = 0
    skipped: Counter[str] = Counter()
    b_further = a_further = tied = 0
    common: list[int] = []

    for a_runs, b_runs in pairs.values():
        usable: dict[str, list[Trace]] = {"a": [], "b": []}
        for side, runs in (("a", a_runs), ("b", b_runs)):
            for run in sorted(runs, key=order):
                status, trace, reason = load_trace(run)
                statuses[side][status.value] += 1
                if trace is not None:
                    usable[side].append(trace)
                    usable_runs[side].append(run)
                    ks[side].add(trace.top_logprobs)
                    trailing += trace.trailing
                elif status is RunStatus.ERROR and reason is not None:
                    first_error.setdefault(side, reason)
                elif reason is not None and len(notes) < _MAX_NOTES:
                    notes.append(
                        f"{side.upper()} run {run.run_id} is {status.value}: "
                        f"{reason[:_MAX_REASON_CHARS]}"
                    )
        for x, y in zip(usable["a"], usable["b"], strict=False):
            result = compare_traces(x, y, k=min(x.top_logprobs, y.top_logprobs))
            pairs_compared += 1
            positions += result.comparable
            identical += result.identical
            agree += result.top1_agree
            top1_scored += result.top1_scored
            scored = [value for value in result.kl if value is not None]
            unscored += len(result.kl) - len(scored)
            kl_values.extend(scored)
            masses.extend(result.mass)
            if scored:
                pair_means.append(statistics.fmean(scored))
            for horizon in SURVIVAL_HORIZONS:
                survival[horizon][result.survival(horizon)] += 1
        if len(usable["a"]) < 2 or len(usable["b"]) < 2:
            continue
        units_with_floor += 1
        anchor, a_repeat, b_repeat = usable["a"][0], usable["a"][1], usable["b"][1]
        k = min(anchor.top_logprobs, a_repeat.top_logprobs, b_repeat.top_logprobs)
        to_a = compare_traces(anchor, a_repeat, k=k)
        to_b = compare_traces(anchor, b_repeat, k=k)
        limit = min(to_a.comparable, to_b.comparable)
        if limit == 0:
            skipped["no_common_positions"] += 1
            continue
        means = paired_mean_kl(to_a, to_b)
        if means is None:
            skipped["unscorable"] += 1
            continue
        s_a, s_b = means
        common.append(limit)
        if math.isclose(s_a, s_b, rel_tol=_TIE_REL, abs_tol=_TIE_ABS):
            tied += 1
        elif s_b > s_a:
            b_further += 1
        else:
            a_further += 1

    units_scored = b_further + a_further + tied
    p_value = two_sided_sign_test(b_further, a_further) if units_scored else None
    if pairs_compared == 0:
        verdict = LogprobVerdict.UNSUPPORTED
        notes.insert(0, "no unit has a usable logprob trace on both sides")
    elif units_scored == 0:
        verdict = LogprobVerdict.NO_NOISE_FLOOR
        notes.insert(
            0,
            "the noise-floor test needs a unit with two usable runs on each "
            "side and positions both comparisons share; the figures above "
            "are descriptive only",
        )
    elif not attributable:
        verdict = LogprobVerdict.INCONCLUSIVE
    elif p_value is not None and p_value <= alpha and b_further > a_further:
        verdict = LogprobVerdict.DEPARTS
    elif p_value is not None and p_value <= alpha and a_further > b_further:
        verdict = LogprobVerdict.B_CLOSER
    else:
        verdict = LogprobVerdict.NO_DEPARTURE_DETECTED
    for side, reason in sorted(first_error.items()):
        notes.append(
            f"{statuses[side]['error']} {side.upper()} run(s) recorded no "
            f"logprobs, for example: {reason[:_MAX_REASON_CHARS]}"
        )
    if statuses["a"]["reasoning"] or statuses["b"]["reasoning"]:
        notes.append(
            "runs that produced hidden reasoning are not compared: their "
            "answers condition on text that was never recorded"
        )
    decoding = {side: _decoding(usable_runs[side]) for side in ("a", "b")}
    if "sampled" in decoding.values() or "mixed" in decoding.values():
        notes.append(
            "sampled decoding makes answers diverge sooner, which shortens "
            "what can be compared; compare at temperature 0 to see further"
        )
    ordered_common = sorted(common)
    return LogprobResult(
        verdict=verdict,
        in_family=in_family,
        runs={side: dict(sorted(counts.items())) for side, counts in statuses.items()},
        top_logprobs={side: sorted(values) for side, values in ks.items()},
        decoding=decoding,
        pairs_compared=pairs_compared,
        positions_compared=positions,
        positions_unscored=unscored,
        trailing_positions=trailing,
        top1_agreement=agree / top1_scored if top1_scored else None,
        kl_mean=statistics.fmean(kl_values) if kl_values else None,
        kl_pair_median=statistics.median(pair_means) if pair_means else None,
        kl_pair_max=max(pair_means) if pair_means else None,
        shared_mass=statistics.fmean(masses) if masses else None,
        identical_pairs=identical,
        survival={horizon: dict(counts) for horizon, counts in survival.items()},
        units_with_floor=units_with_floor,
        units_scored=units_scored,
        units_skipped=dict(sorted(skipped.items())),
        b_further_units=b_further,
        a_further_units=a_further,
        tied_units=tied,
        common_positions=(
            None
            if not ordered_common
            else (
                ordered_common[0],
                int(statistics.median_low(ordered_common)),
                ordered_common[-1],
            )
        ),
        p_value=p_value,
        notes=tuple(notes),
    )


_VERDICT_TEXT = {
    LogprobVerdict.DEPARTS: (
        "B departs from A's token distributions by more than A's own repeat does"
    ),
    LogprobVerdict.B_CLOSER: (
        "B sits closer to A's first run than A's own repeat does; the runs "
        "are not exchangeable, so check how each side was collected"
    ),
    LogprobVerdict.NO_DEPARTURE_DETECTED: (
        "no departure detected (this does not show the distributions match)"
    ),
    LogprobVerdict.NO_NOISE_FLOOR: "descriptive only (no noise floor)",
    LogprobVerdict.UNSUPPORTED: "not measurable",
    LogprobVerdict.INCONCLUSIVE: "inconclusive (pre-check is not clean)",
}


def _counts(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{name} {count}" for name, count in counts.items()) or "none"


def format_logprob_lines(result: LogprobResult) -> list[str]:
    lines = [f"Logprobs: {_VERDICT_TEXT[result.verdict]}"]
    if result.p_value is not None:
        lines.append(
            f"  noise floor: B further in {result.b_further_units} of "
            f"{result.units_scored} units, A's repeat further in "
            f"{result.a_further_units}, tied {result.tied_units}; sign test p = "
            f"{significant(result.p_value)}"
        )
    if result.common_positions is not None:
        low, middle, high = result.common_positions
        lines.append(f"  positions per unit: min {low}, median {middle}, max {high}")
    if result.pairs_compared:
        parts = [
            f"{result.pairs_compared} pairs over {result.positions_compared} "
            "shared-context positions"
        ]
        if result.top1_agreement is not None:
            parts.append(f"top-1 agreement {100 * result.top1_agreement:.4g}%")
        if result.kl_mean is not None:
            parts.append(
                f"KL lower bound per token: mean {significant(result.kl_mean)}, "
                f"median of pair means {significant(result.kl_pair_median or 0.0)}, "
                f"max {significant(result.kl_pair_max or 0.0)}"
            )
        lines.append("  " + "; ".join(parts))
        survival = "; ".join(
            f"by {horizon}: diverged {counts['diverged']}, survived "
            f"{counts['survived']}, censored {counts['censored']}"
            for horizon, counts in result.survival.items()
        )
        lines.append(f"  first divergence {survival}")
    lines.append(
        f"  runs: A {_counts(result.runs['a'])}; B {_counts(result.runs['b'])}"
    )
    ks = "; ".join(
        f"{side.upper()} K {', '.join(map(str, values)) or '-'}, "
        f"{result.decoding[side] or 'no usable runs'}"
        for side, values in result.top_logprobs.items()
    )
    lines.append(f"  recorded: {ks}")
    for note in result.notes:
        lines.append(f"  note: {note}")
    return lines
