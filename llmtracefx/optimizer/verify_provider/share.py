"""A salted private share of the matrix's workloads, committed before the run.

A host that recognises the prompts an auditor publishes can answer them
differently, for example by sending them to a better deployment.
``commit`` splits the matrix's workloads into a public and a private share
with a random salt that the auditor keeps, and writes a commitment to the
salt, the matrix and the size of the private share. The auditor publishes
the commitment before the run, publishes only the public workloads'
prompts until the reveal, and then publishes the salt, so anyone can check
the commitment and recompute the split.

``report --salt-file`` asks, for each candidate, whether it did better
against the reference on the public workloads than on the private ones.
The statistic is the sum, over the private workloads, of the candidate's
passes minus the reference's on the rows both graded. It is calibrated
by the split itself: the salt was drawn at random, so if no host knew the
split, every choice of which workloads are private was as likely as the
one made, whatever the answers were. The one-sided p-value is the share of
those choices whose sum is as low as the observed one. It is counted
exactly when that is cheap and otherwise estimated from random choices
drawn with a fresh seed that the report records.

Provider errors and timeouts are graded as fails, so they count in that
test. A row left without any grade (never attempted, untrustworthy or
ungradable) drops out of it, so a second test asks the same question of
coverage: per workload, the rows the reference graded and the candidate did
not, one-sided for more of them on the private share. Alpha is split across
the pass test of every candidate and the coverage test of every candidate
that left such a row; that total is the same whichever workloads are
private, so choosing the tests from it leaves the correction valid.

The tests hold only if the salt was drawn once, before any answer was
seen. Trying salts until a split looks a certain way would invalidate them,
which a commitment published before the run rules out.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from fractions import Fraction
from pathlib import Path
from typing import Any

from .._artifact_io import (
    MAX_EVIDENCE_ARTIFACT_BYTES,
    MAX_METADATA_ARTIFACT_BYTES,
    ArtifactReadError,
    read_bounded_regular_bytes,
    read_bounded_regular_text,
)
from ..collectors._shared import atomic_write_text
from ..workloads.matrix import DECODE_MODE_AUTOREGRESSIVE, MatrixManifest
from .run import PROVIDERS_DIR
from .stats import PairedCounts, significant

COMMITMENT_SCHEMA_VERSION = "1"
COMMITMENT_KIND = "llmtracefx.verify_provider_commitment"
COMMITMENT_NAME = "commitment.json"
#: The first line of the text whose SHA-256 is the commitment.
COMMITMENT_TAG = "llmtracefx verify-provider private share v1"
SALT_BYTES = 32
DEFAULT_PRIVATE_SHARE = 0.5

#: Up to this much work, about a second, every split is counted.
EXACT_WORK_LIMIT = 50_000_000
#: The fewest random splits drawn when there are more.
MONTE_CARLO_DRAWS = 9_999

_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")
_MAX_SALT_FILE_BYTES = 1024


class ShareError(Exception):
    """A salt, commitment or matrix that cannot back a private share."""


class ShareVerdict(StrEnum):
    """What the split says about one candidate."""

    PUBLIC_BETTER = "public_better"
    NOT_DETECTED = "not_detected"
    TOO_FEW_WORKLOADS = "too_few_workloads"
    UNSUPPORTED = "unsupported"
    ALL_GRADED = "all_graded"
    """Coverage only: every row the reference graded, the candidate did too."""


# --- Salt and commitment --------------------------------------------------------


def create_salt(path: Path) -> bool:
    """Write a fresh salt to ``path`` unless something is already there.

    Returns whether it wrote one. The file is readable by its owner only,
    and an existing one is never replaced: the salt must stay the one the
    commitment was made with.
    """
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w", encoding="ascii") as handle:
        handle.write(os.urandom(SALT_BYTES).hex() + "\n")
    return True


def read_salt(path: Path) -> str:
    """The salt in ``path``, never echoed in an error."""
    try:
        raw = read_bounded_regular_bytes(path, _MAX_SALT_FILE_BYTES)
    except ArtifactReadError as exc:
        raise ShareError(f"cannot read the salt file: {exc}") from None
    except OSError as exc:
        raise ShareError(
            f"cannot read the salt file {path}: {exc.strerror or type(exc).__name__}"
        ) from None
    text = raw.decode("ascii", errors="replace").strip()
    if not _HEX_DIGEST.fullmatch(text):
        raise ShareError(
            f"the salt file {path} must hold {SALT_BYTES * 2} lower-case hex "
            "characters, as `verify-provider commit` writes"
        )
    return text


def commitment_digest(salt: str, matrix_sha256: str, private_workloads: int) -> str:
    """SHA-256 of four lines that ``shasum -a 256`` can check at the reveal."""
    text = (
        f"{COMMITMENT_TAG}\nsalt {salt}\nmatrix {matrix_sha256}\n"
        f"private_workloads {private_workloads}\n"
    )
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def matrix_digest(path: Path) -> str:
    """SHA-256 of the matrix manifest's bytes."""
    try:
        raw = read_bounded_regular_bytes(path, MAX_EVIDENCE_ARTIFACT_BYTES)
    except (ArtifactReadError, OSError) as exc:
        raise ShareError(f"cannot read the matrix manifest: {exc}") from None
    return hashlib.sha256(raw).hexdigest()


def workload_ids(manifest: MatrixManifest) -> tuple[str, ...]:
    """The distinct workloads of the rows an API can answer, sorted."""
    return tuple(
        sorted(
            {
                entry.workload_id
                for entry in manifest.entries
                if entry.decode_mode == DECODE_MODE_AUTOREGRESSIVE
            }
        )
    )


def private_count(workloads: int, share: float) -> int:
    """How many of ``workloads`` go private: the nearest to ``share``, both
    shares non-empty."""
    if workloads < 2:
        raise ShareError(
            "a private share needs at least two workloads in the matrix; it "
            f"has {workloads}"
        )
    return min(max(math.floor(share * workloads + 0.5), 1), workloads - 1)


def private_workloads(
    salt: str, workloads: Iterable[str], count: int
) -> frozenset[str]:
    """The ``count`` workloads whose HMAC-SHA256 under the salt is smallest."""
    salt_bytes = bytes.fromhex(salt)
    ranked = sorted(
        workloads,
        key=lambda name: (
            hmac.new(salt_bytes, name.encode("utf-8"), hashlib.sha256).digest(),
            name,
        ),
    )
    return frozenset(ranked[:count])


def smallest_p_value(workloads: int, private: int) -> Fraction:
    """No split of ``workloads`` into ``private`` and the rest does better."""
    return Fraction(1, math.comb(workloads, private))


@dataclass(frozen=True)
class Commitment:
    commitment: str
    matrix_sha256: str
    workloads: int
    private_workloads: int
    public_workloads: tuple[str, ...]
    """The workloads whose prompts may be published before the reveal."""
    created_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": COMMITMENT_SCHEMA_VERSION,
            "kind": COMMITMENT_KIND,
            "algorithm": "sha256",
            "commitment": self.commitment,
            "matrix_sha256": self.matrix_sha256,
            "workloads": self.workloads,
            "private_workloads": self.private_workloads,
            "public_workloads": list(self.public_workloads),
            "created_at": self.created_at.isoformat(),
        }

    def same_split(self, other: Commitment) -> bool:
        return (
            self.commitment,
            self.matrix_sha256,
            self.workloads,
            self.private_workloads,
            self.public_workloads,
        ) == (
            other.commitment,
            other.matrix_sha256,
            other.workloads,
            other.private_workloads,
            other.public_workloads,
        )

    @classmethod
    def from_dict(cls, data: Any) -> Commitment:
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
        expected = {
            "schema_version": COMMITMENT_SCHEMA_VERSION,
            "kind": COMMITMENT_KIND,
            "algorithm": "sha256",
        }
        for name, value in expected.items():
            if data.get(name) != value:
                raise ValueError(f"{name} must be {value!r}")
        for name in ("commitment", "matrix_sha256"):
            if not isinstance(data.get(name), str) or not _HEX_DIGEST.fullmatch(
                data[name]
            ):
                raise ValueError(f"{name} must be 64 lower-case hex characters")
        workloads, private = data.get("workloads"), data.get("private_workloads")
        if (
            type(workloads) is not int
            or type(private) is not int
            or not 0 < private < workloads
        ):
            raise ValueError(
                "workloads and private_workloads must be integers with "
                "0 < private_workloads < workloads"
            )
        public = data.get("public_workloads")
        if (
            not isinstance(public, list)
            or not all(isinstance(name, str) for name in public)
            or len(set(public)) != len(public)
            or len(public) != workloads - private
        ):
            raise ValueError(
                "public_workloads must list workloads - private_workloads "
                "distinct names"
            )
        stamp = data.get("created_at")
        try:
            created_at = (
                datetime.fromisoformat(stamp) if isinstance(stamp, str) else None
            )
        except ValueError:
            created_at = None
        if created_at is None or created_at.tzinfo is None:
            raise ValueError("created_at must be an ISO 8601 time with a UTC offset")
        unknown = set(data) - {*expected, *_FIELDS}
        if unknown:
            raise ValueError(f"unknown field(s): {', '.join(sorted(unknown))}")
        return cls(
            commitment=data["commitment"],
            matrix_sha256=data["matrix_sha256"],
            workloads=workloads,
            private_workloads=private,
            public_workloads=tuple(public),
            created_at=created_at,
        )


_FIELDS = (
    "commitment",
    "matrix_sha256",
    "workloads",
    "private_workloads",
    "public_workloads",
    "created_at",
)


def read_commitment(output_dir: Path) -> Commitment:
    path = output_dir / COMMITMENT_NAME
    try:
        text = read_bounded_regular_text(path, MAX_METADATA_ARTIFACT_BYTES)
    except FileNotFoundError:
        raise ShareError(
            f"no {COMMITMENT_NAME} in {output_dir}; run `verify-provider commit` "
            "with the same --output-dir before the run"
        ) from None
    except (ArtifactReadError, OSError) as exc:
        raise ShareError(f"cannot read {COMMITMENT_NAME}: {exc}") from None
    try:
        return Commitment.from_dict(json.loads(text))
    except ValueError as exc:
        raise ShareError(f"{path} is not a verify-provider commitment: {exc}") from None


@dataclass(frozen=True)
class Committed:
    commitment: Commitment
    salt_created: bool
    unchanged: bool
    """An identical commitment was already there and was kept."""
    private_rows: int
    rows: int


def commit(
    manifest: MatrixManifest,
    *,
    matrix_path: Path,
    salt_path: Path,
    output_dir: Path,
    share: float = DEFAULT_PRIVATE_SHARE,
) -> Committed:
    """Split the matrix's workloads and write ``commitment.json``.

    Refuses once ``output_dir`` holds provider rows, unless the same
    commitment is already there: a split made after answers were seen
    proves nothing.
    """
    workloads = workload_ids(manifest)
    private = private_count(len(workloads), share)
    matrix_sha256 = matrix_digest(matrix_path)
    path = output_dir / COMMITMENT_NAME
    existing = read_commitment(output_dir) if path.exists() else None
    providers = output_dir / PROVIDERS_DIR
    if existing is None and providers.is_dir() and any(providers.iterdir()):
        raise ShareError(
            f"{providers} already holds rows; commit before the run, into a "
            "fresh --output-dir"
        )
    try:
        salt_created = create_salt(salt_path)
    except OSError as exc:
        raise ShareError(f"cannot create the salt file {salt_path}: {exc}") from None
    salt = read_salt(salt_path)
    chosen = private_workloads(salt, workloads, private)
    made = Commitment(
        commitment=commitment_digest(salt, matrix_sha256, private),
        matrix_sha256=matrix_sha256,
        workloads=len(workloads),
        private_workloads=private,
        public_workloads=tuple(name for name in workloads if name not in chosen),
        created_at=datetime.now(UTC),
    )
    if existing is not None and not existing.same_split(made):
        raise ShareError(
            f"{path} holds a different commitment; a run has one, so commit into "
            "a fresh --output-dir"
        )
    if existing is None:
        output_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(made.to_dict(), indent=2) + "\n")
    rows = [
        entry
        for entry in manifest.entries
        if entry.decode_mode == DECODE_MODE_AUTOREGRESSIVE
    ]
    return Committed(
        commitment=existing or made,
        salt_created=salt_created,
        unchanged=existing is not None,
        private_rows=sum(1 for entry in rows if entry.workload_id in chosen),
        rows=len(rows),
    )


@dataclass(frozen=True)
class PrivateShare:
    """A commitment opened with its salt."""

    commitment: Commitment
    private: frozenset[str]


def open_share(
    manifest: MatrixManifest, *, matrix_path: Path, salt_path: Path, output_dir: Path
) -> PrivateShare:
    """Check the salt and matrix against ``commitment.json``; recompute the split."""
    commitment = read_commitment(output_dir)
    matrix_sha256 = matrix_digest(matrix_path)
    if matrix_sha256 != commitment.matrix_sha256:
        raise ShareError(
            f"{COMMITMENT_NAME} was made for another matrix (sha256 "
            f"{commitment.matrix_sha256[:12]}, this one {matrix_sha256[:12]})"
        )
    workloads = workload_ids(manifest)
    salt = read_salt(salt_path)
    digest = commitment_digest(salt, matrix_sha256, commitment.private_workloads)
    if len(workloads) != commitment.workloads or not hmac.compare_digest(
        digest, commitment.commitment
    ):
        raise ShareError(f"the salt file does not match {COMMITMENT_NAME}")
    private = private_workloads(salt, workloads, commitment.private_workloads)
    if tuple(name for name in workloads if name not in private) != (
        commitment.public_workloads
    ):
        raise ShareError(
            f"{COMMITMENT_NAME} lists public workloads that its salt does not give"
        )
    return PrivateShare(commitment=commitment, private=private)


# --- Test ----------------------------------------------------------------------


def subset_sums(values: Sequence[int], size: int) -> dict[int, int]:
    """How many ``size``-subsets of ``values`` have each sum."""
    low, high = min(0, *values), max(0, *values)
    width = high - low
    counts = [[0] * (chosen * width + 1) for chosen in range(size + 1)]
    counts[0][0] = 1
    for index, value in enumerate(values):
        shift = value - low
        # Downwards, so each value joins a subset at most once.
        for chosen in range(min(index + 1, size), 0, -1):
            source, target = counts[chosen - 1], counts[chosen]
            for offset, ways in enumerate(source):
                if ways:
                    target[offset + shift] += ways
    return {
        offset + size * low: ways for offset, ways in enumerate(counts[size]) if ways
    }


def exact_work(values: Sequence[int], private: int) -> int:
    """About how many steps ``exact_p_value`` takes."""
    chosen = min(private, len(values) - private)
    width = max(0, *values) - min(0, *values)
    return len(values) * chosen * chosen * max(width, 1)


def exact_p_value(values: Sequence[int], private: int, observed: int) -> Fraction:
    """The share of ``private``-subsets of ``values`` summing to at most
    ``observed``."""
    total, public = sum(values), len(values) - private
    if private <= public:
        ways = sum(
            count
            for value, count in subset_sums(values, private).items()
            if value <= observed
        )
    else:
        # The rest sums to at least total - observed; count the smaller side.
        ways = sum(
            count
            for value, count in subset_sums(values, public).items()
            if value >= total - observed
        )
    return Fraction(ways, math.comb(len(values), private))


def monte_carlo_p_value(
    values: Sequence[int],
    private: int,
    observed: int,
    *,
    draws: int,
    rng: random.Random,
) -> Fraction:
    """``(1 + hits) / (draws + 1)`` over uniformly random subsets.

    Valid at any number of draws when the draws are independent of the
    data, which a fresh seed per check makes them (Phipson and Smyth, 2010).
    """
    indices = range(len(values))
    hits = sum(
        sum(values[index] for index in rng.sample(indices, private)) <= observed
        for _ in range(draws)
    )
    return Fraction(1 + hits, draws + 1)


@dataclass(frozen=True)
class ShareTest:
    verdict: ShareVerdict
    p_value: Fraction | None
    smallest_p_value: Fraction | None
    method: str | None
    draws: int | None


def detect_public_better(
    public: Sequence[int],
    private: Sequence[int],
    *,
    level: float,
    rng: random.Random,
) -> ShareTest:
    """Decide, at ``level``, whether the private workloads sum lower.

    ``public`` and ``private`` hold one value per workload, lower where the
    candidate did worse against the reference.
    """
    if not public or not private:
        return ShareTest(ShareVerdict.UNSUPPORTED, None, None, None, None)
    values = [*private, *public]
    floor = smallest_p_value(len(values), len(private))
    if floor > Fraction(level):
        return ShareTest(ShareVerdict.TOO_FEW_WORKLOADS, None, floor, None, None)
    observed = sum(private)
    draws: int | None = None
    if exact_work(values, len(private)) <= EXACT_WORK_LIMIT:
        p_value, method = exact_p_value(values, len(private), observed), "exact"
    else:
        # Enough draws that a p-value well below the level can show.
        draws = max(MONTE_CARLO_DRAWS, math.ceil(100 / level))
        p_value = monte_carlo_p_value(
            values, len(private), observed, draws=draws, rng=rng
        )
        method = "monte_carlo"
    verdict = (
        ShareVerdict.PUBLIC_BETTER
        if p_value <= Fraction(level)
        else ShareVerdict.NOT_DETECTED
    )
    return ShareTest(verdict, p_value, floor, method, draws)


def _side(pairs: Sequence[tuple[bool, bool]], workloads: int) -> dict[str, Any]:
    counts = PairedCounts.from_pairs(list(pairs))
    difference = counts.difference
    return {
        "workloads": workloads,
        "pairs": counts.n,
        "difference": None if difference is None else round(difference, 6),
        "counts": counts.to_dict(),
    }


def _test_fields(test: ShareTest) -> dict[str, Any]:
    return {
        "p_value": None if test.p_value is None else significant(float(test.p_value)),
        "smallest_p_value": (
            None
            if test.smallest_p_value is None
            else significant(float(test.smallest_p_value))
        ),
        "method": test.method,
        "draws": test.draws,
    }


def compare_shares(
    label: str,
    pairs_by_workload: Mapping[str, Sequence[tuple[bool, bool]]],
    private: frozenset[str],
    *,
    level: float,
    rng: random.Random,
) -> dict[str, Any]:
    """Test one candidate; ``pairs_by_workload`` holds (candidate, reference)."""
    sides: dict[bool, list[str]] = {True: [], False: []}
    for name in sorted(pairs_by_workload):
        if pairs_by_workload[name]:
            sides[name in private].append(name)

    def values(names: list[str]) -> list[int]:
        return [
            sum(int(cand) - int(ref) for cand, ref in pairs_by_workload[name])
            for name in names
        ]

    def pairs(names: list[str]) -> list[tuple[bool, bool]]:
        return [pair for name in names for pair in pairs_by_workload[name]]

    test = detect_public_better(
        values(sides[False]), values(sides[True]), level=level, rng=rng
    )
    return {
        "candidate": label,
        "verdict": test.verdict.value,
        "public": _side(pairs(sides[False]), len(sides[False])),
        "private": _side(pairs(sides[True]), len(sides[True])),
        **_test_fields(test),
    }


def _left_ungraded(graded_by_workload: Mapping[str, Sequence[bool]]) -> bool:
    return not all(all(rows) for rows in graded_by_workload.values())


def compare_coverage(
    graded_by_workload: Mapping[str, Sequence[bool]],
    private: frozenset[str],
    *,
    level: float,
    rng: random.Random,
) -> dict[str, Any]:
    """Test whether the candidate left more private rows without a grade.

    ``graded_by_workload`` holds, for each row the reference graded, whether
    the candidate graded it too.
    """
    sides: dict[bool, list[str]] = {True: [], False: []}
    for name in sorted(graded_by_workload):
        if graded_by_workload[name]:
            sides[name in private].append(name)

    def values(names: list[str]) -> list[int]:
        return [
            -sum(not graded for graded in graded_by_workload[name]) for name in names
        ]

    def side(names: list[str]) -> dict[str, int]:
        rows = [graded for name in names for graded in graded_by_workload[name]]
        return {
            "workloads": len(names),
            "rows": len(rows),
            "ungraded": rows.count(False),
        }

    if not _left_ungraded(graded_by_workload):
        test = ShareTest(ShareVerdict.ALL_GRADED, None, None, None, None)
    else:
        test = detect_public_better(
            values(sides[False]), values(sides[True]), level=level, rng=rng
        )
    return {
        "verdict": test.verdict.value,
        "public": side(sides[False]),
        "private": side(sides[True]),
        **_test_fields(test),
    }


@dataclass(frozen=True)
class CandidateRows:
    """One candidate's rows against the reference's, by workload."""

    label: str
    pairs: Mapping[str, Sequence[tuple[bool, bool]]]
    """(candidate, reference) passes on the rows both graded."""
    graded: Mapping[str, Sequence[bool]]
    """For each row the reference graded, whether the candidate did."""

    @property
    def left_ungraded(self) -> bool:
        return _left_ungraded(self.graded)


def check_shares(
    candidates: Sequence[CandidateRows],
    private: frozenset[str],
    *,
    alpha: float,
    seed: int,
) -> dict[str, Any]:
    """Run both tests for every candidate under one Bonferroni correction.

    The coverage test joins the family only for a candidate that left a row
    ungraded. Which rows those are does not depend on the split, so under
    the null each test's p-value stays calibrated given the family chosen.
    """
    tests = len(candidates) + sum(1 for rows in candidates if rows.left_ungraded)
    level = alpha / tests
    comparisons: list[dict[str, Any]] = []
    for rows in candidates:
        item = compare_shares(
            rows.label,
            rows.pairs,
            private,
            level=level,
            rng=random.Random(f"{seed}:{rows.label}"),
        )
        item["coverage"] = compare_coverage(
            rows.graded,
            private,
            level=level,
            rng=random.Random(f"{seed}:{rows.label}:coverage"),
        )
        comparisons.append(item)
    return {"level": level, "tests": tests, "comparisons": comparisons}
