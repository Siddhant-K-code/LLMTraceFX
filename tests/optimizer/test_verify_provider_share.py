"""``verify-provider commit`` and ``report --salt-file``: the private share.

A fake transport answers each workload by the ``[workload-id]`` marker in
its prompt, so a candidate can be made to fail only where it is told.
"""

from __future__ import annotations

import hashlib
import importlib
import itertools
import json
import math
import random
import stat
from collections.abc import Callable, Sequence
from datetime import timedelta
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_verify_provider import Bundle, config_dict, invoke, make_config, report, run
from test_verify_provider_tokens import CharTokenizer, tokenizer_dir
from test_workloads_api_verify import (
    API_KEY,
    BAD_JSON_ANSWER,
    ENV_VAR,
    GOOD_JSON_ANSWER,
    STRUCTURED_JSON_PROFILE_EXTRACTION,
    FakeResponse,
    answer_stream,
)

from llmtracefx.optimizer import cli
from llmtracefx.optimizer.collectors.openai_api import HTTPRequest
from llmtracefx.optimizer.replay import tokenizer as tok
from llmtracefx.optimizer.verify_provider import share as share_module
from llmtracefx.optimizer.verify_provider.report import render_text
from llmtracefx.optimizer.verify_provider.run import provider_output_dir
from llmtracefx.optimizer.verify_provider.share import (
    COMMITMENT_NAME,
    COMMITMENT_TAG,
    CandidateRows,
    Commitment,
    ShareError,
    ShareVerdict,
    check_shares,
    commit,
    commitment_digest,
    detect_public_better,
    exact_p_value,
    open_share,
    private_count,
    private_workloads,
    read_salt,
    subset_sums,
)
from llmtracefx.optimizer.verify_provider.tokens import (
    WITHHELD_PROBLEM,
    load_chat_tokenizer,
)
from llmtracefx.optimizer.workloads.matrix import (
    MatrixManifest,
    generate_matrix,
    write_matrix,
)
from llmtracefx.optimizer.workloads.packs import WorkloadPack
from llmtracefx.optimizer.workloads.schema import ContextTier

# --- The split and its test ----------------------------------------------------


def brute_force_sums(values: Sequence[int], size: int) -> dict[int, int]:
    counts: dict[int, int] = {}
    for chosen in itertools.combinations(values, size):
        counts[sum(chosen)] = counts.get(sum(chosen), 0) + 1
    return counts


def brute_force(values: Sequence[int], size: int, observed: int) -> Fraction:
    sums = [sum(chosen) for chosen in itertools.combinations(values, size)]
    return Fraction(sum(total <= observed for total in sums), len(sums))


@pytest.mark.parametrize("seed", range(12))
def test_the_exact_p_value_counts_every_split(seed):
    rng = random.Random(seed)
    values = [rng.randint(-3, 3) for _ in range(rng.randint(2, 9))]
    size = rng.randint(1, len(values) - 1)
    sums = brute_force_sums(values, size)
    assert subset_sums(values, size) == sums
    for observed in range(min(sums) - 1, max(sums) + 1):
        assert exact_p_value(values, size, observed) == brute_force(
            values, size, observed
        )


@pytest.mark.parametrize(
    "values",
    [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [-2, -1, 0, 0, 1, 1, 2, 3],
        [-1, -1, -1, -1, 0, 0, 0, 0, 0],
        [3, -2, 0, 1, -4, 2, 0, 0, 1, -1],
    ],
)
@pytest.mark.parametrize("level", [0.05, 0.1])
def test_a_host_that_cannot_tell_the_split_is_flagged_at_most_level(values, level):
    # Every split is as likely as the one the salt made, so the share of
    # splits flagged bounds the false-alarm rate.
    private = len(values) // 2
    flagged = 0
    for chosen in itertools.combinations(range(len(values)), private):
        test = detect_public_better(
            [values[index] for index in range(len(values)) if index not in chosen],
            [values[index] for index in chosen],
            level=level,
            rng=random.Random(0),
        )
        flagged += test.verdict is ShareVerdict.PUBLIC_BETTER
    assert flagged <= level * math.comb(len(values), private)


def test_too_many_splits_to_count_are_sampled(monkeypatch):
    public, private = [1, 0, 2, 0, 1, 0, 1], [-1, 0, -2, 0, -1, 0]
    exact = detect_public_better(public, private, level=0.05, rng=random.Random(1))
    monkeypatch.setattr(share_module, "EXACT_WORK_LIMIT", 0)
    sampled = detect_public_better(public, private, level=0.05, rng=random.Random(1))
    assert exact.method == "exact" and exact.draws is None
    assert sampled.method == "monte_carlo" and sampled.draws == 9_999
    assert exact.p_value is not None and sampled.p_value is not None
    assert float(sampled.p_value) == pytest.approx(float(exact.p_value), abs=0.01)
    again = detect_public_better(public, private, level=0.05, rng=random.Random(1))
    assert again == sampled


def test_a_split_no_test_can_flag_is_named_not_guessed():
    # Three of six workloads private: C(6, 3) = 20, so p is never below 0.05.
    test = detect_public_better(
        [0, 0, 0], [-1, -1, -1], level=0.025, rng=random.Random()
    )
    assert test.verdict is ShareVerdict.TOO_FEW_WORKLOADS
    assert test.smallest_p_value == Fraction(1, 20) and test.p_value is None
    flagged = detect_public_better(
        [0, 0, 0], [-1, -1, -1], level=0.05, rng=random.Random()
    )
    assert flagged.verdict is ShareVerdict.PUBLIC_BETTER
    assert flagged.p_value == Fraction(1, 20)
    empty = detect_public_better([], [-1], level=0.05, rng=random.Random())
    assert empty.verdict is ShareVerdict.UNSUPPORTED


@pytest.mark.parametrize(
    ("workloads", "fraction", "private"),
    [(2, 0.5, 1), (5, 0.5, 3), (10, 0.0, 1), (10, 1.0, 9), (10, 0.25, 3)],
)
def test_both_shares_keep_at_least_one_workload(workloads, fraction, private):
    assert private_count(workloads, fraction) == private


def test_one_workload_cannot_be_split():
    with pytest.raises(ShareError, match="at least two workloads"):
        private_count(1, 0.5)


def test_the_split_follows_the_salt_alone():
    names = [f"w-{index}" for index in range(20)]
    salt, other = "ab" * 32, "cd" * 32
    chosen = private_workloads(salt, names, 10)
    assert len(chosen) == 10
    assert private_workloads(salt, reversed(names), 10) == chosen
    assert private_workloads(other, names, 10) != chosen


# --- Commitment -----------------------------------------------------------------

WORKLOADS = tuple(f"w-{index}" for index in range(8))


def build_matrix(tmp_path: Path, workloads: Sequence[str] = WORKLOADS) -> Bundle:
    """One 2k row per workload, each prompt marked with its workload id."""
    workload = STRUCTURED_JSON_PROFILE_EXTRACTION.to_dict()
    pack = {
        "schema_version": "1",
        "pack_id": "shares",
        "pack_version": "1",
        "workloads": [
            {
                **workload,
                "workload_id": name,
                "base_prompt": f"[{name}] {workload['base_prompt']}",
            }
            for name in workloads
        ],
    }
    matrix_dir = tmp_path / "matrix"
    write_matrix(
        generate_matrix(
            model_id="local/test-model",
            model_family="qwen3_next",
            output_dir=str(matrix_dir),
            workload_pack=WorkloadPack.from_dict(pack),
            context_tiers=(ContextTier.TIER_2K,),
            mtp_depths=(2,),
        )
    )
    matrix_path = matrix_dir / "manifest.json"
    return MatrixManifest.read_json(matrix_path), matrix_dir, matrix_path


@pytest.fixture
def matrix(tmp_path: Path) -> Bundle:
    return build_matrix(tmp_path)


def make_commit(bundle: Bundle, tmp_path: Path, **options: Any) -> Any:
    manifest, _, matrix_path = bundle
    return commit(
        manifest,
        matrix_path=matrix_path,
        salt_path=tmp_path / "salt",
        output_dir=tmp_path / "out",
        **options,
    )


def test_commit_keeps_the_salt_private_and_can_be_checked_at_the_reveal(
    tmp_path, matrix
):
    done = make_commit(matrix, tmp_path)
    salt_path = tmp_path / "salt"
    assert done.salt_created and not done.unchanged
    assert stat.S_IMODE(salt_path.stat().st_mode) == 0o600
    made = done.commitment
    assert (made.workloads, made.private_workloads) == (8, 4)
    assert (done.private_rows, done.rows) == (4, 8)

    salt = read_salt(salt_path)
    written = json.loads((tmp_path / "out" / COMMITMENT_NAME).read_text())
    assert salt not in json.dumps(written)
    matrix_sha256 = hashlib.sha256(matrix[2].read_bytes()).hexdigest()
    reveal = (
        f"{COMMITMENT_TAG}\nsalt {salt}\nmatrix {matrix_sha256}\n"
        "private_workloads 4\n"
    )
    assert written["commitment"] == hashlib.sha256(reveal.encode()).hexdigest()
    assert written["public_workloads"] == sorted(
        set(WORKLOADS) - private_workloads(salt, WORKLOADS, 4)
    )

    again = make_commit(matrix, tmp_path)
    assert again.unchanged and not again.salt_created
    assert again.commitment == made
    with pytest.raises(ShareError, match="different commitment"):
        make_commit(matrix, tmp_path, share=0.25)


def test_commit_refuses_an_output_dir_that_already_holds_rows(tmp_path, matrix):
    rows = provider_output_dir(tmp_path / "out", "ref")
    rows.mkdir(parents=True)
    with pytest.raises(ShareError, match="commit before the run"):
        make_commit(matrix, tmp_path)
    assert not (tmp_path / "salt").exists()


@pytest.mark.parametrize("content", ["", "AB" * 32, "ab" * 31, "zz" * 32, "ab" * 33])
def test_a_salt_file_that_is_not_a_salt_is_refused_unread(tmp_path, content):
    path = tmp_path / "salt"
    path.write_text(content)
    with pytest.raises(ShareError, match="64 lower-case hex") as info:
        read_salt(path)
    assert not content or content not in str(info.value)


def _commitment(**changes: Any) -> dict[str, Any]:
    data = {
        "schema_version": "1",
        "kind": "llmtracefx.verify_provider_commitment",
        "algorithm": "sha256",
        "commitment": "a" * 64,
        "matrix_sha256": "b" * 64,
        "workloads": 3,
        "private_workloads": 1,
        "public_workloads": ["x", "y"],
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    data.update(changes)
    return data


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"kind": "other"}, "kind"),
        ({"commitment": "A" * 64}, "commitment must be"),
        ({"workloads": 1}, "0 < private_workloads < workloads"),
        ({"private_workloads": True}, "0 < private_workloads"),
        ({"public_workloads": ["x"]}, "public_workloads"),
        ({"public_workloads": ["x", "x"]}, "public_workloads"),
        ({"created_at": "2026-01-01T00:00:00"}, "UTC offset"),
        ({"created_at": 5}, "UTC offset"),
        ({"salt": "c" * 64}, "unknown field"),
    ],
)
def test_a_malformed_commitment_is_refused(changes, message):
    Commitment.from_dict(_commitment())
    with pytest.raises(ValueError, match=message):
        Commitment.from_dict(_commitment(**changes))


def test_the_share_opens_only_with_its_salt_and_matrix(tmp_path, matrix):
    manifest, _, matrix_path = matrix
    make_commit(matrix, tmp_path)
    salt = read_salt(tmp_path / "salt")
    opened = open_share(
        manifest,
        matrix_path=matrix_path,
        salt_path=tmp_path / "salt",
        output_dir=tmp_path / "out",
    )
    assert opened.private == private_workloads(salt, WORKLOADS, 4)

    other = tmp_path / "other-salt"
    other.write_text("0" * 64 + "\n")
    with pytest.raises(ShareError, match="salt file does not match") as info:
        open_share(
            manifest,
            matrix_path=matrix_path,
            salt_path=other,
            output_dir=tmp_path / "out",
        )
    assert salt not in str(info.value)

    edited = tmp_path / "edited.json"
    edited.write_bytes(matrix_path.read_bytes() + b"\n")
    with pytest.raises(ShareError, match="another matrix"):
        open_share(
            manifest,
            matrix_path=edited,
            salt_path=tmp_path / "salt",
            output_dir=tmp_path / "out",
        )
    with pytest.raises(ShareError, match="run `verify-provider commit`"):
        open_share(
            manifest,
            matrix_path=matrix_path,
            salt_path=tmp_path / "salt",
            output_dir=tmp_path / "elsewhere",
        )


def test_the_digest_binds_the_size_of_the_private_share():
    salt, matrix_sha256 = "ab" * 32, "cd" * 32
    assert commitment_digest(salt, matrix_sha256, 3) != commitment_digest(
        salt, matrix_sha256, 4
    )


# --- Report ---------------------------------------------------------------------


def bad_answer() -> FakeResponse:
    return FakeResponse(answer_stream(BAD_JSON_ANSWER))


def failing_on(
    names: frozenset[str], respond: Callable[[], FakeResponse] = bad_answer
) -> Callable[[Any], Callable[[], Any]]:
    """The candidate fails the workloads in ``names``; the reference none."""

    def transport_for(spec: Any) -> Callable[[], Any]:
        failing = names if spec.label == "cand" else frozenset()

        class Transport:
            def open_stream(self, request: HTTPRequest) -> FakeResponse:
                body = request.body.decode("utf-8")
                if any(f"[{name}]" in body for name in failing):
                    return respond()
                return FakeResponse(answer_stream(GOOD_JSON_ANSWER))

        return Transport

    return transport_for


def committed_run(
    tmp_path: Path,
    bundle: Bundle,
    *,
    fail_private: bool,
    respond: Callable[[], FakeResponse] = bad_answer,
) -> tuple[Any, frozenset[str]]:
    manifest, _, matrix_path = bundle
    make_commit(bundle, tmp_path)
    opened = open_share(
        manifest,
        matrix_path=matrix_path,
        salt_path=tmp_path / "salt",
        output_dir=tmp_path / "out",
    )
    public = frozenset(WORKLOADS) - opened.private
    run(
        make_config(),
        bundle,
        tmp_path / "out",
        failing_on(opened.private if fail_private else public, respond),
    )
    return opened, public


def test_a_candidate_that_fails_only_the_private_workloads_is_flagged(tmp_path, matrix):
    opened, _ = committed_run(tmp_path, matrix, fail_private=True)
    document = report(make_config(), matrix, tmp_path / "out", share=opened, seed=5)
    block = document["private_share"]
    (item,) = block["comparisons"]
    assert block["public_better"] == ["cand"]
    assert block["public_better_coverage"] == []
    # Every row was graded, so the coverage test costs the pass test nothing.
    assert block["seed"] == 5 and block["level"] == 0.05 and block["tests"] == 1
    assert (block["workloads"], block["private_workloads"]) == (8, 4)
    assert item["verdict"] == ShareVerdict.PUBLIC_BETTER.value
    assert item["coverage"]["verdict"] == ShareVerdict.ALL_GRADED.value
    assert item["method"] == "exact"
    assert item["p_value"] == pytest.approx(1 / 70, rel=1e-5)
    assert item["public"]["difference"] == 0 and item["private"]["difference"] == -1
    # The report names no private workload: they stay unpublished until the reveal.
    for name in opened.private:
        assert name not in json.dumps(document)
    text = render_text(document)
    assert "private share: 4 of 8 workloads" in text
    assert "cand: public_better" in text and "every split counted" in text


def test_a_candidate_that_fails_only_the_public_workloads_is_not_flagged(
    tmp_path, matrix
):
    opened, _ = committed_run(tmp_path, matrix, fail_private=False)
    document = report(make_config(), matrix, tmp_path / "out", share=opened)
    (item,) = document["private_share"]["comparisons"]
    assert item["verdict"] == ShareVerdict.NOT_DETECTED.value
    assert item["p_value"] == 1
    assert document["private_share"]["public_better"] == []
    assert isinstance(document["private_share"]["seed"], int)


def test_a_provider_error_on_the_private_workloads_counts_as_a_fail(tmp_path, matrix):
    opened, _ = committed_run(
        tmp_path,
        matrix,
        fail_private=True,
        respond=lambda: FakeResponse([b'{"error": "overloaded"}'], status_code=503),
    )
    document = report(make_config(), matrix, tmp_path / "out", share=opened)
    block = document["private_share"]
    (item,) = block["comparisons"]
    assert block["public_better"] == ["cand"] and block["tests"] == 1
    assert item["private"]["pairs"] == 4 and item["private"]["difference"] == -1
    assert item["coverage"]["verdict"] == ShareVerdict.ALL_GRADED.value


def test_a_candidate_that_leaves_the_private_workloads_ungraded_is_flagged(
    tmp_path, matrix, capsys
):
    manifest, _, matrix_path = matrix
    make_commit(matrix, tmp_path)
    opened = open_share(
        manifest,
        matrix_path=matrix_path,
        salt_path=tmp_path / "salt",
        output_dir=tmp_path / "out",
    )
    run(make_config(), matrix, tmp_path / "out", failing_on(frozenset()))
    private_runs = {
        entry.run_id
        for entry in manifest.entries
        if entry.workload_id in opened.private
    }
    runs = provider_output_dir(tmp_path / "out", "cand") / "runs"
    removed = [
        path
        for run_id in private_runs
        if (path := runs / run_id / "verification.json").exists()
    ]
    assert len(removed) == 4
    for path in removed:
        path.unlink()

    document = report(make_config(), matrix, tmp_path / "out", share=opened)
    block = document["private_share"]
    (item,) = block["comparisons"]
    # The private rows dropped out of the pass test, but not out of coverage.
    assert item["verdict"] == ShareVerdict.UNSUPPORTED.value
    assert block["public_better"] == [] and block["public_better_coverage"] == ["cand"]
    assert block["tests"] == 2 and block["level"] == 0.025
    coverage = item["coverage"]
    assert coverage["verdict"] == ShareVerdict.PUBLIC_BETTER.value
    assert coverage["public"] == {"workloads": 4, "rows": 4, "ungraded": 0}
    assert coverage["private"] == {"workloads": 4, "rows": 4, "ungraded": 4}
    assert coverage["p_value"] == pytest.approx(1 / 70, rel=1e-5)
    text = render_text(document)
    assert (
        "      coverage: public_better; ungraded public 0 of 4 rows in 4 "
        "workload(s), private 4 of 4 rows in 4 workload(s); p=0.01429 "
        "(every split counted)"
    ) in text.splitlines()
    for name in opened.private:
        assert name not in json.dumps(document) + text

    config_path = tmp_path / "providers.json"
    config_path.write_text(json.dumps(config_dict()))
    salt_flag = ("--salt-file", str(tmp_path / "salt"))
    assert invoke("report", config_path, matrix, tmp_path / "out", *salt_flag) == 2
    assert "coverage: public_better" in capsys.readouterr().out


def candidate_rows(
    label: str, names: Sequence[str], fails: Sequence[int], ungraded: Sequence[int]
) -> CandidateRows:
    """Per workload, one passing pair, ``fails`` failing ones and ``ungraded``
    rows the candidate left without a grade."""
    return CandidateRows(
        label=label,
        pairs={
            name: [(True, True)] + [(False, True)] * failed
            for name, failed in zip(names, fails, strict=True)
        },
        graded={
            name: [True] * (failed + 1) + [False] * left
            for name, failed, left in zip(names, fails, ungraded, strict=True)
        },
    )


def tie_free(worst_first: Sequence[int]) -> list[int]:
    """Counts for ten workloads, heaviest first in ``worst_first`` order.

    Powers of two make every split's sum distinct, so a test at level
    ``x`` flags exactly ``floor(x * 252)`` splits, all holding its four
    heaviest workloads.
    """
    order = [*worst_first, *(i for i in range(10) if i not in worst_first)]
    counts = [0] * 10
    for position, index in enumerate(order):
        counts[index] = 2 ** (9 - position)
    return counts


def test_both_tests_together_flag_a_host_blind_to_the_split_at_most_alpha():
    names = [f"w-{index}" for index in range(10)]
    # Any two tests share at most two of their four heaviest workloads, so
    # no split is flagged twice and the family's false alarms add up.
    candidates = [
        candidate_rows("a", names, tie_free([0, 1, 2, 3]), tie_free([4, 5, 6, 7])),
        candidate_rows("b", names, tie_free([8, 9, 0, 4]), tie_free([1, 5, 8, 2])),
    ]
    flagged = 0
    for private in itertools.combinations(names, 5):
        block = check_shares(candidates, frozenset(private), alpha=0.05, seed=0)
        flagged += any(
            ShareVerdict.PUBLIC_BETTER.value
            in (item["verdict"], item["coverage"]["verdict"])
            for item in block["comparisons"]
        )
    assert block["tests"] == 4
    assert 0 < flagged <= 0.05 * math.comb(10, 5)


def test_a_private_row_the_tokenizer_cannot_count_is_not_named(
    tmp_path, matrix, monkeypatch: pytest.MonkeyPatch
):
    fake = SimpleNamespace(
        Tokenizer=SimpleNamespace(from_str=lambda text: CharTokenizer())
    )
    monkeypatch.setattr(
        tok,
        "_import",
        lambda name: fake if name == "tokenizers" else importlib.import_module(name),
    )
    opened, _ = committed_run(tmp_path, matrix, fail_private=True)
    markers = " or ".join(f"'[{name}]' in m['content']" for name in opened.private)
    template = (
        "{% for m in messages %}{% if " + markers + " %}"
        "{{ raise_exception('cannot render') }}{% endif %}{{ m['content'] }}"
        "{% endfor %}"
    )
    folder = tokenizer_dir(tmp_path / "tok", {"chat_template": template})
    chat = load_chat_tokenizer(str(folder))

    named = report(make_config(), matrix, tmp_path / "out", tokenizer=chat)
    problem = named["tokenizer_reconciliation"]["first_problem"]
    assert problem.endswith(": cannot render")
    assert any(problem.startswith(name) for name in opened.private)

    document = report(
        make_config(), matrix, tmp_path / "out", tokenizer=chat, share=opened
    )
    section = document["tokenizer_reconciliation"]
    assert section["first_problem"] == WITHHELD_PROBLEM
    assert [item["not_counted"] for item in section["providers"]] == [4, 4]
    for name in opened.private:
        assert name not in json.dumps(document) + render_text(document)


def test_a_commitment_made_after_the_rows_were_sent_is_refused(tmp_path, matrix):
    manifest, _, matrix_path = matrix
    committed_run(tmp_path, matrix, fail_private=True)
    path = tmp_path / "out" / COMMITMENT_NAME
    later = Commitment.from_dict(json.loads(path.read_text()))
    data = later.to_dict()
    data["created_at"] = (later.created_at + timedelta(days=1)).isoformat()
    path.write_text(json.dumps(data))
    opened = open_share(
        manifest,
        matrix_path=matrix_path,
        salt_path=tmp_path / "salt",
        output_dir=tmp_path / "out",
    )
    with pytest.raises(ShareError, match="commit before the run"):
        report(make_config(), matrix, tmp_path / "out", share=opened)


def commit_cli(bundle: Bundle, tmp_path: Path, *extra: str) -> Any:
    with pytest.raises(SystemExit) as info:
        cli.main(
            [
                "verify-provider",
                "commit",
                "--matrix",
                str(bundle[2]),
                "--output-dir",
                str(tmp_path / "out"),
                "--salt-file",
                str(tmp_path / "salt"),
                *extra,
            ]
        )
    return info.value.code


def test_cli_commit_then_report_exits_2_when_the_public_share_did_better(
    tmp_path, matrix, capsys, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(ENV_VAR, API_KEY)
    config_path = tmp_path / "providers.json"
    config_path.write_text(json.dumps(config_dict()))

    assert commit_cli(matrix, tmp_path) == 0
    captured = capsys.readouterr()
    assert "private share: 4 of 8 workloads (4 of 8 rows)" in captured.out
    assert "Publish the commitment now" in captured.out
    assert "warning" not in captured.err
    salt = read_salt(tmp_path / "salt")
    assert salt not in captured.out + captured.err

    assert commit_cli(matrix, tmp_path) == 0
    assert "kept the identical" in capsys.readouterr().out

    manifest, _, matrix_path = matrix
    opened = open_share(
        manifest,
        matrix_path=matrix_path,
        salt_path=tmp_path / "salt",
        output_dir=tmp_path / "out",
    )
    run(make_config(), matrix, tmp_path / "out", failing_on(opened.private))
    salt_flag = ("--salt-file", str(tmp_path / "salt"))
    assert invoke("report", config_path, matrix, tmp_path / "out", *salt_flag) == 2
    out = capsys.readouterr().out
    assert "cand: public_better" in out and salt not in out
    written = json.loads((tmp_path / "out" / "verify_report.json").read_text())
    assert written["private_share"]["public_better"] == ["cand"]

    # Four failing rows are too few for the paired test to call the candidate
    # degraded; where they fall is what gives it away.
    assert invoke("report", config_path, matrix, tmp_path / "out", "--json") == 0
    assert "private_share" not in json.loads(capsys.readouterr().out)

    for extra, error in (
        (("--salt-file", str(tmp_path / "missing")), "cannot read the salt file"),
        (("--salt-file", str(tmp_path / API_KEY)), "--salt-file"),
    ):
        assert invoke("report", config_path, matrix, tmp_path / "out", *extra) == 1
        err = capsys.readouterr().err
        assert error in err and API_KEY not in err
    assert (
        invoke("report", config_path, matrix, tmp_path / "elsewhere", *salt_flag) == 1
    )
    assert "run `verify-provider commit`" in capsys.readouterr().err


def test_cli_commit_warns_when_the_matrix_is_too_small_to_flag_anything(
    tmp_path, capsys
):
    bundle = build_matrix(tmp_path, WORKLOADS[:4])
    assert commit_cli(bundle, tmp_path) == 0
    err = capsys.readouterr().err
    assert "warning" in err and "cannot flag a host" in err
    assert commit_cli(bundle, tmp_path, "--private-share", "2") == 2
