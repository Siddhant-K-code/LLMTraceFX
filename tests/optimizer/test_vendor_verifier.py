"""Tests for importing K2-Vendor-Verifier results as an imported provider check.

Every file here is synthetic (see ``_k2vv_fixtures``); the counts are
chosen to exercise code paths, not to describe any provider.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from _k2vv_fixtures import (
    k2vv_hash,
    record,
    run_records,
    summary_for,
    write_results,
    write_summary,
)

from llmtracefx.optimizer import cli
from llmtracefx.optimizer.importers.artifact import (
    DERIVED,
    IMPORTED_REPORTED,
    BenchmarkImportError,
    ImportedArtifactError,
)
from llmtracefx.optimizer.importers.vendor_verifier import (
    COMPLETENESS_CHECKED,
    COMPLETENESS_NOT_CHECKED,
    IMPORTED_PROVIDER_CHECK_KIND,
    import_k2_vendor_verifier,
    parse_imported_provider_check,
    read_imported_provider_check,
)


def test_counts_follow_k2vv_compute_summary(tmp_path):
    results = write_results(tmp_path / "results.jsonl", run_records())

    check = import_k2_vendor_verifier(results, provider="acme")
    data = check.to_dict()

    assert data["kind"] == IMPORTED_PROVIDER_CHECK_KIND
    assert data["sample_provenance"] == IMPORTED_REPORTED
    assert {name: item["value"] for name, item in data["counts"].items()} == {
        "requests": 7,
        "success_count": 6,
        "failure_count": 1,
        "finish_stop": 1,
        "finish_tool_calls": 3,
        "finish_others": 2,
        "successful_tool_call_count": 1,
        "schema_validation_error_count": 2,
    }
    assert {item["provenance"] for item in data["counts"].values()} == {DERIVED}
    assert data["finish_others_detail"] == {"content_filter": 1, "length": 1}
    assert data["metrics"]["schema_accuracy"]["value"] == pytest.approx(1 / 3)
    assert data["request_settings"] == {
        "endpoint": "chat_completions",
        "temperature": 0.6,
        "max_tokens": 4096,
    }
    assert data["completeness"]["status"] == COMPLETENESS_NOT_CHECKED
    assert data["reference"] is None
    assert [item["role"] for item in data["source"]["files"]] == ["results"]


def test_summary_must_match_every_count(tmp_path):
    records = run_records()
    results = write_results(tmp_path / "results.jsonl", records)

    for run_keys in (True, False):  # b046c2c added usage and the run times.
        summary = write_summary(
            tmp_path / "summary.json", summary_for(records, run_keys=run_keys)
        )
        check = import_k2_vendor_verifier(results, provider="acme", summary=summary)
        assert check.completeness == COMPLETENESS_CHECKED

    edits: list[tuple[dict[str, Any], str]] = [
        ({"failure_count": 0}, "failure_count is 0"),
        ({"finish_others_detail": {"length": 2}}, "finish_others_detail"),
        ({"usage": {"prompt_tokens": 1}}, "usage"),
        ({"success_count": 6.0}, "success_count"),
        ({"model": "other"}, "is for model 'other'"),
        ({"eval_finished_at": None}, "did not finish"),
        ({"extra": 1}, "does not hold the keys"),
    ]
    for edit, message in edits:
        summary_data = summary_for(records)
        summary_data.update(edit)
        summary = write_summary(tmp_path / "summary.json", summary_data)
        with pytest.raises(BenchmarkImportError, match=message):
            import_k2_vendor_verifier(results, provider="acme", summary=summary)


def test_reference_comparison_counts_k2vv_trigger_similarity(tmp_path):
    results = write_results(
        tmp_path / "provider.jsonl",
        [
            record(1, "tool_calls", valid=True),  # tp
            record(2, "tool_calls", valid=True),  # fp
            record(3, "stop"),  # tn
            record(4, "tool_calls", valid=True),  # tp
            record(5, None),  # no finish reason: left out
            record(6, "stop"),  # tn: neither called a tool
            record(7, "stop"),  # not in the reference
        ],
    )
    reference = write_results(
        tmp_path / "official.jsonl",
        [
            record(1, "tool_calls", valid=True, model="kimi-official"),
            record(2, "stop", model="kimi-official"),
            record(3, "stop", model="kimi-official"),
            record(4, "tool_calls", valid=True, model="kimi-official"),
            record(5, "tool_calls", valid=True, model="kimi-official"),
            record(6, "length", model="kimi-official"),
            record(9, "stop", model="kimi-official"),
        ],
    )

    check = import_k2_vendor_verifier(results, provider="acme", reference=reference)
    data = check.to_dict()["reference"]

    assert data["model"] == "kimi-official"
    assert {name: item["value"] for name, item in data["confusion"].items()} == {
        "tp": 2,
        "fp": 1,
        "fn": 0,
        "tn": 2,
    }
    assert data["paired_rows"] == 6 and data["compared_pairs"] == 5
    assert data["unpaired"] == {"results_only": 1, "reference_only": 1}
    assert data["no_finish_reason"] == {"results": 1, "reference": 0, "both": 0}
    metrics = {name: item["value"] for name, item in data["metrics"].items()}
    # precision 2/3 and recall 1, so the harmonic mean is 0.8.
    assert metrics["tool_call_precision"] == pytest.approx(2 / 3)
    assert metrics["tool_call_recall"] == 1.0
    assert metrics["tool_call_f1"] == pytest.approx(0.8)
    assert "'kimi-official'" in check.notes[0]
    assert [item["role"] for item in check.to_dict()["source"]["files"]] == [
        "results",
        "reference_results",
    ]


def test_reference_must_send_the_same_requests(tmp_path):
    results = write_results(tmp_path / "a.jsonl", [record(1), record(2)])
    other = write_results(
        tmp_path / "b.jsonl", [record(1), record(2, question="Something else?")]
    )
    with pytest.raises(BenchmarkImportError, match="data_index 2 sent different"):
        import_k2_vendor_verifier(results, provider="acme", reference=other)

    disjoint = write_results(tmp_path / "c.jsonl", [record(3)])
    with pytest.raises(BenchmarkImportError, match="share no data_index"):
        import_k2_vendor_verifier(results, provider="acme", reference=disjoint)


def _edited(**changes: Any) -> dict[str, Any]:
    item = record(2, "tool_calls", valid=True)
    item.update(changes)
    return item


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ([], "holds no K2VV records"),
        ([record(1), _edited(note="x")], "has note"),
        ([record(1), {k: v for k, v in record(2).items() if k != "hash"}], "lacks"),
        ([record(2), record(1)], "data_index 1 follows 2"),
        ([record(1), record(1)], "data_index 1 follows 1"),
        ([record(1), _edited(data_index=True)], "positive integer"),
        ([record(1), _edited(status="ok")], "neither 'success'"),
        ([record(1), _edited(finish_reason="stop")], "does not match the response"),
        ([record(1), _edited(tool_calls_valid="yes")], "not a boolean"),
        ([_edited(finish_reason=None, response={}, tool_calls_valid=True)], "is set"),
        ([record(1), _edited(hash="0" * 32)], "hash is not the md5"),
        ([record(1), record(2, model="other")], "mixes models"),
    ],
)
def test_refuses_records_k2vv_did_not_write(tmp_path, records, message):
    results = write_results(tmp_path / "results.jsonl", records)
    with pytest.raises(BenchmarkImportError, match=message):
        import_k2_vendor_verifier(results, provider="acme")


def test_refuses_an_edited_request_and_mixed_endpoints(tmp_path):
    edited = record(1)
    edited["request"]["messages"][0]["content"] = "Changed after the run"
    results = write_results(tmp_path / "results.jsonl", [edited])
    with pytest.raises(BenchmarkImportError, match="request was edited"):
        import_k2_vendor_verifier(results, provider="acme")

    raw = record(2)
    raw["request"] = {
        "prompt": "<|im_user|>Weather?",
        "model": raw["request"]["model"],
    }
    raw["hash"] = k2vv_hash(raw["request"])
    results = write_results(tmp_path / "results.jsonl", [record(1), raw])
    with pytest.raises(BenchmarkImportError, match="--use_raw_completions"):
        import_k2_vendor_verifier(results, provider="acme")


def test_names_a_summary_or_minimax_file_passed_as_results(tmp_path):
    records = run_records()
    summary = write_summary(tmp_path / "summary.json", summary_for(records))
    with pytest.raises(BenchmarkImportError, match="pass the results.jsonl"):
        import_k2_vendor_verifier(summary, provider="acme")

    minimax = tmp_path / "minimax.jsonl"
    minimax.write_text(json.dumps({"expected_tool_call": True}) + "\n")
    with pytest.raises(BenchmarkImportError, match="MiniMax-Provider-Verifier"):
        import_k2_vendor_verifier(minimax, provider="acme")

    with pytest.raises(BenchmarkImportError, match="--provider"):
        import_k2_vendor_verifier(summary, provider="Acme Cloud")


def test_reader_refuses_an_edited_artifact(tmp_path):
    records = run_records()
    results = write_results(tmp_path / "provider.jsonl", records)
    summary = write_summary(tmp_path / "summary.json", summary_for(records))
    reference = write_results(
        tmp_path / "official.jsonl", [record(1, "tool_calls", valid=True)]
    )
    check = import_k2_vendor_verifier(
        results, provider="acme", summary=summary, reference=reference
    )
    path = tmp_path / "check.json"
    path.write_text(check.to_json())

    read, digest = read_imported_provider_check(path)
    assert read.to_dict() == check.to_dict()
    assert len(digest) == 64

    def edit(change: Any) -> dict[str, Any]:
        data = check.to_dict()
        change(data)
        return data

    edits = [
        (lambda d: d["counts"]["failure_count"].update(value=0), "do not add up"),
        (
            lambda d: d["metrics"]["schema_accuracy"].update(value=0.9),
            "does not match its counts",
        ),
        (
            lambda d: d["reference"]["metrics"]["tool_call_f1"].update(value=1.0),
            "does not match its counts",
        ),
        (
            lambda d: d["reference"]["confusion"]["tn"].update(value=3),
            "pair counts do not add up",
        ),
        (lambda d: d.update(reference=None), "reference is present exactly"),
        (
            lambda d: d["completeness"].update(
                status=COMPLETENESS_NOT_CHECKED,
                detail=check.to_dict()["completeness"]["detail"],
            ),
            "completeness",
        ),
        (lambda d: d.update(caveat="trust me"), "caveat"),
        (lambda d: d.update(extra=1), "exactly"),
    ]
    for change, message in edits:
        with pytest.raises(ImportedArtifactError, match=message):
            parse_imported_provider_check(edit(change))


def test_cli_imports_and_gate_refuses_the_artifact(tmp_path, capsys):
    records = run_records()
    results = write_results(tmp_path / "results.jsonl", records)
    summary = write_summary(tmp_path / "summary.json", summary_for(records))
    output = tmp_path / "out" / "check.json"

    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "import",
                "k2-vendor-verifier",
                str(results),
                "--provider",
                "acme",
                "--summary",
                str(summary),
                "--output",
                str(output),
            ]
        )
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "7 requests, 1 failed" in out and "checked_against_summary" in out
    read_imported_provider_check(output)

    for argv in (
        [str(results), "--provider", "acme", "--output", str(results)],
        [str(results), "--provider", "ACME"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(["import", "k2-vendor-verifier", *argv])
        assert exc.value.code == 2
    assert "must not overwrite" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        cli.main(["gate", "--baseline", str(output), "--candidate", str(output)])
    assert exc.value.code == 2
    assert "gate never compares" in capsys.readouterr().err
