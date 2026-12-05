from __future__ import annotations

import json
from pathlib import Path

import pytest

from llmtracefx.optimizer import cli
from llmtracefx.optimizer.gate import evaluate_gate
from llmtracefx.optimizer.importers import (
    VLLM_BENCH_TOOL,
    BenchmarkImportError,
    ImportedArtifactError,
    ImportedBenchmark,
    import_aiperf_records_file,
    import_benchmark_file,
    read_imported_benchmark,
)
from llmtracefx.optimizer.importers.conformance import (
    FIRST_TOKEN_AFTER_END,
    REQUEST_COUNT_MISMATCH,
    RULES,
)

ROOT = Path(__file__).resolve().parents[2]
IMPORTERS = Path(__file__).parent / "fixtures" / "importers"
CORPUS = Path(__file__).parent / "fixtures" / "conformance"
CASES = json.loads((CORPUS / "cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", CASES, ids=[case["case"] for case in CASES])
def test_corpus_case(case, tmp_path, capsys):
    assert set(case["trips"]) <= set(case["checked"]) <= set(RULES)
    out = tmp_path / "artifact.json"
    argv = ["import", case["tool"], str(CORPUS / case["source"])]
    if "records" in case:
        argv += ["--records", str(CORPUS / case["records"])]
    for option in ("benchmark", "concurrency"):
        if option in case:
            argv += [f"--{option}", str(case[option])]
    with pytest.raises(SystemExit) as exc:
        cli.main([*argv, "--output", str(out)])
    assert exc.value.code == 0

    conformance = read_imported_benchmark(out).conformance
    assert conformance is not None
    assert conformance.rules_checked == tuple(case["checked"])
    assert conformance.tripped == tuple(case["trips"])
    stdout = capsys.readouterr().out
    for rule in case["trips"]:
        assert f"conformance {rule} (the gate will not use this file)" in stdout
    if case["checked"] and not case["trips"]:
        assert "conformance passed: " + ", ".join(case["checked"]) in stdout
    expected = (
        "inconclusive"
        if case["trips"]
        else "pass" if case["checked"] else "not_checked"
    )
    assert conformance.status == expected


def test_every_tripping_case_cites_the_rule_reference():
    tripped = {rule for case in CASES for rule in case["trips"]}
    assert tripped == set(RULES)
    for case in CASES:
        for rule in case["trips"]:
            assert case.get("reference") == RULES[rule].reference


def test_importer_guide_lists_every_rule():
    guide = (ROOT / "docs" / "importers.md").read_text()
    for rule in RULES.values():
        assert f"`{rule.id}`" in guide
        if rule.reference:
            assert rule.reference in guide


def test_findings_name_the_numbers():
    item = import_benchmark_file(CORPUS / "aiperf_requests_missing.json", "aiperf")
    [finding] = item.conformance.findings
    assert finding.rule == REQUEST_COUNT_MISMATCH
    assert "load.requests declares 600 requests" in finding.message
    assert "400 request(s) are missing" in finding.message

    item = import_benchmark_file(CORPUS / "vllm_ttft_after_e2el.json", VLLM_BENCH_TOOL)
    [finding] = item.conformance.findings
    assert finding.rule == FIRST_TOKEN_AFTER_END
    assert "ttft_ms.p99 2601.5 ms > e2el_ms.p99 2545.32 ms" in finding.message

    item = import_aiperf_records_file(
        IMPORTERS / "aiperf_records_summary.json",
        CORPUS / "aiperf_records_warmup_reuse.jsonl",
    )
    [finding] = item.conformance.findings
    assert "conv-0000" in finding.message and "--num-dataset-entries" in finding.message


def test_more_requests_than_declared_trips(tmp_path):
    data = json.loads((IMPORTERS / "vllm_full.json").read_text())
    data["num_prompts"] = 12
    source = tmp_path / "vllm.json"
    source.write_text(json.dumps(data))
    [finding] = import_benchmark_file(source, VLLM_BENCH_TOOL).conformance.findings
    assert "4 more than declared" in finding.message


def test_duration_bound_aiperf_run_skips_the_request_count(tmp_path):
    data = json.loads((CORPUS / "aiperf_requests_missing.json").read_text())
    data["input_config"]["phases"][1]["duration"] = 60
    source = tmp_path / "aiperf.json"
    source.write_text(json.dumps(data))
    conformance = import_benchmark_file(source, "aiperf").conformance
    assert REQUEST_COUNT_MISMATCH not in conformance.rules_checked
    assert conformance.status == "pass"


@pytest.mark.parametrize(
    "inputs, checked",
    [
        ({"custom_dataset_type": "single_turn"}, True),
        ({"custom_dataset_type": "mooncake_trace"}, False),
        ({"custom_dataset_type": "weka_trace"}, False),
        ({"fixed_schedule": True}, False),
    ],
)
def test_legacy_aiperf_trace_runs_skip_the_request_count(tmp_path, inputs, checked):
    data = json.loads((IMPORTERS / "aiperf_legacy.json").read_text())
    data["input_config"]["input"].update(inputs)
    data["input_config"]["loadgen"]["request_count"] = 80
    source = tmp_path / "aiperf.json"
    source.write_text(json.dumps(data))
    conformance = import_benchmark_file(source, "aiperf").conformance
    assert (REQUEST_COUNT_MISMATCH in conformance.rules_checked) is checked
    assert conformance.status == ("inconclusive" if checked else "pass")


def test_artifact_round_trips_and_old_artifacts_parse(tmp_path):
    item = import_benchmark_file(CORPUS / "aiperf_requests_missing.json", "aiperf")
    data = item.to_dict()
    assert data["conformance"]["status"] == "inconclusive"
    assert ImportedBenchmark.from_dict(data) == item

    del data["conformance"]
    assert ImportedBenchmark.from_dict(data).conformance is None


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda c: c.update(status="pass"), "status"),
        (lambda c: c["rules_checked"].append("Bad_Rule"), "rule"),
        (lambda c: c["rules_checked"].append(c["rules_checked"][0]), "repeats"),
        (lambda c: c["findings"][0].update(rule="first-token-after-end"), "checked"),
        (lambda c: c["findings"][0].update(message=""), "message"),
        (lambda c: c.update(findings={}), "findings"),
    ],
)
def test_malformed_conformance_is_refused(edit, message):
    data = json.loads(
        json.dumps(
            import_benchmark_file(
                IMPORTERS / "vllm_default.json", VLLM_BENCH_TOOL
            ).to_dict()
        )
    )
    data["conformance"] = {
        "status": "inconclusive",
        "rules_checked": ["request-count-mismatch"],
        "findings": [{"rule": "request-count-mismatch", "message": "missing"}],
    }
    ImportedBenchmark.from_dict(data)
    edit(data["conformance"])
    with pytest.raises(ImportedArtifactError, match=message):
        ImportedBenchmark.from_dict(data)


def test_gate_leaves_out_an_inconclusive_run(tmp_path):
    clean = import_benchmark_file(IMPORTERS / "vllm_full.json", VLLM_BENCH_TOOL)
    data = json.loads((IMPORTERS / "vllm_full.json").read_text())
    data["num_prompts"] = 12
    source = tmp_path / "vllm.json"
    source.write_text(json.dumps(data))
    bad = import_benchmark_file(source, VLLM_BENCH_TOOL)
    report = evaluate_gate([clean], [bad], metric="ttft_ms.p99")
    assert any(
        "inconclusive at import: request-count-mismatch: load.num_prompts" in reason
        for reason in report.excluded
    )


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("conversation_id", 7, "conversation_id"),
        ("request_ack_ns", True, "request_ack_ns"),
    ],
)
def test_record_metadata_types_are_checked(tmp_path, field, value, message):
    lines = (IMPORTERS / "aiperf_records.jsonl").read_text().splitlines()
    record = json.loads(lines[3])
    record["metadata"][field] = value
    lines[3] = json.dumps(record)
    source = tmp_path / "records.jsonl"
    source.write_text("\n".join(lines) + "\n")
    with pytest.raises(BenchmarkImportError, match=message):
        import_aiperf_records_file(IMPORTERS / "aiperf_records_summary.json", source)
