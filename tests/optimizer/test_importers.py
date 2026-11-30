from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from llmtracefx.optimizer import cli
from llmtracefx.optimizer.importers import (
    AIPERF_RECORDS_TOOL,
    AIPERF_TOOL,
    DERIVED,
    GUIDELLM_TOOL,
    IMPORTED_DERIVED,
    IMPORTED_REPORTED,
    LLAMA_BENCH_TOOL,
    MEASURED_NATIVE,
    SERVER_REPORTED,
    SGLANG_BENCH_TOOL,
    SGLANG_OTLP_TOOL,
    TRTLLM_BENCH_TOOL,
    TRTLLM_OTLP_TOOL,
    VLLM_BENCH_TOOL,
    VLLM_OTLP_TOOL,
    BenchmarkImportError,
    ImportedArtifactError,
    ImportedBenchmark,
    import_aiperf_records_file,
    import_benchmark_file,
    import_engine_otlp_file,
    read_imported_benchmark,
)

FIXTURES = Path(__file__).parent / "fixtures" / "importers"


def load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def write(tmp_path: Path, data: object, name: str = "source.json") -> Path:
    path = tmp_path / name
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


def test_vllm_default_maps_keys_units_and_provenance():
    path = FIXTURES / "vllm_default.json"
    imported = import_benchmark_file(path, VLLM_BENCH_TOOL)

    assert imported.source.tool == VLLM_BENCH_TOOL
    assert imported.source.tool_version is None
    assert imported.source.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert imported.model_id == "meta-llama/Llama-3.1-8B-Instruct"
    assert dict(imported.load) == {
        "num_prompts": 8,
        "request_rate": "inf",
        "burstiness": 1.0,
        "max_concurrency": None,
    }
    ttft = imported.metrics["ttft_ms"]
    assert ttft.unit == "ms"
    assert ttft.provenance == IMPORTED_DERIVED
    assert sorted(ttft.stats) == ["mean", "median", "p99", "std"]
    assert ttft.stats["p99"].value == 233.517
    assert ttft.stats["p99"].source_key == "p99_ttft_ms"
    assert imported.metrics["request_throughput"].stats["value"].value == 1.948368
    assert "request_goodput" not in imported.metrics  # null without --goodput
    assert "e2el_ms" not in imported.metrics  # not selected, so not invented
    assert imported.totals["failed_requests"].value == 0
    assert imported.totals["duration"].unit == "s"
    assert {t.provenance for t in imported.totals.values()} == {IMPORTED_REPORTED}
    assert "latencies" in imported.unmapped_keys
    assert "max_output_tokens_per_s" in imported.unmapped_keys


def test_vllm_custom_percentiles_and_metadata():
    imported = import_benchmark_file(FIXTURES / "vllm_full.json", VLLM_BENCH_TOOL)

    assert sorted(imported.metrics["e2el_ms"].stats) == [
        "mean",
        "median",
        "p50",
        "p90",
        "p99",
        "std",
    ]
    assert imported.metrics["request_goodput"].stats["value"].value == 1.487505
    assert dict(imported.source.user_metadata) == {
        "commit": "3f2a9c1",
        "gpu": "H100-80GB",
    }
    assert imported.load["max_concurrency"] == 4
    assert imported.run["label"] == "nightly"


def test_aiperf_legacy_layout():
    imported = import_benchmark_file(FIXTURES / "aiperf_legacy.json", AIPERF_TOOL)

    assert imported.source.tool_version is None
    assert imported.source.schema_version is None
    assert imported.model_id == "Qwen/Qwen3-0.6B"
    assert imported.load["concurrency"] == 1
    assert imported.load["request_count"] == 64
    assert imported.load_unresolved == ()
    assert imported.totals["completed_requests"].value == 64
    # error_request_count is null and error_summary is empty: zero is stated.
    assert imported.totals["failed_requests"].source_key == "error_summary"
    ttft = imported.metrics["time_to_first_token"]
    assert ttft.stats["p99"].source_key == "time_to_first_token.p99"
    assert "count" not in ttft.stats and "sum" not in ttft.stats
    assert any("TPOT" in note for note in imported.metrics["inter_token_latency"].notes)


def test_aiperf_v1_7_layout_and_no_secrets():
    path = FIXTURES / "aiperf_v1_7.json"
    imported = import_benchmark_file(path, AIPERF_TOOL)

    assert imported.source.tool_version == "0.9.0"
    assert imported.source.schema_version == "1.7"
    assert dict(imported.load) == {
        "layout": "phases",
        "type": "concurrency",
        "concurrency": 4,
        "requests": 200,
    }
    assert imported.endpoint["type"] == "chat"
    assert "sk-" not in imported.to_json()


@pytest.mark.parametrize(
    ("fixture", "tool"),
    [
        ("vllm_default.json", VLLM_BENCH_TOOL),
        ("vllm_full.json", VLLM_BENCH_TOOL),
        ("vllm_server_metrics.json", VLLM_BENCH_TOOL),
        ("aiperf_legacy.json", AIPERF_TOOL),
        ("aiperf_v1_7.json", AIPERF_TOOL),
        ("guidellm_v2.json", GUIDELLM_TOOL),
        ("sglang_bench.jsonl", SGLANG_BENCH_TOOL),
        ("trtllm_bench.json", TRTLLM_BENCH_TOOL),
        ("llama_bench.jsonl", LLAMA_BENCH_TOOL),
    ],
)
def test_artifact_round_trips(tmp_path, fixture, tool):
    selectable = (GUIDELLM_TOOL, SGLANG_BENCH_TOOL, LLAMA_BENCH_TOOL)
    benchmark = 0 if tool in selectable else None
    imported = import_benchmark_file(FIXTURES / fixture, tool, benchmark=benchmark)
    out = write(tmp_path, imported.to_json(), "artifact.json")
    assert read_imported_benchmark(out).to_dict() == imported.to_dict()


def test_artifact_reader_refuses_tampered_labels():
    data = import_benchmark_file(FIXTURES / "vllm_default.json", VLLM_BENCH_TOOL)
    good = data.to_dict()
    for path, value in (
        (("metrics", "ttft_ms", "provenance"), "measured_native"),
        (("metrics", "ttft_ms", "direction"), "higher_is_better"),
        (("totals", "completed_requests", "provenance"), "derived"),
        (("source", "tool"), "genai-perf"),
    ):
        bad = json.loads(json.dumps(good))
        target = bad
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(ImportedArtifactError):
            ImportedBenchmark.from_dict(bad)


def vllm(**changes):
    data = load("vllm_default.json")
    for key, value in changes.items():
        if value is ...:
            del data[key]
        else:
            data[key] = value
    return data


def server(**changes):
    data = load("vllm_server_metrics.json")
    data.update(changes)
    return data


def aiperf(**changes):
    data = load("aiperf_v1_7.json")
    data.update(changes)
    return data


def legacy_aiperf(**inputs):
    data = load("aiperf_legacy.json")
    data["input_config"]["input"].update(inputs)
    return data


def guidellm(edit=None):
    data = load("guidellm_v2.json")
    if edit is not None:
        edit(data)
    return data


def one_benchmark(**changes):
    def edit(data):
        del data["benchmarks"][1]
        item = data["benchmarks"][0]
        for key, value in changes.items():
            if key == "model":
                item["config"]["backend"]["model"] = value
            elif key == "request_totals":
                item["metrics"]["request_totals"] = value
            else:
                item[key] = value

    return edit


def guidellm_v1(data):
    """Reshape the v2 fixture the way GuideLLM 0.5 and 0.6 wrote reports."""
    data["metadata"].update(version=1, guidellm_version="0.6.0")
    data["args"] = data.pop("config")
    data["args"]["backend"] = "openai_http"
    data["args"]["backend_kwargs"] = {
        "target": "http://localhost:8000",
        "model": "Qwen/Qwen3-0.6B",
        "request_format": None,
    }
    del data["conclusions"]
    for item in data["benchmarks"]:
        config = item["config"]
        config["sample_requests"] = config.pop("sample_size")
        config["backend"] = {
            "target": "http://localhost:8000",
            "model": "Qwen/Qwen3-0.6B",
            "timeout": 60.0,
            "http2": True,
        }
        config["constraints"] = {
            "max_number": {"type_": "max_number", "max_num": 64, "current_index": 0}
        }
        del item["metrics"]["time_to_first_output_token_ms"]


def sglang_lines() -> list[str]:
    return (FIXTURES / "sglang_bench.jsonl").read_text().splitlines()


def sglang(edit=None, line: int = 0) -> str:
    """One SGLang run as a JSONL line, keeping ``Infinity`` as SGLang writes it."""
    data = json.loads(sglang_lines()[line])
    if edit is not None:
        edit(data)
    return json.dumps(data) + "\n"


def trtllm(edit=None) -> dict:
    data = load("trtllm_bench.json")
    if edit is not None:
        edit(data)
    return data


def llama(edit=None, line: int = 0) -> str:
    """One llama-bench test as a JSONL line."""
    data = json.loads((FIXTURES / "llama_bench.jsonl").read_text().splitlines()[line])
    if edit is not None:
        edit(data)
    return json.dumps(data) + "\n"


def two_phase_profiling():
    data = aiperf()
    phase = dict(data["input_config"]["phases"][1], name="second")
    data["input_config"]["phases"].append(phase)
    return data


@pytest.mark.parametrize(
    ("tool", "source", "message"),
    [
        (VLLM_BENCH_TOOL, "[]", "JSON object"),
        (VLLM_BENCH_TOOL, '{"a": NaN}', "not valid JSON"),
        (VLLM_BENCH_TOOL, "[" * 100000 + "]" * 100000, "nested too deeply"),
        (VLLM_BENCH_TOOL, '{"a": 1}\n{"a": 2}', "more than one JSON document"),
        (VLLM_BENCH_TOOL, vllm(completed=0), "no request completed"),
        (VLLM_BENCH_TOOL, vllm(completed="8"), "completed must be"),
        (VLLM_BENCH_TOOL, vllm(num_prompts="8"), "num_prompts must be"),
        (VLLM_BENCH_TOOL, vllm(request_rate="fast"), "request_rate must be"),
        (VLLM_BENCH_TOOL, vllm(p99_ttft_ms="slow"), "p99_ttft_ms must be"),
        (VLLM_BENCH_TOOL, vllm(total_input_sequences=8), "pooling"),
        (VLLM_BENCH_TOOL, '{"p99_ttft_ms": 1' + "0" * 400 + "}", "missing"),
        (VLLM_BENCH_TOOL, vllm(total_input_tokens=10**400), "total_input_tokens"),
        (VLLM_BENCH_TOOL, vllm(p99_ttft_ms=10**400), "p99_ttft_ms must be"),
        (VLLM_BENCH_TOOL, vllm(model_id=...), "missing model_id"),
        (VLLM_BENCH_TOOL, load("aiperf_v1_7.json"), "looks like an AIPerf"),
        (VLLM_BENCH_TOOL, server(server_ttfts=0.2), "server_ttfts must be a list"),
        (VLLM_BENCH_TOOL, server(server_ttfts=[0.2] * 7), "7 entries.*sent \\(8\\)"),
        (
            VLLM_BENCH_TOOL,
            server(server_queue_times=[0.0] * 7 + [-0.1]),
            r"server_queue_times\[7\] must be",
        ),
        (
            VLLM_BENCH_TOOL,
            server(server_ttfts=["0.2"] * 8),
            r"server_ttfts\[0\] must be",
        ),
        (AIPERF_TOOL, load("vllm_default.json"), "looks like a `vllm bench"),
        (AIPERF_TOOL, aiperf(was_cancelled=True), "cancelled"),
        (
            AIPERF_TOOL,
            aiperf(is_complete=False, incomplete_reason="timeout"),
            "incomplete: timeout",
        ),
        (AIPERF_TOOL, aiperf(schema_version="2.0"), "not supported"),
        (AIPERF_TOOL, aiperf(timeslices=[]), "timeslice"),
        (
            AIPERF_TOOL,
            {"schema_version": "1.0", "aiperf_version": "0.9.0", "metrics": {}},
            "aggregate",
        ),
        (
            AIPERF_TOOL,
            aiperf(request_count={"unit": "requests", "avg": 0.0}),
            "no successful requests",
        ),
        (AIPERF_TOOL, two_phase_profiling(), "2 phases"),
        (AIPERF_TOOL, legacy_aiperf(fixed_schedule="yes"), "fixed_schedule must be"),
        (GUIDELLM_TOOL, guidellm(), r"2 benchmarks.*0: concurrent streams=4; 1: "),
        (
            GUIDELLM_TOOL,
            guidellm(lambda d: d["metadata"].update(version=3)),
            "version 3 is not supported",
        ),
        (
            GUIDELLM_TOOL,
            guidellm(lambda d: d["metadata"].update(version=True)),
            "not supported",
        ),
        (GUIDELLM_TOOL, guidellm(lambda d: d.pop("metadata")), "0.4 and earlier"),
        (GUIDELLM_TOOL, guidellm(lambda d: d.update(benchmarks=[])), "no benchmarks"),
        (GUIDELLM_TOOL, guidellm(one_benchmark(model=None)), "names no model"),
        (
            GUIDELLM_TOOL,
            guidellm(one_benchmark(type_="generative_embeddings")),
            "only generative",
        ),
        (
            GUIDELLM_TOOL,
            guidellm(one_benchmark(request_totals={"successful": 0})),
            "errored must be",
        ),
        (VLLM_BENCH_TOOL, load("guidellm_v2.json"), "use `import guidellm`"),
        (GUIDELLM_TOOL, load("aiperf_v1_7.json"), "looks like an AIPerf"),
        (SGLANG_BENCH_TOOL, sglang(lambda d: d.update(completed=0)), "no request"),
        (
            SGLANG_BENCH_TOOL,
            sglang(lambda d: d.update(backend="sglang-embedding")),
            "embedding",
        ),
        (
            SGLANG_BENCH_TOOL,
            sglang(lambda d: d.update(server_info=None)),
            "server_info is null",
        ),
        (
            SGLANG_BENCH_TOOL,
            sglang(lambda d: d.update(server_info={"version": "0.5.23"})),
            "names no model",
        ),
        (SGLANG_BENCH_TOOL, sglang(lambda d: d.update(duration=0)), "duration"),
        (
            SGLANG_BENCH_TOOL,
            sglang().replace('"duration": 12.5', '"duration": NaN'),
            "duration must be",
        ),
        (
            SGLANG_BENCH_TOOL,
            sglang().replace('"mean_ttft_ms": 180.0', '"mean_ttft_ms": Infinity'),
            "mean_ttft_ms must be",
        ),
        (
            SGLANG_BENCH_TOOL,
            sglang(lambda d: d.update(errors=["", ""])),
            "errors has 2 entries but 5",
        ),
        (
            SGLANG_BENCH_TOOL,
            sglang(lambda d: d.update(ttfts=[0.1])),
            "ttfts must be a list with one entry per request sent",
        ),
        (
            SGLANG_BENCH_TOOL,
            sglang(lambda d: d.update(slo_attainment=1.5)),
            "fraction",
        ),
        (
            SGLANG_BENCH_TOOL,
            sglang(lambda d: d.update(request_rate=-1)),
            "request_rate must be",
        ),
        (SGLANG_BENCH_TOOL, sglang() + "{not json}\n", "line 2 is not valid JSON"),
        (SGLANG_BENCH_TOOL, load("vllm_default.json"), "use `import vllm-bench`"),
        (SGLANG_BENCH_TOOL, load("guidellm_v2.json"), "use `import guidellm`"),
        (VLLM_BENCH_TOOL, sglang(), "use `import sglang-bench`"),
        (GUIDELLM_TOOL, sglang(), "use `import sglang-bench`"),
        (TRTLLM_BENCH_TOOL, {}, "not a trtllm-bench --report_json file"),
        (
            TRTLLM_BENCH_TOOL,
            trtllm(lambda d: d["engine"].update(model="")),
            "engine.model must be",
        ),
        (
            TRTLLM_BENCH_TOOL,
            trtllm(lambda d: d["engine"].update(version=["1"])),
            "engine.version must be",
        ),
        (
            TRTLLM_BENCH_TOOL,
            trtllm(lambda d: d["request_info"].update(num_requests=0)),
            "request_info.num_requests must be an integer",
        ),
        (
            TRTLLM_BENCH_TOOL,
            trtllm(lambda d: d["request_info"].update(num_requests=101)),
            "more than dataset.num_requests",
        ),
        (
            TRTLLM_BENCH_TOOL,
            trtllm(lambda d: d["request_info"].update(avg_input_length=131.375)),
            "not a whole number of tokens",
        ),
        (
            TRTLLM_BENCH_TOOL,
            trtllm(lambda d: d["performance"].update(total_latency_ms=0)),
            "total_latency_ms must be positive",
        ),
        (
            TRTLLM_BENCH_TOOL,
            trtllm(
                lambda d: d["performance"].update(system_output_throughput_tok_s=-1)
            ),
            "system_output_throughput_tok_s must be a finite number",
        ),
        (
            TRTLLM_BENCH_TOOL,
            trtllm(
                lambda d: d["performance"]["request_latency_percentiles_ms"].pop("p99")
            ),
            "request_latency_percentiles_ms is missing p99",
        ),
        (
            TRTLLM_BENCH_TOOL,
            trtllm(
                lambda d: d["streaming_metrics"]["ttft_percentiles"].update(minimum=99)
            ),
            "minimum <= p50 <= maximum",
        ),
        (
            TRTLLM_BENCH_TOOL,
            trtllm(lambda d: d.update(streaming_metrics=None)),
            "streaming_metrics must be an object",
        ),
        (TRTLLM_BENCH_TOOL, load("vllm_default.json"), "use `import vllm-bench`"),
        (VLLM_BENCH_TOOL, trtllm(), "use `import trtllm-bench`"),
        (
            LLAMA_BENCH_TOOL,
            llama(lambda d: d.update(samples_ts=d["samples_ts"][:4])),
            "as long as samples_ns",
        ),
        (
            LLAMA_BENCH_TOOL,
            llama(lambda d: d.update(samples_ns=[])),
            "samples_ns must be a non-empty list",
        ),
        (
            LLAMA_BENCH_TOOL,
            llama(lambda d: d["samples_ns"].__setitem__(0, 0)),
            "samples_ns must hold integers > 0",
        ),
        (
            LLAMA_BENCH_TOOL,
            llama(lambda d: d.update(avg_ns=d["avg_ns"] + 1)),
            "avg_ns is not the mean",
        ),
        (
            # Total tokens over total time is a different statistic.
            LLAMA_BENCH_TOOL,
            llama(lambda d: d.update(avg_ts=2560 * 1e9 / sum(d["samples_ns"]))),
            "avg_ts is not the mean",
        ),
        (
            # Population instead of sample standard deviation.
            LLAMA_BENCH_TOOL,
            llama(lambda d: d.update(stddev_ts=d["stddev_ts"] * (4 / 5) ** 0.5)),
            "stddev_ts is not the sample standard deviation",
        ),
        (
            # A pp512+tg128 test whose rates count only the generated tokens.
            LLAMA_BENCH_TOOL,
            llama(lambda d: d.update(n_gen=128), line=0),
            r"samples_ts\[0\] is not",
        ),
        (
            LLAMA_BENCH_TOOL,
            llama(lambda d: d.update(n_prompt=0, n_gen=0)),
            "n_prompt \\+ n_gen must be at least 1",
        ),
        (
            LLAMA_BENCH_TOOL,
            llama(lambda d: d.update(n_depth=-1)),
            "n_depth must be an integer >= 0",
        ),
        (
            LLAMA_BENCH_TOOL,
            llama(lambda d: d.update(model_filename="")),
            "model_filename must be a non-empty string",
        ),
        (
            LLAMA_BENCH_TOOL,
            llama(lambda d: d.update(n_threads=[12])),
            "n_threads must be a string, number, boolean or null",
        ),
        (LLAMA_BENCH_TOOL, "[\n" + llama(), "unterminated"),
        (
            LLAMA_BENCH_TOOL,
            llama().replace('"stddev_ts": 8.893699', '"stddev_ts": nan'),
            "inf or nan",
        ),
        (LLAMA_BENCH_TOOL, "[{}]", "item 0 is not a llama-bench test"),
        (LLAMA_BENCH_TOOL, "", "holds no llama-bench test"),
        (LLAMA_BENCH_TOOL, load("vllm_default.json"), "use `import vllm-bench`"),
        (VLLM_BENCH_TOOL, llama(), "use `import llama-bench`"),
        (SGLANG_BENCH_TOOL, llama(), "use `import llama-bench`"),
        (TRTLLM_BENCH_TOOL, "[" + llama() + "]", "use `import llama-bench`"),
    ],
)
def test_refuses_bad_inputs(tmp_path, tool, source, message):
    with pytest.raises(BenchmarkImportError, match=message):
        import_benchmark_file(write(tmp_path, source), tool)


def test_aiperf_refuses_runs_that_mix_models(tmp_path):
    data = aiperf()
    data["input_config"]["models"]["items"].append({"name": "other/model"})
    with pytest.raises(BenchmarkImportError, match="2 models"):
        import_benchmark_file(write(tmp_path, data), AIPERF_TOOL)


def test_unknowns_are_recorded_not_guessed(tmp_path):
    data = aiperf()
    del data["error_summary"]
    del data["input_config"]["phases"][1]["requests"]
    imported = import_benchmark_file(write(tmp_path, data), AIPERF_TOOL)
    assert "failed_requests" not in imported.totals
    assert imported.load_unresolved == ("requests, duration or sessions",)

    no_failed = vllm(failed=..., burstiness=...)
    imported = import_benchmark_file(write(tmp_path, no_failed), VLLM_BENCH_TOOL)
    assert "failed_requests" not in imported.totals
    assert imported.load_unresolved == ("burstiness",)


def test_cli_import_writes_artifact(tmp_path, capsys):
    out = tmp_path / "out" / "artifact.json"
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "import",
                "aiperf",
                str(FIXTURES / "aiperf_legacy.json"),
                "--output",
                str(out),
            ]
        )
    assert exc.value.code == 0
    assert read_imported_benchmark(out).source.tool == AIPERF_TOOL
    assert "time_to_first_token [ms]" in capsys.readouterr().out


def test_cli_import_refusal_exits_2(tmp_path, capsys):
    source = write(tmp_path, vllm(completed=0))
    with pytest.raises(SystemExit) as exc:
        cli.main(["import", "vllm-bench", str(source)])
    assert exc.value.code == 2
    assert "no request completed" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        cli.main(["import", "vllm-bench", str(source), "--output", str(source)])
    assert exc.value.code == 2


SPEC_KEYS = {
    "spec_decode_acceptance_rate": 62.5,
    "spec_decode_acceptance_length": 2.875,
    "spec_decode_num_drafts": 80,
    "spec_decode_draft_tokens": 240,
    "spec_decode_accepted_tokens": 150,
    "spec_decode_verified_tokens": 240,
    "spec_decode_per_position_acceptance_rates": [0.875, 0.625, 0.375],
}


def test_vllm_speculative_keys_map_to_the_speculative_section(tmp_path):
    source = write(tmp_path, vllm(**SPEC_KEYS))
    imported = import_benchmark_file(source, VLLM_BENCH_TOOL)

    spec = imported.speculative
    assert spec is not None and spec.status == "reported"
    rate = spec.values["acceptance_rate"]
    assert (rate.value, rate.unit, rate.provenance) == (
        62.5,
        "percent",
        IMPORTED_DERIVED,
    )
    assert spec.values["acceptance_length"].unit == "tokens/step"
    assert spec.values["drafts"].provenance == IMPORTED_REPORTED
    assert spec.per_position_acceptance_rate == (0.875, 0.625, 0.375)
    assert not set(SPEC_KEYS) & set(imported.unmapped_keys)
    assert not any(name.startswith("spec") for name in imported.metrics)
    out = write(tmp_path, imported.to_json(), "artifact.json")
    assert read_imported_benchmark(out).to_dict() == imported.to_dict()


def test_vllm_placeholder_acceptance_length_is_dropped(tmp_path):
    source = write(
        tmp_path,
        vllm(
            spec_decode_acceptance_rate=0.0,
            spec_decode_acceptance_length=0.0,
            spec_decode_num_drafts=0,
            spec_decode_draft_tokens=4,
            spec_decode_accepted_tokens=0,
            spec_decode_verified_tokens=0,
        ),
    )
    spec = import_benchmark_file(source, VLLM_BENCH_TOOL).speculative

    assert spec is not None
    assert "acceptance_length" not in spec.values
    assert any("placeholder" in note for note in spec.notes)


def test_vllm_without_speculative_keys_says_not_reported():
    spec = import_benchmark_file(
        FIXTURES / "vllm_default.json", VLLM_BENCH_TOOL
    ).speculative

    assert spec is not None and spec.status == "not_reported"
    assert spec.values == {} and spec.reason


def test_artifact_reader_refuses_relabelled_speculative_values(tmp_path):
    good = import_benchmark_file(
        write(tmp_path, vllm(**SPEC_KEYS)), VLLM_BENCH_TOOL
    ).to_dict()
    for path, value in (
        (("values", "acceptance_rate", "unit"), "ratio"),
        (("values", "drafts", "provenance"), IMPORTED_DERIVED),
        (("status",), "not_reported"),
    ):
        bad = json.loads(json.dumps(good))
        target = bad["speculative"]
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(ImportedArtifactError):
            ImportedBenchmark.from_dict(bad)


def records() -> list[dict]:
    text = (FIXTURES / "aiperf_records.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines()]


def records_run(tmp_path, edit=None, *, lines=None, summary_edit=None, **slo):
    """Write a records file and a summary whose counts and totals match it."""
    rows = records()
    if edit is not None:
        edit(rows)
    profiling = [r for r in rows if r["metadata"]["benchmark_phase"] == "profiling"]
    ok = [r for r in profiling if r.get("error") is None]
    summary = load("aiperf_records_summary.json")
    summary["request_count"]["avg"] = max(len(ok), 1)  # keep the summary valid
    if len(ok) != len(profiling):
        summary["error_request_count"] = {
            "unit": "requests",
            "avg": len(profiling) - len(ok),
        }
        summary["error_summary"] = [{"count": len(profiling) - len(ok)}]
    for key, tag in (
        ("total_isl", "input_sequence_length"),
        ("total_osl", "output_sequence_length"),
    ):
        summary[key]["avg"] = sum(r["metrics"][tag]["value"] for r in ok)
    if summary_edit is not None:
        summary_edit(summary)
    summary_path = write(tmp_path, summary, "profile_export_aiperf.json")
    text = lines if lines is not None else "".join(json.dumps(r) + "\n" for r in rows)
    records_path = write(tmp_path, text, "profile_export.jsonl")
    return summary_path, records_path


def fail(row, message="Internal Server Error"):
    row["error"] = {"code": 500, "type": "HTTPError", "message": message}
    row["metrics"] = {"request_latency": row["metrics"]["request_latency"]}


def test_aiperf_records_compute_statistics_with_provenance():
    summary = FIXTURES / "aiperf_records_summary.json"
    source = FIXTURES / "aiperf_records.jsonl"
    imported = import_aiperf_records_file(summary, source)

    assert imported.source.tool == AIPERF_RECORDS_TOOL
    assert imported.source.tool_version == "0.9.0"
    assert imported.source.sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert imported.source.companion_filename == summary.name
    assert (
        imported.source.companion_sha256
        == hashlib.sha256(summary.read_bytes()).hexdigest()
    )
    assert imported.model_id == "meta-llama/Llama-3.1-8B-Instruct"
    assert imported.load["requests"] == 20
    ttft = imported.metrics["time_to_first_token"]
    # The two warmup records (95 ms and 96 ms) are left out.
    assert ttft.sample_count == 20
    assert ttft.stats["max"].value == 88.6
    assert ttft.stats["p50"].value == 51.1  # nearest rank: the 10th of 20
    assert ttft.stats["p90"].value == 71.4
    assert ttft.provenance == DERIVED
    assert ttft.sample_provenance == IMPORTED_REPORTED
    assert ttft.statistic == "nearest_rank"
    assert (ttft.intervals["p50"].lower, ttft.intervals["p50"].upper) == (47.3, 60.3)
    assert "needs at least 368 values" in ttft.intervals["p99"].withheld_reason
    assert ttft.stats["p99"].source_key == "metrics.time_to_first_token.value"
    assert imported.totals["failed_requests"].value == 0
    assert imported.totals["total_output_tokens"].value == 2560
    assert {t.provenance for t in imported.totals.values()} == {DERIVED}
    assert imported.metrics["request_throughput"].stats["value"].value == pytest.approx(
        20 / imported.totals["duration"].value
    )
    assert "goodput" not in imported.metrics  # no SLO, so not invented
    assert imported.unmapped_keys == ("metrics.inter_chunk_latency",)


def test_aiperf_records_round_trip_and_reader_refusals(tmp_path):
    imported = import_aiperf_records_file(
        FIXTURES / "aiperf_records_summary.json",
        FIXTURES / "aiperf_records.jsonl",
        slo={"ttft_ms": 60.0},
    )
    good = imported.to_dict()
    out = write(tmp_path, imported.to_json(), "artifact.json")
    assert read_imported_benchmark(out).to_dict() == good
    ttft = ("metrics", "time_to_first_token")
    for path, value in (
        ((*ttft, "provenance"), IMPORTED_DERIVED),
        ((*ttft, "sample_provenance"), "measured_native"),
        ((*ttft, "statistic"), "linear"),
        ((*ttft, "sample_count"), 0),
        ((*ttft, "confidence_intervals", "p50", "upper_rank"), 21),
        ((*ttft, "confidence_intervals", "p75"), {"lower": 1, "upper": 2}),
        (("totals", "completed_requests", "provenance"), IMPORTED_REPORTED),
        (("source", "companion"), None),
        (("slo", "comparison"), "<"),
        (("slo",), None),
    ):
        bad = json.loads(json.dumps(good))
        target = bad
        for key in path[:-1]:
            target = target[key]
        if value is None:
            del target[path[-1]]
        else:
            target[path[-1]] = value
        with pytest.raises(ImportedArtifactError):
            ImportedBenchmark.from_dict(bad)
    summary = import_benchmark_file(
        FIXTURES / "aiperf_v1_7.json", AIPERF_TOOL
    ).to_dict()
    for key, value in (
        ("slo", {"ttft_ms": 60.0, "comparison": "<="}),
        ("source", dict(summary["source"], companion=good["source"]["companion"])),
    ):
        with pytest.raises(ImportedArtifactError):
            ImportedBenchmark.from_dict(dict(summary, **{key: value}))
    sampled = json.loads(json.dumps(summary))
    sampled["metrics"]["time_to_first_token"]["sample_count"] = 200
    with pytest.raises(ImportedArtifactError):
        ImportedBenchmark.from_dict(sampled)


def test_aiperf_records_count_failures_and_goodput(tmp_path):
    def edit(rows):
        fail(rows[2])  # the first profiling record
        rows[3]["metadata"]["was_cancelled"] = True
        # One output token: no inter-token gap, so the TPOT target does not apply.
        rows[4]["metrics"]["output_sequence_length"]["value"] = 1
        del rows[4]["metrics"]["inter_token_latency"]

    summary, source = records_run(tmp_path, edit)
    # A cancelled record without an error counts as failed in both files.
    with pytest.raises(BenchmarkImportError, match="not from the same run"):
        import_aiperf_records_file(summary, source)

    def cancelled(rows):
        edit(rows)
        fail(rows[3], "cancelled")

    summary, source = records_run(tmp_path, cancelled)
    slo = {"ttft_ms": 60.0, "tpot_ms": 8.2}
    imported = import_aiperf_records_file(summary, source, slo=slo)
    assert imported.totals["completed_requests"].value == 18
    assert imported.totals["failed_requests"].value == 2
    assert imported.metrics["time_to_first_token"].sample_count == 18
    assert imported.metrics["inter_token_latency"].sample_count == 17
    rows = records()[2:]
    ok = [r for i, r in enumerate(rows) if i not in (0, 1)]
    met = sum(
        r["metrics"]["time_to_first_token"]["value"] <= 60
        and (r is rows[2] or r["metrics"]["inter_token_latency"]["value"] <= 8.2)
        for r in ok
    )
    fraction = imported.metrics["goodput_fraction"].stats["value"].value
    assert fraction == met / 20  # failures stay in the denominator
    assert dict(imported.slo) == slo


@pytest.mark.parametrize(
    ("edit", "lines", "message"),
    [
        (
            lambda rows: rows[5]["metadata"].pop("request_start_ns"),
            None,
            "request_start_ns is missing",
        ),
        (
            lambda rows: rows[5]["metadata"].update(benchmark_phase="cooldown"),
            None,
            "benchmark_phase",
        ),
        (
            lambda rows: rows[5]["metrics"]["time_to_first_token"].update(unit="s"),
            None,
            "unit 's' is not 'ms'",
        ),
        (
            lambda rows: rows[5]["metrics"]["request_latency"].update(value=-1),
            None,
            "finite number >= 0",
        ),
        (
            lambda rows: rows[5]["metrics"].pop("request_latency"),
            None,
            "no request_latency",
        ),
        (lambda rows: rows[5].update(error="boom"), None, "error must be an object"),
        (
            lambda rows: rows[5]["metadata"].update(was_cancelled="no"),
            None,
            "was_cancelled must be a bool",
        ),
        (
            lambda rows: rows[5]["metadata"].update(request_end_ns=1),
            None,
            "before request_start_ns",
        ),
        (
            lambda rows: rows[6]["metadata"].update(
                x_request_id=rows[5]["metadata"]["x_request_id"]
            ),
            None,
            "repeats x_request_id",
        ),
        (
            lambda rows: rows[6]["metadata"].update(
                phase_name="second", profiling_index=1
            ),
            None,
            "2 profiling phases",
        ),
        (
            lambda rows: [r["metadata"].update(benchmark_phase="warmup") for r in rows],
            None,
            "no profiling records",
        ),
        (lambda rows: [fail(r) for r in rows], None, "no successful profiling request"),
        (
            None,
            '{"metadata": {"request_start_ns": 1, "benchmark_phase": "x"}, "metadata": {}}\n',
            "duplicate key",
        ),
        (None, '{"metadata": {"request_start_ns": NaN}}\n', "line 1 is not valid JSON"),
        (None, "[1, 2]\n", "line 1 is not an AIPerf record"),
    ],
)
def test_aiperf_records_refuse_bad_records(tmp_path, edit, lines, message):
    summary, source = records_run(tmp_path, edit, lines=lines)
    with pytest.raises(BenchmarkImportError, match=message):
        import_aiperf_records_file(summary, source)


def test_aiperf_records_refuse_mismatched_or_swapped_files(tmp_path):
    summary, source = records_run(
        tmp_path, summary_edit=lambda s: s["total_osl"].update(avg=2559)
    )
    with pytest.raises(BenchmarkImportError, match="not from the same run"):
        import_aiperf_records_file(summary, source)
    with pytest.raises(BenchmarkImportError, match="different file"):
        import_aiperf_records_file(summary, summary)
    with pytest.raises(BenchmarkImportError, match="is an AIPerf summary"):
        import_aiperf_records_file(summary, FIXTURES / "aiperf_v1_7.json")
    with pytest.raises(BenchmarkImportError, match="--records"):
        import_aiperf_records_file(source, summary)
    with pytest.raises(BenchmarkImportError, match="per-request records"):
        import_benchmark_file(source, AIPERF_TOOL)


def test_aiperf_records_goodput_needs_complete_evidence(tmp_path):
    summary, source = records_run(
        tmp_path, lambda rows: rows[7]["metrics"].pop("time_to_first_token")
    )
    assert import_aiperf_records_file(summary, source, slo={"e2e_ms": 2000.0})
    with pytest.raises(BenchmarkImportError, match="streaming run"):
        import_aiperf_records_file(summary, source, slo={"ttft_ms": 1000.0})
    for bad in ({"ttft_ms": 0.0}, {"ttft_ms": float("nan")}, {"itl_ms": 5.0}):
        with pytest.raises(BenchmarkImportError, match="SLO target"):
            import_aiperf_records_file(summary, source, slo=bad)


def test_cli_import_aiperf_records(tmp_path, capsys):
    summary = str(FIXTURES / "aiperf_records_summary.json")
    source = str(FIXTURES / "aiperf_records.jsonl")
    out = tmp_path / "artifact.json"
    with pytest.raises(SystemExit) as exc:
        cli.main(
            ["import", "aiperf", summary, "--records", source]
            + ["--slo-ttft-ms", "60", "--output", str(out)]
        )
    assert exc.value.code == 0
    written = read_imported_benchmark(out)
    assert written.source.tool == AIPERF_RECORDS_TOOL
    assert dict(written.slo) == {"ttft_ms": 60.0}
    assert "time_to_first_token [ms]: avg" in capsys.readouterr().out
    for argv, message in (
        ([summary, "--slo-ttft-ms", "60"], "need --records"),
        ([summary, "--records", source, "--output", source], "overwrite"),
        ([source], "--records"),
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(["import", "aiperf", *argv])
        assert exc.value.code == 2
        assert message in capsys.readouterr().err


def test_guidellm_v2_maps_one_benchmark():
    path = FIXTURES / "guidellm_v2.json"
    imported = import_benchmark_file(path, GUIDELLM_TOOL, benchmark=0)

    assert imported.source.tool == GUIDELLM_TOOL
    assert (imported.source.tool_version, imported.source.schema_version) == (
        "0.8.1",
        "2",
    )
    assert imported.model_id == "Qwen/Qwen3-0.6B"
    assert dict(imported.endpoint) == {
        "backend": "openai_http",
        "request_format": "/v1/chat/completions",
        "stream": True,
    }
    assert imported.load["strategy"] == "concurrent"
    assert imported.load["strategy.streams"] == 4
    assert "strategy.worker_count" not in imported.load
    # current_index is the sweep position, so it is dropped for a plain limit.
    assert imported.load["constraint.max_requests"] == json.dumps(
        {
            "args": {"count": 64, "kind": "max_requests", "stopping_scope": "current"},
            "type_": "max_requests",
        },
        sort_keys=True,
    )
    assert imported.load_unresolved == ()
    assert dict(imported.run)["benchmark_index"] == "0"
    totals = {name: total.value for name, total in imported.totals.items()}
    assert totals == {
        "completed_requests": 64,
        "failed_requests": 0,
        "incomplete_requests": 0,
        "total_input_tokens": 16384,
        "total_output_tokens": 8192,
        "duration": 16.4213,
    }
    ttft = imported.metrics["time_to_first_token_ms"]
    assert (ttft.unit, ttft.direction, ttft.provenance) == (
        "ms",
        "lower_is_better",
        IMPORTED_DERIVED,
    )
    assert ttft.stats["p99"].value == 71.64
    assert ttft.stats["p99"].source_key == (
        "benchmarks[0].metrics.time_to_first_token_ms.successful.percentiles.p99"
    )
    assert ttft.stats["std"].source_key.endswith(".successful.std_dev")
    assert {"p0.1", "p99.9", "min", "max"} <= set(ttft.stats)
    assert imported.metrics["request_latency"].unit == "s"
    rps = imported.metrics["requests_per_second"]
    assert list(rps.stats) == ["mean"]
    assert rps.direction == "higher_is_better"
    assert any(
        "weighted" in n for n in imported.metrics["inter_token_latency_ms"].notes
    )
    assert "metrics.request_concurrency" in imported.unmapped_keys
    assert "metrics.request_goodput" in imported.unmapped_keys


def test_guidellm_reads_errored_counts_and_skips_empty_statuses():
    imported = import_benchmark_file(
        FIXTURES / "guidellm_v2.json", GUIDELLM_TOOL, benchmark=1
    )

    assert imported.totals["failed_requests"].value == 1
    assert imported.load["strategy.rate"] == 8.0
    # Only the successful distribution is read; the errored request's
    # latency never reaches the imported statistics.
    latency = imported.metrics["request_latency"].stats
    assert latency["max"].value == 1.62
    assert all(".successful." in value.source_key for value in latency.values())


def test_guidellm_v1_report(tmp_path):
    source = write(tmp_path, guidellm(guidellm_v1))
    imported = import_benchmark_file(source, GUIDELLM_TOOL, benchmark=0)

    assert (imported.source.tool_version, imported.source.schema_version) == (
        "0.6.0",
        "1",
    )
    # 0.6 records only what the user passed, so GuideLLM's defaults apply.
    assert dict(imported.endpoint) == {
        "backend": "openai_http",
        "request_format": "/v1/chat/completions",
        "stream": True,
    }
    assert imported.load_unresolved == ()
    assert imported.load["constraint.max_number"] == (
        '{"max_num": 64, "type_": "max_number"}'
    )
    assert "time_to_first_output_token_ms" not in imported.metrics
    assert "time_to_first_token_ms" in imported.metrics


@pytest.mark.parametrize(
    ("args", "endpoint", "unresolved"),
    [
        (
            {"backend_kwargs": {"request_format": "text_completions", "stream": False}},
            ("/v1/completions", False),
            (),
        ),
        ({"data_request_formatter": "text_completions"}, ("/v1/completions", True), ()),
        (
            {
                "data_request_formatter": {
                    "request_type": "chat_completions",
                    "stream": False,
                }
            },
            ("/v1/chat/completions", False),
            (),
        ),
        (
            {"data_request_formatter": {"stream": False}},
            (None, False),
            ("endpoint.request_format",),
        ),
    ],
)
def test_guidellm_v1_endpoint_settings(tmp_path, args, endpoint, unresolved):
    def edit(data):
        guidellm_v1(data)
        data["args"].pop("backend_kwargs")
        data["args"].update(args)

    source = write(tmp_path, guidellm(edit))
    imported = import_benchmark_file(source, GUIDELLM_TOOL, benchmark=0)
    assert (imported.endpoint["request_format"], imported.endpoint["stream"]) == (
        endpoint
    )
    assert imported.load_unresolved == unresolved


def test_guidellm_v2_endpoint_without_stream_is_unresolved(tmp_path):
    def edit(data):
        del data["benchmarks"][0]["config"]["backend"]["stream"]

    source = write(tmp_path, guidellm(edit))
    imported = import_benchmark_file(source, GUIDELLM_TOOL, benchmark=0)
    assert imported.load_unresolved == ("endpoint.stream",)


def test_guidellm_sweep_limits_key_like_a_single_run(tmp_path):
    def sweep(data):
        data["benchmarks"][1]["config"]["constraints"]["max_requests"].update(
            args={
                "kind": "max_requests",
                "stopping_scope": "current",
                "count": [32, 64],
            },
            current_index=1,
        )

    def empty(data):
        data["benchmarks"][1]["config"]["constraints"]["max_requests"]["args"][
            "count"
        ] = []

    single = import_benchmark_file(
        write(tmp_path, guidellm()), GUIDELLM_TOOL, benchmark=1
    )
    swept = import_benchmark_file(
        write(tmp_path, guidellm(sweep), "sweep.json"), GUIDELLM_TOOL, benchmark=1
    )
    assert swept.load == single.load
    assert '"count": 64' in swept.load["constraint.max_requests"]
    assert "current_index" not in swept.load["constraint.max_requests"]

    broken = import_benchmark_file(
        write(tmp_path, guidellm(empty), "empty.json"), GUIDELLM_TOOL, benchmark=1
    )
    assert broken.load_unresolved == ("constraint.max_requests",)


def test_guidellm_never_copies_text_targets_or_keys(tmp_path):
    def edit(data):
        item = data["benchmarks"][0]
        item["config"]["backend"].update(
            target="http://inference.internal:8000", api_key="sk-secret"
        )
        item["requests"]["successful"].append(
            {"request_args": "SECRET PROMPT", "output": "SECRET OUTPUT"}
        )

    imported = import_benchmark_file(
        write(tmp_path, guidellm(edit)), GUIDELLM_TOOL, benchmark=0
    )
    text = imported.to_json()
    for secret in ("inference.internal", "sk-secret", "SECRET"):
        assert secret not in text


def test_guidellm_unresolved_load_and_bad_index(tmp_path):
    def edit(data):
        del data["benchmarks"][0]["config"]["strategy"]["streams"]

    imported = import_benchmark_file(
        write(tmp_path, guidellm(edit)), GUIDELLM_TOOL, benchmark=0
    )
    assert imported.load_unresolved == ("strategy.streams",)

    with pytest.raises(BenchmarkImportError, match="out of range"):
        import_benchmark_file(FIXTURES / "guidellm_v2.json", GUIDELLM_TOOL, benchmark=2)
    with pytest.raises(BenchmarkImportError, match="only to GuideLLM reports, SGLang"):
        import_benchmark_file(
            FIXTURES / "vllm_default.json", VLLM_BENCH_TOOL, benchmark=0
        )


def test_cli_import_guidellm_benchmark(tmp_path, capsys):
    out = tmp_path / "artifact.json"
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "import",
                "guidellm",
                str(FIXTURES / "guidellm_v2.json"),
                "--benchmark",
                "1",
                "--output",
                str(out),
            ]
        )
    assert exc.value.code == 0
    assert read_imported_benchmark(out).run["benchmark_index"] == "1"
    assert "time_to_first_token_ms [ms]" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        cli.main(["import", "guidellm", str(FIXTURES / "guidellm_v2.json")])
    assert exc.value.code == 2
    assert "--benchmark INDEX" in capsys.readouterr().err


def test_sglang_maps_one_run_with_details():
    path = FIXTURES / "sglang_bench.jsonl"
    imported = import_benchmark_file(path, SGLANG_BENCH_TOOL, benchmark=0)

    assert imported.source.tool == SGLANG_BENCH_TOOL
    assert imported.source.tool_version is None
    assert imported.source.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert imported.model_id == "Qwen/Qwen3-8B"
    assert dict(imported.endpoint) == {"backend": "sglang-oai-chat", "stream": True}
    assert imported.load["request_rate"] == "inf"
    assert imported.load["max_concurrency"] == 4
    assert imported.load["requests_sent"] == 5
    assert imported.load["goodput_slo_ttft_ms"] == 200.0
    assert imported.load["goodput_slo_e2e_latency_ms"] == 3000.0
    assert imported.load_unresolved == ()
    assert imported.run["label"] == "nightly"
    assert imported.run["server_version"] == "0.5.23"

    failed = imported.totals["failed_requests"]
    assert (failed.value, failed.provenance, failed.source_key) == (
        0,
        DERIVED,
        "errors",
    )
    assert imported.totals["completed_requests"].provenance == IMPORTED_REPORTED
    ttft = imported.metrics["ttft_ms"]
    assert (ttft.unit, ttft.provenance) == ("ms", IMPORTED_DERIVED)
    assert ttft.stats["p99"].value == 238.0
    assert ttft.stats["p99"].source_key == "p99_ttft_ms"
    assert imported.metrics["slo_attainment"].unit == "fraction"
    assert imported.metrics["request_goodput"].stats["value"].value == 0.32
    for key in ("concurrency", "total_output_tokens_retokenized", "itls"):
        assert key in imported.unmapped_keys

    text = imported.to_json()
    for secret in ("sk-secret", "launch_server", "/models/", "secret prompt"):
        assert secret not in text


def test_sglang_without_details_leaves_failures_unknown():
    imported = import_benchmark_file(
        FIXTURES / "sglang_bench.jsonl", SGLANG_BENCH_TOOL, benchmark=1
    )
    assert imported.load["request_rate"] == 8.0
    assert imported.load["max_concurrency"] is None
    assert "failed_requests" not in imported.totals
    assert imported.load_unresolved == ("requests_sent",)
    assert imported.run["label"] is None


def test_sglang_counts_failed_requests_from_the_error_list(tmp_path):
    def failures(data):
        data.update(completed=3, errors=["", "timeout", "", "500", ""])

    imported = import_benchmark_file(
        write(tmp_path, sglang(failures)), SGLANG_BENCH_TOOL
    )
    assert imported.totals["failed_requests"].value == 2
    assert imported.load["requests_sent"] == 5


def test_sglang_drops_stream_timings_when_nothing_streamed(tmp_path):
    def no_stream(data):
        # --disable-stream with the sglang backend: latency is taken before
        # TTFT, so TPOT comes out slightly negative and ITL is all zeros.
        data["backend"] = "sglang"
        for key in list(data):
            if key.endswith("_itl_ms"):
                data[key] = 0.0
            elif key.endswith("_tpot_ms") and not key.startswith("std"):
                data[key] = -0.00035

    imported = import_benchmark_file(
        write(tmp_path, sglang(no_stream)), SGLANG_BENCH_TOOL
    )
    assert imported.endpoint["stream"] is None
    assert sorted(imported.metrics).count("e2e_latency_ms") == 1
    for name in ("ttft_ms", "tpot_ms", "itl_ms"):
        assert name not in imported.metrics
    assert "p99_ttft_ms" in imported.unmapped_keys


def test_sglang_multi_turn_input_tokens_are_unresolved(tmp_path):
    def multi_turn(data):
        data.update(total_input_tokens=0, input_throughput=0.0)
        data["total_throughput"] = data["output_throughput"]

    imported = import_benchmark_file(
        write(tmp_path, sglang(multi_turn)), SGLANG_BENCH_TOOL
    )
    assert "total_input_tokens" in imported.load_unresolved
    assert "total_input_tokens" not in imported.totals
    assert "input_throughput" not in imported.metrics
    assert "total_throughput" not in imported.metrics
    assert "output_throughput" in imported.metrics


def test_sglang_infinity_is_only_accepted_as_request_rate(tmp_path):
    text = sglang().replace(
        '"random_range_ratio": 0.5', '"random_range_ratio": Infinity'
    )
    with pytest.raises(BenchmarkImportError, match="random_range_ratio"):
        import_benchmark_file(write(tmp_path, text), SGLANG_BENCH_TOOL)


def test_sglang_selects_runs_by_line(tmp_path):
    path = FIXTURES / "sglang_bench.jsonl"
    with pytest.raises(BenchmarkImportError, match=r"2 runs.*0: request_rate=Infinity"):
        import_benchmark_file(path, SGLANG_BENCH_TOOL)
    with pytest.raises(BenchmarkImportError, match="out of range"):
        import_benchmark_file(path, SGLANG_BENCH_TOOL, benchmark=2)
    single = write(tmp_path, sglang(line=1), "one.jsonl")
    assert import_benchmark_file(single, SGLANG_BENCH_TOOL).run["run_index"] == "0"


def test_artifact_reader_refuses_relabelled_sglang_failures():
    imported = import_benchmark_file(
        FIXTURES / "sglang_bench.jsonl", SGLANG_BENCH_TOOL, benchmark=0
    )
    bad = imported.to_dict()
    bad["totals"]["failed_requests"]["provenance"] = IMPORTED_REPORTED
    with pytest.raises(ImportedArtifactError):
        ImportedBenchmark.from_dict(bad)


def test_cli_import_sglang_bench(tmp_path, capsys):
    out = tmp_path / "artifact.json"
    source = str(FIXTURES / "sglang_bench.jsonl")
    with pytest.raises(SystemExit) as exc:
        cli.main(
            ["import", "sglang-bench", source, "--benchmark", "0", "--output", str(out)]
        )
    assert exc.value.code == 0
    assert read_imported_benchmark(out).source.tool == SGLANG_BENCH_TOOL
    assert "ttft_ms [ms]" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        cli.main(["import", "sglang-bench", source])
    assert exc.value.code == 2
    assert "--benchmark INDEX" in capsys.readouterr().err


def test_trtllm_maps_a_streamed_report():
    imported = import_benchmark_file(
        FIXTURES / "trtllm_bench.json", TRTLLM_BENCH_TOOL, concurrency=8
    )
    assert imported.source.tool == TRTLLM_BENCH_TOOL
    assert imported.source.tool_version == "1.2.0rc6"
    assert imported.model_id == "meta-llama/Llama-3.1-8B-Instruct"
    assert dict(imported.endpoint) == {"backend": "Pytorch", "streaming": True}
    assert imported.load["declared_concurrency"] == 8
    assert imported.load["dataset.num_requests"] == 100
    assert imported.load["dataset.isl.average"] == 131.37
    assert imported.load_unresolved == ()
    totals = imported.totals
    assert totals["completed_requests"].provenance == IMPORTED_REPORTED
    assert totals["failed_requests"].value == 0
    assert totals["failed_requests"].provenance == DERIVED
    assert totals["total_input_tokens"].value == 13137
    assert totals["total_input_tokens"].provenance == DERIVED
    assert totals["total_output_tokens"].value == 12800
    assert (totals["duration"].value, totals["duration"].unit) == (12100.5, "ms")
    latency = imported.metrics["request_latency_ms"]
    assert latency.unit == "ms"
    assert latency.provenance == IMPORTED_DERIVED
    assert set(latency.stats) == {
        "p50",
        "p90",
        "p95",
        "p99",
        "minimum",
        "maximum",
        "average",
    }
    assert latency.stats["p99"].source_key == (
        "performance.request_latency_percentiles_ms.p99"
    )
    assert imported.metrics["ttft_ms"].stats["p99"].value == 61.2
    assert imported.metrics["generation_throughput_per_user"].unit == "tokens/s"
    output = imported.metrics["output_throughput"]
    assert output.stats["value"].value == 1057.807501
    assert output.direction == "higher_is_better"
    # Null when max_batch_size requests were never in flight at once.
    assert "batch_full_output_throughput" not in imported.metrics
    assert imported.run["gpu"] == "NVIDIA H100 80GB HBM3"
    assert imported.run["tp_size"] == "1"
    assert imported.unmapped_keys == (
        "dataset.dataset_path",
        "engine.model_path",
        "machine.clocks.mem",
        "machine.memory.total",
        "world_info.issue_rate",
    )


def test_trtllm_without_streaming_has_no_token_timings(tmp_path):
    def no_stream(data):
        del data["streaming_metrics"]
        data["performance"]["batch_full_output_throughput_tok_s"] = 1100.0
        data["energy"] = {"total_energy_j": 10.0}

    imported = import_benchmark_file(
        write(tmp_path, trtllm(no_stream)), TRTLLM_BENCH_TOOL, concurrency=8
    )
    assert imported.endpoint["streaming"] is False
    assert not {"ttft_ms", "tpot_ms", "generation_throughput_per_user"} & set(
        imported.metrics
    )
    assert imported.metrics["batch_full_output_throughput"].stats["value"].value == (
        1100.0
    )
    assert "energy" in imported.unmapped_keys


def test_trtllm_concurrency_is_declared_or_unresolved(tmp_path):
    path = FIXTURES / "trtllm_bench.json"
    undeclared = import_benchmark_file(path, TRTLLM_BENCH_TOOL)
    assert undeclared.load_unresolved == ("concurrency",)
    assert "declared_concurrency" not in undeclared.load
    assert undeclared.run["concurrency_source"] is None
    unlimited = import_benchmark_file(path, TRTLLM_BENCH_TOOL, concurrency=0)
    assert unlimited.load["declared_concurrency"] == "unlimited"
    with pytest.raises(BenchmarkImportError, match="below the measured average"):
        import_benchmark_file(path, TRTLLM_BENCH_TOOL, concurrency=4)
    with pytest.raises(BenchmarkImportError, match="only to trtllm-bench"):
        import_benchmark_file(path, VLLM_BENCH_TOOL, concurrency=8)


def test_trtllm_duration_cut_leaves_duration_unresolved(tmp_path):
    def cut(data):
        data["request_info"].update(num_requests=90, avg_input_length=131.4)

    imported = import_benchmark_file(
        write(tmp_path, trtllm(cut)), TRTLLM_BENCH_TOOL, concurrency=8
    )
    assert imported.load_unresolved == ("duration",)
    assert imported.totals["total_input_tokens"].value == 11826


def test_artifact_reader_refuses_relabelled_trtllm_totals():
    imported = import_benchmark_file(
        FIXTURES / "trtllm_bench.json", TRTLLM_BENCH_TOOL, concurrency=8
    )
    for name in ("failed_requests", "total_input_tokens"):
        bad = imported.to_dict()
        bad["totals"][name]["provenance"] = IMPORTED_REPORTED
        with pytest.raises(ImportedArtifactError):
            ImportedBenchmark.from_dict(bad)


def test_cli_import_trtllm_bench(tmp_path, capsys):
    out = tmp_path / "artifact.json"
    source = str(FIXTURES / "trtllm_bench.json")
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "import",
                "trtllm-bench",
                source,
                "--concurrency",
                "8",
                "--output",
                str(out),
            ]
        )
    assert exc.value.code == 0
    assert read_imported_benchmark(out).load["declared_concurrency"] == 8
    assert "request_latency_ms [ms]" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        cli.main(["import", "trtllm-bench", source])
    assert exc.value.code == 0
    assert "load settings unresolved" in capsys.readouterr().err


def test_llama_bench_maps_one_test():
    imported = import_benchmark_file(
        FIXTURES / "llama_bench.jsonl", LLAMA_BENCH_TOOL, benchmark=0
    )
    assert imported.source.tool == LLAMA_BENCH_TOOL
    # The llama.cpp build is the engine under test, so it is not the tool
    # version and the gate can compare builds.
    assert imported.source.tool_version is None
    assert imported.run["build_commit"] == "f8caa5e"
    assert imported.run["build_number"] == "12535"
    assert (
        imported.model_id
        == "Llama-3.2-1B-Instruct-Q4_K_M.gguf (llama 1B Q4_K - Medium)"
    )
    assert "/models" not in imported.to_json()
    assert imported.endpoint == {}
    assert imported.load == {
        "n_prompt": 512,
        "n_gen": 0,
        "n_depth": 0,
        "repetitions": 5,
    }
    assert imported.load_unresolved == ()
    totals = {
        name: (t.value, t.unit, t.provenance) for name, t in imported.totals.items()
    }
    assert totals == {
        "completed_requests": (5, "repetitions", DERIVED),
        "failed_requests": (0, "repetitions", DERIVED),
        "total_input_tokens": (2560, "tokens", DERIVED),
        "total_output_tokens": (0, "tokens", DERIVED),
        "duration": (pytest.approx(991.122624), "ms", DERIVED),
    }
    rate = imported.metrics["tokens_per_second"]
    assert (rate.unit, rate.direction, rate.provenance) == (
        "tokens/s",
        "higher_is_better",
        IMPORTED_DERIVED,
    )
    assert {k: (v.value, v.source_key) for k, v in rate.stats.items()} == {
        "mean": (2582.954151, "avg_ts"),
        "std": (8.893699, "stddev_ts"),
    }
    time = imported.metrics["repetition_time_ms"]
    assert time.unit == "ms" and time.direction == "lower_is_better"
    assert {k: (v.value, v.source_key) for k, v in time.stats.items()} == {
        "mean": (198.224524, "avg_ns")
    }
    assert any("divides by 1e6" in note for note in time.notes)
    assert imported.run["test"] == "pp512"
    assert imported.run["cpu_strict"] == "false"
    assert imported.run["flash_attn"] == "-1"
    assert "--no-warmup" in imported.run["not_recorded"]
    assert imported.unmapped_keys == ()


def test_llama_bench_json_array_matches_jsonl(tmp_path):
    lines = (FIXTURES / "llama_bench.jsonl").read_text().splitlines()
    array = "[\n" + ",\n".join(f"  {line}" for line in lines) + "\n]\n"
    path = write(tmp_path, array, "bench.json")
    from_array = import_benchmark_file(path, LLAMA_BENCH_TOOL, benchmark=1)
    from_lines = import_benchmark_file(
        FIXTURES / "llama_bench.jsonl", LLAMA_BENCH_TOOL, benchmark=1
    )
    strip = lambda item: {**item.to_dict(), "source": None}  # noqa: E731
    assert strip(from_array) == strip(from_lines)
    assert from_array.run["test"] == "tg128"
    assert from_array.totals["total_output_tokens"].value == 640


def test_llama_bench_selects_tests_and_lists_differences(tmp_path):
    path = FIXTURES / "llama_bench.jsonl"
    with pytest.raises(BenchmarkImportError, match=r"2 tests.*0: pp512; 1: tg128\)"):
        import_benchmark_file(path, LLAMA_BENCH_TOOL)
    with pytest.raises(BenchmarkImportError, match="out of range"):
        import_benchmark_file(path, LLAMA_BENCH_TOOL, benchmark=2)
    with pytest.raises(BenchmarkImportError, match="only to trtllm-bench"):
        import_benchmark_file(path, LLAMA_BENCH_TOOL, benchmark=0, concurrency=1)
    sweep = llama() + llama(
        lambda d: d.update(
            n_threads=4, n_depth=4096, split_mode="row", model_filename="/m/b.gguf"
        )
    )
    with pytest.raises(
        BenchmarkImportError,
        match=(
            r"0: pp512 model_filename=Llama-3.2-1B-Instruct-Q4_K_M.gguf "
            r'n_threads=12 split_mode="layer"; '
            r'1: pp512 @ d4096 model_filename=b.gguf n_threads=4 split_mode="row"'
        ),
    ):
        import_benchmark_file(write(tmp_path, sweep, "sweep.jsonl"), LLAMA_BENCH_TOOL)


def test_llama_bench_single_repetition_and_windows_path(tmp_path):
    def one_rep(data):
        data.update(
            samples_ns=data["samples_ns"][:1],
            samples_ts=data["samples_ts"][:1],
            avg_ns=data["samples_ns"][0],
            avg_ts=1e9 * 512 / data["samples_ns"][0],
            stddev_ts=0,
            model_filename="C:\\models\\tiny.gguf",
            future_field="x",
        )

    imported = import_benchmark_file(write(tmp_path, llama(one_rep)), LLAMA_BENCH_TOOL)
    # llama-bench writes 0 for one repetition; that is not a measured spread.
    assert set(imported.metrics["tokens_per_second"].stats) == {"mean"}
    assert imported.load["repetitions"] == 1
    assert imported.model_id == "tiny.gguf (llama 1B Q4_K - Medium)"
    assert imported.unmapped_keys == ("future_field",)


def test_artifact_reader_refuses_relabelled_llama_bench_totals():
    imported = import_benchmark_file(
        FIXTURES / "llama_bench.jsonl", LLAMA_BENCH_TOOL, benchmark=0
    )
    for name in ("completed_requests", "duration"):
        bad = imported.to_dict()
        bad["totals"][name]["provenance"] = IMPORTED_REPORTED
        with pytest.raises(ImportedArtifactError):
            ImportedBenchmark.from_dict(bad)


def test_cli_import_llama_bench(tmp_path, capsys):
    out = tmp_path / "artifact.json"
    source = str(FIXTURES / "llama_bench.jsonl")
    with pytest.raises(SystemExit) as exc:
        cli.main(
            ["import", "llama-bench", source, "--benchmark", "1", "--output", str(out)]
        )
    assert exc.value.code == 0
    assert read_imported_benchmark(out).load["n_gen"] == 128
    assert "tokens_per_second [tokens/s]" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        cli.main(["import", "llama-bench", source])
    assert exc.value.code == 2
    assert "--benchmark INDEX" in capsys.readouterr().err


SERVER_TTFTS = [0.18342, 0.21197, 0.19026, 0.17951, 0.20088, 0.18873, 0.19745, 0.18419]


def test_vllm_server_timings_keep_server_provenance():
    path = FIXTURES / "vllm_server_metrics.json"
    imported = import_benchmark_file(path, VLLM_BENCH_TOOL)
    default = import_benchmark_file(FIXTURES / "vllm_default.json", VLLM_BENCH_TOOL)

    server_ttft = imported.metrics["server_ttft_ms"]
    assert (server_ttft.unit, server_ttft.direction) == ("ms", "lower_is_better")
    assert server_ttft.provenance == DERIVED
    assert server_ttft.sample_provenance == SERVER_REPORTED
    assert server_ttft.sample_count == 8
    assert server_ttft.stats["mean"].value == pytest.approx(
        sum(SERVER_TTFTS) / 8 * 1000
    )
    assert server_ttft.stats["p50"].value == pytest.approx(188.73)
    assert server_ttft.stats["max"].value == pytest.approx(211.97)
    assert server_ttft.stats["p99"].source_key == "server_ttfts"
    assert any("not comparable to the client" in n for n in server_ttft.notes)
    queue = imported.metrics["server_queue_time_ms"]
    assert queue.stats["max"].value == pytest.approx(0.41)
    assert queue.sample_provenance == SERVER_REPORTED
    # The client TTFT keeps vLLM's own statistics and label.
    assert imported.metrics["ttft_ms"] == default.metrics["ttft_ms"]
    assert {"server_ttfts", "server_queue_times"}.isdisjoint(imported.unmapped_keys)
    assert "ttfts" in imported.unmapped_keys


def test_vllm_server_timings_partial_or_absent(tmp_path):
    partial = [None, *SERVER_TTFTS[1:]]
    source = write(
        tmp_path, server(server_ttfts=partial, server_queue_times=[None] * 8)
    )
    imported = import_benchmark_file(source, VLLM_BENCH_TOOL)

    server_ttft = imported.metrics["server_ttft_ms"]
    assert server_ttft.sample_count == 7
    assert server_ttft.stats["min"].value == pytest.approx(179.51)
    assert any("7 of 8 entries" in note for note in server_ttft.notes)
    # No request has a server queue time, so nothing is summarised.
    assert "server_queue_time_ms" not in imported.metrics
    assert "server_queue_times" in imported.unmapped_keys


def test_artifact_reader_refuses_relabelled_server_metrics():
    good = import_benchmark_file(
        FIXTURES / "vllm_server_metrics.json", VLLM_BENCH_TOOL
    ).to_dict()
    for field, value in (
        ("sample_provenance", IMPORTED_REPORTED),
        ("provenance", IMPORTED_DERIVED),
        ("sample_count", ...),
    ):
        bad = json.loads(json.dumps(good))
        if value is ...:
            del bad["metrics"]["server_ttft_ms"][field]
        else:
            bad["metrics"]["server_ttft_ms"][field] = value
        with pytest.raises(ImportedArtifactError, match="server_ttft_ms"):
            ImportedBenchmark.from_dict(bad)


VLLM_OTLP = FIXTURES / "vllm_otlp.jsonl"


def otlp_span(
    attributes, *, name="llm_request", scope="vllm.tracing.otel", span_id="b1"
):
    return {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "scope": {"name": scope},
                        "spans": [
                            {
                                "traceId": "t1",
                                "spanId": span_id,
                                "name": name,
                                "attributes": [
                                    {"key": key, "value": value}
                                    for key, value in attributes.items()
                                ],
                            }
                        ],
                    }
                ]
            }
        ]
    }


def vllm_attributes(**overrides):
    attributes = {
        f"gen_ai.latency.{key}": {"doubleValue": value}
        for key, value in (
            ("time_to_first_token", 0.05),
            ("e2e", 1.0),
            ("time_in_queue", 0.01),
            ("time_in_model_prefill", 0.04),
            ("time_in_model_decode", 0.9),
            ("time_in_model_inference", 0.94),
        )
    }
    attributes["gen_ai.usage.prompt_tokens"] = {"intValue": "10"}
    attributes["gen_ai.usage.completion_tokens"] = {"intValue": "5"}
    attributes.update(overrides)
    return {key: value for key, value in attributes.items() if value is not None}


def test_vllm_otlp_maps_request_spans_as_measured_native():
    imported = import_engine_otlp_file(VLLM_OTLP, VLLM_OTLP_TOOL, model="m")

    assert imported.source.tool == VLLM_OTLP_TOOL
    assert imported.source.sha256 == hashlib.sha256(VLLM_OTLP.read_bytes()).hexdigest()
    assert imported.model_id == "m"
    assert imported.totals["completed_requests"].value == 4
    assert imported.totals["total_input_tokens"].value == 360
    assert imported.totals["total_output_tokens"].value == 135
    assert "failed_requests" not in imported.totals
    assert "finish reason" in imported.unresolved["failed_requests"]
    assert imported.run["ignored_spans"] == "2"
    assert imported.run["span_layout"].startswith("vllm-project/vllm@1ae1b64")
    assert imported.totals["completed_requests"].unit == "requests"
    assert "spans_sharing_a_request_id" not in imported.run
    assert imported.unmapped_keys == (
        "gen_ai.request.max_tokens",
        "gen_ai.request.top_p",
    )

    ttft = imported.metrics["ttft_ms"]
    assert ttft.provenance == DERIVED
    assert ttft.sample_provenance == MEASURED_NATIVE
    assert ttft.sample_count == 3
    assert ttft.stats["min"].value == 50.0
    assert ttft.stats["max"].value == 100.0
    assert ttft.stats["p50"].source_key == "gen_ai.latency.time_to_first_token"
    assert "completion_tokens is 0; vLLM then times the first engine output" in (
        imported.unresolved["ttft_ms"]
    )
    assert imported.metrics["e2e_ms"].sample_count == 4
    assert "e2e_ms" not in imported.unresolved
    assert "time_in_queue is missing (1)" in imported.unresolved["queue_time_ms"]
    # The span with no output token and the missing queue time each leave out
    # a dependent value.
    assert imported.metrics["prefill_time_ms"].stats["max"].value == 60.0
    assert imported.metrics["inference_time_ms"].sample_count == 2
    assert "decode is negative (1)" in imported.unresolved["decode_time_ms"]

    round_trip = ImportedBenchmark.from_dict(json.loads(imported.to_json()))
    assert round_trip.unresolved == imported.unresolved
    assert round_trip.metrics["ttft_ms"].sample_provenance == MEASURED_NATIVE


def test_vllm_otlp_zero_queue_time_leaves_out_prefill_and_inference(tmp_path):
    source = write(
        tmp_path,
        otlp_span(
            vllm_attributes(**{"gen_ai.latency.time_in_queue": {"doubleValue": 0}})
        ),
    )
    imported = import_engine_otlp_file(source, VLLM_OTLP_TOOL, model="m")
    assert set(imported.metrics) == {"ttft_ms", "e2e_ms", "decode_time_ms"}
    assert "no queue event was recorded" in imported.unresolved["queue_time_ms"]
    assert "needs the scheduled time" in imported.unresolved["prefill_time_ms"]


def test_vllm_otlp_span_without_an_output_token_keeps_only_e2e_and_queue(tmp_path):
    # An engine core abort or error with no token still sets first_token_ts,
    # so vLLM writes a positive TTFT and a 0 decode time for it.
    attributes = vllm_attributes(
        **{
            "gen_ai.usage.completion_tokens": {"intValue": "0"},
            "gen_ai.latency.time_in_model_decode": {"doubleValue": 0.0},
        }
    )
    imported = import_engine_otlp_file(
        write(tmp_path, otlp_span(attributes)), VLLM_OTLP_TOOL, model="m"
    )
    assert set(imported.metrics) == {"e2e_ms", "queue_time_ms"}
    for name in ("ttft_ms", "prefill_time_ms", "decode_time_ms", "inference_time_ms"):
        assert "completion_tokens is 0" in imported.unresolved[name]
    assert imported.totals["total_output_tokens"].value == 0


def test_vllm_otlp_spans_sharing_a_request_id_count_sequences(tmp_path):
    # With n > 1 vLLM writes one span per sequence, each with the full prompt.
    lines = [
        otlp_span(
            vllm_attributes(**{"gen_ai.request.id": {"stringValue": request}}),
            span_id=span_id,
        )
        for request, span_id in (("cmpl-a", "b1"), ("cmpl-a", "b2"), ("cmpl-b", "b3"))
    ]
    source = tmp_path / "traces.jsonl"
    source.write_text("".join(json.dumps(line) + "\n" for line in lines))
    imported = import_engine_otlp_file(source, VLLM_OTLP_TOOL, model="m")
    assert imported.totals["completed_requests"].value == 3
    assert imported.totals["completed_requests"].unit == "sequences"
    assert imported.run["spans_sharing_a_request_id"] == "2"
    assert "total_input_tokens" not in imported.totals
    assert "2 of 3 request spans share a gen_ai.request.id" in (
        imported.unresolved["total_input_tokens"]
    )
    assert imported.totals["total_output_tokens"].value == 15


def test_vllm_otlp_unusable_token_count_withholds_the_total(tmp_path):
    source = write(
        tmp_path,
        otlp_span(
            vllm_attributes(**{"gen_ai.usage.completion_tokens": {"intValue": "five"}})
        ),
    )
    imported = import_engine_otlp_file(source, VLLM_OTLP_TOOL, model="m")
    assert imported.totals["total_input_tokens"].value == 10
    assert "total_output_tokens" not in imported.totals
    assert "is not a count (1)" in imported.unresolved["total_output_tokens"]


@pytest.mark.parametrize(
    ("data", "model", "match"),
    [
        ("", "m", "holds no OTLP trace data"),
        ({"benchmarks": []}, "m", "no resourceSpans list"),
        (otlp_span(vllm_attributes(), scope="trt.llm"), "m", "with scope 'trt.llm'"),
        (otlp_span(vllm_attributes()), None, "does not name the model; pass --model"),
        (otlp_span(vllm_attributes()), " ", "pass --model"),
        (
            otlp_span({"gen_ai.latency.e2e": {"doubleValue": "NaN"}}),
            "m",
            "carries a usable timing",
        ),
    ],
)
def test_vllm_otlp_refusals(tmp_path, data, model, match):
    with pytest.raises(BenchmarkImportError, match=match):
        import_engine_otlp_file(write(tmp_path, data), VLLM_OTLP_TOOL, model=model)


def test_vllm_otlp_refuses_repeated_spans_and_attributes(tmp_path):
    line = json.dumps(otlp_span(vllm_attributes()))
    with pytest.raises(BenchmarkImportError, match="appears more than once"):
        import_engine_otlp_file(
            write(tmp_path, f"{line}\n{line}\n"), VLLM_OTLP_TOOL, model="m"
        )
    data = otlp_span(vllm_attributes())
    spans = data["resourceSpans"][0]["scopeSpans"][0]["spans"]
    spans[0]["attributes"].append(spans[0]["attributes"][0])
    with pytest.raises(BenchmarkImportError, match="is repeated"):
        import_engine_otlp_file(write(tmp_path, data), VLLM_OTLP_TOOL, model="m")


def test_benchmark_import_points_otlp_traces_at_engine_import():
    with pytest.raises(BenchmarkImportError, match="import vllm-otlp"):
        import_benchmark_file(VLLM_OTLP, VLLM_BENCH_TOOL)


def test_cli_import_vllm_otlp(tmp_path, capsys):
    out = tmp_path / "artifact.json"
    argv = ["import", "vllm-otlp", str(VLLM_OTLP), "--output", str(out)]
    with pytest.raises(SystemExit) as exc:
        cli.main([*argv, "--model", "meta-llama/Llama-3.1-8B-Instruct"])
    assert exc.value.code == 0
    assert read_imported_benchmark(out).source.tool == VLLM_OTLP_TOOL
    printed = capsys.readouterr().out
    assert "ttft_ms [ms]" in printed
    assert "queue_time_ms unresolved: left out 1 of 4" in printed
    assert "failed request count unknown" in printed
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2


SGLANG_OTLP = FIXTURES / "sglang_otlp.jsonl"


def sglang_attributes(**overrides):
    attributes = {
        f"gen_ai.latency.{key}": {"doubleValue": value}
        for key, value in (
            ("time_to_first_token", 0.1),
            ("e2e", 1.0),
            ("time_in_model_prefill", 0.08),
            ("time_in_model_decode", 0.9),
            ("time_in_model_inference", 0.98),
        )
    }
    attributes.update(
        {
            "rid": {"stringValue": "r1"},
            "module": {"stringValue": "sglang::request"},
            "gen_ai.usage.prompt_tokens": {"intValue": "10"},
            "gen_ai.usage.completion_tokens": {"intValue": "5"},
            "gen_ai.response.model": {"stringValue": "m"},
            "gen_ai.response.finish_reasons": {"stringValue": '["stop"]'},
        }
    )
    attributes.update(overrides)
    return {key: value for key, value in attributes.items() if value is not None}


def sglang_trace(tmp_path, *spans):
    path = tmp_path / "sglang.jsonl"
    lines = []
    for index, (attributes, name) in enumerate(spans):
        lines.append(
            json.dumps(
                otlp_span(
                    attributes, name=name, scope="sglang server", span_id=f"s{index}"
                )
            )
        )
    path.write_text("\n".join(lines) + "\n")
    return path


def test_sglang_otlp_maps_root_spans_and_counts_aborts():
    imported = import_engine_otlp_file(
        SGLANG_OTLP, SGLANG_OTLP_TOOL, first_token_timed=True
    )

    assert imported.model_id == "qwen2.5-7b-instruct"
    assert imported.totals["completed_requests"].value == 3
    assert "failed_requests" not in imported.totals
    assert "rejects before dispatch" in imported.unresolved["failed_requests"]
    assert imported.totals["total_input_tokens"].value == 430
    assert imported.totals["total_output_tokens"].value == 193
    assert set(imported.unresolved) == {"failed_requests"}
    assert imported.run["ignored_spans"] == "2"
    assert imported.run["failed_request_spans"] == "1"
    assert imported.run["first_token_timed"].startswith("confirmed")
    assert "queue_time_ms" not in imported.metrics
    ttft = imported.metrics["ttft_ms"]
    assert ttft.sample_provenance == MEASURED_NATIVE
    assert ttft.sample_count == 3
    assert ttft.stats["max"].value == pytest.approx(300.0)
    assert imported.metrics["decode_time_ms"].stats["min"].value == 0.0
    assert "scheduler queue" in " ".join(imported.metrics["prefill_time_ms"].notes)
    assert "SGLang" in imported.run["engine"]
    assert imported.run["span_layout"].startswith("sgl-project/sglang@b6d4389")


def test_sglang_otlp_first_token_metrics_need_confirmation():
    imported = import_engine_otlp_file(SGLANG_OTLP, SGLANG_OTLP_TOOL)

    assert set(imported.metrics) == {"e2e_ms", "inference_time_ms"}
    for name in ("ttft_ms", "prefill_time_ms", "decode_time_ms"):
        assert "left out 3 of 3" in imported.unresolved[name]
        assert "--first-token-timed" in imported.unresolved[name]
    assert "first_token_timed" not in imported.run
    with pytest.raises(BenchmarkImportError, match="nothing to confirm"):
        import_engine_otlp_file(
            VLLM_OTLP, VLLM_OTLP_TOOL, model="m", first_token_timed=True
        )


def test_sglang_otlp_spans_without_finish_reason_leave_failures_unresolved(
    tmp_path,
):
    path = sglang_trace(
        tmp_path,
        (sglang_attributes(), " Req r1"),
        (
            sglang_attributes(
                **{
                    "rid": {"stringValue": "r2"},
                    "gen_ai.response.finish_reasons": None,
                    "gen_ai.usage.completion_tokens": None,
                }
            ),
            " Req r2",
        ),
    )
    imported = import_engine_otlp_file(path, SGLANG_OTLP_TOOL)

    assert imported.totals["completed_requests"].value == 1
    assert "failed_requests" not in imported.totals
    assert "1 of 2 request spans do not say how the request ended" in (
        imported.unresolved["failed_requests"]
    )
    assert imported.run["request_spans_without_outcome"] == "1"


def test_sglang_otlp_skips_parallel_sampling_spans(tmp_path):
    n = {"gen_ai.request.n": {"intValue": "2"}}
    path = sglang_trace(
        tmp_path,
        (sglang_attributes(), " Req r1"),
        (sglang_attributes(**n), " Req r2"),
        (sglang_attributes(**n), " Req r3"),
    )
    imported = import_engine_otlp_file(path, SGLANG_OTLP_TOOL)

    assert imported.totals["completed_requests"].value == 1
    assert "not mapped" in imported.unresolved["failed_requests"]
    assert imported.run["skipped_request_spans"].startswith("2: ")
    only_parallel = sglang_trace(tmp_path, (sglang_attributes(**n), " Req r2"))
    with pytest.raises(BenchmarkImportError, match="1 skipped"):
        import_engine_otlp_file(only_parallel, SGLANG_OTLP_TOOL)


def test_sglang_otlp_without_output_token_keeps_only_end_to_end_times(tmp_path):
    path = sglang_trace(
        tmp_path,
        (
            sglang_attributes(**{"gen_ai.usage.completion_tokens": {"intValue": "0"}}),
            " Req r1",
        ),
    )
    imported = import_engine_otlp_file(path, SGLANG_OTLP_TOOL, first_token_timed=True)

    assert set(imported.metrics) == {"e2e_ms", "inference_time_ms"}
    for name in ("ttft_ms", "prefill_time_ms", "decode_time_ms"):
        assert "completion_tokens is 0" in imported.unresolved[name]


@pytest.mark.parametrize(
    ("spans", "model", "match"),
    [
        ([" Req r1"], "other", "but --model is 'other'"),
        ([" Req r1", " Req r2"], None, "more than one model"),
        ([" Req r1"], "missing", "pass --model"),
    ],
)
def test_sglang_otlp_model_checks(tmp_path, spans, model, match):
    items = []
    for index, name in enumerate(spans):
        attributes = sglang_attributes(
            **{"gen_ai.response.model": {"stringValue": f"m{index}"}}
        )
        if model == "missing":
            attributes.pop("gen_ai.response.model")
        items.append((attributes, name))
    path = sglang_trace(tmp_path, *items)
    with pytest.raises(BenchmarkImportError, match=match):
        import_engine_otlp_file(
            path, SGLANG_OTLP_TOOL, model=None if model == "missing" else model
        )
    if model == "missing":
        filled = import_engine_otlp_file(path, SGLANG_OTLP_TOOL, model="mine")
        assert filled.model_id == "mine"


def test_sglang_otlp_refuses_disaggregated_and_foreign_spans(tmp_path):
    path = sglang_trace(
        tmp_path,
        (sglang_attributes(), "prefill Req r1"),
        (sglang_attributes(), "decode Req r1"),
    )
    with pytest.raises(BenchmarkImportError, match="disaggregated server"):
        import_engine_otlp_file(path, SGLANG_OTLP_TOOL)
    with pytest.raises(BenchmarkImportError, match="no SGLang request spans"):
        import_engine_otlp_file(VLLM_OTLP, SGLANG_OTLP_TOOL)


def test_cli_import_sglang_otlp(tmp_path, capsys):
    out = tmp_path / "artifact.json"
    argv = ["import", "sglang-otlp", str(SGLANG_OTLP), "--output", str(out)]
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 0
    imported = read_imported_benchmark(out)
    assert imported.source.tool == SGLANG_OTLP_TOOL
    assert imported.model_id == "qwen2.5-7b-instruct"
    assert "ttft_ms" not in imported.metrics
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        cli.main([*argv, "--first-token-timed"])
    assert exc.value.code == 0
    assert "ttft_ms [ms]" in capsys.readouterr().out


TRTLLM_OTLP = FIXTURES / "trtllm_otlp.jsonl"


def trtllm_attributes(**overrides):
    attributes = {
        "gen_ai.request.n": {"intValue": "1"},
        "gen_ai.usage.prompt_tokens": {"intValue": "10"},
        "gen_ai.usage.completion_tokens": {"intValue": "5"},
        "gen_ai.latency.time_to_first_token": {"doubleValue": 0.1},
        "gen_ai.latency.e2e": {"doubleValue": 1.0},
        "gen_ai.latency.time_in_queue": {"doubleValue": 0.01},
        "gen_ai.response.finish_reasons": {"stringValue": '["stop"]'},
        "gen_ai.latency.kv_cache_transfer_time": {"doubleValue": 0.0},
    }
    attributes.update(overrides)
    return {key: value for key, value in attributes.items() if value is not None}


def trtllm_trace(tmp_path, *spans, name="llm_request"):
    path = tmp_path / "trtllm.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(
                otlp_span(
                    {"gen_ai.request.id": {"intValue": str(i + 1)}, **attributes},
                    name=name,
                    scope="trt.llm",
                    span_id=f"s{i}",
                )
            )
            for i, attributes in enumerate(spans)
        )
        + "\n"
    )
    return path


def test_trtllm_otlp_maps_request_spans_and_counts_cancelled():
    imported = import_engine_otlp_file(TRTLLM_OTLP, TRTLLM_OTLP_TOOL, model="llama")

    assert imported.model_id == "llama"
    assert imported.totals["completed_requests"].value == 3
    assert "failed_requests" not in imported.totals
    assert "perf metrics" in imported.unresolved["failed_requests"]
    assert set(imported.unresolved) == {"failed_requests"}
    assert imported.run["failed_request_spans"] == "1"
    assert imported.run["ignored_spans"] == "1"
    assert imported.run["span_layout"].startswith("NVIDIA/TensorRT-LLM@e6ecd28")
    assert imported.totals["total_input_tokens"].value == 484
    assert imported.totals["total_output_tokens"].value == 161
    assert set(imported.metrics) == {"ttft_ms", "e2e_ms", "queue_time_ms"}
    ttft = imported.metrics["ttft_ms"]
    assert ttft.sample_provenance == MEASURED_NATIVE
    assert ttft.sample_count == 3
    assert ttft.stats["max"].value == pytest.approx(200.0)
    assert imported.metrics["queue_time_ms"].stats["min"].value == 0.0
    assert "gen_ai.request.temperature" in imported.unmapped_keys
    with pytest.raises(BenchmarkImportError, match="does not name the model"):
        import_engine_otlp_file(TRTLLM_OTLP, TRTLLM_OTLP_TOOL)


def test_trtllm_otlp_missing_values_stay_unresolved(tmp_path):
    path = trtllm_trace(
        tmp_path,
        trtllm_attributes(),
        trtllm_attributes(
            **{
                "gen_ai.latency.time_to_first_token": {"doubleValue": -1},
                "gen_ai.latency.time_in_queue": {"doubleValue": -1},
                "gen_ai.usage.prompt_tokens": None,
            }
        ),
        trtllm_attributes(**{"gen_ai.latency.time_to_first_token": {"doubleValue": 0}}),
    )
    imported = import_engine_otlp_file(path, TRTLLM_OTLP_TOOL, model="m")

    assert imported.metrics["ttft_ms"].sample_count == 1
    assert "time_to_first_token is -1 (TensorRT-LLM had no value) (1)" in (
        imported.unresolved["ttft_ms"]
    )
    assert "time_to_first_token is 0 (1)" in imported.unresolved["ttft_ms"]
    assert imported.metrics["queue_time_ms"].sample_count == 2
    assert "left out 1 of 3" in imported.unresolved["queue_time_ms"]
    assert "prompt_tokens is missing" in imported.unresolved["total_input_tokens"]


@pytest.mark.parametrize(
    ("changes", "kind", "reason"),
    [
        ({"gen_ai.request.n": {"intValue": "2"}}, "skipped", "n > 1"),
        (
            {"gen_ai.response.finish_reasons": {"stringValue": '["not_finished"]'}},
            "skipped",
            "context phase",
        ),
        (
            {
                "gen_ai.response.finish_reasons": {"stringValue": '["length"]'},
                "gen_ai.request.max_tokens": {"intValue": "1"},
            },
            "skipped",
            "as the context phase",
        ),
        (
            {"gen_ai.latency.kv_cache_transfer_time": {"doubleValue": 0.004}},
            "skipped",
            "a disaggregated request",
        ),
        ({"gen_ai.response.finish_reasons": None}, "unknown", "is missing"),
        (
            {"gen_ai.response.finish_reasons": {"stringValue": '["abort"]'}},
            "unknown",
            "not one TensorRT-LLM writes",
        ),
        (
            {"gen_ai.response.finish_reasons": {"stringValue": '["timeout"]'}},
            "failed",
            None,
        ),
    ],
)
def test_trtllm_otlp_outcomes(tmp_path, changes, kind, reason):
    path = trtllm_trace(tmp_path, trtllm_attributes(), trtllm_attributes(**changes))
    imported = import_engine_otlp_file(path, TRTLLM_OTLP_TOOL, model="m")

    assert imported.totals["completed_requests"].value == 1
    unresolved = imported.unresolved["failed_requests"]
    if kind == "failed":
        assert imported.run["failed_request_spans"] == "1"
        assert "not mapped" not in unresolved
    else:
        assert reason in unresolved
        key = {
            "skipped": "skipped_request_spans",
            "unknown": "request_spans_without_outcome",
        }[kind]
        assert key in imported.run


def test_trtllm_otlp_skips_spans_that_share_a_request_id(tmp_path):
    beam = {"gen_ai.request.id": {"intValue": "7"}}
    path = trtllm_trace(
        tmp_path,
        trtllm_attributes(),
        trtllm_attributes(**beam),
        trtllm_attributes(**beam),
    )
    imported = import_engine_otlp_file(path, TRTLLM_OTLP_TOOL, model="m")

    assert imported.totals["completed_requests"].value == 1
    assert imported.totals["total_input_tokens"].value == 10
    assert imported.metrics["ttft_ms"].sample_count == 1
    assert imported.run["skipped_request_spans"].startswith("2: ")
    assert "one span per beam" in imported.unresolved["failed_requests"]


def test_trtllm_otlp_refuses_disaggregated_server_and_foreign_spans(tmp_path):
    path = trtllm_trace(tmp_path, trtllm_attributes(), name="disaggregated_request")
    with pytest.raises(BenchmarkImportError, match="disaggregated server"):
        import_engine_otlp_file(path, TRTLLM_OTLP_TOOL, model="m")
    with pytest.raises(BenchmarkImportError, match="no TensorRT-LLM request spans"):
        import_engine_otlp_file(SGLANG_OTLP, TRTLLM_OTLP_TOOL, model="m")


def test_cli_import_trtllm_otlp(tmp_path, capsys):
    out = tmp_path / "artifact.json"
    argv = ["import", "trtllm-otlp", str(TRTLLM_OTLP), "--output", str(out)]
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        cli.main([*argv, "--model", "llama"])
    assert exc.value.code == 0
    imported = read_imported_benchmark(out)
    assert imported.source.tool == TRTLLM_OTLP_TOOL
    assert "queue_time_ms [ms]" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        cli.main([*argv, "--model", "llama", "--first-token-timed"])
    assert exc.value.code == 2


def test_unresolved_is_only_for_engine_traces_and_known_names():
    data = import_benchmark_file(
        FIXTURES / "vllm_default.json", VLLM_BENCH_TOOL
    ).to_dict()
    data["unresolved"] = {"ttft_ms": "reason"}
    with pytest.raises(ImportedArtifactError, match="unresolved"):
        ImportedBenchmark.from_dict(data)
    engine = import_engine_otlp_file(VLLM_OTLP, VLLM_OTLP_TOOL, model="m").to_dict()
    engine["unresolved"]["server_ttft_ms"] = "reason"
    with pytest.raises(ImportedArtifactError, match="server_ttft_ms"):
        ImportedBenchmark.from_dict(engine)
